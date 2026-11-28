import { test, expect, type Page } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { DAY, MOMENT, giveSceneToScan } from './fixtures/scanScene';

// The live world of a video being scanned (components/live/LiveWorld.tsx, docs/live.md) and the button that
// chooses the video. The API's answers are the test's: no model runs. The video and the pictures are made with
// FFmpeg (which the test API needs already), one colour each, so that what is on screen says which one it is.

const JOB = 'job-1';
const [W, H] = [16, 9]; // depth samples: a sheet of 15 x 8 quads
const [IMAGE_W, IMAGE_H] = [64, 36];
const COLOURS = { video: 'e02020', first: '20c050', k0: '2050e0', k1: 'e0c020', k2: 'c020e0' } as const;

type Rgb = [number, number, number];
const isRed = ([r, g, b]: Rgb) => r > 170 && g < 90 && b < 90;
const isGreen = ([r, g, b]: Rgb) => g > 140 && r < 90 && b < 130;
const isBlue = ([r, g, b]: Rgb) => b > 170 && r < 90 && g < 130;

const dir = mkdtempSync(path.join(tmpdir(), 'daycube-live-'));
const files = new Map<string, Buffer>();
let video = '';

/** A picture or a clip of one colour, by FFmpeg. */
function solid(name: string, colour: string, ...more: string[]): string {
  const file = path.join(dir, name);
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', `color=c=0x${colour}:s=${IMAGE_W}x${IMAGE_H}:r=5:d=1`, ...more, file]);
  return file;
}

test.beforeAll(() => {
  video = solid('walk.mp4', COLOURS.video, '-pix_fmt', 'yuv420p', '-c:v', 'libx264');
  for (const key of ['first', 'k0', 'k1', 'k2'] as const) {
    files.set(`${key}.jpg`, readFileSync(solid(`${key}.jpg`, COLOURS[key], '-frames:v', '1')));
    // A plane 2 away everywhere: 0x4000 is the half-float 2.
    const depth = Buffer.alloc(2 * W * H);
    for (let k = 0; k < W * H; k++) depth.writeUInt16LE(0x4000, 2 * k);
    files.set(`${key}.f16`, depth);
  }
});
test.afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** A frame at ``x`` along the camera's own x axis, its picture and depth the files of ``key``. */
const frame = (key: 'first' | 'k0' | 'k1' | 'k2', index: number, x: number) => ({
  key, index, t: index,
  K: [[55.4, 0, IMAGE_W / 2], [0, 55.4, IMAGE_H / 2], [0, 0, 1]], // 60 degrees across
  c2w: [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  image: { name: `${key}.jpg`, w: IMAGE_W, h: IMAGE_H },
  depth: { name: `${key}.f16`, w: W, h: H },
});
const FIRST = { version: 1, stage: 'first', frames: [frame('first', 0, 0)] };
// Three keyframes, 3 apart: a plane 2 away is 2.3 across, so the sheets do not overlap.
const WINDOWS = { version: 2, stage: 'windows', frames: [frame('k0', 0, 0), frame('k1', 1, 3), frame('k2', 2, 6)] };

const connect = (page: Page) =>
  page.evaluate(async (modulePath) => {
    (await import(modulePath)).backendBridge.setToken('a-token');
  }, '/src/lib/backendBridge.ts');

interface Answers {
  job: { status: string; message: string; result?: { day: string; moment: string } };
  live: { version: number; stage: string; frames: unknown[] };
  /** What `POST /seen` was sent, and the token with it. */
  seen: { body: { first_3d_ms: number }; token: string }[];
  /** The tokens that `/live` and its files were asked for with. */
  tokens: Set<string>;
  count: { live: number; job: number };
}

/** Answers `POST /videos` with a job, the job and its live frames with what `answers` says at the time. */
async function serve(page: Page, live: Answers['live'] = { version: 0, stage: 'none', frames: [] }): Promise<Answers> {
  const answers: Answers = { job: { status: 'running', message: 'Reading the video' }, live, seen: [], tokens: new Set(), count: { live: 0, job: 0 } };
  await page.route(/\/api\/videos\?/, (route) => route.fulfill({ status: 202, json: { job_id: JOB } }));
  await page.route(new RegExp(`/api/jobs/${JOB}$`), (route) => {
    answers.count.job += 1;
    return route.fulfill({ json: answers.job });
  });
  await page.route(new RegExp(`/api/jobs/${JOB}/live$`), (route) => {
    answers.count.live += 1;
    answers.tokens.add(route.request().headers().authorization);
    return route.fulfill({ json: answers.live });
  });
  await page.route(new RegExp(`/api/jobs/${JOB}/live/([^/?]+)$`), (route) => {
    answers.tokens.add(route.request().headers().authorization);
    const name = decodeURIComponent(new URL(route.request().url()).pathname.split('/').pop()!);
    const body = files.get(name);
    return body
      ? route.fulfill({ body, contentType: name.endsWith('.jpg') ? 'image/jpeg' : 'application/octet-stream' })
      : route.fulfill({ status: 404, json: { detail: 'No such file' } });
  });
  await page.route(new RegExp(`/api/jobs/${JOB}/seen$`), (route) => {
    const request = route.request();
    answers.seen.push({ body: request.postDataJSON(), token: request.headers().authorization });
    return route.fulfill({ status: 204 });
  });
  return answers;
}

interface LiveStatus { firstMs: number | null; frames: number; stage: string }
const status = (page: Page) => page.evaluate(() => (window as unknown as { __live: LiveStatus }).__live);

/** The colour at the middle of the live view, from a screenshot of it (a WebGL canvas has no pixels to read). */
async function middle(page: Page): Promise<Rgb> {
  const shot = await page.getByRole('region', { name: 'Live world' }).screenshot();
  return page.evaluate(async (base64) => {
    const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${base64}`)).blob());
    const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d')!;
    context.drawImage(bitmap, 0, 0);
    const [r, g, b] = context.getImageData(bitmap.width >> 1, bitmap.height >> 1, 1, 1).data;
    return [r, g, b] as Rgb;
  }, shot.toString('base64'));
}
// Software rendering on a busy machine: what waits for a frame gets 15 s, not the default 5.
const SLOW = { timeout: 15_000 };
const expectMiddle = (page: Page, is: (rgb: Rgb) => boolean) =>
  expect(async () => expect(is(await middle(page))).toBe(true)).toPass(SLOW);

test('the button chooses a video, the live world opens at once with its first frame, then draws depth sheets as they come', async ({ page }) => {
  test.setTimeout(120_000);
  const answers = await serve(page);
  await page.goto('/');
  await connect(page);
  const live = page.getByRole('region', { name: 'Live world' });
  const button = page.getByRole('button', { name: 'Make a world from a video' });
  await expect(button).toHaveAttribute('title', 'Make a world from a video');
  await expect(button).toHaveText(''); // an icon only
  await expect(page.locator('input[type=file]')).toHaveAttribute('accept', 'video/*');
  await expect(live).toHaveCount(0);

  // The button opens a chooser for one video.
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), button.click()]);
  expect(chooser.isMultiple()).toBe(false);
  await chooser.setFiles(video);

  // At once: the view, its badge, and the video's own first frame, decoded in the page. The server has nothing yet.
  await expect(live).toBeVisible(SLOW);
  await expect(live).toHaveAttribute('data-stage', 'local');
  await expect(live).toContainText('Live · depth estimate');
  await expectMiddle(page, isRed);
  expect(await status(page)).toEqual({ firstMs: null, frames: 0, stage: 'none' });
  expect(answers.seen).toEqual([]); // the picture is not 3D

  // The server's first frame: one sheet replaces the picture, and the viewer tells the server how long it took.
  answers.live = FIRST;
  await expect(live).toHaveAttribute('data-stage', 'first', SLOW);
  await expectMiddle(page, isGreen);
  await expect.poll(() => answers.seen.length, SLOW).toBe(1);
  const { firstMs, frames, stage } = (await status(page))!;
  expect([frames, stage]).toEqual([1, 'first']);
  expect(typeof firstMs).toBe('number');
  expect(answers.seen[0].body).toEqual({ first_3d_ms: firstMs });
  expect(answers.seen[0].token).toBe('Bearer a-token');
  expect([...answers.tokens]).toEqual(['Bearer a-token']);

  // The windows: the keyframes replace it, one sheet each; the first frame's camera is where the view starts.
  answers.live = WINDOWS;
  await expect(live).toHaveAttribute('data-stage', 'windows', SLOW);
  await expect.poll(() => status(page), SLOW).toEqual({ firstMs, frames: 3, stage: 'windows' });
  await expectMiddle(page, isBlue);
  expect(answers.seen).toHaveLength(1); // once per job

  // The view turns by itself, slowly, until the first touch (below the chip, whose bar never stops moving).
  const below = { x: 0, y: 200, width: 1600, height: 700 };
  const still = async () => {
    const before = await page.screenshot({ clip: below });
    await page.waitForTimeout(700);
    return before.equals(await page.screenshot({ clip: below }));
  };
  expect(await still()).toBe(false);
  await page.mouse.move(800, 500);
  await page.mouse.down();
  await page.mouse.move(840, 500, { steps: 4 });
  await page.mouse.up();
  await expect.poll(still, { timeout: 30_000 }).toBe(true); // the drag's own glide ends, and the turn does not go on

  // The cross hides the view and leaves the scan alone: its job is still followed, and it ends as it would have.
  await live.getByRole('button', { name: 'Close' }).click();
  await expect(live).toHaveCount(0);
  const [polled, asked] = [answers.count.job, answers.count.live];
  await expect.poll(() => answers.count.job).toBeGreaterThan(polled);
  expect(answers.count.live).toBe(asked); // nothing is drawn, so nothing more is fetched
  await expect(page.getByRole('status', { name: 'Video scan' })).toHaveText('Reading the video');
});

test('the first 3D view is timed from the choice of the file, and the finished scan lands on its moment', async ({ page }, testInfo) => {
  test.setTimeout(120_000);
  const restore = await giveSceneToScan();
  try {
    const answers = await serve(page, FIRST); // as the server does: the first frame is there as soon as the upload is
    await page.goto('/');
    await connect(page);
    const live = page.getByRole('region', { name: 'Live world' });
    const stage = page.getByRole('main', { name: 'Diorama' });

    await page.locator('input[type=file]').setInputFiles(video);
    await expect(live).toBeVisible(SLOW);
    await expect.poll(() => status(page).then((s) => s?.firstMs), SLOW).not.toBeNull();
    const { firstMs } = (await status(page))!;
    expect(answers.seen).toEqual([{ body: { first_3d_ms: firstMs }, token: 'Bearer a-token' }]);
    // The number the owner's 3 s is measured by: a cold start (the live view's code not yet loaded), with the API mocked.
    console.log(`first_3d_ms ${firstMs}`);
    testInfo.annotations.push({ type: 'first_3d_ms', description: String(firstMs) });
    await expectMiddle(page, isGreen);

    answers.live = WINDOWS;
    await expect.poll(() => status(page), SLOW).toEqual({ firstMs, frames: 3, stage: 'windows' });

    // Done: the view closes, the scan's day opens on the scan's place with its world on the stage, nothing is asked again.
    answers.job = { status: 'complete', message: 'Done', result: { day: DAY, moment: MOMENT } };
    await expect(page).toHaveURL(new RegExp(`date=${DAY}&moment=${MOMENT}$`));
    await expect(live).toHaveCount(0);
    await expect(page.getByRole('status', { name: 'Video scan' })).toHaveCount(0);
    await expect(stage.getByTestId('scan-stage')).toHaveAttribute('data-state', 'ready');
    await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30_000 });
    const asked = answers.count.live;
    await page.waitForTimeout(1000);
    expect(answers.count.live).toBe(asked);
  } finally {
    await restore();
  }
});

test('a scan that fails closes the live view and its chip says why; a file the page cannot play still starts a scan', async ({ page }) => {
  const answers = await serve(page);
  await page.goto('/');
  await connect(page);
  const live = page.getByRole('region', { name: 'Live world' });
  const chip = page.getByRole('status', { name: 'Video scan' });

  // Four bytes are no video: no first frame to show, and the view is there all the same.
  await page.locator('input[type=file]').setInputFiles({ name: 'walk.mp4', mimeType: 'video/mp4', buffer: Buffer.from([1, 2, 3, 4]) });
  await expect(live).toBeVisible(SLOW);
  await expect(chip).toHaveText('Reading the video');

  const reason = "The pose models' environment is not installed: uv sync --project services/poses";
  answers.job = { status: 'failed', message: reason };
  await expect(chip).toHaveText(reason);
  await expect(live).toHaveCount(0);
  expect(answers.seen).toEqual([]); // no depth sheet was drawn
});
