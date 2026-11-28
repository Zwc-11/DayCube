import { test, expect, type Page } from '@playwright/test';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';

// A video dropped on the window (components/shell/VideoDrop.tsx). The API's answers are the test's:
// no model runs. The scan it "makes" is the fixture's (fixtures/phone-day, imported as 2026-10-21),
// which is given a small point scene so that its world has something to show.

const DAY = '2026-10-21';
const MOMENT = 'mo_scan_20261021_181540';
const JOB = '/api/jobs/job-1';
const MODIFIED = 1_700_000_000_000;
const BYTES = [1, 2, 3, 4];

const connect = (page: Page) =>
  page.evaluate(async (modulePath) => {
    (await import(modulePath)).backendBridge.setToken('a-token');
  }, '/src/lib/backendBridge.ts');

/** An event of a drag over the window, carrying a video, a file that is no video, or selected text. */
const drag = (page: Page, type: 'dragenter' | 'dragleave' | 'drop', carrying: 'video' | 'note' | 'text') =>
  page.evaluate(({ type, carrying, bytes, modified }) => {
    const data = new DataTransfer();
    if (carrying === 'video') data.items.add(new File([new Uint8Array(bytes)], 'walk.mp4', { type: 'video/mp4', lastModified: modified }));
    if (carrying === 'note') data.items.add(new File(['words'], 'notes.txt', { type: 'text/plain' }));
    if (carrying === 'text') data.setData('text/plain', 'a sentence of the day');
    document.body.dispatchEvent(new DragEvent(type, { dataTransfer: data, bubbles: true, cancelable: true }));
  }, { type, carrying, bytes: BYTES, modified: MODIFIED });

interface Answers {
  job: { id: string; status: string; stage: string; pct: number; total?: number; message: string; result?: { day: string; moment: string } };
  uploads: { url: string; method: string; type: string; token: string; body: number[] }[];
  polls: () => number;
}

/** Answers `POST /videos` with a job, and the job with what `answers.job` says at the time. */
async function serve(page: Page): Promise<Answers> {
  const answers: Answers = { job: { id: 'job-1', status: 'queued', stage: 'video', pct: 0, message: 'Queued' }, uploads: [], polls: () => polls };
  let polls = 0;
  await page.route(/\/api\/videos\?/, (route) => {
    const request = route.request();
    const headers = request.headers();
    answers.uploads.push({
      url: request.url(), method: request.method(), type: headers['content-type'], token: headers.authorization,
      body: Array.from(request.postDataBuffer() ?? []),
    });
    return route.fulfill({ status: 202, json: { job_id: 'job-1' } });
  });
  await page.route(`**${JOB}`, (route) => {
    polls += 1;
    return route.fulfill({ json: answers.job });
  });
  return answers;
}

/** Gives the fixture's scan a small point scene (as `daycube splat` writes it), and returns what puts it back. */
async function giveSceneToScan(): Promise<() => Promise<void>> {
  const folder = path.resolve('.daycube-e2e-vault', DAY, 'moments', MOMENT);
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const n = 300;
  const records = Buffer.alloc(32 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    records.writeFloatLE(((i * 7) % 20) / 10 - 1, o);
    records.writeFloatLE(-1.4, o + 4);
    records.writeFloatLE(-(i % 30) / 3, o + 8);
    for (let k = 0; k < 3; k++) records.writeFloatLE(0.05, o + 12 + 4 * k);
    records.set([200, 120 + (i % 100), 60, 230, 255, 128, 128, 128], o + 24);
  }
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const cameras = {
    t, position: t.map((s) => [0, 0, -s]), forward: t.map(() => [0, -0.2, -0.98]), up: t.map(() => [1, 0, 0]),
    fov_long_deg: 70, fov_short_deg: 55,
  };
  await mkdir(path.join(folder, 'splat'), { recursive: true });
  await writeFile(path.join(folder, 'splat', 'lidar.splat'), records);
  await writeFile(path.join(folder, 'splat', 'cameras.json'), JSON.stringify(cameras));
  const scene = JSON.parse(original);
  scene.splat = { status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: n,
    bounds: { min: [-1, -1.4, -10], max: [1, -1.4, 0] } };
  await writeFile(sceneFile, JSON.stringify(scene));
  return async () => {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
  };
}

test('a dragged file shows the drop, a dragged sentence does not, and a file that is no video is let go', async ({ page }) => {
  const answers = await serve(page);
  await page.goto('/?date=2026-10-20');
  await connect(page);
  const overlay = page.getByRole('region', { name: 'Drop a video' });
  const chip = page.getByRole('status', { name: 'Video scan' });

  // Text selected in the app and dragged is not a file.
  await drag(page, 'dragenter', 'text');
  await expect(overlay).toHaveCount(0);
  await drag(page, 'dragleave', 'text');

  // A file over the window: the overlay, one icon and three words; away again, it goes.
  await drag(page, 'dragenter', 'video');
  await expect(overlay).toBeVisible();
  await expect(overlay).toHaveText('Drop to scan');
  await expect(overlay.locator('svg')).toHaveCount(1);
  await drag(page, 'dragenter', 'video'); // an element inside the window, then the one it was over is left
  await drag(page, 'dragleave', 'video');
  await expect(overlay).toBeVisible();
  await drag(page, 'dragleave', 'video');
  await expect(overlay).toHaveCount(0);

  // A file that is no video: the overlay goes with the drop and nothing is sent, said or asked.
  await drag(page, 'dragenter', 'note');
  await expect(overlay).toBeVisible();
  await drag(page, 'drop', 'note');
  await expect(overlay).toHaveCount(0);
  await expect(chip).toHaveCount(0);
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect(answers.uploads).toEqual([]);
});

test("a dropped video is sent, its job followed, and on completion the scan's world is the stage", async ({ page }) => {
  test.setTimeout(120_000);
  const restore = await giveSceneToScan();
  try {
    const answers = await serve(page);
    await page.goto('/?date=2026-10-20');
    await connect(page);
    const chip = page.getByRole('status', { name: 'Video scan' });
    const stage = page.getByRole('main', { name: 'Diorama' });
    await expect(stage.getByTestId('scan-stage')).toHaveCount(0);

    await drag(page, 'dragenter', 'video');
    await drag(page, 'drop', 'video');
    await expect(page.getByRole('region', { name: 'Drop a video' })).toHaveCount(0);

    // The file itself is the body: its bytes, its type, its name and its own time.
    await expect(chip).toHaveText('Queued');
    expect(answers.uploads).toHaveLength(1);
    const [upload] = answers.uploads;
    expect(new URL(upload.url).searchParams.get('name')).toBe('walk.mp4');
    expect(new URL(upload.url).searchParams.get('modified')).toBe(String(MODIFIED));
    expect([upload.method, upload.type, upload.token, upload.body]).toEqual(['POST', 'video/mp4', 'Bearer a-token', BYTES]);

    // The chip says the step the job is at, as it says it; a step with a count has a bar that shows how far it is.
    const bar = chip.locator('.video-drop__bar');
    await expect(bar).toHaveAttribute('data-counted', 'false');
    answers.job = { ...answers.job, status: 'running', message: 'Reading the video' };
    await expect(chip).toHaveText('Reading the video');
    answers.job = { ...answers.job, message: 'Measuring depth 2 of 16', pct: 13, total: 16 };
    await expect(chip).toHaveText('Measuring depth 2 of 16');
    await expect(bar).toHaveAttribute('data-counted', 'true');
    await expect(bar).toHaveAttribute('style', /width: 13%/);
    // A step with no count: the job's pct is not of it, and the bar only goes on.
    answers.job = { ...answers.job, message: 'Setting the scale', total: 0 };
    await expect(chip).toHaveText('Setting the scale');
    await expect(bar).toHaveAttribute('data-counted', 'false');
    await expect(bar).not.toHaveAttribute('style', /width/);
    await expect(page).toHaveURL(/date=2026-10-20$/); // still where it was

    // Done: the scan's day opens on the scan's place, the world on the stage, and the chip is gone.
    answers.job = { ...answers.job, status: 'complete', pct: 100, result: { day: DAY, moment: MOMENT } };
    await expect(page).toHaveURL(new RegExp(`date=${DAY}&moment=${MOMENT}$`));
    await expect(chip).toHaveCount(0);
    await expect(stage.getByTestId('scan-stage')).toHaveAttribute('data-state', 'ready');
    await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    // The scan's place is the selected one (a day opened on no moment lands on its last place, which has no scan).
    await expect(stage.getByRole('group', { name: 'Scene' }).getByRole('button', { name: '3D scan' })).toHaveAttribute('aria-pressed', 'true');
    const polled = answers.polls();
    await page.waitForTimeout(1500);
    expect(answers.polls()).toBe(polled); // nothing follows a finished job
  } finally {
    await restore();
  }
});

test('a scan that fails keeps its chip, with the reason, until it is dismissed', async ({ page }) => {
  const answers = await serve(page);
  await page.goto('/?date=2026-10-20');
  await connect(page);
  const chip = page.getByRole('status', { name: 'Video scan' });
  await drag(page, 'drop', 'video');
  await expect(chip).toHaveText('Queued');

  const reason = "The pose models' environment is not installed: uv sync --project services/poses";
  answers.job = { ...answers.job, status: 'failed', message: reason };
  await expect(chip).toHaveText(reason);
  await expect(page).toHaveURL(/date=2026-10-20$/);
  const polled = answers.polls();
  await page.waitForTimeout(1500);
  expect(answers.polls()).toBe(polled);
  await expect(chip).toHaveText(reason); // still there
  await chip.getByRole('button', { name: 'Dismiss' }).click();
  await expect(chip).toHaveCount(0);
});

test('a drop that cannot be sent says so on the chip', async ({ page }) => {
  const answers = await serve(page);
  await page.goto('/?date=2026-10-20');
  const chip = page.getByRole('status', { name: 'Video scan' });
  // No vault token yet: nothing leaves the page.
  await drag(page, 'drop', 'video');
  await expect(chip).toHaveText('Connect your vault token to use this action.');
  expect(answers.uploads).toEqual([]);
  await chip.getByRole('button', { name: 'Dismiss' }).click();
  await expect(chip).toHaveCount(0);

  // The API refuses: its own words.
  await connect(page);
  await page.route(/\/api\/videos\?/, (route) => route.fulfill({ status: 429, json: { detail: 'Too many active jobs' } })); // the later route answers first
  await drag(page, 'drop', 'video');
  await expect(chip).toHaveText('Too many active jobs');
});
