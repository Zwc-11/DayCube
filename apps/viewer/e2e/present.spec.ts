import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { BETWEEN, BLOCK, BLOCK_ID, DEPTH, EYE, FRAMES_JSON, GHOST, GROUND_Y, STAND, STAND_AT, STAND_T, V, blockX, depthFiles, key, makePresentFolder, servePresent, timeOf, type PresentFolder } from './fixtures/present';

// Present-only replay (docs/live.md, "Present splats"): in the Splat view's Live the track frame alive at the video's time is drawn as splats
// over the place and the ground's picture, a followed thing's pixels moving with its velocity; history is none until the person asks for some;
// a frame that is not built yet or cannot be built leaves the one before on show; the day view's scan stage plays the same Live inside the
// scan's span. The API is mocked: the e2e vault's scan answers as the fictional scan of fixtures/present.ts (a red block crossing a wall, a
// dozen frames at 2 a second, a trained-splat stand-in with floaters in front of the wall and a patch between a stand and the block, and the
// ground's picture on a level that crosses the block).

let folder: PresentFolder;
test.beforeAll(async () => {
  test.setTimeout(120_000);
  folder = await makePresentFolder();
});
test.afterAll(() => folder?.dispose());

interface PresentStatus { mode: 'splats' | 'sheet'; t: number; alive: string[]; splats: number; offsets: Record<string, number[]> }
const present = (page: Page) => page.evaluate(() => ((window as unknown as { __present?: PresentStatus }).__present ?? null));
const VIEW = '[role="dialog"] [data-testid="splat-view"]';

/** With ``PRESENT_SHOTS`` set to a folder, the tests write pictures there (the report's). */
async function shot(target: Locator, name: string): Promise<void> {
  const dir = process.env.PRESENT_SHOTS;
  if (!dir) return;
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, `${name}.png`), await target.screenshot());
}

/** The scan's dialog, on its Splat view (the trained splat is the default scene). */
async function open(page: Page, broken: number[] = []): Promise<Locator> {
  await servePresent(page, folder, { broken });
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Splat', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  return dialog;
}

const seek = (dialog: Locator, t: number) => dialog.locator('video').evaluate((v: HTMLVideoElement, t) => { v.currentTime = t; }, t);
const history = (dialog: Locator) => dialog.getByLabel('History');
const layer = (dialog: Locator, name: 'Live' | 'Memory') => dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name, exact: true });

/** Stops following and holds the camera at ``position`` looking at ``target``: by default where the frames' camera stands, looking the way it
 *  looked. */
async function hold(page: Page, dialog: Locator, position: readonly number[] = EYE, target: readonly number[] = [EYE[0], EYE[1], EYE[2] - 4]): Promise<void> {
  const box = (await dialog.getByTestId('splat-view').boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.up();
  await page.evaluate(({ position, target }) => {
    const v = (window as any).__splat;
    v.camera.position.set(...position);
    v.controls.target.set(...target);
    v.controls.update();
    v.touch(3000);
  }, { position, target });
}

/** What the canvas shows: the column of each named world point and the colour there, and along the row of ``row`` (a world point) the
 *  red pixels' mean column, first and last; and the red pixels anywhere outside the columns ``[keepFrom, keepTo]`` (every other pixel read). */
function look(page: Page, points: Record<string, readonly number[]>, row: readonly number[], keep: readonly [number, number] | null = null) {
  return page.evaluate(({ points, row, keep, view }) => {
    const { camera } = (window as any).__splat;
    camera.updateMatrixWorld();
    const canvas = document.querySelector(`${view} canvas`) as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    [copy.width, copy.height] = [canvas.width, canvas.height];
    const g = copy.getContext('2d', { willReadFrequently: true })!;
    g.drawImage(canvas, 0, 0);
    const V = camera.matrixWorldInverse.elements;
    const P = camera.projectionMatrix.elements;
    const project = ([x, y, z]: number[]) => {
      const vx = V[0] * x + V[4] * y + V[8] * z + V[12], vy = V[1] * x + V[5] * y + V[9] * z + V[13], vz = V[2] * x + V[6] * y + V[10] * z + V[14];
      const cx = P[0] * vx + P[4] * vy + P[8] * vz + P[12], cy = P[1] * vx + P[5] * vy + P[9] * vz + P[13];
      return [(cx / -vz * 0.5 + 0.5) * copy.width, (0.5 - (cy / -vz) * 0.5) * copy.height];
    };
    const isRed = (d: Uint8ClampedArray, k: number) => d[k] > 140 && d[k] - Math.max(d[k + 1], d[k + 2]) > 80;
    const out: { columns: Record<string, number>; colours: Record<string, number[]>; centre: number; first: number; last: number; red: number; strays: number } = {
      columns: {}, colours: {}, centre: Number.NaN, first: Number.NaN, last: Number.NaN, red: 0, strays: 0,
    };
    for (const [name, point] of Object.entries(points)) {
      const [px, py] = project(point as number[]);
      out.columns[name] = px;
      out.colours[name] = Array.from(g.getImageData(Math.round(px), Math.round(py), 1, 1).data.slice(0, 3));
    }
    const y = Math.round(project(row as number[])[1]);
    const line = g.getImageData(0, y, copy.width, 1).data;
    let sum = 0;
    for (let x = 0; x < copy.width; x++) {
      if (!isRed(line, 4 * x)) continue;
      sum += x;
      out.red++;
      out.first = Number.isNaN(out.first) ? x : out.first;
      out.last = x;
    }
    out.centre = sum / out.red;
    if (keep) {
      const all = g.getImageData(0, 0, copy.width, copy.height).data;
      for (let yy = 0; yy < copy.height; yy += 2) for (let x = 0; x < copy.width; x += 2) if ((x < keep[0] || x > keep[1]) && isRed(all, 4 * (yy * copy.width + x))) out.strays++;
    }
    return out;
  }, { points, row, keep, view: VIEW });
}

const isMagenta = (c: number[]) => c[0] > 140 && c[2] > 140 && c[1] < 110;
const isYellow = (c: number[]) => c[0] > 150 && c[1] > 140 && c[2] < 110;
const isRedish = (c: number[]) => c[0] > 140 && c[0] - Math.max(c[1], c[2]) > 80;
const isLiveWall = (c: number[]) => c[2] > c[0] + 30 && c[2] > c[1] + 30;
/** The ground picture's colours: green fixed at 120, red and blue from where on it a pixel is (``groundPicture.ts``). */
const isGround = (c: number[]) => Math.abs(c[1] - 120) < 30 && c[0] - Math.max(c[1], c[2]) < 80;
const GHOST_MIDDLE = [(GHOST.x[0] + GHOST.x[1]) / 2, (GHOST.y[0] + GHOST.y[1]) / 2, GHOST.z] as const;
const blockAt = (t: number) => [blockX(t), (BLOCK.bottom + BLOCK.top) / 2, -BLOCK.depth] as const;

test('Live in the Splat view: no history by default, one frame alive at each seek, the red block where it is at that time and nowhere it was', async ({ page }) => {
  test.setTimeout(180_000);
  const dialog = await open(page);
  await expect(layer(dialog, 'Live')).toHaveAttribute('aria-pressed', 'true');
  // History is none until it is asked for; the slider still reaches the track's own 3 s.
  await expect(history(dialog)).toHaveValue('0');
  await expect(history(dialog)).toHaveAttribute('max', '3');
  // With Figures on, a figure stands in for the block and the frame's movers are left out; off, the block's own pixels are drawn.
  await seek(dialog, 1.0);
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(2)]);
  const movers = depthFiles(2).mask.reduce((sum, value) => sum + value, 0);
  expect(movers).toBeGreaterThan(0);
  expect((await present(page))!.splats).toBe(DEPTH.w * DEPTH.h - movers);
  await dialog.getByRole('button', { name: 'Figures', exact: true }).click();
  await expect.poll(async () => (await present(page))?.splats, { timeout: 30000 }).toBe(DEPTH.w * DEPTH.h);
  await hold(page, dialog);

  // Three seeks: on a frame's own time, a quarter second after one (the block has moved on from where that frame saw it), and a quarter second
  // before the next (it has not yet come where that frame sees it). The frame alive is the nearest, alone.
  const seeks = [
    { t: 1.0, k: 2 },
    { t: 2.74, k: 5 },
    { t: 4.26, k: 9 },
  ];
  for (const [n, { t, k }] of seeks.entries()) {
    await seek(dialog, t);
    await expect.poll(async () => (await present(page))?.alive, { message: `seeking to ${t} s`, timeout: 30000 }).toEqual([key(k)]);
    const status = (await present(page))!;
    console.log(`window.__present at ${t} s: ${JSON.stringify(status)}`);
    expect(status.mode).toBe('splats');
    expect(Math.abs(status.t - t)).toBeLessThan(0.021); // the video's frame at the time asked (50 a second)
    expect(status.splats).toBeGreaterThan(0);
    // The block's offset is its velocity times the time since its frame: 0, +0.108 m, -0.108 m along x.
    const offset = status.offsets[String(BLOCK_ID)];
    expect(offset[0]).toBeCloseTo(V * (status.t - timeOf(k)), 3);
    expect(offset[1]).toBeCloseTo(0, 6);
    expect(offset[2]).toBeCloseTo(0, 6);

    // On the canvas: the red sits where the block is at that time, not where its frame saw it, and nowhere it was at the seeks before.
    const truth = blockAt(status.t);
    const own = blockAt(timeOf(k));
    const points: Record<string, readonly number[]> = { truth, own, left: [truth[0] - BLOCK.width / 2, truth[1], truth[2]], right: [truth[0] + BLOCK.width / 2, truth[1], truth[2]] };
    seeks.slice(0, n).forEach((before, m) => (points[`before${m}`] = blockAt(before.t)));
    await page.waitForTimeout(300);
    let view = await look(page, points, truth);
    await expect
      .poll(async () => {
        view = await look(page, points, truth);
        return Math.abs(view.centre - view.columns.truth) / (view.columns.right - view.columns.left);
      }, { message: `the red's middle against the block's at ${t} s`, timeout: 30000 })
      .toBeLessThan(0.05);
    const width = view.columns.right - view.columns.left;
    view = await look(page, points, truth, [view.columns.left - 0.15 * width, view.columns.right + 0.15 * width]);
    expect(view.red, 'red pixels on the block\'s row').toBeGreaterThan(0.6 * width);
    expect(view.first).toBeGreaterThan(view.columns.left - 0.15 * width);
    expect(view.last).toBeLessThan(view.columns.right + 0.15 * width);
    expect(view.strays, 'red pixels anywhere else').toBe(0);
    const shift = Math.abs(view.columns.truth - view.columns.own);
    if (shift > 0) {
      expect(shift / width).toBeGreaterThan(0.15); // the motion is a sixth of the block's width: measurable
      expect(Math.abs(view.centre - view.columns.truth)).toBeLessThan(0.3 * shift);
    }
    if (n === 1) await shot(dialog, 'live-splat-view-at-2.74s');
  }

  // The place's floaters in front of the wall do not cover the frame, which is drawn over the place; nor does the ground's picture, which
  // crosses the block: the block's lower half is the block's red, not the picture's.
  const lower = [blockX(timeOf(9)) + (await present(page))!.offsets[String(BLOCK_ID)][0], (BLOCK.bottom + GROUND_Y) / 2, -BLOCK.depth] as const;
  const over = await look(page, { ghost: GHOST_MIDDLE, lower, ground: [-2.6, GROUND_Y, -3.5] }, GHOST_MIDDLE);
  expect(isRedish(over.colours.lower), `Live at the block's lower half, under the ground's level: ${over.colours.lower}`).toBe(true);
  expect(isLiveWall(over.colours.ghost), `Live at the floaters: ${over.colours.ghost}`).toBe(true);
  expect(isGround(over.colours.ground), `the ground's picture, aside of the frame: ${over.colours.ground}`).toBe(true);

  // A history: the earlier frames of it come back (their still pixels: the block of each is not drawn again), the red stays where it is now.
  await history(dialog).fill('1');
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(7), key(8)]); // 3.26 < t <= 4.26
  const now = (await present(page))!;
  expect(now.offsets[String(BLOCK_ID)][0]).toBeCloseTo(V * (now.t - timeOf(8)), 3); // the current frame is the last not after the time
  const spots = { truth: blockAt(now.t), left: [blockX(now.t) - BLOCK.width / 2, 1, -BLOCK.depth], right: [blockX(now.t) + BLOCK.width / 2, 1, -BLOCK.depth] };
  await expect
    .poll(async () => {
      const view = await look(page, spots, blockAt(now.t));
      return Math.abs(view.centre - view.columns.truth) / (view.columns.right - view.columns.left);
    }, { message: 'the red\'s middle with a history', timeout: 30000 })
    .toBeLessThan(0.05);
  await history(dialog).fill('0');
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(9)]);

  // Memory: the place as it was trained, floaters and all, and the ground's picture where the block was; nothing of the track.
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([]);
  await expect.poll(async () => isMagenta((await look(page, { ghost: GHOST_MIDDLE }, GHOST_MIDDLE)).colours.ghost), { timeout: 30000 }).toBe(true);
  expect(isGround((await look(page, { lower }, lower)).colours.lower)).toBe(true);
});

test('from a stand behind and above the camera, the place between the viewer and the frame does not hide the frame', async ({ page }) => {
  test.setTimeout(120_000);
  const dialog = await open(page);
  await dialog.getByRole('button', { name: 'Figures', exact: true }).click();
  await seek(dialog, STAND_T);
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(2)]);
  const block = STAND_AT;
  await hold(page, dialog, STAND, block);
  // The place's yellow patch stands between the viewer and the block's upper part: in Live the block is drawn over it, in Memory the patch is seen.
  const colour = async () => (await look(page, { block }, block)).colours.block;
  await expect.poll(async () => isRedish(await colour()), { message: 'Live: the block over the patch', timeout: 30000 }).toBe(true);
  await shot(dialog, `live-splat-view-from-a-stand-${BETWEEN.share}`);
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => isYellow(await colour()), { message: 'Memory: the patch', timeout: 30000 }).toBe(true);
});

test('the Points view draws the track as sheets over its points, and says so', async ({ page }) => {
  const dialog = await open(page);
  await expect.poll(async () => (await present(page))?.mode, { timeout: 30000 }).toBe('splats');
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Points', exact: true }).click();
  await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await seek(dialog, 2);
  await expect.poll(async () => present(page), { timeout: 30000 }).toMatchObject({ mode: 'sheet', alive: [key(4)] });
});

test('a frame that cannot be built is skipped and the one before stays on show; only frames that keep failing turn Live to sheets', async ({ page }) => {
  test.setTimeout(120_000);
  // One bad picture (frame 3): tried, given up, and the frame before it stays, moving its block on; the next frame is drawn as splats.
  let dialog = await open(page, [3]);
  await seek(dialog, 1.0);
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(2)]);
  await seek(dialog, 1.5);
  await page.waitForTimeout(3000); // its tries (LOAD_TRIES, RETRY_AFTER_MS)
  const held = (await present(page))!;
  expect(held).toMatchObject({ mode: 'splats', alive: [key(2)] });
  expect(held.offsets[String(BLOCK_ID)][0]).toBeCloseTo(V * (held.t - timeOf(2)), 3);
  await seek(dialog, 2.0);
  await expect.poll(async () => present(page), { timeout: 30000 }).toMatchObject({ mode: 'splats', alive: [key(4)] });
  // Three bad pictures in a row (frames 3, 4 and 5): this track's frames cannot be made splats here; Live draws them as sheets.
  dialog = await open(page, [3, 4, 5]);
  await seek(dialog, 1.4);
  await page.waitForTimeout(3000);
  await seek(dialog, 2.2);
  await expect.poll(async () => (await present(page))?.mode, { timeout: 30000 }).toBe('sheet');
  await seek(dialog, 3.0);
  await expect.poll(async () => present(page), { timeout: 30000 }).toMatchObject({ mode: 'sheet', alive: [key(6)], splats: 0 });
});

test('the day view\'s scan stage plays the scan\'s Live inside its span, with no earlier frame, and the place outside it', async ({ page }) => {
  test.setTimeout(180_000);
  await servePresent(page, folder);
  await page.goto(`/?date=${DAY}`);
  const stage = page.getByRole('main', { name: 'Diorama' });
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  const scan = stage.getByTestId('scan-stage');
  await expect(scan).toHaveAttribute('data-state', 'ready');
  await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await expect(stage.getByTestId('scan-caption')).toContainText('trained splat');
  // The scan's own card puts the playhead at its start (to the timeline's thousandth of an hour: 0.4 s before it): the place, no Live.
  await page.getByRole('button', { name: /^\d\d:\d\d LiDAR scan$/ }).first().click();
  await expect(scan).toHaveAttribute('data-live', 'false');
  await expect(stage.getByTestId('scan-caption')).toContainText('outside the scan');
  // Playing the day enters the scan: Live, one frame of the track at a time, as splats, never an earlier one with it, and never none while the
  // video is inside the track (a frame that is not built yet leaves the one before on show).
  await page.getByRole('button', { name: 'Play the day' }).click();
  await expect(scan).toHaveAttribute('data-live', 'true', { timeout: 15000 });
  await expect(stage.getByText('Live · depth estimate')).toBeVisible();
  await expect.poll(async () => (await present(page))?.alive.length, { timeout: 30000 }).toBe(1);
  const playing: PresentStatus[] = [];
  for (let n = 0; n < 8; n++) {
    playing.push((await present(page))!);
    await page.waitForTimeout(250);
  }
  await page.getByRole('button', { name: 'Pause playback' }).click();
  for (const status of playing) {
    expect(status.mode).toBe('splats');
    expect(status.alive.length, `at ${status.t} s: ${status.alive}`).toBe(1);
    expect(Math.abs(Number(status.alive[0].slice(1)) / 2 - status.t), `at ${status.t} s`).toBeLessThanOrEqual(1); // within the hold and the late hold (2 a second)
  }
  expect(new Set(playing.map((status) => status.t)).size, 'the video time moved while the day played').toBeGreaterThan(1);
  await page.waitForTimeout(1500);
  await shot(scan, 'day-view-scan-stage-live');
  // Five minutes on, past the scan: the place again.
  const timeline = page.getByRole('slider', { name: 'Time of day' });
  await timeline.focus();
  await page.keyboard.press('ArrowRight');
  await expect(scan).toHaveAttribute('data-live', 'false');
  await expect(stage.getByText('Live · depth estimate')).toHaveCount(0);
  await expect.poll(async () => present(page), { timeout: 30000 }).toMatchObject({ alive: [] });
});

test('where the worker cannot start, the page builds the frames and Live draws them as before', async ({ page }) => {
  test.setTimeout(120_000);
  // The worker's script does not load: the builder lets the worker go and builds its frames, and every later one, on the page.
  let asked = 0;
  await page.route(/presentBuild\.worker/, (route) => {
    asked += 1;
    return route.fulfill({ status: 404, body: '' });
  });
  const dialog = await open(page);
  await seek(dialog, 1.0);
  await expect.poll(async () => (await present(page))?.alive, { timeout: 30000 }).toEqual([key(2)]);
  const movers = depthFiles(2).mask.reduce((sum, value) => sum + value, 0);
  expect(await present(page)).toMatchObject({ mode: 'splats', splats: DEPTH.w * DEPTH.h - movers, builder: 'page' });
  expect(asked).toBeGreaterThan(0);
  await seek(dialog, 2.0);
  await expect.poll(async () => present(page), { timeout: 30000 }).toMatchObject({ mode: 'splats', alive: [key(4)], builder: 'page' });
});

interface TraceEvent { name: string; cat?: string; ph: string; pid: number; tid: number; ts: number; dur?: number; args?: { name?: string } }

/** The milliseconds each of ``count`` frames marked ``<tag>-<k>-start`` and ``-end`` (``fixtures/presentBuilds.ts``) took of the page's thread
 *  (``CrRendererMain``) and of the worker's (``DedicatedWorker thread``): the time of their top-level tasks (``RunTask``) between the marks. */
function threadMs(events: TraceEvent[], tag: string, count: number): { main: number[]; worker: number[] } {
  const marks = new Map(events.filter((e) => e.cat?.includes('blink.user_timing') && e.name.startsWith(`${tag}-`)).map((e) => [e.name, e]));
  const pid = marks.get(`${tag}-0-start`)!.pid;
  const thread = (name: string) => events.find((e) => e.ph === 'M' && e.name === 'thread_name' && e.pid === pid && e.args?.name === name)?.tid;
  const tasks = (tid: number | undefined) => events.filter((e) => e.pid === pid && e.tid === tid && e.ph === 'X' && e.name === 'RunTask');
  const [main, worker] = [tasks(thread('CrRendererMain')), tasks(thread('DedicatedWorker thread'))];
  const within = (list: TraceEvent[], a: number, b: number) => list.reduce((sum, e) => sum + Math.max(0, Math.min(b, e.ts + (e.dur ?? 0)) - Math.max(a, e.ts)), 0) / 1000;
  const out = { main: [] as number[], worker: [] as number[] };
  for (let k = 0; k < count; k++) {
    const [a, b] = [marks.get(`${tag}-${k}-start`)!.ts, marks.get(`${tag}-${k}-end`)!.ts];
    out.main.push(within(main, a, b));
    out.worker.push(within(worker, a, b));
  }
  return out;
}

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2;
};

test('the worker builds the arrays the page builds, word for word, and leaves the page\'s thread the meshes to make', async ({ page, browser }, testInfo) => {
  test.setTimeout(180_000);
  await servePresent(page, folder);
  await page.goto('/e2e/fixtures/scene-lifecycle.html'); // a page of the viewer's that draws nothing
  await page.waitForFunction(() => (window as unknown as { sceneProfile?: unknown }).sceneProfile);
  const url = `/api/vault/${DAY}/moments/${MOMENT}/track/frames.json`;
  const frames = FRAMES_JSON.frames;
  const build = (where: 'worker' | 'page', tag: string) =>
    page.evaluate(async ({ where, url, frames, tag }) => (await import('/e2e/fixtures/presentBuilds.ts')).buildFrames(where, url, frames, tag), { where, url, frames, tag });
  // Once each first, untimed: the modules, the worker's start, the first compilations.
  expect(await build('worker', 'warm-worker')).toBe('worker');
  await build('page', 'warm-page');
  await browser.startTracing(page, { categories: ['disabled-by-default-devtools.timeline', 'blink.user_timing'] });
  await build('page', 'page');
  await build('worker', 'worker');
  const events = (JSON.parse((await browser.stopTracing()).toString()) as { traceEvents: TraceEvent[] }).traceEvents;
  expect(await page.evaluate(async () => (await import('/e2e/fixtures/presentBuilds.ts')).differences('page', 'worker'))).toEqual([]);

  const [onPage, inWorker] = [threadMs(events, 'page', frames.length), threadMs(events, 'worker', frames.length)];
  const line = (ms: number[]) => `median ${median(ms).toFixed(2)} ms (${ms.map((v) => v.toFixed(1)).join(' ')})`;
  const report = [
    `${frames.length} frames of ${DEPTH.w} x ${DEPTH.h} samples, built and made meshes one after another`,
    `on the page: page's thread ${line(onPage.main)}`,
    `in the worker: page's thread ${line(inWorker.main)}; worker's thread ${line(inWorker.worker)}`,
  ].join('\n');
  console.log(report);
  await testInfo.attach('main-thread ms per present frame', { body: report, contentType: 'text/plain' });
  expect(median(inWorker.main)).toBeLessThan(median(onPage.main));
  expect(median(inWorker.worker)).toBeGreaterThan(0);
});
