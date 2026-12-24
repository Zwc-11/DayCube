import { test, expect, type Locator, type Page } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { DAY, MOMENT } from './fixtures/scanScene';
import { TOLERANCE, away, drawnAt, flatQuadsGlb, halvesJpeg, srgb } from './fixtures/meshView';
import { EYE as FRAME_EYE, IMAGINED, IMAGINED_ENTRY, IMAGINED_POINTS, key, makePresentFolder, servePresent, type PresentFolder } from './fixtures/present';

// The Imagined layer (docs/imagined.md): what a model painted where a video's scan saw nothing, drawn in the mesh view
// under the real picture once the person switches it on, with its badge, and a fly-through. The API is mocked: the e2e vault's scan moment is
// answered as one that has a mesh, and the layer, its clip and its imagine job are what each test says.

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;
const BACKGROUND = [11, 13, 16]; // the mesh view's clear colour
const GROUND = [0.3, 0.34, 0.3]; // the mesh's one quad, linear
const PAINT_EXACT = 6; // painted colours are written as they are: only the canvas's rounding

// The phone stands 8 m up and 8 m back, looking at the ground 4 m beyond the middle, and does not move.
const EYE = [0, 8, 8];
const AHEAD = [0, -8, -12].map((v) => v / Math.hypot(8, 12));
const TIMES = Array.from({ length: 100 }, (_, k) => k * 0.1);
const CAMERAS = { t: TIMES, position: TIMES.map(() => EYE), forward: TIMES.map(() => AHEAD), up: TIMES.map(() => [0, 1, 0]), fov_long_deg: 60, fov_short_deg: 45 };
const MESH = {
  status: 'made', file: 'mesh/scene.glb', triangles: 2, vertices: 4, voxel_m: 0.04,
  bounds: { min: [-6, 0, -8], max: [6, 0.3, 4] }, check: { points: 100, median_m: 0.012, p90_m: 0.03 },
};

/** The mesh's frames, each a flat picture hanging over the ground and looking straight down at a square of it, as wide as it
 * is high (up in the picture is -z): ``over`` the patch that lies on the ground, 6 m up, so that the patch is inside the
 * picture's inner four fifths where its colour is unmixed; and ``beside``, 4 m up over ground at x = 3.5 that the patch
 * does not reach. */
const FRAMES = { none: [], over: [[0, 6, -2.5]], beside: [[3.5, 4, 3]] } as const;
const frame = ([x, y, z]: readonly number[], t: number) => ({ file: '000000.jpg', t, position: [x, y, z], forward: [0, -1, 0], up: [0, 0, -1], fx: 1, fy: 1, cx: 0.5, cy: 0.5 });
const RED = [235, 40, 40]; // the frames' colour

const VOXEL = 0.25;
const PAINTED = { beyond: [200, 40, 200], on: [40, 220, 60], above: [240, 150, 30] } as const;
const ABOVE_M = 0.5; // how far over the ground the third patch floats

/** The layer's points: three patches on a grid of one voxel, in the mesh's frame. Beyond the ground's far edge nothing of
 * the mesh stands in front of the first; the second lies on the ground, where the mesh is the nearer; the third floats
 * ``ABOVE_M`` over the ground, farther in front of it than the pull back. */
function pointsFile(): { file: Buffer; count: number } {
  const points: number[][] = [];
  const patch = (z: [number, number], y: number, [r, g, b]: readonly number[]) => {
    for (let x = -2; x <= 2; x += VOXEL) for (let at = z[0]; at <= z[1]; at += VOXEL) points.push([x, y, at, r, g, b]);
  };
  patch([-14, -10], 0, PAINTED.beyond);
  patch([-4, -1], 0, PAINTED.on);
  patch([2, 4], ABOVE_M, PAINTED.above);
  const file = Buffer.alloc(16 * points.length);
  points.forEach(([x, y, z, r, g, b], k) => {
    [x, y, z].forEach((v, axis) => file.writeFloatLE(v, 16 * k + 4 * axis));
    file.set([r, g, b, 0xab], 16 * k + 12); // the pad byte is not a colour
  });
  return { file, count: points.length };
}

const POINTS = pointsFile();
const GROUND_GLB = flatQuadsGlb([{ y: 0, x: [-6, 6], z: [-8, 4], colour: [...GROUND] as [number, number, number] }]);

/** A second of video: the fly-through, small. */
function clip(): Buffer {
  const made = spawnSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=c=0x335577:s=96x54:d=1:r=10', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4', '-'], { maxBuffer: 1 << 20 });
  if (made.status !== 0) throw new Error(`ffmpeg made no clip: ${made.stderr}`);
  return made.stdout;
}

interface Job { status: string; message: string; pct?: number; total?: number }

/** What the mocked API answers now, and what it was asked. */
interface Answers {
  /** The moment's ``imagined``: null for a moment without. */
  imagined: Record<string, unknown> | null;
  /** The latest imagine job, null for none. */
  job: Job | null;
  /** Which frames the mesh is coloured from: none, or one over the patch on the ground, or one beside it. */
  frames: keyof typeof FRAMES;
  asked: { moment: number; job: number; clip: number; points: number };
  /** When the imagine job was asked for, ``Date.now()``. */
  jobAt: number[];
}

/** A moment's ``imagined``, its files named in the moment's own folder ("imagined/points.bin") or as URLs ("/api/vault/..."). */
function layer(refs: 'folder' | 'url'): Record<string, unknown> {
  const named = (name: string) => (refs === 'folder' ? `imagined/${name}` : `${SCAN}/imagined/${name}`);
  return { points: named('points.bin'), count: POINTS.count, voxel_m: VOXEL, chase: named('chase.mp4'), painted_share: 0.662, made: '2026-11-28T10:00:00+00:00' };
}

/** The moment answered as a scan with a mesh and a standing camera, with ``answers.imagined``; the mesh, the layer's files
 * and the imagine job as ``answers`` says at the time. */
async function serve(page: Page, imagined: ReturnType<typeof layer> | null = layer('folder'), picture: Buffer | null = null): Promise<Answers> {
  const video = clip();
  const answers: Answers = { imagined, job: null, frames: 'none', asked: { moment: 0, job: 0, clip: 0, points: 0 }, jobAt: [] };
  await page.route(new RegExp(`/api/moment/${MOMENT}\\?`), async (route) => {
    answers.asked.moment += 1;
    const real = await (await route.fetch()).json();
    const frames = FRAMES[answers.frames].map((position, k) => frame(position, k));
    const index = { size: [128, 128], frames };
    await route.fulfill({
      json: {
        ...real,
        scene: { ...real.scene, mesh: frames.length ? { ...MESH, frames: { index: 'mesh/frames/index.json', count: frames.length, size: index.size, bytes: 1 } } : MESH },
        splat_cameras: CAMERAS,
        mesh_frames: frames.length ? index : undefined,
        imagined: answers.imagined,
      },
    });
  });
  await page.route(`**${SCAN}/mesh/frames/000000.jpg`, (route) => route.fulfill({ body: picture ?? Buffer.alloc(0), contentType: 'image/jpeg' }));
  await page.route(`**${SCAN}/mesh/scene.glb`, (route) => route.fulfill({ body: GROUND_GLB, contentType: 'model/gltf-binary' }));
  await page.route(`**${SCAN}/imagined/points.bin`, (route) => {
    answers.asked.points += 1;
    return route.fulfill({ body: POINTS.file, contentType: 'application/octet-stream' });
  });
  await page.route(`**${SCAN}/imagined/chase.mp4`, (route) => {
    answers.asked.clip += 1;
    return route.fulfill({ body: video, contentType: 'video/mp4' });
  });
  await page.route(new RegExp(`/api/jobs\\?kind=imagine&moment=${MOMENT}$`), (route) => {
    answers.asked.job += 1;
    answers.jobAt.push(Date.now());
    return route.fulfill({ json: answers.job });
  });
  return answers;
}

/** The browser remembers that the person switched the imagined on (``lib/imaginedSetting.ts``), until they switch it off. */
const rememberOn = (page: Page) => page.addInitScript(() => localStorage.getItem('daycube.imagined.v1') ?? localStorage.setItem('daycube.imagined.v1', 'on'));

/** Opens the scan's visit on the day's stage and waits for its mesh. */
async function openStage(page: Page) {
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  const stage = page.getByRole('main', { name: 'Diorama' });
  await expect(stage.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  return stage;
}

/** The colour on the canvas where each spot of the world is drawn. */
const colours = (page: Page, view = '[data-testid="scan-stage"] [data-testid="mesh-view"]') =>
  drawnAt(page, view, { beyond: [0, 0, -12], on: [0, 0, -2.5], above: [0, ABOVE_M, 3], bare: [0, 0, -6], beside: [3.5, 0, 2.5] });
/** How many pixels of the mesh view's canvas are ``colour`` (within the canvas's rounding): the count of what is drawn of a patch. */
const pixelsOf = (page: Page, colour: readonly number[]) =>
  page.evaluate((colour) => {
    const canvas = document.querySelector('[data-testid="scan-stage"] [data-testid="mesh-view"] canvas') as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    [copy.width, copy.height] = [canvas.width, canvas.height];
    const g = copy.getContext('2d')!;
    g.drawImage(canvas, 0, 0);
    const { data } = g.getImageData(0, 0, copy.width, copy.height);
    let n = 0;
    for (let i = 0; i < data.length; i += 4) if (Math.max(...colour.map((c, k) => Math.abs(data[i + k] - c))) <= 6) n++;
    return n;
  }, colour);
/** The canvas's pixels as one number (FNV-1a over them): two views drawn the same have the same. */
const canvasHash = (page: Page) =>
  page.evaluate(() => {
    const canvas = document.querySelector('[data-testid="scan-stage"] [data-testid="mesh-view"] canvas') as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    [copy.width, copy.height] = [canvas.width, canvas.height];
    const g = copy.getContext('2d')!;
    g.drawImage(canvas, 0, 0);
    let hash = 2166136261;
    for (const byte of g.getImageData(0, 0, copy.width, copy.height).data) hash = Math.imul(hash ^ byte, 16777619);
    return `${copy.width}x${copy.height}:${hash >>> 0}`;
  });
const drawn = (page: Page) => page.evaluate(() => (window as unknown as { __mesh: { imagined: number } }).__mesh.imagined);

test('a moment with imagined opens with its switch off and its points not asked for; switched on, they are drawn under the real picture with the badge', async ({ page }) => {
  const answers = await serve(page);
  const stage = await openStage(page);

  const toggle = stage.getByRole('button', { name: 'Imagined', exact: true });
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await expect(toggle).toHaveAttribute('title', 'Show what the video never saw (imagined)');
  await expect.poll(() => answers.asked.job).toBeGreaterThan(0); // the bar is in, and has asked what it asks
  await expect(stage.getByText(/^Imagined \d+%$/)).toHaveCount(0);
  expect(away((await colours(page)).beyond, BACKGROUND)).toBeLessThan(PAINT_EXACT);
  expect(away((await colours(page)).on, srgb(GROUND))).toBeLessThan(TOLERANCE);
  expect(await drawn(page)).toBe(0);
  expect(answers.asked.points).toBe(0);

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect(stage.getByText('Imagined 66%', { exact: true })).toBeVisible();
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);

  // Where nothing of the mesh is in front of a point, it is drawn in its painted colour; where the mesh is the nearer
  // (the points lie on its surface) the mesh's own pixels win; a point well in front of the mesh is over it.
  await expect.poll(async () => away((await colours(page)).beyond, PAINTED.beyond), { timeout: 30000 }).toBeLessThan(PAINT_EXACT);
  const seen = await colours(page);
  expect(away(seen.above, PAINTED.above), `above: ${seen.above}`).toBeLessThan(PAINT_EXACT);
  expect(away(seen.on, srgb(GROUND)), `on the ground: ${seen.on}`).toBeLessThan(TOLERANCE);
  expect(away(seen.on, PAINTED.on), `on the ground: ${seen.on}`).toBeGreaterThan(60);
  // Not a sliver of the patch on the ground shows anywhere, as a disc's far rim would where the ground is deeper than its centre.
  expect(await pixelsOf(page, PAINTED.on), 'pixels of the patch on the ground').toBe(0);
  expect(await pixelsOf(page, PAINTED.beyond), 'pixels of the patch beyond the ground').toBeGreaterThan(500);
});

test('the switch hides the points and the badge and shows them again, and both choices are remembered', async ({ page }) => {
  await serve(page);
  let stage = await openStage(page);
  let toggle = stage.getByRole('button', { name: 'Imagined', exact: true });
  await toggle.click();
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await expect(stage.getByText(/^Imagined \d+%$/)).toHaveCount(0);
  await expect.poll(() => drawn(page)).toBe(0);
  await expect.poll(async () => away((await colours(page)).beyond, BACKGROUND)).toBeLessThan(PAINT_EXACT);

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect(stage.getByText('Imagined 66%', { exact: true })).toBeVisible();
  await expect.poll(() => drawn(page)).toBe(POINTS.count);
  await expect.poll(async () => away((await colours(page)).beyond, PAINTED.beyond)).toBeLessThan(PAINT_EXACT);

  // The page opened again has it on, without a click; and, switched off, off.
  for (const [pressed, count] of [['true', POINTS.count], ['false', 0]] as const) {
    if (pressed === 'false') await toggle.click();
    stage = await openStage(page);
    toggle = stage.getByRole('button', { name: 'Imagined', exact: true });
    await expect(toggle).toHaveAttribute('aria-pressed', pressed);
    await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(count);
  }
});

test('with storage that cannot be read the layer is off, and the switch works for the visit', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(window, 'localStorage', { get: () => { throw new DOMException('blocked', 'SecurityError'); } }));
  await serve(page);
  const stage = await openStage(page);
  const toggle = stage.getByRole('button', { name: 'Imagined', exact: true });
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);
});

test('where no frame covers the mesh the layer shows through it, where a frame covers it the frame wins, and with the layer off the picture is the old one', async ({ page }) => {
  test.setTimeout(120_000);
  await rememberOn(page);
  const answers = await serve(page, layer('folder'), await halvesJpeg(page, [RED, RED], 'rows'));
  answers.frames = 'beside';
  let stage = await openStage(page);
  const toggle = stage.getByRole('button', { name: 'Imagined', exact: true });
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);

  // The frame beside the patch colours the ground under it: its picture, and it hides what is painted behind. No frame covers
  // the patch on the ground, so there the mesh is not drawn and the painted patch is seen; and nothing is painted behind the
  // bare ground between, which is left to the background.
  await expect.poll(async () => away((await colours(page)).beside, RED), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  let seen = await colours(page);
  expect(away(seen.on, PAINTED.on), `patch no frame covers: ${seen.on}`).toBeLessThan(PAINT_EXACT);
  expect(away(seen.bare, BACKGROUND), `bare ground no frame covers: ${seen.bare}`).toBeLessThan(PAINT_EXACT);
  expect(await pixelsOf(page, PAINTED.on), 'pixels of the patch on the ground').toBeGreaterThan(500);
  const shown = await canvasHash(page);

  // The switch off gives the mesh its vertex colours back where no frame covers it, and the frame's picture stays.
  await toggle.click();
  await expect.poll(async () => away((await colours(page)).bare, srgb(GROUND))).toBeLessThan(TOLERANCE);
  seen = await colours(page);
  expect(away(seen.on, srgb(GROUND)), `patch, layer off: ${seen.on}`).toBeLessThan(TOLERANCE);
  expect(away(seen.beside, RED), `frame, layer off: ${seen.beside}`).toBeLessThan(TOLERANCE);
  expect(await pixelsOf(page, PAINTED.on)).toBe(0);
  const off = await canvasHash(page);
  expect(off).not.toBe(shown);

  // And it is the picture of a moment that has no layer, pixel for pixel.
  answers.imagined = null;
  stage = await openStage(page);
  await expect.poll(async () => away((await colours(page)).beside, RED), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
  expect(await canvasHash(page)).toBe(off);

  // With the frame over the patch instead, the patch is covered, and the frame's colour is what is seen of it.
  answers.imagined = layer('folder');
  answers.frames = 'over';
  stage = await openStage(page);
  await stage.getByRole('button', { name: 'Imagined', exact: true }).click();
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);
  await expect.poll(async () => away((await colours(page)).on, RED), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  seen = await colours(page);
  expect(away(seen.bare, BACKGROUND), `bare ground no frame covers: ${seen.bare}`).toBeLessThan(PAINT_EXACT);
  expect(await pixelsOf(page, PAINTED.on), 'pixels of the patch a frame covers').toBe(0);
  expect(away(seen.beyond, PAINTED.beyond)).toBeLessThan(PAINT_EXACT);
});

test('the fly-through button opens the clip with its line, and Escape closes the clip only', async ({ page }) => {
  const answers = await serve(page, layer('url'));
  const stage = await openStage(page);

  // On the stage, the clip is the only dialog.
  await stage.getByRole('button', { name: 'Fly-through' }).click();
  const clip = page.getByRole('dialog', { name: 'Imagined fly-through' });
  await expect(clip.locator('video')).toHaveAttribute('src', `${SCAN}/imagined/chase.mp4`);
  await expect(clip.getByText('Painted by a model where the video saw nothing', { exact: true })).toBeVisible();
  await expect.poll(() => clip.locator('video').evaluate((v: HTMLVideoElement) => v.duration), { timeout: 15000 }).toBeGreaterThan(0.5);
  expect(answers.asked.clip).toBeGreaterThan(0);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);

  // Over the moment's own dialog, Escape closes the clip and leaves the moment.
  await stage.getByRole('button', { name: 'Video and scenes' }).click();
  const moment = page.getByRole('dialog').first();
  await expect(moment.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await moment.getByRole('button', { name: 'Fly-through' }).click();
  await expect(page.getByRole('dialog', { name: 'Imagined fly-through' })).toBeVisible();
  await expect(page.getByRole('dialog')).toHaveCount(2);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(1);
  await expect(moment.getByTestId('mesh-view')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  // The stage reads the scan again as the dialog goes: the test ends with nothing asked and unanswered.
  await expect(stage.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await expect(stage.getByRole('button', { name: 'Fly-through' })).toBeVisible();
});

test('a moment without imagined shows no switch, badge or fly-through', async ({ page }) => {
  const answers = await serve(page, null);
  const stage = await openStage(page);
  await expect.poll(() => answers.asked.job).toBeGreaterThan(0); // the job was asked for, and there is none
  await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
  await expect(stage.getByRole('button', { name: 'Fly-through' })).toHaveCount(0);
  await expect(stage.locator('.splat').getByText(/Imagin/)).toHaveCount(0);
  expect(await drawn(page)).toBe(0);
  // The mesh itself is drawn, so that none of this is for want of a view.
  expect(away((await colours(page)).on, srgb(GROUND))).toBeLessThan(TOLERANCE);
});

test('a running imagine job shows how far it is, polls every two seconds until it ends, and completion reloads the moment', async ({ page }) => {
  test.setTimeout(90_000);
  await rememberOn(page);
  const answers = await serve(page, null);
  answers.job = { status: 'queued', message: 'Queued', pct: 0 };
  const stage = await openStage(page);
  const status = stage.getByRole('status').filter({ hasText: 'Imagining' });
  const mesh = await page.evaluateHandle(() => (window as unknown as { __mesh: unknown }).__mesh);

  // Queued is not running: no status, and the job is still asked after.
  await expect.poll(() => answers.asked.job, { timeout: 10000 }).toBeGreaterThan(1);
  await expect(status).toHaveCount(0);

  answers.job = { status: 'running', message: 'Imagining what the video did not see 3 of 30', pct: 10, total: 30 };
  await expect(status).toHaveText('Imagining… 3 of 30', { timeout: 10000 });
  answers.job = { status: 'running', message: 'Imagining what the video did not see 12 of 30', pct: 40, total: 30 };
  await expect(status).toHaveText('Imagining… 12 of 30', { timeout: 10000 });
  await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0); // nothing painted yet
  // The first two answers are the development build's double mount: the first of its two views is dropped at once.
  await expect.poll(() => answers.asked.job, { timeout: 10000 }).toBeGreaterThan(5);
  const asked = answers.jobAt.slice(2);
  const gaps = asked.slice(1).map((at, k) => at - asked[k]);
  for (const gap of gaps) expect(gap, `the job was asked for ${gaps} ms apart`).toBeGreaterThan(1800);
  for (const gap of gaps) expect(gap).toBeLessThan(2800);

  // It ends, and the moment has its layer: read again, once.
  const read = answers.asked.moment;
  answers.job = { status: 'complete', message: 'Imagined', pct: 100, total: 30 };
  answers.imagined = layer('folder');
  await expect(status).toHaveCount(0, { timeout: 10000 });
  await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(stage.getByText('Imagined 66%', { exact: true })).toBeVisible();
  await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);
  expect(answers.asked.moment).toBe(read + 1);
  // The mesh view stayed: the layer came into it, it was not rebuilt for it.
  expect(await page.evaluate((was) => (window as unknown as { __mesh: unknown }).__mesh === was, mesh)).toBe(true);

  // And the polling ended with the job.
  const ended = answers.asked.job;
  await page.waitForTimeout(4500);
  expect(answers.asked.job).toBe(ended);
});

// The imagined part of a trained splat (docs/imagined.md, "The imagined world"): a training that used painted views writes the splats no real
// frame saw in a file of their own, which the Splat view draws in the place's own pass, under its badge, once the Mesh view's switch is on; the
// day's stage goes by the same choice and has no switch; Live's present is drawn over both. The API is mocked as in present.spec.ts, the scan's trained
// splat with the cyan patch of fixtures/present.ts as its imagined part, or with none.
test.describe('the imagined part of a trained splat', () => {
  let folder: PresentFolder;
  test.beforeAll(async () => {
    test.setTimeout(120_000);
    folder = await makePresentFolder();
  });
  test.afterAll(() => folder?.dispose());

  const PATCH = [(IMAGINED.x[0] + IMAGINED.x[1]) / 2, (IMAGINED.y[0] + IMAGINED.y[1]) / 2, IMAGINED.z] as const;
  const DIALOG_VIEW = '[role="dialog"] [data-testid="splat-view"]';
  const STAGE_VIEW = '[data-testid="scan-stage"] [data-testid="splat-view"]';
  const isCyan = (c: number[]) => c[1] > 150 && c[2] > 150 && c[0] < 110;
  /** The place's own wall (fixtures/present.ts ``PLACE_WALL``): green. */
  const isPlace = (c: number[]) => c[1] > c[0] + 40 && c[1] > c[2] + 40;
  /** The frames' wall, which Live draws over the place: blue. */
  const isLiveWall = (c: number[]) => c[2] > c[0] + 30 && c[2] > c[1] + 30;
  const patchAt = async (page: Page, view: string) => (await drawnAt(page, view, { patch: PATCH }, '__splat')).patch;
  const imaginedDrawn = (page: Page) => page.evaluate(() => (window as unknown as { __splat: { imaginedDrawn: number } }).__splat.imaginedDrawn);
  const present = (page: Page) => page.evaluate(() => (window as unknown as { __present?: { alive: string[] } }).__present?.alive ?? null);
  const pick = (dialog: Locator, name: 'Live' | 'Memory') => dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name, exact: true });

  /** The scan's dialog on its Splat view, in Memory, the camera held where the frames' camera stands, looking the way it looked. */
  async function openHeld(page: Page): Promise<Locator> {
    await page.goto(`/?date=${DAY}`);
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await pick(dialog, 'Memory').click();
    const box = (await dialog.getByTestId('splat-view').boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2); // stops following
    await page.evaluate((eye) => {
      const v = (window as any).__splat;
      v.camera.position.set(...eye);
      v.controls.target.set(eye[0], eye[1], eye[2] - 4);
      v.controls.update();
      v.touch(3000);
    }, [...FRAME_EYE]);
    return dialog;
  }

  /** The dialog's canvas as one number (FNV-1a over its pixels), once the view has stopped drawing. */
  async function settledHash(page: Page): Promise<string> {
    let frames = -1;
    await expect.poll(async () => {
      const now = await page.evaluate(() => (window as any).__splat.frames as number);
      const still = now === frames;
      frames = now;
      return still;
    }, { timeout: 30000, intervals: [1000] }).toBe(true);
    return page.evaluate((view) => {
      const canvas = document.querySelector(`${view} canvas`) as HTMLCanvasElement;
      const copy = document.createElement('canvas');
      [copy.width, copy.height] = [canvas.width, canvas.height];
      const g = copy.getContext('2d')!;
      g.drawImage(canvas, 0, 0);
      let hash = 2166136261;
      for (const byte of g.getImageData(0, 0, copy.width, copy.height).data) hash = Math.imul(hash ^ byte, 16777619);
      return `${copy.width}x${copy.height}:${hash >>> 0}`;
    }, DIALOG_VIEW);
  }

  test('in the Splat view it is off and not asked for until switched on; then drawn with the place under its badge, and Live is drawn over it', async ({ page }) => {
    test.setTimeout(180_000);
    const asked = await servePresent(page, folder, { imagined: IMAGINED_ENTRY });
    const dialog = await openHeld(page);
    const toggle = dialog.getByRole('button', { name: 'Imagined', exact: true });
    await expect(toggle).toHaveAttribute('aria-pressed', 'false');
    await expect(toggle).toHaveAttribute('title', 'Show what the video never saw (imagined)');
    await expect.poll(async () => isPlace(await patchAt(page, DIALOG_VIEW)), { message: 'the place behind the patch, off', timeout: 30000 }).toBe(true);
    await expect(dialog.getByText(/^Imagined \d+%$/)).toHaveCount(0);
    expect(await imaginedDrawn(page)).toBe(0);
    const off = await settledHash(page);
    expect(asked.imagined).toBe(0);

    await toggle.click();
    await expect(toggle).toHaveAttribute('aria-pressed', 'true');
    await expect(dialog.getByText('Imagined 41%', { exact: true })).toBeVisible();
    await expect.poll(() => imaginedDrawn(page), { timeout: 30000 }).toBe(IMAGINED_POINTS.length);
    expect(asked.imagined).toBeGreaterThan(0);
    await expect.poll(async () => isCyan(await patchAt(page, DIALOG_VIEW)), { message: 'the imagined patch, on', timeout: 30000 }).toBe(true);

    await toggle.click();
    await expect(toggle).toHaveAttribute('aria-pressed', 'false');
    await expect(dialog.getByText(/^Imagined \d+%$/)).toHaveCount(0);
    expect(await imaginedDrawn(page)).toBe(0);
    await expect.poll(async () => isPlace(await patchAt(page, DIALOG_VIEW)), { message: 'the place behind the patch, off again', timeout: 30000 }).toBe(true);
    expect(await settledHash(page)).toBe(off);

    await toggle.click();
    await expect(dialog.getByText('Imagined 41%', { exact: true })).toBeVisible();
    await expect.poll(() => imaginedDrawn(page)).toBe(IMAGINED_POINTS.length);
    await expect.poll(async () => isCyan(await patchAt(page, DIALOG_VIEW)), { message: 'the imagined patch, on again', timeout: 30000 }).toBe(true);

    // Live: the frame alive is drawn over the place and its imagined part, which stays shown under its badge.
    await pick(dialog, 'Live').click();
    await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 1; });
    await expect.poll(() => present(page), { timeout: 30000 }).toEqual([key(2)]);
    await expect.poll(async () => isLiveWall(await patchAt(page, DIALOG_VIEW)), { message: 'Live over the patch', timeout: 30000 }).toBe(true);
    await expect(dialog.getByText('Imagined 41%', { exact: true })).toBeVisible();

    // A trained splat without the entry: no switch, no badge, its file never asked for, and the very picture of the part switched off.
    const none = await servePresent(page, folder);
    const plain = await openHeld(page);
    await expect.poll(async () => isPlace(await patchAt(page, DIALOG_VIEW)), { timeout: 30000 }).toBe(true);
    await expect(plain.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
    await expect(page.getByText(/^Imagined \d+%$/)).toHaveCount(0);
    expect(await imaginedDrawn(page)).toBe(0);
    expect(none.imagined).toBe(0);
    expect(await settledHash(page)).toBe(off);
  });

  // With no share nothing generated could be drawn with its badge's number; with no splats there is nothing to draw, and no badge either.
  for (const [what, imagined] of [['no share', { file: IMAGINED_ENTRY.file, splats: IMAGINED_ENTRY.splats }], ['no splats', { ...IMAGINED_ENTRY, splats: 0 }]] as const) {
    test(`an entry with ${what} is not drawn: no switch, no badge, its file not asked for`, async ({ page }) => {
      test.setTimeout(90_000);
      const asked = await servePresent(page, folder, { imagined });
      const dialog = await openHeld(page);
      await expect.poll(async () => isPlace(await patchAt(page, DIALOG_VIEW)), { timeout: 30000 }).toBe(true);
      await expect(dialog.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
      await expect(page.getByText(/^Imagined \d+%$/)).toHaveCount(0);
      expect(await imaginedDrawn(page)).toBe(0);
      expect(asked.imagined).toBe(0);
    });
  }

  test("one choice for every view: switched on in the dialog's Splat view it is on in its Mesh view and on the day's stage, which has no switch, and after a reload", async ({ page }) => {
    test.setTimeout(240_000);
    const points = { asked: 0 };
    await page.route('**/imagined/points.bin', (route) => {
      points.asked += 1;
      return route.fulfill({ body: POINTS.file, contentType: 'application/octet-stream' });
    });
    const asked = await servePresent(page, folder, { imagined: IMAGINED_ENTRY, moment: { imagined: layer('folder') } });
    await page.route(new RegExp(`/api/jobs\\?kind=imagine&moment=${MOMENT}$`), (route) => route.fulfill({ json: null }));
    const stage = page.getByRole('main', { name: 'Diorama' });
    /** The day's stage at the place: the scan's own card puts the playhead just before it, and the camera stands where the frames' did. */
    const openPlace = async () => {
      await page.goto(`/?date=${DAY}`);
      await page.getByRole('button', { name: /Outdoors/ }).first().click();
      await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
      await page.getByRole('button', { name: /^\d\d:\d\d LiDAR scan$/ }).first().click();
      await expect(stage.getByTestId('scan-stage')).toHaveAttribute('data-live', 'false');
    };
    const isDrawn = async () => {
      await expect(stage.getByText('Imagined 41%', { exact: true })).toBeVisible({ timeout: 30000 });
      await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
      await expect.poll(async () => isCyan(await patchAt(page, STAGE_VIEW)), { message: 'the imagined patch on the stage', timeout: 30000 }).toBe(true);
    };

    // Off: the stage draws the place alone, and asks for nothing imagined.
    await openPlace();
    await expect.poll(async () => isPlace(await patchAt(page, STAGE_VIEW)), { message: 'the place on the stage', timeout: 30000 }).toBe(true);
    await expect(stage.getByText(/^Imagined \d+%$/)).toHaveCount(0);
    await expect(stage.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);
    expect(await imaginedDrawn(page)).toBe(0);
    expect(asked.imagined).toBe(0);

    // On in the dialog's Splat view: on in its Mesh view, without a click there.
    await stage.getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await dialog.getByRole('button', { name: 'Imagined', exact: true }).click();
    await dialog.getByRole('button', { name: 'Mesh', exact: true }).click();
    await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await expect(dialog.getByRole('button', { name: 'Imagined', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await expect(dialog.getByText('Imagined 66%', { exact: true })).toBeVisible();
    await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(POINTS.count);
    expect(points.asked).toBeGreaterThan(0);

    // And on the stage, and there again after a reload.
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(stage.getByText('Imagined 41%', { exact: true })).toBeVisible({ timeout: 30000 });
    await openPlace();
    await isDrawn();
    await expect.poll(() => imaginedDrawn(page), { timeout: 30000 }).toBe(IMAGINED_POINTS.length);
  });
});
