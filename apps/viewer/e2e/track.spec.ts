import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { standUnit, standView } from '../src/lib/meshStand';
import { TOLERANCE, away, drawnAt } from './fixtures/meshView';
import { ALL_SAMPLES, MARKERS, PLANE_M, RETRIED_JOB, VIDEO_S, key, makeTrackFolder, moverColour, serveTrack, staticColour, stillSamples, type TrackFolder } from './fixtures/track';

// The 3D that plays with the video (components/live/TrackLayer.tsx, lib/trackPlayer.ts): in a recorded moment's dialog the inset
// video is the clock, and the scan's view draws the track's frame at its time, with the history behind it. The API is mocked:
// the e2e vault's scan moment is answered as one with a mesh, a point scene and a small synthetic track (fixtures/track.ts): a plane 2 m
// from a camera that walks along -z at 1 m/s, each frame in its own colours, with a patch of it marked as moved.

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;
const BACKGROUND = [11, 13, 16]; // the mesh view's clear colour
const HISTORY_S = 3;

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());

interface TrackStatus { frame: string | null; t: number; drawnFrames: number; drawnPoints: number }
const status = (page: Page) => page.evaluate(() => ((window as unknown as { __track?: TrackStatus }).__track ?? null));

/** Opens the scan's dialog on its Points view or its Mesh view and waits for the view. */
async function open(page: Page, view: 'points' | 'mesh'): Promise<Locator> {
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  if (view === 'mesh') await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
  await expect(dialog.getByTestId(view === 'mesh' ? 'mesh-view' : 'splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  return dialog;
}

/** The inset video goes to ``t`` seconds, as a seek or the controls' scrub does. */
const seek = (dialog: Locator, t: number) => dialog.locator('video').evaluate((v: HTMLVideoElement, t) => { v.currentTime = t; }, t);
const history = (dialog: Locator) => dialog.getByLabel('History');
const layer = (dialog: Locator, name: 'Live' | 'Memory') => dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name, exact: true });

test('the inset plays the track\'s whole video, and playing, pausing and seeking it move the 3D to the frame at that time', async ({ page }) => {
  const answers = await serveTrack(page, folder);
  const dialog = await open(page, 'points');
  const video = dialog.locator('video');

  // The track's own video, not the vault's keyframes-only copy; the 3D is at 0 before the video has been played.
  await expect(video).toHaveAttribute('src', `${SCAN}/full.mp4`);
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.duration), { timeout: 15000 }).toBeCloseTo(VIDEO_S, 0);
  expect(await video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBe(0);
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(0), t: 0 });
  expect(answers.asked.get('frames.json')).toBeGreaterThan(0);

  // Seeking, paused: the frame at that time (the last frame not after it).
  for (const [t, k] of [[2, 20], [1.55, 15], [4.99, 49], [0.04, 0], [3, 30]] as const) {
    await seek(dialog, t);
    await expect.poll(() => status(page), { message: `seeking to ${t} s`, timeout: 15000 }).toMatchObject({ frame: key(k) });
  }
  expect((await status(page))!.drawnFrames).toBe(1); // no history until it is asked for: the frame at the time alone, whole
  expect((await status(page))!.drawnPoints).toBe(ALL_SAMPLES);

  // Playing: the frame follows the video as it runs, at each time one that the time is in (the clock is the picture on show: up to a video frame behind).
  await seek(dialog, 1);
  await expect.poll(() => status(page)).toMatchObject({ frame: key(10) });
  await video.evaluate((v: HTMLVideoElement) => v.play());
  await expect.poll(async () => (await status(page))!.t, { timeout: 15000 }).toBeGreaterThan(1.6);
  for (let n = 0; n < 4; n++) {
    const read = await page.evaluate(() => ({ now: document.querySelector<HTMLVideoElement>('[role="dialog"] video')!.currentTime, track: (window as unknown as { __track: TrackStatus }).__track }));
    expect(Math.abs(read.track.t - read.now), `the 3D's time ${read.track.t} against the video's ${read.now}`).toBeLessThan(0.3);
    if (read.track.frame) expect(Number(read.track.frame.slice(1))).toBeLessThanOrEqual(Math.floor((read.track.t + 1e-6) * 10));
    await page.waitForTimeout(200);
  }

  // Paused: it holds, at the frame of the time it stopped at.
  await video.evaluate((v: HTMLVideoElement) => v.pause());
  await page.waitForTimeout(500);
  const held = await status(page);
  const stopped = await video.evaluate((v: HTMLVideoElement) => v.currentTime);
  await expect.poll(() => status(page).then((s) => s!.frame)).toBe(key(Math.floor((held!.t + 1e-6) * 10)));
  await page.waitForTimeout(400);
  expect(await status(page)).toMatchObject({ frame: held!.frame, t: held!.t });
  expect(Math.abs(held!.t - stopped)).toBeLessThan(0.15);
});

test('history starts at 0, which draws one frame; 3 s draw the frames within 3 s, and what moved comes from the current frame alone', async ({ page }) => {
  const answers = await serveTrack(page, folder, { movers: true });
  const dialog = await open(page, 'mesh');
  await seek(dialog, 3);
  const slider = history(dialog);
  await expect(slider).toBeVisible();
  // From nothing to the track's own history, 3 s; it starts at nothing (request 78: the replay draws its own time alone).
  await expect(slider).toHaveAttribute('min', '0');
  await expect(slider).toHaveAttribute('max', String(HISTORY_S));
  await expect(slider).toHaveValue('0');
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(30), drawnFrames: 1, drawnPoints: ALL_SAMPLES });

  // 3.0 - 3 s < t <= 3.0: frames 1 to 30, the 30th at the time. What moved is in that one's points, and in no other's.
  const still = stillSamples(true);
  expect(still).toBeLessThan(ALL_SAMPLES); // the mover patch's samples are on no still triangle
  await slider.fill(String(HISTORY_S));
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(30), drawnFrames: 30, drawnPoints: ALL_SAMPLES + 29 * still });

  // History 0: the frame at the time alone, all of its pixels, what moved too.
  await slider.fill('0');
  await expect.poll(() => status(page)).toMatchObject({ frame: key(30), drawnFrames: 1, drawnPoints: ALL_SAMPLES });
  await slider.fill('1');
  await expect.poll(() => status(page)).toMatchObject({ drawnFrames: 10, drawnPoints: ALL_SAMPLES + 9 * still }); // 2.0 < t <= 3.0
  await slider.fill(String(HISTORY_S));
  await expect.poll(() => status(page)).toMatchObject({ drawnFrames: 30 });

  // The same walk with nothing marked as moved: every frame of the history is drawn whole. (The masks are read again: a new page.)
  answers.movers = false;
  const again = await open(page, 'mesh');
  await seek(again, 3);
  await history(again).fill(String(HISTORY_S));
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(30), drawnFrames: 30, drawnPoints: 30 * ALL_SAMPLES });
});

test('the frame at the time is drawn where the camera was, with its movers; the history, behind it, has none of its own', async ({ page }) => {
  await serveTrack(page, folder, { movers: true });
  const dialog = await open(page, 'mesh');
  // On the phone, so that the phone's marker (shown on the stands behind and above) is not in the picture.
  await dialog.getByRole('group', { name: 'Stand' }).getByRole('button', { name: 'Camera' }).click();
  await seek(dialog, 3);
  await history(dialog).fill(String(HISTORY_S));
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(30), drawnFrames: 30 });
  // The viewer stands 8 m behind the camera of frame 30 (at z = -3), looking the way it looked. Its plane is 2 m ahead of it, at z = -5.
  const stand = [0, 1, 3];
  await page.evaluate((stand) => (window as any).__mesh.pin(stand, [0, 0, -1], [0, 1, 0], 60), stand);
  const view = '[role="dialog"] [data-testid="mesh-view"]';
  const plane = -3 - PLANE_M;
  // On its axis the plane's middle is the mover patch; 0.9 m aside is plain plane. The older frames' planes are between the viewer and this one
  // (frame 1's the nearest), so a mover of theirs would hide the patch, and their plain pixels hide this plane's.
  const spots = { patch: [0, 1, plane], plain: [0.9, 1, plane] } as const;
  const seen = async () => drawnAt(page, view, spots);
  await expect.poll(async () => away((await seen()).patch, moverColour(30)), { timeout: 15000 }).toBeLessThan(TOLERANCE);
  const shown = await seen();
  expect(away(shown.plain, staticColour(1)), `plain: ${shown.plain}`).toBeLessThan(TOLERANCE); // the oldest of the history, in front
  for (const old of [1, 2, 7, 29]) expect(away(shown.patch, moverColour(old)), `patch is not frame ${old}'s mover`).toBeGreaterThan(TOLERANCE);

  // With no history, the frame at the time alone: its plane in its own colours.
  await history(dialog).fill('0');
  await expect.poll(async () => away((await seen()).plain, staticColour(30)), { timeout: 15000 }).toBeLessThan(TOLERANCE);
  expect(away((await seen()).patch, moverColour(30))).toBeLessThan(TOLERANCE);

  // Memory: the scan without the track.
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => away((await seen()).patch, BACKGROUND), { timeout: 15000 }).toBeLessThan(8);
  expect(away((await seen()).plain, BACKGROUND)).toBeLessThan(8);
});

test('Memory hides the track and its controls, Live brings them back; the badge says what the depth is', async ({ page }) => {
  await serveTrack(page, folder);
  const dialog = await open(page, 'points');
  const [live, memory] = [layer(dialog, 'Live'), layer(dialog, 'Memory')];
  await expect(live).toHaveAttribute('aria-pressed', 'true'); // Live is the default for a moment with a track
  await expect(memory).toHaveAttribute('aria-pressed', 'false');
  await expect(history(dialog)).toBeVisible();
  await expect(dialog.getByText('Live · depth estimate', { exact: true })).toBeVisible();
  await seek(dialog, 2);
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(20) });
  expect((await status(page))!.drawnFrames).toBeGreaterThan(0);

  await memory.click();
  await expect(memory).toHaveAttribute('aria-pressed', 'true');
  await expect(history(dialog)).toHaveCount(0);
  await expect(dialog.getByText('Live · depth estimate')).toHaveCount(0);
  await expect.poll(() => status(page)).toMatchObject({ frame: null, drawnFrames: 0, drawnPoints: 0 });
  await seek(dialog, 3);
  await page.waitForTimeout(500);
  expect(await status(page)).toMatchObject({ frame: null, drawnFrames: 0, drawnPoints: 0 }); // the video moves on; nothing of the track is drawn

  await live.click();
  await expect(history(dialog)).toBeVisible();
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(30) });
  expect((await status(page))!.drawnFrames).toBeGreaterThan(0);
});

test('following the walk in Live follows the track\'s camera at the video\'s time; in Memory, the keyframes\' path', async ({ page }) => {
  // Between whole seconds the track's camera sways 0.3 m aside, where the keyframes' path, which has a point each second, runs straight.
  await serveTrack(page, folder, { wobble: 0.3 });
  const dialog = await open(page, 'mesh');
  // On the phone: the stand that puts the camera at the track's pose itself (Live's own, with none picked, is Behind: next test).
  await dialog.getByRole('group', { name: 'Stand' }).getByRole('button', { name: 'Camera' }).click();
  const camera = () => page.evaluate(() => (window as any).__mesh.camera.position.toArray().map((v: number) => +v.toFixed(2) + 0) as number[]); // + 0: not -0
  await seek(dialog, 1.25);
  // Frames 12 and 13 (1.2 and 1.3 s) are 0.3 sin(2 pi t) = 0.285 aside both, at z = -1.2 and -1.3: the camera is between them.
  const aside = 0.3 * Math.sin(2 * Math.PI * 1.2);
  await expect.poll(camera, { timeout: 30000 }).toEqual([+aside.toFixed(2), 1, -1.25]);
  await seek(dialog, 3);
  await expect.poll(camera).toEqual([0, 1, -3]); // a whole second: the track's frame is the keyframe's, the same place

  await layer(dialog, 'Memory').click();
  await seek(dialog, 1.25);
  await expect.poll(camera).toEqual([0, 1, -1.25]); // the path's, straight
  await layer(dialog, 'Live').click();
  await expect.poll(camera).toEqual([+aside.toFixed(2), 1, -1.25]); // and back at once, with the video still
});

test('a moment without a track has no toggle, no history, nothing drawn, and plays its own video', async ({ page }) => {
  await serveTrack(page, folder, { track: false });
  const dialog = await open(page, 'points');
  await expect(dialog.getByRole('group', { name: 'Layer' })).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: 'Live', exact: true })).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: 'Memory', exact: true })).toHaveCount(0);
  await expect(history(dialog)).toHaveCount(0);
  await expect(dialog.getByText('Live · depth estimate')).toHaveCount(0);
  await expect(dialog.locator('video')).toHaveAttribute('src', /\/preview\.mp4$/); // the vault's own copy: today's source
  await seek(dialog, 2);
  await page.waitForTimeout(800);
  expect(await status(page)).toBeNull();
});

test('a track that names no video of its own is drawn at the inset\'s own time', async ({ page }) => {
  await serveTrack(page, folder, { video: false });
  const dialog = await open(page, 'points');
  await expect(dialog.locator('video')).toHaveAttribute('src', /\/preview\.mp4$/);
  await expect(layer(dialog, 'Live')).toBeVisible();
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(0) });
});

const rounded = (v: readonly number[]) => v.map((x) => +x.toFixed(2) + 0); // + 0: not -0
const BOUNDS = { min: [-6, 0, -12], max: [6, 2, 4] };
/** The camera and its look-at point as ``__splat`` (Points) or ``__mesh`` (Mesh) have them now. */
const standing = (page: Page, view: '__splat' | '__mesh') =>
  page.evaluate((view) => {
    const v = (window as any)[view];
    return { position: v.camera.position.toArray() as number[], target: v.controls.target.toArray() as number[] };
  }, view);

test('Live follows from behind and above the track\'s pose at the video\'s time, at the mesh view\'s Behind stand, in Points and in Mesh; Memory does not', async ({ page }) => {
  await serveTrack(page, folder, {});
  const dialog = await open(page, 'points');
  const unit = standUnit(BOUNDS);
  // The walk is along -z, so the heading is -z: the camera is 1.5 units behind the pose (+z), 0.75 over it, looking 2 units ahead of it.
  const behind = (z: number) => standView('behind', [0, 1, z], [0, 0, -1], [0, -1], BOUNDS);
  const expectStand = async (view: '__splat' | '__mesh', z: number) => {
    const want = behind(z);
    await expect.poll(async () => rounded((await standing(page, view)).position), { timeout: 30000 }).toEqual(rounded(want.position));
    expect(rounded((await standing(page, view)).target)).toEqual(rounded(want.target));
  };
  await seek(dialog, 3);
  await expectStand('__splat', -3);
  const [x, y, z] = (await standing(page, '__splat')).position;
  expect([x, y - 1, z + 3]).toEqual([0, 0.75 * unit, 1.5 * unit]); // over the pose and back from it, by the stand's own offsets
  await seek(dialog, 4);
  await expectStand('__splat', -4);

  // Dragging stops following; the walk goes on without the camera; Follow the walk brings it back.
  const canvas = dialog.getByTestId('splat-view');
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.up();
  const freed = await standing(page, '__splat');
  await seek(dialog, 1);
  await expect.poll(() => status(page)).toMatchObject({ frame: key(10) });
  expect(await standing(page, '__splat')).toEqual(freed);
  await dialog.getByRole('button', { name: 'Follow the walk' }).click();
  await expectStand('__splat', -1);

  // Memory: the scan's own, the keyframes' path, on the phone (Points) as before.
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => rounded((await standing(page, '__splat')).position)).toEqual([0, 1, -1]);

  // The Mesh view: Behind is Live's stand with none picked; Camera and Above keep their meaning, applied to the track's pose.
  await layer(dialog, 'Live').click();
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await seek(dialog, 3);
  await expectStand('__mesh', -3);
  const stands = dialog.getByRole('group', { name: 'Stand' });
  await stands.getByRole('button', { name: 'Camera' }).click();
  await expect.poll(async () => rounded((await standing(page, '__mesh')).position)).toEqual([0, 1, -3]);
  await stands.getByRole('button', { name: 'Above' }).click();
  const above = standView('above', [0, 1, -3], [0, 0, -1], [0, -1], BOUNDS);
  await expect.poll(async () => rounded((await standing(page, '__mesh')).position)).toEqual(rounded(above.position));
});

test('the Points view draws the live frame\'s sheet over the memory layer, at the place the memory layer has it: the sheet covers the plane whose corners the marker points mark', async ({ page }) => {
  await serveTrack(page, folder, { markers: true });
  const dialog = await open(page, 'points');
  await history(dialog).fill('0');
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(0), drawnFrames: 1 });
  // Free the camera, then hold it 1 m behind frame 0's camera, looking the way it looked: frame 0's plane is 3 m ahead.
  const canvas = dialog.getByTestId('splat-view');
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.up();
  await page.evaluate(() => {
    const v = (window as any).__splat;
    v.camera.position.set(0, 1, 1);
    v.controls.target.set(0, 1, -2);
    v.controls.update();
    v.touch(3000);
  });
  const view = '[role="dialog"] [data-testid="splat-view"]';
  const colours = (spots: Record<string, readonly number[]>) =>
    page.evaluate(({ spots, view }) => {
      const { camera } = (window as any).__splat;
      camera.updateMatrixWorld();
      const canvas = document.querySelector(`${view} canvas`) as HTMLCanvasElement;
      const copy = document.createElement('canvas');
      copy.width = canvas.width;
      copy.height = canvas.height;
      const g = copy.getContext('2d')!;
      g.drawImage(canvas, 0, 0);
      const V = camera.matrixWorldInverse.elements;
      const P = camera.projectionMatrix.elements;
      const out: Record<string, number[]> = {};
      for (const [name, [x, y, z]] of Object.entries(spots)) {
        const vx = V[0] * x + V[4] * y + V[8] * z + V[12], vy = V[1] * x + V[5] * y + V[9] * z + V[13], vz = V[2] * x + V[6] * y + V[10] * z + V[14];
        const cx = P[0] * vx + P[4] * vy + P[8] * vz + P[12], cy = P[1] * vx + P[5] * vy + P[9] * vz + P[13];
        const px = Math.round((cx / -vz * 0.5 + 0.5) * copy.width), py = Math.round((0.5 - (cy / -vz) * 0.5) * copy.height);
        out[name] = Array.from(g.getImageData(px, py, 1, 1).data.slice(0, 3));
      }
      return out;
    }, { spots, view });
  // Each marker is a white point of the memory layer, 5 cm in front of the plane. The sheet is drawn over the memory layer (its blurred walkers and
  // splats nearer than the live depth would hide it), so in Live the marker's own place shows the sheet's red, as does 0.2 m inward of it, along the
  // plane; 0.35 m outward is past the sheet's edge (the plane's samples reach 1.08 m aside and 0.5 m up and down), where there is nothing. In Memory
  // the same spots show the markers: the sheet covers exactly the place the memory layer has the plane at.
  const spots: Record<string, readonly number[]> = {};
  MARKERS.forEach(([x, y, z], i) => {
    const [sx, sy] = [Math.sign(x), Math.sign(y - 1)];
    spots[`marker${i}`] = [x, y, z];
    spots[`in${i}`] = [x - sx * 0.2, y - sy * 0.0, -PLANE_M];
    spots[`inY${i}`] = [x, y - sy * 0.2, -PLANE_M];
    spots[`outX${i}`] = [x + sx * 0.35, y, -PLANE_M];
    spots[`outY${i}`] = [x, y + sy * 0.35, -PLANE_M];
  });
  const WHITE = [255, 255, 255];
  await expect.poll(async () => away((await colours(spots)).marker0, staticColour(0)), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  const shown = await colours(spots);
  MARKERS.forEach((_, i) => {
    expect(away(shown[`marker${i}`], staticColour(0)), `marker ${i}: ${shown[`marker${i}`]}`).toBeLessThan(TOLERANCE); // the sheet, over the marker
    for (const inside of [`in${i}`, `inY${i}`]) expect(away(shown[inside], staticColour(0)), `${inside}: ${shown[inside]}`).toBeLessThan(TOLERANCE);
    for (const outside of [`outX${i}`, `outY${i}`]) expect(away(shown[outside], [11, 12, 14]), `${outside}: ${shown[outside]}`).toBeLessThan(8);
  });
  // Memory: the sheet is gone and the markers are where it was.
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => away((await colours(spots)).marker0, WHITE), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  const memory = await colours(spots);
  MARKERS.forEach((_, i) => {
    expect(away(memory[`marker${i}`], WHITE), `memory, marker ${i}: ${memory[`marker${i}`]}`).toBeLessThan(TOLERANCE);
    expect(away(memory[`in${i}`], [11, 12, 14]), `memory, in${i}: ${memory[`in${i}`]}`).toBeLessThan(8);
  });
});

// The track job (hooks in lib/useTrackJob.ts, the line in components/modals/TrackJobLine.tsx): a scan whose track is being made says so where
// the Live / Memory toggle will be, and the toggle comes when it is made; a track that failed says why and is asked for again by a click.

const POLL_S = 2; // ``TRACK_POLL_MS``: a change of the job is seen within a poll or two
const SEEN_MS = 4 * POLL_S * 1000;
const RUNNING = { status: 'running', message: 'Making it play with the video 4 of 10', pct: 41, total: 10 } as const;
const FAILED = { status: 'failed', message: 'The depth models stopped', pct: 41, total: 10 } as const;
const line = (dialog: Locator) => dialog.getByTestId('track-job');
/** The vault's token, as Settings gives it (the page's own bridge): asking for a track again needs it. */
const connect = (page: Page) => page.evaluate(async (module) => { (await import(module)).backendBridge.setToken('a-token'); }, '/src/lib/backendBridge.ts');

test('a track that is being made shows how far it is, and when it is made Live comes without reopening the moment', async ({ page }) => {
  const answers = await serveTrack(page, folder, { track: false, job: RUNNING });
  const dialog = await open(page, 'points');
  await expect(line(dialog)).toHaveAttribute('data-state', 'running');
  await expect(line(dialog)).toHaveText('Live replay · making it · 41%');
  const read = answers.asked.get('moment'); // the stage and the dialog have read the moment
  // Memory shows meanwhile: no toggle, no history, nothing of a track drawn, the vault's own video.
  await expect(dialog.getByRole('group', { name: 'Layer' })).toHaveCount(0);
  await expect(history(dialog)).toHaveCount(0);
  await expect(dialog.locator('video')).toHaveAttribute('src', /\/preview\.mp4$/);
  expect(await status(page)).toBeNull();

  // The job is asked after as it goes: queued behind a scan, then a step further.
  answers.job = { status: 'queued', message: 'Waiting for the video that was dropped', pct: 0, total: 0 };
  await expect(line(dialog)).toHaveAttribute('data-state', 'queued', { timeout: SEEN_MS });
  await expect(line(dialog)).toHaveText('Live replay · waiting');
  answers.job = { ...RUNNING, message: 'Making it play with the video 9 of 10', pct: 90 };
  await expect(line(dialog)).toHaveText('Live replay · making it · 90%', { timeout: SEEN_MS });
  expect(answers.asked.get('moment')).toBe(read); // the moment is not read again while the job goes

  // The track is made: the job is complete and the moment has its track. Nothing is reopened.
  answers.track = true;
  answers.job = { status: 'complete', message: 'Making it play with the video 10 of 10', pct: 100, total: 10 };
  await expect(layer(dialog, 'Live')).toBeVisible({ timeout: SEEN_MS });
  await expect(layer(dialog, 'Live')).toHaveAttribute('aria-pressed', 'true'); // Live is the layer, as for a moment opened with a track
  await expect(line(dialog)).toHaveCount(0);
  await expect(history(dialog)).toBeVisible();
  await expect(dialog.locator('video')).toHaveAttribute('src', `${SCAN}/full.mp4`); // the whole video is the track's clock
  expect(answers.asked.get('moment')).toBe(read! + 1); // read again once, when the job was made
  await expect.poll(() => status(page), { timeout: 30000 }).not.toBeNull(); // window.__track
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(0) });
  await seek(dialog, 2);
  await expect.poll(() => status(page), { timeout: 15000 }).toMatchObject({ frame: key(20) });
  // It is not asked after any more: the moment has its track.
  const asked = answers.asked.get('jobs');
  await page.waitForTimeout(2.5 * POLL_S * 1000);
  expect(answers.asked.get('jobs')).toBe(asked);
});

test('a track that failed says why and is asked for again by Try again, and the new job is followed', async ({ page }) => {
  const answers = await serveTrack(page, folder, { track: false, job: FAILED });
  const dialog = await open(page, 'points');
  await expect(line(dialog)).toHaveAttribute('data-state', 'failed');
  await expect(line(dialog)).toContainText('Live replay failed: The depth models stopped');
  const again = line(dialog).getByRole('button', { name: 'Try again' });
  await expect(again).toBeEnabled();
  // A failed job is not asked after: the line stands as it is.
  const asked = answers.asked.get('jobs');
  await page.waitForTimeout(1.5 * POLL_S * 1000);
  expect(answers.asked.get('jobs')).toBe(asked);

  await connect(page);
  await again.click();
  await expect.poll(() => answers.retried.length).toBe(1);
  expect(answers.retried[0]).toEqual({ url: expect.stringMatching(new RegExp(`/api/moment/${MOMENT}/track\\?date=${DAY}$`)), method: 'POST', authorization: 'Bearer a-token' });
  // The new job is followed: running, then a step further, then made.
  await expect(line(dialog)).toHaveAttribute('data-state', 'running', { timeout: SEEN_MS });
  await expect(line(dialog)).toHaveText(`Live replay · making it · ${RETRIED_JOB.pct}%`);
  await expect(line(dialog).getByRole('button')).toHaveCount(0);
  answers.job = { ...RUNNING, pct: 55 };
  await expect(line(dialog)).toHaveText('Live replay · making it · 55%', { timeout: SEEN_MS });
  answers.track = true;
  answers.job = { status: 'complete', message: 'Making it play with the video 8 of 8', pct: 100, total: 8 };
  await expect(layer(dialog, 'Live')).toBeVisible({ timeout: SEEN_MS });
  await expect(line(dialog)).toHaveCount(0);
  await expect.poll(() => status(page), { timeout: 30000 }).not.toBeNull();
  expect(answers.retried).toHaveLength(1);
});

test('Try again that does not go through says why beside the button; a track that is made already is read as made', async ({ page }) => {
  const answers = await serveTrack(page, folder, { track: false, job: FAILED });
  const dialog = await open(page, 'points');
  const again = line(dialog).getByRole('button', { name: 'Try again' });
  const why = line(dialog).getByRole('alert');
  // No token: the client says so, and nothing is sent.
  await again.click();
  await expect(why).toHaveText('Connect your vault token to use this action.');
  expect(answers.retried).toHaveLength(0);
  await connect(page);
  // The API refuses: a scan with no video kept. Its words are shown, and the button stays.
  answers.retry = { status: 409, body: { detail: 'This scan has no video to play with' }, then: null };
  await again.click();
  await expect(why).toHaveText('This scan has no video to play with');
  expect(answers.retried).toHaveLength(1);
  await expect(line(dialog)).toHaveAttribute('data-state', 'failed');
  await expect(again).toBeEnabled();
  // The API says the track is made (another window made it): the moment is read again, and the toggle comes.
  answers.retry = { status: 409, body: { detail: 'The track is already made' }, then: null };
  answers.track = true;
  await again.click();
  await expect(layer(dialog, 'Live')).toBeVisible({ timeout: 15000 });
  await expect(line(dialog)).toHaveCount(0);
  expect(answers.retried).toHaveLength(2);
});

test('no job and no track for a scan that can have one: "Live replay not made" and Make it, which asks for the track and follows the job to Live', async ({ page }) => {
  // The API has restarted, say: its jobs were in its memory, and the scan has no track.
  const answers = await serveTrack(page, folder, { track: false, job: null, trackPossible: true });
  const dialog = await open(page, 'points');
  await expect(line(dialog)).toHaveAttribute('data-state', 'none');
  await expect(line(dialog)).toContainText('Live replay not made');
  const make = line(dialog).getByRole('button', { name: 'Make it' });
  await expect(make).toBeEnabled();
  await expect(line(dialog).getByRole('button', { name: 'Try again' })).toHaveCount(0);
  await expect(dialog.getByRole('group', { name: 'Layer' })).toHaveCount(0); // Memory, as now
  expect(answers.retried).toHaveLength(0); // nothing is made without the person's ask

  await connect(page);
  await make.click();
  await expect.poll(() => answers.retried.length).toBe(1);
  expect(answers.retried[0]).toEqual({ url: expect.stringMatching(new RegExp(`/api/moment/${MOMENT}/track\\?date=${DAY}$`)), method: 'POST', authorization: 'Bearer a-token' });
  // The new job is followed, as any: running, a step further, made.
  await expect(line(dialog)).toHaveAttribute('data-state', 'running', { timeout: SEEN_MS });
  await expect(line(dialog)).toHaveText(`Live replay · making it · ${RETRIED_JOB.pct}%`);
  await expect(line(dialog).getByRole('button')).toHaveCount(0);
  answers.job = { ...RUNNING, pct: 70 };
  await expect(line(dialog)).toHaveText('Live replay · making it · 70%', { timeout: SEEN_MS });
  answers.track = true;
  answers.job = { status: 'complete', message: 'Making it play with the video 8 of 8', pct: 100, total: 8 };
  await expect(layer(dialog, 'Live')).toBeVisible({ timeout: SEEN_MS });
  await expect(layer(dialog, 'Live')).toHaveAttribute('aria-pressed', 'true');
  await expect(line(dialog)).toHaveCount(0);
  await expect.poll(() => status(page), { timeout: 30000 }).not.toBeNull();
  expect(answers.retried).toHaveLength(1);
});

test('a scan that cannot have a track (a LiDAR scan, no kept video, an API that does not say) shows nothing and asks the jobs route nothing', async ({ page }) => {
  for (const trackPossible of [false, undefined]) {
    // A failed job would be shown if it were asked for: it is not asked for.
    const answers = await serveTrack(page, folder, { track: false, job: FAILED, trackPossible });
    const dialog = await open(page, 'points');
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready');
    await page.waitForTimeout(1000);
    await expect(line(dialog)).toHaveCount(0);
    await expect(dialog.getByRole('button', { name: /Make it|Try again/ })).toHaveCount(0);
    await expect(dialog.getByRole('group', { name: 'Layer' })).toHaveCount(0);
    expect(answers.asked.get('jobs') ?? 0, `jobs asked, track_possible ${trackPossible}`).toBe(0);
    expect(answers.retried).toHaveLength(0);
  }
});

test('a scan that can have a track and has one made shows no line, and the jobs route is not asked', async ({ page }) => {
  const answers = await serveTrack(page, folder, { track: true, job: FAILED, trackPossible: true });
  const dialog = await open(page, 'points');
  await expect(layer(dialog, 'Live')).toBeVisible();
  await page.waitForTimeout(1000);
  await expect(line(dialog)).toHaveCount(0);
  expect(answers.asked.get('jobs') ?? 0).toBe(0);
});

test('when the jobs route does not answer, nothing is said of the track: no job is not known', async ({ page }) => {
  const answers = await serveTrack(page, folder, { track: false, job: null, trackPossible: true, jobsDown: true });
  const dialog = await open(page, 'points');
  await expect.poll(() => answers.asked.get('jobs') ?? 0).toBeGreaterThan(0);
  await page.waitForTimeout(1000);
  await expect(line(dialog)).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: 'Make it' })).toHaveCount(0);
});
