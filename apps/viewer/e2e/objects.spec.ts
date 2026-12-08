import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { MAX_CHARACTERS } from '../src/lib/characters';
import { GROUND_TEXTURE, confidenceAt, groundColourAt } from './fixtures/groundPicture';
import { TOLERANCE, away, drawnAt } from './fixtures/meshView';
import { ALL_SAMPLES, EYE_M, FPS, key, makeTrackFolder, moverColour, serveTrack, staticColour, type TrackFolder } from './fixtures/track';
import {
  CAR_FOOT, CAR_UPPER, EGO_UPPER, FRONT_FOOT, FRONT_UPPER, GHOST_FOOT, HIDDEN_FOOT, HIDDEN_UPPER, SIDES_FROM_S, SIDES_TO_S, STILL_FOOT, STILL_UPPER, WALKER_LOWER, WALKER_UPPER,
  egoFoot, objectsJson, serveObjects, walkerFoot,
} from './fixtures/objects';

// The figures that stand for the things found in the video (components/live/ObjectLayer.tsx, lib/figure.ts): people that walk, a car on its wheels, and the camera
// holder in the place of the phone's marker, drawn over the memory layer at the video's time, in Live. The API is mocked as in track.spec.ts, with an
// objects file beside the track's frames (fixtures/objects.ts): a walker in the place of the track's "mover" patch, the camera holder under the camera,
// two people standing aside (one only predicted), two more either side of the track's plane (one in front of it, one behind it) and a parked car. Seen from
// where the Behind stand puts the viewer, the figures are tested by the colour on the canvas where each stands.

const VIEW = '[role="dialog"] [data-testid="mesh-view"]';
const MARKER = [255, 176, 32]; // lib/phoneTrail.ts' COLOUR, '#ffb020': drawn flat, so this is its colour on screen
const FLAT_TOLERANCE = 4; // a flat colour's round trip through the working colour space is off by a level or two

/** How far (the largest difference of a channel, 0-255) a lit model's colour on screen may be from its ``upper`` colour. Measured on this fixture from the viewer below (a
 *  character's torso or a car's door, as the key light, the sun and the hemisphere light them): 0.71 to 0.85 of the colour on every channel, so that the largest
 *  difference is 29 for the walker (121, 71, 30 for 150, 90, 40), 43 for the olive person who stands side-on (107, 107, 19 for 150, 150, 30), 37 for the pink one
 *  and 25 for the car's door (14, 95, 46 for 20, 120, 60). From the side and above the same figures are at 0.81 to 0.92: at most 28 under. 50 leaves a few levels over the
 *  worst. Every other colour on screen is at least 60 from every upper colour (the track's palette, the floor's grey, the clear colour). */
const LIT_TOLERANCE = 50;
const LIT_TOLERANCE_SIDE = 50;

/** The viewer: 4 m over and 2 m behind the world's origin (the Behind stand's side of the walker, above the camera holder), looking at the point 3 m ahead of
 *  frame 2's camera and 0.5 m up, 60 degrees of vertical field of view. The walker, 4 m ahead of the origin at t = 2, is over the camera holder's head from here. */
const LOOK_FROM = [0, 4, 2] as const;
const LOOK_AT = [0, 0.5, -3] as const;
const unit = (v: readonly number[]) => v.map((x) => x / Math.hypot(...v));
const VIEWER = { position: LOOK_FROM, forward: unit(LOOK_AT.map((v, k) => v - LOOK_FROM[k])), up: [0, 1, 0], fovDeg: 60 } as const;

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());

interface TrackStatus { frame: string | null; t: number; drawnFrames: number; drawnPoints: number }
interface ObjectStatus { count: number; drawn: number; ego: boolean; t: number }
const track = (page: Page) => page.evaluate(() => ((window as unknown as { __track?: TrackStatus }).__track ?? null));
const objects = (page: Page) => page.evaluate(() => ((window as unknown as { __objects?: ObjectStatus }).__objects ?? null));
const layer = (dialog: Locator, name: 'Live' | 'Memory') => dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name, exact: true });
const figures = (dialog: Locator) => dialog.getByRole('button', { name: 'Figures', exact: true });
const seek = (dialog: Locator, t: number) => dialog.locator('video').evaluate((v: HTMLVideoElement, t) => { v.currentTime = t; }, t);

/** With ``OBJECTS_SHOTS`` set to a folder, the tests write the view's canvas there at the moments they look at (the report's pictures). */
async function shot(page: Page, name: string, view = VIEW): Promise<void> {
  const dir = process.env.OBJECTS_SHOTS;
  if (!dir) return;
  const url = await page.evaluate((view) => (document.querySelector(`${view} canvas`) as HTMLCanvasElement).toDataURL('image/png'), view);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, `${name}.png`), Buffer.from(url.split(',')[1], 'base64'));
}

/** The objects of the fixture file alive at ``t``: from their first sample to their last. */
const aliveAt = (file: ReturnType<typeof objectsJson>, t: number) => file.objects.filter((o) => t >= o.samples[0].t - 1e-6 && t <= o.samples[o.samples.length - 1].t + 1e-6).length;

type Served = { objects: Parameters<typeof serveObjects>[1] | null; crowd?: number; track?: Parameters<typeof serveTrack>[2] };

/** The scan's dialog on its Mesh view (or Points view), the moment answered with a track and, as ``served`` says, an objects file. */
async function open(page: Page, view: 'mesh' | 'points', served: Served = { objects: {} }): Promise<Locator> {
  await serveTrack(page, folder, served.track);
  if (served.objects) await serveObjects(page, { ...(served.crowd ? { file: objectsJson(served.crowd) } : {}), ...served.objects });
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  if (view === 'mesh') await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
  await expect(dialog.getByTestId(view === 'mesh' ? 'mesh-view' : 'splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  return dialog;
}

/** Opens the Mesh view, holds the viewer at ``VIEWER`` and shows the frame alone (no history, so that older frames' sheets are not between the viewer and the figures), at ``t``. */
async function openAt(page: Page, t: number, served?: Served): Promise<Locator> {
  const dialog = await open(page, 'mesh', served);
  await dialog.getByLabel('History').fill('0');
  await seek(dialog, t);
  const at = await drawnAt3D(page, t);
  await expect.poll(() => track(page), { timeout: 30000 }).toMatchObject({ frame: key(Math.floor(at.t * FPS + 1e-6)), drawnFrames: 1 });
  await page.evaluate(({ position, forward, up, fovDeg }) => (window as any).__mesh.pin(position, forward, up, fovDeg), VIEWER);
  return dialog;
}

/** The video's time that the 3D is at, as the layer has it, once it is the one asked for (the clock is the picture on show: up to a frame behind). */
async function drawnAt3D(page: Page, t: number): Promise<ObjectStatus> {
  await expect.poll(async () => Math.abs(((await objects(page))?.t ?? 99) - t), { timeout: 30000 }).toBeLessThan(0.11);
  return (await objects(page))!;
}

/** Where each thing is at time ``t`` (the figures' places are the file's), at heights where its upper body is. */
const torso = (foot: readonly number[], y: number) => [foot[0], y, foot[2]] as const;

test('at a seek, the figures drawn are the objects alive at that time, the camera holder among them', async ({ page }) => {
  const file = objectsJson();
  const dialog = await openAt(page, 0.45);
  expect((await objects(page))!.count).toBe(file.objects.length);
  for (const [t, drawn] of [[0.45, 3], [1.55, 7], [2.5, 7], [3.55, 3], [0.45, 3]] as const) {
    await seek(dialog, t);
    const now = await drawnAt3D(page, t);
    // The walker, the camera holder and the car all the time; the four people aside from 1.0 to 3.0 s.
    expect(now.drawn, `drawn at ${now.t} s`).toBe(drawn);
    expect(now.drawn).toBe(aliveAt(file, now.t));
    expect(now.ego).toBe(true);
    // Every person alive is a character and every vehicle a model: the figures are only what has no model (nothing here).
    const alive = file.objects.filter((o) => now.t >= o.samples[0].t - 1e-6 && now.t <= o.samples[o.samples.length - 1].t + 1e-6);
    await expect.poll(() => status(page), { timeout: 15000 }).toMatchObject({
      characters: alive.filter((o) => o.kind === 'person').length, models: alive.filter((o) => o.kind !== 'person').length, figures: 0, failed: [],
    });
    await shot(page, `behind_t${now.t.toFixed(1)}`);
  }
  // Before the first sample and after the last nothing of an object is drawn: the fixture's sides begin at 1 s and end at 3 s.
  expect(SIDES_FROM_S).toBe(1);
  expect(SIDES_TO_S).toBe(3);
});

test('from the Behind stand, a figure shows its upper colour where it stands, lit; a predicted one shows through a veil; a car shows its body', async ({ page }) => {
  const dialog = await openAt(page, 2);
  const t = (await drawnAt3D(page, 2)).t;
  const spots = {
    walker: torso(walkerFoot(t), 1.05), // the patch's own place, too
    ego: [0.07, 0.75, egoFoot(t)[2]], // a little aside of the path's line, which is drawn over everything along x = 0
    still: torso(STILL_FOOT, 1.1),
    ghost: torso(GHOST_FOOT, 1.1),
    behindGhost: [GHOST_FOOT[0] + 0.45, 1.1, GHOST_FOOT[2]],
    car: [CAR_FOOT[0], 0.5, CAR_FOOT[2]],
    front: torso(FRONT_FOOT, 1.1),
    hidden: torso(HIDDEN_FOOT, 1.1),
  } as const;
  const lit = async () => drawnAt(page, VIEW, spots);
  await expect.poll(async () => away((await lit()).walker, WALKER_UPPER), { timeout: 30000 }).toBeLessThan(LIT_TOLERANCE);
  const shown = await lit();
  await shot(page, 'behind_t2');
  expect(away(shown.walker, WALKER_UPPER), `walker ${shown.walker}`).toBeLessThan(LIT_TOLERANCE);
  expect(away(shown.ego, EGO_UPPER), `ego ${shown.ego}`).toBeLessThan(LIT_TOLERANCE);
  expect(away(shown.still, STILL_UPPER), `still ${shown.still}`).toBeLessThan(LIT_TOLERANCE);
  expect(away(shown.car, CAR_UPPER), `car ${shown.car}`).toBeLessThan(LIT_TOLERANCE);
  // Depth: the person standing in front of the sheet is seen against it; the one behind it, where the line of sight goes through the sheet, is hidden by it:
  // the frame's own plane colour shows there, and none of the person's.
  expect(away(shown.front, FRONT_UPPER), `in front of the sheet ${shown.front}`).toBeLessThan(LIT_TOLERANCE);
  expect(away(shown.hidden, HIDDEN_UPPER), `behind the sheet ${shown.hidden}`).toBeGreaterThan(TOLERANCE);
  expect(away(shown.hidden, staticColour(Math.floor(t * 10 + 1e-6))), `the sheet at the hidden person ${shown.hidden}`).toBeLessThan(TOLERANCE);
  // Not the patch's colour, not the frame's: the figure is in front of the sheet's hole.
  expect(away(shown.walker, moverColour(Math.floor(t * 10 + 1e-6)))).toBeGreaterThan(TOLERANCE);
  // The predicted person: the same colours as the one standing, through a veil of the floor (read beside it): between the two, and nearer to the floor than the seen one.
  const [seenColour, veiled, floor] = [shown.still, shown.ghost, shown.behindGhost];
  expect(away(veiled, seenColour), `veiled ${veiled}, seen ${seenColour}`).toBeGreaterThan(TOLERANCE);
  const shares = [0, 1, 2].filter((c) => Math.abs(seenColour[c] - floor[c]) > 40).map((c) => (veiled[c] - floor[c]) / (seenColour[c] - floor[c]));
  expect(shares.length).toBeGreaterThan(0);
  for (const share of shares) expect(share, `how much of the person shows: ${shares}`).toBeGreaterThan(0.25);
  for (const share of shares) expect(share).toBeLessThan(0.7);

  // From the side and above the faces turn from the camera: the same figures, shaded a little darker, still readable as their colour.
  const side = { position: [4, 2.2, -1.2], target: [0, 1.05, -4] } as const;
  await page.evaluate(({ position, target }) => {
    const forward = target.map((v, k) => v - position[k]);
    const n = Math.hypot(...forward);
    (window as any).__mesh.pin(position, forward.map((v) => v / n), [0, 1, 0], 60);
  }, side);
  await expect.poll(async () => away((await lit()).walker, WALKER_UPPER), { timeout: 15000 }).toBeLessThan(LIT_TOLERANCE_SIDE);
  const aside = await lit();
  for (const [name, upper] of [['walker', WALKER_UPPER], ['ego', EGO_UPPER], ['still', STILL_UPPER]] as const) {
    expect(away(aside[name], upper), `from the side ${name} ${aside[name]}`).toBeLessThan(LIT_TOLERANCE_SIDE);
  }
  await shot(page, 'side_t2');
});

test('Figures off shows the person\'s own pixels where the figure stood, and hides the figures and the badge; on again brings them back', async ({ page }) => {
  const dialog = await openAt(page, 2);
  const now = await drawnAt3D(page, 2);
  const k = (await track(page))!.frame!;
  const frameT = Number(k.slice(1)) / 10;
  const patch = torso(walkerFoot(frameT), 1.05);
  const at = async () => (await drawnAt(page, VIEW, { patch })).patch;
  const toggle = figures(dialog);
  const badge = dialog.getByTestId('figures-badge');
  const sentence = 'Figures mark people and things found in the video';
  await expect(toggle).toHaveAttribute('aria-pressed', 'true'); // on whenever the track has objects
  await expect(badge).toHaveText(sentence);
  await expect(dialog.getByText('Live · depth estimate', { exact: true })).toBeVisible();
  await expect.poll(async () => away(await at(), WALKER_UPPER), { timeout: 30000 }).toBeLessThan(LIT_TOLERANCE);
  // The track's own pixels of what moved are left out while the figures are drawn: the sheet's points are those of the still triangles.
  const withFigures = await track(page);
  expect(withFigures!.drawnPoints).toBeLessThan(ALL_SAMPLES);

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await expect(badge).toHaveCount(0);
  await expect(dialog.getByText('Live · depth estimate', { exact: true })).toBeVisible();
  await expect.poll(async () => (await objects(page))!.drawn).toBe(0);
  expect((await objects(page))!.ego).toBe(false);
  await expect.poll(async () => away(await at(), moverColour(Number(k.slice(1)))), { timeout: 15000, message: 'the patch shows again' }).toBeLessThan(TOLERANCE);
  expect((await track(page))!.drawnPoints).toBe(ALL_SAMPLES); // the whole sheet, what moved too
  await shot(page, 'behind_t2_figures_off');

  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect(badge).toHaveText(sentence);
  await expect.poll(async () => (await objects(page))!.drawn, { timeout: 15000 }).toBe(now.drawn);
  await expect.poll(async () => away(await at(), WALKER_UPPER), { timeout: 15000 }).toBeLessThan(LIT_TOLERANCE);
});

test('the camera holder\'s figure takes the phone\'s dot, and the path stays; with Figures off the dot is back', async ({ page }) => {
  const dialog = await openAt(page, 2);
  const t = (await drawnAt3D(page, 2)).t;
  const dot = torso(egoFoot(t), EYE_M); // the phone, which is where the camera was: the middle of the marker
  const read = async () => (await drawnAt(page, VIEW, { dot })).dot;
  const trail = () => page.evaluate(() => {
    const { marker, line, object } = (window as any).__mesh.trail;
    return { marker: marker.visible as boolean, line: line.visible as boolean, group: object.visible as boolean, walked: line.geometry.drawRange.count as number };
  });
  await expect.poll(async () => (await objects(page))!.ego).toBe(true);
  await expect.poll(async () => (await trail()).marker).toBe(false);
  expect(await trail()).toMatchObject({ marker: false, line: true, group: true });
  expect((await trail()).walked).toBeGreaterThan(0); // the path is kept
  expect(away(await read(), MARKER), `the dot's place shows ${await read()}`).toBeGreaterThan(TOLERANCE);

  await figures(dialog).click();
  await expect.poll(async () => (await trail()).marker).toBe(true);
  expect(await trail()).toMatchObject({ marker: true, line: true, group: true });
  await expect.poll(async () => away(await read(), MARKER), { timeout: 15000 }).toBeLessThan(FLAT_TOLERANCE);
});

test('on the phone the camera holder is not drawn round the lens; from behind it is; the others are drawn either way', async ({ page }) => {
  const file = objectsJson();
  const dialog = await open(page, 'mesh');
  const stands = dialog.getByRole('group', { name: 'Stand' });
  await dialog.getByLabel('History').fill('0');
  await stands.getByRole('button', { name: 'Camera' }).click();
  await seek(dialog, 2);
  const at = await drawnAt3D(page, 2);
  await expect.poll(async () => (await objects(page))!.ego).toBe(false); // the camera is where its eyes were
  await expect.poll(async () => (await objects(page))!.drawn).toBe(aliveAt(file, at.t) - 1);
  await expect.poll(() => track(page), { timeout: 30000 }).toMatchObject({ frame: key(Math.floor(at.t * FPS + 1e-6)) });
  await page.waitForTimeout(500);
  await shot(page, 'camera_t2');
  await stands.getByRole('button', { name: 'Behind' }).click();
  await expect.poll(async () => (await objects(page))!.ego).toBe(true);
  expect((await objects(page))!.drawn).toBe(aliveAt(file, at.t));
});

test('a track whose frames name no objects shows no toggle, no figures, no badge, and draws as before; so does one whose file is not found', async ({ page }) => {
  test.setTimeout(180_000);
  for (const served of [{ objects: null }, { objects: { name: undefined } }, { objects: { file: null } }, { objects: { file: { ...objectsJson(), stage: 'track' } } }, { objects: { file: objectsJson(), name: '../objects.json' } }, { objects: { file: { ...objectsJson(), up: [0, -1, 0] } } }] as Served[]) {
    const dialog = await open(page, 'mesh', served);
    await expect(layer(dialog, 'Live')).toHaveAttribute('aria-pressed', 'true');
    await dialog.getByLabel('History').fill('0');
    await seek(dialog, 2);
    await expect.poll(() => track(page), { timeout: 30000 }).toMatchObject({ drawnFrames: 1, drawnPoints: ALL_SAMPLES }); // the whole sheet, movers too
    await page.waitForTimeout(500); // the objects file's answer, had it been taken
    await expect(figures(dialog)).toHaveCount(0);
    await expect(dialog.getByTestId('figures-badge')).toHaveCount(0);
    await expect(dialog.getByText('Live · depth estimate', { exact: true })).toBeVisible();
    expect(await objects(page)).toBeNull();
    expect(await page.evaluate(() => (window as any).__mesh.trail.marker.visible)).toBe(true); // the phone's dot
    await page.reload();
  }
});

test('Memory shows no figures and no toggle; Live brings them back', async ({ page }) => {
  const dialog = await openAt(page, 2);
  await drawnAt3D(page, 2);
  await expect(figures(dialog)).toBeVisible();
  await layer(dialog, 'Memory').click();
  await expect(figures(dialog)).toHaveCount(0);
  await expect(dialog.getByTestId('figures-badge')).toHaveCount(0);
  await expect.poll(async () => (await objects(page))!.drawn).toBe(0);
  expect((await objects(page))!.ego).toBe(false);
  await shot(page, 'behind_t2_memory');
  const spot = { walker: torso(walkerFoot(2), 1.05) };
  const memory = (await drawnAt(page, VIEW, spot)).walker;
  expect(away(memory, WALKER_UPPER)).toBeGreaterThan(TOLERANCE);
  await seek(dialog, 3.55);
  await page.waitForTimeout(500);
  expect((await objects(page))!.drawn).toBe(0);
  await layer(dialog, 'Live').click();
  await expect(figures(dialog)).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(async () => (await objects(page))!.drawn, { timeout: 15000 }).toBe(3);
});

test('fifty people more are not fifty draw calls more: past the nearest characters the figures are instanced', async ({ page }) => {
  const dialog = await openAt(page, 2, { objects: {}, crowd: 50 });
  await drawnAt3D(page, 2);
  const crowd = async () => page.evaluate(() => {
    let calls = 0;
    let instances = 0;
    (window as any).__mesh.overlay.traverse((node: any) => {
      if (node.isInstancedMesh && node.visible && node.count > 0) {
        calls++;
        instances += node.count;
      }
    });
    return { calls, instances };
  });
  await expect.poll(async () => (await objects(page))!.drawn).toBe(57);
  // The nearest MAX_CHARACTERS people are characters and the car a model; the other people (44 of the 56) are the figures, instanced.
  await expect.poll(() => status(page)).toMatchObject({ characters: MAX_CHARACTERS, models: 1, figures: 57 - MAX_CHARACTERS - 1 });
  const many = await crowd();
  // 7 shapes seen, 7 predicted, 2 shadows at most.
  expect(many.calls, `${many.calls} instanced meshes for ${many.instances} parts`).toBeLessThanOrEqual(16);
  expect(many.instances).toBeGreaterThan((57 - MAX_CHARACTERS - 1) * 14);
  await shot(page, 'behind_t2_crowd');
  // From above, over the crowd (which stands from x = -8 to 8, z = -12 to -20).
  await page.evaluate(() => {
    const position = [0, 14, -6], target = [0, 0, -15];
    const f = target.map((v, k) => v - position[k]);
    const n = Math.hypot(...f);
    (window as any).__mesh.pin(position, f.map((v) => v / n), [0, 1, 0], 60);
  });
  await page.waitForTimeout(1500);
  await shot(page, 'above_t2_crowd');
  await seek(dialog, 3.55);
  await expect.poll(async () => (await objects(page))!.drawn).toBe(53);
});

test('the Points view draws the figures too, over the memory layer', async ({ page }) => {
  const dialog = await open(page, 'points');
  await dialog.getByLabel('History').fill('0');
  await seek(dialog, 2);
  const t = (await drawnAt3D(page, 2)).t;
  await expect.poll(() => track(page), { timeout: 30000 }).toMatchObject({ drawnFrames: 1 });
  // Free the camera, then hold it where the Mesh tests' viewer is.
  const canvas = dialog.getByTestId('splat-view');
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.up();
  await page.evaluate(({ from, at }) => {
    const v = (window as any).__splat;
    v.camera.position.set(...from);
    v.controls.target.set(...at);
    v.controls.update();
    v.touch(3000);
  }, { from: LOOK_FROM, at: LOOK_AT });
  const spots = { walker: torso(walkerFoot(t), 1.05), car: [CAR_FOOT[0], 0.5, CAR_FOOT[2]] } as const;
  const colours = () =>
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
    }, { spots, view: '[role="dialog"] [data-testid="splat-view"]' });
  await expect.poll(async () => away((await colours()).walker, WALKER_UPPER), { timeout: 30000 }).toBeLessThan(LIT_TOLERANCE);
  expect(away((await colours()).car, CAR_UPPER)).toBeLessThan(LIT_TOLERANCE);
  expect((await objects(page))!.drawn).toBe(7);
  expect(await status(page)).toMatchObject({ characters: 6, models: 1, figures: 0 });
  await shot(page, 'points_t2', '[role="dialog"] [data-testid="splat-view"]');
});

// ---- The detailed models, the ground's picture and the sun (components/live/ObjectLayer.tsx, GroundLayer.tsx, shadowRig.ts)

interface ModelStatus extends ObjectStatus { characters: number; models: number; figures: number; failed: string[]; receivers: number; sun: [number, number, number] }
interface Switches { shadows: boolean; models: boolean; characters: number }
const status = (page: Page) => page.evaluate(() => ((window as any).__objects ?? null) as ModelStatus | null);
const switches = (page: Page, set: Partial<Switches>) => page.evaluate((set) => Object.assign((window as any).__objectSwitches, set), set);

/** Milliseconds a frame takes (the view drawn again and again for ``ms``, in software rendering: the cost of the scene, not of a GPU). */
async function frameMs(page: Page, ms = 4000): Promise<number> {
  return page.evaluate(async (ms) => {
    const v = (window as any).__mesh;
    v.touch(ms + 1000);
    await new Promise((resolve) => setTimeout(resolve, 600)); // a switch is taken at the next update
    const [frames, from] = [v.frames as number, performance.now()];
    await new Promise((resolve) => setTimeout(resolve, ms));
    return (performance.now() - from) / Math.max(1, (v.frames as number) - frames);
  }, ms);
}

test('what the models and the shadows cost on the fifty-person crowd, in software rendering: figures only, characters by the nearest N, and with the sun', async ({ page }) => {
  test.setTimeout(240_000);
  await openAt(page, 2, { objects: {}, crowd: 50 });
  await drawnAt3D(page, 2);
  const results: Record<string, number> = {};
  const state = async (label: string, set: Partial<Switches>) => {
    await switches(page, set);
    results[label] = Math.round(await frameMs(page));
  };
  await state('figures only (models off, shadows off)', { models: false, shadows: false });
  for (const n of [4, 8, 12, 16, 24]) await state(`${n} characters, shadows off`, { models: true, shadows: false, characters: n });
  for (const n of [12]) await state(`${n} characters, shadows on`, { models: true, shadows: true, characters: n });
  console.log(`COST ms a frame: ${JSON.stringify(results, null, 1)}`);
  const dir = process.env.OBJECTS_SHOTS;
  if (dir) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, 'frame-times.json'), JSON.stringify(results, null, 2));
  }
});

const GROUND_PROBE_Y = 0.01; // the quad's lift (GROUND_LIFT_M)
const luminance = (c: readonly number[]) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

test('from the Behind stand the clothes are two tints: the legs show the lower colour and the torso the upper', async ({ page }) => {
  await openAt(page, 2);
  const t = (await drawnAt3D(page, 2)).t;
  // The walker's legs swing, so three places across its width at the height of a shin are read, the one that is a leg being the one that is nearest the lower colour.
  const foot = walkerFoot(t);
  const spots = { upper: torso(foot, 1.05), legA: [foot[0] - 0.1, 0.4, foot[2]], legB: [foot[0], 0.4, foot[2]], legC: [foot[0] + 0.1, 0.4, foot[2]] } as const;
  await expect.poll(async () => away((await drawnAt(page, VIEW, spots)).upper, WALKER_UPPER), { timeout: 30000 }).toBeLessThan(LIT_TOLERANCE);
  const shown = await drawnAt(page, VIEW, spots);
  const lowest = Math.min(...(['legA', 'legB', 'legC'] as const).map((k) => away(shown[k], WALKER_LOWER)));
  expect(lowest, `legs ${shown.legA} ${shown.legB} ${shown.legC}`).toBeLessThan(LIT_TOLERANCE);
  expect(away(WALKER_LOWER, WALKER_UPPER)).toBeGreaterThan(2 * LIT_TOLERANCE); // the two tints are told apart by the fixture
  expect(away(shown.upper, WALKER_LOWER)).toBeGreaterThan(LIT_TOLERANCE);
});

/** How far (the largest difference of a channel) a ground picture's pixel on screen may be from the fixture's texel colour: the fixture's colour changes by 3 a texel and a pixel at
 *  this distance covers about 4 texels, filtered, so the filtering is some 6 levels either way; the mask's edge and the colour space's round trip a couple more. Measured: see the
 *  test's message. */
const GROUND_TOLERANCE = 16;

test('the ground\'s picture shows the cameras\' pixels where a frame saw the ground, a mix at the fringe and the mesh where none did, in Live and in Memory, in the Mesh and the Points views', async ({ page }) => {
  test.setTimeout(120_000);
  const dialog = await openAt(page, 2, { objects: {}, track: { ground: true } });
  await expect.poll(() => page.evaluate(() => (window as any).__ground ?? null), { timeout: 30000 }).toMatchObject({ drawn: true, width: GROUND_TEXTURE.width, height: GROUND_TEXTURE.height });
  await switches(page, { shadows: false }); // the picture as it is, with no shadow on it
  const at = (x: number, z: number) => [x, GROUND_PROBE_Y, z] as const;
  // Places the viewer sees the ground at with no person or sheet in front of it (the people stand from x = -1.5 to 1.5, the sheet over x = -0.95 to 0.95).
  const spots = { seenNear: at(-2.5, -2.6), seenFar: at(-2.8, -5.5), seenMid: at(-1.2, -2.6), half: at(1.55, -2.6), unseen: at(2.5, -6.5), outside: at(5, -6.5) };
  const read = () => drawnAt(page, VIEW, spots);
  await expect.poll(async () => away((await read()).seenFar, groundColourAt(-2.8, -5.5)), { timeout: 30000, message: 'the picture on the ground' }).toBeLessThan(GROUND_TOLERANCE);
  const shown = await read();
  for (const name of ['seenNear', 'seenFar', 'seenMid'] as const) {
    const [x, , z] = spots[name];
    expect(away(shown[name], groundColourAt(x, z)), `${name} ${shown[name]} for ${groundColourAt(x, z)}`).toBeLessThan(GROUND_TOLERANCE);
  }
  // The picture's own orientation: a spot's red follows x and its blue follows z (the texture's u is +x, v is +z, row 0 at the top).
  expect(shown.seenMid[0]).toBeGreaterThan(shown.seenNear[0] + 20);
  expect(shown.seenNear[2]).toBeGreaterThan(shown.seenFar[2] + 20);
  // Where no frame saw the ground the quad is cut away and the mesh shows: the same as outside the picture altogether, and none of the picture's colours.
  expect(away(shown.unseen, shown.outside), `unseen ${shown.unseen}, outside ${shown.outside}`).toBeLessThan(TOLERANCE);
  expect(away(shown.unseen, groundColourAt(2.5, -6.5))).toBeGreaterThan(TOLERANCE);
  // Half confident: a texel whose mask is part of full shows that part of the picture over the mesh (the mix of the two colours, by the mask's share).
  const share = confidenceAt(1.55);
  expect(share).toBeGreaterThan(0.3);
  expect(share).toBeLessThan(0.6);
  const picture = groundColourAt(1.55, -2.6);
  const mix = picture.map((c, k) => share * c + (1 - share) * shown.outside[k]);
  expect(away(shown.half, mix), `half confident ${shown.half}, the mix ${mix.map(Math.round)} (picture ${picture}, mesh ${shown.outside})`).toBeLessThan(GROUND_TOLERANCE);
  // Neither the picture nor the mesh alone: the mix is 23 from the mesh's colour here (the picture is only 0.44 of it), and over the tolerance of the mix itself.
  expect(away(shown.half, picture)).toBeGreaterThan(GROUND_TOLERANCE);
  expect(away(shown.half, shown.outside)).toBeGreaterThan(GROUND_TOLERANCE);
  await shot(page, 'behind_t2_ground');
  // Memory has the picture too (no figures there), and so does the Points view.
  await layer(dialog, 'Memory').click();
  await expect.poll(async () => away((await read()).seenFar, groundColourAt(-2.8, -5.5)), { timeout: 15000 }).toBeLessThan(GROUND_TOLERANCE);
  expect(away((await read()).unseen, shown.outside)).toBeLessThan(TOLERANCE);
  await layer(dialog, 'Live').click();
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'LiDAR' }).click();
  await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await expect.poll(() => page.evaluate(() => (window as any).__ground ?? null), { timeout: 30000 }).toMatchObject({ drawn: true });
});

test('a shadow darkens the ground beside a person, on the mesh and on the ground\'s picture, and a spot away from every person is as lit as before', async ({ page }) => {
  test.setTimeout(150_000);
  for (const ground of [false, true]) {
    await openAt(page, 2, { objects: {}, track: { ground } });
    if (ground) await expect.poll(() => page.evaluate(() => (window as any).__ground?.drawn ?? false), { timeout: 30000 }).toBe(true);
    const sun = (await status(page))!.sun;
    const away2 = Math.hypot(sun[0], sun[2]);
    // The shadow of the person standing aside falls from its foot away from the sun, 0.6 m along it at its middle (the person is 1.7 m: the shadow is 1.2 m long).
    const spots = {
      shadow: [STILL_FOOT[0] - (0.6 * sun[0]) / away2, GROUND_PROBE_Y, STILL_FOOT[2] - (0.6 * sun[2]) / away2],
      far: [-2.5, GROUND_PROBE_Y, -7], // no person near, on the picture's seen half
    } as const;
    await switches(page, { shadows: false });
    await expect.poll(async () => (await status(page))!.receivers).toBeGreaterThan(0);
    await page.waitForTimeout(800);
    const lit = await drawnAt(page, VIEW, spots);
    await switches(page, { shadows: true });
    await page.waitForTimeout(1500);
    await shot(page, `behind_t2_shadows_ground_${ground}`);
    await expect.poll(async () => luminance((await drawnAt(page, VIEW, spots)).shadow), { timeout: 15000, message: `the shadow, ground ${ground}` }).toBeLessThan(luminance(lit.shadow) * 0.85);
    const shaded = await drawnAt(page, VIEW, spots);
    expect(luminance(shaded.shadow), `shadow on ${shaded.shadow}, off ${lit.shadow}`).toBeLessThan(luminance(lit.shadow) * 0.85);
    expect(away(shaded.far, lit.far), `far from every person: on ${shaded.far}, off ${lit.far}`).toBeLessThan(TOLERANCE);
  }
});

test('with a model file missing the figure is drawn in its place, and a warning is given once', async ({ page }) => {
  const warnings: string[] = [];
  page.on('console', (message) => {
    if (message.type() === 'warning' && /did not load/.test(message.text())) warnings.push(message.text());
  });
  await page.route('**/models/characters/female.glb', (route) => route.abort());
  await page.route('**/models/vehicles/sedan.glb', (route) => route.abort());
  const dialog = await openAt(page, 2);
  await drawnAt3D(page, 2);
  // The people of odd ids (the female character) and the car (a sedan) are figures; the people of even ids are still characters.
  const file = objectsJson();
  const alive = file.objects.filter((o) => o.samples[0].t <= 2 && o.samples[o.samples.length - 1].t >= 2);
  const women = alive.filter((o) => o.kind === 'person' && o.id % 2 === 1).length;
  const men = alive.filter((o) => o.kind === 'person' && o.id % 2 === 0).length;
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ characters: men, models: 0, figures: women + 1 });
  expect((await status(page))!.failed.sort()).toEqual(['female', 'sedan']);
  // One warning for each file that is missing (a development build mounts the layer twice, once more than a production one does), and no more as the time goes on.
  const named = (list: string[]) => list.map((w) => /The model (\w+) did not load/.exec(w)![1]).sort();
  expect([...new Set(named(warnings))]).toEqual(['female', 'sedan']);
  const count = warnings.length;
  expect(count).toBeLessThanOrEqual(4);
  await seek(dialog, 2.5);
  await drawnAt3D(page, 2.5);
  await page.waitForTimeout(500);
  expect(warnings.length, 'no warning again').toBe(count);
  // What is drawn there is the figure: a body of the ego's colour is still on the screen where the camera holder stands (it is odd, id 1: a figure of the S20b kind).
  const t = (await drawnAt3D(page, 2.5)).t;
  const spot = { ego: [0.07, 0.75, egoFoot(t)[2]] } as const;
  await expect.poll(async () => away((await drawnAt(page, VIEW, spot)).ego, EGO_UPPER), { timeout: 15000 }).toBeLessThan(LIT_TOLERANCE);
  await shot(page, 'behind_t2_fallback');
});
