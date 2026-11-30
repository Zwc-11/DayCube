import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { TOLERANCE, away, drawnAt, glb, srgb } from './fixtures/meshView';
import { EYE_M, PLANE_M, key, makeTrackFolder, serveTrack, staticColour, type TrackFolder } from './fixtures/track';

// The Mesh view draws the track's live frame over the memory mesh, not among it (components/modals/MeshView.tsx, the ``overlay`` scene): the memory
// mesh and the live frame's depth disagree by a median 6.8 % and by 30 % or more for one frame in ten (measured on a real 23.5 s walk), so
// with depth testing between them a mesh surface in front of the sheet hid it. The Points view has the same pass and its own test (track.spec.ts, "draws
// the live frame's sheet over the memory layer"); this is the Mesh view's. The API is mocked as in track.spec.ts (fixtures/track.ts): the e2e vault's
// scan moment answered as one with a track, here with a wall of its own as the mesh.

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;
const VIEW = '[role="dialog"] [data-testid="mesh-view"]';
/** The mesh view's clear colour. */
const BACKGROUND = [11, 13, 16];
/** The phone's marker (``lib/phoneTrail.ts``'s ``COLOUR``, '#ffb020'): drawn flat, never lit, so this is the colour on screen, within ``FLAT_TOLERANCE``. */
const MARKER = [255, 176, 32];
/** A flat colour's round trip through the working colour space is off by a level or two; a picture's JPEG is off by ``TOLERANCE``. */
const FLAT_TOLERANCE = 4;

/** The wall: a vertical quad across the viewer's way at z = -1, between a viewer standing behind frame 0's camera (``VIEWER``) and the track's
 *  sheet, which is ``PLANE_M`` (2 m) in front of that camera, at z = -2. That is where a memory mesh whose depth is a metre nearer than the live
 *  frame's puts its surface, as the depth models' disagreement can. Its grey is far from the sheet's red and from the clear colour. */
const WALL_Z = -1;
const WALL = { x: [-6, 6], y: [-3, 5], linear: [0.5, 0.5, 0.5] } as const;
const wallFile = () => {
  const [[x0, x1], [y0, y1]] = [WALL.x, WALL.y];
  const corners = [x0, y0, WALL_Z, x1, y0, WALL_Z, x1, y1, WALL_Z, x0, y1, WALL_Z];
  return glb(corners, [...WALL.linear, ...WALL.linear, ...WALL.linear, ...WALL.linear], [0, 1, 2, 0, 2, 3]);
};
const WALL_RGB = srgb(WALL.linear);
/** The viewer: 1 m behind frame 0's camera (at (0, EYE_M, 0) looking along -z), looking the way it looked, 60 degrees of vertical field of view. */
const VIEWER = { position: [0, EYE_M, 1], forward: [0, 0, -1], up: [0, 1, 0], fovDeg: 60 } as const;

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());

interface TrackStatus { frame: string | null; t: number; drawnFrames: number; drawnPoints: number }
const status = (page: Page) => page.evaluate(() => ((window as unknown as { __track?: TrackStatus }).__track ?? null));
const layer = (dialog: Locator, name: 'Live' | 'Memory') => dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name, exact: true });

/** The scan's dialog on its Mesh view, the moment answered with a track and the wall as its mesh, the viewer held at ``VIEWER``, and frame 0 alone drawn. */
async function openBehindTheWall(page: Page, folder: TrackFolder): Promise<Locator> {
  await serveTrack(page, folder, { movers: false });
  // Registered after ``serveTrack``'s own ground, which it overrides (the last route registered answers first).
  await page.route(`**${SCAN}/mesh/scene.glb`, (route) => route.fulfill({ body: wallFile(), contentType: 'model/gltf-binary' }));
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await dialog.getByLabel('History').fill('0');
  await expect.poll(() => status(page), { timeout: 30000 }).toMatchObject({ frame: key(0), drawnFrames: 1 });
  // Live's own stand is Behind (with none picked): the phone's marker is on show. The test holds the camera.
  await page.evaluate(({ position, forward, up, fovDeg }) => (window as any).__mesh.pin(position, forward, up, fovDeg), VIEWER);
  return dialog;
}

test('Live draws the frame\'s sheet over a mesh surface that is in front of it; Memory shows the mesh', async ({ page }) => {
  const dialog = await openBehindTheWall(page, folder);
  // The plane's samples reach 1.08 m aside and 0.5 m up and down of the camera's axis. The spots are well aside of the middle of the view, where
  // the phone's marker is (next test), and of the plane's mover patch (marked in the picture, not in the mask here). From the viewer, 3 m from the
  // plane, the plane's right edge is at 0.36 of the view's half height, which is x = 0.72 m on the wall 2 m from the viewer: the wall spot 1.4 m aside
  // is past it, and so is the one 0.9 m over (the plane's top is 0.5 m over, 0.17 of the half height).
  const sheet = { left: [-0.9, EYE_M, -PLANE_M], right: [0.9, EYE_M, -PLANE_M], above: [0.9, EYE_M + 0.3, -PLANE_M], below: [-0.9, EYE_M - 0.3, -PLANE_M] } as const;
  const wallOnly = { wallAside: [1.4, EYE_M, WALL_Z], wallAbove: [0, EYE_M + 0.9, WALL_Z] } as const;
  const spots = { ...sheet, ...wallOnly };
  const live = async () => drawnAt(page, VIEW, spots);

  // Live: the sheet shows at its place, through the wall; where the sheet is not, the wall shows.
  await expect.poll(async () => away((await live()).left, staticColour(0)), { timeout: 30000, message: 'the sheet shows through the wall' }).toBeLessThan(TOLERANCE);
  const shown = await live();
  for (const [name, colour] of Object.entries(shown)) {
    const [want, who] = name in sheet ? [staticColour(0), 'the sheet'] : [WALL_RGB, 'the wall'];
    expect(away(colour, want), `Live, ${name} is ${colour}, want ${who}'s ${want}`).toBeLessThan(TOLERANCE);
  }

  // Memory: the same spots show the mesh, the sheet gone.
  await layer(dialog, 'Memory').click();
  await expect.poll(() => status(page)).toMatchObject({ frame: null, drawnFrames: 0 });
  await expect.poll(async () => away((await live()).left, WALL_RGB), { timeout: 15000, message: 'Memory shows the wall at the sheet\'s place' }).toBeLessThan(TOLERANCE);
  const memory = await live();
  for (const [name, colour] of Object.entries(memory)) expect(away(colour, WALL_RGB), `Memory, ${name} is ${colour}, want the wall's ${WALL_RGB}`).toBeLessThan(TOLERANCE);

  // And Live again: the sheet is back over the wall.
  await layer(dialog, 'Live').click();
  await expect.poll(async () => away((await live()).left, staticColour(0)), { timeout: 30000 }).toBeLessThan(TOLERANCE);
  // Nothing in the picture is the clear colour: the overlay pass kept the mesh pass's picture under it.
  expect(away((await live()).wallAside, BACKGROUND)).toBeGreaterThan(TOLERANCE);
});

test('the phone\'s marker stays over the live sheet and the wall: the overlay pass does not cover it', async ({ page }) => {
  await openBehindTheWall(page, folder);
  // Frame 0's camera is at (0, EYE_M, 0), where the marker is: a cone pointing -z, so the viewer at z = 1 sees its base, a disc at z = 0.25 (half
  // its length, 0.25 of the stand unit, 2 m here: the scan is 16 m long) and 0.17 m (a third of that length) in radius. Behind it from the viewer are
  // the wall and the sheet. The marker is drawn without depth testing, so it is on top of both, as before the overlay pass; the middle of the
  // view is the sheet's mover patch (its picture's yellow, 35 from the marker's colour), the disc's edge, 0.1 m aside, is the sheet's plain red.
  const spots = { middle: [0, EYE_M, 0.25], edge: [0.1, EYE_M, 0.25] } as const;
  const marker = () => drawnAt(page, VIEW, spots);
  await expect.poll(async () => away((await marker()).edge, MARKER), { timeout: 15000, message: 'the marker shows over the sheet' }).toBeLessThan(TOLERANCE);
  // Flat and unlit, its colour comes out of the sRGB round trip within a level or two: a sheet's colour under it would be off by more.
  expect(away((await marker()).middle, MARKER)).toBeLessThan(FLAT_TOLERANCE);
});
