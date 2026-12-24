import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { groundPictures, textureColour } from './fixtures/groundPicture';
import { away, drawnAt, flatQuadsGlb } from './fixtures/meshView';
import { EYE, PLACE_WALL_M, makePresentFolder, servePresent, type PresentFolder } from './fixtures/present';

// The backdrop (docs/live.md, "The backdrop"): soft sky and ground in the video's own colours, drawn behind everything a scan holds, where no frame saw
// anything. The API is mocked with the scan of fixtures/present.ts: a wall 4.2 m ahead of a camera that looks along -z, and nothing past ``BACK``, where
// there is only the backdrop: its sky by elevation, and its ground on the level ``PLANE``, coloured by fixtures/groundPicture.ts' picture a metre a texel.

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;
const PLANE = -0.6;
const SKY = [{ deg: 0, rgb: [210, 220, 230] }, { deg: 10, rgb: [150, 180, 220] }, { deg: 90, rgb: [60, 100, 180] }];
const BACKDROP = { file: 'splat/backdrop.json', sky: SKY, room: null, ground: { plane: PLANE, file: 'splat/backdrop.jpg', bounds: { min: [-30, -30], max: [30, 30] } } };
const NOTHING = { splat: [11, 12, 14], mesh: [11, 13, 16] }; // the views' own background
const NEAR = 6; // levels: the canvas's rounding, and the ground picture's filtering

/** Where the views look at the backdrop alone from, along +z: past everything that the scan holds. */
const BACK = [0, 1, 6];
/** A point 10 m ahead of ``BACK``, ``deg`` degrees over its horizon. */
const up = (deg: number): number[] => [BACK[0], BACK[1] + 10 * Math.tan((deg * Math.PI) / 180), BACK[2] + 10];
/** Spots of that view, sky at a stop and between two, ground at the middles of two texels of its map, and the backdrop's own colours there. */
const SPOTS = { ten: up(10), twenty: up(20), near: [0.5, PLANE, 12.5], right: [-3.5, PLANE, 15.5] };
const COLOURS = {
  ten: SKY[1].rgb,
  twenty: SKY[1].rgb.map((v, k) => v + (SKY[2].rgb[k] - v) / 8),
  near: textureColour(30, 42),
  right: textureColour(26, 45),
};

test.describe('the backdrop of a scan', () => {
  let folder: PresentFolder;
  test.beforeAll(async () => {
    test.setTimeout(120_000);
    folder = await makePresentFolder();
  });
  test.afterAll(() => folder?.dispose());

  /** The scan served with this ``backdrop`` in its scene (undefined: none is listed), and its map; counts the asks for the map and for one to be made. */
  async function serve(page: Page, backdrop: unknown, made: unknown = undefined) {
    await servePresent(page, folder, { scene: { backdrop } });
    const asked = { map: 0, make: 0 };
    // The vault's token, as the desktop app gives it to the page: asking for a backdrop needs it.
    await page.addInitScript(() => Object.assign(window, { __DAYCUBE_DESKTOP__: { token: 'a-token' } }));
    await page.route(`**${SCAN}/splat/backdrop.jpg`, (route) => {
      asked.map += 1;
      return route.fulfill({ body: groundPictures().colour, contentType: 'image/png' });
    });
    await page.route(new RegExp(`/api/moment/${MOMENT}/backdrop\\?`), (route) => {
      asked.make += 1;
      expect(route.request().method()).toBe('POST');
      return made === undefined ? route.fulfill({ status: 409, json: { detail: 'none' } }) : route.fulfill({ json: { backdrop: made } });
    });
    return asked;
  }

  type Holder = '__splat' | '__mesh';
  const VIEW = { __splat: '[data-testid="splat-view"]', __mesh: '[data-testid="mesh-view"]' } as const;
  const drawn = (page: Page) => page.evaluate(() => (window as unknown as { __backdrop?: { drawn: boolean } }).__backdrop?.drawn ?? false);

  /** Puts the view's camera at ``eye``, looking along (0, 0, ``z``), and reads ``spots`` there. */
  async function look(page: Page, holder: Holder, eye: readonly number[], z: 1 | -1, within: string, spots: Record<string, readonly number[]>) {
    await page.evaluate(({ holder, eye, z }) => {
      const v = (window as any)[holder];
      if (holder === '__mesh') return v.pin(eye, [0, 0, z], [0, 1, 0], 60);
      v.camera.position.set(...eye);
      v.controls.target.set(eye[0], eye[1], eye[2] + 4 * z);
      v.controls.update();
      v.touch(3000);
    }, { holder, eye: [...eye], z });
    await page.waitForTimeout(500);
    return drawnAt(page, `${within} ${VIEW[holder]}`, spots, holder);
  }

  async function openDialog(page: Page): Promise<Locator> {
    await page.goto(`/?date=${DAY}`);
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await dialog.getByRole('group', { name: 'Layer' }).getByRole('button', { name: 'Memory', exact: true }).click();
    const box = (await dialog.getByTestId('splat-view').boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2); // stops following
    return dialog;
  }

  /** The view shows the backdrop's own colours behind the camera. */
  async function showsBackdrop(page: Page, holder: Holder, within: string) {
    await expect.poll(() => drawn(page), { timeout: 30000 }).toBe(true);
    await expect.poll(async () => away((await look(page, holder, BACK, 1, within, SPOTS)).near, COLOURS.near), { timeout: 30000 }).toBeLessThan(NEAR);
    const seen = await look(page, holder, BACK, 1, within, SPOTS);
    for (const spot of Object.keys(SPOTS) as (keyof typeof SPOTS)[]) expect(away(seen[spot], COLOURS[spot]), `${spot}: ${seen[spot]}`).toBeLessThan(NEAR);
  }

  test('the Splat and the Mesh view draw sky and ground where the scan has nothing, and the scan over them', async ({ page }) => {
    test.setTimeout(180_000);
    const wall = { wall: [0.3, 1.2, -PLACE_WALL_M] };
    await serve(page, null);
    await openDialog(page);
    const bare = await look(page, '__splat', EYE, -1, '[role="dialog"]', wall);
    const empty = await look(page, '__splat', BACK, 1, '[role="dialog"]', SPOTS);
    for (const spot of Object.values(empty)) expect(away(spot, NOTHING.splat)).toBeLessThan(NEAR);
    expect(await drawn(page)).toBe(false);

    await serve(page, BACKDROP);
    const GREY = [0.4, 0.4, 0.4] as [number, number, number];
    await page.route(`**${SCAN}/mesh/scene.glb`, (route) => route.fulfill({ body: flatQuadsGlb([{ y: -1, x: [-3, 3], z: [-6, 0], colour: GREY }], 'Open3D'), contentType: 'model/gltf-binary' }));
    const dialog = await openDialog(page);
    await showsBackdrop(page, '__splat', '[role="dialog"]');
    const over = await look(page, '__splat', EYE, -1, '[role="dialog"]', wall);
    expect(away(over.wall, bare.wall), `the wall ${over.wall}, ${bare.wall} without a backdrop`).toBeLessThan(NEAR);
    // Nothing is said of it but a tooltip, and it is not the Imagined layer: no switch, no badge.
    await expect(dialog.getByRole('button', { name: '3D', exact: true })).toHaveAttribute('title', "Where nothing was filmed: soft sky and ground in the video's own colours");
    await expect(dialog.getByRole('button', { name: 'Imagined', exact: true })).toHaveCount(0);

    await dialog.getByRole('button', { name: 'Mesh', exact: true }).click();
    await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await showsBackdrop(page, '__mesh', '[role="dialog"]');
    // The mesh, one grey level quad that lies under the backdrop's plane, is over it all the same: what the scan holds is never behind it. (From under the
    // ground's own picture, which would be over both.) Its colour is the one it was given: Open3D writes the video's, and the backdrop beside it is the same.
    const quad = (await look(page, '__mesh', [0, 0, 2], -1, '[role="dialog"]', { quad: [0, -1, -4] })).quad;
    expect(away(quad, GREY.map((v) => 255 * v)), `the grey mesh: ${quad}`).toBeLessThan(NEAR);
  });

  test("the day's stage draws it", async ({ page }) => {
    test.setTimeout(120_000);
    await serve(page, BACKDROP);
    await page.goto(`/?date=${DAY}`);
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    const stage = page.getByRole('main', { name: 'Diorama' });
    await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await page.getByRole('button', { name: /^\d\d:\d\d LiDAR scan$/ }).first().click(); // the playhead just before the scan: the place
    const box = (await stage.getByTestId('splat-view').boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await showsBackdrop(page, '__splat', '[data-testid="scan-stage"]');
  });

  test("a video's scan with none listed is given one, once an opening, and one that cannot be is drawn as it was", async ({ page }) => {
    test.setTimeout(180_000);
    const asked = await serve(page, undefined, BACKDROP);
    await openDialog(page);
    await showsBackdrop(page, '__splat', '[role="dialog"]');
    expect(asked.make).toBeGreaterThan(0);
    expect(asked.map).toBeGreaterThan(0);

    const refused = await serve(page, undefined);
    await openDialog(page);
    await expect.poll(() => refused.make, { timeout: 10000 }).toBeGreaterThan(0);
    const empty = await look(page, '__splat', BACK, 1, '[role="dialog"]', SPOTS);
    for (const spot of Object.values(empty)) expect(away(spot, NOTHING.splat)).toBeLessThan(NEAR);
    expect(refused.map).toBe(0);
  });
});
