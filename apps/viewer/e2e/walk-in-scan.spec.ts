import { test, expect, type Locator, type Page } from '@playwright/test';
import { FAST_MPS, WALK_MPS } from '../src/lib/walk';
import { BODY_M } from '../src/lib/solid';
import { PHONE_BACK_M } from '../src/lib/meshStand';
import { DAY } from './fixtures/scanScene';
import { TOLERANCE, away, drawnAt } from './fixtures/meshView';
import { serveObjects } from './fixtures/objects';
import { EYE_M, PAINTED_COLOUR, PLANE_M, REPLAY, type TrackAnswers, type TrackFolder, WALL_X, key, makeTrackFolder, serveTrack } from './fixtures/track';

// Walking in a scan with a replay (components/live/WalkLayer.tsx, docs/scan-replay.md "Walk"): the keys, the drag and the thumb, the eye's height, the wall, the way back to the stand, the keys that
// stay the page's, and the views that a model painted (PaintedLayer.tsx). The scan is the specs' own: a phone that goes along -z at 1 m/s and looks ahead.

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());
test.afterEach(({ page }) => page.unrouteAll({ behavior: 'ignoreErrors' })); // a walk asks for painted views again and again, and may be asking as the page goes

const VIEW = '[role="dialog"] [data-testid="mesh-view"]';
interface Walk { x: number; y: number; z: number; yaw: number; vx: number; vz: number; reach: number; solid: boolean; locked: boolean }
const walk = (page: Page) => page.evaluate(() => (window as unknown as { __walk?: unknown }).__walk ?? null) as Promise<Walk | null>;
const camera = (page: Page) => page.evaluate(() => (window as any).__mesh.camera.position.toArray().map((v: number) => Math.round(v * 100) / 100) as number[]);
const video = (page: Page) => page.evaluate(() => {
  const v = document.querySelector('[role="dialog"] video') as HTMLVideoElement;
  return { paused: v.paused, t: v.currentTime, loop: v.loop };
});
const button = (dialog: Locator) => dialog.getByRole('button', { name: 'Walk', exact: true });

/** The scan's dialog in its Mesh view, the video at 1 s. */
async function open(page: Page, over: Partial<TrackAnswers> = {}, objects = false): Promise<{ dialog: Locator; answers: TrackAnswers }> {
  const answers = await serveTrack(page, folder, { replay: REPLAY, ...over });
  if (objects) await serveObjects(page);
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh', exact: true }).click();
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 1; });
  return { dialog, answers };
}

/** Walk pressed, and the walk begun: the walls are known. */
async function begin(page: Page, dialog: Locator): Promise<Walk> {
  await button(dialog).click();
  await expect.poll(async () => (await walk(page))?.solid, { timeout: 15000 }).toBe(true);
  return (await walk(page))!;
}

/** The place after ``keys`` were held for ``ms`` of the page's own time. */
async function hold(page: Page, keys: string[], ms: number): Promise<{ from: Walk; to: Walk; s: number }> {
  const from = (await walk(page))!;
  const began = await page.evaluate(() => performance.now());
  for (const k of keys) await page.keyboard.down(k);
  await page.waitForTimeout(ms);
  for (const k of keys) await page.keyboard.up(k);
  const s = (await page.evaluate(() => performance.now()) - began) / 1000;
  await expect.poll(async () => { const w = (await walk(page))!; return Math.hypot(w.vx, w.vz); }).toBeLessThan(0.01);
  return { from, to: (await walk(page))!, s };
}

/** Turns the look by a drag of the mouse over the view, ``px`` to the right. The page may not hold the mouse here, as in a browser without pointer lock. */
async function drag(page: Page, px: number): Promise<void> {
  const box = (await page.locator(VIEW).boundingBox())!;
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + px / 2, y, { steps: 3 });
  await page.mouse.move(x + px, y, { steps: 3 });
  await page.mouse.up();
}
const noLock = (page: Page) => page.addInitScript(() => { (Element.prototype as { requestPointerLock?: unknown }).requestPointerLock = undefined; });

test('the keys walk at a person\'s pace and the eye stays at the phone\'s height; Escape leaves the walk and not the dialog, back at the stand', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page);
  await dialog.getByRole('group', { name: 'Stand' }).getByRole('button', { name: 'Behind' }).click();
  await expect.poll(async () => (await camera(page))[1]).toBeGreaterThan(EYE_M + 0.4);
  const start = await begin(page, dialog);
  await expect(button(dialog)).toHaveAttribute('aria-pressed', 'true');
  expect(start).toMatchObject({ x: 0, y: EYE_M });
  expect(Math.abs(start.yaw)).toBeLessThan(0.01);
  const ahead = await hold(page, ['w'], 1000);
  expect(ahead.to.z).toBeLessThan(ahead.from.z - 0.6 * WALK_MPS);
  expect(ahead.to.z).toBeGreaterThan(ahead.from.z - WALK_MPS * (ahead.s + 0.3));
  expect(ahead.to).toMatchObject({ x: 0, y: EYE_M });
  expect(await camera(page)).toEqual([0, EYE_M, Math.round(ahead.to.z * 100) / 100]);
  const back = await hold(page, ['Shift', 'ArrowDown'], 1000);
  expect(back.to.z - back.from.z).toBeGreaterThan(0.6 * FAST_MPS);
  const side = await hold(page, ['a'], 500);
  expect(side.to.x).toBeLessThan(-0.3);
  await page.keyboard.press('Escape');
  await expect.poll(() => walk(page)).toBeNull();
  await expect(button(dialog)).toHaveAttribute('aria-pressed', 'false');
  await expect(dialog.getByRole('group', { name: 'Stand' }).getByRole('button', { name: 'Behind' })).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(async () => (await camera(page))[1]).toBeGreaterThan(EYE_M + 0.4);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
});

test('time goes on, round and round; the space bar stops it and not the day\'s, and leaving gives the video back as it was', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page);
  expect(await video(page)).toMatchObject({ paused: true, loop: false });
  await begin(page, dialog);
  await expect.poll(async () => (await video(page)).paused).toBe(false);
  expect((await video(page)).loop).toBe(true);
  await page.keyboard.press(' ');
  await expect.poll(async () => (await video(page)).paused).toBe(true);
  await expect(button(dialog)).toHaveAttribute('aria-pressed', 'true'); // the button that has the focus was not pressed by it
  await dialog.getByRole('button', { name: 'Play', exact: true }).click();
  await expect.poll(async () => (await video(page)).paused).toBe(false);
  await dialog.getByRole('button', { name: 'Stop walking' }).click();
  await expect.poll(() => video(page)).toMatchObject({ paused: true, loop: false });
  await expect.poll(() => walk(page)).toBeNull();
  await expect(dialog.getByRole('group', { name: 'Stand' }).getByRole('button', { name: 'Phone' })).toHaveAttribute('aria-pressed', 'true');
  const at = (await video(page)).t;
  await expect.poll(() => camera(page)).toEqual([0, EYE_M, expect.closeTo(PHONE_BACK_M - at, 0)]);
});

test('a drag turns the look; a wall stops the walker; looking back, where nothing was filmed, is said', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page, { wall: true });
  await begin(page, dialog);
  await expect(dialog.getByText('Little was filmed here')).toHaveCount(0);
  for (let k = 0; k < 8 && Math.abs((await walk(page))!.yaw + Math.PI / 2) > 0.3; k++) await drag(page, -200); // the place under the pointer goes with it: the look goes right
  const right = (await walk(page))!;
  expect(right.yaw).toBeLessThan(-1.2);
  await hold(page, ['w'], 2500);
  const at = (await walk(page))!;
  expect(at.x).toBeGreaterThan(0.6);
  expect(at.x).toBeLessThan(WALL_X - BODY_M + 0.1);
  for (let k = 0; k < 8 && (await walk(page))!.yaw > -2.9; k++) await drag(page, -200);
  const note = dialog.getByText('Little was filmed here');
  await expect(note).toBeVisible();
  // To be read: not under the scan's controls or the walk's.
  const [said, ...rows] = await Promise.all([note, dialog.locator('.splat__controls'), dialog.locator('.walk__bar')].map(async (part) => (await part.boundingBox())!));
  for (const row of rows) expect(said.y >= row.y + row.height || said.y + said.height <= row.y).toBe(true);
  expect((await walk(page))!.reach).toBeLessThan(0.1);
});

test('where the page may hold the mouse it turns the look, and letting it go is the Escape that leaves; another window is not', async ({ page }) => {
  // A browser without a screen has no mouse to hold: what the page is told is played here.
  await page.addInitScript(() => {
    let held: Element | null = null;
    const tell = (next: Element | null) => { held = next; document.dispatchEvent(new Event('pointerlockchange')); };
    Object.defineProperty(document, 'pointerLockElement', { get: () => held });
    Element.prototype.requestPointerLock = function (this: Element) { tell(this); return Promise.resolve(); };
    document.exitPointerLock = () => tell(null);
    let focus = true;
    document.hasFocus = () => focus;
    Object.assign(window, { __free: (still: boolean) => { focus = still; tell(null); } });
  });
  const { dialog } = await open(page);
  await begin(page, dialog);
  await expect.poll(async () => (await walk(page))!.locked).toBe(true);
  const move = (x: number) => page.locator(VIEW).evaluate((view, by) => view.dispatchEvent(new PointerEvent('pointermove', { movementX: by, pointerId: 1 })), x);
  await move(250);
  await expect.poll(async () => (await walk(page))!.yaw).toBeCloseTo(-Math.PI / 5, 1); // the mouse to the right: the look to the right
  const free = (still: boolean) => page.evaluate((focus) => (window as unknown as { __free: (focus: boolean) => void }).__free(focus), still);
  await free(false); // the person went to another window
  await page.waitForTimeout(400);
  expect(await walk(page)).toMatchObject({ locked: false });
  await page.locator(VIEW).click();
  await expect.poll(async () => (await walk(page))!.locked).toBe(true);
  await page.keyboard.press('Control+k'); // a field to type in gives the mouse back, and the walk goes on
  await expect.poll(async () => (await walk(page))?.locked).toBe(false);
  await page.keyboard.press('Control+k');
  await page.waitForTimeout(300);
  await page.locator(VIEW).click();
  await expect.poll(async () => (await walk(page))?.locked).toBe(true);
  await free(true);
  await expect.poll(() => walk(page)).toBeNull();
  await expect(dialog).toBeVisible();
});

test('keys that a person types, and the page\'s own shortcuts, are not the walk\'s', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page);
  await begin(page, dialog);
  await page.keyboard.press('Control+k');
  const ask = page.getByRole('textbox', { name: 'Question' });
  await expect(ask).toBeFocused();
  const from = (await walk(page))!;
  await page.keyboard.type('was  dad there');
  await expect(ask).toHaveValue('was  dad there');
  await page.waitForTimeout(300);
  expect(await walk(page)).toMatchObject({ x: from.x, z: from.z });
  expect((await video(page)).paused).toBe(false);
  await page.keyboard.press('Control+k');
  await expect(ask).toHaveCount(0);
  expect(await walk(page)).not.toBeNull();
  const { to } = await hold(page, ['w'], 600);
  expect(to.z).toBeLessThan(from.z - 0.3);
});

test('a scan of before replays has no walk, and is as it was', async ({ page }) => {
  const { dialog } = await open(page, { replay: null });
  await expect(dialog.getByRole('group', { name: 'Stand' }).getByRole('button')).toHaveCount(3);
  await expect(button(dialog)).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: 'Photos' })).toHaveCount(0);
});

test('the photographs switched off end the walk: it is made of them', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page);
  await begin(page, dialog);
  await dialog.getByRole('button', { name: 'Photos' }).click();
  await expect(button(dialog)).toHaveCount(0);
  await expect.poll(() => walk(page)).toBeNull();
  await dialog.getByRole('button', { name: 'Photos' }).click();
  await expect(button(dialog)).toHaveAttribute('aria-pressed', 'false'); // and it does not begin again by itself
});

const painted = (page: Page) => page.evaluate(() => (window as unknown as { __painted?: { views: number; drawn: number; heldMs: number } }).__painted ?? null);

test('what a model painted is drawn in a walk alone, once it is switched on, with its badge, and only where nothing was filmed; more of it comes while one walks', async ({ page }) => {
  await noLock(page);
  const { dialog, answers } = await open(page, { painted: 2 });
  const imagined = dialog.getByRole('button', { name: 'Imagined', exact: true });
  await expect(imagined).toHaveCount(0);
  await begin(page, dialog);
  await expect(imagined).toHaveAttribute('aria-pressed', 'false', { timeout: 10000 });
  expect(await painted(page)).toBeNull();
  expect(answers.asked.get('painted view.png')).toBeUndefined(); // off: not even asked for
  await imagined.click();
  await expect.poll(async () => (await painted(page))?.views, { timeout: 15000 }).toBe(2);
  expect((await painted(page))!.drawn).toBe(0); // it looks ahead, and what was painted is to the left
  await expect(dialog.getByText('Imagined', { exact: true })).toHaveCount(0);
  for (let k = 0; k < 8 && (await walk(page))!.yaw < 1.3; k++) await drag(page, 200);
  await expect.poll(async () => (await painted(page))!.drawn, { timeout: 15000 }).toBeGreaterThan(0);
  await expect(dialog.getByText('Imagined', { exact: true })).toBeVisible();
  const at = (await walk(page))!;
  const left = [-PLANE_M, EYE_M + 0.3, at.z];
  await expect.poll(async () => away((await drawnAt(page, VIEW, { left })).left, PAINTED_COLOUR), { timeout: 15000 }).toBeLessThan(TOLERANCE);
  // The mesh is real: its ground is over the painted plane.
  expect(away((await drawnAt(page, VIEW, { ground: [-1.2, 0, at.z] })).ground, PAINTED_COLOUR)).toBeGreaterThan(TOLERANCE);
  await expect(dialog.getByText('Little was filmed here')).toHaveCount(0); // painted: the picture holds
  answers.painted = 5;
  await expect.poll(async () => (await painted(page))?.views, { timeout: 15000 }).toBe(5);
  console.log('taking new painted views held the page for at most', (await painted(page))!.heldMs.toFixed(2), 'ms');
  await imagined.click();
  await expect.poll(() => painted(page)).toBeNull();
  await expect(dialog.getByText('Imagined', { exact: true })).toHaveCount(0);
  await expect(dialog.getByText('Little was filmed here')).toBeVisible();
  await imagined.click();
  await page.keyboard.press('Escape');
  await expect.poll(() => walk(page)).toBeNull();
  await expect.poll(() => painted(page)).toBeNull();
  await expect(imagined).toHaveCount(0);
});

test('people are drawn where they are at the time, and the place from photographs of any time, for somebody who has walked away', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page);
  await begin(page, dialog);
  await page.keyboard.press(' ');
  await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 4; });
  const state = () => page.evaluate(() => (window as any).__replay);
  await expect.poll(state, { timeout: 15000 }).toMatchObject({ frame: key(40), photos: 1, state: 'drawn', settled: true }); // what moves, from the time's own alone: the walker is 3 m behind the phone
  expect((await state()).fills).toBeGreaterThan(0);
});

test('a walk begins among the people as they were filmed; its own switch brings the figures, over the place as it was, and the stands keep theirs', async ({ page }) => {
  await noLock(page);
  const { dialog } = await open(page, {}, true);
  const figures = dialog.getByRole('button', { name: 'Figures', exact: true });
  const state = () => page.evaluate(() => (window as any).__replay);
  await expect(figures).toHaveAttribute('aria-pressed', 'true');
  // At the stand with the figures, nobody was taken from a photograph yet. A depth step was then mixed with the picture's corners and not with what is beside it: the measure of it came from an empty slot.
  await expect.poll(state, { timeout: 15000 }).toMatchObject({ state: 'drawn', settled: true });
  const { soft } = await state();
  expect(soft).toBeGreaterThan(0);
  expect(soft).toBeLessThan(100);
  await begin(page, dialog);
  await expect(figures).toHaveAttribute('aria-pressed', 'false');
  await page.keyboard.press(' ');
  await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 4; });
  await expect.poll(state, { timeout: 15000 }).toMatchObject({ frame: key(40), photos: 1, settled: true });
  // Over the people's heads, where the photographs of other times are.
  const spots = { left: [-0.9, 1.45, -3], right: [0.9, 1.45, -3], over: [0, 1.5, -3] };
  const filmed = await drawnAt(page, VIEW, spots);
  await figures.click();
  await expect.poll(state, { timeout: 15000 }).toMatchObject({ frame: key(40), photos: 0, settled: true });
  expect((await state()).fills).toBeGreaterThan(0);
  await expect.poll(() => page.evaluate(() => (window as any).__objects?.drawn ?? 0)).toBeGreaterThan(0);
  const among = await drawnAt(page, VIEW, spots);
  for (const spot of Object.keys(spots)) expect(away(among[spot], filmed[spot]), spot).toBeLessThan(TOLERANCE);
  await dialog.getByRole('button', { name: 'Stop walking' }).click();
  await expect(figures).toHaveAttribute('aria-pressed', 'true');
  await begin(page, dialog);
  await expect(figures).toHaveAttribute('aria-pressed', 'false'); // each walk begins so
});

test.describe('touched', () => {
  test.use({ hasTouch: true });
  test('a thumb on the stick walks and a finger on the picture looks', async ({ page }) => {
    const { dialog } = await open(page);
    await begin(page, dialog);
    const stick = dialog.getByTestId('walk-stick');
    await expect(stick).toBeVisible();
    const box = (await stick.boundingBox())!;
    const finger = await page.context().newCDPSession(page);
    const touch = (type: 'touchStart' | 'touchMove' | 'touchEnd', points: { x: number; y: number; id: number }[]) => finger.send('Input.dispatchTouchEvent', { type, touchPoints: points });
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    const from = (await walk(page))!;
    await touch('touchStart', [{ x, y, id: 1 }]);
    await touch('touchMove', [{ x, y: y - 40, id: 1 }]);
    await expect.poll(async () => (await walk(page))!.z).toBeLessThan(from.z - 0.5);
    const view = (await page.locator(VIEW).boundingBox())!;
    const [u, v] = [view.x + view.width * 0.6, view.y + view.height * 0.5];
    await touch('touchStart', [{ x, y: y - 40, id: 1 }, { x: u, y: v, id: 2 }]);
    await touch('touchMove', [{ x, y: y - 40, id: 1 }, { x: u + 150, y: v, id: 2 }]);
    await expect.poll(async () => (await walk(page))!.yaw).toBeGreaterThan(0.1);
    await touch('touchEnd', []);
    await expect.poll(async () => { const w = (await walk(page))!; return Math.hypot(w.vx, w.vz); }).toBeLessThan(0.01);
  });
});
