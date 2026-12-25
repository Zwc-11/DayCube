import { test, expect, type Locator, type Page } from '@playwright/test';
import { PHONE_BACK_M } from '../src/lib/meshStand';
import { REACH_M } from '../src/lib/replay';
import { DAY } from './fixtures/scanScene';
import { TOLERANCE, away, drawnAt } from './fixtures/meshView';
import { EYE_M, PLANE_M, REPLAY, type TrackFolder, key, makeTrackFolder, moverColour, serveTrack, staticColour } from './fixtures/track';

// The replay in Live (components/live/ReplayLayer.tsx, docs/scan-replay.md): as far as it was measured better the photographs are drawn by it and the track's sheet of the present is not; farther,
// with the switch off, without one, and where the GPU refuses it, Live is the track's sheet. A scan with a replay opens Live on the phone's path, and a stand picked there is remembered; one of
// before there were replays stays as it was. Over a trained splat the photographs are drawn at the stands on the phone alone. The track is the specs' own (fixtures/track.ts): a plane 2 m ahead of a
// camera that walks at 1 m/s, a patch of it moving.

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());

const VIEW = '[role="dialog"] [data-testid="mesh-view"]';
const state = (page: Page) =>
  page.evaluate(() => {
    const w = window as unknown as { __replay?: { frame: string | null; photos: number; still: number; state: string }; __track?: { frame: string | null; drawnFrames: number } };
    return { replay: w.__replay ?? null, sheets: w.__track?.drawnFrames ?? -1, sheet: w.__track?.frame ?? null };
  });

async function open(page: Page, scene: 'Mesh' | 'Splat' = 'Mesh'): Promise<Locator> {
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: scene, exact: true }).click();
  await expect(dialog.getByTestId(scene === 'Mesh' ? 'mesh-view' : 'splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 3; });
  return dialog;
}

/** The camera ``back`` metres behind the phone's place at 3 s, looking as it looked. */
const stand = (page: Page, back: number) => page.evaluate((at) => (window as any).__mesh.pin(at, [0, 0, -1], [0, 1, 0], 60), [0, EYE_M, -3 + back]);

const DRAWN = { frame: key(30), t: 3, photos: 6, still: 1, state: 'drawn' };
const spots = { still: [0.7, EYE_M, -3 - PLANE_M], mover: [0, EYE_M, -3 - PLANE_M] };

test('as far as it was measured better the photographs are drawn, what moves from the one at the time; farther Live is the sheet', async ({ page }) => {
  await serveTrack(page, folder, { movers: true, replay: REPLAY });
  await open(page);
  await stand(page, 0);
  await expect.poll(() => state(page), { timeout: 30000 }).toEqual({ replay: { ...DRAWN, fills: expect.any(Number), soft: expect.any(Number), settled: true }, sheets: 0, sheet: null });
  await expect.poll(async () => away((await drawnAt(page, VIEW, spots)).still, staticColour(30)), { timeout: 15000 }).toBeLessThan(TOLERANCE);
  expect(away((await drawnAt(page, VIEW, spots)).mover, moverColour(30))).toBeLessThan(TOLERANCE);
  await stand(page, REACH_M - 0.1);
  await expect.poll(() => state(page)).toMatchObject({ replay: DRAWN, sheets: 0 });
  await stand(page, REACH_M + 0.1); // whole or not at all: nobody is drawn by both
  await expect.poll(() => state(page)).toMatchObject({ replay: { frame: null, still: 0 }, sheets: 1, sheet: key(30) });
  await expect.poll(async () => away((await drawnAt(page, VIEW, spots)).still, staticColour(30))).toBeLessThan(TOLERANCE);
});

test('a history is drawn without the present, which the photographs have; the switch gives Live without them back, and is remembered', async ({ page }) => {
  await serveTrack(page, folder, { movers: true, replay: REPLAY });
  let dialog = await open(page);
  await stand(page, 0);
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: DRAWN, sheets: 0 });
  await dialog.getByLabel('History').fill('1');
  await expect.poll(() => state(page)).toMatchObject({ replay: DRAWN, sheets: 9, sheet: null });
  const photos = () => dialog.getByRole('button', { name: 'Photos' });
  await expect(photos()).toHaveAttribute('aria-pressed', 'true');
  await photos().click();
  await expect.poll(() => state(page)).toMatchObject({ replay: { frame: null }, sheets: 10, sheet: key(30) });
  dialog = await open(page);
  await stand(page, 0);
  await expect(photos()).toHaveAttribute('aria-pressed', 'false');
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ sheets: 1, sheet: key(30) });
});

test('a scan of before replays is asked nothing and stays as it was; one that could have a replay, whatever its cameras, has it the next time it is opened', async ({ page }) => {
  // The vault's token, as the desktop app gives it to the page: asking for a replay needs it.
  await page.addInitScript(() => Object.assign(window, { __DAYCUBE_DESKTOP__: { token: 'a-token' } }));
  const answers = await serveTrack(page, folder, { replay: undefined });
  const asWithout = async (dialog: Locator) => {
    await pressed(dialog, 'Behind');
    await expect(stands(dialog).getByRole('button')).toHaveCount(3);
    await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ sheets: 1, sheet: key(30) });
  };
  await asWithout(await open(page));
  expect(answers.asked.get('replay')).toBeUndefined();
  answers.refined = false; // a track of this version, whose cameras could not be put right
  await asWithout(await open(page));
  await expect.poll(() => answers.asked.get('replay') ?? 0).toBeGreaterThan(0);
  await page.waitForTimeout(1000);
  expect(await state(page)).toMatchObject({ replay: null, sheets: 1 }); // the view that a person is in does not change under them
  answers.replay = REPLAY; // as scene.json has it from then on
  await pressed(await open(page), 'Phone');
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: { frame: key(30), state: 'drawn' }, sheets: 0 });
  const asked = answers.asked.get('replay');
  answers.replay = { track: 'a'.repeat(32), failed: true };
  await asWithout(await open(page));
  expect(answers.asked.get('replay')).toBe(asked);
});

for (const [what, holds] of [['resolves', 'uBeforeDepth'], ['lifts the photographs', 'uMatte']]) {
  test(`where the GPU refuses the program that ${what}, Live is the sheet`, async ({ page }) => {
    await page.addInitScript((mark) => {
      const own = WebGL2RenderingContext.prototype.shaderSource;
      WebGL2RenderingContext.prototype.shaderSource = function (shader: WebGLShader, source: string) {
        own.call(this, shader, source.includes(mark) ? 'refused' : source);
      };
    }, holds);
    await serveTrack(page, folder, { movers: true, replay: REPLAY });
    await open(page);
    await stand(page, 0);
    await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: { frame: null, state: 'refused' }, sheets: 1, sheet: key(30) });
    await expect.poll(async () => away((await drawnAt(page, VIEW, spots)).still, staticColour(30))).toBeLessThan(TOLERANCE);
    expect(away((await drawnAt(page, VIEW, spots)).mover, moverColour(30))).toBeLessThan(TOLERANCE);
  });
}

test('a view that is closed gives its GPU memory back', async ({ page }) => {
  await page.addInitScript(() => {
    const made = new Set<WebGLRenderingContext>();
    const own = HTMLCanvasElement.prototype.getContext as (...args: unknown[]) => unknown;
    (HTMLCanvasElement.prototype as { getContext: unknown }).getContext = function (this: HTMLCanvasElement, ...args: unknown[]) {
      const context = own.apply(this, args);
      if (context instanceof WebGL2RenderingContext) made.add(context as unknown as WebGLRenderingContext);
      return context;
    };
    Object.assign(window, { __alive: () => [...made].filter((context) => !context.isContextLost()).length });
  });
  await serveTrack(page, folder, { movers: true, replay: REPLAY });
  const alive = () => page.evaluate(() => (window as unknown as { __alive: () => number }).__alive());
  await open(page);
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: { state: 'drawn' } });
  const inDialog = await alive();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect.poll(alive, { timeout: 10000 }).toBeLessThan(inDialog);
  await page.waitForTimeout(1500); // the stage behind the dialog makes its own again a moment after
  const outside = await alive();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  await expect(page.getByRole('dialog').locator('[data-state="ready"]').first()).toBeVisible({ timeout: 30000 });
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect.poll(alive, { timeout: 10000 }).toBe(outside); // no more each time
});

test('a replay whose page does not load, and a scan with none, leave Live as it is', async ({ page }) => {
  await serveTrack(page, folder, { replay: REPLAY });
  await page.route('**/replay/**/grid000.png', (route) => route.fulfill({ status: 404 }));
  const dialog = await open(page);
  await stand(page, 0);
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: { frame: null, still: 0 }, sheets: 1, sheet: key(30) });
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready');
});

const stands = (dialog: Locator) => dialog.getByRole('group', { name: 'Stand' });
const pressed = (dialog: Locator, name: string) => expect(stands(dialog).getByRole('button', { name, exact: true })).toHaveAttribute('aria-pressed', 'true');
/** The view's camera, metres behind the phone's place at 3 s and over it (the walk is straight along -z). */
const from = (page: Page, view: '__mesh' | '__splat' = '__mesh') =>
  page.evaluate(([name, eye]) => {
    const { x, y, z } = (window as any)[name].camera.position;
    return [x, y - (eye as number), z + 3].map((v) => Math.round(v * 100) / 100);
  }, [view, EYE_M] as const);

test('a scan with a replay opens Live on the phone\'s path; Behind is one click away and as it was, and is remembered; a scan without one opens Behind', async ({ page }) => {
  const answers = await serveTrack(page, folder, { replay: REPLAY });
  let dialog = await open(page);
  await pressed(dialog, 'Phone');
  await expect.poll(() => from(page)).toEqual([0, 0, PHONE_BACK_M]);
  await expect.poll(() => state(page), { timeout: 30000 }).toMatchObject({ replay: { frame: key(30), state: 'drawn' }, sheets: 0 });
  await stands(dialog).getByRole('button', { name: 'Behind' }).click();
  await expect.poll(async () => (await from(page))[2]).toBeGreaterThan(0.89);
  const behind = await from(page);
  dialog = await open(page);
  await pressed(dialog, 'Behind');
  await expect.poll(() => from(page)).toEqual(behind);
  // The same scan without a replay: Behind, at the same place, and no stand on the path; also for a person who last picked Phone.
  await stands(dialog).getByRole('button', { name: 'Phone' }).click();
  await expect.poll(() => from(page)).toEqual([0, 0, PHONE_BACK_M]);
  answers.replay = null;
  dialog = await open(page);
  await pressed(dialog, 'Behind');
  await expect.poll(() => from(page)).toEqual(behind);
  await expect(stands(dialog).getByRole('button')).toHaveCount(3);
});

test('over a trained splat the photographs are drawn on the phone\'s path, and Behind is the present\'s splats as without them', async ({ page }) => {
  await serveTrack(page, folder, { movers: true, replay: REPLAY, splat: { possible: undefined, model: true, trained: true, job: null, retry: { status: 202, body: { job_id: 'splat-1' }, then: null }, retried: [] } });
  const dialog = await open(page, 'Splat');
  const drawn = () => page.evaluate(() => {
    const w = window as unknown as { __replay?: { frame: string | null; still: number; state: string }; __present?: { alive: string[] } };
    return { frame: w.__replay?.frame, still: w.__replay?.still, state: w.__replay?.state, present: w.__present?.alive };
  });
  await pressed(dialog, 'Phone');
  await expect.poll(() => from(page, '__splat'), { timeout: 15000 }).toEqual([0, 0, PHONE_BACK_M]);
  await expect.poll(drawn, { timeout: 30000 }).toEqual({ frame: key(30), still: 1, state: 'drawn', present: [] });
  await stands(dialog).getByRole('button', { name: 'Behind' }).click();
  await expect.poll(drawn, { timeout: 15000 }).toMatchObject({ frame: null, still: 0, present: [key(30)] });
  await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready');
});
