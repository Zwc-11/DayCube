import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { test, expect, type Locator, type Page } from '@playwright/test';
import { DAY, MOMENT } from './fixtures/scanScene';
import { makeTrackFolder, serveTrack, type SplatAnswers, type TrackFolder, type TrackJobAnswer } from './fixtures/track';

// The scan's photographic splat, trained by a background job on the server (S24; components/modals/SplatJobLine.tsx, lib/useSplatJob.ts, lib/splatLine.ts): the line over the 3D view follows the moment's
// splat job, offers "Make it" where the moment says it is possible, shows a failure or a refusal, and when the job ends reads the moment again without switching the view. The API is mocked as the track's is.

let folder: TrackFolder;
test.beforeAll(async () => {
  test.setTimeout(180_000);
  folder = await makeTrackFolder();
});
test.afterAll(() => folder?.dispose());

const RUNNING: TrackJobAnswer = { status: 'running', message: 'Training the photographic 3D, step 300 of 3000', pct: 10, total: 3000 };
const splat = (over: Partial<SplatAnswers> = {}): SplatAnswers => ({
  possible: true, model: true, trained: false, job: null, retry: { status: 202, body: { job_id: 'splat-1' }, then: RUNNING }, retried: [], ...over,
});

/** With ``SPLAT_SHOTS`` set to a folder, the tests write a picture of the dialog there (the report's). */
async function shot(page: Page, name: string): Promise<void> {
  const dir = process.env.SPLAT_SHOTS;
  if (!dir) return;
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, `${name}.png`), await page.getByRole('dialog').screenshot());
}

/** The scan's dialog, on its Mesh view, the API answering as ``answers`` says. */
async function open(page: Page, answers: SplatAnswers): Promise<{ dialog: Locator; api: Awaited<ReturnType<typeof serveTrack>> }> {
  const api = await serveTrack(page, folder, { splat: answers });
  await page.goto(`/?date=${DAY}`);
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  return { dialog, api };
}
/** The vault's token, as Settings gives it (the page's own bridge): asking for the training needs it. */
const connect = (page: Page) => page.evaluate(async (module) => { (await import(module)).backendBridge.setToken('a-token'); }, '/src/lib/backendBridge.ts');
const line = (dialog: Locator) => dialog.getByTestId('splat-job');
const scene = (dialog: Locator, name: string) => dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name, exact: true });

test('a running job shows its own message and a bar that moves with pct', async ({ page }) => {
  const { dialog, api } = await open(page, splat({ job: RUNNING }));
  await expect(line(dialog)).toHaveAttribute('data-state', 'going');
  await expect(line(dialog)).toContainText('Training the photographic 3D, step 300 of 3000');
  await expect(line(dialog).getByRole('button', { name: 'Make it' })).toHaveCount(0);
  const bar = line(dialog).getByRole('progressbar');
  await expect(bar).toHaveAttribute('value', '10');
  api.splat.job = { status: 'running', message: 'Training the photographic 3D, step 1500 of 3000', pct: 50, total: 3000 };
  await expect(line(dialog)).toContainText('step 1500 of 3000', { timeout: 20000 });
  await expect(bar).toHaveAttribute('value', '50');
  await shot(page, 'running');
});

test('with no job and splat_possible, the button posts once and the line follows the job it returned', async ({ page }) => {
  const { dialog, api } = await open(page, splat());
  await expect(line(dialog)).toHaveAttribute('data-state', 'make');
  await expect(line(dialog)).toContainText('Photographic 3D');
  await shot(page, 'make-it');
  await connect(page);
  await line(dialog).getByRole('button', { name: 'Make it' }).click();
  await expect(line(dialog)).toHaveAttribute('data-state', 'going', { timeout: 20000 });
  await expect(line(dialog)).toContainText('step 300 of 3000');
  expect(api.splat.retried).toEqual(['POST']);
  await expect(line(dialog).getByRole('button')).toHaveCount(0);
});

test('when the job completes the moment is read again and the Splat tab appears, the view staying on Mesh', async ({ page }) => {
  const { dialog, api } = await open(page, splat({ job: RUNNING }));
  await expect(line(dialog)).toHaveAttribute('data-state', 'going');
  await expect(scene(dialog, 'Splat')).toHaveCount(0);
  const reads = api.asked.get('moment') ?? 0;
  api.splat.trained = true;
  api.splat.job = { status: 'complete', message: 'Trained', pct: 100 };
  await expect(scene(dialog, 'Splat')).toBeVisible({ timeout: 25000 });
  expect(api.asked.get('moment')).toBeGreaterThan(reads);
  await expect(line(dialog)).toHaveCount(0);
  // Still on Mesh: its button is the pressed one and the mesh view is the one drawn.
  await expect(scene(dialog, 'Mesh')).toHaveAttribute('aria-pressed', 'true');
  await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready');
  await shot(page, 'completed-on-mesh');
});

test('a trained scan that the API trains again (its splat held its people) shows the job, and reads the moment again when it is done', async ({ page }) => {
  const { dialog, api } = await open(page, splat({ trained: true, possible: false, job: { status: 'queued', message: 'Waiting for the other jobs', pct: 0 } }));
  await expect(line(dialog)).toHaveAttribute('data-state', 'going');
  await expect(line(dialog)).toContainText('Waiting for the other jobs');
  await expect(line(dialog).getByRole('button')).toHaveCount(0);
  const reads = api.asked.get('moment') ?? 0;
  api.splat.job = { status: 'complete', message: 'Trained', pct: 100 };
  await expect.poll(() => api.asked.get('moment') ?? 0, { timeout: 25000 }).toBeGreaterThan(reads);
  await expect(line(dialog)).toHaveCount(0);
  await expect(scene(dialog, 'Mesh')).toHaveAttribute('aria-pressed', 'true');
});

test('a failed job shows its message and the button, and the button asks again', async ({ page }) => {
  const { dialog, api } = await open(page, splat({ job: { status: 'failed', message: 'The trainer stopped: out of memory', pct: 20 } }));
  await expect(line(dialog)).toHaveAttribute('data-state', 'failed');
  await expect(line(dialog)).toContainText('The trainer stopped: out of memory');
  await shot(page, 'failed');
  await connect(page);
  await line(dialog).getByRole('button', { name: 'Make it' }).click();
  await expect(line(dialog)).toHaveAttribute('data-state', 'going', { timeout: 20000 });
  expect(api.splat.retried.length).toBe(1);
});

test('a 409 shows the server\'s reason and no button', async ({ page }) => {
  const reason = 'The depth models are not running on a GPU';
  const { dialog, api } = await open(page, splat({ retry: { status: 409, body: { detail: reason }, then: null } }));
  await connect(page);
  await line(dialog).getByRole('button', { name: 'Make it' }).click();
  await expect(line(dialog)).toHaveAttribute('data-state', 'refused');
  await expect(line(dialog)).toContainText(reason);
  await expect(line(dialog).getByRole('button')).toHaveCount(0);
  expect(api.splat.retried.length).toBe(1);
  await shot(page, 'refused');
});

test('a moment whose splat_possible is false and with no job shows no line; nor does one whose API says nothing', async ({ page }) => {
  for (const possible of [false, undefined]) {
    const { dialog, api } = await open(page, splat({ possible }));
    await expect.poll(() => api.asked.get('splat-jobs') ?? 0, { timeout: 15000 }).toBeGreaterThan(0); // the job was asked after (the scan is a model's and not trained)
    await page.waitForTimeout(500);
    await expect(line(dialog)).toHaveCount(0);
    await page.reload();
  }
});

test('a LiDAR scan is unchanged: no line, and the splat job is not asked after', async ({ page }) => {
  const { dialog, api } = await open(page, splat({ possible: false, model: false }));
  await page.waitForTimeout(1500);
  await expect(line(dialog)).toHaveCount(0);
  expect(api.asked.get('splat-jobs') ?? 0).toBe(0);
});
