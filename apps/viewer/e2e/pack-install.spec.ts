import { test, expect, type APIRequestContext, type Page } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { readFile, rm } from 'node:fs/promises';
import path from 'node:path';

// A video dropped where the "3D from video" pack is not installed (components/shell/VideoDrop.tsx, PackChip.tsx; docs/desktop.md).
// The API is the real one, started as the desktop app starts it (DAYCUBE_DESKTOP=1, the packs folder, the app's file and the
// pack's interpreter named) but with the pack absent and stand-ins for the two things the pack and the app are
// (fixtures/pack/standin.py, started by scripts/start-api-test.mjs under playwright.pack.config.ts): the app's file, which
// does what the app does to the packs folder for an install over about four seconds, and the pack's interpreter, which
// answers as the depth models do, with a plain depth. Nothing here is mocked: the API's job, its wait and its steps are the
// ones a user's video goes through.
//
// The app also updates a pack that is installed, to its own lock (packs.rs; the stand-in's `update`, begun and ended by the
// test): the first and the last test below are about that. The first must stay first: the API makes its depth models once, for
// as long as it runs, and it is about the models being made when an update ends with nobody waiting for them. The last stays
// after the install's, whose scan is the first that the stand-in's models run (they take longer over it).

const ROOT = path.resolve('.daycube-e2e-pack');
const PACKS = path.join(ROOT, 'packs');
const VIDEO = path.resolve('fixtures/video-walk/walk.mp4');
const SLOW = { timeout: 30_000 };
/** The longest the whole install and the scan's first steps may take: the stand-in's install is four seconds, the gate looks
 *  every second, and a software-rendered first frame comes after. */
const FIRST_FRAME_MS = 90_000;
/** The words of the update: the chip's, as the viewer says them (lib/packWording.ts), and the job's, as the API does
 *  (api/packs.py ``updating_words``), which show until the chip has looked at the pack. */
const UPDATING_CHIP = /Updating the 3D from video pack · \d+ (s|min)/;
const UPDATING_JOB = '3D from video pack is updating';
/** The last line the stand-in's update has written to the pack's log when it begins (standin.py UPDATE_LINES). */
const UPDATE_LOG_LINE = 'Audited 208 packages in 0.1s';
/** What the stand-in's install takes at least: the sum of the waits in fixtures/pack/standin.py's INSTALL_STEPS, less a margin. */
const INSTALL_MIN_MS = 4_000;

const token = async () => (await readFile(path.join(ROOT, 'vault', '.token'), 'utf8')).trim();
/** What the app does to the packs folder for an update of the installed pack: ``begin`` or ``end`` (fixtures/pack/standin.py). */
const update = (stage: 'begin' | 'end') => {
  const done = spawnSync('uv', ['run', 'python', 'apps/viewer/e2e/fixtures/pack/standin.py', 'update', 'poses', stage], {
    env: { ...process.env, DAYCUBE_PACKS: PACKS, DAYCUBE_POSES_PYTHON: path.join(PACKS, 'poses', process.platform === 'win32' ? 'python.cmd' : 'python') },
    encoding: 'utf8',
    windowsHide: true,
  });
  expect(done.status, done.stderr).toBe(0);
};
const calls = async (): Promise<string[][]> =>
  (await readFile(path.join(PACKS, 'app-calls.jsonl'), 'utf8').catch(() => ''))
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line) as string[]);

// Each test starts from a PC without the pack: no state, no log, no interpreter, nothing asked of the app yet.
test.beforeEach(async () => {
  for (const name of ['poses.state', 'poses.log', 'app-calls.jsonl', 'poses']) await rm(path.join(PACKS, name), { recursive: true, force: true });
});

const connect = async (page: Page) => {
  const value = await token();
  await page.evaluate(async ({ modulePath, value }) => {
    (await import(modulePath)).backendBridge.setToken(value);
  }, { modulePath: '/src/lib/backendBridge.ts', value });
};

/** What the page is told of the video's job: its id (from the first time the page asks after it) and every look at it
 *  (`GET /jobs/{id}`). The body of the POST that makes the job is not read: a response is gone from the browser's cache once
 *  the page has moved on. */
interface Watch {
  jobId: () => Promise<string>;
  looks: { status: string; message: string; waiting?: string | null; timeline?: Record<string, number> }[];
}

function watch(page: Page): Watch {
  const looks: Watch['looks'] = [];
  const asked = page.waitForRequest((request) => request.method() === 'GET' && /\/api\/jobs\/[^/?]+$/.test(request.url()));
  const jobId = async () => (await asked).url().split('/').pop()!;
  page.on('response', async (response) => {
    if (response.request().method() !== 'GET' || !/\/api\/jobs\/[^/?]+$/.test(response.url())) return;
    const look = await response.json().catch(() => null);
    if (look) looks.push(look);
  });
  return { jobId, looks };
}

/** Choose the video with the button, as the live-world spec does; the chip says what the API says of its job. */
async function drop(page: Page): Promise<Watch> {
  await page.goto('/');
  await connect(page);
  const watching = watch(page);
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Make a world from a video' }).click()]);
  await chooser.setFiles(VIDEO);
  return watching;
}

const chipOf = (page: Page) => page.getByRole('status', { name: 'Video scan' });

/** What `GET /api/health` says of the depth models: `off` until the API has made them. */
const depthOf = async (request: APIRequestContext) =>
  ((await (await request.get('/api/health')).json()) as { depth: { state: string } }).depth.state;

test('When the app has updated the installed pack, one look at the pack starts the depth models, with no video dropped', async ({ request }) => {
  const depth = () => depthOf(request);
  const look = async () => (await (await request.get('/api/packs/poses')).json()) as Record<string, unknown>;
  expect(await depth()).toBe('off'); // nothing has made them yet: this test is the first, and the API is new

  // The update runs: the pack is installing, and it is an update; a look at it starts nothing, the pack is not there to use.
  update('begin');
  expect(await look()).toMatchObject({ installed: false, installing: true, updating: true, failed: null, can_install: true });
  expect(await depth()).toBe('off');

  // The update ends. The app looks at the pack once, as the desktop app does when it has ended one, and the API starts the
  // depth models, which load in a process of their own: not waiting for a video to be dropped.
  update('end');
  expect(await look()).toMatchObject({ installed: true, installing: false, updating: false, failed: null });
  await expect.poll(depth, SLOW).toMatch(/^(loading|ready)$/);
  expect(await calls()).toEqual([]); // the app was not asked for anything
});

test('Cancel ends a video that waits for its pack, and nothing is installed', async ({ page, request }) => {
  const watching = await drop(page);
  const chip = chipOf(page);

  // The video is accepted and waits: its chip says what is needed, and offers both buttons.
  await expect(chip).toContainText('3D from video needs its pack · about 7 GB, downloaded once', SLOW);
  await expect(chip.getByRole('button', { name: 'Install' })).toBeVisible();
  const id = await watching.jobId();
  const job = await request.get(`/api/jobs/${id}`, { headers: { authorization: `Bearer ${await token()}` } });
  expect(await job.json()).toMatchObject({ status: 'queued', waiting: 'poses' });

  await chip.getByRole('button', { name: 'Cancel' }).click();
  await expect(chip).toHaveCount(0, SLOW);
  const ended = await (await request.get(`/api/jobs/${id}`, { headers: { authorization: `Bearer ${await token()}` } })).json();
  expect(ended).toMatchObject({ status: 'failed', message: 'Cancelled' });
  expect(await calls()).toEqual([]); // the app was never asked for the pack
});

test('Install installs the pack from the chip, and the waiting video then goes through the normal steps to its first 3D frame', async ({ page, request }) => {
  test.setTimeout(FIRST_FRAME_MS + 30_000);
  const watching = await drop(page);
  const chip = chipOf(page);
  // Whether the API has depth models already: it has where the update test ran before this one (the first look at the pack after
  // an update made them), and the scan then has no step of starting them. Alone, the install makes them as the pack comes, and
  // the scan has to wait for their load.
  const warm = (await depthOf(request)) !== 'off';

  // The chip names the pack and its size, then offers Install.
  await expect(chip).toContainText('3D from video needs its pack · about 7 GB, downloaded once', SLOW);
  const install = chip.getByRole('button', { name: 'Install' });
  await expect(install).toBeVisible();
  expect(await calls()).toEqual([]);

  // Install is one POST with the token, answered at once; the app is started with the pack's name and nothing else.
  const clicked = Date.now();
  const [asked] = await Promise.all([
    page.waitForResponse((r) => r.request().method() === 'POST' && r.url().endsWith('/api/packs/poses/install')),
    install.click(),
  ]);
  expect(asked.status()).toBe(202);
  expect(asked.request().headers().authorization).toBe(`Bearer ${await token()}`);
  await expect.poll(calls, SLOW).toEqual([['--install-pack', 'poses']]);

  // The chip follows the install: the time it has taken and the last line of the log (a progress bar redrawn on one line
  // shows its last state).
  await expect(chip).toContainText(/Installing the 3D from video pack · \d+ (s|min)/, SLOW);
  await expect(chip).toContainText('Downloading torch 100%', SLOW);

  // When the pack is in, the job leaves its wait without a restart, and the scan goes through its own steps.
  await expect(chip).toContainText(warm ? /Reading the video|Measuring depth/ : 'Starting the depth models', { timeout: FIRST_FRAME_MS });
  const live = page.getByRole('region', { name: 'Live world' });
  await expect(live).toBeVisible(SLOW);
  await expect
    .poll(() => page.evaluate(() => (window as unknown as { __live?: { firstMs: number | null } }).__live?.firstMs ?? null), { timeout: FIRST_FRAME_MS })
    .not.toBeNull();
  const firstMs = await page.evaluate(() => (window as unknown as { __live: { firstMs: number } }).__live.firstMs);
  // The clock was restarted when the scan began, not at the drop: the install, which is over before the scan begins, took at
  // least the stand-in's four seconds (INSTALL_STEPS) out of the time since Install was clicked, and the first frame's time is
  // what is left. A clock from the drop would be more than that time, not less.
  expect(firstMs).toBeGreaterThan(0);
  expect(firstMs + INSTALL_MIN_MS).toBeLessThanOrEqual(Date.now() - clicked);

  // The job's own words, as the page was told them: it waited with its pack named, then ran its steps. The scan is followed to
  // its end. The stand-in's depth is not the video's, so the scan's own check of poses against depth refuses it there; that
  // end is not what is under test, and a scan that completes would do as well.
  const id = await watching.jobId();
  await expect.poll(() => watching.looks[watching.looks.length - 1]?.status, SLOW).toMatch(/^(complete|failed)$/);
  const looks = watching.looks;
  const began = looks.findIndex((look) => !look.waiting);
  expect(began).toBeGreaterThan(0); // it waited for at least one look, and then it did not
  expect(looks.slice(0, began).every((look) => look.status === 'queued' && look.waiting === 'poses')).toBe(true);
  expect(looks.slice(began).some((look) => look.waiting)).toBe(false);
  const messages = looks.slice(began).map((look) => look.message);
  if (warm) {
    expect(messages).not.toContain('Starting the depth models'); // they were ready when the scan began: the warm start
  } else {
    expect(messages).toContain('Starting the depth models'); // the first window, which lasts longer than a look
    expect(messages.slice(messages.indexOf('Starting the depth models'))).not.toContain('Reading the video');
  }

  // The install's seconds are in the job's timeline, from the app's own state file.
  const job = await (await request.get(`/api/jobs/${id}`, { headers: { authorization: `Bearer ${await token()}` } })).json();
  expect(job.timeline.pack_install_s).toBeGreaterThan(0);
  expect(job.timeline.pack_install_s).toBeLessThan(30);
});

test('A video dropped while the app updates the installed pack says so, asks nothing of the person, and goes on when the update is done', async ({ page, request }) => {
  test.setTimeout(FIRST_FRAME_MS + 30_000);
  // Every text that the chip shows, as it changes: what it said is what is checked, not only what it says when a look is made.
  await page.addInitScript(() => {
    const seen = new Set<string>();
    (window as unknown as { __chipTexts: Set<string> }).__chipTexts = seen;
    new MutationObserver(() => {
      const chip = document.querySelector('[role="status"][aria-label="Video scan"]');
      if (chip?.textContent) seen.add(chip.textContent);
    }).observe(document, { subtree: true, childList: true, characterData: true });
  });
  update('begin');
  const watching = await drop(page);
  const chip = chipOf(page);

  // The chip says what is going on, with its time and the log's last line, and has nothing to press: neither Install, which
  // the pack does not need, nor Cancel, which is for a video that waits on the person.
  await expect(chip).toContainText(UPDATING_CHIP, SLOW);
  await expect(chip).toContainText(UPDATE_LOG_LINE, SLOW);
  await expect(chip.getByRole('button')).toHaveCount(0);
  const packNow = await (await request.get('/api/packs/poses')).json();
  expect(packNow).toMatchObject({ installed: false, installing: true, updating: true, can_install: true });
  const id = await watching.jobId();
  const job = await (await request.get(`/api/jobs/${id}`, { headers: { authorization: `Bearer ${await token()}` } })).json();
  expect(job).toMatchObject({ status: 'queued', waiting: 'poses', message: UPDATING_JOB });
  expect(await calls()).toEqual([]);

  // The update ends: the video leaves its wait without anyone pressing anything, and the chip becomes the scan's own.
  update('end');
  await expect(chip).not.toContainText('Updating the', { timeout: FIRST_FRAME_MS });
  await expect.poll(() => watching.looks[watching.looks.length - 1]?.status, { timeout: FIRST_FRAME_MS }).toMatch(/^(complete|failed)$/);
  const looks = watching.looks;
  const began = looks.findIndex((look) => !look.waiting);
  expect(began).toBeGreaterThan(0);
  expect(looks.slice(0, began).every((look) => look.status === 'queued' && look.waiting === 'poses')).toBe(true);
  expect(looks[0].message).toBe(UPDATING_JOB);

  // Nothing the chip said was an install's, or a need for the pack.
  const texts = await page.evaluate(() => [...(window as unknown as { __chipTexts: Set<string> }).__chipTexts]);
  expect(texts.some((text) => UPDATING_CHIP.test(text))).toBe(true);
  expect(texts.filter((text) => /needs its pack|Installing the|about 7 GB/.test(text))).toEqual([]);
  expect(await calls()).toEqual([]);
});
