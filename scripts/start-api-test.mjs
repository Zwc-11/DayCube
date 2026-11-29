import { spawn, spawnSync } from 'node:child_process';
import { rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const cwd = fileURLToPath(new URL('../', import.meta.url));
// The defaults are every spec's: the API on 17701 over .daycube-e2e-vault. DAYCUBE_E2E_PORT and DAYCUBE_E2E_PACK, which
// playwright.pack.config.ts sets, make it the API of apps/viewer/e2e/pack-install.spec.ts instead: on its own port, over a
// vault and a packs folder of its own (the folder named by DAYCUBE_E2E_PACK), as the desktop app runs it before the "3D
// from video" pack is installed, with stand-ins for the app and for the pack (e2e/fixtures/pack/standin.py).
const port = process.env.DAYCUBE_E2E_PORT || '17701';
const pack = process.env.DAYCUBE_E2E_PACK || '';
const vaultRoot = pack ? `${pack}/vault` : '.daycube-e2e-vault';
// DAYCUBE_DEPTH_WARM=0: the API must not load the real depth models at start (it does wherever services/poses has a venv); the tests never need them.
// The pack spec is the one test that needs the worker: the API makes it when the stand-in pack appears.
const env = { ...process.env, DAYCUBE_VAULT_ROOT: vaultRoot, DAYCUBE_DEPTH_WARM: pack ? '1' : '0' };
for (const command of ['ffmpeg', 'ffprobe']) {
  const result = spawnSync(command, ['-version'], { cwd, env, stdio: 'pipe', windowsHide: true, timeout: 10_000 });
  if (result.error || result.status !== 0) {
    console.error(`Phone test fixtures require ${command} on PATH. Install FFmpeg before running browser tests.`);
    process.exit(1);
  }
}
// A fictional afternoon exported from a phone (scripts/build-phone-fixture.py), imported as 2026-10-21.
const phone = ['12 Example Ave-2026-10-21_18-00-00.zip', 'Example Ave 2.m4a', 'Example Ave 2.json', 'scan'].map(name => `fixtures/phone-day/${name}`);
// The pack spec starts from nothing each run: its vault and packs folder are made here. The others' vault is kept between runs.
if (pack) rmSync(new URL(`../${pack}/`, import.meta.url), { recursive: true, force: true });
rmSync(new URL(`../${vaultRoot}/2026-10-21`, import.meta.url), { recursive: true, force: true }); // imported fresh each run
// The scripted capture morning is written fresh too, and with it go its timeline and review and any
// label corrections a run left behind (apps/viewer/e2e/review.spec.ts relabels and restores).
for (const made of ['capture/2026-10-22', '2026-10-22', 'label-corrections.json']) {
  rmSync(new URL(`../${vaultRoot}/${made}`, import.meta.url), { recursive: true, force: true });
}
const steps = [
  ['run', 'daycube', 'init'], ['run', 'daycube', 'seed', '--capture'], ['run', 'daycube', 'index', '--date', '2026-10-20'],
  ...(pack ? [] : [['run', 'daycube', 'import-phone', ...phone, '--no-transcribe'], ['run', 'daycube', 'index', '--date', '2026-10-21']]),
];
for (const args of steps) {
  const result = spawnSync('uv', args, { cwd, env, stdio: 'inherit', windowsHide: true });
  if (result.status !== 0) process.exit(result.status ?? 1);
}
const apiEnv = { ...env };
if (pack) {
  // What the desktop app gives its API (apps/desktop/src-tauri/src/layout.rs): the app's file, the packs folder, and where
  // the pack's interpreter will be once it is installed, which it is not.
  const packs = fileURLToPath(new URL(`../${pack}/packs`, import.meta.url));
  const made = spawnSync('uv', ['run', 'python', 'apps/viewer/e2e/fixtures/pack/standin.py', 'prepare', packs], { cwd, env, encoding: 'utf8', windowsHide: true });
  if (made.status !== 0) {
    console.error(made.stderr);
    process.exit(made.status ?? 1);
  }
  const { app, poses } = JSON.parse(made.stdout);
  Object.assign(apiEnv, { DAYCUBE_DESKTOP: '1', DAYCUBE_PACKS: packs, DAYCUBE_APP_EXE: app, DAYCUBE_POSES_PYTHON: poses });
}
const child = spawn('uv', ['run', 'uvicorn', 'ingest.api:app', '--host', '127.0.0.1', '--port', port], { cwd, env: apiEnv, stdio: 'inherit', windowsHide: true });
child.on('exit', code => process.exit(code ?? 0));
process.on('SIGTERM', () => child.kill('SIGTERM'));
process.on('SIGINT', () => child.kill('SIGINT'));
