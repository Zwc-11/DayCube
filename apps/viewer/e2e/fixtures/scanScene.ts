import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';

// The scan in fixtures/phone-day, imported by scripts/start-api-test.mjs as 2026-10-21's 14:15:40 scan.
export const DAY = '2026-10-21';
export const MOMENT = 'mo_scan_20261021_181540';

/** Gives the fixture's scan a small point scene (as `daycube splat` writes it), and returns what puts it back. */
export async function giveSceneToScan(): Promise<() => Promise<void>> {
  const folder = path.resolve('.daycube-e2e-vault', DAY, 'moments', MOMENT);
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const n = 300;
  const records = Buffer.alloc(32 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    records.writeFloatLE(((i * 7) % 20) / 10 - 1, o);
    records.writeFloatLE(-1.4, o + 4);
    records.writeFloatLE(-(i % 30) / 3, o + 8);
    for (let k = 0; k < 3; k++) records.writeFloatLE(0.05, o + 12 + 4 * k);
    records.set([200, 120 + (i % 100), 60, 230, 255, 128, 128, 128], o + 24);
  }
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const cameras = {
    t, position: t.map((s) => [0, 0, -s]), forward: t.map(() => [0, -0.2, -0.98]), up: t.map(() => [1, 0, 0]),
    fov_long_deg: 70, fov_short_deg: 55,
  };
  await mkdir(path.join(folder, 'splat'), { recursive: true });
  await writeFile(path.join(folder, 'splat', 'lidar.splat'), records);
  await writeFile(path.join(folder, 'splat', 'cameras.json'), JSON.stringify(cameras));
  const scene = JSON.parse(original);
  scene.splat = { status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: n,
    bounds: { min: [-1, -1.4, -10], max: [1, -1.4, 0] } };
  await writeFile(sceneFile, JSON.stringify(scene));
  return async () => {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
  };
}
