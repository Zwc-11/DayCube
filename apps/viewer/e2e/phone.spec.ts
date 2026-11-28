import { test, expect, type Locator, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

// fixtures/phone-day, imported by scripts/start-api-test.mjs: home, a drive, a walk in a park with a
// LiDAR scan, the drive back with a voice memo, upstairs at home.

test('a day imported from the phone has its visits, walk and recorded moments', async ({ page }) => {
  await page.goto('/?date=2026-10-21');
  const token = (await readFile(path.resolve('.daycube-e2e-vault/.token'), 'utf8')).trim();
  const result = await page.evaluate(async ({ token, modulePath }) => {
    const { BackendBridge } = await import(modulePath);
    const bridge = new BackendBridge();
    bridge.setToken(token);
    const day = await bridge.fetchDay('2026-10-21');
    if (day.status !== 'ok') return null;
    const scanId = day.layers[1].moments[0];
    const voiceId = day.layers[2].moments[0];
    const scan = await bridge.moment('2026-10-21', scanId);
    const voice = await bridge.moment('2026-10-21', voiceId);
    const audio = await fetch(bridge.assetUrl('2026-10-21', `moments/${voiceId}/${voice.scene.audio}`));
    const frame = await fetch(bridge.assetUrl('2026-10-21', `moments/${scanId}/${scan.scene.keyframes[0].file}`));
    return {
      layers: day.layers.map((l: any) => ({ kind: l.kind, name: l.name, points: l.path.length })),
      walkX: Math.max(...day.layers[1].path.map((p: any) => Math.abs(p.x - 13))), // around the stage's middle
      scanFit: scan.camera.fit, keyframes: scan.scene.keyframes.length,
      said: voice.transcript.segments.map((s: any) => s.text),
      audio: [audio.status, audio.headers.get('content-type')], frame: frame.status,
    };
  }, { token, modulePath: '/src/lib/backendBridge.ts' });
  expect(result).not.toBeNull();
  expect(result!.layers.map((l) => [l.kind, l.name])).toEqual([
    ['house', '12 Example Ave'], ['outdoor', 'Outdoors'], ['house', '12 Example Ave'],
  ]);
  expect(result!.walkX).toBeLessThanOrEqual(9.6); // the 300 m walk shrunk onto the stage
  expect(result!.scanFit.rmse_m).toBeLessThan(2);
  expect(result!.keyframes).toBeGreaterThan(0);
  expect(result!.said[0]).toBe('Almost home now.');
  expect(result!.audio).toEqual([200, 'audio/mp4']);
  expect(result!.frame).toBe(200);
});

test('double-clicking the voice memo opens what was recorded, not a sample scene', async ({ page }) => {
  await page.goto('/?date=2026-10-21');
  await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: /Voice memo/ }).dblclick();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByText('Recorded', { exact: true })).toBeVisible();
  await expect(dialog.getByText('Remind me to send the photos tonight.')).toBeVisible();
  await expect(dialog.locator('audio')).toHaveCount(1);
  await expect(dialog.getByText('Sample reconstruction')).toHaveCount(0);
  // A line of the transcript moves the recording there.
  await dialog.getByRole('button', { name: /The park was quiet/ }).click();
  await expect.poll(() => dialog.locator('audio').evaluate((a: HTMLAudioElement) => a.currentTime)).toBeGreaterThan(8.5);
});

test('a scan with splats opens in 3D, follows the walk with the video and looks around', async ({ page }) => {
  // The fixture's scan has no depth to train from: give its moment a small splat and camera path, as
  // `daycube splat` writes them, and take them away again afterwards.
  const { mkdir, writeFile, rm } = await import('node:fs/promises');
  const folder = path.resolve('.daycube-e2e-vault/2026-10-21/moments/mo_scan_20261021_181540');
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const n = 3000;
  const records = Buffer.alloc(32 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    records.writeFloatLE(((i * 7) % 20) / 10 - 1, o); // a strip of ground along -z
    records.writeFloatLE(-1.4, o + 4);
    records.writeFloatLE(-(i % 300) / 30, o + 8);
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
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    // A scan with a scene opens in 3D, the video in a corner.
    await expect(dialog.getByRole('group', { name: 'Show' }).getByRole('button', { name: '3D' })).toHaveAttribute('aria-pressed', 'true');
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await expect(dialog.getByTestId('splat-summary')).toHaveText('3,000 LiDAR points; not trained yet');
    const camera = () => page.evaluate(() => (window as any).__splat.camera.position.toArray().map((v: number) => +v.toFixed(2)));
    // Following: the camera is where the phone was at the video's time (0.5 s in at the start).
    await expect.poll(camera).toEqual([0, 0, -0.5]);
    await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 6; });
    await expect.poll(camera).toEqual([0, 0, -6]);
    // Dragging looks around; the walk can be followed again.
    const box = (await dialog.getByTestId('splat-view').boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 120, box.y + box.height / 2, { steps: 5 });
    await page.mouse.up();
    await expect(dialog.getByRole('button', { name: 'Follow the walk' })).toBeVisible();
    await dialog.getByRole('button', { name: 'Follow the walk' }).click();
    await expect(dialog.getByRole('button', { name: 'Follow the walk' })).toHaveCount(0);
    // The video, full size again.
    await dialog.getByRole('group', { name: 'Show' }).getByRole('button', { name: 'Video' }).click();
    await expect(dialog.getByTestId('splat-view')).toHaveCount(0);
    await expect(dialog.locator('video')).not.toHaveClass(/splat__pip/);
  } finally {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
  }
});

/** A glTF binary of triangles: positions (xyz), a linear colour (rgb) for each vertex, and the indices. */
function glb(positions: number[], colours: number[], indices: number[]): Buffer {
  const bin = Buffer.concat([Buffer.from(new Float32Array(positions).buffer), Buffer.from(new Float32Array(colours).buffer), Buffer.from(new Uint16Array(indices).buffer)]);
  const [a, b] = [positions.length * 4, indices.length * 2];
  const axis = (k: number) => positions.filter((_, i) => i % 3 === k);
  const gltf = {
    asset: { version: '2.0' },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, COLOR_0: 1 }, indices: 2 }] }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: a },
      { buffer: 0, byteOffset: a, byteLength: a },
      { buffer: 0, byteOffset: 2 * a, byteLength: b },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: positions.length / 3, type: 'VEC3', min: [0, 1, 2].map((k) => Math.min(...axis(k))), max: [0, 1, 2].map((k) => Math.max(...axis(k))) },
      { bufferView: 1, componentType: 5126, count: positions.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, count: indices.length, type: 'SCALAR' },
    ],
  };
  let json = Buffer.from(JSON.stringify(gltf));
  json = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 0x20)]);
  const binPadded = Buffer.concat([bin, Buffer.alloc((4 - (bin.length % 4)) % 4)]);
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + 8 + json.length + 8 + binPadded.length, 8);
  const chunk = (data: Buffer, type: number) => {
    const head = Buffer.alloc(8);
    head.writeUInt32LE(data.length, 0);
    head.writeUInt32LE(type, 4);
    return Buffer.concat([head, data]);
  };
  return Buffer.concat([header, chunk(json, 0x4e4f534a), chunk(binPadded, 0x004e4942)]);
}

/** One coloured quad: the ground under the walk, 2 m wide and 10 m long. */
function quadGlb(): Buffer {
  return glb(
    [-1, -1.4, 0, 1, -1.4, 0, 1, -1.4, -10, -1, -1.4, -10],
    [0.8, 0.5, 0.2, 0.8, 0.5, 0.2, 0.3, 0.6, 0.3, 0.3, 0.6, 0.3],
    [0, 1, 2, 0, 2, 3]
  );
}

test('a scan with a mesh shows its surfaces and follows the walk there too', async ({ page }) => {
  const { mkdir, writeFile, rm } = await import('node:fs/promises');
  const folder = path.resolve('.daycube-e2e-vault/2026-10-21/moments/mo_scan_20261021_181540');
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const cameras = {
    t, position: t.map((s) => [0, 0, -s]), forward: t.map(() => [0, -0.2, -0.98]), up: t.map(() => [1, 0, 0]),
    fov_long_deg: 70, fov_short_deg: 55,
  };
  const records = Buffer.alloc(32 * 10);
  for (let i = 0; i < 10; i++) records.set([200, 120, 60, 230, 255, 128, 128, 128], 32 * i + 24);
  await mkdir(path.join(folder, 'splat'), { recursive: true });
  await mkdir(path.join(folder, 'mesh'), { recursive: true });
  await writeFile(path.join(folder, 'splat', 'lidar.splat'), records);
  await writeFile(path.join(folder, 'splat', 'cameras.json'), JSON.stringify(cameras));
  await writeFile(path.join(folder, 'mesh', 'scene.glb'), quadGlb());
  const scene = JSON.parse(original);
  scene.splat = { status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: 10,
    bounds: { min: [-1, -1.4, -10], max: [1, -1.4, 0] } };
  scene.mesh = { status: 'made', file: 'mesh/scene.glb', triangles: 2, vertices: 4, voxel_m: 0.04,
    bounds: { min: [-1, -1.4, -10], max: [1, -1.4, 0] }, check: { points: 100, median_m: 0.012, p90_m: 0.03 } };
  await writeFile(sceneFile, JSON.stringify(scene));
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog.getByTestId('mesh-summary')).toHaveText('2 triangles, 1.2 cm from the LiDAR');
    await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
    await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await expect(dialog.getByTestId('splat-view')).toHaveCount(0);
    const camera = () => page.evaluate(() => (window as any).__mesh.camera.position.toArray().map((v: number) => +v.toFixed(2)));
    await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 4; });
    await expect.poll(camera).toEqual([0, 0, -4]);
    // The quad is drawn: the middle of the view, looking down the walk at the ground, is not the background.
    const shot = await dialog.getByTestId('mesh-view').screenshot();
    expect(shot.length).toBeGreaterThan(2000);
    await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'LiDAR' }).click();
    await expect(dialog.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
  } finally {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
    await rm(path.join(folder, 'mesh'), { recursive: true, force: true });
  }
});

/** Horizontal quads (y, x range, z range, linear rgb) as a glTF binary. */
function flatQuadsGlb(quads: { y: number; x: [number, number]; z: [number, number]; colour: [number, number, number] }[]): Buffer {
  const positions: number[] = [];
  const colours: number[] = [];
  const indices: number[] = [];
  quads.forEach(({ y, x, z, colour }, k) => {
    positions.push(x[0], y, z[0], x[1], y, z[0], x[1], y, z[1], x[0], y, z[1]);
    for (let i = 0; i < 4; i++) colours.push(...colour);
    indices.push(...[0, 1, 2, 0, 2, 3].map((i) => 4 * k + i));
  });
  return glb(positions, colours, indices);
}

/** A JPEG of two flat colours, as the video's frames would be: one above the other ('rows') or side by side ('columns'). */
async function halvesJpeg(page: Page, halves: number[][], by: 'rows' | 'columns'): Promise<Buffer> {
  const base64 = await page.evaluate(({ halves, by }) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const g = canvas.getContext('2d')!;
    halves.forEach((c, k) => {
      g.fillStyle = `rgb(${c.join(',')})`;
      if (by === 'rows') g.fillRect(0, 64 * k, 128, 64);
      else g.fillRect(64 * k, 0, 64, 128);
    });
    return canvas.toDataURL('image/jpeg', 0.95).split(',')[1];
  }, { halves, by });
  return Buffer.from(base64, 'base64');
}

/** A frame of the mesh's pictures: its camera at ``position`` looking along ``forward``, a 53 degree field of view (fx = fy = 1). */
const frameAt = (file: string, t: number, position: number[], forward: number[], up: number[]) => ({ file, t, position, forward, up, fx: 1, fy: 1, cx: 0.5, cy: 0.5 });
/** The same, hanging over the ground looking straight down (up in the picture is -z). */
const overhead = (file: string, t: number, position: number[]) => frameAt(file, t, position, [0, -1, 0], [0, 0, -1]);

/**
 * Gives the e2e vault's scan a mesh of horizontal ``quads``, the camera path of the phone (``path``: its position and
 * forward at each time, in seconds), and, when there are ``frames``, the pictures the mesh is coloured from (the index
 * as ``mesh/frames/index.json``, the files by name). Returns what puts the scan back as it was.
 */
async function installMeshScan(scan: {
  quads: Parameters<typeof flatQuadsGlb>[0];
  bounds: { min: number[]; max: number[] };
  path: { t: number[]; position: number[][]; forward: number[][] };
  frames?: { size: [number, number]; list: ReturnType<typeof frameAt>[]; pictures: Record<string, Buffer> };
}): Promise<() => Promise<void>> {
  const { mkdir, writeFile, rm } = await import('node:fs/promises');
  const folder = path.resolve('.daycube-e2e-vault/2026-10-21/moments/mo_scan_20261021_181540');
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const cameras = { ...scan.path, up: scan.path.t.map(() => [0, 1, 0]), fov_long_deg: 70, fov_short_deg: 55 };
  const records = Buffer.alloc(32 * 10);
  for (let i = 0; i < 10; i++) records.set([200, 120, 60, 230, 255, 128, 128, 128], 32 * i + 24);
  await mkdir(path.join(folder, 'splat'), { recursive: true });
  await mkdir(path.join(folder, 'mesh', 'frames'), { recursive: true });
  await writeFile(path.join(folder, 'splat', 'lidar.splat'), records);
  await writeFile(path.join(folder, 'splat', 'cameras.json'), JSON.stringify(cameras));
  await writeFile(path.join(folder, 'mesh', 'scene.glb'), flatQuadsGlb(scan.quads));
  const scene = JSON.parse(original);
  scene.splat = { status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: 10, bounds: scan.bounds };
  scene.mesh = { status: 'made', file: 'mesh/scene.glb', triangles: 2 * scan.quads.length, vertices: 4 * scan.quads.length, voxel_m: 0.04,
    bounds: scan.bounds, check: { points: 100, median_m: 0.012, p90_m: 0.03 } };
  if (scan.frames) {
    // The API sends the index with the moment, and serves the pictures beside it as the vault's assets.
    const { size, list, pictures } = scan.frames;
    for (const [name, jpeg] of Object.entries(pictures)) await writeFile(path.join(folder, 'mesh', 'frames', name), jpeg);
    await writeFile(path.join(folder, 'mesh', 'frames', 'index.json'), JSON.stringify({ size, frames: list }));
    scene.mesh.frames = { index: 'mesh/frames/index.json', count: list.length, size, bytes: Object.values(pictures).reduce((sum, jpeg) => sum + jpeg.length, 0) };
  }
  await writeFile(sceneFile, JSON.stringify(scene));
  return async () => {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
    await rm(path.join(folder, 'mesh'), { recursive: true, force: true });
  };
}

/** The colour (rgb) the canvas inside ``view`` (a selector) shows where each world spot is drawn; the mesh view mounted last is read. */
function drawnAt(page: Page, view: string, spots: Record<string, readonly number[]>): Promise<Record<string, number[]>> {
  return page.evaluate(({ spots, view }) => {
    const { camera } = (window as any).__mesh;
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
}

/** The frames' colours as the canvas shows them, within JPEG's and the sRGB round trip's error. */
const TOLERANCE = 24;
const away = (a: number[], b: readonly number[]) => Math.max(...a.map((v, k) => Math.abs(v - b[k])));
/** A vertex colour is linear in the file and sRGB on screen. */
const srgb = (linear: readonly number[]) => linear.map((l) => Math.round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * l ** (1 / 2.4) - 0.055)));

/** Holds the mesh view's camera at ``position`` looking at ``target`` (up is +y) with ``fov`` degrees of vertical field of view. */
const lookFrom = (page: Page, position: number[], target: number[], fov = 70) => page.evaluate(({ position, target, fov }) => {
  (window as any).__mesh.pin(position, target.map((v, k) => v - position[k]), [0, 1, 0], fov);
}, { position, target, fov });

test('a mesh with frames is coloured from the frames that saw each spot, not from those it was hidden from', async ({ page }) => {
  test.setTimeout(120_000);
  const problems: string[] = [];
  page.on('console', (message) => {
    if (message.type() === 'warning' || message.type() === 'error') problems.push(message.text());
  });
  // The world, y up, in metres. The ground (dull) is 12 m by 12 m; a table (dull, a little different)
  // floats 1 m over it. Frame A hangs 3 m up over the table looking straight down: its picture's top
  // half is red, its bottom half yellow (up in the picture is -z). Frame B hangs 3 m up beside it: left
  // half blue, right half green. Each sees a 3 m square of the ground (A: x from -4.5 to -1.5 and z from
  // -4.5 to -1.5, B: x from -2 to 1 and z from -2.5 to 0.5), the two overlap a little, and the table is in
  // the way of A's view of the ground under it. The viewer stands off to the side and sees all of it.
  // Eight more frames hang beyond the ground's end: they see none of the mesh, and they are the nearest
  // frames when the viewer walks there.
  const dull = { ground: [0.3, 0.34, 0.3], table: [0.34, 0.3, 0.26] } as const;
  const beyond = [-4.5, -1.5, 1.5, 4.5].flatMap((x) => [-14, -11].map((z) => [x, 3, z]));
  const rgb = { aTop: [235, 40, 40], aBottom: [240, 200, 20], bLeft: [30, 90, 235], bRight: [20, 200, 120] };
  const jpegs = [await halvesJpeg(page, [rgb.aTop, rgb.aBottom], 'rows'), await halvesJpeg(page, [rgb.bLeft, rgb.bRight], 'columns')];
  // The viewer's camera stands still 5 m back and 7 m up, looking at the middle of the ground.
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [
      { y: 0, x: [-6, 6], z: [-8, 4], colour: [...dull.ground] },
      { y: 1, x: [-3.8, -2.2], z: [-3.8, -2.2], colour: [...dull.table] },
    ],
    bounds: { min: [-6, 0, -8], max: [6, 1, 4] },
    path: { t, position: t.map(() => [0, 7, 5]), forward: t.map(() => [0, -0.7071, -0.7071]) },
    frames: {
      size: [128, 128],
      list: [overhead('000000.jpg', 1, [-3, 3, -3]), overhead('000001.jpg', 2, [-0.5, 3, -1]), ...beyond.map((position, k) => overhead('000000.jpg', 3 + k, position))],
      pictures: { '000000.jpg': jpegs[0], '000001.jpg': jpegs[1] },
    },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    const stage = page.getByRole('main', { name: 'Diorama' });
    await expect(stage.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await expect(stage.getByTestId('scan-caption')).toContainText('mesh, 4 triangles, coloured from 10 frames');
    // B and A hold what the viewer sees, B more of it, so they come first; none of the beyond frames
    // holds any of it, and they fill the rest of the eight, the nearest to the viewer first.
    const active = () => page.evaluate(() => (window as any).__mesh.active as number[]);
    await expect.poll(active, { timeout: 30000 }).toEqual([1, 0, 5, 7, 3, 9, 4, 6]);

    // The colour on screen where each world spot is drawn.
    const spots = {
      aTop: [-3, 1, -3.4], // the table's top, in A's picture above its middle
      aBottom: [-3, 1, -2.6], // below it
      bLeft: [-1.3, 0, -1], // the ground, in B's picture left of its middle
      bRight: [0.4, 0, -1],
      underTable: [-2.3, 0, -2.4], // in A's picture, but the table hides it from A; the viewer sees it
      both: [-1.65, 0, -2], // in both pictures, near the border of each: A's lower right, B's upper left
      neither: [0, 0, 2], // no frame sees it
      farGround: [-5, 0, -6],
    } as const;
    // The stage's mesh view first; the dialog's later, over it (``__mesh`` is the view mounted last).
    let view = '[data-testid="scan-stage"] [data-testid="mesh-view"]';
    const onScreen = () => drawnAt(page, view, spots);
    const tolerance = TOLERANCE;
    // Pictures load on demand: the first spot says when they are in.
    await expect.poll(async () => away((await onScreen()).aTop, rgb.aTop), { timeout: 30000 }).toBeLessThan(tolerance);
    await expect.poll(async () => away((await onScreen()).bLeft, rgb.bLeft), { timeout: 30000 }).toBeLessThan(tolerance);
    const seen = await onScreen();
    const expected: Record<keyof typeof spots, readonly number[]> = {
      aTop: rgb.aTop, aBottom: rgb.aBottom, bLeft: rgb.bLeft, bRight: rgb.bRight, both: rgb.bLeft, // the viewer looks as B does
      underTable: srgb(dull.ground), neither: srgb(dull.ground), farGround: srgb(dull.ground),
    };
    for (const name of Object.keys(spots) as (keyof typeof spots)[]) {
      expect(away(seen[name], expected[name]), `${name}: drawn ${seen[name]}, expected about ${expected[name]}`).toBeLessThan(tolerance);
    }

    // The viewer walks to the far end, looking back at the scene: the beyond frames are the nearest now, but A and B
    // hold what is in view and stay (by distance alone they would be let go), and colour it as before.
    await lookFrom(page, [0, 7, -12], [0, 0, -4]);
    await expect.poll(async () => (await active()).slice(0, 2).sort(), { timeout: 30000 }).toEqual([0, 1]);
    await expect.poll(async () => away((await onScreen()).bLeft, rgb.bLeft), { timeout: 30000 }).toBeLessThan(tolerance);
    expect(away((await onScreen()).aTop, rgb.aTop)).toBeLessThan(tolerance);
    // It turns to ground that no frame holds, near the beyond frames: with nothing to cover, the nearest are
    // chosen, which are those, and A and B are let go.
    await lookFrom(page, [0, 6, -11], [3, 0, -7], 25);
    await expect.poll(async () => (await active()).sort(), { timeout: 30000 }).toEqual([2, 3, 4, 5, 6, 7, 8, 9]);
    // And back: their pictures are loaded again.
    await lookFrom(page, [0, 7, 5], [0, 0, -2]);
    await expect.poll(async () => (await active()).slice(0, 2), { timeout: 30000 }).toEqual([1, 0]);
    await expect.poll(async () => away((await onScreen()).bLeft, rgb.bLeft), { timeout: 30000 }).toBeLessThan(tolerance);
    expect(away((await onScreen()).aTop, rgb.aTop)).toBeLessThan(tolerance);
    // Seen by both, a spot takes the colour of the frame that looked at it as the viewer does: from up
    // there on A's side, that is A.
    await lookFrom(page, [-4.9, 7.3, -2], [-1.65, 0, -2]);
    await expect.poll(async () => away((await onScreen()).both, rgb.aBottom), { timeout: 30000 }).toBeLessThan(tolerance);

    // The dialog's Mesh view, opened from the stage, is coloured from the same frames. Held 3 m over
    // frame A's camera, looking down as it does (up in the picture is -z), it sees the table's top in
    // A's red above the middle and A's yellow below it; the ground no frame saw keeps its vertex colour.
    await stage.getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
    await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    view = '[role="dialog"] [data-testid="mesh-view"]';
    await page.evaluate(() => (window as any).__mesh.pin([-3, 6, -3], [0, -1, 0], [0, 0, -1], 60));
    await expect.poll(async () => (await active()).slice(0, 2), { timeout: 30000 }).toEqual([0, 1]);
    await expect.poll(async () => away((await onScreen()).aTop, rgb.aTop), { timeout: 30000 }).toBeLessThan(tolerance);
    const inDialog = await onScreen();
    expect(away(inDialog.aBottom, rgb.aBottom), `dialog aBottom: drawn ${inDialog.aBottom}`).toBeLessThan(tolerance);
    expect(away(inDialog.farGround, srgb(dull.ground)), `dialog farGround: drawn ${inDialog.farGround}`).toBeLessThan(tolerance);
    // And held there: neither the video moving on, which the walk would follow (to [0, 7, 5]), nor a drag moves it.
    const held = () => page.evaluate(() => {
      const { camera } = (window as any).__mesh;
      return [...camera.position.toArray(), ...camera.quaternion.toArray(), camera.fov].map((v: number) => +v.toFixed(3));
    });
    const pinned = await held();
    expect(pinned.slice(0, 3)).toEqual([-3, 6, -3]);
    await dialog.locator('video').evaluate((v: HTMLVideoElement) => { v.currentTime = 4; });
    const box = (await dialog.getByTestId('mesh-view').boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 120, box.y + box.height / 2, { steps: 5 });
    await page.mouse.up();
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    expect(await held()).toEqual(pinned);
    // Eight pictures and eight depth maps compile and link on this GPU: no shader error, no texture unit past its limit.
    expect(problems.filter((text) => /texture units|Shader Error|WebGLProgram/.test(text))).toEqual([]);
  } finally {
    await restore();
  }
});

test('from above, frames far apart are both chosen for what the view shows, and a picture fades out toward its border', async ({ page }) => {
  test.setTimeout(120_000);
  // The ground is 12 m square and dull. Frame 0 hangs 3 m up over its left and looks straight down at a 3 m square of flat
  // red, frame 1 the same over its right in blue. Eight more hang with the viewer, 12 m up, looking level: nearer its eye
  // by the old score than 0 and 1, which are 10 m off, but they hold none of the ground.
  const dull = [0.3, 0.34, 0.3];
  const red = [235, 40, 40];
  const blue = [30, 90, 235];
  const pictures = { '000000.jpg': await halvesJpeg(page, [red, red], 'rows'), '000001.jpg': await halvesJpeg(page, [blue, blue], 'rows') };
  const list = [
    overhead('000000.jpg', 1, [-4, 3, 0]),
    overhead('000001.jpg', 2, [4, 3, 0]),
    ...Array.from({ length: 8 }, (_, k) => frameAt('000000.jpg', 3 + k, [0, 12, 0], [1, 0, 0], [0, 1, 0])),
  ];
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [{ y: 0, x: [-6, 6], z: [-6, 6], colour: [...dull] }],
    bounds: { min: [-6, 0, -6], max: [6, 3, 6] },
    path: { t, position: t.map(() => [0, 12, 0]), forward: t.map(() => [0, -0.7071, -0.7071]) },
    frames: { size: [128, 128], list, pictures },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    const stage = page.getByRole('main', { name: 'Diorama' });
    await expect(stage.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    const eye = [0, 12, 0];
    await page.evaluate(({ eye }) => (window as any).__mesh.pin(eye, [0, -1, 0], [0, 0, -1], 60), { eye });
    // The old rule takes the eight that are nearest by direction and distance: the frames beside the viewer, neither 0 nor 1.
    const nearest = await page.evaluate(async ({ list, eye }) => {
      const { nearestFrames } = await import('/src/lib/meshFrames.ts');
      return nearestFrames(list, eye, [0, -1, 0], 8);
    }, { list, eye });
    expect(nearest.sort()).toEqual([2, 3, 4, 5, 6, 7, 8, 9]);
    // What the view shows is both squares, and so both frames are chosen.
    const active = () => page.evaluate(() => (window as any).__mesh.active as number[]);
    await expect.poll(async () => (await active()).slice(0, 2).sort(), { timeout: 30000 }).toEqual([0, 1]);

    // Frame 0's picture is 3 m across at the ground, from x = -5.5 (u = 0) to -2.5 (u = 1), and v = 0.5 at z = 0.
    const at = (u: number) => [-4 + (u - 0.5) * 3, 0, 0];
    const spots = { blue: [4, 0, 0], out: at(-0.03), edge: at(0.05), inner: at(0.08), centre: at(0.5), beyond: [0, 0, 5] };
    const drawn = () => drawnAt(page, '[data-testid="scan-stage"] [data-testid="mesh-view"]', spots);
    await expect.poll(async () => away((await drawn()).centre, red), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    await expect.poll(async () => away((await drawn()).blue, blue), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    const seen = await drawn();
    // Past the border the vertex colour, as do the ground no frame holds; the colour comes in over the picture's outer tenth
    // (0.05 is the middle of it), and the picture's own colour holds from its inner border to its centre, unmixed.
    expect(away(seen.out, srgb(dull)), `out: ${seen.out}`).toBeLessThan(TOLERANCE);
    expect(away(seen.beyond, srgb(dull)), `beyond: ${seen.beyond}`).toBeLessThan(TOLERANCE);
    const [outer, edge, inner] = [seen.out, seen.edge, seen.inner].map((colour) => away(colour, red));
    expect(edge, `edge ${seen.edge}: a mix, not the red and not the dull`).toBeGreaterThan(40);
    expect(away(seen.edge, srgb(dull)), `edge ${seen.edge}`).toBeGreaterThan(30);
    expect(outer).toBeGreaterThan(edge + 15);
    expect(edge).toBeGreaterThan(inner + 15);
  } finally {
    await restore();
  }
});

test('the mesh view can stand behind or above the phone, follow it along its path and show where it has been', async ({ page }) => {
  test.setTimeout(120_000);
  // The phone walks down the middle of a 12 m by 12 m ground at the height of a hand, 1.4 m, a metre a second, looking
  // ahead and a little down. The scan's longest side is 12 m, so the stands' unit is 1.5 m: behind is 2.25 m back and
  // 1.125 m up, above is 3 m up and 0.3 m back.
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [{ y: 0, x: [-6, 6], z: [-8, 4], colour: [0.3, 0.34, 0.3] }],
    bounds: { min: [-6, 0, -8], max: [6, 3, 4] },
    path: { t, position: t.map((s) => [0, 1.4, -s]), forward: t.map(() => [0, -0.2, -0.98]) },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    const stage = page.getByRole('main', { name: 'Diorama' });
    await expect(stage.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    // The camera, the phone it follows, and whether the phone is inside the canvas (projected through the camera).
    const state = () => page.evaluate(() => {
      const mesh = (window as any).__mesh;
      mesh.camera.updateMatrixWorld();
      const phone = mesh.pose.position as number[];
      const ndc = mesh.camera.position.clone().set(...phone).project(mesh.camera);
      return {
        stand: mesh.stand as string,
        camera: mesh.camera.position.toArray() as number[],
        phone: [...phone],
        away: mesh.camera.position.distanceTo(mesh.camera.position.clone().set(...phone)) as number,
        inView: Math.abs(ndc.x) < 1 && Math.abs(ndc.y) < 1 && ndc.z > -1 && ndc.z < 1,
        marker: mesh.trail.object.visible as boolean,
        walked: mesh.trail.line.geometry.drawRange.count as number,
      };
    });
    const pick = (where: Locator, name: string) => where.getByRole('group', { name: 'Stand' }).getByRole('button', { name, exact: true });
    const stands = ['Camera', 'Behind', 'Above'];

    // On the stage, where the timeline sets the time: the buttons are there, and Camera is the one pressed.
    for (const name of stands) await expect(pick(stage, name)).toBeVisible();
    await expect(pick(stage, 'Camera')).toHaveAttribute('aria-pressed', 'true');
    await expect.poll(async () => (await state()).stand).toBe('camera');
    const first = await state();
    expect(first.away).toBeLessThan(0.01); // on the phone
    expect(first.marker).toBe(false);
    for (const name of ['Behind', 'Above']) {
      await pick(stage, name).click();
      await expect.poll(async () => (await state()).stand).toBe(name.toLowerCase());
      await expect(pick(stage, name)).toHaveAttribute('aria-pressed', 'true');
      await expect.poll(async () => (await state()).away).toBeGreaterThan(0.5);
      const stood = await state();
      expect(stood.inView, `${name}: the phone ${stood.phone} is not in the canvas`).toBe(true);
      expect(stood.marker).toBe(true);
    }
    await pick(stage, 'Camera').click();
    await expect.poll(async () => (await state()).away).toBeLessThan(0.01);
    expect((await state()).marker).toBe(false);

    // In the dialog the video sets the time. On the phone at 4 s, then behind it and above it.
    await stage.getByRole('button', { name: 'Video and scenes' }).click();
    const dialog = page.getByRole('dialog');
    await dialog.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Mesh' }).click();
    await expect(dialog.getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    const seek = (seconds: number) => dialog.locator('video').evaluate((v: HTMLVideoElement, s) => { v.currentTime = s; }, seconds);
    const near = (got: number[], want: number[]) => got.every((v, k) => Math.abs(v - want[k]) < 0.02);
    await seek(4);
    await expect.poll(async () => near((await state()).camera, [0, 1.4, -4])).toBe(true);
    for (const [name, offset] of [['Behind', [0, 1.125, 2.25]], ['Above', [0, 3, 0.3]]] as const) {
      await pick(dialog, name).click();
      await expect.poll(async () => near((await state()).camera, [0, 1.4 + offset[1], -4 + offset[2]])).toBe(true);
      const early = await state();
      expect(early.away).toBeGreaterThan(0.5);
      expect(early.inView, `${name}: the phone is not in the canvas`).toBe(true);
      // The video moves on, 2 s: the camera follows the phone and still has it in view; the path walked grows.
      await seek(6);
      await expect.poll(async () => near((await state()).camera, [0, 1.4 + offset[1], -6 + offset[2]])).toBe(true);
      const later = await state();
      expect(later.inView, `${name}: the phone is not in the canvas later`).toBe(true);
      expect(later.walked).toBeGreaterThan(early.walked + 15);
      await seek(4);
      await expect.poll(async () => (await state()).walked).toBe(early.walked);
    }
    // Dragging frees the camera (no stand is pressed) and the phone's marker goes on; a stand picked then follows again.
    const box = (await dialog.getByTestId('mesh-view').boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 120, box.y + box.height / 2, { steps: 5 });
    await page.mouse.up();
    await expect(dialog.getByRole('button', { name: 'Follow the walk' })).toBeVisible();
    await expect(pick(dialog, 'Above')).toHaveAttribute('aria-pressed', 'false');
    const freed = (await state()).camera;
    await seek(6);
    await expect.poll(async () => (await state()).walked).toBeGreaterThan(55);
    expect((await state()).camera).toEqual(freed);
    await pick(dialog, 'Behind').click();
    await expect(dialog.getByRole('button', { name: 'Follow the walk' })).toHaveCount(0);
    await expect.poll(async () => near((await state()).camera, [0, 2.525, -3.75])).toBe(true);
    // Camera returns to today's pose: on the phone.
    await pick(dialog, 'Camera').click();
    await expect.poll(async () => near((await state()).camera, [0, 1.4, -6])).toBe(true);
    await expect.poll(async () => (await state()).marker).toBe(false);
  } finally {
    await restore();
  }
});

test("a floor seen at a grazing angle keeps the colour of the frame that looked along it: the shadow test's soft band does not shadow it", async ({ page }) => {
  test.setTimeout(120_000);
  // A 16 m floor, and one frame 1.4 m up at its near end looking along it, tilted down 8.5 degrees, its picture flat red. The viewer
  // stands where the frame does. The floor is 6 to 25 degrees below the horizon at 14 to 3 m, and each spot of it is in the picture.
  const red = [235, 40, 40];
  const norm = Math.hypot(0.15, 1);
  const forward = [0, -0.15 / norm, -1 / norm];
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [{ y: 0, x: [-6, 6], z: [-16, 0], colour: [0.3, 0.34, 0.3] }],
    bounds: { min: [-6, 0, -16], max: [6, 3, 0] },
    path: { t, position: t.map(() => [0, 1.4, 0]), forward: t.map(() => forward) },
    frames: { size: [128, 128], list: [frameAt('000000.jpg', 1, [0, 1.4, 0], forward, [0, 1 / norm, -0.15 / norm])], pictures: { '000000.jpg': await halvesJpeg(page, [red, red], 'rows') } },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await expect(page.getByRole('main', { name: 'Diorama' }).getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await page.evaluate(({ forward }) => (window as any).__mesh.pin([0, 1.4, 0], forward, [0, 1, 0], 53), { forward });
    const spots = Object.fromEntries([3, 4, 6, 8, 10, 12, 14].map((metres) => [`${metres} m`, [0, 0, -metres]]));
    const drawn = () => drawnAt(page, '[data-testid="scan-stage"] [data-testid="mesh-view"]', spots);
    await expect.poll(async () => away((await drawn())['3 m'], red), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    for (const [name, colour] of Object.entries(await drawn())) expect(away(colour, red), `${name}: drawn ${colour}`).toBeLessThan(TOLERANCE);
  } finally {
    await restore();
  }
});

test("a shadow's edge on the ground fades over a few centimetres, not in one step", async ({ page }) => {
  test.setTimeout(120_000);
  // One frame hangs 4 m up looking straight down, its picture flat red. A table 1 m up, 2 m square, hides the ground under it from the
  // frame; the line from the frame over the table's edge (x = 1) lands on the ground at x = 4/3, the edge of the shadow. The viewer is
  // 0.8 m over that edge, looking down with a 20 degree field of view: about 4 000 pixels to the metre.
  const red = [235, 40, 40];
  const dull = [0.3, 0.34, 0.3];
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [
      { y: 0, x: [-6, 6], z: [-6, 6], colour: [...dull] },
      { y: 1, x: [-1, 1], z: [-1, 1], colour: [...dull] },
    ],
    bounds: { min: [-6, 0, -6], max: [6, 1, 6] },
    path: { t, position: t.map(() => [4 / 3, 0.8, 0]), forward: t.map(() => [0, -0.7071, -0.7071]) },
    frames: { size: [128, 128], list: [overhead('000000.jpg', 1, [0, 4, 0])], pictures: { '000000.jpg': await halvesJpeg(page, [red, red], 'rows') } },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await expect(page.getByRole('main', { name: 'Diorama' }).getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await page.evaluate(() => (window as any).__mesh.pin([4 / 3, 0.8, 0], [0, -1, 0], [0, 0, -1], 20));
    // Centimetres across the edge, from inside the shadow (negative) to the lit ground.
    const across = [-4, -2, -1, 0, 1, 2, 4];
    const spots = Object.fromEntries(across.map((cm) => [`${cm}`, [4 / 3 + cm / 100, 0, 0]]));
    const drawn = () => drawnAt(page, '[data-testid="scan-stage"] [data-testid="mesh-view"]', spots);
    await expect.poll(async () => away((await drawn())['4'], red), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    const seen = await drawn();
    expect(away(seen['-4'], srgb(dull)), `4 cm into the shadow: ${seen['-4']}`).toBeLessThan(TOLERANCE);
    // From the shadow to the light the colour comes in by steps of about the same size, none of it a jump from one to the other.
    const toRed = across.map((cm) => away(seen[`${cm}`], red));
    const mixed = toRed.filter((far) => far > TOLERANCE && far < away(srgb(dull), red) - TOLERANCE);
    expect(mixed.length, `distances to the frame's red across the edge: ${toRed}`).toBeGreaterThanOrEqual(3);
    toRed.slice(1).forEach((far, k) => expect(far, `distances ${toRed}`).toBeLessThanOrEqual(toRed[k] + 6));
  } finally {
    await restore();
  }
});

test('where two frames saw a spot the mix follows its sharpness: both at 1, the heavier alone when it is high, the border one smooth step', async ({ page }) => {
  test.setTimeout(120_000);
  const problems: string[] = [];
  page.on('console', (message) => {
    if (message.type() === 'warning' || message.type() === 'error') problems.push(message.text());
  });
  // The ground is dull. Frame 0 hangs 3 m up at x = -0.5 looking straight down at flat red, frame 1 at x = +0.5 at flat blue: their
  // pictures are 3 m across at the ground and overlap from x = -1 to x = 1. The viewer hangs at x = 0.8, nearer frame 1 in direction,
  // so at x = 0 frame 1 weighs about four times what frame 0 does. It looks down and a little to the left, to have the whole span in view.
  const dull = [0.3, 0.34, 0.3];
  const red = [235, 40, 40];
  const blue = [30, 90, 235];
  const pictures = { '000000.jpg': await halvesJpeg(page, [red, red], 'rows'), '000001.jpg': await halvesJpeg(page, [blue, blue], 'rows') };
  const t = Array.from({ length: 100 }, (_, k) => k * 0.1);
  const restore = await installMeshScan({
    quads: [{ y: 0, x: [-6, 6], z: [-6, 6], colour: [...dull] }],
    bounds: { min: [-6, 0, -6], max: [6, 3, 6] },
    path: { t, position: t.map(() => [0.8, 3, 0]), forward: t.map(() => [0, -0.7071, -0.7071]) },
    frames: { size: [128, 128], list: [overhead('000000.jpg', 1, [-0.5, 3, 0]), overhead('000001.jpg', 2, [0.5, 3, 0])], pictures },
  });
  try {
    await page.goto('/?date=2026-10-21');
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await expect(page.getByRole('main', { name: 'Diorama' }).getByTestId('mesh-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await page.evaluate(() => (window as any).__mesh.pin([0.8, 3, 0], [-0.3, -1, 0], [0, 0, -1], 60));
    const sharp = (value?: number) => page.evaluate((value) => (window as any).__mesh.sharp(value) as number, value);
    await expect.poll(() => sharp(), { timeout: 30000 }).not.toBeNaN();
    // Out of the box the mix is what the code's constant says.
    const fallback = await page.evaluate(async () => (await import('/src/lib/frameTexturing.ts')).MIX_SHARPNESS as number);
    expect(await sharp()).toBe(fallback);

    // A spot in both pictures, one in frame 0's alone and one in frame 1's alone; and a line across where frame 1's picture comes in
    // over frame 0's, by the centimetre (frame 1's border is at x = -1, and its colour comes in over the next 30 cm).
    const across = Array.from({ length: 61 }, (_, k) => -1.15 + k * 0.01);
    const spots = { both: [0, 0, 0], red: [-1.6, 0, 0], blue: [1.4, 0, 0], ...Object.fromEntries(across.map((x, k) => [`x${k}`, [x, 0, 0]])) };
    const drawn = () => drawnAt(page, '[data-testid="scan-stage"] [data-testid="mesh-view"]', spots);
    // Where a colour stands on the canvas between the frames' red (0) and blue (1).
    const toBlue = blue.map((v, k) => v - red[k]);
    const between = (colour: number[]) => colour.reduce((sum, v, k) => sum + (v - red[k]) * toBlue[k], 0) / toBlue.reduce((sum, v) => sum + v * v, 0);
    const line = (seen: Record<string, number[]>) => across.map((_, k) => between(seen[`x${k}`]));
    const monotonic = (steps: number[], largest: number) => {
      steps.slice(1).forEach((here, k) => {
        expect(here - steps[k], `the line, red to blue, by the centimetre: ${steps.map((v) => v.toFixed(2))}`).toBeGreaterThanOrEqual(-0.03);
        expect(here - steps[k], `the line, red to blue, by the centimetre: ${steps.map((v) => v.toFixed(2))}`).toBeLessThanOrEqual(largest);
      });
    };

    // At 1 the two frames mix at the spot they share, the heavier the more: more than a tolerance from each, and the line is gradual.
    await sharp(1);
    await expect.poll(async () => away((await drawn()).red, red), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    const soft = await drawn();
    expect(away(soft.both, blue), `both ${soft.both}`).toBeGreaterThan(2 * TOLERANCE);
    expect(away(soft.both, red), `both ${soft.both}`).toBeGreaterThan(2 * TOLERANCE);
    expect(between(soft.both)).toBeGreaterThan(0.5);
    expect(away(soft.blue, blue)).toBeLessThan(TOLERANCE);
    monotonic(line(soft), 0.15);

    // At a high value the heavier frame has the spot to itself; a spot only one frame holds stays that frame's, however light it is.
    await sharp(8);
    await expect.poll(async () => away((await drawn()).both, blue), { timeout: 30000 }).toBeLessThan(TOLERANCE);
    const hard = await drawn();
    expect(away(hard.red, red), `red only ${hard.red}`).toBeLessThan(TOLERANCE);
    expect(away(hard.blue, blue), `blue only ${hard.blue}`).toBeLessThan(TOLERANCE);
    // The border between the two moves from the one to the other in a few centimetres, in one direction, and no step of one centimetre
    // is the whole way (a pick of the heavier frame, with no mix at all, would be).
    const sharpLine = line(hard);
    expect(sharpLine[0]).toBeLessThan(0.05);
    expect(sharpLine[sharpLine.length - 1]).toBeGreaterThan(0.95);
    monotonic(sharpLine, 0.4);
    expect(problems.filter((text) => /texture units|Shader Error|WebGLProgram/.test(text))).toEqual([]);
  } finally {
    await restore();
  }
});

test("a recording's speakers are named from their chip, and the name shows on what they said", async ({ page }) => {
  // The fixture's memo as the speech worker leaves it: two speakers, you named by your voice, the
  // second line said happily with laughter.
  const { writeFile, rm } = await import('node:fs/promises');
  const folder = path.resolve('.daycube-e2e-vault/2026-10-21/moments/mo_voice_20261021_183430');
  const transcriptFile = path.join(folder, 'transcript.json');
  const speechFile = path.join(folder, 'speech.json');
  const original = await readFile(transcriptFile, 'utf8');
  const transcript = JSON.parse(original);
  transcript.segments = transcript.segments.map((s: any, k: number) => ({ ...s, speaker: k === 1 ? 'S2' : 'S1' }));
  transcript.speaker_map = { S1: 'person:me' };
  const speech = {
    version: 1, languages: { en: 8.5 }, models: {},
    speakers: [{ label: 'S1', talk_s: 5, turns: 2 }, { label: 'S2', talk_s: 3.5, turns: 1 }],
    turns: transcript.segments.map((s: any, k: number) => ({
      segment: k, speaker: s.speaker, start: s.start, end: s.end, language: 'en', fillers: {},
      emotion: k === 1 ? { label: 'happy', scores: { happy: 0.82, neutral: 0.1 } } : { label: 'neutral', scores: { neutral: 0.9 } },
    })),
    events: [{ start: 10, end: 20, events: ['laughter'] }],
    voices: { S1: { voice: 'voice:1', person: 'person:me', how: 'you' }, S2: { voice: 'voice:2', person: null, how: null } },
  };
  await writeFile(transcriptFile, JSON.stringify(transcript));
  await writeFile(speechFile, JSON.stringify(speech));
  try {
    await page.goto('/?date=2026-10-21');
    const token = (await readFile(path.resolve('.daycube-e2e-vault/.token'), 'utf8')).trim();
    await page.evaluate(async ({ token, modulePath }) => {
      (await import(modulePath)).backendBridge.setToken(token);
    }, { token, modulePath: '/src/lib/backendBridge.ts' });
    await page.getByRole('main', { name: 'Diorama' }).getByRole('button', { name: /Voice memo/ }).dblclick();
    const dialog = page.getByRole('dialog');
    const speakers = dialog.getByRole('group', { name: 'Speakers' });
    await expect(speakers.getByRole('button')).toHaveText(['You · by voice', 'Speaker 2']);
    const park = dialog.getByRole('button', { name: /The park was quiet/ });
    await expect(park.getByTestId('sound-tag')).toHaveText(['happy', 'laughter']);
    await expect(park.getByText('Speaker 2', { exact: true })).toBeVisible();
    await expect(dialog.getByRole('button', { name: /Almost home now/ }).getByTestId('sound-tag')).toHaveCount(0);

    await speakers.getByRole('button', { name: 'Speaker 2' }).click();
    await speakers.getByLabel('Name of Speaker 2').fill('Ana Maria');
    await speakers.getByRole('button', { name: 'Save' }).click();
    await expect(speakers.getByRole('button')).toHaveText(['You · by voice', 'Ana Maria']);
    await expect(park.getByText('Ana Maria', { exact: true })).toBeVisible();
    const saved = JSON.parse(await readFile(transcriptFile, 'utf8'));
    expect(saved.speaker_map).toEqual({ S1: 'person:me', S2: 'person:ana-maria' });
    expect(JSON.parse(await readFile(speechFile, 'utf8')).voices.S2).toMatchObject({ person: 'person:ana-maria', how: 'confirmed' });
  } finally {
    await writeFile(transcriptFile, original);
    await rm(speechFile, { force: true });
  }
});

test("a visit with a scan shows the scan on the day's stage, the camera walking with the timeline", async ({ page }) => {
  test.setTimeout(90_000);
  // The fixture's scan (14:15:40, 10 s, in the 14:14-14:24 walk) with a small splat and camera path.
  const { mkdir, writeFile, rm } = await import('node:fs/promises');
  const folder = path.resolve('.daycube-e2e-vault/2026-10-21/moments/mo_scan_20261021_181540');
  const sceneFile = path.join(folder, 'scene.json');
  const original = await readFile(sceneFile, 'utf8');
  const n = 3000;
  const records = Buffer.alloc(32 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    records.writeFloatLE(((i * 7) % 20) / 10 - 1, o);
    records.writeFloatLE(-1.4, o + 4);
    records.writeFloatLE(-(i % 300) / 30, o + 8);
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
  try {
    await page.goto('/?date=2026-10-21');
    const stage = page.getByRole('main', { name: 'Diorama' });
    // The house the day opens on has no scan: its diorama, no scene switch.
    await expect(stage.getByRole('group', { name: 'Scene' })).toHaveCount(0);
    await page.getByRole('button', { name: /Outdoors/ }).first().click();
    await expect(stage.getByTestId('scan-stage')).toHaveAttribute('data-state', 'ready');
    await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    await expect(stage.getByTestId('scan-caption')).toContainText('Scan 14:16–14:16 · LiDAR points, 3,000');
    // The tests draw in software: the corner says so, and the view draws fewer splats and pixels
    // (lib/splatBudget.ts).
    await expect(stage.getByTestId('splat-gpu')).toHaveAttribute('data-kind', 'software');
    await expect(stage.getByTestId('splat-gpu')).toContainText('Software rendering');
    const camera = () => page.evaluate(() => (window as any).__splat.camera.position.toArray().map((v: number) => +v.toFixed(2)));
    // 14:14, before the scan: where the walk starts (0.5 s in). Five minutes on, after it: where it ends.
    await expect.poll(camera).toEqual([0, 0, -0.5]);
    const timeline = page.getByRole('slider', { name: 'Time of day' });
    await timeline.focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(camera).toEqual([0, 0, -9.9]);
    await expect(stage.getByTestId('scan-caption')).toContainText('the timeline is at 14:19, outside the scan');
    // At rest once the scene has settled: no frames drawn until something changes. Dragging draws.
    const frames = () => page.evaluate(() => (window as any).__splat.frames as number);
    await page.waitForTimeout(2800);
    const rested = await frames();
    await page.waitForTimeout(700);
    expect(await frames()).toBe(rested);
    const box = (await stage.getByTestId('splat-view').boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 80, box.y + box.height / 2, { steps: 4 });
    await page.mouse.up();
    await expect.poll(frames).toBeGreaterThan(rested);
    await stage.getByRole('button', { name: 'Follow the walk' }).click();
    // Playing the day through the scan: the walk plays at its own speed (here 1 m of path per second
    // at 1x), and the camera moves on nearly every frame, not at the 10 Hz of the playback ticks.
    // A small window, so the software renderer of the tests draws fast enough to tell.
    await page.getByRole('button', { name: /^\d\d:\d\d LiDAR scan$/ }).first().click();
    await page.setViewportSize({ width: 960, height: 600 });
    await page.getByRole('button', { name: 'Play the day' }).click();
    const samples = await page.evaluate(() => new Promise<[number, number][]>((resolve) => {
      const out: [number, number][] = [];
      const tick = (now: number) => {
        out.push([now, (window as any).__splat.camera.position.z]);
        if (now - out[0][0] < 2500) requestAnimationFrame(tick);
        else resolve(out);
      };
      requestAnimationFrame(tick);
    }));
    await page.getByRole('button', { name: 'Pause playback' }).click();
    // From the first frame that moved (the scan's start) over the next 1.5 s.
    const first = samples.findIndex(([, z], k) => k > 0 && Math.abs(z - samples[k - 1][1]) > 1e-6);
    const run = samples.slice(Math.max(0, first - 1)).filter(([at]) => at - samples[Math.max(0, first - 1)][0] <= 1500);
    const seconds = (run[run.length - 1][0] - run[0][0]) / 1000;
    const metres = Math.abs(run[run.length - 1][1] - run[0][1]);
    const fps = (run.length - 1) / seconds;
    const moving = run.slice(1).filter(([, z], k) => Math.abs(z - run[k][1]) > 1e-6).length / (run.length - 1);
    console.log(`playback: ${metres.toFixed(2)} m in ${seconds.toFixed(2)} s at ${fps.toFixed(0)} fps, ${(100 * moving).toFixed(0)}% of frames moving`);
    expect(first).toBeGreaterThan(-1);
    // Real time, not the diorama's pace (which crossed the whole 10 m in two frames). The software
    // renderer here draws about 8 frames a second and delays the ticks, so the bounds are loose;
    // frame-by-frame smoothness is measured on the PC's GPU (scripts/profile-splat.mjs).
    expect(metres / seconds).toBeGreaterThan(0.25);
    expect(metres / seconds).toBeLessThan(2);
    expect(moving).toBeGreaterThan(0.8);
    await page.setViewportSize({ width: 1600, height: 1000 });
    // The diorama instead, and back.
    await stage.getByRole('group', { name: 'Scene' }).getByRole('button', { name: 'Diorama' }).click();
    await expect(stage.getByTestId('scan-stage')).toHaveCount(0);
    await expect(stage.locator('canvas').first()).toBeVisible();
    await stage.getByRole('group', { name: 'Scene' }).getByRole('button', { name: '3D scan' }).click();
    await expect(stage.getByTestId('splat-view')).toHaveAttribute('data-state', 'ready', { timeout: 30000 });
    // The scan's card, once it is selected, says what its button does.
    await page.getByRole('button', { name: /^\d\d:\d\d LiDAR scan$/ }).first().click();
    await expect(page.getByRole('button', { name: 'Open the scan in 3D' }).first()).toBeVisible();
  } finally {
    await writeFile(sceneFile, original);
    await rm(path.join(folder, 'splat'), { recursive: true, force: true });
  }
});

test('a scan with no 3D scene leaves the visit its diorama', async ({ page }) => {
  await page.goto('/?date=2026-10-21');
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
  const stage = page.getByRole('main', { name: 'Diorama' });
  await expect(stage.getByTestId('scan-stage')).toHaveCount(0);
  await expect(stage.getByRole('group', { name: 'Scene' })).toHaveCount(0);
  await expect(stage.getByRole('button', { name: /LiDAR scan/ }).first()).toBeVisible();
});
