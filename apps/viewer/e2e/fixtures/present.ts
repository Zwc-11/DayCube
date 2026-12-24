import { execFile } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { Page } from '@playwright/test';
import { GROUND_TEXTURE, groundPictures } from './groundPicture';
import { flatQuadsGlb } from './meshView';
import { DAY, MOMENT } from './scanScene';

// A fictional scan for the present's splats (docs/live.md, "Present splats"): a camera that stands still at (0, 1, 0) looking along -z at a
// wall 4 m away, a red block 3 m away that crosses its picture from left to right at a constant speed, a dozen track frames of it with their
// masks and object ids, the block's object track, a stand-in for the trained splat (the wall a little behind where the frames have it, a
// magenta patch of floaters 2 m from the camera that every frame sees through, and a yellow patch behind the camera, between a stand behind
// and above it and the block), the ground's picture on a level that crosses the block, and, where a test asks for it, the trained splat's
// imagined part (a cyan patch). Made here, by this script and FFmpeg; nothing in it is a recording.

const run = promisify(execFile);

/** Frames a second: the server's ``LIVE_FPS_CPU``, so that a frame lives half a second and a seek between two lands well inside one. */
export const FPS = 2;
export const FRAMES = 12;
/** The video's length and rate, seconds and frames a second: a frame every 20 ms, so that a seek is drawn at the time asked to 20 ms. */
export const VIDEO_S = 6;
export const VIDEO_FPS = 50;
export const DEPTH = { w: 64, h: 36 } as const;
export const IMAGE = { w: 256, h: 144 } as const;
/** The camera's focal length at the picture's size: 60 degrees across it. */
export const FX = IMAGE.w / 2 / Math.tan(Math.PI / 6);
export const EYE: readonly [number, number, number] = [0, 1, 0];
/** How far the frames' wall is, metres. */
export const WALL_M = 4;
/** The block: 3 m away, 0.6 m wide, its middle at ``X0 + V t``; 12 depth rows high about the eye's height, so that its top and bottom are the
 *  edges of depth rows (and of picture rows) and no sample is part block, part wall. */
const BLOCK_HALF_M = (6 * 3) / (FX * (DEPTH.w / IMAGE.w));
export const BLOCK = { depth: 3, width: 0.6, bottom: EYE[1] - BLOCK_HALF_M, top: EYE[1] + BLOCK_HALF_M } as const;
export const X0 = -1.2;
export const V = 0.45;
/** The block's object id (``track/fNNNNNN.id8``, ``objects.json``). */
export const BLOCK_ID = 1;
export const RED: readonly [number, number, number] = [220, 30, 30];
export const LIVE_WALL: readonly [number, number, number] = [70, 90, 160];
/** The place's wall (the trained splat's), 5 % behind the frames': the same surface, within a depth model's error. */
export const PLACE_WALL_M = 4.2;
export const PLACE_WALL: readonly [number, number, number] = [70, 160, 80];
/** The floaters: magenta splats on a grid at 2 m, which every frame sees through (its depth there is the wall's 4 m): drawn in front of the
 *  frame, were it sorted with the place. */
export const GHOST = { z: -2, x: [0.5, 0.9], y: [1.3, 1.6], step: 0.05, colour: [200, 50, 200] as const };
const ghostAxis = (range: readonly number[]) => Array.from({ length: Math.round((range[1] - range[0]) / GHOST.step) + 1 }, (_, k) => range[0] + k * GHOST.step);
export const GHOST_POINTS = ghostAxis(GHOST.x).flatMap((x) => ghostAxis(GHOST.y).map((y) => [x, y, GHOST.z] as const));

export const key = (k: number) => `f${String(k).padStart(6, '0')}`;
export const timeOf = (k: number) => k / FPS;
/** The block's middle, along x, at video time ``t``. */
export const blockX = (t: number) => X0 + V * t;

/** A stand behind and above the camera, as the Live stand is, the time it looks at the block from, and the point of the block it looks at (its
 *  upper part, which the stand sees above the ground's picture). */
export const STAND: readonly [number, number, number] = [0, 2.5, 5];
export const STAND_T = 1;
export const STAND_AT: readonly [number, number, number] = [X0 + V * STAND_T, 1.2, -3];
/** The place's yellow patch: half a metre square, facing the stand, 45 % of the way from the stand to ``STAND_AT``, so that it stands between
 *  the two (behind the frames' camera, where no frame sees it). */
export const BETWEEN = { share: 0.45, size: 0.5, step: 0.04, colour: [220, 200, 40] as const };
const towards = STAND.map((s, k) => s + BETWEEN.share * (STAND_AT[k] - s));
const betweenAxis = Array.from({ length: Math.round(BETWEEN.size / BETWEEN.step) + 1 }, (_, k) => -BETWEEN.size / 2 + k * BETWEEN.step);
export const BETWEEN_POINTS = betweenAxis.flatMap((dx) => betweenAxis.map((dy) => [towards[0] + dx, towards[1] + dy, towards[2]] as const));

/** The ground's picture (``fixtures/groundPicture.ts``'s, 6 m square) laid at this height, from x = -3 and z = -3.6: a level just under the
 *  eye, which crosses the block's lower half on the screen. The place's own splats write no depth, so a picture drawn after them covers them;
 *  the present must not be covered. */
export const GROUND_Y = 0.85;
export const GROUND = { ...GROUND_TEXTURE, origin: [-3, GROUND_Y, -3.6] as [number, number, number] };

/** Whether the ray through pixel (``u``, ``v``) of a camera of focal ``f`` and centre (``cx``, ``cy``) meets the block at time ``t``. */
function onBlock(u: number, v: number, f: number, cx: number, cy: number, t: number): boolean {
  const x = ((u - cx) / f) * BLOCK.depth;
  const y = EYE[1] - ((v - cy) / f) * BLOCK.depth; // OpenCV's y is down
  return Math.abs(x - blockX(t)) <= BLOCK.width / 2 && y >= BLOCK.bottom && y <= BLOCK.top;
}

/** Frame ``k``'s depth (half-floats: 3 m on the block, 4 m on the wall), mask and object ids, at the depth's size. */
export function depthFiles(k: number): { depth: Buffer; mask: Buffer; ids: Buffer } {
  const f = FX * (DEPTH.w / IMAGE.w);
  const [depth, mask, ids] = [Buffer.alloc(2 * DEPTH.w * DEPTH.h), Buffer.alloc(DEPTH.w * DEPTH.h), Buffer.alloc(DEPTH.w * DEPTH.h)];
  for (let j = 0; j < DEPTH.h; j++) {
    for (let i = 0; i < DEPTH.w; i++) {
      const n = j * DEPTH.w + i;
      const block = onBlock(i + 0.5, j + 0.5, f, DEPTH.w / 2, DEPTH.h / 2, timeOf(k));
      depth.writeUInt16LE(block ? 0x4200 : 0x4400, 2 * n); // 3.0 and 4.0 as half-floats
      mask[n] = block ? 1 : 0;
      ids[n] = block ? BLOCK_ID : 0;
    }
  }
  return { depth, mask, ids };
}

/** Frame ``k``'s picture as a binary PPM: the block red, the wall blue. */
function picturePpm(k: number): Buffer {
  const body = Buffer.alloc(3 * IMAGE.w * IMAGE.h);
  for (let v = 0; v < IMAGE.h; v++) {
    for (let u = 0; u < IMAGE.w; u++) body.set(onBlock(u + 0.5, v + 0.5, FX, IMAGE.w / 2, IMAGE.h / 2, timeOf(k)) ? RED : LIVE_WALL, 3 * (v * IMAGE.w + u));
  }
  return Buffer.concat([Buffer.from(`P6\n${IMAGE.w} ${IMAGE.h}\n255\n`), body]);
}

export const FRAMES_JSON = {
  version: 1, stage: 'track', fps: FPS, history_s: 3, objects: 'objects.json',
  frames: Array.from({ length: FRAMES }, (_, k) => ({
    key: key(k), index: k, t: timeOf(k), keyframe: k % FPS === 0,
    K: [[FX, 0, IMAGE.w / 2], [0, FX, IMAGE.h / 2], [0, 0, 1]],
    c2w: [[1, 0, 0, EYE[0]], [0, -1, 0, EYE[1]], [0, 0, -1, EYE[2]], [0, 0, 0, 1]],
    image: { file: `${key(k)}.jpg`, w: IMAGE.w, h: IMAGE.h },
    depth: { file: `${key(k)}.f16`, w: DEPTH.w, h: DEPTH.h },
    mask: { file: `${key(k)}.u8`, w: DEPTH.w, h: DEPTH.h },
    ids: { file: `${key(k)}.id8`, w: DEPTH.w, h: DEPTH.h },
  })),
};

/** The block's track, as ``objects.json`` has a thing: its foot on the ground under its middle, at every frame, moving at ``V`` along +x. */
export const OBJECTS_JSON = {
  version: 1, stage: 'objects', fps: FPS, up: [0, 1, 0], ground: { point: [0, 0, 0], normal: [0, 1, 0] },
  objects: [{
    id: BLOCK_ID, kind: 'other', class: 'box', ego: false, height_m: BLOCK.top - BLOCK.bottom, height_from: 'measured', width_m: BLOCK.width, length_m: null,
    colours: { upper: [...RED], lower: null },
    samples: Array.from({ length: FRAMES }, (_, k) => ({
      t: timeOf(k), foot: [blockX(timeOf(k)), 0, -BLOCK.depth], heading: [1, 0, 0], speed: V, seen: true, score: 0.9,
    })),
  }],
};

/** The imagined part of the trained splat (docs/imagined.md, "The imagined world"): a cyan patch 30 cm in front of the place's wall, up and to
 *  the left of the camera's view, which the frames' wall covers in Live; and its ``scene.splat.imagined`` entry. */
export const IMAGINED = { z: -3.9, x: [-2, -1.4], y: [1.8, 2.3], step: 0.04, colour: [40, 210, 220] as const };
const imaginedAxis = (range: readonly number[]) => Array.from({ length: Math.round((range[1] - range[0]) / IMAGINED.step) + 1 }, (_, k) => range[0] + k * IMAGINED.step);
export const IMAGINED_POINTS = imaginedAxis(IMAGINED.x).flatMap((x) => imaginedAxis(IMAGINED.y).map((y) => [x, y, IMAGINED.z] as const));
export const IMAGINED_ENTRY = { file: 'splat/imagined.splat', splats: IMAGINED_POINTS.length, share: 0.41, views: 81, painter: { sampler: 'rcm', steps: 4 } };

/** Splats in ``daycube splat``'s 32-byte records: opaque, round, ``scale`` metres, of one colour. */
function splatRecords(points: readonly (readonly number[])[], scale: number, colour: readonly number[]): Buffer {
  return Buffer.concat(points.map(([x, y, z]) => {
    const record = Buffer.alloc(32);
    [x, y, z].forEach((v, k) => record.writeFloatLE(v, 4 * k));
    for (let k = 0; k < 3; k++) record.writeFloatLE(scale, 12 + 4 * k);
    record.set([...colour, 255, 255, 128, 128, 128], 24);
    return record;
  }));
}

/** The trained splat's stand-in: the place's wall (a grid of opaque splats 8 cm apart), the floaters and the patch between a stand and the block. */
export function placeSplats(): Buffer {
  const wall: [number, number, number][] = [];
  for (let x = -3.2; x <= 3.2 + 1e-9; x += 0.08) for (let y = -1.5; y <= 3.5 + 1e-9; y += 0.08) wall.push([x, y, -PLACE_WALL_M]);
  return Buffer.concat([splatRecords(wall, 0.05, PLACE_WALL), splatRecords(GHOST_POINTS, 0.03, GHOST.colour), splatRecords(BETWEEN_POINTS, 0.03, BETWEEN.colour)]);
}

/** The imagined part's file. */
export const imaginedSplats = (): Buffer => splatRecords(IMAGINED_POINTS, 0.03, IMAGINED.colour);

export const BOUNDS = { min: [-3.2, -1.5, -4.2], max: [3.2, 3.5, 2] };
const CAMERA_TIMES = Array.from({ length: VIDEO_S + 1 }, (_, k) => k);
export const CAMERAS = {
  t: CAMERA_TIMES, position: CAMERA_TIMES.map(() => [...EYE]), forward: CAMERA_TIMES.map(() => [0, 0, -1]), up: CAMERA_TIMES.map(() => [0, 1, 0]),
  fov_long_deg: 60, fov_short_deg: 36,
};

export interface PresentFolder {
  picture: (k: number) => Buffer;
  video: Buffer;
  dispose: () => void;
}

/** FFmpeg makes the frames' pictures (JPEG, from the PPMs above) and the whole video the inset plays. */
export async function makePresentFolder(): Promise<PresentFolder> {
  const dir = mkdtempSync(path.join(tmpdir(), 'daycube-present-'));
  mkdirSync(path.join(dir, 'track'));
  for (let k = 0; k < FRAMES; k++) {
    const ppm = path.join(dir, `${key(k)}.ppm`);
    writeFileSync(ppm, picturePpm(k));
    await run('ffmpeg', ['-v', 'error', '-y', '-i', ppm, '-q:v', '2', path.join(dir, 'track', `${key(k)}.jpg`)]);
  }
  await run('ffmpeg', [
    '-v', 'error', '-y', '-f', 'lavfi', '-i', `testsrc=s=96x54:r=${VIDEO_FPS}:d=${VIDEO_S}`, '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-g', '5',
    '-movflags', '+faststart', path.join(dir, 'full.mp4'),
  ]);
  return {
    video: readFileSync(path.join(dir, 'full.mp4')),
    picture: (k) => readFileSync(path.join(dir, 'track', `${key(k)}.jpg`)),
    dispose: () => rmSync(dir, { recursive: true, force: true }),
  };
}

/** A byte-range answer of ``body`` for the request's ``range`` header (a browser asks a video this way, and seeks by it). */
function ranged(body: Buffer, range: string | undefined) {
  const match = range && /^bytes=(\d*)-(\d*)$/.exec(range);
  const headers = { 'content-type': 'video/mp4', 'accept-ranges': 'bytes' };
  if (!match) return { status: 200, body, headers };
  const start = match[1] ? Number(match[1]) : 0;
  const end = Math.min(match[2] ? Number(match[2]) : body.length - 1, body.length - 1);
  return { status: 206, body: body.subarray(start, end + 1), headers: { ...headers, 'content-range': `bytes ${start}-${end}/${body.length}` } };
}

/** The e2e vault's scan moment answered as one with this trained splat (and its points), a mesh with the ground's picture, its cameras, and this
 *  track; the pictures of the frames ``broken`` are not pictures; the trained splat has ``imagined`` as its imagined entry (none by default);
 *  ``scene`` is laid over its ``scene.json`` and ``moment`` over the whole answer (the scan has no
 *  backdrop, and is not given one, unless ``scene`` says so). Resolves to how often the imagined part's file was asked for, as it is asked. */
export async function servePresent(
  page: Page, folder: PresentFolder,
  { broken = [], imagined = null, scene = {}, moment = {} }:
  { broken?: number[]; imagined?: Record<string, unknown> | null; scene?: Record<string, unknown>; moment?: Record<string, unknown> } = {},
): Promise<{ imagined: number }> {
  const scan = `/api/vault/${DAY}/moments/${MOMENT}`;
  const place = placeSplats();
  const pictures = groundPictures();
  const asked = { imagined: 0 };
  await page.route(new RegExp(`/api/moment/${MOMENT}\\?`), async (route) => {
    const real = await (await route.fetch()).json();
    await route.fulfill({
      json: {
        ...real,
        scene: {
          ...real.scene,
          mesh: {
            status: 'made', file: 'mesh/scene.glb', triangles: 2, vertices: 4, voxel_m: 0.04, bounds: BOUNDS, depth_by: 'model',
            check: { points: 100, median_m: 0.012, p90_m: 0.03 }, ground: { height: GROUND_Y, cells: 2, area_m2: 36, texture: GROUND },
          },
          splat: {
            status: 'trained', lidar: 'splat/lidar.splat', trained: 'splat/trained.splat', cameras: 'splat/cameras.json', points: 300, splats: place.length / 32,
            bounds: BOUNDS, depth_by: 'model', training: { psnr_db: 24.1, minutes: 4, masked: true, masked_share: 0.05, imagined_views: imagined ? IMAGINED_ENTRY.views : 0 },
            ...(imagined ? { imagined } : {}),
          },
          backdrop: null,
          ...scene,
        },
        splat_cameras: CAMERAS, track_possible: true, splat_possible: false,
        track: { frames: 'track/frames.json', fps: FPS, count: FRAMES, movers_share: 0.04, seconds: 3.1, device: 'cpu', video: 'full.mp4', objects: 1, people: 0 },
        ...moment,
      },
    });
  });
  await page.route(new RegExp(`/api/jobs\\?kind=(track|splat)&moment=${MOMENT}$`), (route) => route.fulfill({ json: null }));
  await page.route(`**${scan}/splat/trained.splat`, (route) => route.fulfill({ body: place, contentType: 'application/octet-stream' }));
  await page.route(`**${scan}/splat/lidar.splat`, (route) => route.fulfill({ body: place, contentType: 'application/octet-stream' }));
  await page.route(`**${scan}/splat/imagined.splat`, (route) => {
    asked.imagined += 1;
    return route.fulfill({ body: imaginedSplats(), contentType: 'application/octet-stream' });
  });
  await page.route(`**${scan}/splat/cameras.json`, (route) => route.fulfill({ json: CAMERAS }));
  await page.route(`**${scan}/mesh/scene.glb`, (route) => route.fulfill({ body: flatQuadsGlb([{ y: -1, x: [-3, 3], z: [-6, 0], colour: [0.3, 0.3, 0.3] }]), contentType: 'model/gltf-binary' }));
  await page.route(`**${scan}/${GROUND.colour}`, (route) => route.fulfill({ body: pictures.colour, contentType: 'image/png' }));
  await page.route(`**${scan}/${GROUND.alpha}`, (route) => route.fulfill({ body: pictures.alpha, contentType: 'image/png' }));
  await page.route(`**${scan}/full.mp4`, (route) => route.fulfill(ranged(folder.video, route.request().headers().range)));
  await page.route(new RegExp(`${scan}/track/([^/?]+)$`), (route) => {
    const name = /\/track\/([^/?]+)$/.exec(route.request().url())![1];
    if (name === 'frames.json') return route.fulfill({ json: FRAMES_JSON });
    if (name === 'objects.json') return route.fulfill({ json: OBJECTS_JSON });
    const frame = /^f(\d{6})\.(jpg|f16|u8|id8)$/.exec(name);
    if (!frame) return route.fulfill({ status: 404, body: '' });
    const k = Number(frame[1]);
    if (frame[2] === 'jpg') return route.fulfill({ body: broken.includes(k) ? Buffer.from('not a picture') : folder.picture(k), contentType: 'image/jpeg' });
    const files = depthFiles(k);
    const body = frame[2] === 'f16' ? files.depth : frame[2] === 'u8' ? files.mask : files.ids;
    return route.fulfill({ body, contentType: 'application/octet-stream' });
  });
  return asked;
}
