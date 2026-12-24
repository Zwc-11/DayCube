import { execFile } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { Page } from '@playwright/test';
import { DAY, MOMENT } from './scanScene';
import { flatQuadsGlb, glb } from './meshView';
import { GROUND_TEXTURE, groundPictures, png } from './groundPicture';

// A scan's track (docs/live.md, "The track") for the specs of the 3D that plays with the video: a few seconds of a plane at a
// known depth, 2 m in front of a camera that walks along -z at 1 m/s, with a "mover" patch of the plane marked in each frame's
// mask; the whole video it counts seconds in, made by FFmpeg; and the moment's answers around them. Nothing here is a person's.

const run = promisify(execFile);

/** Frames a second, as the server's ``LIVE_FPS``. */
export const FPS = 10;
/** How many frames the track has: t = 0 ... 4.9 s. */
export const FRAMES = 50;
/** The video's length, seconds: one frame of the track's last is still inside it. */
export const VIDEO_S = 5;
/** The depth maps' size in samples, and the pictures' (the depth is the picture's size over 4). */
export const DEPTH = { w: 16, h: 9 } as const;
export const IMAGE = { w: 64, h: 36 } as const;
/** Every sample of the plane is this far from its camera, metres: ``0x4000`` is the half-float 2. */
export const PLANE_M = 2;
/** The camera's field of view across the picture: ``fx = IMAGE.w / 2 / tan(30 deg)``. */
export const FX = IMAGE.w / 2 / Math.tan(Math.PI / 6);
/** The depth samples (columns and rows, both ends included) that the mask marks as moved, in each frame: the middle of the picture. */
export const MOVER = { columns: [6, 9], rows: [3, 5] } as const;
/** The camera's height above the world's floor, metres. */
export const EYE_M = 1;
/** The track's own time is the keyframes' at whole seconds: a camera's ``x`` may wobble between them by this much, metres. */
export const KEYFRAME_EVERY_S = 1;

export const key = (k: number) => `f${String(k).padStart(6, '0')}`;
export const timeOf = (k: number) => k / FPS;

/** Six well-separated colours: frame k's static pixels are ``PALETTE[k % 6]`` and its mover patch ``PALETTE[(k + 3) % 6]``, so that what is
 *  on screen says which frame and which kind of pixel it is. */
export const PALETTE: readonly (readonly [number, number, number])[] = [
  [220, 50, 50], [50, 200, 70], [60, 90, 230], [220, 200, 50], [200, 60, 200], [50, 200, 210],
];
export const staticColour = (k: number) => PALETTE[k % 6];
export const moverColour = (k: number) => PALETTE[(k + 3) % 6];

const isMover = (column: number, row: number) =>
  column >= MOVER.columns[0] && column <= MOVER.columns[1] && row >= MOVER.rows[0] && row <= MOVER.rows[1];

/** The depth samples that a mask of ``movers`` leaves for a frame's still triangles: the samples of the triangles none of whose corners moved (the
 *  quads' two triangles, as ``liveSheet`` makes them: a b c and b d c). Counted here, apart from the viewer's code. */
export function stillSamples(movers: boolean): number {
  const [w, h] = [DEPTH.w, DEPTH.h];
  const used = new Set<number>();
  for (let j = 0; j < h - 1; j++) {
    for (let i = 0; i < w - 1; i++) {
      const [a, b, c, d] = [j * w + i, j * w + i + 1, (j + 1) * w + i, (j + 1) * w + i + 1];
      const moved = (k: number) => movers && isMover(k % w, Math.floor(k / w));
      for (const triangle of [[a, b, c], [b, d, c]]) if (!triangle.some(moved)) triangle.forEach((k) => used.add(k));
    }
  }
  return used.size;
}

/** How many depth samples the mask marks as moved. */
export const moverSamples = (movers: boolean) => (movers ? (MOVER.columns[1] - MOVER.columns[0] + 1) * (MOVER.rows[1] - MOVER.rows[0] + 1) : 0);
/** The samples of a whole sheet, every pixel. */
export const ALL_SAMPLES = DEPTH.w * DEPTH.h;

/** Where the camera is at frame ``k``: along -z at 1 m/s, ``wobble`` metres to the side in between whole seconds. */
export function cameraAt(k: number, wobble: number): [number, number, number] {
  const t = timeOf(k);
  return [wobble * Math.sin((2 * Math.PI * t) / KEYFRAME_EVERY_S), EYE_M, -t];
}

/** ``frames.json``, as the server writes it. The camera looks along -z with y up: OpenCV's x right is the world's +x, its y down is -y, its z forward is -z. */
export function framesJson(wobble: number, historyS = 3, refined?: boolean): object {
  return {
    version: 1, stage: 'track', fps: FPS, history_s: historyS,
    frames: Array.from({ length: FRAMES }, (_, k) => {
      const [x, y, z] = cameraAt(k, wobble);
      return {
        key: key(k), index: k, t: timeOf(k), keyframe: k % FPS === 0,
        K: [[FX, 0, IMAGE.w / 2], [0, FX, IMAGE.h / 2], [0, 0, 1]],
        c2w: [[1, 0, 0, x], [0, -1, 0, y], [0, 0, -1, z], [0, 0, 0, 1]],
        image: { file: `${key(k)}.jpg`, w: IMAGE.w, h: IMAGE.h },
        depth: { file: `${key(k)}.f16`, w: DEPTH.w, h: DEPTH.h },
        mask: { file: `${key(k)}.u8`, w: DEPTH.w, h: DEPTH.h },
        ...(refined === undefined ? {} : { refined }),
      };
    }),
  };
}

/** One mask: a byte a depth sample, 1 where it moved. */
export function maskFile(movers: boolean): Buffer {
  const mask = Buffer.alloc(ALL_SAMPLES);
  if (movers) for (let row = 0; row < DEPTH.h; row++) for (let column = 0; column < DEPTH.w; column++) if (isMover(column, row)) mask[row * DEPTH.w + column] = 1;
  return mask;
}

/** One depth map: the plane, 2 m away everywhere (half-float 0x4000). */
export function depthFile(): Buffer {
  const depth = Buffer.alloc(2 * ALL_SAMPLES);
  for (let k = 0; k < ALL_SAMPLES; k++) depth.writeUInt16LE(0x4000, 2 * k);
  return depth;
}

// The replay of the specs' track (docs/scan-replay.md): one page, for each frame a tile of the plane at its depth, every sample measured and, but for the mover patch, confirmed; beside it
// the patch's own tile, at the same depth. One matte does for all of them.

const COLUMNS = 8;
export const REPLAY = {
  version: 1, track: 'a'.repeat(32), width: DEPTH.w, height: DEPTH.h, columns: COLUMNS, rows: 40, frames: FRAMES, pages: [`replay/${'b'.repeat(32)}/grid000.png`],
  mattes: `replay/${'b'.repeat(32)}/matte`, bytes: 1000, seconds: 0.1,
};

const [MEASURED, CONFIRMED, MOVES, BEHIND] = [1, 2, 4, 8];

/** The page; ``movers``: the patch moves, as the track's masks then say. */
export function replayPage(movers: boolean): Buffer {
  const mm = PLANE_M * 1000;
  return png(2 * COLUMNS * DEPTH.w, Math.ceil(FRAMES / COLUMNS) * DEPTH.h, 3, (c, r) => {
    const moves = movers && isMover(c % DEPTH.w, r % DEPTH.h);
    if (Math.floor(c / DEPTH.w) % 2) return moves ? [mm >> 8, mm & 255, MOVES] : [0, 0, 0];
    return [mm >> 8, mm & 255, moves ? BEHIND : MEASURED + CONFIRMED];
  });
}

/** A photograph's matte: white where the patch moves. */
export const replayMatte = (movers: boolean): Buffer =>
  png(DEPTH.w, DEPTH.h, 3, (c, r) => (movers && isMover(c, r) ? [255, 255, 255] : [0, 0, 0]));

/** Where the wall of ``TrackAnswers.wall`` stands, metres to the right of the walk: along all of it, 2.4 m high. */
export const WALL_X = 1.5;

/** The ground and that wall, whose vertices are as close as a scan's: a walker is stopped by them. */
function walledGlb(): Buffer {
  const [across, up, side] = [161, 25, 0.1];
  const positions = [[-6, 0, -12], [6, 0, -12], [6, 0, 4], [-6, 0, 4]].flat();
  const indices = [0, 1, 2, 0, 2, 3];
  for (let j = 0; j < up; j++) for (let i = 0; i < across; i++) positions.push(WALL_X, j * side, -12 + i * side);
  for (let j = 0; j < up - 1; j++) for (let i = 0; i < across - 1; i++) {
    const a = 4 + j * across + i;
    indices.push(a, a + 1, a + across, a + 1, a + across + 1, a + across);
  }
  return glb(positions, positions.map((_, k) => [0.3, 0.34, 0.3][k % 3]), indices);
}

// Painted views (docs/scan-replay.md, "Painted pages") of the specs' own: from the walk, each looking straight to the left, where nothing was filmed, at a plane ``PLANE_M`` away.
/** The colour of the painted views, none of the photographs' and not the mesh's. */
export const PAINTED_COLOUR = [250, 130, 20] as const;
const PAINTED_IN = 'replay/painted';
export const paintedEntry = (count: number) => ({
  version: 1, model: 'a test', width: DEPTH.w, height: DEPTH.h, columns: COLUMNS, rows: 40, frames: count, pages: [`${PAINTED_IN}/${count}/grid000.png`], views: `${PAINTED_IN}/views.json`,
});
const paintedViews = (count: number) => ({
  frames: Array.from({ length: count }, (_, k) => ({
    key: `p${k}`, t: 0, K: [[FX, 0, IMAGE.w / 2], [0, FX, IMAGE.h / 2], [0, 0, 1]], c2w: [[0, 0, -1, 0], [0, -1, 0, EYE_M], [-1, 0, 0, -k], [0, 0, 0, 1]], image: { file: 'view.png', w: IMAGE.w, h: IMAGE.h },
  })),
});

const hex = ([r, g, b]: readonly number[]) => [r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('');

/** What the track folder is made of: the pictures and the whole video, in a folder of their own that ``dispose`` removes. */
export interface TrackFolder {
  dir: string;
  /** The picture of frame ``k``, a JPEG. */
  picture: (k: number) => Buffer;
  video: Buffer;
  dispose: () => void;
}

/** FFmpeg makes each frame's picture (its static colour, and its mover patch in the other, where the mask will say it moved) and the 5 s video. */
export async function makeTrackFolder(): Promise<TrackFolder> {
  const dir = mkdtempSync(path.join(tmpdir(), 'daycube-track-'));
  mkdirSync(path.join(dir, 'track'));
  const [x0, y0] = [MOVER.columns[0] * (IMAGE.w / DEPTH.w), MOVER.rows[0] * (IMAGE.h / DEPTH.h)];
  const [w, h] = [(MOVER.columns[1] - MOVER.columns[0] + 1) * (IMAGE.w / DEPTH.w), (MOVER.rows[1] - MOVER.rows[0] + 1) * (IMAGE.h / DEPTH.h)];
  const frames = Array.from({ length: FRAMES }, (_, k) => k);
  for (let from = 0; from < frames.length; from += 4) {
    await Promise.all(
      frames.slice(from, from + 4).map((k) =>
        run('ffmpeg', [
          '-v', 'error', '-y', '-f', 'lavfi', '-i', `color=c=0x${hex(staticColour(k))}:s=${IMAGE.w}x${IMAGE.h}:d=1`,
          '-vf', `drawbox=x=${x0}:y=${y0}:w=${w}:h=${h}:color=0x${hex(moverColour(k))}:t=fill`,
          '-frames:v', '1', '-q:v', '2', path.join(dir, 'track', `${key(k)}.jpg`),
        ]),
      ),
    );
  }
  // A real video, whose frames are 0.1 s apart (as the track's) and which has a key frame every 5, so that a seek lands on a frame.
  await run('ffmpeg', [
    '-v', 'error', '-y', '-f', 'lavfi', '-i', `testsrc=s=96x54:r=${FPS}:d=${VIDEO_S}`, '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-g', '5',
    '-movflags', '+faststart', path.join(dir, 'full.mp4'),
  ]);
  const video = readFileSync(path.join(dir, 'full.mp4'));
  return {
    dir, video,
    picture: (k) => readFileSync(path.join(dir, 'track', `${key(k)}.jpg`)),
    dispose: () => rmSync(dir, { recursive: true, force: true }),
  };
}

/** What the mocked API answers now. Change it between steps of a test. */
export interface TrackAnswers {
  /** The moment has a track; false: it has none (``track`` null). */
  track: boolean;
  /** The mask marks the mover patch (true) or nothing (false). */
  movers: boolean;
  /** The camera's sideways wobble between whole seconds, metres (0: a straight walk). */
  wobble: number;
  /** ``history_s`` of ``frames.json``. */
  historyS: number;
  /** The moment names the whole video as ``track.video`` (true), or has the vault's own (false). */
  video: boolean;
  /** The point scene is four marker splats at the corners of frame 0's plane, in the world's own coordinates (``MARKERS``), and nothing else:
   *  white points on the plane's own place, which the track's sheet is to lie round (the Points view's placement test). */
  markers: boolean;
  /** ``track_possible`` of the moment: the scan has a depth model's capture and its kept video (true), a LiDAR scan or a capture with no video
   *  has not (false), or the API does not say (undefined: an older one). */
  trackPossible: boolean | undefined;
  /** The mesh has a ground texture (``mesh.ground.texture``, ``fixtures/groundPicture.ts``) and the files of it are served. */
  ground: boolean;
  /** A wall stands to the right of the walk (``WALL_X``). */
  wall: boolean;
  /** How many views a model has painted of the place (``replay.painted``): 0, none listed. */
  painted: number;
  /** ``scene.replay`` (``REPLAY``), its page served: a replay to draw; null, none and none to ask for; undefined, one that the viewer asks for (``POST /moment/<id>/replay``, which gives it). */
  replay: typeof REPLAY | { track: string; failed: true } | null | undefined;
  /** What the track's frames say of their cameras: put right between the keyframes or not; undefined, nothing, as a track of before replays, which has none. */
  refined: boolean | undefined;
  /** The track job that ``GET /jobs?kind=track&moment=`` answers: null for none (a scan from before tracks, or an API that has restarted). */
  job: TrackJobAnswer | null;
  /** The jobs route does not answer (503). */
  jobsDown: boolean;
  /** What ``POST /moment/<id>/track`` answers (``status`` and the JSON of its body) and, once it has been asked, the job that is the latest. */
  retry: { status: number; body: unknown; then: TrackJobAnswer | null };
  /** The asks of ``POST /moment/<id>/track``, as the API got them. */
  retried: { url: string; method: string; authorization: string | undefined }[];
  /** The photographic splat's answers. */
  splat: SplatAnswers;
  /** Files asked for, by name, and ``jobs`` and ``moment`` for the job and the moment: for a test to say what was and was not fetched. */
  asked: Map<string, number>;
}

/** What the mocked API answers of the scan's photographic splat (S24: ``splat_possible``, ``GET /jobs?kind=splat``, ``POST /moment/{id}/splat``). The defaults are a scan that says nothing of it. */
export interface SplatAnswers {
  /** ``splat_possible`` of the moment; undefined leaves the key out (an older API). */
  possible: boolean | undefined;
  /** The scene's splat is a depth model's (``depth_by: 'model'``), as a video's scan is; a LiDAR scan's is not. */
  model: boolean;
  /** The moment has the trained splat (``splat.trained``). */
  trained: boolean;
  /** The splat job that ``GET /jobs?kind=splat&moment=`` answers: null for none. */
  job: TrackJobAnswer | null;
  /** What ``POST /moment/<id>/splat`` answers and, for a 202, the job that is the latest after it. */
  retry: { status: number; body: unknown; then: TrackJobAnswer | null };
  /** The asks of ``POST /moment/<id>/splat``. */
  retried: string[];
}

/** A track job as ``GET /jobs`` has it (``api/jobs.py``): ``pct`` is as far as its last step with a count, ``message`` the step. */
export interface TrackJobAnswer { status: 'queued' | 'running' | 'complete' | 'failed'; message: string; pct?: number; total?: number }

/** The job that a retry queues, as the API has it a moment after: running, a few windows in. */
export const RETRIED_JOB: TrackJobAnswer = { status: 'running', message: 'Making it play with the video 1 of 8', pct: 12, total: 8 };

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;
/** The keyframes' path, every whole second: the same camera as the track's at those times. */
const KEYFRAME_TIMES = Array.from({ length: VIDEO_S + 1 }, (_, k) => k * KEYFRAME_EVERY_S);
const CAMERAS = {
  t: KEYFRAME_TIMES, position: KEYFRAME_TIMES.map((t) => [0, EYE_M, -t]), forward: KEYFRAME_TIMES.map(() => [0, 0, -1]),
  up: KEYFRAME_TIMES.map(() => [0, 1, 0]), fov_long_deg: 60, fov_short_deg: 45,
};
const BOUNDS = { min: [-6, 0, -12], max: [6, 2, 4] };
const MESH = {
  status: 'made', file: 'mesh/scene.glb', triangles: 2, vertices: 4, voxel_m: 0.04, bounds: BOUNDS,
  check: { points: 100, median_m: 0.012, p90_m: 0.03 },
};
const SPLAT = { status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: 300, bounds: BOUNDS };
/** A strip of ground points, as ``daycube splat`` writes them (32 bytes each). */
function splatFile(): Buffer {
  const n = SPLAT.points;
  const records = Buffer.alloc(32 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    records.writeFloatLE(((i * 7) % 20) / 10 - 1, o);
    records.writeFloatLE(0, o + 4);
    records.writeFloatLE(-(i % 30) / 3, o + 8);
    for (let k = 0; k < 3; k++) records.writeFloatLE(0.05, o + 12 + 4 * k);
    records.set([200, 120 + (i % 100), 60, 230, 255, 128, 128, 128], o + 24);
  }
  return records;
}

/** Where the markers are: 0.95 m either side of the middle of frame 0's plane, 0.4 m over and under its height, and 5 cm in front of it
 *  (frame 0's camera is at (0, ``EYE_M``, 0) looking along -z, its plane at ``-PLANE_M``). A marker stands for a spot of the memory layer
 *  that the sheet of the live frame must lie against. */
export const MARKERS: readonly (readonly [number, number, number])[] = [-1, 1].flatMap((sx) => [-1, 1].map((sy) => [sx * 0.95, EYE_M + sy * 0.4, -PLANE_M + 0.05] as const));

/** The four markers as ``daycube splat`` writes points: opaque white, small. */
function markerFile(): Buffer {
  const records = Buffer.alloc(32 * MARKERS.length);
  MARKERS.forEach(([x, y, z], i) => {
    const o = 32 * i;
    [x, y, z].forEach((v, k) => records.writeFloatLE(v, o + 4 * k));
    for (let k = 0; k < 3; k++) records.writeFloatLE(0.03, o + 12 + 4 * k);
    records.set([255, 255, 255, 255, 255, 128, 128, 128], o + 24);
  });
  return records;
}

/** A byte-range answer of ``body`` for the request's ``range`` header (a browser asks a video this way, and seeks by it). */
function ranged(body: Buffer, range: string | undefined, type: string) {
  const match = range && /^bytes=(\d*)-(\d*)$/.exec(range);
  if (!match) return { status: 200, body, headers: { 'content-type': type, 'accept-ranges': 'bytes' } };
  const start = match[1] ? Number(match[1]) : 0;
  const end = Math.min(match[2] ? Number(match[2]) : body.length - 1, body.length - 1);
  return {
    status: 206, body: body.subarray(start, end + 1),
    headers: { 'content-type': type, 'accept-ranges': 'bytes', 'content-range': `bytes ${start}-${end}/${body.length}` },
  };
}

/**
 * The e2e vault's scan moment answered as one with a mesh, a point scene and a track (``answers.track``), in a folder of the
 * files of ``folder``; the track's files and its whole video as ``answers`` says at the time.
 */
export async function serveTrack(page: Page, folder: TrackFolder, over: Partial<TrackAnswers> = {}): Promise<TrackAnswers> {
  const answers: TrackAnswers = {
    track: true, movers: true, wobble: 0, historyS: 3, video: true, markers: false, ground: false, wall: false, painted: 0, replay: null, refined: undefined, trackPossible: true, job: null, jobsDown: false,
    retry: { status: 202, body: { job_id: 'job-2' }, then: RETRIED_JOB }, retried: [], asked: new Map(),
    splat: { possible: undefined, model: false, trained: false, job: null, retry: { status: 202, body: { job_id: 'splat-1' }, then: null }, retried: [] }, ...over,
  };
  const count = (name: string) => answers.asked.set(name, (answers.asked.get(name) ?? 0) + 1);
  const depth = depthFile();
  const ground = answers.wall ? walledGlb() : flatQuadsGlb([{ y: 0, x: [-6, 6], z: [-12, 4], colour: [0.3, 0.34, 0.3] }]);
  const points = answers.markers ? markerFile() : splatFile();
  await page.route(new RegExp(`/api/moment/${MOMENT}\\?`), async (route) => {
    count('moment');
    const { track_possible: _known, ...real } = await (await route.fetch()).json(); // the real API's own answer is the test's to give
    await route.fulfill({
      json: {
        ...real,
        scene: {
          ...real.scene,
          backdrop: null, // none, and none to ask for (backdrop.spec.ts has them)
          ...(answers.replay === undefined ? {} : { replay: answers.replay && answers.painted ? { ...answers.replay, painted: paintedEntry(answers.painted) } : answers.replay }),
          mesh: answers.ground ? { ...MESH, ground: { height: 0, cells: 2, area_m2: 192, texture: GROUND_TEXTURE } } : MESH,
          splat: {
            ...SPLAT,
            ...(answers.splat.model ? { depth_by: 'model' } : {}),
            ...(answers.splat.trained ? { status: 'trained', trained: 'splat/trained.splat', splats: 300, psnr_db: 24.1, seconds: 612 } : {}),
          },
        },
        ...(answers.splat.possible === undefined ? {} : { splat_possible: answers.splat.possible }),
        splat_cameras: CAMERAS,
        ...(answers.trackPossible === undefined ? {} : { track_possible: answers.trackPossible }),
        track: answers.track
          ? {
              frames: 'track/frames.json', fps: FPS, count: FRAMES, movers_share: 0.083, seconds: 4.2, device: 'cpu',
              ...(answers.video ? { video: 'full.mp4' } : {}),
            }
          : null,
      },
    });
  });
  await page.route(new RegExp(`/api/jobs\\?kind=track&moment=${MOMENT}$`), (route) => {
    count('jobs');
    if (answers.jobsDown) return route.fulfill({ status: 503, json: { detail: 'The API is not answering' } });
    return route.fulfill({ json: answers.job });
  });
  await page.route(new RegExp(`/api/jobs\\?kind=splat&moment=${MOMENT}$`), (route) => {
    count('splat-jobs');
    return route.fulfill({ json: answers.splat.job });
  });
  await page.route(new RegExp(`/api/moment/${MOMENT}/splat\\?date=${DAY}$`), (route) => {
    answers.splat.retried.push(route.request().method());
    if (answers.splat.retry.status === 202) answers.splat.job = answers.splat.retry.then;
    return route.fulfill({ status: answers.splat.retry.status, json: answers.splat.retry.body });
  });
  await page.route(new RegExp(`/api/moment/${MOMENT}/track\\?date=${DAY}$`), (route) => {
    const request = route.request();
    answers.retried.push({ url: request.url(), method: request.method(), authorization: request.headers().authorization });
    if (answers.retry.status === 202) answers.job = answers.retry.then;
    return route.fulfill({ status: answers.retry.status, json: answers.retry.body });
  });
  await page.route(`**${SCAN}/${REPLAY.pages[0]}`, (route) => (count('grid'), route.fulfill({ body: replayPage(answers.movers), contentType: 'image/png' })));
  await page.route(`**${SCAN}/${REPLAY.mattes}/*.png`, (route) => (count('matte'), route.fulfill({ body: replayMatte(answers.movers), contentType: 'image/png' })));
  await page.route(new RegExp(`/api/moment/${MOMENT}/replay\\?date=${DAY}$`), (route) => (count('replay'), route.fulfill({ json: { replay: REPLAY } })));
  await page.route(`**${SCAN}/${PAINTED_IN}/**`, (route) => {
    const name = route.request().url().split('/').pop()!;
    count(`painted ${name}`);
    if (name === 'views.json') return route.fulfill({ json: paintedViews(answers.painted) });
    return route.fulfill({ contentType: 'image/png', body: name === 'view.png' ? png(IMAGE.w, IMAGE.h, 3, () => [...PAINTED_COLOUR]) : replayPage(false) });
  });
  if (answers.ground) {
    const pictures = groundPictures();
    await page.route(`**${SCAN}/${GROUND_TEXTURE.colour}`, (route) => route.fulfill({ body: pictures.colour, contentType: 'image/png' }));
    await page.route(`**${SCAN}/${GROUND_TEXTURE.alpha}`, (route) => route.fulfill({ body: pictures.alpha, contentType: 'image/png' }));
  }
  await page.route(`**${SCAN}/mesh/scene.glb`, (route) => route.fulfill({ body: ground, contentType: 'model/gltf-binary' }));
  await page.route(`**${SCAN}/splat/lidar.splat`, (route) => route.fulfill({ body: points, contentType: 'application/octet-stream' }));
  await page.route(`**${SCAN}/splat/trained.splat`, (route) => route.fulfill({ body: points, contentType: 'application/octet-stream' }));
  await page.route(`**${SCAN}/splat/cameras.json`, (route) => route.fulfill({ json: CAMERAS }));
  await page.route(`**${SCAN}/full.mp4`, (route) => {
    const made = ranged(folder.video, route.request().headers().range, 'video/mp4');
    answers.asked.set('full.mp4', (answers.asked.get('full.mp4') ?? 0) + 1);
    return route.fulfill(made);
  });
  await page.route(new RegExp(`${SCAN}/track/([^/?]+)$`), (route) => {
    const name = /\/track\/([^/?]+)$/.exec(route.request().url())![1];
    answers.asked.set(name, (answers.asked.get(name) ?? 0) + 1);
    const frame = /^f(\d{6})\.(jpg|f16|u8)$/.exec(name);
    if (name === 'frames.json') return route.fulfill({ json: framesJson(answers.wobble, answers.historyS, answers.refined) });
    if (!frame) return route.fulfill({ status: 404, body: '' });
    const k = Number(frame[1]);
    if (frame[2] === 'jpg') return route.fulfill({ body: folder.picture(k), contentType: 'image/jpeg' });
    if (frame[2] === 'f16') return route.fulfill({ body: depth, contentType: 'application/octet-stream' });
    return route.fulfill({ body: maskFile(answers.movers), contentType: 'application/octet-stream' });
  });
  return answers;
}
