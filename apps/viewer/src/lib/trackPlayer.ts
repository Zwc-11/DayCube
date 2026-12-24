import type { TrackFile, TrackFrame, TrackIndex } from '@daycube/api-client';
import type { CameraPose } from './cameraPose';
import type { Vec3 } from './meshFrames';
import type { Stand } from './meshStand';

/**
 * Playing a scan's track (``track/frames.json``, written by the server next to the world): which frames are on
 * show at the video's time, which to load next, and a small cache of the frames decoded. Pure: ``trackSheets.ts``
 * fetches and decodes, ``components/live/TrackLayer.tsx`` draws.
 *
 * The frames are in time order, ``t`` seconds into the video, about ``fps`` a second.
 */

/** A time within this of another is the same time. A frame's ``t`` is written to a millisecond at best, and a sum such as
 *  3.3 - 3.0 is off by 2e-16 in doubles: without this, a frame exactly ``historyS`` back is in the window or out of it by luck. A
 *  microsecond is far under the 0.1 s between two frames, and far over double rounding for times of an hour. */
export const TIME_EPS_S = 1e-6;

/** The most frames a second a track has: the server's ``LIVE_FPS`` (10, the reference's rate). It sizes the cache. */
export const MAX_FPS = 10;

/** How far past the video's time frames are loaded while it plays, seconds. At 1x the video asks for a frame each 0.1 s and a
 *  frame (three small files and a 256-column sheet) loads in a few tens of milliseconds, so a second is ample; more would
 *  only hold memory, and a seek is the one jump that no amount of it covers. */
export const PREFETCH_AHEAD_S = 1;

/** Frames' worth of memory kept decoded. The reference's 3 s of history at ``MAX_FPS`` is 30 frames before the current one
 *  and the current one is 31, a second ahead is 10 more (41), and ``SPARE_SHEETS`` for loads that land late. A sheet is about
 *  1.6 MB of geometry (a 256 x 144 grid) and a picture of 1.2 MB (640 x 480 at the models' size) held twice, on the
 *  CPU and the GPU: 48 are some 200 MB, which a desktop with the card this is for holds, and a slider that goes beyond
 *  the reference's would not fit in memory anyway (``historyLimitS``). */
export const MAX_SHEETS = 48;

/** Frames of ``MAX_SHEETS`` that are not counted on by a window: a frame that arrives for a window already left behind
 *  (a seek) must not push out a frame that is drawn. */
export const SPARE_SHEETS = 4;

/** Frames being fetched at once. A frame is three files, so three frames are nine requests, over the browser's six
 *  connections to a host: the video's own range requests and the scene's files are not starved, and the next frames still come in faster than
 *  the video plays them. */
export const LOADS_AT_ONCE = 3;

/** How many of ``frames`` have ``t`` at or before ``limit``: the end of the run of them, the frames being in time order. */
function countUpTo<F extends { t: number }>(frames: readonly F[], limit: number): number {
  let lo = 0;
  let hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= limit) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The frame at video time ``t``: the last whose ``t`` is not after it. Null before the first. After the last it is the last. */
export function frameAt<F extends { t: number }>(frames: readonly F[], t: number): F | null {
  const n = countUpTo(frames, t + TIME_EPS_S);
  return n ? frames[n - 1] : null;
}

/**
 * The frames of the ``historyS`` seconds up to ``t``: ``t - historyS < frame.t <= t``, oldest first, the frame at ``t``
 * (``frameAt``) the last of them. So a history of 0 is none: the frame at ``t`` is drawn on its own account, and this adds
 * the ones before it.
 */
export function historyAt<F extends { t: number }>(frames: readonly F[], t: number, historyS: number): F[] {
  if (!(historyS > 0)) return [];
  return frames.slice(countUpTo(frames, t - historyS + TIME_EPS_S), countUpTo(frames, t + TIME_EPS_S));
}

/** The frames after ``t`` within ``aheadS`` of it, nearest first: ``t < frame.t <= t + aheadS``, which the video reaches next. */
export function prefetchAt<F extends { t: number }>(frames: readonly F[], t: number, aheadS: number): F[] {
  if (!(aheadS > 0)) return [];
  return frames.slice(countUpTo(frames, t + TIME_EPS_S), countUpTo(frames, t + aheadS + TIME_EPS_S));
}

/** The frames on show at ``t``: the one at ``t`` and, before it, those of the history. */
export interface Shown<F> {
  current: F | null;
  past: F[];
}

export function shownAt<F extends { t: number }>(frames: readonly F[], t: number, historyS: number): Shown<F> {
  const current = frameAt(frames, t);
  return { current, past: historyAt(frames, t, historyS).filter((frame) => frame !== current) };
}

/** What to have loaded for ``t``, in the order to load it: the frame at ``t``, then the history, the newest first (a
 *  seek shows the nearest past first), then the frames ahead, the next first. */
export function wantedAt<F extends { t: number }>(frames: readonly F[], t: number, historyS: number, aheadS: number = PREFETCH_AHEAD_S): F[] {
  const { current, past } = shownAt(frames, t, historyS);
  return [...(current ? [current] : []), ...past.reverse(), ...prefetchAt(frames, t, aheadS)];
}

/** The history the viewer offers: the track's own ``historyS``, and no more than fits in ``MAX_SHEETS`` with the frame
 *  at ``t``, the frames ahead and the spare. */
export function historyLimitS(fps: number, historyS: number): number {
  const room = (MAX_SHEETS - SPARE_SHEETS - 1) / fps - PREFETCH_AHEAD_S;
  return Math.max(0, Math.min(historyS, room));
}

/**
 * The camera at ``t``, as the track's frames put it: between the frame at ``t`` and the next, by time. Before the first
 * frame it is the first's, after the last the last's. Position and forward are ``splat/cameras.json``'s own words (see
 * ``scanPlacement``): the camera stands at ``c2w``'s translation and looks along its z column. ``output`` is written and returned.
 */
export function trackPoseAt(frames: readonly TrackFrame[], t: number, output: CameraPose): CameraPose {
  const n = countUpTo(frames, t + TIME_EPS_S);
  const a = frames[Math.max(0, n - 1)];
  const b = frames[Math.min(frames.length - 1, n)];
  const f = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
  for (let axis = 0; axis < 3; axis++) {
    output.position[axis] = a.c2w[axis][3] + (b.c2w[axis][3] - a.c2w[axis][3]) * f;
    output.forward[axis] = a.c2w[axis][2] + (b.c2w[axis][2] - a.c2w[axis][2]) * f;
  }
  const length = Math.hypot(output.forward[0], output.forward[1], output.forward[2]) || 1;
  for (let axis = 0; axis < 3; axis++) output.forward[axis] /= length;
  return output;
}

/** Where the camera stands while Live follows the track, when no stand was picked: behind the phone and above it, the
 * mesh view's own "Behind" (``meshStand.ts``), so that the view is of the world round the moment and not of the frame's own
 * close, flat picture. */
export const LIVE_STAND: Stand = 'behind';

/** The track's times and the place and forward of each frame, in the form ``smoothedHeading`` and ``smoothedPose`` take; kept for as long as the frames are. */
export interface TrackHeadings {
  times: number[];
  positions: Vec3[];
  forwards: Vec3[];
}

const headings = new WeakMap<readonly TrackFrame[], TrackHeadings>();

/** The headings the stands behind and above take from the track's frames (a frame's forward is its ``c2w``'s z column). */
export function trackHeadings(frames: readonly TrackFrame[]): TrackHeadings {
  let made = headings.get(frames);
  if (!made) {
    made = { times: frames.map((f) => f.t), positions: frames.map((f) => [f.c2w[0][3], f.c2w[1][3], f.c2w[2][3]] as Vec3), forwards: frames.map((f) => [f.c2w[0][2], f.c2w[1][2], f.c2w[2][2]] as Vec3) };
    headings.set(frames, made);
  }
  return made;
}

/** The URL of ``file`` in the folder ``framesUrl`` (``frames.json``'s URL) is in. */
export function siblingUrl(framesUrl: string, file: string): string {
  return framesUrl.slice(0, framesUrl.lastIndexOf('/') + 1) + encodeURIComponent(file);
}

const isMatrix = (m: unknown, rows: number, columns: number): boolean =>
  Array.isArray(m) && m.length === rows && m.every((row) => Array.isArray(row) && row.length === columns && row.every(Number.isFinite));

const isFile = (f: unknown, named: string): boolean => {
  const file = f as Record<string, unknown> | null;
  return !!file && typeof file[named] === 'string' && Number.isInteger(file.w) && Number.isInteger(file.h) && (file.w as number) > 0 && (file.h as number) > 0;
};

/**
 * ``frames.json`` as the viewer takes it: the stage, the rate and the history, and every frame with a finite time (later
 * than the one before), a 3x3 ``K``, a 4x4 ``c2w``, and the three files with sizes (the mask the depth's size). Throws
 * what is wrong with the first thing that is not; a track that is not drawn whole is not drawn.
 */
export function parseTrack(json: unknown): TrackIndex {
  const index = json as Partial<TrackIndex> | null;
  if (!index || index.stage !== 'track') throw new Error('The track\'s frames are not a "track" stage');
  if (!Number.isFinite(index.fps) || (index.fps as number) <= 0) throw new Error(`The track's rate is ${index.fps}`);
  if (!Number.isFinite(index.history_s) || (index.history_s as number) < 0) throw new Error(`The track's history is ${index.history_s}`);
  if (!Array.isArray(index.frames) || !index.frames.length) throw new Error('The track has no frames');
  let before = Number.NEGATIVE_INFINITY;
  const keys = new Set<string>();
  index.frames.forEach((frame, k) => {
    const at = `The track's frame ${k}`;
    if (!frame || typeof frame.key !== 'string' || keys.has(frame.key)) throw new Error(`${at} has no unique key`);
    keys.add(frame.key);
    if (!Number.isFinite(frame.t) || frame.t < before) throw new Error(`${at} is out of time order`);
    before = frame.t;
    if (!isMatrix(frame.K, 3, 3) || !isMatrix(frame.c2w, 4, 4)) throw new Error(`${at} has no finite K and c2w`);
    if (!isFile(frame.image, 'file') || !isFile(frame.depth, 'file') || !isFile(frame.mask, 'file')) throw new Error(`${at} lacks a file`);
    if (frame.mask.w !== frame.depth.w || frame.mask.h !== frame.depth.h) throw new Error(`${at} has a mask that is not its depth's size`);
  });
  return index as TrackIndex;
}

/**
 * A frame's object ids file (``"ids": {"file", "w", "h"}``, a byte a depth sample): null for a frame without one, which is every frame of an
 * older track, and for one that is not a plain file of the mask's size (``console.warn`` says so); the frame then moves nothing.
 */
export function idsOf(frame: TrackFrame): TrackFile | null {
  const ids = (frame as TrackFrame & { ids?: unknown }).ids;
  if (ids === undefined || ids === null) return null;
  if (isFile(ids, 'file') && (ids as TrackFile).w === frame.mask.w && (ids as TrackFile).h === frame.mask.h) return ids as TrackFile;
  console.warn(`The track's frame ${frame.key} has object ids that are not a file of its mask's size; it moves nothing.`);
  return null;
}

/**
 * The newest ``capacity`` values asked for, by key: a least-recently-used cache, in which ``get`` is a use. ``onEvict`` is
 * told of each value that goes out, so that what it holds (a bitmap, a texture) is freed; also of one replaced, and of every
 * value at ``clear``.
 */
export class SheetCache<V> {
  private readonly entries = new Map<string, V>(); // a Map keeps its insertion order: the oldest use first

  constructor(
    readonly capacity: number = MAX_SHEETS,
    private readonly onEvict: (key: string, value: V) => void = () => undefined,
  ) {
    if (!(capacity >= 1)) throw new RangeError(`A cache of ${capacity} sheets`);
  }

  get size(): number {
    return this.entries.size;
  }

  has(key: string): boolean {
    return this.entries.has(key);
  }

  /** The keys, the least recently used first. */
  keys(): string[] {
    return [...this.entries.keys()];
  }

  /** The value of ``key``, now the newest use of the cache. */
  get(key: string): V | undefined {
    const value = this.entries.get(key);
    if (value === undefined) return undefined;
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  /** ``key``'s value, with no use of it. */
  peek(key: string): V | undefined {
    return this.entries.get(key);
  }

  set(key: string, value: V): void {
    const old = this.entries.get(key);
    if (old !== undefined) {
      this.entries.delete(key);
      if (old !== value) this.onEvict(key, old);
    }
    this.entries.set(key, value);
    while (this.entries.size > this.capacity) {
      const [oldest] = this.entries.keys();
      const gone = this.entries.get(oldest) as V;
      this.entries.delete(oldest);
      this.onEvict(oldest, gone);
    }
  }

  clear(): void {
    const all = [...this.entries];
    this.entries.clear();
    for (const [key, value] of all) this.onEvict(key, value);
  }
}
