import type { PaintedPages, SceneReplay, TrackFrame } from '@daycube/api-client';
import { TIME_EPS_S } from './trackPlayer';

/**
 * The replay of a scan's track (docs/scan-replay.md): the photographs near the playing time, drawn from a camera on or beside the phone's path.
 * Pure: what ``scene.json``'s ``replay`` says, which photographs a time takes, and how much of the replay a place beside the path shows.
 * ``components/live/ReplayLayer.tsx`` draws.
 */

/** The flags of a sample (the page's blue channel), as the server writes them. */
export const FLAGS = { measured: 1, confirmed: 2, mover: 4, behind: 8 } as const;

/** Photographs on each side of the time: the nearest there, and two more that fill its holes (three as in an earlier experiment). At 10 a second none is more than 0.3 s away. */
export const RANKS = 3;

/** No photograph farther than this from the time is drawn, seconds: ``RANKS`` frames of a 10 fps track and a little. A track of 2 a second (a scan made on a processor) has its nearest
 *  frames within it and no more; a gap in a track shows today's view. The present stays the present: docs/live.md, "The replay". */
export const NEAR_S = 0.35;

/** Photographs kept in memory for the time: ``2 * RANKS`` that it draws and the next 0.4 s (ten as in that experiment). */
export const MAX_PHOTOS = 10;

/** One photograph of a draw: the track's frame, its side of the time (0 at or before it, 1 after it) and its rank there (0 the nearest; -1: only what moves is taken from it). ``still``: only what does not move is taken from it. */
export interface Source {
  frame: number;
  side: 0 | 1;
  rank: number;
  still: boolean;
}

export interface ReplayPlan {
  sources: Source[];
  /** 0 at the photograph before the time, 1 at the one after it. */
  phase: number;
  /** The photograph nearest in time: the only one that may show what moves. */
  nearest: number;
}

const isCount = (n: unknown): n is number => Number.isInteger(n) && (n as number) > 0;

/** Whether ``scene.json``'s ``replay`` lists one: it is not there for a scan without, and ``failed`` for one that could not be made, which the server has said. */
export const isListed = (entry: unknown): entry is object => typeof entry === 'object' && entry !== null && !('failed' in entry);

/** ``scene.json``'s ``replay`` as the viewer takes it, for a track of ``count`` frames; null (said in the console) for one it cannot draw: Live is then what it is without. */
export function parseReplay(entry: unknown, count: number): SceneReplay | null {
  if (!isListed(entry)) return null;
  const r = entry as Partial<SceneReplay>;
  const whole =
    !!r && r.version === 1 && [r.width, r.height, r.columns, r.rows, r.frames].every(isCount) && r.frames === count && Array.isArray(r.pages) &&
    r.pages.length === Math.ceil(count / ((r.columns as number) * (r.rows as number))) && r.pages.every((page) => /^replay\/[0-9a-f]{32}\/grid\d{3}\.png$/.test(page)) &&
    /^replay\/[0-9a-f]{32}\/matte$/.test(r.mattes ?? '');
  if (whole) return r as SceneReplay;
  console.warn("The scan's replay is not one this viewer draws, or not of its track:", r?.version, r?.frames, count);
  return null;
}

/** Where the files of painted views are: folders of their own beside the replay's pages. */
const PAINTED = 'replay/painted/(?:[\\w-]+/)*';

/** The replay's ``painted`` as the viewer takes it; null for none, and (said in the console) for one it cannot draw. */
export function parsePainted(entry: unknown): PaintedPages | null {
  if (!entry || typeof entry !== 'object') return null;
  const p = entry as Partial<PaintedPages>;
  const whole =
    p.version === 1 && [p.width, p.height, p.columns, p.rows, p.frames].every(isCount) && typeof p.model === 'string' && Array.isArray(p.pages) &&
    p.pages.length === Math.ceil((p.frames as number) / ((p.columns as number) * (p.rows as number))) && p.pages.every((page) => new RegExp(`^${PAINTED}[\\w-]+\\.png$`).test(page)) &&
    new RegExp(`^${PAINTED}views\\.json$`).test(p.views ?? '') && (p.mattes === undefined || new RegExp(`^${PAINTED}[\\w-]+$`).test(p.mattes));
  if (whole) return p as PaintedPages;
  console.warn("The scan's painted views are not ones this viewer draws:", p.version, p.frames);
  return null;
}

/** Whether ``view``, of a painted entry's own list, says where it was painted from and has a picture beside the list. */
export function isPaintedView(view: TrackFrame | undefined): boolean {
  const matrix = (m: unknown, rows: number, columns: number): boolean => Array.isArray(m) && m.length === rows && m.every((row) => Array.isArray(row) && row.length === columns && row.every(Number.isFinite));
  return !!view && typeof view.key === 'string' && matrix(view.K, 3, 3) && matrix(view.c2w, 4, 4) && isCount(view.image?.w) && isCount(view.image?.h) && /^[\w-]+\.\w+$/.test(view.image.file ?? '');
}

/** The page of frame ``k`` and the first texel there of its two tiles, ``width`` wide each: the still world, and to the right of it the pieces. */
export function tileOf(index: Pick<SceneReplay, 'columns' | 'rows' | 'width' | 'height'>, k: number): { page: number; x: number; y: number } {
  const perPage = index.columns * index.rows;
  const at = k % perPage;
  return { page: Math.floor(k / perPage), x: (at % index.columns) * 2 * index.width, y: Math.floor(at / index.columns) * index.height };
}

/** The file of photograph ``k``'s matte. */
export const matteOf = (index: Pick<SceneReplay, 'mattes'>, k: number): string => `${index.mattes}/${String(k).padStart(6, '0')}.png`;

/** The photographs that ``t`` takes of ``frames`` (in time order), or null where none is near enough. ``leaveMovers``: what moves is drawn by figures, so no photograph shows it. */
export function planAt(frames: readonly Pick<TrackFrame, 't'>[], t: number, leaveMovers = false): ReplayPlan | null {
  let before = -1; // the last frame at or before t
  for (let lo = 0, hi = frames.length - 1; lo <= hi; ) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t + TIME_EPS_S) [before, lo] = [mid, mid + 1];
    else hi = mid - 1;
  }
  const near = (k: number): boolean => k >= 0 && k < frames.length && Math.abs(frames[k].t - t) <= NEAR_S;
  const after = before + 1;
  if (!near(before) && !near(after)) return null;
  const phase = !near(before) ? 1 : !near(after) ? 0 : Math.min(1, Math.max(0, (t - frames[before].t) / (frames[after].t - frames[before].t)));
  const nearest = phase <= 0.5 ? before : after;
  const sources: Source[] = [];
  for (const side of [0, 1] as const) {
    for (let rank = 0; rank < RANKS; rank++) {
      const frame = side ? after + rank : before - rank;
      if (near(frame)) sources.push({ frame, side, rank, still: leaveMovers || frame !== nearest });
    }
  }
  return { sources, phase, nearest };
}

/** ``plan`` for a camera that is not beside the phone: of the photographs near the time only what moves is taken, from the nearest (in no slot of the still world's: rank -1). */
export function piecesAlone(plan: ReplayPlan): ReplayPlan {
  const moves = plan.sources.filter((s) => !s.still);
  return { ...plan, phase: 0, sources: moves.map((s) => ({ ...s, rank: -1 })) };
}

/** The photographs to have loaded at ``t``: the nearest first, the rest of the draw, then the next ones up to ``MAX_PHOTOS``. */
export function wantedPhotos<F extends Pick<TrackFrame, 't'>>(frames: readonly F[], plan: ReplayPlan): F[] {
  const order = [plan.nearest, ...plan.sources.map((s) => s.frame).sort((a, b) => Math.abs(a - plan.nearest) - Math.abs(b - plan.nearest))];
  for (let k = Math.max(...order) + 1; k < frames.length && new Set(order).size < MAX_PHOTOS; k++) order.push(k);
  return [...new Set(order)].map((k) => frames[k]);
}

/** How far from the phone's place at the time the camera may stand, metres, with the replay shown over a mesh or points: the farthest place measured (docs/scan-replay.md), the stand "Above" of a
 *  scan 32 m long or longer, 8 m over the phone. There and at every nearer one (0.1 to 2 m beside, over and behind the path, and the stands) it was better than the track's sheet over the mesh. */
export const REACH_M = 8.1;
/** The same over a trained splat: the farthest from the path that people were scored there. Farther off, and at the stands Behind and Above, Live is the present's splats (``PresentLayer``). */
export const SPLAT_REACH_M = 2;

/** Over a trained splat the still place is the photographs' to ``STILL_FULL_M`` from the phone's place, and the splat's from ``STILL_GONE_M`` on. On the phone's path the two are as good as each other
 *  (six real pictures), and the photographs are taken; beside it the splat is better (the simulated walk). Whole at the stand "Phone" (0.5 m behind) and gone at 1 m: chosen between the two, not measured. */
export const STILL_FULL_M = 0.6;
export const STILL_GONE_M = 1.0;

/** Whether the replay is shown to a camera ``away`` metres from the phone's place at the time. It is there whole or not at all: faded over the track's sheet, a person would be seen twice. */
export const isShownAt = (away: number, splat: boolean): boolean => away <= (splat ? SPLAT_REACH_M : REACH_M);

/** The share of the still place that is the photographs', 0 to 1: all of it but over a trained splat. */
export function stillAt(away: number, splat: boolean): number {
  if (!splat) return 1;
  const f = Math.min(1, Math.max(0, (STILL_GONE_M - away) / (STILL_GONE_M - STILL_FULL_M)));
  return f * f * (3 - 2 * f);
}
