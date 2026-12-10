import type { ObjectTracks, Vec3 } from './objectTracks';
import { PREFETCH_AHEAD_S, TIME_EPS_S, frameAt, historyAt, prefetchAt } from './trackPlayer';

/**
 * The lifetime of what Live draws of the present (docs/live.md, "Present splats"): which track frame is alive at the video's time, and how
 * far a thing followed in that frame has moved since it was taken. Pure: ``components/live/PresentLayer.tsx`` draws.
 *
 * The rule (request 78): at video time ``t`` the replay draws the place, and what moves where it is at ``t``; nothing from another time. A
 * frame lives around its own time, the nearest frame being the one alive, and never longer than ``MAX_HOLD`` frame intervals, so a gap in the
 * track shows the place, not a person held from before it.
 */

/** The history Live shows until the person picks one: none. The owner's rule (request 78): while a day plays, nothing from an earlier time is
 *  drawn, no earlier frame, no trail. The slider still offers up to the track's own ``history_s``. */
export const DEFAULT_HISTORY_S = 0;

/** The farthest a frame is alive from its own time, in frame intervals (``1 / fps``), on either side. One: a single frame missing from the
 *  track (one interval without a frame) is covered by its two neighbours, each up to the midpoint, and a longer gap shows the place alone. At
 *  the server's ``LIVE_FPS`` (10) that is 0.1 s, in which a walker at 1.4 m/s goes 14 cm; at ``LIVE_FPS_CPU`` (2) it is 0.5 s. */
export const MAX_HOLD = 1;

/** ``MAX_HOLD`` in seconds, for a track of ``fps`` frames a second. */
export function holdS(fps: number): number {
  return fps > 0 ? MAX_HOLD / fps : 0;
}

/** How much longer than its hold a frame stays on show while the frame alive after it is not built yet (or could not be), seconds. A frame is
 *  built in about 31 ms on the slowest machine measured (docs/live.md); half a second is many such builds queued behind the frames fetched
 *  ahead, so the place does not blink between two frames while the video plays, and short enough that a frame which cannot be had leaves the
 *  screen to the place within a glance. */
export const LATE_HOLD_S = 0.5;

/** The farthest a frame on show is from the video's time, seconds: its hold, and ``LATE_HOLD_S`` while the next one is built. */
export function shownLimitS(fps: number): number {
  return holdS(fps) + LATE_HOLD_S;
}

/**
 * The frame on show at ``t`` as the current one, given ``newest``, the newest frame alive (``aliveAt``), and ``last``, the one on show before:
 * ``newest`` once it is built; until then ``last``, while it is built and within ``shownLimitS`` of ``t``; else none. Outside the track
 * (no frame alive) there is none: a frame is held only to bridge the build of the next, never past the track.
 */
export function heldFrame<F extends { key: string; t: number }>(newest: F | null, last: F | null, built: (key: string) => boolean, t: number, fps: number): F | null {
  if (!newest) return null;
  if (built(newest.key)) return newest;
  return last && built(last.key) && Math.abs(t - last.t) <= shownLimitS(fps) + TIME_EPS_S ? last : null;
}

/** How many of ``frames`` have ``t`` at or before ``limit`` (they are in time order). */
function countUpTo(frames: readonly { t: number }[], limit: number): number {
  let [lo, hi] = [0, frames.length];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= limit) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The frame nearest to ``t``, the later of two from their midpoint on; null when even it is more than ``holdS(fps)`` from ``t``. */
export function nearestAt<F extends { t: number }>(frames: readonly F[], t: number, fps: number): F | null {
  const n = countUpTo(frames, t);
  const [before, after] = [frames[n - 1], frames[n]];
  const nearest = !before ? after : !after ? before : t - before.t < after.t - t - TIME_EPS_S ? before : after;
  return nearest && Math.abs(t - nearest.t) <= holdS(fps) + TIME_EPS_S ? nearest : null;
}

/**
 * The frames alive at ``t``, oldest first; the last is the current one. With no history, the nearest frame (``nearestAt``) alone, or none.
 * With a history ``historyS`` > 0, as Live drew before: the frames of ``(t - historyS, t]`` (``historyAt``), and the frame at ``t`` (the last
 * not after it) while it is within the hold, so that a history shorter than a frame interval still shows the frame of the time.
 */
export function aliveAt<F extends { t: number }>(frames: readonly F[], t: number, fps: number, historyS: number): F[] {
  if (!(historyS > 0)) {
    const nearest = nearestAt(frames, t, fps);
    return nearest ? [nearest] : [];
  }
  const alive = historyAt(frames, t, historyS);
  const current = frameAt(frames, t);
  if (current && !alive.includes(current) && t - current.t <= holdS(fps) + TIME_EPS_S) alive.push(current);
  return alive;
}

/** What to have built for ``t``, most needed first: the alive frames, newest first, then those the video reaches next. */
export function presentWanted<F extends { t: number }>(frames: readonly F[], t: number, fps: number, historyS: number, aheadS: number = PREFETCH_AHEAD_S): F[] {
  const wanted = aliveAt(frames, t, fps, historyS).reverse();
  for (const frame of prefetchAt(frames, t, aheadS)) if (!wanted.includes(frame)) wanted.push(frame);
  return wanted;
}

const ZERO: Vec3 = [0, 0, 0];

/**
 * An object's velocity at the track frame of time ``frameT``, metres a second in the world: the central difference of its samples' places
 * around the sample at that time (one-sided at its first and last sample). Zero where it has no sample at that time, a single sample, or a
 * sample there whose ``speed`` is 0 (the tracker says it stands).
 */
export function velocityAt(samples: readonly { t: number; foot: readonly number[]; speed: number }[], frameT: number): Vec3 {
  const k = samples.findIndex((sample) => Math.abs(sample.t - frameT) <= TIME_EPS_S);
  if (k < 0 || samples[k].speed === 0) return ZERO;
  const [a, b] = [samples[Math.max(0, k - 1)], samples[Math.min(samples.length - 1, k + 1)]];
  const dt = b.t - a.t;
  if (!(dt > 0)) return ZERO;
  return [0, 1, 2].map((axis) => (b.foot[axis] - a.foot[axis]) / dt) as Vec3;
}

/** How far a thing moving at ``velocity`` has gone from where the frame of time ``frameT`` saw it, at ``t``: never for longer than a frame is on
 *  show (``shownLimitS``). */
export function offsetAt(velocity: Vec3, frameT: number, t: number, fps: number): Vec3 {
  const limit = shownLimitS(fps);
  const dt = Math.min(limit, Math.max(-limit, t - frameT));
  return [velocity[0] * dt, velocity[1] * dt, velocity[2] * dt];
}

/** The offsets at ``t`` of the objects ``ids`` seen in the frame of time ``frameT``, by id: zero for an id the object tracks do not have. */
export function offsetsAt(tracks: ObjectTracks | null, ids: readonly number[], frameT: number, t: number, fps: number): Map<number, Vec3> {
  const out = new Map<number, Vec3>();
  for (const id of ids) {
    const object = tracks?.objects.find((candidate) => candidate.id === id);
    out.set(id, object ? offsetAt(velocityAt(object.samples, frameT), frameT, t, fps) : ZERO);
  }
  return out;
}
