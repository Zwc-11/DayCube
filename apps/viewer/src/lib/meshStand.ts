import type { Vec3 } from './meshFrames';

/**
 * Where the mesh view's camera stands while it follows the phone: on the phone, as the video was
 * taken; behind it, a little above; or high above it, looking down ahead of it. How far back and
 * how high comes from the size of the scan (``standUnit``), not from metres fixed in advance. ``phone`` is
 * for a scan with a replay (docs/scan-replay.md): half a metre behind the phone, on its path without its shake.
 */
export type Stand = 'phone' | 'camera' | 'behind' | 'above';

/** The stands of every scan. */
export const STANDS: readonly Stand[] = ['camera', 'behind', 'above'];

/** Whether ``stand`` is on the phone or as good as: the phone's marker and its path would be in the lens, and are not drawn. */
export const onPhone = (stand: Stand): boolean => stand === 'camera' || stand === 'phone';

/** A mesh's bounding box, in the world's metres. */
export interface Bounds {
  min: readonly number[];
  max: readonly number[];
}

/** The scan's longest side is this many units: a 4 m room is half a unit and a 40 m street five. */
const SIDE_PER_UNIT_M = 8;
/** Bounds on the unit: a room must not put the camera in a wall for want of room, and a street not
 * put it so far off that the phone is a speck. */
const UNIT_MIN_M = 0.6;
const UNIT_MAX_M = 4;
/** The longest side assumed for a mesh whose bounds are not known: one unit of 1 m. */
const UNKNOWN_SIDE_M = 8;

/** The camera's distance from the phone and its look-at point, in units, along the phone's heading
 * (``back`` behind it, ``ahead`` in front of it) and over it (``rise``, the look-at stays at the
 * phone's height). The view from above stands a little back so that it is never straight down, where
 * "up" in the picture would be undefined. */
const OFFSETS = {
  behind: { back: 1.5, rise: 0.75, ahead: 2 },
  above: { back: 0.2, rise: 2, ahead: 0.8 },
} as const;

/** Metres ahead of the phone that the camera on the phone looks at (the orbit controls' pivot). */
const LOOK_AHEAD_M = 3;

/** How far behind the phone the stand ``phone`` is, metres: of the 13 places measured in the simulated walk (on the path to 2 m off it) the replay
 *  scored best here (LPIPS 0.184, 0.202 on the path itself: docs/scan-replay.md), and the picture's own edge is just out of view. */
export const PHONE_BACK_M = 0.5;

/** Seconds of the path's smoothing at the stand ``phone`` (a Gaussian's deviation): enough for a hand's shake and a step's bounce, short of a turn. Chosen on a real walk, not measured. */
const PATH_SMOOTH_S = 0.4;

/**
 * The view's vertical field at ``stand``, degrees: ``usual``, the view's own, but at the stand ``phone`` no wider than the photograph's (``K`` at ``image``'s size). The view's own is the long side
 * of the video used up and down: of a video held level it showed a fifth more than any photograph has, over and under it, and where the phone stands still nothing ever fills that.
 */
export function standLens(stand: Stand, usual: number, photo: { K: readonly (readonly number[])[]; image: { h: number } } | null): number {
  if (stand !== 'phone' || !photo) return usual;
  return Math.min(usual, (2 * Math.atan(photo.image.h / 2 / photo.K[1][1]) * 180) / Math.PI);
}

/** A direction along the ground: a unit vector (x, z). */
export type Heading = readonly [number, number];

/** The heading to stand behind before any is known: along -z. */
export const FIRST_HEADING: Heading = [0, -1];

/** A phone looking within 6 degrees of straight up or down has no heading to stand behind; nor has
 * a mean of headings so far apart that they cancel to a vector this short. */
const MIN_HEADING_RUN = 0.1;

/**
 * Seconds either side of the video's time over which the stands average the phone's heading. A
 * design choice, not a measurement: the shake of a hand and the bounce of a step are faster than
 * about 1 Hz, and the turns of a walk are slower, so a window of 1 s each way spans two or more cycles
 * of what is to go and follows what is to stay.
 */
const HEADING_SMOOTH_S = 1;

/**
 * The scale of the stands in metres: the scan's longest side over ``SIDE_PER_UNIT_M``, kept between
 * ``UNIT_MIN_M`` and ``UNIT_MAX_M``. For a 4 m scan it is 0.6 m (behind: 0.9 m back and 0.45 m up;
 * above: 1.2 m up, so the camera stays inside the room or just over its ceiling); for a 40 m scan 4 m
 * (behind: 6 m back and 3 m up; above: 8 m up).
 */
export function standUnit(bounds: Bounds | null): number {
  const longest = bounds ? Math.max(...bounds.max.map((top, k) => top - bounds.min[k])) : UNKNOWN_SIDE_M;
  return Math.min(Math.max(longest / SIDE_PER_UNIT_M, UNIT_MIN_M), UNIT_MAX_M);
}

/** The unit vector of ``forward`` flattened level, or null when it points too near straight up or down. */
function levelHeading(forward: readonly number[]): Heading | null {
  const run = Math.hypot(forward[0], forward[2]);
  return run > MIN_HEADING_RUN ? [forward[0] / run, forward[2] / run] : null;
}

/**
 * The heading the stands behind and above take at ``at`` seconds: the mean of the phone's level
 * forward (``forwards[k]`` at ``times[k]``, ascending) over the samples within ``HEADING_SMOOTH_S`` of
 * ``at``, made unit. ``at`` is held to the path's own span, so there are always samples. When the
 * mean is shorter than ``MIN_HEADING_RUN`` (no sample has a heading, or they cancel) it is ``last``,
 * the heading last taken.
 */
export function smoothedHeading(times: readonly number[], forwards: readonly (readonly number[])[], at: number, last: Heading): Heading {
  if (!times.length) return last;
  const centre = Math.min(Math.max(at, times[0]), times[times.length - 1]);
  let [first, end] = [0, times.length];
  while (first < end) {
    const middle = (first + end) >> 1;
    if (times[middle] < centre - HEADING_SMOOTH_S) first = middle + 1;
    else end = middle;
  }
  let [x, z, n] = [0, 0, 0];
  for (let k = first; k < times.length && times[k] <= centre + HEADING_SMOOTH_S; k++) {
    const level = levelHeading(forwards[k]);
    if (!level) continue;
    x += level[0];
    z += level[1];
    n++;
  }
  const length = Math.hypot(x, z);
  return n && length / n >= MIN_HEADING_RUN ? [x / length, z / length] : last;
}

/** A path walked: where it was (``positions``) and looked (``forwards``, unit) at ``times``, ascending. */
export interface Path {
  times: readonly number[];
  positions: readonly (readonly number[])[];
  forwards: readonly (readonly number[])[];
}

/** Where ``path`` was and looked at ``at`` seconds, without its shake: the mean of its samples weighted by a Gaussian of ``PATH_SMOOTH_S``, ``at`` held to its span. */
export function smoothedPose(path: Path, at: number): { position: Vec3; forward: Vec3 } {
  const { times } = path;
  const centre = Math.min(Math.max(at, times[0]), times[times.length - 1]);
  const weights = times.map((t) => Math.exp(-0.5 * ((t - centre) / PATH_SMOOTH_S) ** 2));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const mean = (samples: Path['positions'], axis: number): number => samples.reduce((sum, sample, k) => sum + weights[k] * sample[axis], 0) / total;
  const forward = [0, 1, 2].map((axis) => mean(path.forwards, axis));
  const length = Math.hypot(...forward) || 1;
  return {
    position: [mean(path.positions, 0), mean(path.positions, 1), mean(path.positions, 2)],
    forward: [forward[0] / length, forward[1] / length, forward[2] / length],
  };
}

/**
 * The camera's position and the point it looks at for a phone at ``position`` looking along
 * ``forward`` (unit): on the phone, 3 m ahead; ``PHONE_BACK_M`` behind it, looking as it looks (``phone``, given ``smoothedPose``); or, behind and above, a position off the phone by the
 * stand's offsets along ``heading`` (``smoothedHeading``) and the point ahead of it. The position
 * is the phone's own, not smoothed, so that what marks the phone is where it was.
 */
export function standView(stand: Stand, position: Vec3, forward: Vec3, heading: Heading, bounds: Bounds | null): { position: Vec3; target: Vec3 } {
  if (stand === 'camera') {
    return {
      position: [position[0], position[1], position[2]],
      target: [position[0] + LOOK_AHEAD_M * forward[0], position[1] + LOOK_AHEAD_M * forward[1], position[2] + LOOK_AHEAD_M * forward[2]],
    };
  }
  const [hx, hz] = heading;
  if (stand === 'phone') {
    const back = [position[0] - hx * PHONE_BACK_M, position[1], position[2] - hz * PHONE_BACK_M] as const;
    return { position: back, target: [back[0] + LOOK_AHEAD_M * forward[0], back[1] + LOOK_AHEAD_M * forward[1], back[2] + LOOK_AHEAD_M * forward[2]] };
  }
  const unit = standUnit(bounds);
  const { back, rise, ahead } = OFFSETS[stand];
  return {
    position: [position[0] - hx * back * unit, position[1] + rise * unit, position[2] - hz * back * unit],
    target: [position[0] + hx * ahead * unit, position[1], position[2] + hz * ahead * unit],
  };
}
