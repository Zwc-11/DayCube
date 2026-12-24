import type { Vec3 } from './meshFrames';

/**
 * Walking in a scan (docs/scan-replay.md, "Walk"): how fast, how high the eye is, and what a step comes to where something stands in the way. Pure: ``components/live/WalkLayer.tsx``
 * reads the keys, the mouse and the finger, and moves the view's camera.
 */

/** Metres a second: a comfortable walk (means of 1.27 to 1.46 m/s by age and sex, 230 adults; Bohannon, Age and Ageing 26:15, 1997, doi:10.1093/ageing/26.1.15). */
export const WALK_MPS = 1.4;
/** With Shift: as fast as people walk (the same study's largest mean, men in their twenties: 2.53 m/s). */
export const FAST_MPS = 2.5;
/** Seconds in which the walker comes to two thirds of a new speed: no jerk at a key, and no gliding after it. Chosen, not measured. */
const START_S = 0.1;
/** The longest time a step is made of, seconds: a view that stood still for longer (a tab in the background) does not jump on. */
const LONGEST_S = 0.25;

/** Up and down stops short of the pole, where left and right have no meaning, radians. */
const STEEPEST = (85 * Math.PI) / 180;

/** The phone's height over the ground where the scan has no ground, metres: the middle of ten walks (1.1 to 1.7). */
const PHONE_UP_M = 1.3;
/** The phone's path rises and falls by up to this much round its middle height on level ground, metres: a hand and a step (0.07 to 0.27 on nine walks). More than that is the ground's. */
const HAND_M = 0.25;
/** The ground beside the path is as high as at the path's places nearest to it: those farther by this, metres, count for little. Chosen, not measured. */
const BESIDE_M = 1;

/** Where a walker stands and looks: ``yaw`` 0 is along -z and grows to the left, ``pitch`` is up. */
export interface Walker {
  x: number;
  z: number;
  yaw: number;
  pitch: number;
  /** Metres a second over the ground, in the world. */
  vx: number;
  vz: number;
}

/** What the person asks for: ahead and to the right, each -1 to 1, and whether fast. */
export interface Wish {
  ahead: number;
  right: number;
  fast: boolean;
}

export const forwardOf = ({ yaw, pitch }: Pick<Walker, 'yaw' | 'pitch'>): Vec3 => [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];

/** A walker at ``place`` looking along ``forward`` (unit). */
export const walkerAt = (place: readonly number[], forward: readonly number[]): Walker => ({
  x: place[0], z: place[2], yaw: Math.atan2(-forward[0], -forward[2]), pitch: Math.asin(Math.max(-1, Math.min(1, forward[1]))), vx: 0, vz: 0,
});

/** ``walker`` with its look turned by ``left`` and ``up``, radians. */
export const turned = (walker: Walker, left: number, up: number): Walker => ({
  ...walker, yaw: walker.yaw + left, pitch: Math.max(-STEEPEST, Math.min(STEEPEST, walker.pitch + up)),
});

/** What stands in a walker's way, and how much of the pace is left at a place on the way there (0 to 1). */
export interface Ground {
  blocked: (x: number, z: number) => boolean;
  pace: (from: readonly [number, number], to: readonly [number, number]) => number;
}

/** The longest piece of a step that is looked at at once, metres: under a wall's cell (``lib/solid.ts``), so that none is stepped over. */
const PIECE_M = 0.05;

/** ``walker`` after ``seconds`` of ``wish``. At something solid it stops, or goes on along it where that is free. */
export function stepped(walker: Walker, wish: Wish, seconds: number, ground: Ground): Walker {
  const s = Math.min(Math.max(seconds, 0), LONGEST_S);
  const length = Math.max(1, Math.hypot(wish.ahead, wish.right)); // two keys are no faster than one; a stick half way is half as fast
  const speed = (wish.fast ? FAST_MPS : WALK_MPS) / length;
  const [sin, cos] = [Math.sin(walker.yaw), Math.cos(walker.yaw)];
  const want = [(-sin * wish.ahead + cos * wish.right) * speed, (-cos * wish.ahead - sin * wish.right) * speed];
  const soon = 1 - Math.exp(-s / START_S);
  let [vx, vz] = [walker.vx + (want[0] - walker.vx) * soon, walker.vz + (want[1] - walker.vz) * soon];
  let { x, z } = walker;
  const share = ground.pace([x, z], [x + vx * s, z + vz * s]);
  const pieces = Math.max(1, Math.ceil((Math.hypot(vx, vz) * share * s) / PIECE_M));
  for (let k = 0; k < pieces; k++) {
    const [dx, dz] = [(vx * share * s) / pieces, (vz * share * s) / pieces];
    if (!ground.blocked(x + dx, z + dz)) [x, z] = [x + dx, z + dz];
    else if (!ground.blocked(x + dx, z)) [x, vz] = [x + dx, 0];
    else if (!ground.blocked(x, z + dz)) [z, vx] = [z + dz, 0];
    else {
      [vx, vz] = [0, 0];
      break;
    }
  }
  return { ...walker, x, z, vx, vz };
}

/** How high the eye is over each place, and how high over the ground. */
export interface Eye {
  at: (x: number, z: number) => number;
  /** Metres over the ground, the phone's own. */
  up: number;
}

/** The eye of a walker in a scan whose phone went along ``path`` and whose ground is at ``ground`` (null where the scan has none): as high over it as the phone was held, in the median. The scan's
 *  ground is one level plane; where the path rises or falls by more than a hand does, the ground does too, there and beside it. */
export function eyeOver(path: readonly (readonly number[])[], ground: number | null): Eye {
  const heights = path.map((p) => p[1]).sort((a, b) => a - b);
  const middle = heights[heights.length >> 1] ?? PHONE_UP_M;
  const at = (x: number, z: number): number => {
    const away = path.map((p) => (p[0] - x) ** 2 + (p[2] - z) ** 2);
    const nearest = Math.min(...away);
    let [sum, total] = [0, 0];
    path.forEach((p, k) => {
      const w = Math.exp((nearest - away[k]) / (2 * BESIDE_M ** 2));
      sum += w * p[1];
      total += w;
    });
    const off = total ? sum / total - middle : 0;
    return middle + Math.sign(off) * Math.max(0, Math.abs(off) - HAND_M);
  };
  return { at, up: ground === null ? PHONE_UP_M : Math.max(0, middle - ground) };
}
