import type { TrackFrame } from '@daycube/api-client';
import type { Vec3 } from './meshFrames';

/**
 * Which photographs of a scan fill a view, whatever their time (docs/scan-replay.md, "From any time"): the place stands still, so what the photographs near the playing time leave open is
 * taken from the ones that looked there before or after. Pure: ``components/live/ReplayLayer.tsx`` draws them, and ``PaintedLayer.tsx`` chooses painted views by the same rule.
 */

/** A photograph as a camera: its place, its axes (right, down, forward; units), and fx, fy, cx, cy over the picture's size. */
export interface Shot {
  position: Vec3;
  right: Vec3;
  down: Vec3;
  forward: Vec3;
  lens: readonly [number, number, number, number];
}

export function shotOf({ K, c2w, image }: Pick<TrackFrame, 'K' | 'c2w' | 'image'>): Shot {
  const column = (k: number): Vec3 => [c2w[0][k], c2w[1][k], c2w[2][k]];
  return { position: column(3), right: column(0), down: column(1), forward: column(2), lens: [K[0][0] / image.w, K[1][1] / image.h, K[0][2] / image.w, K[1][2] / image.h] };
}

/** The view's camera: ``wide`` and ``high`` are the tangents of half its fields of view. */
export interface View {
  eye: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  wide: number;
  high: number;
}

/** The most photographs that fill a view: at the stand Phone of two real walks, four fill what all of them could to within two hundredths of the picture (docs/scan-replay.md). */
export const FILLS = 6;

/** The view is asked about at these many rays across and down it, and at these distances along each, metres: a room's near and far wall, a street's, and what is far. Chosen, not measured. */
const RAYS = [9, 7] as const;
const ALONG_M = [1.5, 4, 12, 50] as const;
export const POINTS = RAYS[0] * RAYS[1] * ALONG_M.length;

/** Of the photographs of a long track, this many are looked at, evenly spread: 0.2 s apart on a walk of 24 s. The choice then takes about a millisecond. */
const LOOKED_AT = 120;

/** What a photograph is worth at a place that it sees at all, and how that rises to 1 with how alike its look is: the angle, in radians, over which it falls to 1/e of the way. */
const SEEN = 0.25;
const ALIKE = Math.PI / 9;

/** A photograph that adds less than this share of the view is not drawn, and one drawn now counts this much more: the choice does not flicker between two alike. Chosen, not measured. */
const LEAST = 0.01;
const KEPT = 1.2;

const at = (a: Vec3, axes: readonly (readonly [Vec3, number])[]): Vec3 => [0, 1, 2].map((k) => axes.reduce((sum, [axis, by]) => sum + axis[k] * by, a[k])) as unknown as Vec3;

/** Places along the view's rays. */
export function placesIn({ eye, right, up, forward, wide, high }: View): Vec3[] {
  const [across, down] = RAYS;
  return ALONG_M.flatMap((z) =>
    Array.from({ length: across * down }, (_, k) => {
      const [u, v] = [(((k % across) + 0.5) / across) * 2 - 1, ((Math.floor(k / across) + 0.5) / down) * 2 - 1];
      return at(eye, [[forward, z], [right, u * wide * z], [up, v * high * z]]);
    }),
  );
}

/** What ``shot`` is worth to a camera at ``eye`` at ``place``: 0 out of its picture, else ``SEEN`` to 1, the more the more its look at the place is that camera's own. */
export function worth({ position, right, down, forward, lens }: Shot, eye: Vec3, place: Vec3): number {
  const [x, y, z] = [place[0] - position[0], place[1] - position[1], place[2] - position[2]];
  const deep = x * forward[0] + y * forward[1] + z * forward[2];
  if (deep < 0.1) return 0;
  const u = lens[2] + (lens[0] * (x * right[0] + y * right[1] + z * right[2])) / deep;
  const v = lens[3] + (lens[1] * (x * down[0] + y * down[1] + z * down[2])) / deep;
  if (u < 0 || u > 1 || v < 0 || v > 1) return 0;
  const [ex, ey, ez] = [place[0] - eye[0], place[1] - eye[1], place[2] - eye[2]];
  const [own, its] = [Math.sqrt(ex * ex + ey * ey + ez * ez), Math.sqrt(x * x + y * y + z * z)];
  const angle = Math.acos(Math.min(1, (x * ex + y * ey + z * ez) / (own * its)));
  return SEEN + (1 - SEEN) * Math.exp(-((angle / ALIKE) ** 2)) * Math.min(1, own / its); // from farther off it has fewer pixels of it
}

/**
 * The photographs (indices into ``shots``, at most ``FILLS``) that fill ``view`` best where the ones of ``covered`` do not look, the most useful first: each adds the most to what is seen, and to how
 * well. ``kept`` are the ones drawn now.
 */
export function fillersOf(shots: readonly Shot[], view: View, covered: readonly number[], kept: readonly number[]): number[] {
  const places = placesIn(view);
  const best = new Float32Array(POINTS);
  for (const k of covered) places.forEach((place, p) => { if (worth(shots[k], view.eye, place) > 0) best[p] = 1; });
  const step = Math.ceil(shots.length / LOOKED_AT);
  const open = new Set([...shots.keys()].filter((k) => k % step === 0));
  for (const k of kept) if (k < shots.length) open.add(k);
  for (const k of covered) open.delete(k);
  const worths = new Map([...open].map((k) => [k, Float32Array.from(places, (place) => worth(shots[k], view.eye, place))]));
  const picks: number[] = [];
  while (picks.length < FILLS) {
    let [pick, most] = [-1, LEAST * POINTS];
    for (const [k, worths_] of worths) {
      let gain = 0;
      for (let p = 0; p < POINTS; p++) if (worths_[p] > best[p]) gain += worths_[p] - best[p];
      if (kept.includes(k)) gain *= KEPT;
      if (gain > most) [pick, most] = [k, gain];
    }
    if (pick < 0) break;
    picks.push(pick);
    const its = worths.get(pick)!;
    worths.delete(pick);
    for (let p = 0; p < POINTS; p++) best[p] = Math.max(best[p], its[p]);
  }
  return picks;
}
