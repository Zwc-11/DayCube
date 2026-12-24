import type { Shot } from './fillers';

/**
 * How far the picture holds for somebody who walks off the path (docs/scan-replay.md, "Beside the path"): 1 where it is as good as beside the phone, 0 where it has fallen apart. One function of
 * a place and a heading, over the photographs there are: views that a model painted widen it as more photographs would.
 */

/** Metres from the nearest photograph's place: to ``WHOLE_M`` the picture is better than Live's was on the phone's own path before there were replays (LPIPS 0.35 at 1 m to the side, 0.45 then),
 *  and at ``GONE_M``, the farthest stand measured behind, a third of it is missing (LPIPS 0.57). */
export const WHOLE_M = 1;
export const GONE_M = 6.7;

/** ``reach`` under this is said to the person; it is not said any more over a little more, so that it does not flicker. Chosen, not measured. */
export const SAID_UNDER = 0.35;
export const UNSAID_OVER = 0.45;

/** ``heading``, an angle as ``Walker.yaw``; without one, how good the place is for the best of them. */
export type Reach = (position: readonly [number, number], heading?: number) => number;

/** The reach of ``shots``, for a view that is ``width`` radians wide. A heading counts by the share of the view's width that a photograph's covers. */
export function reachOf(shots: readonly Shot[], width: number): Reach {
  const seen = shots.map(({ position, forward, lens }) => ({
    x: position[0], z: position[2], yaw: Math.atan2(-forward[0], -forward[2]), width: Math.atan(lens[2] / lens[0]) + Math.atan((1 - lens[2]) / lens[0]),
  }));
  return ([x, z], heading) => {
    let best = 0;
    for (const shot of seen) {
      const near = Math.min(1, Math.max(0, (GONE_M - Math.hypot(shot.x - x, shot.z - z)) / (GONE_M - WHOLE_M)));
      if (near <= best) continue;
      if (heading === undefined) best = near;
      else {
        const turn = Math.abs(Math.atan2(Math.sin(heading - shot.yaw), Math.cos(heading - shot.yaw)));
        best = Math.max(best, near * Math.min(1, Math.max(0, ((shot.width + width) / 2 - turn) / width)));
      }
    }
    return best;
  };
}

/** How much of the pace is left on the way ``from`` one place ``to`` another: all of it towards a better place, and out of reach less and less, to none where the picture is gone. */
export function paceOf(reach: Reach): (from: readonly [number, number], to: readonly [number, number]) => number {
  return (from, to) => {
    const there = reach(to);
    return there >= reach(from) ? 1 : there;
  };
}
