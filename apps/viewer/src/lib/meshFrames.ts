/**
 * The pictures a scan's mesh is coloured from (``mesh/frames/index.json``, written beside the mesh
 * by the ingest service): frames of the scan's video, each with the camera that took it, in the
 * world's own frame (metres, y up) and the convention of ``cameras.json``: an OpenGL camera, which
 * looks along its -z.
 *
 * A point at camera coordinates (X right, Y up, Z back; in front means Z < 0) lands in the picture
 * at ``u = cx + fx * X / -Z`` and ``v = cy - fy * Y / -Z``, ``v`` counted down from the top.
 */

import type { MeshFrame } from '@daycube/api-client';

export type Vec3 = readonly [number, number, number];

/** Frames drawn from at once. Each costs a picture and a depth map on the GPU and a texture sample
 * in every fragment. Eight pictures and eight depth maps are the 16 texture units that WebGL 2
 * guarantees to a fragment shader, and the mesh's material uses no other. */
export const ACTIVE = 8;

/** The picture camera's clip planes, in metres: its depth maps and the shader that reads them. */
export const PICTURE_NEAR_M = 0.1;
export const PICTURE_FAR_M = 100;

/** Metres of distance that cost as much as a whole cosine in ``nearestFrames``' score. */
const DISTANCE_SCALE_M = 5;

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const mix = (a: Vec3, ka: number, b: Vec3, kb: number): Vec3 => [a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb];
const unit = (a: Vec3): Vec3 => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

/**
 * The indices of the ``count`` frames that saw the world most as the viewer does, best first. A
 * frame's score is the cosine of the angle between its forward and the viewer's (1 looking the same
 * way, -1 opposite) minus its distance from the eye over ``DISTANCE_SCALE_M``: a frame 1 m away
 * looking the same way ties one at the eye turned by 37 degrees. Ties go to the lower index.
 */
export function nearestFrames(frames: readonly MeshFrame[], eye: Vec3, forward: Vec3, count: number): number[] {
  const facing = unit(forward);
  return frames
    .map((frame, index) => {
      const turn = dot(unit(frame.forward), facing);
      const away = Math.hypot(frame.position[0] - eye[0], frame.position[1] - eye[1], frame.position[2] - eye[2]);
      return { index, score: turn - away / DISTANCE_SCALE_M };
    })
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .slice(0, Math.max(0, count))
    .map((scored) => scored.index);
}

/**
 * Whether the world point lands in the picture of the frame whose ``pictureMatrix`` is ``matrix``:
 * in front of its camera and between its borders. That the point is not hidden behind other
 * surface is for the shader to say, with the frame's depth map.
 */
function inPicture(matrix: readonly number[], [x, y, z]: Vec3): boolean {
  const at = (row: number): number => matrix[row] * x + matrix[4 + row] * y + matrix[8 + row] * z + matrix[12 + row];
  const w = at(3);
  if (!(w > PICTURE_NEAR_M && w < PICTURE_FAR_M)) return false;
  const [u, v] = [at(0) / w, at(1) / w];
  return u >= 0 && u <= 1 && v >= 0 && v <= 1;
}

/**
 * The indices of the (at most) ``count`` frames to draw the view from, the first ones chosen by what
 * the view shows. ``points`` are world points on the surfaces in view (a coarse depth image of it,
 * made world points). Greedily, each pick is the frame whose picture holds the most points that no
 * earlier pick holds; a tie goes to the frame ``nearestFrames`` ranks higher. Picking stops at
 * ``count`` or when no frame adds a point, and the rest of the slots are filled in the order of
 * ``nearestFrames``: with no points that is all of them, and the result is ``nearestFrames``'.
 *
 * Choosing by the viewer's direction and distance alone leaves out what is in view but was filmed
 * from somewhere else (a camera behind and above the phone sees ground the phone's own frames never
 * looked at, and a few frames near the eye can all look at the same part of it).
 */
export function coveringFrames(points: readonly Vec3[], frames: readonly MeshFrame[], eye: Vec3, forward: Vec3, count: number): number[] {
  const ranked = nearestFrames(frames, eye, forward, frames.length);
  const held = frames.map((frame) => {
    const matrix = pictureMatrix(frame);
    return points.flatMap((point, k) => (inPicture(matrix, point) ? [k] : []));
  });
  const bare = new Uint8Array(points.length).fill(1); // points no pick holds yet
  const picks: number[] = [];
  while (picks.length < count) {
    let best = -1;
    let most = 0;
    for (const k of ranked) {
      if (picks.includes(k)) continue;
      const gain = held[k].reduce((sum, point) => sum + bare[point], 0);
      if (gain > most) [best, most] = [k, gain]; // strictly more: of equals, the better ranked stays
    }
    if (best < 0) break;
    picks.push(best);
    for (const point of held[best]) bare[point] = 0;
  }
  for (const k of ranked) {
    if (picks.length >= count) break;
    if (!picks.includes(k)) picks.push(k);
  }
  return picks;
}

/**
 * The frame's world-to-picture matrix, 16 numbers in column-major order (three.js's
 * ``Matrix4.fromArray``). For a world point P it gives ``(u*w, v*w, d*w, w)``: ``w`` is the
 * distance in metres along the frame's forward (positive in front of the camera, so a point behind
 * it has ``w <= 0`` and is not in the picture), ``(u, v)`` the picture coordinates above and ``d``
 * in [0, 1] the depth between ``near`` and ``far`` (0 at ``near``, 1 at ``far``) of a perspective
 * projection.
 */
export function pictureMatrix(frame: MeshFrame, near = PICTURE_NEAR_M, far = PICTURE_FAR_M): number[] {
  const forward = unit(frame.forward);
  const right = unit(cross(forward, frame.up));
  const up = cross(right, forward);
  const span = far / (far - near);
  // Each row is [x, y, z, constant]: the row's value is x*Px + y*Py + z*Pz + constant.
  const row = (axis: Vec3, shift = 0): number[] => [...axis, shift - dot(axis, frame.position)];
  const rows = [
    row(mix(forward, frame.cx, right, frame.fx)),
    row(mix(forward, frame.cy, up, -frame.fy)),
    row(scale(forward, span), -span * near),
    row(forward),
  ];
  return Array.from({ length: 16 }, (_, k) => rows[k % 4][Math.floor(k / 4)]);
}

/** A packed picture's alpha where the frame saw something that moved, and where it did not: the shader treats a texel under
 *  ``MOVER_ALPHA_BELOW`` as not covering the spot. */
export const ALPHA_MOVER = 0;
export const ALPHA_STILL = 255;
export const MOVER_ALPHA_BELOW = 0.5;

/**
 * Packs a frame's mover mask into its picture's alpha, in place. ``rgba`` is the picture's pixels (``width`` x ``height``, rows from the
 * top); ``mask`` is the capture's mover map (``maskWidth`` x ``maskHeight``, one byte a pixel, 0 or 255, rows from the top), which is smaller
 * than the picture and is read at the nearest pixel. A pixel the mask sets gets ``ALPHA_MOVER``; every other, ``ALPHA_STILL``.
 */
export function packMask(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number, mask: ArrayLike<number>, maskWidth: number, maskHeight: number): void {
  for (let y = 0; y < height; y++) {
    const row = Math.min(maskHeight - 1, Math.floor(((y + 0.5) * maskHeight) / height)) * maskWidth;
    for (let x = 0; x < width; x++) {
      const set = mask[row + Math.min(maskWidth - 1, Math.floor(((x + 0.5) * maskWidth) / width))] >= 128;
      rgba[4 * (y * width + x) + 3] = set ? ALPHA_MOVER : ALPHA_STILL;
    }
  }
}

/** Whether a frame's packed alpha (0..1) says the frame saw something that moved at that pixel, and so does not cover the spot. */
export const isMover = (alpha: number): boolean => alpha < MOVER_ALPHA_BELOW;
