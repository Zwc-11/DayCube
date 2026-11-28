/**
 * A live frame (docs/live.md) as a sheet of triangles: one vertex per depth sample, on its pixel's ray,
 * textured with the frame's picture. Pure: the view turns the arrays into three.js objects.
 *
 * A sheet's vertices are in its own camera's frame, OpenCV's: x right, y down, z forward, so a sample of
 * depth ``d`` has ``z = d``. ``placement`` takes that frame into the scene's, three.js's: y up, and a camera
 * looks along -z. World and camera both flip y and z from OpenCV's, so a camera with an identity
 * ``c2w`` is three.js's default camera.
 */

import type { LiveFrame } from '@daycube/api-client';

export type Vec3 = [number, number, number];

/** Where a view starts and what it looks at, in the scene's frame, and the depth it is fitted to. */
export interface View {
  position: Vec3;
  target: Vec3;
  /** The median depth it was fitted to, in the frame's unit: 1 for a frame with no known depth, which has no scale. */
  depth: number;
}

export interface Sheet {
  /** x, y, z of each sample in its camera's frame; an unknown sample (depth 0) sits on the camera. */
  positions: Float32Array;
  /** u, v of each sample's pixel centre, v counted down from the picture's top (``texture.flipY = false``). */
  uvs: Float32Array;
  /** Triangles of three samples each, none across a silhouette or an unknown sample. */
  indices: Uint32Array;
  /** The camera's matrix in the scene, three.js's ``Matrix4.fromArray`` order (column-major). */
  placement: number[];
  /** The median of the known depths: how far the picture's typical surface is, in the frame's unit; 0 when none is known. */
  median: number;
}

/** A step of log depth from one sample to its neighbour of this much or more is a silhouette, not a surface.
 *  The server's own rule, ``EDGE`` of ``videoscan/join.py`` (which keeps silhouettes out of the scale fit), applied
 *  here to the three sides of a triangle. */
export const EDGE = 0.06;

/** The first view stands this fraction of the first frame's median depth behind that frame's camera: far
 *  enough that the whole picture fits with room around it, so the turn that follows does not cut its edge. */
export const BACK_FRACTION = 0.4;

/** ...and this fraction above it: about 8 degrees over the picture's own ray, where a single picture's relief
 *  already reads as depth, and little enough that what it did not see stays out of view. */
export const RISE_FRACTION = 0.2;

/** Depth is a positive length; 0 is unknown by the contract, and a half-float can also be NaN or infinite. */
const isKnown = (depth: number): boolean => depth > 0 && depth < Infinity;

/** An IEEE 754 half-precision float (binary16) from its 16 bits. */
export function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24; // zero and subnormals: fraction/1024 * 2^-14
  if (exponent === 0x1f) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/** A depth file (``.f16``: little-endian half-floats, row-major) as ``w`` x ``h`` floats. */
export function decodeDepth(raw: ArrayBuffer, w: number, h: number): Float32Array {
  if (raw.byteLength !== 2 * w * h) throw new RangeError(`A depth of ${w} x ${h} is ${2 * w * h} bytes, not ${raw.byteLength}`);
  const view = new DataView(raw);
  const depth = new Float32Array(w * h);
  for (let k = 0; k < depth.length; k++) depth[k] = halfToFloat(view.getUint16(2 * k, true));
  return depth;
}

/** The median of the known depths; 0 when none is. */
export function medianDepth(depth: Float32Array): number {
  const known = depth.filter(isKnown).sort();
  return known.length ? known[known.length >> 1] : 0;
}

const FLIP = [1, -1, -1, 1]; // OpenCV's y down and z forward are three.js's -y and -z

/** An OpenCV camera-to-world matrix (4x4, rows) as the camera's ``placement``: the same turn and place in three.js's axes. */
export function threeFromOpenCV(c2w: readonly (readonly number[])[]): number[] {
  const placement: number[] = [];
  for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++) placement.push(FLIP[row] * c2w[row][column]);
  return placement;
}

/**
 * The sheet of ``frame`` and its ``depth`` (``frame.depth``'s size). The frame's ``K`` is at its picture's size
 * and is scaled to the depth's. Samples are taken at pixel centres, as ``videoscan/join.lift`` does.
 */
export function sheetOf(frame: LiveFrame, depth: Float32Array): Sheet {
  const { w, h } = frame.depth;
  if (depth.length !== w * h) throw new RangeError(`A depth of ${w} x ${h} has ${depth.length} samples`);
  const [sx, sy] = [w / frame.image.w, h / frame.image.h];
  const [fx, fy, cx, cy] = [frame.K[0][0] * sx, frame.K[1][1] * sy, frame.K[0][2] * sx, frame.K[1][2] * sy];
  const positions = new Float32Array(3 * w * h);
  const uvs = new Float32Array(2 * w * h);
  const logs = new Float32Array(w * h); // NaN where unknown: every comparison with it fails, so its triangles go
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i;
      const d = isKnown(depth[k]) ? depth[k] : 0;
      positions.set([((i + 0.5 - cx) / fx) * d, ((j + 0.5 - cy) / fy) * d, d], 3 * k);
      uvs.set([(i + 0.5) / w, (j + 0.5) / h], 2 * k);
      logs[k] = d > 0 ? Math.log(d) : NaN;
    }
  }
  const indices = new Uint32Array(6 * Math.max(0, w - 1) * Math.max(0, h - 1));
  let n = 0;
  const keep = (a: number, b: number, c: number): void => {
    if (Math.abs(logs[a] - logs[b]) < EDGE && Math.abs(logs[b] - logs[c]) < EDGE && Math.abs(logs[a] - logs[c]) < EDGE) {
      indices.set([a, b, c], n);
      n += 3;
    }
  };
  for (let j = 0; j < h - 1; j++) {
    for (let i = 0; i < w - 1; i++) {
      const [a, b, c, d] = [j * w + i, j * w + i + 1, (j + 1) * w + i, (j + 1) * w + i + 1]; // a quad: a b / c d
      keep(a, b, c);
      keep(b, d, c);
    }
  }
  return { positions, uvs, indices: indices.slice(0, n), placement: threeFromOpenCV(frame.c2w), median: medianDepth(depth) };
}

const along = (from: Vec3, by: number, direction: Vec3): Vec3 => [from[0] + by * direction[0], from[1] + by * direction[1], from[2] + by * direction[2]];

/**
 * Where the view starts for the first frame's ``sheet``: its camera pulled back by ``BACK_FRACTION`` and up by
 * ``RISE_FRACTION`` of its median depth, looking at the point of that depth on its axis.
 */
export function startView({ placement, median }: Pick<Sheet, 'placement' | 'median'>): View {
  const depth = median || 1;
  const column = (k: number): Vec3 => [placement[4 * k], placement[4 * k + 1], placement[4 * k + 2]]; // the camera's x right, y down, z forward, then its place
  const [down, forward, eye] = [column(1), column(2), column(3)];
  const back = along(eye, -BACK_FRACTION * depth, forward);
  return { position: along(back, -RISE_FRACTION * depth, down), target: along(eye, depth, forward), depth };
}
