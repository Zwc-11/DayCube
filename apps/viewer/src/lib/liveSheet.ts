/**
 * A live frame (docs/live.md) as a sheet of triangles: one vertex per depth sample, on its pixel's ray,
 * textured with the frame's picture. Pure: the view turns the arrays into three.js objects.
 *
 * A sheet's vertices are in its own camera's frame, OpenCV's: x right, y down, z forward, so a sample of
 * depth ``d`` has ``z = d``. ``placement`` takes that frame into the scene's, three.js's: y up, and a camera
 * looks along -z. World and camera both flip y and z from OpenCV's, so a camera with an identity
 * ``c2w`` is three.js's default camera.
 */

export type Vec3 = [number, number, number];

/** Where a view starts and what it looks at, in the scene's frame, and the depth it is fitted to. */
export interface View {
  position: Vec3;
  target: Vec3;
  /** The median depth it was fitted to, in the frame's unit: 1 for a frame with no known depth, which has no scale. */
  depth: number;
}

/** What ``sheetOf`` reads of a frame: a live frame (``LiveFrame``) and a track frame (``TrackFrame``) both have it. */
export interface SheetFrame {
  /** 3x3, rows, at the picture's size. */
  K: readonly (readonly number[])[];
  /** 4x4, rows: the camera, in OpenCV axes, into its world. */
  c2w: readonly (readonly number[])[];
  /** The picture's size; the sheet's UVs are fractions of it. */
  image: { w: number; h: number };
  /** The depth map's size, the sheet's grid. */
  depth: { w: number; h: number };
}

export interface Sheet {
  /** x, y, z of each sample in its camera's frame; an unknown sample (depth 0) sits on the camera. */
  positions: Float32Array;
  /** u, v of each sample's pixel centre, v counted down from the picture's top (``texture.flipY = false``). */
  uvs: Float32Array;
  /** Triangles of three samples each, none across a silhouette or an unknown sample. The first ``still`` indices are the
   *  triangles none of whose samples moved (``SheetOptions.mask``), then the triangles that touch one. */
  indices: Uint32Array;
  /** How many of ``indices`` are the triangles of samples that did not move: all of them for a sheet made with no mask. */
  still: number;
  /** The samples the triangles use: of all ``indices``, and of the first ``still`` of them. A sample with no triangle is not drawn. */
  points: number;
  stillPoints: number;
  /** The camera's matrix in the scene, three.js's ``Matrix4.fromArray`` order (column-major). */
  placement: number[];
  /** The median of the known depths: how far the picture's typical surface is, in the frame's unit; 0 when none is known. */
  median: number;
}

export interface SheetOptions {
  /** Takes the frame's ``c2w`` to the sheet's ``placement``. The default is ``threeFromOpenCV``: a live frame's world is a depth
   *  model's, OpenCV's, and is flipped to the scene's. A track frame's world is the scan's own, which is three.js's already:
   *  ``scanPlacement``. */
  place?: (c2w: readonly (readonly number[])[]) => number[];
  /** One byte a depth sample, in the depth's size: non-zero is a sample that moved. The triangles that touch one come after
   *  the others in ``indices`` (``Sheet.still``), so that a draw range of the first ``still`` leaves what moved out. */
  mask?: Uint8Array;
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
const KEEP = [1, 1, 1, 1];

/** A matrix (4x4, rows) in three.js's column-major order, its rows scaled by ``sign``. */
function columnMajor(c2w: readonly (readonly number[])[], sign: readonly number[]): number[] {
  const placement: number[] = [];
  for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++) placement.push(sign[row] * c2w[row][column]);
  return placement;
}

/** An OpenCV camera-to-world matrix (4x4, rows) as the camera's ``placement``: the same turn and place in three.js's axes. */
export function threeFromOpenCV(c2w: readonly (readonly number[])[]): number[] {
  return columnMajor(c2w, FLIP);
}

/**
 * The ``placement`` of a camera whose world is the scan's own: ``splat/cameras.json``'s, metres, y up, which the scan's views
 * draw in as it is (``poseAt`` hands a camera's position and forward to three.js unchanged). Its ``c2w`` keeps OpenCV's
 * axes on the *camera* (x right, y down, z forward, the sheet's own frame), so it needs no flip of the world: the camera
 * stands at ``c2w``'s translation and looks along its z column, as the keyframe's ``cameras.json`` entry (``position``,
 * ``forward``) says.
 */
export function scanPlacement(c2w: readonly (readonly number[])[]): number[] {
  return columnMajor(c2w, KEEP);
}

/** How many distinct samples the first ``end`` of ``indices`` use, of ``size`` samples. */
function samplesUsed(indices: Uint32Array, end: number, size: number): number {
  const seen = new Uint8Array(size);
  let used = 0;
  for (let k = 0; k < end; k++) {
    if (seen[indices[k]]) continue;
    seen[indices[k]] = 1;
    used++;
  }
  return used;
}

/**
 * The sheet of ``frame`` and its ``depth`` (``frame.depth``'s size). The frame's ``K`` is at its picture's size
 * and is scaled to the depth's. Samples are taken at pixel centres, as ``videoscan/join.lift`` does.
 */
export function sheetOf(frame: SheetFrame, depth: Float32Array, { place = threeFromOpenCV, mask }: SheetOptions = {}): Sheet {
  const { w, h } = frame.depth;
  if (depth.length !== w * h) throw new RangeError(`A depth of ${w} x ${h} has ${depth.length} samples`);
  if (mask && mask.length !== w * h) throw new RangeError(`A mask of ${w} x ${h} has ${mask.length} samples`);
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
  // Triangles that did not move are written from the front, those that touch a mover from the back: the two runs are joined below.
  const total = 6 * Math.max(0, w - 1) * Math.max(0, h - 1);
  const made = new Uint32Array(total);
  let front = 0;
  let back = total;
  const keep = (a: number, b: number, c: number): void => {
    if (!(Math.abs(logs[a] - logs[b]) < EDGE && Math.abs(logs[b] - logs[c]) < EDGE && Math.abs(logs[a] - logs[c]) < EDGE)) return;
    if (mask && (mask[a] || mask[b] || mask[c])) {
      back -= 3;
      made.set([a, b, c], back);
    } else {
      made.set([a, b, c], front);
      front += 3;
    }
  };
  for (let j = 0; j < h - 1; j++) {
    for (let i = 0; i < w - 1; i++) {
      const [a, b, c, d] = [j * w + i, j * w + i + 1, (j + 1) * w + i, (j + 1) * w + i + 1]; // a quad: a b / c d
      keep(a, b, c);
      keep(b, d, c);
    }
  }
  const indices = new Uint32Array(front + (total - back));
  indices.set(made.subarray(0, front));
  indices.set(made.subarray(back), front);
  const stillPoints = samplesUsed(indices, front, w * h);
  const points = front === indices.length ? stillPoints : samplesUsed(indices, indices.length, w * h);
  return { positions, uvs, indices, still: front, points, stillPoints, placement: place(frame.c2w), median: medianDepth(depth) };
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
