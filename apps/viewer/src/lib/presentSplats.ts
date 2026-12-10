import { type SheetFrame, scanPlacement } from './liveSheet';

/**
 * A track frame as splats (docs/live.md, "Present splats"): every depth sample a surfel, a flat Gaussian on its pixel's ray in the scan's
 * world, as wide as the pixel's footprint at its depth, thin along the ray, facing the camera that took it, in the colour of the frame's own
 * picture there. Nothing is made up: a sample with no depth has no splat. Pure: ``components/live/presentParts.ts`` makes Spark's splats of it.
 *
 * The splats are grouped by what they belong to (``runs``): the frame's still part first, then each followed object's pixels (the frame's
 * ``ids``, docs/live.md "Object ids"), so that the view can move an object as a whole and leave a mover's pixels out.
 */

export type Vec3 = [number, number, number];

/** The splats a frame has at most: a budget. The place is drawn with up to ``LOD_SPLATS`` (2.5 M) a frame on a desktop GPU; a frame of the
 *  present at 65,536 is 2.6 % of that. A depth map at the server's ``LIVE_DEPTH_W`` (256 columns, so 256 x 192 for a 4:3 picture, 49,152
 *  samples) fits whole, one splat a sample; a larger map is thinned by ``presentStride``. */
export const PRESENT_SPLATS = 65_536;

/** A surfel's standard deviation across its ray, in pixel footprints: Spark's own picture-to-splats default (``imageSplats``' ``dotRadius``,
 *  0.8 grid steps), with which neighbours overlap and leave no gap while the picture stays sharp. */
export const SURFEL_SIGMA = 0.8;

/** A surfel's standard deviation along its ray, as a fraction of its width: a disc. The depth of a pixel is one number; a tenth keeps the
 *  disc flat from the side and still a Gaussian Spark can sort. */
export const SURFEL_THIN = 0.1;

/** The step between the samples made splats, in depth samples, along both axes: the smallest that keeps a ``w`` x ``h`` map within
 *  ``PRESENT_SPLATS``. */
export function presentStride(w: number, h: number): number {
  let stride = 1;
  while (Math.ceil(w / stride) * Math.ceil(h / stride) > PRESENT_SPLATS) stride++;
  return stride;
}

/** What a frame's splats are made of, each at the depth's size (``frame.depth``), row-major from the top. */
export interface PresentInputs {
  /** The picture resampled to the depth's size, 4 bytes a sample (RGBA, sRGB). */
  rgba: Uint8Array | Uint8ClampedArray;
  /** Metres along the camera's z; 0 (or not finite) where unknown. */
  depth: Float32Array;
  /** Non-zero where something moved (``fNNNNNN.u8``). */
  mask: Uint8Array;
  /** The object each sample belongs to (``fNNNNNN.id8``: 0 none, 1 to 254 an object's id, 255 a mover followed as no object); null when the frame has no ids. */
  ids: Uint8Array | null;
}

/** A run of splats that move together: one object's (``id`` 1 to 254), or none's (0, and 255), among the movers (``mover``) or not. */
export interface PresentRun {
  id: number;
  mover: boolean;
  start: number;
  count: number;
}

export interface PresentSplats {
  /** The frame's camera in the world: the centres are relative to it, so that they keep their precision far from the world's origin. */
  origin: Vec3;
  count: number;
  /** x, y, z of each splat, in the world's axes, from ``origin``. */
  centers: Float32Array;
  /** The standard deviations along the splat's own x, y (across its ray) and z (along it), metres. */
  scales: Float32Array;
  /** x, y, z, w of each splat: the turn that takes its z onto its ray. */
  quaternions: Float32Array;
  /** r, g, b of each splat, 0 to 255, from the picture. */
  colours: Uint8Array;
  /** The object of each splat (``PresentInputs.ids``), 0 for the frame's still part. */
  ids: Uint8Array;
  /** The runs, still part first, then by id; each run's splats in the depth map's order. */
  runs: PresentRun[];
}

export interface PresentOptions {
  /** Takes ``c2w`` to the camera's placement (column-major): ``scanPlacement`` for a track frame, whose world is the scan's. */
  place?: (c2w: readonly (readonly number[])[]) => number[];
  /** The step between samples (``presentStride`` of the depth's size when not given). */
  stride?: number;
}

/**
 * A picture (``rgba``, ``iw`` x ``ih``, 4 bytes a pixel, row-major from the top) at the depth's size, ``w`` x ``h``: each sample the mean of the
 * picture's pixels whose centres fall in its footprint (a box filter, so a sample's colour is of what it covers and of nothing beside it; a
 * smoother kernel would bleed a thing's colour into the samples around its silhouette, which then stay behind when it moves).
 */
export function boxResample(rgba: Uint8Array | Uint8ClampedArray, iw: number, ih: number, w: number, h: number): Uint8ClampedArray {
  if (rgba.length !== 4 * iw * ih) throw new RangeError(`A picture of ${iw} x ${ih} has ${rgba.length} bytes`);
  const out = new Uint8ClampedArray(4 * w * h);
  const sums = new Float64Array(4 * w * h);
  const counts = new Uint32Array(w * h);
  for (let y = 0; y < ih; y++) {
    const j = Math.min(h - 1, Math.floor(((y + 0.5) * h) / ih));
    for (let x = 0; x < iw; x++) {
      const k = j * w + Math.min(w - 1, Math.floor(((x + 0.5) * w) / iw));
      const p = 4 * (y * iw + x);
      for (let c = 0; c < 4; c++) sums[4 * k + c] += rgba[p + c];
      counts[k]++;
    }
  }
  for (let k = 0; k < w * h; k++) for (let c = 0; c < 4; c++) out[4 * k + c] = counts[k] ? Math.round(sums[4 * k + c] / counts[k]) : 0;
  return out;
}

/** A known depth: positive and finite (the contract's 0 is unknown; a half-float can also be NaN or infinite). */
const isKnown = (depth: number): boolean => depth > 0 && depth < Infinity;

/** The run a sample belongs to, as a number that orders the runs: by id, the still before the moved. */
const runKey = (id: number, mover: boolean): number => 2 * id + (mover ? 1 : 0);

/**
 * The splats of ``frame`` from its ``inputs``. The frame's ``K`` is at its picture's size and is scaled to the depth's, and samples are taken at
 * pixel centres, as ``liveSheet.sheetOf`` does; with a stride, the sample in the middle of each block.
 */
export function presentSplats(frame: SheetFrame, inputs: PresentInputs, { place = scanPlacement, stride }: PresentOptions = {}): PresentSplats {
  const { w, h } = frame.depth;
  const { rgba, depth, mask, ids } = inputs;
  if (depth.length !== w * h) throw new RangeError(`A depth of ${w} x ${h} has ${depth.length} samples`);
  if (mask.length !== w * h) throw new RangeError(`A mask of ${w} x ${h} has ${mask.length} samples`);
  if (ids && ids.length !== w * h) throw new RangeError(`Object ids of ${w} x ${h} have ${ids.length} samples`);
  if (rgba.length !== 4 * w * h) throw new RangeError(`A picture at ${w} x ${h} has ${rgba.length} bytes`);
  const step = stride ?? presentStride(w, h);
  const [sx, sy] = [w / frame.image.w, h / frame.image.h];
  const [fx, fy, cx, cy] = [frame.K[0][0] * sx, frame.K[1][1] * sy, frame.K[0][2] * sx, frame.K[1][2] * sy];
  const footprint = step / Math.sqrt(fx * fy); // metres across a step of samples, per metre of depth
  const m = place(frame.c2w); // column-major: the camera's x, y, z axes in the world, then its place
  const origin: Vec3 = [m[12], m[13], m[14]];

  // The samples made splats, and how many fall in each run (two passes: count, then write each run in its place).
  const picked: number[] = [];
  const counts = new Map<number, number>();
  for (let j = step >> 1; j < h; j += step) {
    for (let i = step >> 1; i < w; i += step) {
      const k = j * w + i;
      if (!isKnown(depth[k])) continue;
      picked.push(k);
      const key = runKey(ids ? ids[k] : 0, mask[k] !== 0);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  const runs: PresentRun[] = [];
  const next = new Map<number, number>();
  let start = 0;
  for (const key of [...counts.keys()].sort((a, b) => a - b)) {
    const count = counts.get(key) as number;
    runs.push({ id: key >> 1, mover: (key & 1) === 1, start, count });
    next.set(key, start);
    start += count;
  }

  const count = picked.length;
  const centers = new Float32Array(3 * count);
  const scales = new Float32Array(3 * count);
  const quaternions = new Float32Array(4 * count);
  const colours = new Uint8Array(3 * count);
  const objectIds = new Uint8Array(count);
  for (const k of picked) {
    const id = ids ? ids[k] : 0;
    const key = runKey(id, mask[k] !== 0);
    const s = next.get(key) as number;
    next.set(key, s + 1);
    const d = depth[k];
    const [u, v] = [(((k % w) + 0.5 - cx) / fx) * d, ((Math.floor(k / w) + 0.5 - cy) / fy) * d]; // OpenCV: x right, y down, z forward (d)
    const x = m[0] * u + m[4] * v + m[8] * d;
    const y = m[1] * u + m[5] * v + m[9] * d;
    const z = m[2] * u + m[6] * v + m[10] * d;
    centers[3 * s] = x;
    centers[3 * s + 1] = y;
    centers[3 * s + 2] = z;
    const across = SURFEL_SIGMA * footprint * d;
    scales[3 * s] = across;
    scales[3 * s + 1] = across;
    scales[3 * s + 2] = SURFEL_THIN * across;
    // The ray, made the disc's z: the turn from (0, 0, 1) onto it, about their cross product. A disc is the same seen from either side, so
    // the ray is taken pointing the way that keeps the turn under a half turn.
    const sign = z < 0 ? -1 : 1;
    const length = Math.hypot(x, y, z);
    const [nx, ny, nz] = [(sign * x) / length, (sign * y) / length, (sign * z) / length];
    const norm = Math.hypot(ny, nx, 1 + nz);
    quaternions[4 * s] = -ny / norm;
    quaternions[4 * s + 1] = nx / norm;
    quaternions[4 * s + 2] = 0;
    quaternions[4 * s + 3] = (1 + nz) / norm;
    colours[3 * s] = rgba[4 * k];
    colours[3 * s + 1] = rgba[4 * k + 1];
    colours[3 * s + 2] = rgba[4 * k + 2];
    objectIds[s] = id;
  }
  return { origin, count, centers, scales, quaternions, colours, ids: objectIds, runs };
}
