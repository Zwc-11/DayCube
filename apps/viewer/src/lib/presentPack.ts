import type { PresentSplats, Vec3 } from './presentSplats';

/**
 * A frame's present splats (``presentSplats``) in Spark's packed layout, 16 bytes a splat (``PackedSplats.packedArray``), one array a run, so
 * that whoever built them hands Spark finished arrays: the present's worker (``presentBuild.worker.ts``) transfers them to the page, which only
 * makes the meshes (``components/live/presentParts.ts``). Pure.
 *
 * ``packSplat`` is Spark 2.3.1's ``setPackedSplat`` with its default encoding (``dist/spark.module.js``, MIT), written without three.js: the
 * worker would otherwise load all of Spark (2.6 MB) for this one function. ``scripts/present-pack.test.mjs`` checks it word for word against
 * Spark's.
 */

/** Spark's ``SPLAT_TEX_WIDTH``: a ``PackedSplats`` given its array uses whole rows of 2,048 splats of its texture (``initialize`` rounds its
 *  ``maxSplats`` down to them, and a shorter array would lose its last row), so a run's array is padded to whole rows, as ``ensureSplats`` pads. */
export const SPLAT_TEX_WIDTH = 2048;

/** Words of a packed splat: colour and opacity, the centre's x and y, its z and part of the turn, the scales and the rest of the turn. */
const WORDS = 4;

/** Spark's ``SCALE_ZERO``: a scale under it is packed as none (0). */
const SCALE_ZERO = Math.exp(-30);

/** Spark's default ``splatEncoding``: log scales from -12 to 9, in 254 steps after the 0 of none. */
const LN_SCALE_MIN = -12;
const LN_SCALE_STEP = 254 / (9 - LN_SCALE_MIN);

// Half-floats as Spark makes them: by the browser's Float16Array where there is one (rounded), else by Spark's own conversion (truncated).
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
const Half = (globalThis as { Float16Array?: new (length: number) => { [k: number]: number; buffer: ArrayBufferLike } }).Float16Array;
const f16 = Half ? new Half(1) : null;
const u16 = f16 ? new Uint16Array(f16.buffer) : null;

/** Spark's ``toHalf``: the bits of ``f`` as a half-float. */
function toHalf(f: number): number {
  if (f16 && u16) {
    f16[0] = f;
    return u16[0];
  }
  f32[0] = f;
  const bits = u32[0];
  const sign = ((bits >> 31) & 1) << 15;
  const exp = (bits >> 23) & 255;
  const frac = bits & 8388607;
  if (exp === 255) return sign | (frac !== 0 ? 32767 : 31744);
  const halfExp = exp - 127 + 15;
  if (halfExp >= 31) return sign | 31744;
  if (halfExp <= 0) return halfExp < -10 ? sign : sign | ((frac | 8388608) >> (1 - halfExp + 13));
  return sign | (halfExp << 10) | (frac >> 13);
}

/** Spark's ``floatToUint8``: 0 to 1 as a byte. */
const toByte = (v: number): number => Math.max(0, Math.min(255, Math.round(v * 255)));

/** Spark's packed log scale: 0 for none, else 1 to 255. */
const lnScale = (scale: number): number =>
  scale < SCALE_ZERO ? 0 : Math.min(255, Math.max(1, Math.round((Math.log(scale) - LN_SCALE_MIN) * LN_SCALE_STEP) + 1));

/** Spark's ``encodeQuatOctXy88R8``: the turn as its axis (an octahedral map, a byte each way) and its angle (a byte), with the same
 *  arithmetic as three.js's ``Quaternion.normalize`` and ``Vector3.divideScalar`` that Spark runs, so that every rounding is the same. */
function encodeQuat(x: number, y: number, z: number, w: number): number {
  let l = Math.sqrt(x * x + y * y + z * z + w * w);
  if (l === 0) [x, y, z, w] = [0, 0, 0, 1];
  else {
    l = 1 / l;
    [x, y, z, w] = [x * l, y * l, z * l, w * l];
  }
  if (w < 0) [x, y, z, w] = [-x, -y, -z, -w];
  const theta = 2 * Math.acos(w);
  const norm = Math.sqrt(x * x + y * y + z * z);
  let [ax, ay, az] = [1, 0, 0];
  if (norm >= 1e-6) {
    const inverse = 1 / norm;
    [ax, ay, az] = [x * inverse, y * inverse, z * inverse];
  }
  const sum = Math.abs(ax) + Math.abs(ay) + Math.abs(az);
  let [px, py] = [ax / sum, ay / sum];
  if (az < 0) [px, py] = [(1 - Math.abs(py)) * (px >= 0 ? 1 : -1), (1 - Math.abs(px)) * (py >= 0 ? 1 : -1)];
  return (Math.round(theta * (255 / Math.PI)) << 16) | (Math.round((py * 0.5 + 0.5) * 255) << 8) | Math.round((px * 0.5 + 0.5) * 255);
}

/** Splat ``index`` of ``out`` as Spark's ``setPackedSplat`` packs it (default encoding): colour and opacity 0 to 1, scales in metres. */
export function packSplat(
  out: Uint32Array, index: number,
  x: number, y: number, z: number,
  scaleX: number, scaleY: number, scaleZ: number,
  quatX: number, quatY: number, quatZ: number, quatW: number,
  opacity: number, r: number, g: number, b: number,
): void {
  const turn = encodeQuat(quatX, quatY, quatZ, quatW);
  const at = WORDS * index;
  out[at] = toByte(r) | (toByte(g) << 8) | (toByte(b) << 16) | (toByte(opacity) << 24);
  out[at + 1] = toHalf(x) | (toHalf(y) << 16);
  out[at + 2] = toHalf(z) | ((turn & 255) << 16) | (((turn >>> 8) & 255) << 24);
  out[at + 3] = lnScale(scaleX) | (lnScale(scaleY) << 8) | (lnScale(scaleZ) << 16) | (((turn >>> 16) & 255) << 24);
}

/** One run of a frame's splats (``PresentRun``), packed: ``count`` splats at the head of ``packed``, which is whole texture rows long. */
export interface PackedRun {
  id: number;
  mover: boolean;
  count: number;
  packed: Uint32Array;
}

/** A frame's present splats, packed: its camera's place (the splats' centres are from it), how many, and its runs. */
export interface PackedPresent {
  origin: Vec3;
  count: number;
  runs: PackedRun[];
}

/** The splats a run's array holds: ``count`` up to whole texture rows (one row at least). */
export const paddedSplats = (count: number): number => Math.max(1, Math.ceil(count / SPLAT_TEX_WIDTH)) * SPLAT_TEX_WIDTH;

/** ``splats`` packed as Spark draws them: opaque, colour from the picture, each run in an array of its own. */
export function packPresent(splats: PresentSplats): PackedPresent {
  const { centers, scales, quaternions, colours } = splats;
  const runs = splats.runs.map((run) => {
    const packed = new Uint32Array(WORDS * paddedSplats(run.count));
    for (let n = 0; n < run.count; n++) {
      const s = run.start + n;
      const [c, q] = [3 * s, 4 * s];
      packSplat(
        packed, n,
        centers[c], centers[c + 1], centers[c + 2],
        scales[c], scales[c + 1], scales[c + 2],
        quaternions[q], quaternions[q + 1], quaternions[q + 2], quaternions[q + 3],
        1, colours[c] / 255, colours[c + 1] / 255, colours[c + 2] / 255,
      );
    }
    return { id: run.id, mover: run.mover, count: run.count, packed };
  });
  return { origin: splats.origin, count: splats.count, runs };
}
