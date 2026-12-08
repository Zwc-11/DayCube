import type { ObjectKind, ObjectSample, ObjectsFile, TrackFrame, TrackObject } from '@daycube/api-client';

/**
 * The things found in a scan's video (``track/objects.json``, docs/live.md "Things as objects"): the file checked, and where each thing
 * is, which way it faces, how fast it goes and how far it has walked at the video's time. Pure: ``figure.ts`` says what a thing looks like
 * at that state, ``components/live/ObjectLayer.tsx`` draws it. Nothing here imports another module at run time, so that the unit tests load it
 * alone.
 *
 * The file is in the scan's world (the frame of ``track/frames.json``'s ``c2w``), metres. An object's ``samples`` are at the track's frames,
 * from its first sighting to its last, gaps included (``seen`` false where the place is the tracker's prediction).
 */

export type Vec3 = [number, number, number];

/** A time within this of a sample's is at it. The same reason as ``trackPlayer``'s ``TIME_EPS_S``: a time written to the millisecond and a
 *  sum such as 3.3 - 3.0 are off by 2e-16 in doubles; a microsecond is far under the 0.1 s between two samples and far over double rounding
 *  for times of an hour. Without it an object is absent for the one frame at which its last sample is exactly the video's time. */
export const EDGE_EPS_S = 1e-6;

/** Below this speed (metres a second) a thing is standing: its limbs do not swing, and the distance it moves is the tracker's jitter, not
 *  steps, so it adds nothing to the walk (``walkedAlong``). The server's own ``WALKING_MPS`` (``videoscan/objects.py``, which cites Perry et al. 1995, Stroke
 *  26:982-989: under 0.4 m/s is household ambulation, the pace of someone standing, shuffling or waiting; community walking starts at 0.8 m/s): the viewer's
 *  copy of it, kept equal so that a thing the server gave a heading by its velocity is one whose limbs swing. A tracker's place noise of a few centimetres at
 *  10 frames a second is of this size too. */
export const WALKING_MPS = 0.4;

/** The speed range over which the limbs come from hanging to their full swing, metres a second above ``WALKING_MPS``: a stated choice. Narrow, so that the
 *  swing is full at any real walking pace (a foot slides if the swing is less than the stride needs); wide enough that a speed that wobbles
 *  about ``WALKING_MPS`` does not snap the figure between standing and walking. */
export const GAIT_RAMP_MPS = 0.2;

/** The length of one step as a fraction of stature, at a comfortable pace: 0.413, the pedometry rule of thumb ("step length = 0.413 x
 *  height"). A 1.75 m adult's 0.72 m is inside the 0.66 m (women) to 0.79 m (men) that a reference table of adult step lengths gives
 *  (the stride-analysis table of the University of Oklahoma's gait notes, ouhsc.edu/bserdac/dthompso/web/gait/KNMATICS/stride.htm; it does not
 *  say their heights). A stated choice: a rule of thumb, not a measurement of the people in the video; the legs' swing is derived from
 *  it (``figure.ts``), so a different step moves the legs with the ground and no foot slides. */
export const STEP_PER_STATURE = 0.413;

/** A stride is two steps: the left foot lands again. A figure's walk cycle is one stride. */
export const STEPS_PER_STRIDE = 2;

/** Metres the left foot goes between two landings of it, for a person ``heightM`` tall. */
export function strideM(heightM: number): number {
  return STEPS_PER_STRIDE * STEP_PER_STATURE * heightM;
}

/** How much of the full swing a figure's limbs make at ``speed``: none under ``WALKING_MPS`` (it stands), all of it ``GAIT_RAMP_MPS`` above (in between, in
 *  proportion). A person who goes faster takes more strides a second, not longer ones: the phase counts distance over a stride (``strideM``). */
export function gaitScale(speed: number): number {
  return Math.min(1, Math.max(0, (speed - WALKING_MPS) / GAIT_RAMP_MPS));
}

/** A vector shorter than this has no direction: the file's ``up`` and a heading that is not along the ground. Chosen far under any
 *  unit vector's rounding (floats write six digits) and far over zero. */
export const MIN_VECTOR_LENGTH = 1e-6;

const KINDS: ReadonlySet<ObjectKind> = new Set<ObjectKind>(['person', 'car', 'bicycle', 'motorcycle', 'bus', 'truck', 'animal', 'other']);

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isVec3 = (v: unknown): v is Vec3 => Array.isArray(v) && v.length === 3 && v.every(finite);
const isColour = (v: unknown): boolean => isVec3(v) && v.every((c) => c >= 0 && c <= 255);

/** The name of the objects file as a file in the track's folder: no path in it. Null when it is not a plain file name. */
export function objectsFileName(name: unknown): string | null {
  return typeof name === 'string' && /^[\w][\w.-]*$/.test(name) && !name.includes('..') ? name : null;
}

/** The URL of the objects file ``name`` in the folder ``framesUrl`` (``frames.json``'s URL) is in; null when the name is not a plain file name. */
export function objectsUrl(framesUrl: string, name: unknown): string | null {
  const file = objectsFileName(name);
  return file ? framesUrl.slice(0, framesUrl.lastIndexOf('/') + 1) + encodeURIComponent(file) : null;
}

/** The size a thing of each kind takes where the file gives none that can be used (a null or non-positive ``height_m`` or ``width_m``: the server leaves a size out where it could not measure
 *  one): typical of the kind, metres. Stated: a person 1.7 m tall and 0.5 m across, a car 1.5 and 1.8, a bus 3.2 and 2.5, a truck 2.5 and 2.5, a bicycle 1.1 and 0.6, a motorcycle 1.3 and 0.8, an
 *  animal 0.8 and 0.4 and anything else a box of a metre and 0.8. */
export const DEFAULT_SIZE_M: Readonly<Record<ObjectKind, { height_m: number; width_m: number }>> = {
  person: { height_m: 1.7, width_m: 0.5 },
  car: { height_m: 1.5, width_m: 1.8 },
  bus: { height_m: 3.2, width_m: 2.5 },
  truck: { height_m: 2.5, width_m: 2.5 },
  bicycle: { height_m: 1.1, width_m: 0.6 },
  motorcycle: { height_m: 1.3, width_m: 0.8 },
  animal: { height_m: 0.8, width_m: 0.4 },
  other: { height_m: 1, width_m: 0.8 },
};

/**
 * ``objects.json`` as the viewer takes it, read defensively against the contract (docs/live.md, "Things as objects"), because the server's writer is still changing. The file's stage, version,
 * ``up``, ``ground`` and objects list must be right, or it throws what is wrong (a file that is not whole is not drawn, as ``parseTrack``'s). What is wrong inside an object is repaired or
 * left out, and one bad thing does not cost the rest: an unknown kind is ``other``; a height or width that is null, not finite or not positive is the kind's typical (``DEFAULT_SIZE_M``); a
 * length that is not positive is null; a colour that is not three levels of 0 to 255 is null; a sample without a finite time later than the one before, a finite foot and heading or a
 * finite speed is dropped (a missing ``seen`` is not seen); an object with no id of its own or no sample left is dropped. Fields it does not know (``foot_from``, ``cut``, ``range_sd``,
 * ``height_from``) are kept and not read. Returns a new file; ``console.warn`` says once how much was repaired or dropped.
 */
export function parseObjectTracks(json: unknown): ObjectsFile {
  const file = json as Partial<ObjectsFile> | null;
  if (!file || file.stage !== 'objects') throw new Error('The objects file is not an "objects" stage');
  if (!Number.isFinite(file.version)) throw new Error(`The objects file's version is ${file.version}`);
  if (!isVec3(file.up) || Math.hypot(...file.up) < MIN_VECTOR_LENGTH) throw new Error("The objects file's up is not a direction");
  const ground = file.ground as Partial<ObjectsFile['ground']> | undefined;
  if (!ground || !isVec3(ground.point) || !isVec3(ground.normal)) throw new Error("The objects file's ground has no finite point and normal");
  if (!Array.isArray(file.objects)) throw new Error('The objects file has no objects list');
  let repaired = 0;
  let dropped = 0;
  const ids = new Set<number>();
  const objects: TrackObject[] = [];
  for (const raw of file.objects as Partial<TrackObject>[]) {
    if (!raw || typeof raw !== 'object' || !Number.isInteger(raw.id) || ids.has(raw.id as number) || !Array.isArray(raw.samples)) {
      dropped++;
      continue;
    }
    const kind: ObjectKind = KINDS.has(raw.kind as ObjectKind) ? (raw.kind as ObjectKind) : 'other';
    const typical = DEFAULT_SIZE_M[kind];
    const size = (v: unknown, fallback: number) => (finite(v) && v > 0 ? v : fallback);
    const [height_m, width_m] = [size(raw.height_m, typical.height_m), size(raw.width_m, typical.width_m)];
    const length_m = finite(raw.length_m) && raw.length_m > 0 ? raw.length_m : null;
    const colours = raw.colours ? { upper: isColour(raw.colours.upper) ? raw.colours.upper : null, lower: isColour(raw.colours.lower) ? raw.colours.lower : null } : undefined;
    const samples: ObjectSample[] = [];
    let before = Number.NEGATIVE_INFINITY;
    for (const sample of raw.samples as Partial<ObjectSample>[]) {
      if (!sample || !finite(sample.t) || sample.t <= before || !isVec3(sample.foot) || !isVec3(sample.heading) || !finite(sample.speed) || sample.speed < 0) {
        repaired++;
        continue;
      }
      before = sample.t;
      samples.push({ ...(sample as ObjectSample), seen: sample.seen === true });
    }
    if (!samples.length) {
      dropped++;
      continue;
    }
    if (kind !== raw.kind || height_m !== raw.height_m || width_m !== raw.width_m || length_m !== (raw.length_m ?? null) || samples.length !== raw.samples.length) repaired++;
    ids.add(raw.id as number);
    objects.push({ ...(raw as TrackObject), kind, ego: raw.ego === true, height_m, width_m, length_m, ...(colours ? { colours } : {}), samples });
  }
  if (repaired || dropped) console.warn(`The objects file was not as its contract says: ${repaired} things or samples repaired or left out, ${dropped} things dropped.`);
  return { ...(file as ObjectsFile), objects };
}

function normalised(v: readonly number[]): Vec3 | null {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length < MIN_VECTOR_LENGTH ? null : [v[0] / length, v[1] / length, v[2] / length];
}

const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: readonly number[], b: readonly number[]): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** Two unit vectors along the ground, ``e1`` and ``e2 = up x e1``: a heading is the angle from ``e1`` towards ``e2``. ``e1`` is the world axis
 *  that is least along ``up``, made level, so that it is a fixed, well-defined choice for any ``up``. */
export function groundBasis(up: Vec3): { e1: Vec3; e2: Vec3 } {
  const axes: Vec3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const least = axes.reduce((a, b) => (Math.abs(dot(a, up)) <= Math.abs(dot(b, up)) ? a : b));
  const along = dot(least, up);
  const e1 = normalised([least[0] - along * up[0], least[1] - along * up[1], least[2] - along * up[2]]) as Vec3;
  return { e1, e2: cross(up, e1) };
}

/** The angle of ``heading`` in the ground basis, radians in (-pi, pi]; ``fallback`` where it has no direction along the ground. */
function headingAngle(heading: readonly number[], basis: { e1: Vec3; e2: Vec3 }, fallback: number): number {
  const [a, b] = [dot(heading, basis.e1), dot(heading, basis.e2)];
  return Math.hypot(a, b) < MIN_VECTOR_LENGTH ? fallback : Math.atan2(b, a);
}

/** ``to - from`` as the shortest turn, in (-pi, pi]: the two sides of the half turn go the same way (positive). */
export function turnBetween(from: number, to: number): number {
  let turn = (to - from) % (2 * Math.PI);
  if (turn > Math.PI) turn -= 2 * Math.PI;
  else if (turn <= -Math.PI) turn += 2 * Math.PI;
  return turn;
}

/** An object of the file, with what its samples give at once: where each sample's heading points (an angle in the ground basis) and
 *  how far it has walked by each sample. */
export interface PreparedObject extends TrackObject {
  /** Each sample's heading as an angle in the ground basis. A sample with no heading along the ground keeps the one before it (0 at first). */
  angles: Float64Array;
  /** Metres walked along the ground by each sample: 0 at the first; a segment counts while the tracker's speed over it is ``WALKING_MPS`` or
   *  more (``walkedAlong``). */
  walked: Float64Array;
}

/** The file ready to ask: ``objects`` in the file's order, the camera holder among them (``ego``) if there is one. */
export interface ObjectTracks {
  fps: number;
  /** A unit vector pointing away from the ground, in the world. */
  up: Vec3;
  ground: ObjectsFile['ground'];
  basis: { e1: Vec3; e2: Vec3 };
  objects: PreparedObject[];
  ego: PreparedObject | null;
  /** The most objects that exist at one time: what a drawing has to have room for. */
  peakAlive: number;
}

/** How far an object walked over each segment of its samples, summed: along the ground, counting the segments whose mean speed is
 *  ``WALKING_MPS`` or more (the tracker's speed, not the segment's own length over its time: a still person's place wobbles by centimetres,
 *  which at 10 samples a second is a walking pace of its own). ``out[k]`` is the distance at sample ``k``. */
export function walkedAlong(samples: readonly { foot: readonly number[]; speed: number }[], up: Vec3): Float64Array {
  const out = new Float64Array(samples.length);
  for (let k = 1; k < samples.length; k++) {
    const [a, b] = [samples[k - 1], samples[k]];
    const d = [b.foot[0] - a.foot[0], b.foot[1] - a.foot[1], b.foot[2] - a.foot[2]];
    const rise = dot(d, up);
    const along = Math.hypot(d[0] - rise * up[0], d[1] - rise * up[1], d[2] - rise * up[2]);
    out[k] = out[k - 1] + ((a.speed + b.speed) / 2 >= WALKING_MPS ? along : 0);
  }
  return out;
}

/** The file (``parseObjectTracks``) made ready to ask at a time. */
export function prepareObjects(file: ObjectsFile): ObjectTracks {
  const up = normalised(file.up) as Vec3;
  const basis = groundBasis(up);
  const objects: PreparedObject[] = file.objects.map((object) => {
    let last = 0;
    const angles = Float64Array.from(object.samples, (sample) => (last = headingAngle(sample.heading, basis, last)));
    return { ...object, angles, walked: walkedAlong(object.samples, up) };
  });
  // The most alive at once: sweep the first and last times, an object being alive from its first sample to its last (both ends included).
  const edges = objects.flatMap((object) => [[object.samples[0].t - EDGE_EPS_S, 1], [object.samples[object.samples.length - 1].t + EDGE_EPS_S, -1]] as const);
  edges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  let [alive, peakAlive] = [0, 0];
  for (const [, change] of edges) peakAlive = Math.max(peakAlive, (alive += change));
  return { fps: file.fps, up, ground: file.ground, basis, objects, ego: objects.find((object) => object.ego) ?? null, peakAlive };
}

/** An object at a time. */
export interface ObjectState {
  object: PreparedObject;
  /** On the ground, in the world. */
  foot: Vec3;
  /** A unit vector along the ground. */
  heading: Vec3;
  /** Metres a second. */
  speed: number;
  /** False where the place is the tracker's prediction (the sample at or before the time was not a sighting). */
  seen: boolean;
  /** Metres walked by now (``walkedAlong``), and the walk cycle that is: ``walked`` over ``strideM`` of its height. Whole cycles are
   *  the same pose; the phase is not wrapped, so a test can count strides. Only a person walks. */
  walked: number;
  phase: number;
}

/** The first and last times an object has a sample for. */
export const firstTime = (object: TrackObject): number => object.samples[0].t;
export const lastTime = (object: TrackObject): number => object.samples[object.samples.length - 1].t;

/** Whether ``object`` exists at ``t``: from its first sample to its last, ends included. Before and after it is absent. */
export function isAlive(object: TrackObject, t: number): boolean {
  return t >= firstTime(object) - EDGE_EPS_S && t <= lastTime(object) + EDGE_EPS_S;
}

/** The index of the last sample whose time is not after ``t`` (within ``EDGE_EPS_S``); -1 before the first. */
function sampleAt(samples: readonly { t: number }[], t: number): number {
  let [lo, hi] = [0, samples.length];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t + EDGE_EPS_S) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

/**
 * ``object`` at video time ``t``, or null when it is not there (before its first sample or after its last). The foot, the speed and the
 * walked distance are linear between the two samples that the time is between; the heading turns the short way between them in the ground
 * plane (so +179 degrees to -179 passes through 180, not through 0); ``seen`` is that of the sample at or before ``t``.
 */
export function objectAt(tracks: Pick<ObjectTracks, 'up' | 'basis'>, object: PreparedObject, t: number): ObjectState | null {
  if (!isAlive(object, t)) return null;
  const { samples } = object;
  const k = Math.max(0, sampleAt(samples, t));
  const next = Math.min(k + 1, samples.length - 1);
  const [a, b] = [samples[k], samples[next]];
  const f = next === k ? 0 : Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t)));
  const angle = object.angles[k] + f * turnBetween(object.angles[k], object.angles[next]);
  const { e1, e2 } = tracks.basis;
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const walked = object.walked[k] + f * (object.walked[next] - object.walked[k]);
  return {
    object,
    foot: [0, 1, 2].map((axis) => a.foot[axis] + f * (b.foot[axis] - a.foot[axis])) as Vec3,
    heading: [c * e1[0] + s * e2[0], c * e1[1] + s * e2[1], c * e1[2] + s * e2[2]],
    speed: a.speed + f * (b.speed - a.speed),
    seen: a.seen,
    walked,
    phase: walked / strideM(object.height_m),
  };
}

/** The objects that exist at ``t``, in the file's order, with their states. */
export function statesAt(tracks: ObjectTracks, t: number): ObjectState[] {
  const out: ObjectState[] = [];
  for (const object of tracks.objects) {
    const state = objectAt(tracks, object, t);
    if (state) out.push(state);
  }
  return out;
}

/**
 * Whether the file's ``up`` points the way the track's cameras' own up does: the mean over ``frames`` of each camera's image-up
 * direction (minus its ``c2w``'s y column, OpenCV's y being down) is on the same side of the ground as ``up``. A file whose ``up`` points
 * into the ground would hang its figures from the sky; the track is not drawn with objects then. Only the sign is asked: a phone is held
 * the right way up for most of a walk.
 */
export function agreesWithCameras(up: Vec3, frames: readonly Pick<TrackFrame, 'c2w'>[]): boolean {
  const mean: Vec3 = [0, 0, 0];
  for (const { c2w } of frames) for (let axis = 0; axis < 3; axis++) mean[axis] -= c2w[axis][1];
  return dot(mean, up) >= 0;
}
