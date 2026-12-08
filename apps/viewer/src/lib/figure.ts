import { STEP_PER_STATURE, gaitScale } from './objectTracks';
import type { ObjectKind } from '@daycube/api-client';

/**
 * The shapes that stand for the things found in a video (docs/live.md "Things as objects"): a low-poly person made of capsules and boxes,
 * in proportion to the height measured, that walks when the thing walks; a box with wheels for a car, a bus or a truck; a simple bike; a
 * plain box for the rest. Made by our own code from the numbers below: no model, no third-party asset. They are stand-ins that mark where
 * a thing was, in about the size it was measured; they are not reconstructions of it (nothing here is its face, its clothes' cut, its car's
 * make).
 *
 * Pure: a figure is a list of ``Part`` in its own frame (x to one side, y up, z forward, the origin on the ground under the middle of the
 * feet), which ``partToWorld`` puts at a place in the world. ``components/live/figureMeshes.ts`` draws the parts, instanced.
 */

export type Vec3 = [number, number, number];

/** What a part is coloured by: the thing's upper and lower colours (``TrackObject.colours``), or a colour of the figure's own. */
export type Slot = 'upper' | 'lower' | 'neutral' | 'shoe' | 'wheel';

/** The capsules of a person, each its own shape (a capsule's caps keep their roundness only if it is scaled evenly). */
export type CapsuleName = 'head' | 'upperArm' | 'foreArm' | 'thigh' | 'shank';

/** A part's shape: a capsule (``CAPSULES``), a unit cube, or a cylinder of radius 1 and height 1 along its y axis. */
export type Shape = CapsuleName | 'box' | 'cylinder';

/** One part of a figure. The shape is scaled by ``scale`` in its own axes, turned by ``tilt`` about the figure's x axis (right-handed: a
 *  positive tilt takes the part's y axis towards the figure's front), and its middle put at ``centre``. A cylinder ``lying`` has its axis
 *  along the figure's x axis (a wheel) instead of its y. */
export interface Part {
  shape: Shape;
  slot: Slot;
  centre: Vec3;
  tilt: number;
  scale: Vec3;
  lying?: boolean;
}

// --- A person's proportions, as fractions of stature (H) ---------------------------------------------------------------------------------
// Drillis and Contini (1966, "Body Segment Parameters", New York University) as drawn in Winter, "Biomechanics and Motor Control of Human
// Movement" (4th ed., 2009, fig. 4.1): the heights of the joints over the ground and the lengths between them are fractions of stature, the same
// for any adult within a few percent. The thigh (0.245) and the foot (0.152) were checked here against the table of Plagenhoef et al. (1983),
// which is Drillis and Contini's; the other fractions are as recalled from Winter's figure and were not re-read.

/** The hip joint's height. The ankle's is ``ANKLE_H``: the leg between them is ``THIGH_H + SHANK_H``, so a straight leg stands on the ground. */
export const HIP_H = 0.53;
/** The shoulder's height. */
export const SHOULDER_H = 0.818;
/** The ankle joint's height: the foot's own height. */
export const ANKLE_H = 0.039;
/** Hip to knee, knee to ankle. */
export const THIGH_H = 0.245;
export const SHANK_H = 0.246;
/** Shoulder to elbow, elbow to wrist, wrist to the tip of the fingers. */
export const UPPER_ARM_H = 0.186;
export const FORE_ARM_H = 0.146;
export const HAND_H = 0.108;
/** The foot's length. */
export const FOOT_LENGTH_H = 0.152;
/** Between the shoulder joints (the biacromial breadth). */
export const SHOULDER_BREADTH_H = 0.259;
/** Each hip joint's distance from the middle: the bi-trochanteric breadth of the table is 0.191, so a joint is 0.095 out at the bone; this is
 *  a little inside that, so that the two thighs (``THIGH_RADIUS_H`` across) and the hips' box, which is as wide as they are, are not wider
 *  than the torso. Chosen. */
export const HIP_JOINT_X_H = 0.065;

// Sizes that the table does not give, chosen to look like a person of that height; none of them matters to where the feet or the head are.
/** The head: a capsule from the chin up to the crown, so that its top is at the full height, and its width across. */
export const HEAD_LENGTH_H = 0.15;
export const HEAD_RADIUS_H = 0.05;
/** The torso's box: width, depth, and how far it goes up past the shoulder joint (the base of the neck) and down from the hip joint. */
export const TORSO_WIDTH_H = 0.24;
export const TORSO_DEPTH_H = 0.12;
export const TORSO_ABOVE_SHOULDER_H = 0.025;
export const TORSO_ABOVE_HIP_H = 0.02;
/** The hips' box: height (centred on the hip joints), and depth; its width spans the two thighs. */
export const HIPS_HEIGHT_H = 0.09;
export const HIPS_DEPTH_H = 0.11;
/** The limbs' radii: a capsule is as wide as ``2 x`` this. */
export const UPPER_ARM_RADIUS_H = 0.032;
export const FORE_ARM_RADIUS_H = 0.028;
export const THIGH_RADIUS_H = 0.05;
export const SHANK_RADIUS_H = 0.038;
/** The hand's box: width, and depth. Its length is ``HAND_H``. */
export const HAND_WIDTH_H = 0.04;
export const HAND_DEPTH_H = 0.07;
/** The foot's box: width. Its height is ``ANKLE_H`` and its length ``FOOT_LENGTH_H``, of which this much is behind the ankle (the heel). */
export const FOOT_WIDTH_H = 0.06;
export const HEEL_H = 0.045;

/** Each capsule's radius and total length (end to end, so that neighbouring capsules meet at the joint between them), in ``H``. */
export const CAPSULES: Readonly<Record<CapsuleName, { radiusH: number; lengthH: number }>> = {
  head: { radiusH: HEAD_RADIUS_H, lengthH: HEAD_LENGTH_H },
  upperArm: { radiusH: UPPER_ARM_RADIUS_H, lengthH: UPPER_ARM_H },
  foreArm: { radiusH: FORE_ARM_RADIUS_H, lengthH: FORE_ARM_H },
  thigh: { radiusH: THIGH_RADIUS_H, lengthH: THIGH_H },
  shank: { radiusH: SHANK_RADIUS_H, lengthH: SHANK_H },
};

// --- The walk cycle ---------------------------------------------------------------------------------------------------------------------
// One cycle is one stride: both legs step once. The legs swing as sines (phase 0 and a half apart), the arms against the legs; the pelvis
// takes the height at which the lower foot is on the ground, so the walk bobs by the geometry and no foot sinks or floats.

/** The leg from hip to ankle, as a fraction of stature: a straight leg. The foot is kept flat, so what moves along the ground is the ankle. */
export const LEG_H = THIGH_H + SHANK_H;

/** How far a thigh swings either side of the vertical, radians, so that the two ankles are ``STEP_PER_STATURE`` apart when both feet are on the
 *  ground (both legs straight, one forward and one back): ``2 x leg x sin(swing)`` is the step. Derived, not tuned: with a shorter swing a foot
 *  would slide back along the ground faster than the body goes forward, with a longer one the feet would run ahead of it (about 25 degrees at the
 *  step's 0.413). */
export const HIP_SWING_RAD = Math.asin(STEP_PER_STATURE / (2 * LEG_H));

/** The knee's bend at its most, in the swing of a leg, radians: 60 degrees. Gait texts give 60 to 70 degrees at a comfortable pace;
 *  the low end, so that the foot clears the ground by the way of a flat foot. Zero while the leg is in stance. */
export const KNEE_FLEX_RAD = Math.PI / 3;

/** How far an arm swings either side of the vertical, radians, against the leg on its side: 20 degrees. A stated choice in the
 *  range that gait texts give for a comfortable pace (15 to 25 degrees). */
export const ARM_SWING_RAD = Math.PI / 9;

/** The elbow's bend with the arm back, and what it bends more by with the arm at its furthest forward: 20 degrees and 20 degrees more. A
 *  stated choice: a relaxed arm hangs a little bent and bends further as it comes forward. Zero when standing (the arm hangs straight). */
export const ELBOW_REST_RAD = Math.PI / 9;
export const ELBOW_SWING_RAD = Math.PI / 9;

/** The angles of a walking figure's joints at one time, radians, left then right. Positive swings the limb forward of the vertical. */
export interface Pose {
  thigh: [number, number];
  /** The knee's bend: the shank swings back of the thigh by this much. */
  knee: [number, number];
  arm: [number, number];
  /** The elbow's bend: the forearm swings forward of the upper arm by this much. */
  elbow: [number, number];
}

/** A standing figure: every limb hangs. */
export const STANDING: Pose = { thigh: [0, 0], knee: [0, 0], arm: [0, 0], elbow: [0, 0] };

/**
 * The pose at ``phase`` (cycles of a stride, not wrapped) with its limbs swinging by ``scale`` of their full amount (``gaitScale`` of the
 * speed: 0 stands). The left thigh is at ``sin`` of the phase, the right half a cycle behind; a knee bends while its thigh swings forward
 * (the swing), most as the thigh passes the vertical; an arm swings against the thigh on its side.
 */
export function walkPose(phase: number, scale: number): Pose {
  if (!(scale > 0)) return STANDING;
  const angles = [2 * Math.PI * phase, 2 * Math.PI * phase + Math.PI];
  const side = (k: 0 | 1) => {
    const [s, c] = [Math.sin(angles[k]), Math.cos(angles[k])];
    const arm = -ARM_SWING_RAD * s * scale;
    return { thigh: HIP_SWING_RAD * s * scale, knee: KNEE_FLEX_RAD * Math.max(0, c) * scale, arm, elbow: (ELBOW_REST_RAD + ELBOW_SWING_RAD * Math.max(0, -s)) * scale };
  };
  const [l, r] = [side(0), side(1)];
  return { thigh: [l.thigh, r.thigh], knee: [l.knee, r.knee], arm: [l.arm, r.arm], elbow: [l.elbow, r.elbow] };
}

/** The pose of a person at ``phase`` going ``speed`` metres a second. */
export const poseOf = (phase: number, speed: number): Pose => walkPose(phase, gaitScale(speed));

const limbEnd = (from: Vec3, angle: number, length: number): Vec3 => [from[0], from[1] - length * Math.cos(angle), from[2] + length * Math.sin(angle)];
const limbMiddle = (from: Vec3, angle: number, length: number): Vec3 => limbEnd(from, angle, length / 2);

/**
 * The parts of a person ``heightM`` tall in ``pose``: head, torso, hips, two upper arms, forearms, hands, thighs, shanks and feet (15).
 * Standing, the head's top is at ``heightM`` and the soles on the ground; walking, the pelvis is lowered by as much as the swing shortens
 * the legs, so the lower foot is on the ground.
 */
export function figureParts(heightM: number, pose: Pose = STANDING): Part[] {
  const H = heightM;
  const evenly: Vec3 = [H, H, H];
  const hip = (side: 0 | 1): Vec3 => [(side ? -1 : 1) * HIP_JOINT_X_H * H, HIP_H * H, 0];
  const shoulder = (side: 0 | 1): Vec3 => [(side ? -1 : 1) * (SHOULDER_BREADTH_H / 2) * H, SHOULDER_H * H, 0];

  // The legs at the pelvis' standing height, to find how far the pelvis comes down to put the lower foot on the ground.
  const legs = ([0, 1] as const).map((side) => {
    const thighAngle = pose.thigh[side];
    const knee = limbEnd(hip(side), thighAngle, THIGH_H * H);
    const shankAngle = thighAngle - pose.knee[side];
    const ankle = limbEnd(knee, shankAngle, SHANK_H * H);
    return { thighAngle, knee, shankAngle, ankle };
  });
  const lift = 0 - Math.min(...legs.map((leg) => leg.ankle[1] - ANKLE_H * H));
  const up = (p: Vec3): Vec3 => [p[0], p[1] + lift, p[2]];

  const parts: Part[] = [];
  const capsule = (shape: CapsuleName, slot: Slot, centre: Vec3, angle: number) => parts.push({ shape, slot, centre: up(centre), tilt: -angle, scale: evenly });
  const box = (slot: Slot, centre: Vec3, size: Vec3, tilt = 0) => parts.push({ shape: 'box', slot, centre: up(centre), tilt, scale: size });

  parts.push({ shape: 'head', slot: 'neutral', centre: [0, (1 - HEAD_LENGTH_H / 2) * H + lift, 0], tilt: 0, scale: evenly });
  const [torsoLow, torsoHigh] = [(HIP_H + TORSO_ABOVE_HIP_H) * H, (SHOULDER_H + TORSO_ABOVE_SHOULDER_H) * H];
  box('upper', [0, (torsoLow + torsoHigh) / 2, 0], [TORSO_WIDTH_H * H, torsoHigh - torsoLow, TORSO_DEPTH_H * H]);
  box('lower', [0, HIP_H * H, 0], [2 * (HIP_JOINT_X_H + THIGH_RADIUS_H) * H, HIPS_HEIGHT_H * H, HIPS_DEPTH_H * H]);

  for (const side of [0, 1] as const) {
    const leg = legs[side];
    capsule('thigh', 'lower', limbMiddle(hip(side), leg.thighAngle, THIGH_H * H), leg.thighAngle);
    capsule('shank', 'lower', limbMiddle(leg.knee, leg.shankAngle, SHANK_H * H), leg.shankAngle);
    const [ankle, flat] = [leg.ankle, ANKLE_H * H];
    box('shoe', [ankle[0], ankle[1] - flat / 2, ankle[2] + (FOOT_LENGTH_H / 2 - HEEL_H) * H], [FOOT_WIDTH_H * H, flat, FOOT_LENGTH_H * H]);

    const armAngle = pose.arm[side];
    const elbow = limbEnd(shoulder(side), armAngle, UPPER_ARM_H * H);
    const foreAngle = armAngle + pose.elbow[side];
    const wrist = limbEnd(elbow, foreAngle, FORE_ARM_H * H);
    capsule('upperArm', 'upper', limbMiddle(shoulder(side), armAngle, UPPER_ARM_H * H), armAngle);
    capsule('foreArm', 'upper', limbMiddle(elbow, foreAngle, FORE_ARM_H * H), foreAngle);
    box('neutral', limbMiddle(wrist, foreAngle, HAND_H * H), [HAND_WIDTH_H * H, HAND_H * H, HAND_DEPTH_H * H], -foreAngle);
  }
  return parts;
}

// --- Vehicles, bikes and the rest ---------------------------------------------------------------------------------------------------------

/** What a thing measures, metres (``TrackObject``'s sizes; ``length_m`` null where the file has none). */
export interface Size {
  height_m: number;
  width_m: number;
  length_m: number | null;
}

/** A vehicle's length where the file gives none: a stated choice of what each is typically, metres. A mid-size car is 4.4 to 4.7 m long; a 40-foot
 *  transit bus 12.2 m; a box truck 7 m; a motorcycle 2.1 m; an adult bicycle 1.75 m. An animal or anything else takes its width (a square
 *  footprint). */
export const TYPICAL_LENGTH_M: Readonly<Partial<Record<ObjectKind, number>>> = { car: 4.5, bus: 12, truck: 7, motorcycle: 2.1, bicycle: 1.75 };

/** The wheels' radius and width by kind, metres: a car's 205/55 R16 tyre is 0.32 m in radius and 0.21 m wide (0.33 and 0.22 here); a bus' or truck's 295/80 R22.5
 *  is 0.52 m and 0.30 m (0.5); a motorcycle's 17-inch wheel with tyre 0.30 m and 0.15 m; a bicycle's 700c wheel 0.34 m and 0.04 m. */
export const WHEELS: Readonly<Partial<Record<ObjectKind, { radiusM: number; widthM: number }>>> = {
  car: { radiusM: 0.33, widthM: 0.22 },
  bus: { radiusM: 0.5, widthM: 0.3 },
  truck: { radiusM: 0.5, widthM: 0.3 },
  motorcycle: { radiusM: 0.3, widthM: 0.15 },
  bicycle: { radiusM: 0.34, widthM: 0.04 },
};

/** Wheelbase over length, a stated choice from typical vehicles: a car's 2.7 m of 4.5 m is 0.6; a bus' 6 m of 12 m is 0.5. */
export const WHEELBASE_PER_LENGTH: Readonly<Partial<Record<ObjectKind, number>>> = { car: 0.6, bus: 0.5, truck: 0.6 };

/** No wheel is taller than this share of a thing's height in radius (80 % across): a small or mis-measured thing keeps its wheels in scale. */
export const WHEEL_MAX_PER_HEIGHT = 0.4;

/** A vehicle's body starts this many wheel radii off the ground (a car's 0.33 m wheel under a body 0.16 m up: its ground clearance and arches). */
export const BODY_BOTTOM_PER_WHEEL = 0.5;

/** A vehicle's body is narrower than the vehicle by this many wheel widths, so that the wheels' outer faces stand proud of its sides. They
 *  would otherwise lie in the same plane, and the two fight for the pixels. A quarter of a wheel's width shows on each side. */
export const BODY_INSET_WHEELS = 0.5;

/** A bike's frame: the tube's thickness, the handlebar's width, and the heights of the top tube and the saddle as shares of its height. Stated
 *  choices that read as a bike (a bicycle's handlebar is 0.55 m across, a motorcycle's 0.8 m; its engine block is 0.3 m wide). */
export const BIKE = {
  tubeM: 0.04,
  handlebarM: { bicycle: 0.55, motorcycle: 0.8 },
  engineM: 0.3,
  topTubeH: 0.7,
  saddleH: 0.8,
} as const;

/** The thing's length: the file's, else its kind's typical, else its width. */
export function lengthOf(kind: ObjectKind, size: Size): number {
  return size.length_m ?? TYPICAL_LENGTH_M[kind] ?? size.width_m;
}

/** A plain box, the thing's own size: ``length`` along its heading, ``width`` across, ``height`` up. */
export function boxParts(size: Size, kind: ObjectKind): Part[] {
  const length = lengthOf(kind, size);
  return [{ shape: 'box', slot: 'upper', centre: [0, size.height_m / 2, 0], tilt: 0, scale: [size.width_m, size.height_m, length] }];
}

const wheel = (kind: ObjectKind, size: Size, x: number, z: number): Part => {
  const { radiusM, widthM } = WHEELS[kind] as { radiusM: number; widthM: number };
  const r = Math.min(radiusM, WHEEL_MAX_PER_HEIGHT * size.height_m);
  return { shape: 'cylinder', slot: 'wheel', centre: [x, r, z], tilt: 0, scale: [r, widthM, r], lying: true };
};

/** A car, bus or truck: a box of the measured size on four wheels. */
export function vehicleParts(kind: ObjectKind, size: Size): Part[] {
  const length = lengthOf(kind, size);
  const { radiusM, widthM } = WHEELS[kind] as { radiusM: number; widthM: number };
  const r = Math.min(radiusM, WHEEL_MAX_PER_HEIGHT * size.height_m);
  const bottom = BODY_BOTTOM_PER_WHEEL * r;
  const base = (WHEELBASE_PER_LENGTH[kind] ?? 0.6) * length;
  const across = size.width_m / 2 - widthM / 2;
  const parts: Part[] = [
    { shape: 'box', slot: 'upper', centre: [0, (bottom + size.height_m) / 2, 0], tilt: 0, scale: [size.width_m - BODY_INSET_WHEELS * widthM, size.height_m - bottom, length] },
  ];
  for (const x of [-across, across]) for (const z of [-base / 2, base / 2]) parts.push(wheel(kind, size, x, z));
  return parts;
}

/** A bicycle or a motorcycle: two wheels, a top tube between their hubs, a fork and a seat post, a handlebar, a saddle; a motorcycle has an engine block between the wheels. */
export function bikeParts(kind: 'bicycle' | 'motorcycle', size: Size): Part[] {
  const length = lengthOf(kind, size);
  const H = size.height_m;
  const { radiusM } = WHEELS[kind] as { radiusM: number };
  const r = Math.min(radiusM, WHEEL_MAX_PER_HEIGHT * H);
  const hub = Math.max(length / 2 - r, r); // two wheels never overlap
  const tube = BIKE.tubeM;
  const [rear, front] = [-hub, hub];
  const post = (z: number, top: number): Part => ({ shape: 'box', slot: 'upper', centre: [0, (r + top) / 2, z], tilt: 0, scale: [tube, top - r, tube] });
  const topTube = BIKE.topTubeH * H;
  const parts: Part[] = [
    wheel(kind, size, 0, rear),
    wheel(kind, size, 0, front),
    { shape: 'box', slot: 'upper', centre: [0, topTube, (rear + front) / 2], tilt: 0, scale: [tube, tube, front - rear] },
    post(rear * 0.5, BIKE.saddleH * H),
    post(front, H),
    { shape: 'box', slot: 'upper', centre: [0, H - tube / 2, front], tilt: 0, scale: [BIKE.handlebarM[kind], tube, tube] }, // its top is the bike's height
    { shape: 'box', slot: 'lower', centre: [0, BIKE.saddleH * H, rear * 0.5], tilt: 0, scale: [tube * 2, tube, tube * 6] },
  ];
  if (kind === 'motorcycle') parts.push({ shape: 'box', slot: 'upper', centre: [0, (r + topTube) / 2, 0], tilt: 0, scale: [BIKE.engineM, topTube - r, (front - rear) / 3] });
  return parts;
}

/** The parts of ``kind`` of this ``size``; a person's are ``figureParts``, taken here at ``pose`` (standing if none). */
export function partsOf(kind: ObjectKind, size: Size, pose: Pose = STANDING): Part[] {
  switch (kind) {
    case 'person':
      return figureParts(size.height_m, pose);
    case 'car':
    case 'bus':
    case 'truck':
      return vehicleParts(kind, size);
    case 'bicycle':
    case 'motorcycle':
      return bikeParts(kind, size);
    default:
      return boxParts(size, kind);
  }
}

/** The lowest and highest point of ``parts``, metres over the ground, by the parts' own extents. A capsule counts its caps; a tilted box its corners. */
export function verticalExtent(parts: readonly Part[]): { low: number; high: number } {
  let [low, high] = [Infinity, -Infinity];
  for (const part of parts) {
    const [sx, sy, sz] = part.scale;
    const [c, s] = [Math.abs(Math.cos(part.tilt)), Math.abs(Math.sin(part.tilt))];
    let half: number;
    if (part.shape === 'box') half = (sy * c + sz * s) / 2;
    else if (part.shape === 'cylinder') half = part.lying ? Math.max(sx, sz) : (sy * c) / 2 + sx * s;
    else {
      const { radiusH, lengthH } = CAPSULES[part.shape];
      half = ((lengthH / 2 - radiusH) * c + radiusH) * sy;
    }
    low = Math.min(low, part.centre[1] - half);
    high = Math.max(high, part.centre[1] + half);
  }
  return { low, high };
}

/** A figure's axes in the world: ``right`` x ``up`` = ``forward``'s own: ``right = up x forward``. */
export interface Basis {
  right: Vec3;
  up: Vec3;
  forward: Vec3;
}

/** The basis of a thing standing on ground whose normal is ``up`` (unit) and facing ``heading`` (unit, along the ground). */
export function basisOf(up: Vec3, heading: Vec3): Basis {
  return { right: [up[1] * heading[2] - up[2] * heading[1], up[2] * heading[0] - up[0] * heading[2], up[0] * heading[1] - up[1] * heading[0]], up, forward: heading };
}

/**
 * ``part`` at ``foot`` in ``basis``, as a column-major 4x4 (three.js's ``Matrix4`` order) written into ``out`` at ``at``: the shape scaled, turned
 * by ``tilt`` about the figure's x axis (and laid down if ``lying``), then its centre put in the figure's frame and the figure in the world.
 */
export function partToWorld(part: Part, basis: Basis, foot: Vec3, out: Float32Array | number[], at = 0): void {
  const [c, s] = [Math.cos(part.tilt), Math.sin(part.tilt)];
  // The part's own axes in the figure's frame: a lying cylinder has its y along the figure's x (and the other two turned with it).
  const axes: Vec3[] = part.lying ? [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const world = (v: Vec3): Vec3 => [0, 1, 2].map((k) => basis.right[k] * v[0] + basis.up[k] * v[1] + basis.forward[k] * v[2]) as Vec3;
  for (let column = 0; column < 3; column++) {
    const [x, y, z] = axes[column];
    const turned: Vec3 = [x, y * c - z * s, y * s + z * c];
    const w = world(turned);
    for (let k = 0; k < 3; k++) out[at + 4 * column + k] = w[k] * part.scale[column];
    out[at + 4 * column + 3] = 0;
  }
  const centre = world(part.centre);
  for (let k = 0; k < 3; k++) out[at + 12 + k] = foot[k] + centre[k];
  out[at + 15] = 1;
}
