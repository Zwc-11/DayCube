import type { ObjectKind } from '@daycube/api-client';
import { gaitScale } from './objectTracks';

/**
 * What a thing found in the video is drawn with when it is drawn as a detailed model (``components/live/characterMeshes.ts``; the figures of
 * ``figure.ts`` are the fallback): which model, at what scale, how fast its walk plays, and how its clothes and paint are split. Pure: nothing here
 * imports three.js, so that the unit tests load it alone. The models are in ``public/models`` (``CREDITS.md`` says whose they are and what was done to them).
 */

// ---- People

export type CharacterName = 'male' | 'female';
export const CHARACTER_NAMES: readonly CharacterName[] = ['male', 'female'];

/** Which character a person is drawn with. Nothing in the file says a person's sex, so the choice is the id's parity: a crowd shows both, and the same person
 *  is always the same one. */
export function characterOf(id: number): CharacterName {
  return Math.abs(Math.trunc(id)) % 2 === 0 ? 'male' : 'female';
}

/** What was measured on each character's file (``public/models/characters``), in the file's own metres, at rest (the T-pose): the highest point of the body (its
 *  top, the head's), the lowest (the soles, a little under the origin) and the height of the ``pelvis`` bone over the origin. The glTF's body accessor says 1.8101 m
 *  and 1.7666 m for the first, -0.0095 m and -0.0084 m for the second, and the bone's translation in the rig 0.9491 m and 0.9318 m. */
export const BODY: Readonly<Record<CharacterName, { heightM: number; soleM: number; pelvisM: number }>> = {
  male: { heightM: 1.8101, soleM: -0.0095, pelvisM: 0.9491 },
  female: { heightM: 1.7666, soleM: -0.0084, pelvisM: 0.9318 },
};

/** The animation library's own mannequin (``public/models/characters/motion.glb``, from ``UAL1_Standard.glb``): its ``pelvis`` bone's height at rest (0.9167 m, the bone's
 *  translation), the clip ``Walk_Loop``'s length (1.3333 s, 41 frames at 30 per second) and how far its ``root`` bone goes in that time in ``UAL1_Standard_RM.glb``
 *  (0 to 1.300 m, measured). One cycle is two steps: the left foot lands again. ``Jog_Fwd_Loop`` goes 5.000 m in 0.9333 s (5.4 m/s, a sprint) and is not used. */
export const MOTION = { pelvisM: 0.9167, walkS: 1.3333, walkStrideM: 1.3, idleS: 2.5 } as const;

/** How far a character's feet go on the ground in one cycle of the walk clip, metres: the clip's own stride, scaled with the leg (the pelvis' height, as the
 *  swing of each leg is the same angle) and then with the character's own scale to the person's height. This is the distance one cycle has to cover for no foot to
 *  slide. */
export function walkStrideM(character: CharacterName, heightM: number): number {
  const { heightM: own, pelvisM } = BODY[character];
  return MOTION.walkStrideM * (pelvisM / MOTION.pelvisM) * (heightM / own);
}

/** The scale of a character's model for a person ``heightM`` tall: its head is that high. */
export const scaleFor = (character: CharacterName, heightM: number): number => heightM / BODY[character].heightM;

/** Cycles of the walk clip a second at ``speed`` metres a second: a foot that is on the ground goes back at the speed the person goes forward. */
export function walkCyclesPerSecond(character: CharacterName, heightM: number, speed: number): number {
  return speed / walkStrideM(character, heightM);
}

/** The playback rate of the walk clip at ``speed``: 1 plays it at its own speed (``MOTION.walkS`` for a cycle). It is what an ``AnimationMixer``'s time scale
 *  would be set to, were the clip played as time goes; the layer sets the clip's time from the distance walked instead (``cycleAt``), which is the same thing
 *  added up and is right on a seek, a pause and a speed that changes. */
export function playbackRate(character: CharacterName, heightM: number, speed: number): number {
  return walkCyclesPerSecond(character, heightM, speed) * MOTION.walkS;
}

/** Where the walk clip is, in seconds into it, when the person has walked ``walkedM`` metres along the ground: the cycle's fraction by the distance over the stride. */
export function walkClipTime(character: CharacterName, heightM: number, walkedM: number): number {
  const cycles = walkedM / walkStrideM(character, heightM);
  return (cycles - Math.floor(cycles)) * MOTION.walkS;
}

/** Where the idle clip is at video time ``t``: it breathes as time goes. */
export function idleClipTime(t: number): number {
  const s = t % MOTION.idleS;
  return s < 0 ? s + MOTION.idleS : s;
}

/** The weights of the two clips at ``speed``: the walk by the same ramp that the figures' limbs swing by (``gaitScale``: none under ``WALKING_MPS``, all of it
 *  ``GAIT_RAMP_MPS`` above), the idle the rest, so that a person who starts to walk is cross-faded from standing and not switched. */
export function clipWeights(speed: number): { idle: number; walk: number } {
  const walk = gaitScale(speed);
  return { idle: 1 - walk, walk };
}

/** How many people are drawn as characters at most, the nearest to the camera; the rest, as the figures of ``figure.ts``. Each character is a skinned mesh of some
 *  12 700 triangles with its own skeleton, drawn by one draw call a mesh and posed on the CPU. Measured on the end-to-end crowd of 56 people and a car (``e2e/objects.spec.ts``, the cost test, software
 *  rendering, ms a frame; three runs on a machine whose load varied, so the ratios within a run are what count): figures only 65 to 180; 12 characters 212 to 400, 2.2 to 3.3 times that; 24
 *  characters 364 to 759, about twice 12's extra cost again; 12 with the sun's shadows 286 to 647, 1.35 to 1.6 times 12 without. A character costs some 10 to 20 ms here (a skinned
 *  mesh of 12 700 triangles of its own, posed and drawn for the picture and for the shadow map) and a figure a fraction of one. The nearest dozen are those near enough to show their faces
 *  and clothes; past them a person is a few dozen pixels and the figure is as good. A GPU draws each in well under a millisecond. Stated, with the measurement. */
export const MAX_CHARACTERS = 12;

/** A person that is already a character stays one against a rival at this share of its distance to the camera: the rank of the people by distance changes as the camera
 *  moves, and a person at the cut would otherwise flicker between the character and the figure. Stated: a fifth is more than the camera moves in a frame at walking speed and
 *  small enough that the nearest still win. */
export const KEEP_CHARACTER_BIAS = 0.8;

// ---- Clothes

/** The share of a vertex's skin weights on a part of the body, from 0 to 1, where a part's clothes begin and where they are whole: under the first the vertex is skin,
 *  over the second it is wholly the part's colour, between them the two blend. A vertex between two parts (the waist, where the weights are half and half) has the
 *  two colours half each. Stated: the soft edge hides that the skin weights are smooth. The shader (``characterMeshes.ts``) has the same numbers. */
export const CLOTHES_EDGE: readonly [number, number] = [0.3, 0.7];

export type Rgb = readonly [number, number, number];

/** What a person wears where the file has no colour for it (sRGB, 0-255): a mid grey with a cool cast above and a darker one below, as the figures do. The shoes are
 *  dark whatever the person wears. */
export const DEFAULT_UPPER_SRGB: Rgb = [128, 128, 138];
export const DEFAULT_LOWER_SRGB: Rgb = [74, 74, 84];
export const SHOE_SRGB: Rgb = [40, 40, 44];

const smooth = (x: number): number => {
  const [lo, hi] = CLOTHES_EDGE;
  const f = Math.min(1, Math.max(0, (x - lo) / (hi - lo)));
  return f * f * (3 - 2 * f);
};

/** How much of a body's vertex is each of the clothes and how much is skin, from its ``region`` (the skin weights on the upper body, the lower body and the feet: the
 *  vertex attribute ``_REGION`` of the character files). They add to 1. The body is one material over a skin atlas, so the clothes cannot be separate materials: this
 *  is how the upper and the lower colour are told apart, by the bones that move each vertex. The head, neck and hands have none of the three and stay skin. */
export function clothesWeights(region: Rgb): { upper: number; lower: number; shoes: number; skin: number } {
  let [upper, lower, shoes] = region.map(smooth);
  const covered = upper + lower + shoes;
  if (covered > 1) [upper, lower, shoes] = [upper / covered, lower / covered, shoes / covered];
  return { upper, lower, shoes, skin: Math.max(0, 1 - upper - lower - shoes) };
}

// ---- Vehicles

export type VehicleModel = 'sedan' | 'suv' | 'van' | 'truck' | 'delivery' | 'bus' | 'bicycle';

/** The height from which a car is not a sedan but an SUV, and from which an SUV is a van, metres; and from which a truck is a box truck and not a pickup. Stated, from
 *  typical models: a sedan is 1.4 to 1.5 m tall, an SUV 1.65 to 1.8 m, a van 1.9 to 2.0 m, a pickup 1.8 to 1.9 m, a box truck 2.5 m and more; each is the middle of
 *  the gap between two. */
export const SUV_FROM_HEIGHT_M = 1.55;
export const VAN_FROM_HEIGHT_M = 1.85;
export const BOX_TRUCK_FROM_HEIGHT_M = 2.2;

/** The model that draws a thing of ``kind`` and ``heightM``, or null where there is none (a motorcycle, an animal, anything else: the figure of ``figure.ts``). */
export function vehicleModelFor(kind: ObjectKind, heightM: number): VehicleModel | null {
  switch (kind) {
    case 'car':
      return heightM >= VAN_FROM_HEIGHT_M ? 'van' : heightM >= SUV_FROM_HEIGHT_M ? 'suv' : 'sedan';
    case 'truck':
      return heightM >= BOX_TRUCK_FROM_HEIGHT_M ? 'delivery' : 'truck';
    case 'bus':
      return 'bus';
    case 'bicycle':
      return 'bicycle';
    default:
      return null;
  }
}

/** Where a model's file is, from the folder the viewer is served from. */
export const modelUrl = (base: string, name: CharacterName | VehicleModel | 'motion'): string =>
  `${base}models/${name === 'male' || name === 'female' || name === 'motion' ? 'characters' : 'vehicles'}/${name}.glb`;

/** The scale that makes a model whose own box is ``native`` (width, height, length, metres) the size ``target`` (the same): each axis by its own ratio. */
export function fitScale(native: readonly [number, number, number], target: readonly [number, number, number]): [number, number, number] {
  return [target[0] / native[0], target[1] / native[1], target[2] / native[2]];
}
