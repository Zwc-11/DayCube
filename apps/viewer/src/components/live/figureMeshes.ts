import {
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  CapsuleGeometry,
  Color,
  type Camera,
  CylinderGeometry,
  DirectionalLight,
  DynamicDrawUsage,
  Group,
  HemisphereLight,
  InstancedMesh,
  Material,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  Vector3,
} from 'three';
import { CAPSULES, type Basis, type Part, type Shape, type Slot, type Vec3, partToWorld } from '../../lib/figure';

/**
 * The three.js side of the figures (``lib/figure.ts`` says what they are made of): every part of every figure is an instance of one of seven
 * shared shapes, so that fifty people are some twenty draw calls and not a thousand. Parts are lit (Lambert) by a hemisphere of light and a
 * key light that follows the camera, so that a figure reads as a solid from any side; a thing the tracker only predicted is drawn through
 * a veil; each stands on a soft shadow, a blurred disc on the ground.
 *
 * The set is filled each time something changes: ``begin``, ``add`` for every figure that is shown, ``end``.
 */

/** How much of a predicted, unseen sample's object shows: it is the tracker's guess, so it reads as one, and is still legible (a stated choice). */
export const PREDICTED_OPACITY = 0.45;

/** A light of this intensity lights a surface facing it to its own colour: three.js (physically based units) divides a diffuse colour by pi. */
const FULL_LIGHT = Math.PI;
/** The sky's light and the key's, as shares of ``FULL_LIGHT``: together a surface facing the camera comes out at about its colour (0.6 x
 *  the hemisphere's mean of sky and ground 0.85, plus 0.5 x the key's cosine of 0.85 = 0.94), a side or a top a little under or over, a
 *  face turned from the light about half. Chosen so that a figure's colour is readable in the picture; the end-to-end test measures it. */
const HEMISPHERE_SHARE = 0.6;
const KEY_SHARE = 0.5;
/** The camera's key light when there is a sun (``shadowRig.ts``'s ``SUN_SHARE``, 0.35, with it makes the same 0.6 of the two): a second light that follows the camera keeps a
 *  figure that the sun does not reach readable from any side, as a hemisphere alone would not. */
export const KEY_SHARE_WITH_SUN = 0.25;
/** The ground's light as a share of the sky's: it is the light the floor throws back up, a little duller than the sky, which makes the underside
 *  of a limb darker than its top, as the key does for its far side. */
const GROUND_LIGHT = 0.7;
/** The key light stands this many metres over the camera, looking along where the camera does: its light comes from over the viewer's head
 *  (the direction, not the distance, matters to a directional light), tilted down by about 45 degrees for a level camera. */
const KEY_RISE_M = 1;

/** A capsule's caps are this many segments, and its round this many faces: a low-poly person (the faceting is the style). */
const CAP_SEGMENTS = 2;
const RADIAL_SEGMENTS = 8;

/** The most parts of one shape that a single thing has (a person has 6 boxes: torso, hips, two hands, two feet; a motorcycle 6 boxes and 2
 *  wheels; a car 1 box and 4 wheels), so that a set has room for ``capacity`` things alive at once. */
const MOST_PARTS: Readonly<Record<Shape, number>> = { head: 1, upperArm: 2, foreArm: 2, thigh: 2, shank: 2, box: 8, cylinder: 4 };

/** The colours of the parts that are not the thing's own (sRGB, 0-255): a neutral light grey for a head and hands (no skin tone is implied: these
 *  are stand-ins, not likenesses), dark for shoes, tyres. */
const SLOT_COLOURS: Readonly<Record<'neutral' | 'shoe' | 'wheel', Vec3>> = { neutral: [196, 196, 196], shoe: [40, 40, 44], wheel: [34, 34, 38] };
/** What a thing is coloured by where the file has no colour for it (sRGB): a mid grey with a cool cast, and a darker one for its lower half. */
const DEFAULT_UPPER: Vec3 = [128, 128, 138];
const DEFAULT_LOWER: Vec3 = [74, 74, 84];

/** The shadow's opacity under a thing, and how far over the ground it lies in metres: a hand's breadth is enough that it is not in the floor's own
 *  plane, small enough that nothing seems to float over it. */
const SHADOW_OPACITY = 0.5;
const SHADOW_LIFT_M = 0.02;
/** A person's shadow is this many heights across (0.7 m for 1.75 m, a body's width with the swing of its arms). Another thing's is its own width and length, times
 *  ``SHADOW_PAD``: a little wider than itself, so that it shows round it. */
export const SHADOW_PERSON_PER_HEIGHT = 0.4;
export const SHADOW_PAD = 1.3;
/** The shadow's texture: a disc of this many pixels across, black at its middle and clear at its edge, between a flat middle and its edge (the blur). */
const SHADOW_TEXTURE_PX = 64;
const SHADOW_FLAT_SHARE = 0.25;

/** The colour of a part. ``upper`` and ``lower`` are the thing's own, sRGB 0-255; a ``null`` takes the default. */
export interface Colours {
  upper: Vec3 | null;
  lower: Vec3 | null;
}

const colourOf = (slot: Slot, own: Colours): Vec3 => (slot === 'upper' ? own.upper ?? DEFAULT_UPPER : slot === 'lower' ? own.lower ?? DEFAULT_LOWER : SLOT_COLOURS[slot]);

const paint = (target: Color, rgb: readonly number[]): Color => target.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, SRGBColorSpace);

function geometryOf(shape: Shape): BufferGeometry {
  if (shape === 'box') return new BoxGeometry(1, 1, 1);
  if (shape === 'cylinder') return new CylinderGeometry(1, 1, 1, RADIAL_SEGMENTS);
  const { radiusH, lengthH } = CAPSULES[shape];
  return new CapsuleGeometry(radiusH, Math.max(0, lengthH - 2 * radiusH), CAP_SEGMENTS, RADIAL_SEGMENTS);
}

const SHAPES = Object.keys(MOST_PARTS) as Shape[];

/** A disc, black in the middle and clear at its edge, as an alpha texture: the shadow's blur. */
function shadowTexture(): CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SHADOW_TEXTURE_PX;
  const g = canvas.getContext('2d') as CanvasRenderingContext2D;
  const half = SHADOW_TEXTURE_PX / 2;
  const disc = g.createRadialGradient(half, half, half * SHADOW_FLAT_SHARE, half, half, half);
  disc.addColorStop(0, 'rgba(0,0,0,1)');
  disc.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = disc;
  g.fillRect(0, 0, SHADOW_TEXTURE_PX, SHADOW_TEXTURE_PX);
  return new CanvasTexture(canvas);
}

interface Slotted {
  mesh: InstancedMesh;
  /** Instances written since ``begin``. */
  used: number;
  room: number;
}

const THREE_UP = new Vector3();
const THREE_AT = new Vector3();
const THREE_FORWARD = new Vector3();

export class FigureSet {
  readonly group = new Group();
  private readonly shapes = [new Map<Shape, Slotted>(), new Map<Shape, Slotted>()]; // seen, predicted
  private readonly shadows: [Slotted, Slotted];
  private readonly geometries = new Map<Shape, BufferGeometry>();
  private readonly disposables: { dispose: () => void }[] = [];
  private readonly hemisphere: HemisphereLight;
  private readonly key: DirectionalLight;
  private readonly paintbox = new Color();
  private readonly lift: Vec3;

  /** Whether the shadow discs on the ground are drawn: not when a sun's shadows fall on a receiver instead (``setDiscs``). */
  private discs = true;

  /** ``capacity``: the most things alive at once. ``up``: the world's unit up (the ground's normal). ``withSun``: a sun lights the scene too (``shadowRig.ts``), so
   *  the camera's key light is the dimmer of the two. */
  constructor(capacity: number, private readonly up: Vec3, withSun = false) {
    const room = Math.max(1, capacity);
    this.lift = [up[0] * SHADOW_LIFT_M, up[1] * SHADOW_LIFT_M, up[2] * SHADOW_LIFT_M];
    for (const shape of SHAPES) {
      const geometry = geometryOf(shape);
      this.geometries.set(shape, geometry);
      this.disposables.push(geometry);
      [false, true].forEach((ghost, k) => {
        const material = new MeshLambertMaterial(ghost ? { transparent: true, opacity: PREDICTED_OPACITY, depthWrite: false } : {});
        this.disposables.push(material);
        this.shapes[k].set(shape, this.instanced(geometry, material, room * MOST_PARTS[shape], true, true));
      });
    }
    const flat = new PlaneGeometry(1, 1).rotateX(-Math.PI / 2); // lies in the ground's plane, face up
    const texture = shadowTexture();
    this.disposables.push(flat, texture);
    const shadow = (opacity: number): Slotted => {
      const material = new MeshBasicMaterial({ map: texture, color: 0x000000, transparent: true, opacity, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
      this.disposables.push(material);
      return this.instanced(flat, material, room, false);
    };
    this.shadows = [shadow(SHADOW_OPACITY), shadow(SHADOW_OPACITY * PREDICTED_OPACITY)];
    this.hemisphere = new HemisphereLight(0xffffff, new Color().setScalar(GROUND_LIGHT), HEMISPHERE_SHARE * FULL_LIGHT);
    this.hemisphere.position.set(...up);
    this.key = new DirectionalLight(0xffffff, (withSun ? KEY_SHARE_WITH_SUN : KEY_SHARE) * FULL_LIGHT);
    this.key.position.set(up[0], up[1], up[2]);
    this.group.add(this.hemisphere, this.key, this.key.target);
  }

  private instanced(geometry: BufferGeometry, material: Material, room: number, coloured = true, casts = false): Slotted {
    const mesh = new InstancedMesh(geometry, material, room);
    mesh.castShadow = casts;
    mesh.instanceMatrix.setUsage(DynamicDrawUsage);
    if (coloured) mesh.setColorAt(0, this.paintbox.setRGB(1, 1, 1)); // makes the colour buffer; each instance is painted when it is added
    mesh.count = 0;
    mesh.frustumCulled = false; // its bounds are those of one instance at the origin
    this.group.add(mesh);
    this.disposables.push(mesh);
    return { mesh, used: 0, room };
  }

  /** Aims the key light along where ``camera`` looks, from over its head. */
  aim(camera: Camera): void {
    camera.getWorldPosition(THREE_AT);
    camera.getWorldDirection(THREE_FORWARD);
    THREE_UP.set(...this.up).multiplyScalar(KEY_RISE_M);
    this.key.position.copy(THREE_AT).add(THREE_UP);
    this.key.target.position.copy(THREE_AT).add(THREE_FORWARD);
    this.key.target.updateMatrixWorld();
  }

  /** The ground discs under the figures on or off: off where a sun's shadows are drawn (they would be a second shadow). */
  setDiscs(on: boolean): void {
    this.discs = on;
  }

  /** Starts a new fill: nothing is shown until ``add``. */
  begin(): void {
    for (const set of this.shapes) for (const slotted of set.values()) slotted.used = 0;
    for (const slotted of this.shadows) slotted.used = 0;
  }

  /** Shows one thing: its ``parts`` at ``foot`` in ``basis``, in ``colours``; ``ghost`` for a predicted one. ``shadow`` is its footprint's width and length, metres. */
  add(parts: readonly Part[], basis: Basis, foot: Vec3, colours: Colours, ghost: boolean, shadow: readonly [number, number]): void {
    const set = this.shapes[ghost ? 1 : 0];
    for (const part of parts) {
      const slotted = set.get(part.shape) as Slotted;
      if (slotted.used >= slotted.room) continue;
      partToWorld(part, basis, foot, slotted.mesh.instanceMatrix.array as Float32Array, 16 * slotted.used);
      slotted.mesh.setColorAt(slotted.used, paint(this.paintbox, colourOf(part.slot, colours)));
      slotted.used++;
    }
    const disc = this.shadows[ghost ? 1 : 0];
    if (disc.used < disc.room) {
      const flat: Part = { shape: 'box', slot: 'neutral', centre: [0, 0, 0], tilt: 0, scale: [shadow[0], 1, shadow[1]] };
      partToWorld(flat, basis, [foot[0] + this.lift[0], foot[1] + this.lift[1], foot[2] + this.lift[2]], disc.mesh.instanceMatrix.array as Float32Array, 16 * disc.used);
      disc.used++;
    }
  }

  /** Ends the fill: what was added is what is drawn. Returns how many parts that is. */
  end(): number {
    let parts = 0;
    const done = (slotted: Slotted, shown = true) => {
      slotted.mesh.count = slotted.used;
      slotted.mesh.visible = slotted.used > 0 && shown;
      slotted.mesh.instanceMatrix.needsUpdate = true;
      if (slotted.mesh.instanceColor) slotted.mesh.instanceColor.needsUpdate = true;
    };
    for (const set of this.shapes) {
      for (const slotted of set.values()) {
        done(slotted);
        parts += slotted.used;
      }
    }
    for (const slotted of this.shadows) done(slotted, this.discs);
    return parts;
  }

  dispose(): void {
    this.group.removeFromParent();
    for (const item of this.disposables) item.dispose();
    this.disposables.length = 0;
  }
}
