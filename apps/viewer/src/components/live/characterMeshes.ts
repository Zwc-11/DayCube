import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  AnimationClip,
  AnimationMixer,
  type AnimationAction,
  Box3,
  Color,
  Group,
  type Material,
  Matrix4,
  Mesh,
  MeshLambertMaterial,
  type Object3D,
  SRGBColorSpace,
  type SkinnedMesh,
  Vector3,
  type WebGLProgramParametersWithUniforms,
} from 'three';
import {
  BODY,
  CLOTHES_EDGE,
  type CharacterName,
  DEFAULT_LOWER_SRGB,
  DEFAULT_UPPER_SRGB,
  MOTION,
  type Rgb,
  SHOE_SRGB,
  type VehicleModel,
  clipWeights,
  fitScale,
  idleClipTime,
  modelUrl,
  scaleFor,
  walkClipTime,
} from '../../lib/characters';
import type { Basis, Vec3 } from '../../lib/figure';
import type { Caster } from '../../lib/shadowFit';

/**
 * The detailed models of the things found in the video (``lib/characters.ts`` says which and how big; ``public/models/CREDITS.md`` whose they are): a person is one of
 * two rigged characters walking or standing by clips of the animation library, a car, bus or bicycle a low-poly model; all are lit, tinted from the colours the
 * file measured, and cast shadows. A model that cannot be loaded is not here: ``ObjectLayer`` draws the figure of ``figure.ts`` for that thing instead, and says so
 * once.
 *
 * The models load when the first thing that needs one is drawn, each by itself (a scan with no bus never fetches the bus), with three.js's glTF loader and the meshopt
 * decoder from its examples.
 */

/** How much of a predicted, unseen thing's model shows (the figures' ``PREDICTED_OPACITY``, repeated here so that this module does not import the instanced set). */
export const MODEL_PREDICTED_OPACITY = 0.45;

const paintRgb = (target: Color, rgb: Rgb): Color => target.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, SRGBColorSpace);

// ---- Materials

/** Gives ``material`` a tint by region (a character's body) or by paint (a car's): the diffuse colour of a vertex is its texel's, or, where the model says so, a colour
 *  of the file's: the skin weights' region picks upper, lower, shoes or skin (``clothesWeights``, the same numbers); a paint vertex takes the tint, shaded by the
 *  texel's own luminance over the swatch's (``_paint`` holds the reciprocal of that, baked into the file). */
const CLOTHES_VERT = `
attribute vec3 _region;
varying vec3 vRegion;
`;
const CLOTHES_FRAG = `
uniform vec3 uUpper;
uniform vec3 uLower;
uniform vec3 uShoes;
varying vec3 vRegion;
`;
const CLOTHES_BODY = `
{
  vec3 w = smoothstep(vec3(${CLOTHES_EDGE[0].toFixed(3)}), vec3(${CLOTHES_EDGE[1].toFixed(3)}), vRegion);
  float covered = w.x + w.y + w.z;
  if (covered > 1.0) w /= covered;
  float skin = max(0.0, 1.0 - w.x - w.y - w.z);
  diffuseColor.rgb = diffuseColor.rgb * skin + uUpper * w.x + uLower * w.y + uShoes * w.z;
}
`;
const PAINT_VERT = `
attribute float _paint;
varying float vPaint;
`;
const PAINT_FRAG = `
uniform vec3 uPaint;
uniform float uPainted;
varying float vPaint;
`;
const PAINT_BODY = `
{
  float shade = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722)) * vPaint;
  diffuseColor.rgb = mix(diffuseColor.rgb, uPaint * shade, step(0.0001, vPaint) * uPainted);
}
`;

interface Tinted {
  material: MeshLambertMaterial;
  set: (uniform: string, rgb: Rgb) => void;
  setFlag?: (value: boolean) => void;
}

/** A lit copy of ``source`` (a glTF's standard material becomes a Lambert one: a hemisphere and a key light are all there is to light it) that is tinted by
 *  ``kind``. Each has its own uniforms and all share one program. */
function tintedLambert(source: Material, kind: 'clothes' | 'paint'): Tinted {
  const standard = source as Material & { map?: import('three').Texture | null; color?: Color; side?: import('three').Side };
  const material = new MeshLambertMaterial({ map: standard.map ?? null, color: standard.color ?? 0xffffff, side: standard.side });
  const uniforms: Record<string, { value: Color | number }> = kind === 'clothes'
    ? { uUpper: { value: new Color() }, uLower: { value: new Color() }, uShoes: { value: new Color() } }
    : { uPaint: { value: new Color() }, uPainted: { value: 0 } };
  material.customProgramCacheKey = () => `models-${kind}`;
  material.onBeforeCompile = (shader: WebGLProgramParametersWithUniforms) => {
    Object.assign(shader.uniforms, uniforms);
    const [vert, frag, body] = kind === 'clothes' ? [CLOTHES_VERT, CLOTHES_FRAG, CLOTHES_BODY] : [PAINT_VERT, PAINT_FRAG, PAINT_BODY];
    const attribute = kind === 'clothes' ? 'vRegion = _region;' : 'vPaint = _paint;';
    shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>\n${vert}`).replace('#include <begin_vertex>', `#include <begin_vertex>\n${attribute}`);
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>\n${frag}`).replace('#include <color_fragment>', `#include <color_fragment>\n${body}`);
  };
  const paint = new Color();
  return {
    material,
    set: (uniform, rgb) => (uniforms[uniform].value as Color).copy(paintRgb(paint, rgb)),
    setFlag: (value) => {
      if (uniforms.uPainted) uniforms.uPainted.value = value ? 1 : 0;
    },
  };
}

/** A plain lit copy of ``source``: the eyes and eyebrows of a character, and a model's parts that are not tinted. */
function plainLambert(source: Material): MeshLambertMaterial {
  const standard = source as Material & { map?: import('three').Texture | null; color?: Color; side?: import('three').Side };
  return new MeshLambertMaterial({ map: standard.map ?? null, color: standard.color ?? 0xffffff, side: standard.side });
}

// ---- The library: what is loaded, once

interface CharacterTemplate {
  scene: Object3D;
  idle: AnimationClip;
  walk: AnimationClip;
}

interface VehicleTemplate {
  scene: Object3D;
  /** The model's own width, height and length (x, y, z), metres, and the middle of its floor's footprint to put at the origin. */
  native: [number, number, number];
  offset: Vec3;
}

type Loaded<T> = T | 'failed' | 'loading';

/** The clips of the motion file and its ``pelvis``' height. */
interface Motion {
  idle: AnimationClip;
  walk: AnimationClip;
  pelvisM: number;
}

export class ModelLibrary {
  private readonly bodies = new Map<CharacterName, Loaded<Object3D>>();
  private readonly built = new Map<CharacterName, CharacterTemplate>();
  private readonly vehicles = new Map<VehicleModel, Loaded<VehicleTemplate>>();
  private motion: Loaded<Motion> | undefined;
  private tools: Promise<{ load: (url: string) => Promise<GLTF>; clone: (object: Object3D) => Object3D }> | null = null;
  /** The names that failed, for the end-to-end tests (``window.__objects.failed``) and so that each is warned of once. */
  readonly failed = new Set<string>();

  constructor(
    private readonly base: string,
    private readonly changed: () => void,
    /** Names of files not to be had, for the end-to-end tests. */
    private readonly refuse: (name: string) => boolean = () => false,
  ) {}

  private getTools() {
    this.tools ??= (async () => {
      const [{ GLTFLoader }, { MeshoptDecoder }, { clone }] = await Promise.all([
        import('three/examples/jsm/loaders/GLTFLoader.js'),
        import('three/examples/jsm/libs/meshopt_decoder.module.js'),
        import('three/examples/jsm/utils/SkeletonUtils.js'),
      ]);
      const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
      return { load: (url: string) => loader.loadAsync(url), clone: (object: Object3D) => clone(object) };
    })();
    return this.tools;
  }

  /** Loads ``name``'s file and gives its glTF to ``done``; a file that cannot be had is warned of (once, by name) and counted in ``failed``. */
  private fetch(name: string, done: (gltf: GLTF) => void, failed: () => void): void {
    void (async () => {
      try {
        if (this.refuse(name)) throw new Error('the file is not served');
        const tools = await this.getTools();
        done(await tools.load(modelUrl(this.base, name as CharacterName)));
      } catch (error) {
        failed();
        if (!this.failed.has(name)) {
          this.failed.add(name);
          console.warn(`The model ${name} did not load; drawing the figure in its place:`, error);
        }
      }
      this.changed();
    })();
  }

  /** The tool that copies a model with its skeleton, once the loader is in. */
  async cloner(): Promise<(object: Object3D) => Object3D> {
    return (await this.getTools()).clone;
  }

  private loadMotion(): void {
    this.motion = 'loading';
    this.fetch(
      'motion',
      (gltf) => {
        const clip = (name: string): AnimationClip => {
          const found = gltf.animations.find((a) => a.name === name);
          if (!found) throw new Error(`the motion file has no ${name}`);
          return found;
        };
        const pelvis = gltf.scene.getObjectByName('pelvis');
        this.motion = { idle: clip('Idle_Loop'), walk: clip('Walk_Loop'), pelvisM: pelvis && pelvis.position.z > 0 ? pelvis.position.z : MOTION.pelvisM };
      },
      () => {
        this.motion = 'failed';
      },
    );
  }

  /** The template of a character, or null while it or the motion loads, or if either failed. Asking starts the loads. */
  character(name: CharacterName): CharacterTemplate | null {
    const built = this.built.get(name);
    if (built) return built;
    if (this.motion === undefined) this.loadMotion();
    if (!this.bodies.has(name)) {
      this.bodies.set(name, 'loading');
      this.fetch(
        name,
        (gltf) => {
          gltf.scene.traverse((node) => {
            const mesh = node as Mesh;
            if (mesh.isMesh) mesh.frustumCulled = false;
          });
          this.bodies.set(name, gltf.scene);
        },
        () => {
          this.bodies.set(name, 'failed');
        },
      );
    }
    const body = this.bodies.get(name);
    const motion = this.motion;
    if (!body || body === 'loading' || body === 'failed' || !motion || motion === 'loading' || motion === 'failed') return null;
    // The clips are the mannequin's: the pelvis' translation is scaled to this character's pelvis; the rotations are used as they are (the rigs share bone names).
    const pelvis = body.getObjectByName('pelvis');
    const scale = (pelvis && pelvis.position.z > 0 ? pelvis.position.z : BODY[name].pelvisM) / motion.pelvisM;
    const template = { scene: body, idle: scaledPelvis(motion.idle, scale), walk: scaledPelvis(motion.walk, scale) };
    this.built.set(name, template);
    return template;
  }

  /** Whether a character, or the motion it needs, is known not to load: the figure draws its people then. */
  characterFailed(name: CharacterName): boolean {
    return this.bodies.get(name) === 'failed' || this.motion === 'failed';
  }

  /** The template of a vehicle model, or null while it loads or if it failed. Asking starts the load. */
  vehicle(name: VehicleModel): VehicleTemplate | null {
    const have = this.vehicles.get(name);
    if (have === 'failed' || have === 'loading') return null;
    if (have) return have;
    this.vehicles.set(name, 'loading');
    this.fetch(
      name,
      (gltf) => {
        gltf.scene.updateMatrixWorld(true);
        const box = new Box3().setFromObject(gltf.scene);
        const size = box.getSize(new Vector3());
        this.vehicles.set(name, {
          scene: gltf.scene,
          native: [size.x, size.y, size.z],
          offset: [-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2],
        });
      },
      () => {
        this.vehicles.set(name, 'failed');
      },
    );
    return null;
  }

  dispose(): void {
    const free = (scene: Object3D) =>
      scene.traverse((node) => {
        const mesh = node as Mesh;
        if (!mesh.isMesh) return;
        mesh.geometry.dispose();
        for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
          (material as Material & { map?: import('three').Texture | null }).map?.dispose();
          material.dispose();
        }
      });
    for (const body of this.bodies.values()) if (body !== 'loading' && body !== 'failed') free(body);
    for (const have of this.vehicles.values()) if (have !== 'loading' && have !== 'failed') free(have.scene);
    this.bodies.clear();
    this.built.clear();
    this.vehicles.clear();
  }
}

/** ``clip`` with its pelvis' translation track scaled by ``scale``: the character's pelvis is that much higher or lower than the library's mannequin's, and the
 *  clip's track is the mannequin's. Every other bone's translation is left out of the file (its length is the character's), and the rotations are the same. */
function scaledPelvis(clip: AnimationClip, scale: number): AnimationClip {
  const copy = clip.clone();
  for (const track of copy.tracks) {
    if (track.name === 'pelvis.position') for (let k = 0; k < track.values.length; k++) track.values[k] *= scale;
  }
  return copy;
}

// ---- The instances

/** Sets ``matrix`` to stand a model scaled by ``scale`` at ``foot`` in ``basis``: its x along ``right``, y along ``up``, z along ``forward``. */
function place(matrix: Matrix4, basis: Basis, foot: Vec3, scale: Vec3): void {
  matrix.set(
    basis.right[0] * scale[0], basis.up[0] * scale[1], basis.forward[0] * scale[2], foot[0],
    basis.right[1] * scale[0], basis.up[1] * scale[1], basis.forward[1] * scale[2], foot[1],
    basis.right[2] * scale[0], basis.up[2] * scale[1], basis.forward[2] * scale[2], foot[2],
    0, 0, 0, 1,
  );
}

/** What a model shows, and the sphere that holds it. */
interface Instance {
  readonly group: Group;
  readonly sphere: Caster;
  /** Whether this is drawn through a veil (a prediction): set, it changes the materials. */
  ghost: boolean;
}

abstract class Model implements Instance {
  readonly group = new Group();
  readonly sphere: Caster = { centre: [0, 0, 0], radius: 1 };
  ghost = false;
  protected readonly materials: Material[] = [];

  constructor() {
    this.group.matrixAutoUpdate = false;
    this.group.visible = false;
  }

  /** Makes every material of the model see-through or not. */
  setGhost(ghost: boolean): void {
    if (ghost === this.ghost) return;
    this.ghost = ghost;
    for (const material of this.materials) {
      material.transparent = ghost;
      material.opacity = ghost ? MODEL_PREDICTED_OPACITY : 1;
      material.depthWrite = !ghost;
      material.needsUpdate = true;
    }
  }

  protected adopt(mesh: Mesh, material: Material): void {
    mesh.material = material;
    mesh.castShadow = true;
    this.materials.push(material);
  }

  dispose(): void {
    for (const material of this.materials) material.dispose();
    this.materials.length = 0;
    this.group.removeFromParent();
  }
}

/** One person: a clone of a character, with a mixer for the two clips. */
export class Person extends Model {
  private readonly mixer: AnimationMixer;
  private readonly idle: AnimationAction;
  private readonly walk: AnimationAction;
  private readonly clothes: Tinted;
  private readonly model: Object3D;
  private readonly lastTint: [Rgb | null, Rgb | null] = [null, null];

  constructor(readonly character: CharacterName, template: CharacterTemplate, clone: (object: Object3D) => Object3D) {
    super();
    this.model = clone(template.scene);
    const shared = new Map<Material, Material>();
    let clothes: Tinted | null = null;
    this.model.traverse((node) => {
      const mesh = node as SkinnedMesh;
      if (!mesh.isMesh) return;
      mesh.frustumCulled = false;
      const source = mesh.material as Material;
      if (source.name.includes('Superhero')) {
        clothes = tintedLambert(source, 'clothes');
        this.adopt(mesh, clothes.material);
      } else {
        let plain = shared.get(source);
        if (!plain) {
          plain = plainLambert(source);
          shared.set(source, plain);
        }
        mesh.castShadow = true;
        mesh.material = plain;
        if (!this.materials.includes(plain)) this.materials.push(plain);
      }
    });
    this.clothes = clothes ?? tintedLambert(new MeshLambertMaterial(), 'clothes');
    this.model.position.y = -BODY[character].soleM; // the soles on the ground
    this.group.add(this.model);
    this.mixer = new AnimationMixer(this.model);
    this.idle = this.mixer.clipAction(template.idle);
    this.walk = this.mixer.clipAction(template.walk);
    this.idle.play();
    this.walk.play();
  }

  /** Puts the person in the world: standing at ``foot`` in ``basis``, ``heightM`` tall, in the clothes ``upper`` and ``lower`` (sRGB, null for the defaults), at
   *  the video's time ``t``, going ``speed`` metres a second and having walked ``walkedM``. */
  show(basis: Basis, foot: Vec3, heightM: number, upper: Rgb | null, lower: Rgb | null, t: number, speed: number, walkedM: number): void {
    const s = scaleFor(this.character, heightM);
    place(this.group.matrix, basis, foot, [s, s, s]);
    this.group.matrixWorldNeedsUpdate = true;
    this.group.matrixWorld.copy(this.group.matrix);
    this.group.visible = true;
    if (upper !== this.lastTint[0] || lower !== this.lastTint[1]) {
      this.lastTint[0] = upper;
      this.lastTint[1] = lower;
      this.clothes.set('uUpper', upper ?? DEFAULT_UPPER_SRGB);
      this.clothes.set('uLower', lower ?? DEFAULT_LOWER_SRGB);
      this.clothes.set('uShoes', SHOE_SRGB);
    }
    const { idle, walk } = clipWeights(speed);
    this.idle.setEffectiveWeight(idle);
    this.walk.setEffectiveWeight(walk);
    this.idle.time = idleClipTime(t);
    this.walk.time = walkClipTime(this.character, heightM, walkedM);
    this.mixer.update(0);
    this.group.updateMatrixWorld(true);
    // The sphere that holds the person: half its height over the foot, and its height's half as radius (arms out of the way).
    this.sphere.centre = [foot[0] + basis.up[0] * heightM * 0.5, foot[1] + basis.up[1] * heightM * 0.5, foot[2] + basis.up[2] * heightM * 0.5];
    this.sphere.radius = heightM * 0.6;
  }
}

/** A car, bus or bicycle: a clone of a model, scaled to the thing's size, its paint tinted. */
export class Vehicle extends Model {
  private readonly paints: Tinted[] = [];
  private readonly inner = new Group();
  private lastTint: Rgb | null | undefined;

  constructor(readonly name: VehicleModel, private readonly template: VehicleTemplate) {
    super();
    const source = template.scene.clone(true);
    const shared = new Map<Material, Tinted>();
    source.traverse((node) => {
      const mesh = node as Mesh;
      if (!mesh.isMesh) return;
      const old = mesh.material as Material;
      let tinted = shared.get(old);
      if (!tinted) {
        tinted = tintedLambert(old, 'paint');
        shared.set(old, tinted);
        this.paints.push(tinted);
        this.materials.push(tinted.material);
      }
      mesh.castShadow = true;
      mesh.material = tinted.material;
    });
    this.inner.add(source);
    this.inner.position.set(...template.offset);
    this.group.add(this.inner);
  }

  /** Puts the vehicle at ``foot`` in ``basis``, ``widthM`` wide, ``heightM`` tall and ``lengthM`` long, its paint in ``upper`` (sRGB; null leaves the model's own). */
  show(basis: Basis, foot: Vec3, widthM: number, heightM: number, lengthM: number, upper: Rgb | null): void {
    place(this.group.matrix, basis, foot, fitScale(this.template.native, [widthM, heightM, lengthM]));
    this.group.matrixWorldNeedsUpdate = true;
    this.group.matrixWorld.copy(this.group.matrix);
    this.group.visible = true;
    if (upper !== this.lastTint) {
      this.lastTint = upper;
      for (const paint of this.paints) {
        if (upper) paint.set('uPaint', upper);
        paint.setFlag?.(upper !== null);
      }
    }
    this.group.updateMatrixWorld(true);
    const half = Math.hypot(widthM, heightM, lengthM) / 2;
    this.sphere.centre = [foot[0] + basis.up[0] * heightM * 0.5, foot[1] + basis.up[1] * heightM * 0.5, foot[2] + basis.up[2] * heightM * 0.5];
    this.sphere.radius = half;
  }
}
