import {
  type BufferGeometry,
  DirectionalLight,
  Group,
  type Matrix4,
  Mesh,
  PCFSoftShadowMap,
  type Scene,
  DoubleSide,
  ShadowMaterial,
  type WebGLRenderer,
} from 'three';
import type { Vec3 } from '../../lib/figure';
import { type Caster, SHADOW_MAP_PX, fitShadow, sunDirection } from '../../lib/shadowFit';

/**
 * The key light of the detailed models: a directional light, fixed in the scan's world, with a shadow map whose camera is fitted each frame to what is in view
 * (``lib/shadowFit.ts``). Models and figures cast; the memory mesh, the live sheet and the ground picture receive. Receiving is by a copy of the receiver's geometry
 * in the overlay scene drawn with three.js's ``ShadowMaterial`` (clear where lit, a veil of black where shadowed): the receivers' own materials are unlit pictures
 * of the video, and stay so, with the shadow laid over them. The copies share the receivers' geometry and draw range, so that a sheet's moved pixels, which are
 * left out of it, take no shadow either.
 */

/** The sun's light as a share of a full light (the light that a surface facing it lights to its own colour): with the camera's key light (``KEY_SHARE`` in
 *  ``figureMeshes.ts``) and the hemisphere's it is the 1.1 that the figures were lit by before the sun, so that a person's colour reads as before. */
export const SUN_SHARE = 0.35;

/** How dark a shadow is: the share of a receiver's own colour taken away where the sun is blocked, from 0 to 1. Stated: a shadow in daylight is lit by the sky and
 *  keeps about half of its colour; the other half is the opacity of the veil, which together with the dimmer sky of the video makes a shadow that reads without hiding
 *  the picture under it. */
export const SHADOW_STRENGTH = 0.45;

/** The depth bias of the shadow map, in the shadow camera's depth units (metres here), and its normal bias, metres along the surface's normal: what removes the acne of
 *  a surface shadowing itself at 1024 px over a box of 20 m (a texel of 2 cm slanted at the sun's 55 degrees is some 3 cm of depth). Stated; the end-to-end test
 *  looks for acne on the ground picture. */
export const SHADOW_BIAS_M = -0.0004;
export const SHADOW_NORMAL_BIAS_M = 0.03;

/** A receiver's copy is lifted toward the viewer by this polygon offset (factor and units) so that it wins the tie with the receiver it copies. */
const CATCHER_OFFSET = -2;

export class ShadowRig {
  readonly group = new Group();
  readonly sun: DirectionalLight;
  private readonly veil: ShadowMaterial;
  private readonly toSun: Vec3;
  private readonly catchers = new Set<Mesh>();
  private on = true;

  /** ``up``: the world's unit up; ``e1``: a unit vector along the ground (the heading's basis). */
  constructor(private readonly up: Vec3, e1: Vec3) {
    this.toSun = sunDirection(up, e1);
    this.veil = new ShadowMaterial({ color: 0x000000, opacity: SHADOW_STRENGTH, transparent: true, depthWrite: false, side: DoubleSide, polygonOffset: true, polygonOffsetFactor: CATCHER_OFFSET, polygonOffsetUnits: CATCHER_OFFSET });
    this.sun = new DirectionalLight(0xffffff, SUN_SHARE * Math.PI);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(SHADOW_MAP_PX, SHADOW_MAP_PX);
    this.sun.shadow.bias = SHADOW_BIAS_M;
    this.sun.shadow.normalBias = SHADOW_NORMAL_BIAS_M;
    this.sun.shadow.camera.up.set(...up);
    this.sun.position.set(...this.toSun);
    this.group.add(this.sun, this.sun.target);
  }

  /** Makes the renderer draw shadow maps, with soft edges (PCF). Done once for the view's renderer. */
  static enable(renderer: WebGLRenderer): void {
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFSoftShadowMap;
  }

  /** The unit vector from the ground to the sun, for the tests. */
  get direction(): Vec3 {
    return [...this.toSun];
  }

  /** Shadows on or off, for the end-to-end tests' comparison (a development switch): off, the sun casts nothing and the receivers show nothing. */
  set enabled(on: boolean) {
    this.on = on;
    this.sun.castShadow = on;
    for (const catcher of this.catchers) catcher.visible = on;
  }

  get enabled(): boolean {
    return this.on;
  }

  /** A receiver: a copy of ``geometry`` placed by ``matrix`` that shows the shadow on it, for the rig's scene. Returns it; it is the rig's to dispose with ``release``. */
  receiver(geometry: BufferGeometry, matrix: Matrix4): Mesh {
    const mesh = new Mesh(geometry, this.veil);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(matrix);
    mesh.matrixWorld.copy(matrix);
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.renderOrder = 1; // after the models, which are opaque: the veil is a transparent pass in any case
    mesh.frustumCulled = false;
    mesh.visible = this.on;
    this.catchers.add(mesh);
    return mesh;
  }

  /** Forgets a receiver made by ``receiver`` (its geometry is its source's, and not freed). */
  release(mesh: Mesh): void {
    this.catchers.delete(mesh);
    mesh.removeFromParent();
  }

  /** Fits the shadow camera to ``casters`` (what is drawn now); with none the sun casts nothing this frame. Returns whether it is fitted. */
  fit(casters: readonly Caster[]): boolean {
    const box = fitShadow(casters, this.toSun, this.up);
    this.sun.castShadow = this.on && box !== null;
    if (!box) return false;
    const camera = this.sun.shadow.camera;
    camera.left = box.left;
    camera.right = box.right;
    camera.bottom = box.bottom;
    camera.top = box.top;
    camera.near = box.near;
    camera.far = box.far;
    camera.updateProjectionMatrix();
    this.sun.target.position.set(...box.target);
    this.sun.position.set(box.target[0] + this.toSun[0] * box.distance, box.target[1] + this.toSun[1] * box.distance, box.target[2] + this.toSun[2] * box.distance);
    this.sun.target.updateMatrixWorld();
    this.sun.updateMatrixWorld();
    return true;
  }

  dispose(): void {
    this.group.removeFromParent();
    for (const catcher of this.catchers) catcher.removeFromParent();
    this.catchers.clear();
    this.veil.dispose();
    this.sun.shadow.dispose();
  }
}

/** A surface that takes the sun's shadow: its geometry and the matrix that places it in the scene, and, if it is not always shown, whether it is. */
export interface ReceiverSpec {
  geometry: BufferGeometry;
  matrix: Matrix4;
  visible?: () => boolean;
}

/**
 * The receivers that a view's layers have, kept apart from the rig that lights them: the ground picture, the live sheets and the memory mesh register when they exist,
 * and the object layer, which makes the rig, ``attach``es it, whereupon each gets its copy in the overlay scene. A receiver registered after that gets its copy at once,
 * one registered before gets it then; with no rig there are none, and nothing is drawn for them.
 */
export class Receivers {
  private rig: ShadowRig | null = null;
  private scene: Scene | null = null;
  private readonly specs = new Set<ReceiverSpec>();
  private readonly made = new Map<ReceiverSpec, Mesh>();

  /** Registers ``spec``; returns the function that unregisters it. */
  add(spec: ReceiverSpec): () => void {
    this.specs.add(spec);
    this.make(spec);
    return () => {
      this.specs.delete(spec);
      this.unmake(spec);
    };
  }

  private make(spec: ReceiverSpec): void {
    if (!this.rig || !this.scene || this.made.has(spec)) return;
    const mesh = this.rig.receiver(spec.geometry, spec.matrix);
    this.scene.add(mesh);
    this.made.set(spec, mesh);
  }

  private unmake(spec: ReceiverSpec): void {
    const mesh = this.made.get(spec);
    if (!mesh) return;
    this.rig?.release(mesh);
    this.made.delete(spec);
  }

  /** Gives every receiver, now and later, its copy in ``scene`` under ``rig``. */
  attach(rig: ShadowRig, scene: Scene): void {
    this.rig = rig;
    this.scene = scene;
    for (const spec of this.specs) this.make(spec);
  }

  /** Takes the copies away. The registered receivers stay registered for a rig that comes next. */
  detach(): void {
    for (const spec of [...this.made.keys()]) this.unmake(spec);
    this.rig = null;
    this.scene = null;
  }

  /** Shows each copy as its receiver is shown (and the rig's switch is on). Each frame. */
  sync(): void {
    if (!this.rig) return;
    for (const [spec, mesh] of this.made) mesh.visible = this.rig.enabled && (spec.visible ? spec.visible() : true);
  }

  /** How many receivers have a copy now: for the tests. */
  get count(): number {
    return this.made.size;
  }
}
