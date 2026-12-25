import React, { useEffect, useRef } from 'react';
import {
  BufferAttribute, BufferGeometry, type Camera, type IUniform, Mesh, type PerspectiveCamera, PlaneGeometry, Scene, ShaderMaterial, Vector2, Vector3, type WebGLRenderer, type WebGLRenderTarget,
} from 'three';
import type { SceneReplay, TrackFrame, TrackIndex } from '@daycube/api-client';
import { createCameraPose } from '../../lib/cameraPose';
import { FILLS } from '../../lib/fillers';
import { EDGE } from '../../lib/liveSheet';
import { MAX_PHOTOS, RANKS, type ReplayPlan, isShownAt, piecesAlone, planAt, stillAt, wantedPhotos } from '../../lib/replay';
import { trackPoseAt } from '../../lib/trackPlayer';
import { FillChoice } from './fillChoice';
import { drawPhotos, photoSlot, photoTarget, placePhoto } from './photoMeshes';
import { ReplayPhotos } from './replayPhotos';
import type { TrackHost } from './TrackLayer';

/**
 * The replay of a scan's track (docs/scan-replay.md) in the view that holds it, over the memory layer: the photographs before and after the playing time, each lifted on its own depth and
 * drawn into the view's camera, the nearer in time first and the others in its holes. What moves is taken from the photograph nearest in time alone, so nobody is drawn twice: each piece of it
 * (a person, mostly) lies on one plane and is cut out by the photograph's matte, over the still world of all of them.
 *
 * What those leave open of the still world is filled by the scan's photographs of any time that look there (``lib/fillers.ts``), before the memory layer or the backdrop shows. A person who walks
 * (``walking``) is seldom where the phone is at the time: from more than a step off the whole still world is those photographs', and the time's own gives what moves.
 *
 * It is one full-screen triangle in the view's overlay scene. Before that triangle is drawn, the photographs of each side of the time, the pieces, and the ones that fill are drawn into a target of their own
 * with the view's camera (``onBeforeRender``); its shader then picks and mixes the four. It writes their depth too, so the figures and the phone's marker stand in it.
 *
 * Over a trained splat (``splat``) what moves is the photographs', and the still place is theirs nearest the phone alone (``stillAt``): farther off the splat scores better (docs/scan-replay.md).
 * There is then a second triangle, the photographs' still world behind the splats, to be seen where they leave the picture open.
 *
 * It shows as far from the phone's place as it was measured better (``isShownAt``), whole or not at all, and until its photograph and its page are loaded it shows nothing: the track's sheet
 * (``TrackLayer``) or splats (``PresentLayer``) are there then, as they are without a replay. They leave the present to it (``covers``) only once a frame of it was drawn, and have it back for good where
 * the GPU refuses its programs or its targets.
 */

/** A piece shows before a still surface unless that is nearer by this share of the distance: a plane at somebody's middle stands a little behind the floor at their feet. Chosen, not measured. */
const BEFORE = 0.1;

/** How far the mixing at a depth step reaches, in samples of the grid. */
const SOFT = 0.5;

/** Drawn first in the overlay, under the figures and the marker; and behind a splat, after the backdrop. */
const RENDER_ORDER = -5;

/** The two sides of the time as one picture: the nearer in time where it has one, the other in its holes; where both have a confirmed surface and agree, a cross-fade, so that the still world does
 *  not step. Over it the pieces, by their matte. Where the depth of that picture steps, the pixel is mixed with those around it: the grid's edge is a stair of samples, and half a sample hides it. */
const RESOLVE = /* glsl */ `
uniform sampler2D uBefore, uAfter, uPieces, uFill, uBeforeDepth, uAfterDepth, uPiecesDepth, uFillDepth;
uniform float uPhase, uSoft, uStill, uMoving;
uniform vec2 uLift;
varying vec2 vUv;
float away( float depth ) { return uLift.y / ( 2.0 * depth - 1.0 + uLift.x ); }
/** The colour at a place of the picture, how much of it is drawn, and its depth. */
vec4 shade( vec2 at, out float depth ) {
	bool first = uPhase <= 0.5;
	vec4 a = texture2D( uBefore, at ), b = texture2D( uAfter, at ), piece = texture2D( uPieces, at );
	vec4 near = first ? a : b, other = first ? b : a;
	bool swap = ( near.a < 0.4 && other.a > 0.75 ) || ( near.a < 0.25 && other.a > 0.25 );
	vec4 still = swap ? other : near;
	float agree = ( 1.0 - smoothstep( 0.08, 0.28, distance( a.rgb, b.rgb ) ) ) * step( 0.75, min( a.a, b.a ) );
	still.rgb = mix( still.rgb, mix( a.rgb, b.rgb, uPhase ), agree );
	depth = fract( ( first == swap ? texture2D( uAfterDepth, at ).r : texture2D( uBeforeDepth, at ).r ) * ${RANKS + 1}.0 );
	vec4 fill = texture2D( uFill, at );
	if ( still.a < 0.25 && fill.a > 0.25 ) { // only in holes: mixed in at the photographs' borders and depth steps too, it scored worse
		still = fill;
		depth = fract( texture2D( uFillDepth, at ).r * ${FILLS + 1}.0 );
	}
	float ahead = texture2D( uPiecesDepth, at ).r;
	bool there = still.a >= 0.25;
	float moves = there && away( ahead ) * ${(1 - BEFORE).toFixed(2)} >= away( depth ) ? 0.0 : piece.a * uMoving;
	// Nothing behind the piece: its pixel as the photograph has it, soft edge and all.
	if ( ! there && uStill >= 1.0 ) moves = step( 1e-3, moves );
	float stands = there ? uStill * ( 1.0 - moves ) : 0.0;
	if ( ! there || moves > 0.5 ) depth = ahead;
	float drawn = moves + stands;
	return vec4( ( moves * piece.rgb + stands * still.rgb ) / max( drawn, 1e-4 ), drawn );
}
void main() {
	float depth;
	vec4 own = shade( vUv, depth );
	if ( own.a <= 0.0 ) discard;
	vec2 px = uSoft / vec2( textureSize( uBefore, 0 ) );
	vec4 sum = 2.0 * own.a * vec4( own.rgb, 1.0 );
	float here = away( depth ), jump = 0.0;
	for ( int k = 0; k < 4; k ++ ) {
		float there;
		vec4 beside = shade( vUv + px * vec2( k < 2 ? -1.0 : 1.0, k % 2 == 0 ? -1.0 : 1.0 ), there );
		if ( beside.a > 0.0 ) jump = max( jump, abs( log( away( there ) / here ) ) );
		sum += beside.a * vec4( beside.rgb, 1.0 );
	}
	gl_FragDepth = depth;
	// The photographs are sRGB and the canvas is sRGB: written as they are.
	gl_FragColor = vec4( jump > ${EDGE} ? sum.rgb / sum.a : own.rgb, own.a );
}`;

const FLAT = 'varying vec2 vUv; void main() { vUv = 0.5 * position.xy + 0.5; gl_Position = vec4( position.xy, 0.0, 1.0 ); }';

/** What the end-to-end tests read (``window.__replay``, development and test builds). */
export interface ReplayStatus {
  /** The key of the photograph nearest in time that is drawn; null while the replay shows nothing. */
  frame: string | null;
  t: number;
  /** The photographs drawn. */
  photos: number;
  /** The photographs of other times drawn in the holes of those, and whether all that the view wants are in. */
  fills: number;
  settled: boolean;
  /** How much of the still place is the photographs': less than 1 over a trained splat alone, 0 while the replay shows nothing. */
  still: number;
  /** How far a depth step is mixed with what is beside it, in pixels of the view (``SOFT``), as last drawn. */
  soft: number;
  /** Whether a frame of it was drawn yet, or the GPU refused it. */
  state: 'untried' | 'drawn' | 'refused';
}

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';
function publish(status: ReplayStatus): void {
  if (publishes) (window as unknown as { __replay?: ReplayStatus }).__replay = status;
}

/** The slots: the still world's ``2 * RANKS`` photographs around the time, the pieces', and those of the photographs that fill. */
const PIECES_SLOT = 2 * RANKS;
const FILL_SLOT = PIECES_SLOT + 1;
/** The targets: the time's two sides, the pieces, the fill. */
const [PIECES, FILL] = [2, 3];
const targetOf = (slot: number): number => (slot < PIECES_SLOT ? Math.floor(slot / RANKS) : slot === PIECES_SLOT ? PIECES : FILL);

/** A person who walks this near the phone's place at the time, metres, is still beside it: the time's own photographs show the still world, as at the stand Phone. */
const BESIDE_M = 1;

class ReplayDrawing {
  private readonly scene = new Scene();
  private readonly sheet: PlaneGeometry;
  private readonly slots: Mesh<PlaneGeometry, ShaderMaterial>[];
  /** The triangle that shows it over the view, and with it, for a splat, the one behind. */
  private readonly over: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly quads: Mesh<BufferGeometry, ShaderMaterial>[];
  private readonly shared: Record<string, IUniform>;
  private readonly targets: WebGLRenderTarget[];
  private readonly photos: ReplayPhotos;
  /** Which photographs fill; none over a trained splat, which has the still place itself. */
  private readonly fill: FillChoice | null;
  private readonly pose = createCameraPose();
  private readonly eye = new Vector3();
  private readonly size = new Vector2();
  private plan: ReplayPlan | null = null;
  private shown = '';
  /** The focal length of the time's photograph over its height. Of the photograph, not of a slot: with nobody to draw, or nothing loaded, no slot has one yet. */
  private lens = 1;
  /** ``refused``: the GPU would not link a program of it, or draw into its targets, and it is not shown again in this view. */
  private state: 'untried' | 'drawn' | 'refused' = 'untried';
  private readonly judged = new Set<WebGLProgram>();

  constructor(
    private readonly host: TrackHost,
    private readonly track: TrackIndex,
    trackUrl: string,
    private readonly index: SceneReplay,
    file: (name: string) => string,
    private readonly splat: boolean,
  ) {
    const changed = () => {
      this.shown = '';
    };
    this.photos = new ReplayPhotos(trackUrl, track.frames, index, file, MAX_PHOTOS + 2 * FILLS, changed);
    this.fill = splat ? null : new FillChoice(track.frames, this.photos);
    const { width, height } = index;
    this.sheet = new PlaneGeometry(1, 1, width - 1, height - 1);
    this.slots = Array.from({ length: FILL_SLOT + (splat ? 0 : FILLS) }, (_, k) => {
      const mesh = photoSlot(this.sheet, new Vector2(width, height), this.size, targetOf(k) === PIECES ? { PIECES: 1 } : targetOf(k) === FILL ? { FILL: 1 } : {}, targetOf(k) === FILL ? FILLS : RANKS);
      this.scene.add(mesh);
      return mesh;
    });
    this.targets = [0, 1, PIECES, FILL].map(photoTarget);
    const [before, after, pieces, fill] = this.targets;
    this.shared = {
      uBefore: { value: before.texture }, uAfter: { value: after.texture }, uPieces: { value: pieces.texture },
      uBeforeDepth: { value: before.depthTexture }, uAfterDepth: { value: after.depthTexture }, uPiecesDepth: { value: pieces.depthTexture },
      uFill: { value: fill.texture }, uFillDepth: { value: fill.depthTexture },
      uPhase: { value: 0 }, uLift: { value: new Vector2() }, uSoft: { value: 1 },
    };
    const cover = new BufferGeometry().setAttribute('position', new BufferAttribute(Float32Array.of(-1, -1, 0, 3, -1, 0, -1, 3, 0), 3));
    const show = (scene: Scene, over: boolean): Mesh<BufferGeometry, ShaderMaterial> => {
      const uniforms = { ...this.shared, uStill: { value: 1 }, uMoving: { value: over ? 1 : 0 } };
      const quad = new Mesh(cover, new ShaderMaterial({ vertexShader: FLAT, fragmentShader: RESOLVE, transparent: true, depthTest: over, depthWrite: over, uniforms }));
      quad.name = 'replay';
      quad.frustumCulled = false;
      quad.renderOrder = RENDER_ORDER;
      quad.visible = false;
      scene.add(quad);
      return quad;
    };
    this.over = show(host.scene, true);
    this.quads = splat && host.memory ? [show(host.memory, false), this.over] : [this.over];
    this.quads[0].onBeforeRender = (renderer, _scene, camera) => this.drawSides(renderer, camera); // the view draws the memory layer's scene first
    this.over.onAfterRender = (renderer) => this.judge(renderer);
  }

  /** Sets up what ``t`` shows for the view's camera, which a person ``walking`` has taken off the phone's path or not; whether it has the present: it is shown, and was drawn before. */
  update(t: number, live: boolean, leaveMovers: boolean, walking: boolean): boolean {
    const { frames } = this.track;
    const { camera } = this.host;
    let plan = live && this.state !== 'refused' ? planAt(frames, t, leaveMovers) : null;
    let still = 1;
    if (plan) this.lens = frames[plan.nearest].K[1][1] / frames[plan.nearest].image.h;
    if (plan && camera) {
      trackPoseAt(frames, t, this.pose);
      camera.getWorldPosition(this.eye);
      const away = Math.hypot(...this.pose.position.map((v, k) => v - this.eye.getComponent(k)));
      if (walking && this.fill) plan = away > BESIDE_M ? piecesAlone(plan) : plan;
      else if (!isShownAt(away, this.splat)) plan = null;
      still = stillAt(away, this.splat);
    }
    const fills = plan && camera && this.fill ? this.fill.at(camera as PerspectiveCamera, plan) : [];
    const wanted = plan ? wantedPhotos(frames, plan) : []; // what the time draws, then what it will
    this.photos.request([...wanted.slice(0, plan?.sources.length), ...(plan && this.fill ? this.fill.wanted() : []), ...wanted.slice(plan?.sources.length)]);
    // Until the time's own photograph is in, nothing is shown, but to somebody who walks: the place is there before the people in it.
    this.plan = plan && (this.photos.get(frames[plan.nearest].key) || (walking && fills.length)) ? plan : null;
    const drawn = this.plan ? this.plan.sources.filter((s) => this.set(s)) : [];
    const filled = this.plan ? fills.filter((k, rank) => this.setFill(k, rank)) : [];
    this.slots.forEach((slot, k) => {
      slot.userData.on = k === PIECES_SLOT ? drawn.some((s) => !s.still) : k < PIECES_SLOT ? drawn.some((s) => s.side * RANKS + s.rank === k) : filled.includes(fills[k - FILL_SLOT]);
    });
    const shown = this.plan !== null;
    const settled = !plan || (plan.sources.every((s) => this.photos.settled(frames[s.frame].key)) && (this.fill?.settled ?? true));
    this.shared.uPhase.value = this.plan?.phase ?? 0;
    this.over.material.uniforms.uStill.value = still;
    for (const quad of this.quads) quad.visible = shown;
    const now = `${t}|${shown}|${still}|${drawn.map((s) => s.frame).join()}|${filled.join()}|${leaveMovers}`;
    if (now !== this.shown || (shown && !settled)) {
      this.shown = now;
      this.host.touch();
    }
    publish({ frame: this.plan ? frames[this.plan.nearest].key : null, t, photos: drawn.length, fills: filled.length, settled, still: shown ? still : 0, soft: this.shared.uSoft.value, state: this.state });
    return shown && this.state === 'drawn';
  }

  /** Puts photograph ``source`` in its slot; false where it is not loaded. */
  private set({ frame: k, side, rank, still }: ReplayPlan['sources'][number]): boolean {
    const frame: TrackFrame = this.track.frames[k];
    const photo = this.photos.get(frame.key);
    if (!photo) return false;
    if (rank >= 0) placePhoto(this.slots[side * RANKS + rank], frame, photo, rank, still);
    if (!still) placePhoto(this.slots[PIECES_SLOT], frame, photo, 0, false, this.index.width);
    return true;
  }

  private setFill(k: number, rank: number): boolean {
    const photo = this.photos.get(this.track.frames[k].key);
    if (photo) placePhoto(this.slots[FILL_SLOT + rank], this.track.frames[k], photo, rank, true);
    return !!photo;
  }

  /** The photographs of each side of the time, the pieces, and those that fill, each into its target, with the view's camera. Called while the view draws: what it changes of the renderer it puts back. */
  private drawSides(renderer: WebGLRenderer, camera: Camera): void {
    this.fill?.send(renderer);
    const lift = (camera as PerspectiveCamera).projectionMatrix.elements;
    this.shared.uLift.value.set(lift[10], lift[14]);
    // Of the last target, the fill's, a drawing without one leaves the empty pixel it was made as.
    drawPhotos(renderer, camera, this.scene, this.size, this.fill ? this.targets : this.targets.slice(0, FILL), (which) => {
      this.slots.forEach((slot, k) => {
        slot.visible = !!slot.userData.on && targetOf(k) === which;
      });
      this.shared.uSoft.value = SOFT * ((0.5 * this.size.y * lift[5]) / (this.lens * this.index.height)); // pixels to a sample
      if (this.state !== 'untried') return;
      const gl = renderer.getContext();
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) this.refuse('it cannot draw into its targets');
    });
  }

  /** After a draw: whether the GPU took it. A program that does not link draws nothing, and says so to nobody but the console. */
  private judge(renderer: WebGLRenderer): void {
    const gl = renderer.getContext();
    const made = [...this.slots, ...this.quads].map((mesh) => renderer.properties.get(mesh.material) as { currentProgram?: { program: WebGLProgram } });
    for (const { currentProgram } of made) {
      if (!currentProgram || this.judged.has(currentProgram.program)) continue;
      this.judged.add(currentProgram.program);
      if (!gl.getProgramParameter(currentProgram.program, gl.LINK_STATUS)) return this.refuse('a program of it does not link');
    }
    if (this.state === 'untried') this.state = 'drawn';
  }

  private refuse(why: string): void {
    this.state = 'refused';
    console.warn(`This GPU does not draw the scan's replay (${why}); Live is as it is without it`);
    this.host.touch();
  }

  dispose(): void {
    for (const quad of this.quads) {
      quad.removeFromParent();
      quad.geometry.dispose();
      quad.material.dispose();
    }
    this.photos.dispose();
    this.targets.forEach((target) => {
      target.depthTexture?.dispose();
      target.dispose();
    });
    this.slots.forEach((slot) => slot.material.dispose());
    this.sheet.dispose();
    this.host.touch();
    publish({ frame: null, t: Number.NaN, photos: 0, fills: 0, settled: true, still: 0, soft: 0, state: this.state });
  }
}

/** A replay ready to draw, and where its files are. */
export interface ReplayProp {
  index: SceneReplay;
  /** The URL of one of the moment's files. */
  file: (name: string) => string;
}

interface ReplayLayerProps {
  host: TrackHost | null;
  replay: ReplayProp;
  /** The scene under it is a trained splat. */
  splat?: boolean;
  track: { index: TrackIndex; base: string; live: boolean; clock: () => number; objects?: unknown };
  /** A person walks in the view (``WalkLayer``). */
  walking?: boolean;
  /** Told each animation frame whether the replay has the present drawn: the track's sheet of it, or its splats, are then left out. */
  covers: { current: boolean };
}

export const ReplayLayer: React.FC<ReplayLayerProps> = ({ host, replay, splat = false, track, walking = false, covers }) => {
  const now = useRef({ ...track, walking });
  now.current = { ...track, walking };
  const { index, base } = track;
  useEffect(() => {
    if (!host) return;
    const made = new ReplayDrawing(host, index, base, replay.index, replay.file, splat);
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      const { live, clock, objects, walking } = now.current;
      covers.current = made.update(clock(), live, !!objects, walking);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      covers.current = false;
      made.dispose();
    };
  }, [host, index, base, replay, splat, covers]);
  return null;
};
