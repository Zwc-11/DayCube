import React, { useEffect, useRef } from 'react';
import {
  BufferAttribute, BufferGeometry, type Camera, DepthTexture, DoubleSide, Mesh, NearestFilter, NoColorSpace, LinearFilter, LinearMipmapLinearFilter, type PerspectiveCamera,
  type IUniform, type PixelFormat, PlaneGeometry, RedFormat, RGBAFormat, Scene, ShaderMaterial, Texture, Vector2, Vector3, Vector4, type WebGLRenderer, WebGLRenderTarget,
} from 'three';
import type { SceneReplay, TrackFrame, TrackIndex } from '@daycube/api-client';
import { createCameraPose } from '../../lib/cameraPose';
import { EDGE, scanPlacement } from '../../lib/liveSheet';
import { FLAGS, MAX_PHOTOS, RANKS, type ReplayPlan, isShownAt, matteOf, planAt, stillAt, tileOf, wantedPhotos } from '../../lib/replay';
import { siblingUrl, trackPoseAt } from '../../lib/trackPlayer';
import { TrackFrames } from '../../lib/trackSheets';
import type { TrackHost } from './TrackLayer';

/**
 * The replay of a scan's track (docs/scan-replay.md) in the view that holds it, over the memory layer: the photographs before and after the playing time, each lifted on its own depth and
 * drawn into the view's camera, the nearer in time first and the others in its holes. What moves is taken from the photograph nearest in time alone, so nobody is drawn twice: each piece of it
 * (a person, mostly) lies on one plane and is cut out by the photograph's matte, over the still world of all of them.
 *
 * It is one full-screen triangle in the view's overlay scene. Before that triangle is drawn, the photographs of each side of the time, and the pieces, are drawn into a target of their own with
 * the view's camera (``onBeforeRender``); its shader then picks and mixes the three. It writes their depth too, so the figures and the phone's marker stand in it.
 *
 * Over a trained splat (``splat``) what moves is the photographs', and the still place is theirs nearest the phone alone (``stillAt``): farther off the splat scores better (docs/scan-replay.md).
 * There is then a second triangle, the photographs' still world behind the splats, to be seen where they leave the picture open.
 *
 * It shows as far from the phone's place as it was measured better (``isShownAt``), whole or not at all, and until its photograph and its page are loaded it shows nothing: the track's sheet
 * (``TrackLayer``) or splats (``PresentLayer``) are there then, as they are without a replay. They leave the present to it (``covers``) only once a frame of it was drawn, and have it back for good where
 * the GPU refuses its programs or its targets.
 */

/** How many times wider than in the photograph a depth step may be drawn, in area. Beyond it the triangle is a streak from a thing to what is behind it, and is left out. */
export const STREAK = 2;

/** More of a pixel than this is a piece's: the still world is not taken from it, or a dark thread stays where somebody's edge was. */
const PIECE = 0.02;
/** A piece shows before a still surface unless that is nearer by this share of the distance: a plane at somebody's middle stands a little behind the floor at their feet. Chosen, not measured. */
const BEFORE = 0.1;

/** How far the mixing at a depth step reaches, in samples of the grid. */
const SOFT = 0.5;

/** Drawn first in the overlay, under the figures and the marker; and behind a splat, after the backdrop. */
const RENDER_ORDER = -5;

const VERTEX = /* glsl */ `
uniform sampler2D uPage;
uniform vec2 uTile, uSize;
uniform vec4 uLens;
varying vec2 vSample;
varying float vLog, vHere;
void main() {
	vec2 at = floor( uv * ( uSize - 1.0 ) + 0.5 );
	vec3 raw = floor( 255.0 * texelFetch( uPage, ivec2( uTile + at ), 0 ).rgb + 0.5 );
	float z = max( ( raw.r * 256.0 + raw.g ) * 0.001, 0.05 );
	vHere = min( raw.b, 1.0 );
	vSample = at + 0.5;
	vLog = log( z );
	vec2 ray = ( vSample / uSize - uLens.zw ) / uLens.xy;
	gl_Position = projectionMatrix * modelViewMatrix * vec4( vec3( ray, 1.0 ) * z, 1.0 );
}`;

const FRAGMENT = /* glsl */ `
uniform sampler2D uPage, uPhoto, uMatte;
uniform vec2 uTile, uSize, uView;
uniform vec4 uLens;
uniform float uRank, uStill, uStreak;
uniform mat4 projectionMatrix;
varying vec2 vSample;
varying float vLog, vHere;
bool has( float flags, float bit ) { return mod( floor( flags / bit ), 2.0 ) > 0.5; }
void main() {
	// How the samples and the depth change across the screen, and so the depth's step from a sample to the next (the three sides of a triangle, as the sheet's).
	vec2 dx = dFdx( vSample ), dy = dFdy( vSample );
	float turn = dx.x * dy.y - dx.y * dy.x;
	vec2 slope = vec2( dFdx( vLog ), dFdy( vLog ) );
	vec2 per = abs( turn ) > 1e-9 ? vec2( slope.x * dy.y - slope.y * dx.y, slope.y * dx.x - slope.x * dy.x ) / turn : vec2( 1e3 );
	bool seam = max( max( abs( per.x ), abs( per.y ) ), abs( per.x - per.y ) ) >= ${EDGE};
	// The samples a pixel holds where the camera is the photograph's, over those it holds here.
	vec2 focal = 0.5 * uView * vec2( projectionMatrix[ 0 ][ 0 ], projectionMatrix[ 1 ][ 1 ] );
	vec2 own = uLens.xy * uSize / focal;
	if ( seam && ( uRank > 0.0 || own.x * own.y > uStreak * abs( turn ) ) ) discard;
	float piece = texture2D( uMatte, vSample / uSize ).r;
#ifdef PIECES
	if ( vHere < 0.999 || piece <= 0.0 ) discard;
	gl_FragDepth = gl_FragCoord.z;
	gl_FragColor = vec4( texture2D( uPhoto, vSample / uSize ).rgb, piece );
#else
	float flags = floor( 255.0 * texelFetch( uPage, ivec2( uTile + floor( vSample ) ), 0 ).b + 0.5 );
	bool confirmed = has( flags, ${FLAGS.confirmed}.0 );
	bool rim = has( flags, ${FLAGS.behind}.0 );
	if ( piece > ${PIECE} || ( uStill > 0.5 && ( rim || has( flags, ${FLAGS.mover}.0 ) ) ) ) discard;
	seam = seam || rim; // beside a piece the photograph may still hold some of it: another's background is better
	if ( uRank > 0.0 && ! confirmed ) discard;
	// Each photograph's surfaces hide its own; a farther one in time shows in the holes of the nearer alone, and a depth step behind them all.
	gl_FragDepth = ( ( seam ? ${RANKS}.0 : uRank ) + gl_FragCoord.z ) / ${RANKS + 1}.0;
	gl_FragColor = vec4( texture2D( uPhoto, vSample / uSize ).rgb, seam ? 0.3 : confirmed ? 1.0 : has( flags, ${FLAGS.measured}.0 ) ? 0.6 : 0.5 );
#endif
}`;

/** The two sides of the time as one picture: the nearer in time where it has one, the other in its holes; where both have a confirmed surface and agree, a cross-fade, so that the still world does
 *  not step. Over it the pieces, by their matte. Where the depth of that picture steps, the pixel is mixed with those around it: the grid's edge is a stair of samples, and half a sample hides it. */
const RESOLVE = /* glsl */ `
uniform sampler2D uBefore, uAfter, uPieces, uBeforeDepth, uAfterDepth, uPiecesDepth;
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
  /** How much of the still place is the photographs': less than 1 over a trained splat alone, 0 while the replay shows nothing. */
  still: number;
  /** Whether a frame of it was drawn yet, or the GPU refused it. */
  state: 'untried' | 'drawn' | 'refused';
}

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';
function publish(status: ReplayStatus): void {
  if (publishes) (window as unknown as { __replay?: ReplayStatus }).__replay = status;
}

/** A picture as a texture of its bytes as they are: colours are not converted, and row 0 is the top. */
function plain(image: ImageBitmap, mipmaps: boolean, format: PixelFormat = RGBAFormat): Texture {
  const texture = new Texture(image);
  texture.format = format;
  texture.flipY = false;
  texture.colorSpace = NoColorSpace;
  texture.generateMipmaps = mipmaps;
  texture.magFilter = mipmaps ? LinearFilter : NearestFilter;
  texture.minFilter = mipmaps ? LinearMipmapLinearFilter : NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

async function bitmapOf(url: string, signal: AbortSignal): Promise<ImageBitmap> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${url} did not load (${response.status})`);
  return createImageBitmap(await response.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
}

/** A photograph and how much of each of its pixels is a piece's. */
interface Photo {
  picture: Texture;
  matte: Texture;
}

/** The pieces' slot, after those of the still world's ``2 * RANKS`` photographs. */
const PIECES_SLOT = 2 * RANKS;

class ReplayDrawing {
  private readonly scene = new Scene();
  private readonly sheet: PlaneGeometry;
  private readonly slots: Mesh<PlaneGeometry, ShaderMaterial>[];
  /** The triangle that shows it over the view, and with it, for a splat, the one behind. */
  private readonly over: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly quads: Mesh<BufferGeometry, ShaderMaterial>[];
  private readonly shared: Record<string, IUniform>;
  private readonly targets: WebGLRenderTarget[];
  private readonly photos: TrackFrames<Photo>;
  private readonly pages = new Map<number, { stop: AbortController; texture: Texture | null }>();
  private readonly pose = createCameraPose();
  private readonly eye = new Vector3();
  private readonly size = new Vector2();
  private plan: ReplayPlan | null = null;
  private shown = '';
  /** ``refused``: the GPU would not link a program of it, or draw into its targets, and it is not shown again in this view. */
  private state: 'untried' | 'drawn' | 'refused' = 'untried';
  private readonly judged = new Set<WebGLProgram>();

  constructor(
    private readonly host: TrackHost,
    private readonly track: TrackIndex,
    trackUrl: string,
    private readonly index: SceneReplay,
    private readonly file: (name: string) => string,
    private readonly splat: boolean,
  ) {
    const order = new Map(track.frames.map((frame, k) => [frame.key, k]));
    this.photos = new TrackFrames<Photo>(
      trackUrl,
      async (base, frame, signal) => {
        const [picture, matte] = await Promise.all([siblingUrl(base, frame.image.file), file(matteOf(index, order.get(frame.key)!))].map((url) => bitmapOf(url, signal)));
        return { picture: plain(picture, true), matte: plain(matte, true, RedFormat) };
      },
      ({ picture, matte }) => {
        for (const texture of [picture, matte]) {
          (texture.image as ImageBitmap).close();
          texture.dispose();
        }
      },
      () => {
        this.shown = '';
      },
      undefined,
      undefined,
      MAX_PHOTOS,
    );
    const { width, height } = index;
    this.sheet = new PlaneGeometry(1, 1, width - 1, height - 1);
    this.slots = Array.from({ length: PIECES_SLOT + 1 }, (_, k) => {
      const material = new ShaderMaterial({
        vertexShader: VERTEX, fragmentShader: FRAGMENT, side: DoubleSide, defines: k === PIECES_SLOT ? { PIECES: 1 } : {},
        uniforms: {
          uPage: { value: null }, uPhoto: { value: null }, uMatte: { value: null }, uTile: { value: new Vector2() }, uSize: { value: new Vector2(width, height) }, uView: { value: this.size },
          uLens: { value: new Vector4() }, uRank: { value: 0 }, uStill: { value: 0 }, uStreak: { value: STREAK },
        },
      });
      const mesh = new Mesh(this.sheet, material);
      mesh.matrixAutoUpdate = false;
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      return mesh;
    });
    this.targets = [0, 1, 2].map(() => {
      const target = new WebGLRenderTarget(1, 1, { minFilter: NearestFilter, magFilter: NearestFilter, depthTexture: new DepthTexture(1, 1) });
      target.texture.colorSpace = NoColorSpace;
      return target;
    });
    const [before, after, pieces] = this.targets;
    this.shared = {
      uBefore: { value: before.texture }, uAfter: { value: after.texture }, uPieces: { value: pieces.texture },
      uBeforeDepth: { value: before.depthTexture }, uAfterDepth: { value: after.depthTexture }, uPiecesDepth: { value: pieces.depthTexture },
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

  /** Sets up what ``t`` shows for the view's camera; whether it has the present: it is shown, and was drawn before. */
  update(t: number, live: boolean, leaveMovers: boolean): boolean {
    const { frames } = this.track;
    let plan = live && this.state !== 'refused' ? planAt(frames, t, leaveMovers) : null;
    let still = 1;
    if (plan && this.host.camera) {
      trackPoseAt(frames, t, this.pose);
      this.host.camera.getWorldPosition(this.eye);
      const away = Math.hypot(...this.pose.position.map((v, k) => v - this.eye.getComponent(k)));
      if (!isShownAt(away, this.splat)) plan = null;
      still = stillAt(away, this.splat);
    }
    this.photos.request(plan ? wantedPhotos(frames, plan) : []);
    this.plan = plan && this.ready(plan) ? plan : null;
    const drawn = this.plan ? this.plan.sources.filter((s) => this.set(s)) : [];
    this.slots.forEach((slot, k) => {
      slot.userData.on = k === PIECES_SLOT ? drawn.some((s) => !s.still) : drawn.some((s) => s.side * RANKS + s.rank === k);
    });
    const shown = this.plan !== null;
    this.shared.uPhase.value = this.plan?.phase ?? 0;
    this.over.material.uniforms.uStill.value = still;
    for (const quad of this.quads) quad.visible = shown;
    const now = `${t}|${shown}|${still}|${drawn.map((s) => s.frame).join()}|${leaveMovers}`;
    if (now !== this.shown) {
      this.shown = now;
      this.host.touch();
    }
    publish({ frame: this.plan ? frames[this.plan.nearest].key : null, t, photos: drawn.length, still: shown ? still : 0, state: this.state });
    return shown && this.state === 'drawn';
  }

  private ready(plan: ReplayPlan): boolean {
    const { page } = tileOf(this.index, plan.nearest);
    const pages = [page, ...(page + 1 < this.index.pages.length ? [page + 1] : [])];
    const first = tileOf(this.index, Math.min(...plan.sources.map((s) => s.frame))).page;
    this.keepPages(new Set([first, ...pages]));
    return !!this.pages.get(page)?.texture && !!this.photos.peek(this.track.frames[plan.nearest].key);
  }

  /** Has the pages ``wanted`` loaded and no other. */
  private keepPages(wanted: Set<number>): void {
    for (const [k, page] of this.pages) {
      if (wanted.has(k)) continue;
      page.stop.abort();
      this.pages.delete(k);
      if (page.texture) (page.texture.image as ImageBitmap).close();
      page.texture?.dispose();
    }
    for (const k of wanted) {
      if (this.pages.has(k)) continue;
      const page = { stop: new AbortController(), texture: null as Texture | null };
      this.pages.set(k, page);
      bitmapOf(this.file(this.index.pages[k]), page.stop.signal).then(
        (image) => {
          if (page.stop.signal.aborted) return image.close();
          page.texture = plain(image, false);
          this.shown = '';
        },
        (error: unknown) => {
          if (!page.stop.signal.aborted) console.warn("A page of the scan's replay did not load; Live is as it is without it:", error);
        },
      );
    }
  }

  /** Puts photograph ``source`` in its slot; false where it is not loaded. */
  private set({ frame: k, side, rank, still }: ReplayPlan['sources'][number]): boolean {
    const frame: TrackFrame = this.track.frames[k];
    const photo = this.photos.get(frame.key);
    const tile = tileOf(this.index, k);
    const page = this.pages.get(tile.page)?.texture;
    if (!photo || !page) return false;
    this.place(this.slots[side * RANKS + rank], frame, photo, page, tile, rank, still);
    if (!still) this.place(this.slots[PIECES_SLOT], frame, photo, page, { ...tile, x: tile.x + this.index.width }, 0, false);
    return true;
  }

  private place(slot: Mesh<PlaneGeometry, ShaderMaterial>, frame: TrackFrame, photo: Photo, page: Texture, tile: { x: number; y: number }, rank: number, still: boolean): void {
    slot.matrix.fromArray(scanPlacement(frame.c2w));
    slot.matrixWorldNeedsUpdate = true;
    const u = slot.material.uniforms;
    u.uPage.value = page;
    u.uPhoto.value = photo.picture;
    u.uMatte.value = photo.matte;
    u.uTile.value.set(tile.x, tile.y);
    u.uLens.value.set(frame.K[0][0] / frame.image.w, frame.K[1][1] / frame.image.h, frame.K[0][2] / frame.image.w, frame.K[1][2] / frame.image.h);
    u.uRank.value = rank;
    u.uStill.value = still ? 1 : 0;
  }

  /** The photographs of each side of the time, and the pieces, each into its target, with the view's camera. Called while the view draws: what it changes of the renderer it puts back. */
  private drawSides(renderer: WebGLRenderer, camera: Camera): void {
    const into = renderer.getRenderTarget();
    const { autoClear } = renderer;
    const shadows = renderer.shadowMap.autoUpdate;
    const alpha = renderer.getClearAlpha();
    if (into) this.size.set(into.width, into.height);
    else renderer.getDrawingBufferSize(this.size);
    const lift = (camera as PerspectiveCamera).projectionMatrix.elements;
    this.shared.uLift.value.set(lift[10], lift[14]);
    this.shared.uSoft.value = SOFT * ((0.5 * this.size.y * lift[5]) / (this.slots[PIECES_SLOT].material.uniforms.uLens.value.y * this.index.height)); // pixels to a sample
    renderer.autoClear = true;
    renderer.shadowMap.autoUpdate = false;
    renderer.setClearAlpha(0);
    this.targets.forEach((target, side) => {
      if (target.width !== this.size.x || target.height !== this.size.y) target.setSize(this.size.x, this.size.y);
      this.slots.forEach((slot, k) => {
        slot.visible = !!slot.userData.on && Math.floor(k / RANKS) === side;
      });
      renderer.setRenderTarget(target);
      if (this.state === 'untried') {
        const gl = renderer.getContext();
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) this.refuse('it cannot draw into its targets');
      }
      renderer.render(this.scene, camera as PerspectiveCamera);
    });
    renderer.setRenderTarget(into);
    renderer.setClearAlpha(alpha);
    renderer.shadowMap.autoUpdate = shadows;
    renderer.autoClear = autoClear;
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
    this.keepPages(new Set());
    this.targets.forEach((target) => {
      target.depthTexture?.dispose();
      target.dispose();
    });
    this.slots.forEach((slot) => slot.material.dispose());
    this.sheet.dispose();
    this.host.touch();
    publish({ frame: null, t: Number.NaN, photos: 0, still: 0, state: this.state });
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
  /** Told each animation frame whether the replay has the present drawn: the track's sheet of it, or its splats, are then left out. */
  covers: { current: boolean };
}

export const ReplayLayer: React.FC<ReplayLayerProps> = ({ host, replay, splat = false, track, covers }) => {
  const now = useRef(track);
  now.current = track;
  const { index, base } = track;
  useEffect(() => {
    if (!host) return;
    const made = new ReplayDrawing(host, index, base, replay.index, replay.file, splat);
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      const { live, clock, objects } = now.current;
      covers.current = made.update(clock(), live, !!objects);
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
