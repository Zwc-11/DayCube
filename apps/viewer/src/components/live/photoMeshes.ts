import { type Camera, DepthTexture, DoubleSide, Mesh, NearestFilter, NoColorSpace, type PerspectiveCamera, type PlaneGeometry, type Scene, ShaderMaterial, Vector2, Vector4, type WebGLRenderer, WebGLRenderTarget } from 'three';
import type { TrackFrame } from '@daycube/api-client';
import { EDGE, scanPlacement } from '../../lib/liveSheet';
import { FLAGS } from '../../lib/replay';
import type { Photo } from './replayPhotos';

/** A photograph lifted on its own depth and drawn into a view's camera, and the targets that several are drawn into: what ``ReplayLayer.tsx`` and ``PaintedLayer.tsx`` share. */

/** How many times wider than in the photograph a depth step may be drawn, in area. Beyond it the triangle is a streak from a thing to what is behind it, and is left out. */
export const STREAK = 2;

/** More of a pixel than this is a piece's: the still world is not taken from it, or a dark thread stays where somebody's edge was. */
const PIECE = 0.02;

/** Of a photograph from another time, what is drawn more than this many times wider than in it, in area, is left out: taken from much farther off, or along a surface that is seen here face on, it
 *  is a blur or a row of splinters, and what is behind it looks better. By eye among 4, 6, 10 and no limit, on two walks. */
const STRETCH = 10;

/** Of a photograph from another time, a sample that no other confirmed is drawn from this far on, metres, where the track has no depth of its own: a step aside moves it little there. Chosen, not measured. */
const FAR_M = 8;

/** The alpha of a confirmed surface goes from ``WHOLE_ALPHA`` at the photograph's border to 1 at this share of its size inside: there it is mixed with one from another time, or the border is a line. */
const BORDER = 0.05;
export const WHOLE_ALPHA = 0.8;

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
uniform float uRank, uRanks, uStill, uStreak;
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
#ifdef FILL
	if ( own.x * own.y > ${STRETCH}.0 * abs( turn ) ) discard;
#endif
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
	bool least = seam;
#ifdef FILL
	// Past the track's reach nothing can be confirmed, and what is far is better than nothing.
	if ( ! confirmed && ( has( flags, ${FLAGS.measured}.0 ) || exp( vLog ) < ${FAR_M}.0 ) ) discard;
	least = least || ! confirmed;
#else
	if ( uRank > 0.0 && ! confirmed ) discard;
#endif
	// Each photograph's surfaces hide its own; a farther one in time shows in the holes of the nearer alone, and a depth step behind them all.
	gl_FragDepth = ( ( least ? uRanks : uRank ) + gl_FragCoord.z ) / ( uRanks + 1.0 );
	vec2 inside = min( vSample / uSize, 1.0 - vSample / uSize );
	float whole = mix( ${WHOLE_ALPHA}, 1.0, smoothstep( 0.0, ${BORDER}, min( inside.x, inside.y ) ) );
	gl_FragColor = vec4( texture2D( uPhoto, vSample / uSize ).rgb, seam ? 0.3 : confirmed ? whole : has( flags, ${FLAGS.measured}.0 ) ? 0.6 : 0.5 );
#endif
}`;

/** A photograph's mesh in a drawing's own scene: ``sheet`` lifted on its depth, ``grid`` samples across and down, for a target of ``view`` pixels that holds ``ranks`` of them. */
export function photoSlot(sheet: PlaneGeometry, grid: Vector2, view: Vector2, defines: Record<string, number>, ranks: number): Mesh<PlaneGeometry, ShaderMaterial> {
  const material = new ShaderMaterial({
    vertexShader: VERTEX, fragmentShader: FRAGMENT, side: DoubleSide, defines,
    uniforms: {
      uPage: { value: null }, uPhoto: { value: null }, uMatte: { value: null }, uTile: { value: new Vector2() }, uSize: { value: grid }, uView: { value: view },
      uLens: { value: new Vector4() }, uRank: { value: 0 }, uRanks: { value: ranks }, uStill: { value: 0 }, uStreak: { value: STREAK },
    },
  });
  const mesh = new Mesh(sheet, material);
  mesh.matrixAutoUpdate = false;
  mesh.frustumCulled = false;
  return mesh;
}

/** Puts ``photo``, frame ``frame``'s, in a slot; ``x``: the first column of its tile there (the pieces' is beside the still world's). */
export function placePhoto(slot: Mesh<PlaneGeometry, ShaderMaterial>, frame: Pick<TrackFrame, 'K' | 'c2w' | 'image'>, photo: Photo, rank: number, still: boolean, x = 0): void {
  slot.matrix.fromArray(scanPlacement(frame.c2w));
  slot.matrixWorldNeedsUpdate = true;
  const u = slot.material.uniforms;
  u.uPage.value = photo.tile;
  u.uPhoto.value = photo.picture;
  u.uMatte.value = photo.matte;
  u.uTile.value.set(x, 0);
  u.uLens.value.set(frame.K[0][0] / frame.image.w, frame.K[1][1] / frame.image.h, frame.K[0][2] / frame.image.w, frame.K[1][2] / frame.image.h);
  u.uRank.value = rank;
  u.uStill.value = still ? 1 : 0;
}

/** A target for photographs, sized when it is first drawn into. */
export function photoTarget(): WebGLRenderTarget {
  const target = new WebGLRenderTarget(1, 1, { minFilter: NearestFilter, magFilter: NearestFilter, depthTexture: new DepthTexture(1, 1) });
  target.texture.colorSpace = NoColorSpace;
  return target;
}

/** Draws ``scene`` with the view's ``camera`` into each of ``targets``, at the view's size (``size``, set here), after ``ready`` has said for the target which slots show. Called while the view
 *  draws: what it changes of the renderer it puts back. */
export function drawPhotos(renderer: WebGLRenderer, camera: Camera, scene: Scene, size: Vector2, targets: readonly WebGLRenderTarget[], ready: (target: number) => void): void {
  const into = renderer.getRenderTarget();
  const { autoClear } = renderer;
  const shadows = renderer.shadowMap.autoUpdate;
  const alpha = renderer.getClearAlpha();
  if (into) size.set(into.width, into.height);
  else renderer.getDrawingBufferSize(size);
  renderer.autoClear = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.setClearAlpha(0);
  targets.forEach((target, k) => {
    if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
    renderer.setRenderTarget(target);
    ready(k);
    renderer.render(scene, camera as PerspectiveCamera);
  });
  renderer.setRenderTarget(into);
  renderer.setClearAlpha(alpha);
  renderer.shadowMap.autoUpdate = shadows;
  renderer.autoClear = autoClear;
}
