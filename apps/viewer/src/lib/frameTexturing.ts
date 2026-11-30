import * as THREE from 'three';
import type { MeshFramesIndex } from '@daycube/api-client';
import { ACTIVE, MOVER_ALPHA_BELOW, PICTURE_FAR_M, PICTURE_NEAR_M, coveringFrames, packMask, pictureMatrix } from './meshFrames';
import { ViewPoints } from './viewPoints';

/**
 * Colours a scan's mesh from the video frames that saw each spot: projective texturing with an
 * occlusion test, in place of the 4 cm blur of the vertex colours.
 *
 * Up to ``ACTIVE`` frames are drawn from at once, the ones that between them hold most of what the
 * viewer sees (``coveringFrames``, from a coarse depth image of the view), then the ones that looked
 * most as the viewer does. For each fragment and each of them the shader projects the spot into the
 * frame's picture (``pictureMatrix``) and takes the picture's colour where the spot is in front of
 * the camera, inside the picture and not hidden from the frame. Hidden is shadow mapping: when a
 * frame becomes active the mesh is drawn once from its camera into a depth map, and a spot farther
 * than that map's surface there is behind it. Neither test is a switch: a frame's cover of a spot
 * falls to zero toward its picture's border and across a shadow's edge. A frame's weight is that
 * cover times a factor that favours the frame whose view of the spot is most like the viewer's; the
 * colours are mixed by those weights (``MIX_SHARPNESS``), and the vertex colour is mixed in by the
 * share of the spot that no frame covers: a spot fully covered by one frame is that frame's
 * colour, a spot no frame covers is as it was before, and between them the colours fade into each
 * other. While the Imagined layer shows (``discardUncovered``) a spot that no frame covers at all
 * is not drawn, so that what a model painted behind it is seen: real frames win where there are
 * frames, and the vertex colours are only the mesh's fallback.
 *
 * It is the mesh's own ``MeshBasicMaterial`` with a few lines added, so tone mapping, fog and the
 * output colour space are the ones the vertex colours had; the pictures are sRGB textures and the
 * mean is taken in linear light.
 */

/** Texels along the longer side of a depth map: for a frame of 53 degrees, one texel is about 1 cm at 5 m. */
const DEPTH_LONG_SIDE = 512;

/**
 * How far in front of the depth map's surface, in metres, a spot may be and still count as seen.
 * The map is sampled at the nearest texel, whose surface can lie a little in front of the spot
 * (on a grazing floor 5 m away a texel spans some 5 cm of depth), and the mesh itself is only known
 * to its 4 cm voxels; without the bias such surfaces shadow themselves in specks. Two voxels. An
 * occluder thinner than this is thinner than the mesh can show anyway.
 */
const DEPTH_BIAS_M = 0.08;

/** The weight of a frame is the cosine of the angle between its direction to the spot and the
 * viewer's, raised to this: at 10 degrees 0.8, at 20 degrees 0.4, at 30 degrees 0.1. */
const WEIGHT_POWER = 16;

/** Added to every weight so a spot seen only from far off still takes that frame's colour. */
const WEIGHT_FLOOR = 1e-4;

/**
 * How the frames' colours are mixed at a spot: each frame counts by its weight over the largest
 * weight there, raised to this. At 1 that is the weighted mean. Higher, the best frame wins and the
 * others count only where they come close to it, which is where two frames' weights cross (a
 * frame's weight still falls to zero smoothly, so the hand-over narrows but does not jump). Frames'
 * pictures agree only as far as their poses and the mesh do, so a mean of frames with comparable
 * weights draws a surface twice, a little apart; a spot far from every frame is such a case, for
 * all frames then look at it much alike. ``FrameTexturing.sharpness`` changes it while running.
 *
 * Measured on held-out keyframes with runs of 7-9 neighbouring frames removed, so that the view is
 * far from every frame (an office, 3 test frames, and a truck, 18): the render's detail (its mean
 * image gradient over the real frame's, on the drawn pixels) was 0.85 and 0.68 at 1, 0.96 and 0.74
 * at 4, 0.97 and 0.78 at 16, where the hard seams between frames show again; the mix of 4 frames
 * that came before drew 0.99 and 0.73. 4 is the lowest value tried that brings the detail lost to
 * mixing back to near that level before seams show. Its PSNR is 0.2-0.3 dB lower than at 1 (12.8
 * and 12.2 dB against 13.1 and 12.4), because PSNR rewards blur.
 */
export const MIX_SHARPNESS = 4;

/**
 * A frame's cover falls from 1 to 0 over this fraction of its picture's width (and of its height) at
 * each border. The frame's pose is known to a few centimetres and its lens bends the picture a
 * little, both most at the border, so the last tenth is not trusted; and the middle four fifths of a
 * picture keep their colour unmixed. A tenth of a view 3 m across is 30 cm, several times the pose's
 * error, and the frame that takes over there is already covering that spot.
 */
const FEATHER = 0.1;

/**
 * How soft the shadow test is, in metres: the share of a spot a frame sees falls from 1 to 0 as the
 * spot's depth passes the map's surface by more than ``DEPTH_BIAS_M``, over this much further, and
 * the map is read at four points up to half this far either side of the spot (a band across the
 * picture), so a shadow's edge fades over about a band and not in one texel. One voxel: the mesh
 * cannot place an occluder's edge better than that.
 */
const SOFT_BAND_M = 0.04;

/** Ceiling on a surface's tilt, the tangent of the angle between its normal and a frame's ray (0 face
 * on, 20 at 87 degrees). The depth tolerance of the shadow test grows with the tilt, because a tap
 * beside the spot sees a tilted surface nearer by that much for each metre across; and a surface that
 * edge-on is no frame's to colour well anyway. */
const MAX_TILT = 20;

/** The active set is worked out again once the eye has moved 15 cm or turned 5 degrees since it last
 * was: each change costs a picture's load and a depth map, so it is not made every frame. */
const MOVE_M = 0.15;
const COS_TURN = Math.cos((5 * Math.PI) / 180);

/** A GLSL float literal: ``100`` is an int there. */
const glsl = (n: number): string => (Number.isInteger(n) ? n.toFixed(1) : String(n));

/** The depth pass draws the mesh through the frame's picture matrix: a point's (u, v) in [0, 1] become
 * the clip space's [-1, 1], so the depth map is read at (u, v) as it is (it is upside down on the
 * screen, which nothing minds), and its depth is the picture camera's. */
const DEPTH_VERTEX = /* glsl */ `
uniform mat4 uToPicture;
void main() {
	vec4 p = uToPicture * modelMatrix * vec4( position, 1.0 );
	gl_Position = vec4( 2.0 * p.xyz - p.w, p.w );
}`;
const DEPTH_FRAGMENT = /* glsl */ `void main() { gl_FragColor = vec4( 1.0 ); }`;

const VERTEX_PARS = /* glsl */ `varying vec3 vFrameWorld;`;
const VERTEX_USE = /* glsl */ `vFrameWorld = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;`;

/**
 * The loop is unrolled by three.js (a sampler array is indexed by constants only), its body pasted
 * once per frame: so the body is a block of its own.
 *
 * ``cover`` is the frame's share of the spot, in [0, 1]: its picture's weight (1 inside, 0 at and
 * beyond the border) times the share of the spot it sees. ``uncovered`` is the share left to the
 * vertex colour, the product of what each frame leaves.
 */
const FRAGMENT_PARS = /* glsl */ `
uniform sampler2D uPicture[ ${ACTIVE} ];
uniform sampler2D uDepth[ ${ACTIVE} ];
uniform mat4 uToPicture[ ${ACTIVE} ];
uniform vec3 uOrigin[ ${ACTIVE} ];
uniform vec2 uFocal[ ${ACTIVE} ];
uniform float uOn[ ${ACTIVE} ];
uniform float uSharp;
uniform float uDiscardUncovered;
varying vec3 vFrameWorld;

const float FRAME_NEAR = ${glsl(PICTURE_NEAR_M)};
const float FRAME_FAR = ${glsl(PICTURE_FAR_M)};

float pictureWeight( vec2 q ) {
	return smoothstep( 0.0, ${glsl(FEATHER)}, min( min( q.x, 1.0 - q.x ), min( q.y, 1.0 - q.y ) ) );
}

// Where the depth map is read around a spot, in half bands: four points on a square turned by 18
// degrees, so that along either axis of the picture no two share an offset, and an edge crossing
// them is crossed in four steps, not two.
const vec2 TAPS[ 4 ] = vec2[ 4 ]( vec2( -1.0, -0.33 ), vec2( 0.33, -1.0 ), vec2( 1.0, 0.33 ), vec2( -0.33, 1.0 ) );

// The share of a spot that a frame sees. q is the spot in the picture, w its depth along the frame's
// forward, reach half the soft band as a fraction of the picture, and slack how much deeper than the
// map's surface the spot may be on this tilted surface before it counts as hidden.
float seenShare( sampler2D depthMap, vec2 q, float w, vec2 reach, float slack ) {
	float seen = 0.0;
	for ( int k = 0; k < 4; k ++ ) {
		float stored = texture2D( depthMap, q + TAPS[ k ] * reach ).r;
		float surface = FRAME_NEAR * FRAME_FAR / ( FRAME_FAR - stored * ( FRAME_FAR - FRAME_NEAR ) );
		float hidden = smoothstep( ${glsl(DEPTH_BIAS_M)} + slack, ${glsl(DEPTH_BIAS_M + SOFT_BAND_M)} + slack, w - surface );
		seen += 1.0 - hidden;
	}
	return 0.25 * seen;
}

vec3 frameColour( vec3 vertexColour ) {
	vec3 toEye = normalize( vFrameWorld - cameraPosition );
	// A vector along the surface's normal (the facet's, from the screen-space slope): only its direction is used.
	vec3 facet = cross( dFdx( vFrameWorld ), dFdy( vFrameWorld ) );
	vec3 colours[ ${ACTIVE} ];
	float weights[ ${ACTIVE} ];
	float uncovered = 1.0;
	float heaviest = 0.0;
	// First pass: each frame's colour and weight here.
	#pragma unroll_loop_start
	for ( int i = 0; i < ${ACTIVE}; i ++ ) {
		colours[ i ] = vec3( 0.0 );
		weights[ i ] = 0.0;
		// A free slot costs nothing: uOn is a uniform, so every fragment takes the same branch.
		if ( uOn[ i ] > 0.5 ) {
			vec4 p = uToPicture[ i ] * vec4( vFrameWorld, 1.0 );
			float w = max( p.w, FRAME_NEAR );
			vec3 q = p.xyz / w;
			vec3 ray = vFrameWorld - uOrigin[ i ];
			// How far the surface's depth moves for each metre across the ray, tan of the angle between
			// the ray and the normal: a tap beside the spot may see the surface that much nearer.
			float tilt = min( length( cross( facet, ray ) ) / max( abs( dot( facet, ray ) ), 1e-12 ), ${glsl(MAX_TILT)} );
			// Sampled whatever p says, so that the samples are in uniform control flow.
			vec4 texel = texture2D( uPicture[ i ], q.xy );
			colours[ i ] = texel.rgb;
			float seen = seenShare( uDepth[ i ], q.xy, w, ${glsl(SOFT_BAND_M / 2)} * uFocal[ i ] / w, ${glsl(SOFT_BAND_M)} * tilt );
			// The picture's alpha is the frame's mover mask (a frame with none is opaque): where the frame saw something that moved it does
			// not cover the spot, so the next frame that does, or none, gives the colour.
			float still = texel.a >= ${glsl(MOVER_ALPHA_BELOW)} ? 1.0 : 0.0;
			float cover = p.w > FRAME_NEAR && p.w < FRAME_FAR ? pictureWeight( q.xy ) * seen * still : 0.0;
			float alike = max( dot( normalize( ray ), toEye ), 0.0 );
			weights[ i ] = cover * ( ${glsl(WEIGHT_FLOOR)} + pow( alike, ${glsl(WEIGHT_POWER)} ) );
			heaviest = max( heaviest, weights[ i ] );
			uncovered *= 1.0 - cover;
		}
	}
	#pragma unroll_loop_end
	// No frame covers the spot: the vertex colour, as before, or nothing while the Imagined layer shows.
	if ( heaviest <= 0.0 ) {
		if ( uDiscardUncovered > 0.5 ) discard;
		return vertexColour;
	}
	// Second pass: the mix, each frame by its weight over the heaviest, raised to the sharpness.
	vec3 sum = vec3( 0.0 );
	float shares = 0.0;
	#pragma unroll_loop_start
	for ( int i = 0; i < ${ACTIVE}; i ++ ) {
		// A frame that does not cover the spot has weight zero and no share.
		if ( weights[ i ] > 0.0 ) {
			float share = pow( weights[ i ] / heaviest, uSharp );
			sum += share * colours[ i ];
			shares += share;
		}
	}
	#pragma unroll_loop_end
	return mix( vertexColour, sum / shares, 1.0 - uncovered );
}`;
const FRAGMENT_USE = /* glsl */ `diffuseColor.rgb = frameColour( diffuseColor.rgb );`;

interface Slot {
  /** Index into the index's frames, -1 while free. */
  frame: number;
  /** The frame's depth map. Kept for the slot's life, so a new frame costs one pass, not an allocation. */
  target: THREE.WebGLRenderTarget;
  /** Bumped when the slot is released: a picture still loading for the frame before is dropped. */
  loading: number;
}

/** An image's pixels exactly as stored (no colour conversion, no premultiplication), rows from the top. */
async function pixels(url: string): Promise<ImageData> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} for ${url}`);
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const g = canvas.getContext('2d', { willReadFrequently: true })!;
  g.imageSmoothingEnabled = false;
  g.drawImage(bitmap, 0, 0);
  bitmap.close();
  return g.getImageData(0, 0, canvas.width, canvas.height);
}

/**
 * Owns what colouring a mesh from frames takes on the GPU: ``ACTIVE`` depth maps for the slots'
 * life and the pictures of the frames now active, no others. ``dispose`` releases all of it, and
 * a picture that arrives after that or after its frame left is released as it arrives.
 */
export class FrameTexturing {
  /** The mesh's material: the vertex colours, replaced where the frames saw the surface. */
  readonly material: THREE.MeshBasicMaterial;
  /** The indices (into the index's frames) of the frames now active, the best first. */
  active: readonly number[] = [];

  /** How sharply the best frame wins the mix (``MIX_SHARPNESS``), kept at zero or more: the shader raises to it. */
  get sharpness(): number {
    return this.uniforms.uSharp.value;
  }

  set sharpness(value: number) {
    this.uniforms.uSharp.value = Math.max(0, value);
  }

  /**
   * Whether a spot that no active frame covers (every frame's weight there is zero) is left undrawn instead of
   * in its vertex colour. It is for the Imagined layer, whose points lie behind such spots; the colour of every
   * other spot is the same either way. It takes effect once every active frame's picture is in: until then a
   * frame covers nothing yet, and the mesh would be holes where it is about to be drawn.
   */
  discardUncovered = false;

  private readonly slots: Slot[];
  private readonly loader = new THREE.TextureLoader();
  private readonly depthScene = new THREE.Scene();
  private readonly depthMaterial: THREE.ShaderMaterial;
  private readonly uniforms = {
    uPicture: { value: Array<THREE.Texture | null>(ACTIVE).fill(null) },
    uDepth: { value: [] as THREE.Texture[] },
    uToPicture: { value: Array.from({ length: ACTIVE }, () => new THREE.Matrix4()) },
    uOrigin: { value: Array.from({ length: ACTIVE }, () => new THREE.Vector3()) },
    uFocal: { value: Array.from({ length: ACTIVE }, () => new THREE.Vector2()) },
    uOn: { value: Array<number>(ACTIVE).fill(0) },
    uSharp: { value: MIX_SHARPNESS },
    uDiscardUncovered: { value: 0 },
  };
  /** Where the viewer was and looked when the active set was last worked out. */
  private readonly eye = new THREE.Vector3();
  private readonly facing = new THREE.Vector3();
  private readonly seen = new THREE.Vector3();
  private readonly view: ViewPoints;
  private looked = false;
  private disposed = false;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    meshes: readonly THREE.Mesh[],
    private readonly index: MeshFramesIndex,
    private readonly pictures: string,
    private readonly onChange: () => void
  ) {
    // Eight pictures and eight depth maps: every texture unit WebGL 2 promises. A GPU with fewer
    // cannot link the shader; the mesh is then drawn from its vertex colours (see MeshView).
    if (renderer.capabilities.maxTextures < 2 * ACTIVE) {
      throw new Error(`${renderer.capabilities.maxTextures} texture units; colouring from frames takes ${2 * ACTIVE}`);
    }
    this.view = new ViewPoints();
    const [width, height] = index.size;
    const k = DEPTH_LONG_SIDE / Math.max(width, height);
    const [w, h] = [Math.max(1, Math.round(width * k)), Math.max(1, Math.round(height * k))];
    this.slots = Array.from({ length: ACTIVE }, () => ({
      frame: -1,
      target: new THREE.WebGLRenderTarget(w, h, { depthTexture: new THREE.DepthTexture(w, h) }),
      loading: 0,
    }));
    this.uniforms.uDepth.value = this.slots.map((slot) => slot.target.depthTexture!);

    this.depthMaterial = new THREE.ShaderMaterial({
      vertexShader: DEPTH_VERTEX,
      fragmentShader: DEPTH_FRAGMENT,
      uniforms: { uToPicture: { value: this.uniforms.uToPicture.value[0] } },
      side: THREE.DoubleSide,
      colorWrite: false,
    });
    // The depth pass draws the mesh's own geometry from the picture's camera, not the viewer's: so
    // no culling by the viewer's frustum, and the scene's matrices are the display scene's, as of now.
    this.depthScene.matrixWorldAutoUpdate = false;
    for (const source of meshes) {
      source.updateWorldMatrix(true, false);
      const copy = new THREE.Mesh(source.geometry, this.depthMaterial);
      copy.matrixAutoUpdate = false;
      copy.matrixWorld.copy(source.matrixWorld);
      copy.frustumCulled = false;
      this.depthScene.add(copy);
    }

    this.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    this.material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${VERTEX_PARS}`)
        .replace('#include <project_vertex>', `#include <project_vertex>\n${VERTEX_USE}`);
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\n${FRAGMENT_PARS}`)
        .replace('#include <color_fragment>', `#include <color_fragment>\n${FRAGMENT_USE}`);
    };
  }

  /**
   * Looks at the viewer's camera, and when it has moved or turned enough to change which frames suit
   * its view, makes them active: the mesh is drawn once into a coarse depth image of the view
   * (``ViewPoints``) for ``coveringFrames`` to choose from. Frames that left give up their picture,
   * frames that came get a depth map now and their picture when it loads (``onChange`` says it has).
   * Call it before drawing.
   */
  update(camera: THREE.PerspectiveCamera): readonly number[] {
    const active = this.choose(camera);
    const pictures = this.slots.every((slot, i) => slot.frame < 0 || this.uniforms.uOn.value[i] > 0);
    this.uniforms.uDiscardUncovered.value = this.discardUncovered && pictures ? 1 : 0;
    return active;
  }

  private choose(camera: THREE.PerspectiveCamera): readonly number[] {
    camera.getWorldDirection(this.facing);
    if (this.looked && camera.position.distanceTo(this.eye) < MOVE_M && this.facing.dot(this.seen) > COS_TURN) return this.active;
    this.looked = true;
    this.eye.copy(camera.position);
    this.seen.copy(this.facing);
    const points = this.view.sample(this.renderer, this.depthScene, camera);
    const want = coveringFrames(points, this.index.frames, [this.eye.x, this.eye.y, this.eye.z], [this.facing.x, this.facing.y, this.facing.z], ACTIVE);
    const same = want.length === this.active.length && want.every((k) => this.active.includes(k));
    this.active = want;
    if (same) return want;
    this.slots.forEach((slot, i) => {
      if (slot.frame >= 0 && !want.includes(slot.frame)) this.release(i);
    });
    for (const k of want) {
      if (!this.slots.some((slot) => slot.frame === k)) this.assign(this.slots.findIndex((slot) => slot.frame < 0), k, camera);
    }
    return want;
  }

  dispose(): void {
    this.disposed = true;
    this.slots.forEach((slot, i) => {
      this.release(i);
      slot.target.dispose();
    });
    this.material.dispose();
    this.depthMaterial.dispose();
    this.view.dispose();
  }

  private assign(i: number, frame: number, camera: THREE.Camera): void {
    const slot = this.slots[i];
    const { file, mover, position, fx, fy } = this.index.frames[frame];
    slot.frame = frame;
    this.uniforms.uToPicture.value[i].fromArray(pictureMatrix(this.index.frames[frame]));
    this.uniforms.uOrigin.value[i].fromArray(position);
    this.uniforms.uFocal.value[i].set(fx, fy);
    this.renderDepth(i, camera);
    const generation = slot.loading;
    this.load(this.pictures + encodeURIComponent(file), mover ? this.pictures + encodeURIComponent(mover) : null).then(
      (picture) => {
        if (this.disposed || slot.loading !== generation) {
          picture.dispose();
          return;
        }
        picture.colorSpace = THREE.SRGBColorSpace;
        picture.flipY = false; // v counts down from the picture's top row (lib/meshFrames.ts)
        this.uniforms.uPicture.value[i] = picture;
        this.uniforms.uOn.value[i] = 1;
        this.onChange();
      },
      (error: unknown) => console.warn(`The mesh's frame ${file} did not load:`, error)
    );
  }

  /**
   * A frame's picture as a texture. With a mover mask the picture is decoded and the mask packed into its alpha (``packMask``), so that the
   * mask costs no texture unit: the mix already holds ``ACTIVE`` pictures and ``ACTIVE`` depth maps, the 16 units WebGL 2 guarantees. A
   * mask that cannot be had leaves the frame covering as it does without one.
   */
  private async load(pictureUrl: string, maskUrl: string | null): Promise<THREE.Texture> {
    if (!maskUrl) return this.loader.loadAsync(pictureUrl);
    try {
      const [picture, mask] = await Promise.all([pixels(pictureUrl), pixels(maskUrl)]);
      const grey = new Uint8Array(mask.width * mask.height);
      for (let k = 0; k < grey.length; k++) grey[k] = mask.data[4 * k];
      packMask(picture.data, picture.width, picture.height, grey, mask.width, mask.height);
      const texture = new THREE.DataTexture(new Uint8Array(picture.data.buffer), picture.width, picture.height, THREE.RGBAFormat);
      texture.generateMipmaps = true;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.magFilter = THREE.LinearFilter;
      texture.needsUpdate = true;
      return texture;
    } catch (error) {
      console.warn(`The mesh frame's mover mask ${maskUrl} did not load; the frame covers all of its picture:`, error);
      return this.loader.loadAsync(pictureUrl);
    }
  }

  private release(i: number): void {
    const slot = this.slots[i];
    slot.frame = -1;
    slot.loading++;
    this.uniforms.uPicture.value[i]?.dispose();
    this.uniforms.uPicture.value[i] = null;
    this.uniforms.uOn.value[i] = 0;
  }

  /** The mesh from the frame's camera into the slot's depth map: once, when the frame becomes active. */
  private renderDepth(i: number, camera: THREE.Camera): void {
    this.depthMaterial.uniforms.uToPicture.value = this.uniforms.uToPicture.value[i];
    const previous = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.slots[i].target);
    this.renderer.render(this.depthScene, camera);
    this.renderer.setRenderTarget(previous);
  }
}

/**
 * What colours the mesh from a moment's frames, whose pictures are fetched from ``pictures`` (the
 * folder's URL, ending in a slash); null when there are none to draw from (the mesh is then drawn
 * from its vertex colours).
 */
export function createFrameTexturing(
  renderer: THREE.WebGLRenderer,
  meshes: readonly THREE.Mesh[],
  index: MeshFramesIndex,
  pictures: string,
  onChange: () => void
): FrameTexturing | null {
  return Array.isArray(index.frames) && index.frames.length ? new FrameTexturing(renderer, meshes, index, pictures, onChange) : null;
}
