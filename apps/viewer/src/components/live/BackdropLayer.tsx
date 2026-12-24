import React, { useEffect } from 'react';
import { BufferAttribute, BufferGeometry, ClampToEdgeWrapping, DataTexture, LinearFilter, Mesh, NoColorSpace, ShaderMaterial, type Texture, TextureLoader, Vector2 } from 'three';
import { type BackdropProp, RAMP_TEXELS, rampTexels } from '../../lib/backdrop';
import type { TrackHost } from './TrackLayer';

/**
 * The backdrop of a scan (``lib/backdrop.ts``): one triangle over the whole view, drawn first in the memory layer's scene with no depth read or written, so
 * that everything the scan holds is over it. Each pixel is the place its ray meets: above the horizon the sky's (or a room's) colour at that elevation, below
 * it the ground's map where the ray meets the ground's plane. It is soft and coarse, and so reads as not filmed. Nothing is drawn in React.
 */

interface BackdropLayerProps {
  /** The view's scenes; null until the view has made them. */
  host: TrackHost | null;
  backdrop: BackdropProp;
}

/** Before everything else in its scene (the mesh and the splats are 0). */
const RENDER_ORDER = -1;

/** The ground turns into the sky over this many degrees under the horizon: far ground is in haze, and a sharp line would look filmed. Chosen by eye. */
const HAZE_DEG = 2;

const VERTEX = /* glsl */ `
varying vec3 vRay;
void main() {
	// The ray through this corner of the view: the far plane's point in the camera's axes, turned into the world's.
	vRay = transpose( mat3( viewMatrix ) ) * ( inverse( projectionMatrix ) * vec4( position.xy, 1.0, 1.0 ) ).xyz;
	gl_Position = vec4( position.xy, 1.0, 1.0 );
}`;

const FRAGMENT = /* glsl */ `
varying vec3 vRay;
uniform sampler2D uAbove;
uniform sampler2D uGround;
uniform float uPlane;
uniform vec2 uMin;
uniform vec2 uMax;
void main() {
	vec3 ray = normalize( vRay );
	float deg = degrees( asin( clamp( ray.y, -1.0, 1.0 ) ) );
	float down = cameraPosition.y - uPlane;
	#ifdef ABOVE
	vec3 colour = texture2D( uAbove, vec2( ( max( deg, 0.0 ) + 0.5 ) / ${RAMP_TEXELS.toFixed(1)}, 0.5 ) ).rgb;
	#else
	if ( deg >= 0.0 || down <= 0.0 ) discard;
	vec3 colour = vec3( 0.0 );
	#endif
	#ifdef GROUND
	if ( deg < 0.0 && down > 0.0 ) {
		vec2 at = cameraPosition.xz - ray.xz * down / ray.y;
		vec3 ground = texture2D( uGround, ( at - uMin ) / ( uMax - uMin ) ).rgb;
		#ifdef ABOVE
		colour = mix( ground, colour, smoothstep( -${HAZE_DEG.toFixed(1)}, 0.0, deg ) );
		#else
		colour = ground;
		#endif
	}
	#endif
	// The colours are sRGB and the canvas is sRGB: written as they are.
	gl_FragColor = vec4( colour, 1.0 );
}`;

/** What the end-to-end tests read (``window.__backdrop``, development and test builds): whether the backdrop is in the scene. */
function publish(drawn: boolean): void {
  if (import.meta.env.DEV || import.meta.env.MODE === 'test') (window as unknown as { __backdrop?: { drawn: boolean } }).__backdrop = { drawn };
}

/** ``texture`` read smoothly and to its edge's colour outside it, its bytes as they are. */
function soft<T extends Texture>(texture: T): T {
  texture.flipY = false; // row 0 is the least z
  texture.colorSpace = NoColorSpace;
  texture.generateMipmaps = false;
  texture.minFilter = texture.magFilter = LinearFilter;
  texture.wrapS = texture.wrapT = ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return texture;
}

export const BackdropLayer: React.FC<BackdropLayerProps> = ({ host, backdrop }) => {
  const { above, ground } = backdrop;
  useEffect(() => {
    const scene = host?.memory;
    if (!host || !scene) return;
    let alive = true;
    let release = () => {};
    void (async () => {
      const map = ground && soft(await new TextureLoader().loadAsync(ground.url));
      if (!alive) return map?.dispose();
      const ramp = above && soft(new DataTexture(rampTexels(above), RAMP_TEXELS, 1));
      const material = new ShaderMaterial({
        vertexShader: VERTEX,
        fragmentShader: FRAGMENT,
        defines: { ...(ramp && { ABOVE: 1 }), ...(map && { GROUND: 1 }) },
        uniforms: {
          uAbove: { value: ramp },
          uGround: { value: map },
          uPlane: { value: ground?.plane ?? 0 },
          uMin: { value: new Vector2(...(ground?.min ?? [0, 0])) },
          uMax: { value: new Vector2(...(ground?.max ?? [1, 1])) },
        },
        depthTest: false,
        depthWrite: false,
      });
      const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(Float32Array.of(-1, -1, 0, 3, -1, 0, -1, 3, 0), 3)); // covers the view
      const mesh = new Mesh(geometry, material);
      mesh.name = 'backdrop';
      mesh.frustumCulled = false;
      mesh.renderOrder = RENDER_ORDER;
      scene.add(mesh);
      release = () => {
        mesh.removeFromParent();
        geometry.dispose();
        material.dispose();
        map?.dispose();
        ramp?.dispose();
      };
      publish(true);
      host.touch(1000);
    })().catch((error: unknown) => console.warn("The scan's backdrop did not load:", error));
    return () => {
      alive = false;
      release();
      publish(false);
      host.touch();
    };
  }, [host, above, ground]);
  return null;
};
