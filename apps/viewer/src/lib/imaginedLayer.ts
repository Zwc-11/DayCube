import * as THREE from 'three';
import type { MomentImagined } from '@daycube/api-client';
import { type ImaginedCloud, parseImaginedPoints } from './imaginedPoints';

/**
 * The Imagined layer in the mesh view (docs/imagined.md): what a model painted where the video saw
 * nothing, as one disc per voxel. A disc is the voxel's size in the world's metres (it grows as the
 * viewer comes near, as the mesh does) and is drawn in the colour painted, unlit, as it is.
 *
 * The layer sits under the real picture, never over it. It is drawn after the mesh and tests its
 * depth against the mesh's. A point lies on a surface of the mesh, so alone it would fight that
 * surface for the pixel; each is moved ``PULL_BACK_VOXELS`` of a voxel away from the viewer along the
 * viewer's own ray (the picture does not move, only the depth it is tested at), and so the mesh wins
 * wherever it is drawn. The mesh is not drawn where no frame covers it while the layer shows
 * (``FrameTexturing.discardUncovered``), so there the points show; where a frame covers it, the frame
 * wins. A point shows where nothing of the mesh stands in front of it.
 */

/** How far each point is pushed behind the surface it lies on, in voxels. A design choice, not a
 * measurement, and one voxel: a point is within half a voxel of its surface, and its disc is a voxel
 * across, so under the disc's far rim the surface is deeper than under its middle by half a voxel over the
 * tangent of the angle between the ray and the surface. A voxel keeps the mesh in front over the whole disc
 * for rays 27 degrees or more off the surface; half a voxel left slivers of each disc over the mesh in the
 * end-to-end test's 37 degree view. Shallower than 27 degrees a sliver of a disc can still show over the
 * mesh: the layer holds no normals to tell the surface's tilt. */
export const PULL_BACK_VOXELS = 1;

/** A disc is at least a pixel across: a voxel far off is a speck, not nothing. */
const MIN_PIXELS = 1;

/** Drawn after the mesh (0) and before the phone's marker and path (1), which show over everything. */
const DRAW_ORDER = 0.5;

const VERTEX = /* glsl */ `
uniform float uVoxel;
uniform float uPull;
uniform float uHeight;
attribute vec3 colour;
varying vec3 vColour;
void main() {
	vec4 seen = modelViewMatrix * vec4( position, 1.0 );
	// Pixels across a voxel at this depth: the view's height in pixels over its height in metres there.
	gl_PointSize = max( uVoxel * 0.5 * uHeight * projectionMatrix[ 1 ][ 1 ] / -seen.z, ${MIN_PIXELS.toFixed(1)} );
	// Along the ray from the eye, in view space where the eye is the origin: the picture's place is kept.
	seen.xyz += normalize( seen.xyz ) * uPull;
	vColour = colour;
	gl_Position = projectionMatrix * seen;
}`;

const FRAGMENT = /* glsl */ `
varying vec3 vColour;
void main() {
	vec2 away = gl_PointCoord - 0.5;
	if ( dot( away, away ) > 0.25 ) discard;
	// The painted colours are sRGB and the canvas is sRGB: written as they are.
	gl_FragColor = vec4( vColour, 1.0 );
}`;

/** Owns the layer's points on the GPU; ``dispose`` releases them. */
export class ImaginedLayer {
  readonly object: THREE.Points;
  readonly count: number;
  private readonly material: THREE.ShaderMaterial;
  private readonly size = new THREE.Vector2();

  constructor(cloud: ImaginedCloud, voxelM: number) {
    this.count = cloud.count;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(cloud.positions, 3));
    geometry.setAttribute('colour', new THREE.BufferAttribute(cloud.colours, 3, true));
    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: { uVoxel: { value: voxelM }, uPull: { value: PULL_BACK_VOXELS * voxelM }, uHeight: { value: 1 } },
      depthTest: true,
      depthWrite: false,
    });
    this.object = new THREE.Points(geometry, this.material);
    this.object.renderOrder = DRAW_ORDER;
    // The size in pixels depends on the drawing buffer's height, which only the renderer knows.
    this.object.onBeforeRender = (renderer) => {
      this.material.uniforms.uHeight.value = renderer.getDrawingBufferSize(this.size).y;
    };
  }

  /** The points a draw now puts on screen: all of them, or none while the layer is hidden. */
  get drawn(): number {
    return this.object.visible ? this.count : 0;
  }

  dispose(): void {
    this.object.removeFromParent();
    this.object.geometry.dispose();
    this.material.dispose();
  }
}

/** The layer a moment's ``imagined`` describes: its points fetched and read. Rejects when the file cannot be had or is not the points it says. */
export async function loadImaginedLayer(imagined: MomentImagined, signal: AbortSignal): Promise<ImaginedLayer> {
  const response = await fetch(imagined.points, { signal });
  if (!response.ok) throw new Error(`The imagined layer's points did not load (${response.status})`);
  return new ImaginedLayer(parseImaginedPoints(await response.arrayBuffer(), imagined.count), imagined.voxel_m);
}
