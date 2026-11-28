import * as THREE from 'three';
import type { Vec3 } from './meshFrames';

/**
 * What the viewer's camera has in view, as world points: the mesh drawn once into a small render
 * target, each texel's distance read back and put where the camera's ray through the texel's centre
 * ends. ``coveringFrames`` picks the frames to colour the view from with them.
 *
 * The distance is packed into a colour (24 bits over red, green and blue) because WebGL cannot read a
 * depth texture back; zero is the clear colour, the texel where no surface is.
 */

/** Texels along the longer side of the image: 32 by 20 for a 16:10 view, a thousand points at most. */
const LONG_SIDE = 32;

const VERTEX = /* glsl */ `
varying float vDistance;
void main() {
	vec4 view = modelViewMatrix * vec4( position, 1.0 );
	vDistance = -view.z;
	gl_Position = projectionMatrix * view;
}`;

const FRAGMENT = /* glsl */ `
uniform float uFar;
varying float vDistance;
void main() {
	float bits = floor( clamp( vDistance / uFar, 0.0, 1.0 ) * 16777215.0 );
	float red = floor( bits / 65536.0 );
	float green = floor( ( bits - red * 65536.0 ) / 256.0 );
	gl_FragColor = vec4( red, green, bits - red * 65536.0 - green * 256.0, 255.0 ) / 255.0;
}`;

/** Owns the small render target and the material that writes the distances into it. */
export class ViewPoints {
  private readonly target = new THREE.WebGLRenderTarget(LONG_SIDE, LONG_SIDE);
  private readonly material = new THREE.ShaderMaterial({
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    uniforms: { uFar: { value: 1 } },
    side: THREE.DoubleSide,
  });
  private readonly pixels = new Uint8Array(4 * LONG_SIDE * LONG_SIDE);
  private readonly clear = new THREE.Color();
  private readonly point = new THREE.Vector3();

  /**
   * The points of the surfaces ``scene`` holds that ``camera`` sees, one for each texel of the image
   * with a surface in it. ``scene`` is drawn with this material in place of its own; the render
   * target, the clear colour and ``scene``'s material are put back as they were.
   */
  sample(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera): Vec3[] {
    const wide = camera.aspect >= 1;
    const width = wide ? LONG_SIDE : Math.max(1, Math.round(LONG_SIDE * camera.aspect));
    const height = wide ? Math.max(1, Math.round(LONG_SIDE / camera.aspect)) : LONG_SIDE;
    this.target.setSize(width, height);
    this.material.uniforms.uFar.value = camera.far;

    const previous = renderer.getRenderTarget();
    const clearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clear);
    renderer.setClearColor(0x000000, 1);
    renderer.setRenderTarget(this.target);
    scene.overrideMaterial = this.material;
    try {
      renderer.render(scene, camera);
    } finally {
      scene.overrideMaterial = null;
      renderer.setRenderTarget(previous);
      renderer.setClearColor(this.clear, clearAlpha);
    }
    renderer.readRenderTargetPixels(this.target, 0, 0, width, height, this.pixels);

    // The projection maps a view-space point (X, Y, -d) to NDC (e0 X / d, e5 Y / d); texel rows run up from the bottom.
    const { elements } = camera.projectionMatrix;
    const points: Vec3[] = [];
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const at = 4 * (row * width + column);
        const packed = this.pixels[at] * 65536 + this.pixels[at + 1] * 256 + this.pixels[at + 2];
        if (packed === 0) continue;
        const distance = (packed / 16777215) * camera.far;
        const ndcX = ((column + 0.5) / width) * 2 - 1;
        const ndcY = ((row + 0.5) / height) * 2 - 1;
        this.point.set((ndcX * distance) / elements[0], (ndcY * distance) / elements[5], -distance).applyMatrix4(camera.matrixWorld);
        points.push([this.point.x, this.point.y, this.point.z]);
      }
    }
    return points;
  }

  dispose(): void {
    this.target.dispose();
    this.material.dispose();
  }
}
