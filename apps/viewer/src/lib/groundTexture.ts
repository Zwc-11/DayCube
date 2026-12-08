import type { SceneMeshGroundTexture } from '@daycube/api-client';

/**
 * The ground as the cameras' own pixels (``scene.json``'s ``mesh.ground.texture``, made by ``services/ingest/ingest/splat/groundtex.py``) drawn as one quad in the scan's world.
 * Pure, so that the unit tests can say where its corners are: ``components/live/GroundLayer.tsx`` makes the three.js parts.
 */

/** How far over the plane the quad is drawn, metres, along the world's up (+y: the texture's frame is the scene's, ``u`` = +x and ``v`` = +z, so the plane is level). Two centimetres, the height
 *  the server scored its texture at (``groundtex.py``): the depth buffer tells two surfaces apart at about a thousandth of their distance (24 bits over a near plane of 5 cm and a far one of
 *  2 km: 0.5 mm at 20 m, 12 mm at 100 m), and the quad is polygon-offset toward the viewer besides; it is far under a kerb (10 cm) or a foot, so that nothing looks to float. Stated. */
export const GROUND_LIFT_M = 0.02;

/** The quad is drawn after the memory mesh and the splats (render order): over them it is blended by its confidence, and writes no depth. */
export const GROUND_RENDER_ORDER = 1;

/** The texture's anisotropic filtering: the ground is seen at a grazing angle from the Behind and Above stands, where a plain mip chain blurs it. 8 samples is the usual value at which
 *  the gain levels off; the GPU's own maximum, if lower, is what three.js uses. Stated. */
export const GROUND_ANISOTROPY = 8;

/** The quad of a ground texture: four corners (near corner of texel (0, 0), then along ``u``, then along ``v``, then both), the texture coordinates that put row 0 at the picture's top
 *  (the texture is not flipped), and two triangles. The corners are in the world, ``lift`` metres up. */
export function groundQuad(texture: Pick<SceneMeshGroundTexture, 'origin' | 'u' | 'v' | 'texel_m' | 'width' | 'height'>, lift = GROUND_LIFT_M): { positions: Float32Array; uvs: Float32Array; indices: Uint16Array } {
  const { origin, u, v, texel_m: texel, width, height } = texture;
  const [w, h] = [width * texel, height * texel];
  const corner = (a: number, b: number): [number, number, number] => [origin[0] + a * u[0] + b * v[0], origin[1] + a * u[1] + b * v[1] + lift, origin[2] + a * u[2] + b * v[2]];
  const corners = [corner(0, 0), corner(w, 0), corner(0, h), corner(w, h)];
  return {
    positions: Float32Array.from(corners.flat()),
    uvs: Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1),
    indices: Uint16Array.of(0, 1, 2, 1, 3, 2),
  };
}

/** Whether a texture is something that can be drawn: its picture sizes and its texel are positive and finite, and its frame is three finite numbers each, ``u`` and ``v`` not parallel. Null
 *  for what is, otherwise what is wrong (the layer warns of it once and draws nothing). */
export function groundTextureProblem(texture: SceneMeshGroundTexture, maxTexture: number): string | null {
  const finite = (a: readonly number[]) => a.length === 3 && a.every(Number.isFinite);
  if (!finite(texture.origin) || !finite(texture.u) || !finite(texture.v)) return "the ground texture's frame is not three numbers each";
  if (!(texture.texel_m > 0) || !Number.isFinite(texture.texel_m)) return `the ground texture's texel is ${texture.texel_m} m`;
  if (!Number.isInteger(texture.width) || !Number.isInteger(texture.height) || texture.width < 1 || texture.height < 1) return `the ground texture is ${texture.width} x ${texture.height} texels`;
  if (texture.width > maxTexture || texture.height > maxTexture) return `the ground texture, ${texture.width} x ${texture.height} texels, is over the GPU's ${maxTexture}`;
  const cross = [texture.u[1] * texture.v[2] - texture.u[2] * texture.v[1], texture.u[2] * texture.v[0] - texture.u[0] * texture.v[2], texture.u[0] * texture.v[1] - texture.u[1] * texture.v[0]];
  if (Math.hypot(cross[0], cross[1], cross[2]) < 1e-6) return 'the ground texture\'s u and v are along one line';
  return null;
}
