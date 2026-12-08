/**
 * The key light of the detailed models (``components/live/shadowRig.ts``) is a directional light with a shadow map, whose orthographic camera is fitted each
 * frame to the things in view: a map that covers a whole scene gives the people in it a few texels each, and one fitted to them a few centimetres a texel.
 * Pure: the fit is arithmetic on spheres, so that the unit tests can say that every object is inside it.
 */

export type Vec3 = [number, number, number];

/** A thing that casts a shadow, as a sphere: its middle and the radius that holds all of it. */
export interface Caster {
  centre: Vec3;
  radius: number;
}

/** The sun's height over the horizon, degrees, and the way it stands round the ground (degrees from the ground basis' first axis): stated. A sun 55 degrees up
 *  throws a shadow 0.7 of a thing's height long, long enough to read as a shadow and short enough not to leave the picture; the azimuth is arbitrary (the scan has
 *  no compass) and fixed, so that the shadows of a scene all fall the same way and do not turn with the camera. */
export const SUN_ELEVATION_DEG = 55;
export const SUN_AZIMUTH_DEG = 40;

/** The shadow camera's box is this much wider than the things it holds, metres on each side: the soft edge of a shadow (PCF) reads texels past it, and what is
 *  just outside the box is lit. Stated; 0.5 m is some ten texels of a 1024 px map over a 20 m box. */
export const SHADOW_PAD_M = 0.5;

/** How far behind the things, along the light, the ground that receives their shadows is counted, metres: a shadow falls on the ground under a thing, which is up to
 *  its height lower than the thing along a vertical light and farther along a slanting one; 4 m is more than any pedestrian or car is tall, and a point beyond
 *  the box's far plane is lit. Stated. */
export const SHADOW_DEPTH_M = 4;

/** The shadow camera's near plane, metres: anything but zero; a centimetre is far under the pad that keeps the nearest caster from it. */
export const SHADOW_NEAR_M = 0.01;

/** The shadow map's side in texels: stated; 1024 is the smallest square in which a 20 m box (a street's width and length of figures) has texels of 2 cm. */
export const SHADOW_MAP_PX = 1024;

/** The unit vector from the ground towards the sun, in a world whose ground has unit normal ``up`` and the unit vector ``e1`` along it. */
export function sunDirection(up: Vec3, e1: Vec3, elevationDeg = SUN_ELEVATION_DEG, azimuthDeg = SUN_AZIMUTH_DEG): Vec3 {
  const e2: Vec3 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
  const [el, az] = [(elevationDeg * Math.PI) / 180, (azimuthDeg * Math.PI) / 180];
  const [along, rise] = [Math.cos(el), Math.sin(el)];
  return [0, 1, 2].map((k) => along * (Math.cos(az) * e1[k] + Math.sin(az) * e2[k]) + rise * up[k]) as Vec3;
}

/** What an orthographic shadow camera needs: the point it looks at, the box it sees in its own axes (``right``, ``up``, along the light), and its distance. */
export interface ShadowBox {
  /** The point the camera looks at, in the world. */
  target: Vec3;
  /** The camera stands this far from ``target``, towards the sun. */
  distance: number;
  left: number;
  right: number;
  bottom: number;
  top: number;
  near: number;
  far: number;
}

const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (v: Vec3): Vec3 => {
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
};

/** The two axes of a camera looking along ``-toSun`` with ``up`` as its up as near as it can: ``right`` and ``top``. Matches three.js's ``lookAt`` for a light. */
export function lightAxes(toSun: Vec3, up: Vec3): { right: Vec3; top: Vec3 } {
  const z = toSun;
  // A camera's x is up x z, its y z x x. For a light straight overhead (toSun parallel to up) any perpendicular will do.
  let x = cross(up, z);
  if (Math.hypot(...x) < 1e-6) x = cross([1, 0, 0], z);
  x = unit(x);
  return { right: x, top: cross(z, x) };
}

/**
 * The shadow camera's box for ``casters`` with the sun in the direction ``toSun`` (unit) over ground with unit normal ``up``, or null for none. Every caster's sphere is inside
 * the box in the light's own axes, with ``SHADOW_PAD_M`` to spare on each side; the box starts in front of the nearest of them and ends ``SHADOW_DEPTH_M`` behind the
 * farthest, where the ground that takes their shadows is.
 */
export function fitShadow(casters: readonly Caster[], toSun: Vec3, up: Vec3): ShadowBox | null {
  if (!casters.length) return null;
  const { right, top } = lightAxes(toSun, up);
  let [l, r, b, t, n, f] = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
  for (const { centre, radius } of casters) {
    const [x, y, z] = [dot(centre, right), dot(centre, top), dot(centre, toSun)];
    [l, r, b, t] = [Math.min(l, x - radius), Math.max(r, x + radius), Math.min(b, y - radius), Math.max(t, y + radius)];
    // z grows towards the sun: the nearest to the sun is the largest.
    [n, f] = [Math.min(n, z - radius), Math.max(f, z + radius)];
  }
  [l, r, b, t] = [l - SHADOW_PAD_M, r + SHADOW_PAD_M, b - SHADOW_PAD_M, t + SHADOW_PAD_M];
  const [cx, cy] = [(l + r) / 2, (b + t) / 2];
  // The target is the box's middle on its x and y and the farthest depth: the camera stands ``distance`` towards the sun from it, and sees from 0 to ``distance + depth``.
  const target: Vec3 = [0, 1, 2].map((k) => right[k] * cx + top[k] * cy + toSun[k] * n) as Vec3;
  const distance = f - n + SHADOW_PAD_M;
  return { target, distance, left: l - cx, right: r - cx, bottom: b - cy, top: t - cy, near: SHADOW_NEAR_M, far: distance + SHADOW_DEPTH_M };
}

/** Whether the sphere ``caster`` is inside ``box``, a box made by ``fitShadow`` for the sun in the direction ``toSun``: on the camera's x and y inside the sides, and its
 *  depth between the near and far planes. For the unit tests, and for a view that wants to check its rig. */
export function insideShadow(box: ShadowBox, caster: Caster, toSun: Vec3, up: Vec3): boolean {
  const { right, top } = lightAxes(toSun, up);
  const d = [0, 1, 2].map((k) => caster.centre[k] - box.target[k]);
  const [x, y, z] = [dot(d, right), dot(d, top), dot(d, toSun)];
  const depth = box.distance - z;
  return x - caster.radius >= box.left && x + caster.radius <= box.right && y - caster.radius >= box.bottom && y + caster.radius <= box.top && depth - caster.radius >= box.near && depth + caster.radius <= box.far;
}
