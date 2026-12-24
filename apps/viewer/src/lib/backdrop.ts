import type { SceneBackdrop, SceneBackdropStop } from '@daycube/api-client';

/**
 * A scan's backdrop (docs/live.md, "The backdrop"): soft sky and ground in the video's own colours, drawn behind everything the scan holds. Pure, so
 * that the unit tests can say what is drawn; ``components/live/BackdropLayer.tsx`` makes the three.js parts, ``useBackdrop.ts`` finds the entry.
 */

/** What a view draws: the colours over the horizon, by elevation, and the ground's map with its place. One of the two may be null. */
export interface BackdropProp {
  above: SceneBackdropStop[] | null;
  ground: { plane: number; url: string; min: [number, number]; max: [number, number] } | null;
}

const finite = (values: unknown, count: number): values is number[] => Array.isArray(values) && values.length === count && values.every((v) => Number.isFinite(v));

/** The part of ``entry`` (``scene.backdrop``, which reaches the viewer as the server wrote it) that can be drawn, its file made a URL by ``file``. Null when none can. */
export function backdropOf(entry: SceneBackdrop | null | undefined, file: (name: string) => string): BackdropProp | null {
  if (!entry) return null;
  const stops = entry.sky ?? entry.room;
  const above = Array.isArray(stops) && stops.length > 0 && stops.every((s, k) => Number.isFinite(s.deg) && finite(s.rgb, 3) && (k === 0 || s.deg > stops[k - 1].deg)) ? stops : null;
  const seen = entry.ground;
  const ground =
    seen && Number.isFinite(seen.plane) && typeof seen.file === 'string' && finite(seen.bounds?.min, 2) && finite(seen.bounds?.max, 2) && seen.bounds.max.every((v, k) => v > seen.bounds.min[k])
      ? { plane: seen.plane, url: file(seen.file), min: seen.bounds.min, max: seen.bounds.max }
      : null;
  return above || ground ? { above, ground } : null;
}

/** Texels of the ramp that the shader reads the colours over the horizon from: one a degree, 0 to 90. */
export const RAMP_TEXELS = 91;

/** The colours of ``stops`` at every whole degree from the horizon to straight up, linear between stops: RGBA bytes. */
export function rampTexels(stops: readonly SceneBackdropStop[]): Uint8Array {
  const out = new Uint8Array(4 * RAMP_TEXELS);
  for (let deg = 0; deg < RAMP_TEXELS; deg++) {
    const next = stops.findIndex((s) => s.deg >= deg);
    const high = next < 0 ? stops[stops.length - 1] : stops[next];
    const low = next > 0 ? stops[next - 1] : high;
    const share = high.deg > low.deg ? (deg - low.deg) / (high.deg - low.deg) : 0;
    for (let k = 0; k < 3; k++) out[4 * deg + k] = Math.round(low.rgb[k] + share * (high.rgb[k] - low.rgb[k]));
    out[4 * deg + 3] = 255;
  }
  return out;
}
