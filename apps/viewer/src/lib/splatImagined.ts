import type { SceneSplat } from '@daycube/api-client';

/**
 * The imagined part of a trained splat (docs/imagined.md, "The imagined world in the Splat view"): ``scene.splat.imagined``
 * (``SceneSplatImagined``), written by a training that used painted views. ``scene.json`` reaches the viewer as the server wrote it, not
 * parsed against the type, so what is drawn is checked here.
 */

/** What a Splat view is given of it: the file as a URL, and the share its badge shows. */
export interface ImaginedSplats {
  url: string;
  share: number;
}

const isCount = (n: unknown): n is number => typeof n === 'number' && Number.isInteger(n) && n >= 0;

/**
 * The imagined part of ``splat`` to draw, its file made a URL by ``file``. Null without one, and for one of no splats (nothing to draw, so
 * no badge). Null too for an entry with no file, no count of splats or no share from 0 to 1 (``console.warn`` says so): what a model drew is
 * never drawn without its badge's number.
 */
export function imaginedSplats(splat: SceneSplat | null, file: (name: string) => string): ImaginedSplats | null {
  const entry = splat?.imagined;
  if (entry === undefined || entry === null) return null;
  const { file: name, splats, share } = entry;
  if (typeof name === 'string' && name && isCount(splats) && typeof share === 'number' && share >= 0 && share <= 1) {
    return splats > 0 ? { url: file(name), share } : null;
  }
  console.warn("The trained splat's imagined entry has no file, no count of splats or no share from 0 to 1; it is not drawn:", entry);
  return null;
}
