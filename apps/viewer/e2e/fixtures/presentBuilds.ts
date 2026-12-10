// Loaded into a page of the viewer's dev server (as scene-lifecycle.tsx is) by present.spec.ts: track frames built as Live builds them, in the
// present's worker (``PresentBuilder``) or on the page (``buildPresent``, the path where there is no worker), and made Spark's meshes, so that
// the spec can compare the two paths' arrays and time the page's thread over each.
import * as spark from '@sparkjsdev/spark';
import type { TrackFrame } from '@daycube/api-client';
import { disposePresentPart, presentPart } from '../../src/components/live/presentParts';
import { buildPresent } from '../../src/lib/presentBuild';
import { PresentBuilder } from '../../src/lib/presentBuilder';
import type { PackedPresent } from '../../src/lib/presentPack';

let builder: PresentBuilder | null = null;
const built = new Map<string, PackedPresent[]>();

/** Each of ``frames`` built where ``where`` says and made into meshes (then freed), one after another, each between the marks
 *  ``<tag>-<k>-start`` and ``<tag>-<k>-end`` with a quiet 50 ms after it; the arrays are kept under ``tag``. Resolves to where the worker's
 *  builder built (``page`` if it could not start a worker). */
export async function buildFrames(where: 'worker' | 'page', framesUrl: string, frames: TrackFrame[], tag: string): Promise<string> {
  builder ??= new PresentBuilder();
  const out: PackedPresent[] = [];
  for (const [k, frame] of frames.entries()) {
    const stop = new AbortController();
    performance.mark(`${tag}-${k}-start`);
    const packed = where === 'worker' ? await builder.build(framesUrl, frame, stop.signal) : await buildPresent(framesUrl, frame, stop.signal);
    const part = presentPart(spark, frame, packed);
    performance.mark(`${tag}-${k}-end`);
    out.push(packed);
    disposePresentPart(part);
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  built.set(tag, out);
  return builder.where;
}

/** Where the frames kept under ``a`` and ``b`` differ: none when every frame has the same place, count and runs, word for word. */
export function differences(a: string, b: string): string[] {
  const [one, other] = [built.get(a) ?? [], built.get(b) ?? []];
  if (one.length !== other.length || !one.length) return [`${one.length} frames against ${other.length}`];
  const out: string[] = [];
  one.forEach((x, k) => {
    const y = other[k];
    if (x.origin.join() !== y.origin.join() || x.count !== y.count || x.runs.length !== y.runs.length) out.push(`frame ${k}: ${x.count} splats against ${y.count}`);
    x.runs.forEach((run, r) => {
      const twin = y.runs[r];
      if (!twin || run.id !== twin.id || run.mover !== twin.mover || run.count !== twin.count || run.packed.length !== twin.packed.length) out.push(`frame ${k} run ${r}`);
      else if (run.packed.some((word, at) => word !== twin.packed[at])) out.push(`frame ${k} run ${r}: words differ`);
    });
  });
  return out;
}
