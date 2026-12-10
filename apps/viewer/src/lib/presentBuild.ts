import type { TrackFrame } from '@daycube/api-client';
import { type PackedPresent, packPresent } from './presentPack';
import { presentSplats } from './presentSplats';
import { loadPresent } from './trackSheets';

/**
 * A track frame's present splats from its files, packed for Spark (docs/live.md, "Present splats"): its picture, depth, mask and ids fetched
 * and the picture resampled (``loadPresent``), every depth sample a surfel (``presentSplats``), the surfels packed (``packPresent``). The same
 * work wherever it runs: in the present's worker (``presentBuild.worker.ts``), or on the page where there is no worker (``PresentBuilder``).
 */
export async function buildPresent(framesUrl: string, frame: TrackFrame, signal: AbortSignal): Promise<PackedPresent> {
  return packPresent(presentSplats(frame, await loadPresent(framesUrl, frame, signal)));
}

/** What the page asks of the worker: job ``id``, the frame ``frame`` of the track whose ``frames.json`` is at ``url`` (a whole URL: a worker
 *  resolves a path against its own script); or that job ``id`` stop, its frame no longer wanted. */
export type ToBuilder = { id: number; url: string; frame: TrackFrame } | { id: number; stop: true };

/** What the worker answers: job ``id``'s frame, its arrays transferred with it (``transfers``), or why it could not be built. */
export type FromBuilder = { id: number; built: PackedPresent } | { id: number; error: string };

/** The buffers a built frame moves to the page with, so that they are not copied: its runs' arrays (``0.8 MB`` for a 256 x 192 frame). */
export const transfers = (built: PackedPresent): ArrayBuffer[] => built.runs.map((run) => run.packed.buffer as ArrayBuffer);
