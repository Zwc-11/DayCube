import type { Job } from '@daycube/api-client';

/** What the splat's line over the 3D view says and offers (``components/modals/SplatJobLine.tsx``), from the moment's job and what the moment says. Pure, for the unit tests. */
export type SplatLine =
  | { state: 'going'; text: string; pct: number }
  | { state: 'make' | 'failed'; text: string }
  | { state: 'refused'; text: string };

/** The line's label when it is the scan's photographic 3D that is offered (there is no job's message to give). */
export const SPLAT_LABEL = 'Photographic 3D';

/** What a person is told when asking failed without a reason from the API (no connection). */
export const NOT_ASKED = 'The request did not go through.';

/**
 * The line, or null for none: a job queued or running gives its own message and ``pct``; a failed one its message (and the button); with no job, the label and the button where the moment says
 * the training is possible; a refused ask (409) gives the server's reason and no button, whatever else. A completed job gives none (the moment is read again and the Splat tab takes over),
 * and nor does a moment that cannot be trained and has no job.
 */
export function splatLine(job: Pick<Job, 'status' | 'message' | 'pct'> | null, none: boolean, possible: boolean, refused: string | null): SplatLine | null {
  if (refused !== null) return { state: 'refused', text: refused };
  if (job?.status === 'queued' || job?.status === 'running') return { state: 'going', text: job.message || SPLAT_LABEL, pct: Math.min(100, Math.max(0, job.pct ?? 0)) };
  if (job?.status === 'failed') return { state: 'failed', text: job.message || SPLAT_LABEL };
  if (job === null && none && possible) return { state: 'make', text: SPLAT_LABEL };
  return null;
}
