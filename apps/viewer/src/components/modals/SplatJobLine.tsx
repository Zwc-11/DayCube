import React from 'react';
import { splatLine } from '../../lib/splatLine';
import type { SplatJob } from '../../lib/useSplatJob';

/**
 * The scan's photographic 3D, over the 3D view after the track's line (``TrackJobLine``) and in its chip: while it trains, the job's own message and a bar; with no job where the moment says the
 * training is possible, the label and ``Make it``; a failure's message and ``Make it``; a refusal's reason and no button. Nothing otherwise, nor for a job that is complete (the moment is read
 * again and the Splat tab takes over).
 */
export const SplatJobLine: React.FC<{ splat: SplatJob; possible: boolean }> = ({ splat: { job, none, asking, refused, error, ask }, possible }) => {
  const line = splatLine(job, none, possible, refused);
  if (line === null) return null;
  return (
    <div className="track-job" data-testid="splat-job" data-state={line.state} role="status">
      <span>{line.text}</span>
      {line.state === 'going' && <progress className="track-job__bar" max={100} value={line.pct} aria-label="How far the training is" />}
      {(line.state === 'make' || line.state === 'failed') && (
        <>
          <button type="button" className="btn btn--secondary btn--sm" disabled={asking} onClick={ask}>
            Make it
          </button>
          {error && (
            <span className="track-job__error" role="alert">
              {error}
            </span>
          )}
        </>
      )}
    </div>
  );
};
