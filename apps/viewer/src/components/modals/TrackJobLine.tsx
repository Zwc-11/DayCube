import React from 'react';
import { trackStatus } from '../../lib/scanWording';
import type { TrackJob } from '../../lib/useTrackJob';

/**
 * Over the 3D view, where the Live / Memory toggle will be once the scan has its track (docs/live.md), for a scan that can have one: while
 * the track is made, how far it is; when it failed, why and ``Try again``; when there is no job at all (the API has restarted, or the scan
 * was made before tracks were queued) that it is not made and ``Make it``: the same ask, and the new job is followed the same way. Nothing for
 * a job that is complete (the moment is read again then, and the toggle takes its place) and before the API has answered.
 */
export const TrackJobLine: React.FC<{ track: TrackJob }> = ({ track: { job, none, asking, error, retry } }) => {
  const state = job ? job.status : none ? 'none' : null;
  if (state === null || state === 'complete') return null;
  return (
    <div className="track-job" data-testid="track-job" data-state={state} role="status">
      <span>{trackStatus(job)}</span>
      {(state === 'failed' || state === 'none') && (
        <>
          <button type="button" className="btn btn--secondary btn--sm" disabled={asking} onClick={retry}>
            {state === 'none' ? 'Make it' : 'Try again'}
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
