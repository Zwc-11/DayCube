import { useCallback, useRef, useState } from 'react';
import { ApiError, type Job } from '@daycube/api-client';
import { backendBridge } from './backendBridge';
import { NOT_ASKED } from './splatLine';
import { useMomentJob, type AskJob } from './useMomentJob';

/** How often a moment's splat-training job is asked after. It trains for 10 to 20 minutes and its message changes with a step count (thousands of steps), so the track's two seconds would
 *  ask a few hundred times for nothing: five seconds is slower than the track's (``TRACK_POLL_MS``), as it must be, and still shows a step within a few of its own. */
export const SPLAT_POLL_MS = 5000;

const askSplat: AskJob = (moment, signal) => backendBridge.splatJob(moment, signal);

/** The splat job of a moment, and the way to ask for the training. */
export interface SplatJob {
  /** The latest splat job; null for none, and before the first answer. */
  job: Job | null;
  /** The API answered that it has no splat job for the moment (it has restarted: its jobs are in its memory). */
  none: boolean;
  /** The ask is on its way, or its new job has not been seen yet. */
  asking: boolean;
  /** The API's reason in words for refusing the ask (409), or null: the line then offers no button. */
  refused: string | null;
  /** Why the ask did not go through otherwise (no connection, a full registry), for the line beside its button; null when it did or none was made. */
  error: string | null;
  /** Ask the API to train the splat and follow the job it queues. */
  ask: () => void;
}

/**
 * The splat job of ``moment``, ``useTrackJob``'s way: followed whoever queued it (the scan or the button) every ``SPLAT_POLL_MS`` while it is queued or running, ``onMade`` called once when it
 * ends well. ``ask`` queues it (for the moment of ``date``) and follows the job it returns. ``moment`` null asks nothing.
 */
export function useSplatJob(moment: string | null, date: string, onMade: () => void): SplatJob {
  const [again, setAgain] = useState(0);
  const [requesting, setRequesting] = useState(false);
  const [queued, setQueued] = useState<{ looks: number } | null>(null);
  const [refused, setRefused] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { job, looks, none } = useMomentJob(askSplat, SPLAT_POLL_MS, moment, onMade, again);
  const seen = useRef(looks);
  seen.current = looks;

  const ask = useCallback(() => {
    if (moment === null) return;
    setRequesting(true);
    setError(null);
    backendBridge
      .retrySplat(moment, date)
      .then(() => {
        setQueued({ looks: seen.current });
        setAgain((n) => n + 1);
      })
      .catch((failure: unknown) => {
        if (failure instanceof ApiError && failure.status === 409) setRefused(failure.message);
        else setError(failure instanceof ApiError ? failure.message : NOT_ASKED);
      })
      .finally(() => setRequesting(false));
  }, [moment, date]);

  return { job, none, asking: requesting || (queued !== null && looks === queued.looks), refused, error, ask };
}
