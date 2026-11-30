import { useCallback, useRef, useState } from 'react';
import { ApiError, type Job } from '@daycube/api-client';
import { backendBridge } from './backendBridge';
import { useMomentJob, type AskJob } from './useMomentJob';

/** How often a moment's track job is asked after. A track takes tens of seconds on a GPU and minutes on a processor, its steps are
 *  windows of the video, and the answer is a few bytes of JSON: two seconds shows each step as it comes, as the painting's job does. */
export const TRACK_POLL_MS = 2000;

/** What the API says (``POST /moment/{id}/track``, docs/api.md) when the track is made already: the viewer then reads the moment again. */
export const ALREADY_MADE = 'The track is already made';

/** What a person is told when asking for the track again failed without a reason from the API (no connection). */
const NOT_ASKED = 'The request did not go through.';

const askTrack: AskJob = (moment, signal) => backendBridge.trackJob(moment, signal);

/** The track job of a moment, and the way to make the track again. */
export interface TrackJob {
  /** The latest track job; null for none, and before the first answer. */
  job: Job | null;
  /** The API answered that it has no track job for the moment (a scan made before tracks were queued, or an API that has restarted: its jobs are
   *  in its memory). The track can be made all the same (``retry``) where the moment says it is possible. */
  none: boolean;
  /** Making the track is on its way to the API, or its new job has not been seen yet. */
  asking: boolean;
  /** Why the last ask did not go through, in the API's words for a person; null when it did or none was made. */
  error: string | null;
  /** Ask the API to make the track (again, or for the first time after a restart), which only a person does: a failure is not made again by
   *  itself. Follows the job it queues. */
  retry: () => void;
}

/**
 * The latest track job of ``moment`` (its video made to play with its 3D, docs/live.md), asked for at once and then every
 * ``TRACK_POLL_MS`` for as long as it is queued or running and the view is open: ``useImagineJob``'s way, for the track. When a job that
 * was going ends well, ``onMade`` is called once: the moment has its track now. ``retry`` asks the API to make the track (of the moment of
 * ``date``) and follows the job it queues; a 409 that says the track is made reads the moment again (``onMade``). ``moment`` null is a view
 * that has no use for the job: nothing is asked.
 */
export function useTrackJob(moment: string | null, date: string, onMade: () => void): TrackJob {
  const [again, setAgain] = useState(0);
  const [requesting, setRequesting] = useState(false);
  const [queued, setQueued] = useState<{ looks: number } | null>(null); // the answers there were when a job was queued
  const [error, setError] = useState<string | null>(null);
  const made = useRef(onMade);
  made.current = onMade;
  const { job, looks, none } = useMomentJob(askTrack, TRACK_POLL_MS, moment, onMade, again);
  const seen = useRef(looks);
  seen.current = looks;

  const retry = useCallback(() => {
    if (moment === null) return;
    setRequesting(true);
    setError(null);
    backendBridge
      .retryTrack(moment, date)
      .then(() => {
        setQueued({ looks: seen.current }); // the next answer is the new job's
        setAgain((n) => n + 1);
      })
      .catch((failure: unknown) => {
        if (failure instanceof ApiError && failure.status === 409 && failure.message === ALREADY_MADE) made.current();
        else setError(failure instanceof ApiError ? failure.message : NOT_ASKED);
      })
      .finally(() => setRequesting(false));
  }, [moment, date]);

  return { job, none, asking: requesting || (queued !== null && looks === queued.looks), error, retry };
}
