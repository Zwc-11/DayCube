import { useEffect, useRef, useState } from 'react';
import type { Job } from '@daycube/api-client';

/** Jobs that are not over: asked after again, until they end. */
export const GOING = new Set<Job['status']>(['queued', 'running']);

/** What asks the API for the latest job of a kind for a moment (``backendBridge.imagineJob``, ``trackJob``): null when there is none. */
export type AskJob = (moment: string, signal: AbortSignal) => Promise<Job | null>;

/** What ``useMomentJob`` has of a moment's job. */
export interface MomentJob {
  /** The latest job; null for none, and before the first answer. */
  job: Job | null;
  /** How many answers have come (a request that failed counts: it is an answer of none). */
  looks: number;
  /** The API answered, and there is no job for the moment (as it has none of a scan from before the job, or after a restart: jobs are kept in
   *  its memory). Not true before the first answer, nor after a request that failed. */
  none: boolean;
}

interface Looked {
  moment: string;
  job: Job | null;
  looks: number;
  failed: boolean;
}

/**
 * The latest job of a moment's kind (what ``ask`` asks for), asked for at once and then every ``pollMs`` for as long as it is queued
 * or running and the view is open. It stops at the first answer that shows no job, a job that ended, or no answer. When a job that was
 * going ends well, ``onMade`` is called once: the moment has what the job made now.
 *
 * ``moment`` null asks for nothing (and has no job). ``again`` is a number that the view changes to have the job asked after again from
 * the start, as when it has queued a new one (a job that failed or was not there is not asked after any more).
 * ``useImagineJob`` and ``useTrackJob`` are this, with their own ``ask`` and rate.
 */
export function useMomentJob(ask: AskJob, pollMs: number, moment: string | null, onMade: () => void, again = 0): MomentJob {
  const [looked, setLooked] = useState<Looked | null>(null);
  const made = useRef(onMade);
  made.current = onMade;

  useEffect(() => {
    if (moment === null) return;
    const stop = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let going = false;
    const look = async () => {
      let latest: Job | null = null;
      let failed = false;
      try {
        latest = await ask(moment, stop.signal);
      } catch {
        failed = true;
      }
      if (stop.signal.aborted) return;
      setLooked((before) => ({ moment, job: latest, looks: (before?.moment === moment ? before.looks : 0) + 1, failed }));
      if (latest && GOING.has(latest.status)) {
        going = true;
        timer = setTimeout(look, pollMs);
      } else if (going && latest?.status === 'complete') made.current();
    };
    void look();
    return () => {
      stop.abort();
      clearTimeout(timer);
    };
  }, [ask, pollMs, moment, again]);

  if (moment === null || looked?.moment !== moment) return { job: null, looks: 0, none: false };
  return { job: looked.job, looks: looked.looks, none: looked.job === null && !looked.failed };
}
