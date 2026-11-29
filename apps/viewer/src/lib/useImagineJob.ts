import { useEffect, useRef, useState } from 'react';
import type { Job } from '@daycube/api-client';
import { backendBridge } from './backendBridge';

/** How often a moment's imagine job is asked after: its steps are half a minute apart on a GPU, so a
 *  person sees each as it comes, and the answer is a few bytes of JSON. */
export const IMAGINE_POLL_MS = 2000;

const GOING = new Set<Job['status']>(['queued', 'running']);

/**
 * The latest imagine job of ``moment`` (a model painting what its video never saw), asked for at once and
 * then every ``IMAGINE_POLL_MS`` for as long as it is queued or running and the view is open. It stops at
 * the first answer that shows no job, a job that ended, or no answer. When a job that was going ends well,
 * ``onMade`` is called once: the moment has its layer now.
 */
export function useImagineJob(moment: string, onMade: () => void): Job | null {
  const [job, setJob] = useState<Job | null>(null);
  const made = useRef(onMade);
  made.current = onMade;

  useEffect(() => {
    const stop = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let going = false;
    const ask = async () => {
      const latest = await backendBridge.imagineJob(moment, stop.signal).catch(() => null);
      if (stop.signal.aborted) return;
      setJob(latest);
      if (latest && GOING.has(latest.status)) {
        going = true;
        timer = setTimeout(ask, IMAGINE_POLL_MS);
      } else if (going && latest?.status === 'complete') made.current();
    };
    void ask();
    return () => {
      stop.abort();
      clearTimeout(timer);
    };
  }, [moment]);

  return job;
}
