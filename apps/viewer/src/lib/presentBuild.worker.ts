/// <reference lib="webworker" />
/** The present's frames built off the page's thread (``PresentBuilder``): each job's frame made into packed splats (``buildPresent``) and its
 *  arrays transferred to the page. Jobs run side by side as their files arrive; a job told to stop aborts its fetches and answers nothing. */
import { type FromBuilder, type ToBuilder, buildPresent, transfers } from './presentBuild';

const scope = self as unknown as DedicatedWorkerGlobalScope;
const running = new Map<number, AbortController>();

scope.onmessage = async (event: MessageEvent<ToBuilder>) => {
  const job = event.data;
  if ('stop' in job) {
    running.get(job.id)?.abort();
    running.delete(job.id);
    return;
  }
  const stop = new AbortController();
  running.set(job.id, stop);
  try {
    const built = await buildPresent(job.url, job.frame, stop.signal);
    if (!stop.signal.aborted) scope.postMessage({ id: job.id, built } satisfies FromBuilder, transfers(built));
  } catch (error) {
    if (!stop.signal.aborted) scope.postMessage({ id: job.id, error: error instanceof Error ? error.message : String(error) } satisfies FromBuilder);
  } finally {
    running.delete(job.id);
  }
};
