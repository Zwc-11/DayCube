import type { Job } from '@daycube/api-client';
import { backendBridge } from './backendBridge';
import { useMomentJob, type AskJob } from './useMomentJob';

/** How often a moment's imagine job is asked after: its steps are half a minute apart on a GPU, so a
 *  person sees each as it comes, and the answer is a few bytes of JSON. */
export const IMAGINE_POLL_MS = 2000;

const askImagine: AskJob = (moment, signal) => backendBridge.imagineJob(moment, signal);

/**
 * The latest imagine job of ``moment`` (a model painting what its video never saw), asked for at once and
 * then every ``IMAGINE_POLL_MS`` for as long as it is queued or running and the view is open. It stops at
 * the first answer that shows no job, a job that ended, or no answer. When a job that was going ends well,
 * ``onMade`` is called once: the moment has its layer now.
 */
export function useImagineJob(moment: string, onMade: () => void): Job | null {
  return useMomentJob(askImagine, IMAGINE_POLL_MS, moment, onMade).job;
}
