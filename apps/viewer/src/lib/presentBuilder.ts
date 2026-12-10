import type { TrackFrame } from '@daycube/api-client';
import { type FromBuilder, type ToBuilder, buildPresent } from './presentBuild';
import type { PackedPresent } from './presentPack';

/**
 * Where Live's present frames are built (docs/live.md, "Present splats"): in a worker of their own (``presentBuild.worker.ts``), which
 * transfers each frame's packed arrays to the page, so that the page's thread only makes Spark's meshes of them; and where a worker cannot be
 * had (none in this browser, or its script fails), on the page, by the same ``buildPresent``. Owned by the layer that draws the present:
 * ``dispose`` ends the worker.
 */

interface Job {
  framesUrl: string;
  frame: TrackFrame;
  signal: AbortSignal;
  resolve: (built: PackedPresent) => void;
  reject: (error: unknown) => void;
  /** Stops listening to ``signal``. */
  done: () => void;
}

/** The worker, or null where this browser has none or will not start it. */
function startWorker(): Worker | null {
  if (typeof Worker === 'undefined') return null;
  try {
    return new Worker(new URL('./presentBuild.worker.ts', import.meta.url), { type: 'module' });
  } catch {
    return null;
  }
}

export class PresentBuilder {
  private worker: Worker | null = startWorker();
  private readonly jobs = new Map<number, Job>();
  private last = 0;

  constructor() {
    if (!this.worker) return;
    this.worker.onmessage = (event: MessageEvent<FromBuilder>) => this.answer(event.data);
    this.worker.onerror = (event) => this.lost(event);
  }

  /** Where frames are built now (``window.__present.builder``). */
  get where(): 'worker' | 'page' {
    return this.worker ? 'worker' : 'page';
  }

  /** Frame ``frame`` of the track at ``framesUrl``, packed; rejects as ``buildPresent`` does, and when ``signal`` aborts. */
  build(framesUrl: string, frame: TrackFrame, signal: AbortSignal): Promise<PackedPresent> {
    const worker = this.worker;
    if (!worker) return buildPresent(framesUrl, frame, signal);
    if (signal.aborted) return Promise.reject(signal.reason);
    const id = ++this.last;
    return new Promise<PackedPresent>((resolve, reject) => {
      const stop = () => {
        this.jobs.delete(id);
        this.worker?.postMessage({ id, stop: true } satisfies ToBuilder);
        reject(signal.reason);
      };
      signal.addEventListener('abort', stop, { once: true });
      this.jobs.set(id, { framesUrl, frame, signal, resolve, reject, done: () => signal.removeEventListener('abort', stop) });
      worker.postMessage({ id, url: new URL(framesUrl, location.href).href, frame } satisfies ToBuilder);
    });
  }

  private answer(message: FromBuilder): void {
    const job = this.jobs.get(message.id);
    if (!job) return; // stopped meanwhile
    this.jobs.delete(message.id);
    job.done();
    if ('built' in message) job.resolve(message.built);
    else job.reject(new Error(message.error));
  }

  /** The worker could not run (its script did not load, or it failed outside a job): it is let go, and its jobs and every later one are
   *  built on the page. */
  private lost(event: ErrorEvent): void {
    event.preventDefault();
    console.warn("The present's worker stopped; its frames are built on the page:", event.message || 'its script did not load');
    this.worker?.terminate();
    this.worker = null;
    for (const [id, job] of this.jobs) {
      this.jobs.delete(id);
      job.done();
      buildPresent(job.framesUrl, job.frame, job.signal).then(job.resolve, job.reject);
    }
  }

  /** Ends the worker; a job still in it is rejected as aborted. */
  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    for (const job of this.jobs.values()) {
      job.done();
      job.reject(new DOMException("The present's builder was disposed", 'AbortError'));
    }
    this.jobs.clear();
  }
}
