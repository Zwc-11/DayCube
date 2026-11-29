import React, { Suspense, createContext, lazy, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { Film, X } from 'lucide-react';
import { ApiError, type Job, type PackInfo } from '@daycube/api-client';
import { backendBridge } from '../../lib/backendBridge';
import { firstFrame } from '../../lib/firstFrame';
import { offersPainter } from '../../lib/packWording';
import { PackChip, PainterOffer } from './PackChip';

// three.js and the live view load with the first video, or with the first sign of one (a file over the window,
// the choose button reached): the view opens at once, so the chunk is not waited for after the drop.
const loadLiveWorld = () => import('../live/LiveWorld');
const LiveWorld = lazy(loadLiveWorld);
export const preloadLiveWorld = (): void => void loadLiveWorld();

/** What a finished scan made: the day it was filed on, and its moment. */
export interface ScannedVideo {
  day: string;
  moment: string;
}

// A browser knows a file's type only for the extensions its system has registered: a .mkv or .mts
// often arrives with none, so the name decides too.
const VIDEO_EXTENSION = /\.(mp4|m4v|mov|mkv|webm|avi|wmv|mpe?g|mts|m2ts|3gp)$/i;
const isVideo = (file: File): boolean => file.type.startsWith('video/') || VIDEO_EXTENSION.test(file.name);

// Dragging text or an element inside the app carries no files; only a file from outside does.
const carriesFiles = (event: DragEvent): boolean => Array.from(event.dataTransfer?.types ?? []).includes('Files');

// A job has a count where its step says how many there are; `pct` is of that step only then.
const progressOf = (job: Job): number | null => (job.total ? (job.pct ?? null) : null);

interface Chip {
  key: number;
  message: string;
  /** How far the step is, where it has a count; null where it has none (a bar that only goes on). */
  pct: number | null;
  failed: boolean;
  /** The GPU pack the scan's job waits for (`Job.waiting`), until it is there: the chip offers its install. */
  waiting: string | null;
  /** The scan's job, once the upload has made one: what Cancel ends. */
  jobId: string | null;
  /** The pack a finished scan's chip offers (the painter's); the chip is then that line and nothing of a scan's. */
  offer: PackInfo | null;
}

/** The scan whose world is on show (components/live/LiveWorld.tsx): the latest started, until its job ends. */
interface Live {
  key: number;
  /** The video's first frame, once decoded in the page. */
  picture: HTMLCanvasElement | null;
  /** The job, once the upload has made one. */
  jobId: string | null;
  /** ``performance.now()`` at the drop or the choice: where the first 3D frame's latency starts. */
  startedAt: number;
}

type ScanFiles = (files: Iterable<File>) => void;
const Scanning = createContext<ScanFiles | null>(null);

/** Scans the first video among `files`, as dropping them on the window does: the way in for a file chooser. */
export function useScanVideos(): ScanFiles {
  const scan = useContext(Scanning);
  if (!scan) throw new Error('A VideoDrop is needed above this');
  return scan;
}

/**
 * Videos dropped on the window, or chosen with `useScanVideos`, are sent to the vault and scanned into a world
 * (`daycube scan-video`'s work, as a job). The world is drawn as it is made, over the page, until the job ends;
 * the scan's chip follows the job's messages, and `onScanned` hears of the result. One listener set for the life
 * of the app, whatever page is open: the page is this component's child.
 */
export const VideoDrop: React.FC<{ onScanned: (scan: ScannedVideo) => void; children: React.ReactNode }> = ({ onScanned, children }) => {
  const [dragging, setDragging] = useState(false);
  const [chips, setChips] = useState<Chip[]>([]);
  const [live, setLive] = useState<Live | null>(null);
  const scanned = useRef(onScanned);
  scanned.current = onScanned;
  const made = useRef(0);
  const scanFirst = useRef<ScanFiles | null>(null);
  const scanFiles = useCallback<ScanFiles>((files) => scanFirst.current?.(files), []);

  const dismiss = useCallback((key: number) => setChips((list) => list.filter((chip) => chip.key !== key)), []);
  const endLive = useCallback((key: number) => setLive((now) => (now?.key === key ? null : now)), []);

  useEffect(() => {
    const stop = new AbortController();
    // dragenter and dragleave fire for every element the pointer crosses; the window is left when
    // every one entered has been left.
    let depth = 0;
    const show = (key: number, change: Partial<Chip>) =>
      setChips((list) => list.map((chip) => (chip.key === key ? { ...chip, ...change } : chip)));

    // A finished scan's chip offers the painter pack where it would paint the next video: not installed, the app can
    // install it, and the depth models are on a card (a painting on a processor takes days). It comes after the world
    // opens, never in front of it, and a look that fails is no chip.
    async function offerPainter() {
      try {
        const [pack, device] = await Promise.all([backendBridge.pack('painter', stop.signal), backendBridge.depthDevice()]);
        if (!stop.signal.aborted && offersPainter(pack, device)) {
          setChips((list) => [...list, { key: made.current++, message: '', pct: null, failed: false, waiting: null, jobId: null, offer: pack }]);
        }
      } catch {
        // no offer
      }
    }

    async function scan(file: File) {
      const key = made.current++;
      const startedAt = performance.now();
      setChips((list) => [...list, { key, message: 'Uploading', pct: null, failed: false, waiting: null, jobId: null, offer: null }]);
      setLive({ key, picture: null, jobId: null, startedAt });
      let first: HTMLCanvasElement | null = null;
      void firstFrame(file).then((picture) => {
        first = picture;
        setLive((now) => (now?.key === key ? { ...now, picture } : now));
      });
      let waited = false;
      try {
        const { job_id } = await backendBridge.dropVideo(file, stop.signal);
        setLive((now) => (now?.key === key ? { ...now, jobId: job_id } : now));
        show(key, { jobId: job_id });
        const job = await backendBridge.followJob(
          job_id,
          (update) => {
            if (update.waiting) {
              // The pack is not installed: the video is on the API and waits, and the chip offers the install. There is no world
              // to draw until it is there.
              if (!waited) endLive(key);
              waited = true;
              show(key, { message: update.message, pct: null, waiting: update.waiting });
              return;
            }
            if (waited) {
              // The pack is in and the scan begins: the view opens as it does for any video, and its clock starts here, so
              // that the first 3D frame's time is the scan's and not the install's.
              waited = false;
              setLive({ key, picture: first, jobId: job_id, startedAt: performance.now() });
            }
            show(key, { message: update.message, pct: progressOf(update), waiting: null });
          },
          stop.signal,
        );
        endLive(key);
        const result: Record<string, unknown> = job.result ?? {};
        const { day, moment } = result;
        if (job.status === 'complete' && typeof day === 'string' && typeof moment === 'string') {
          dismiss(key);
          scanned.current({ day, moment });
          void offerPainter();
        } else {
          show(key, { message: job.message, pct: null, failed: true, waiting: null });
        }
      } catch (error) {
        endLive(key);
        if (!stop.signal.aborted) {
          show(key, { message: error instanceof ApiError ? error.message : 'The video could not be sent', failed: true, waiting: null });
        }
      }
    }

    // What dropping and choosing share: the first video among the files is scanned, the rest are let go.
    const scanVideos: ScanFiles = (files) => {
      const video = Array.from(files).find(isVideo);
      if (video) void scan(video);
    };
    scanFirst.current = scanVideos;

    const onEnter = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      depth += 1;
      setDragging(true);
      preloadLiveWorld();
    };
    const onOver = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      event.preventDefault(); // a drop only happens where dragover was cancelled
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    };
    const onLeave = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const onDrop = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      event.preventDefault(); // or the browser opens the file in place of the app, a video or not
      depth = 0;
      setDragging(false);
      scanVideos(event.dataTransfer?.files ?? []);
    };

    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      stop.abort();
      scanFirst.current = null;
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [dismiss, endLive]);

  return (
    <Scanning.Provider value={scanFiles}>
      {children}
      {dragging && (
        <div className="video-drop" role="region" aria-label="Drop a video">
          <Film size={44} strokeWidth={1.5} aria-hidden />
          <span>Drop to scan</span>
        </div>
      )}
      {live && (
        <Suspense fallback={null}>
          <LiveWorld key={live.key} picture={live.picture} jobId={live.jobId} startedAt={live.startedAt} onClose={() => endLive(live.key)} />
        </Suspense>
      )}
      {chips.length > 0 && (
        <div className="video-drop__chips">
          {chips.map((chip) => (
            <div
              key={chip.key}
              className="video-drop__chip"
              role="status"
              aria-label={chip.offer ? 'Imagined views' : 'Video scan'}
              data-failed={chip.failed}
              data-waiting={chip.waiting !== null}
            >
              {chip.offer ? (
                <PainterOffer pack={chip.offer} onDismiss={() => dismiss(chip.key)} />
              ) : chip.waiting !== null && chip.jobId !== null ? (
                <PackChip
                  name={chip.waiting}
                  message={chip.message}
                  onCancel={async () => {
                    await backendBridge.cancelJob(chip.jobId as string);
                    dismiss(chip.key); // the job ends as "Cancelled" and is followed to that; the chip is not kept for it
                  }}
                />
              ) : (
                <>
                  <span className="video-drop__text">{chip.message}</span>
                  {chip.failed ? (
                    <button type="button" className="video-drop__close" aria-label="Dismiss" onClick={() => dismiss(chip.key)}>
                      <X size={14} aria-hidden />
                    </button>
                  ) : (
                    <span
                      className="video-drop__bar"
                      data-counted={chip.pct !== null}
                      style={chip.pct === null ? undefined : { width: `${chip.pct}%` }}
                      aria-hidden
                    />
                  )}
                </>
              )}
            </div>
          ))}
        </div>
      )}
    </Scanning.Provider>
  );
};
