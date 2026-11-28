import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Film, X } from 'lucide-react';
import { ApiError, type Job } from '@daycube/api-client';
import { backendBridge } from '../../lib/backendBridge';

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
}

/**
 * A video dropped on the window is sent to the vault and scanned into a world (`daycube scan-video`'s
 * work, as a job); its chip follows the job's messages, and `onScanned` hears of the result. One
 * listener set for the life of the app, whatever page is open.
 */
export const VideoDrop: React.FC<{ onScanned: (scan: ScannedVideo) => void }> = ({ onScanned }) => {
  const [dragging, setDragging] = useState(false);
  const [chips, setChips] = useState<Chip[]>([]);
  const scanned = useRef(onScanned);
  scanned.current = onScanned;
  const made = useRef(0);

  const dismiss = useCallback((key: number) => setChips((list) => list.filter((chip) => chip.key !== key)), []);

  useEffect(() => {
    const stop = new AbortController();
    // dragenter and dragleave fire for every element the pointer crosses; the window is left when
    // every one entered has been left.
    let depth = 0;
    const show = (key: number, change: Partial<Chip>) =>
      setChips((list) => list.map((chip) => (chip.key === key ? { ...chip, ...change } : chip)));

    async function scan(file: File) {
      const key = made.current++;
      setChips((list) => [...list, { key, message: 'Uploading', pct: null, failed: false }]);
      try {
        const { job_id } = await backendBridge.dropVideo(file, stop.signal);
        const job = await backendBridge.followJob(job_id, (update) => show(key, { message: update.message, pct: progressOf(update) }), stop.signal);
        const result: Record<string, unknown> = job.result ?? {};
        const { day, moment } = result;
        if (job.status === 'complete' && typeof day === 'string' && typeof moment === 'string') {
          dismiss(key);
          scanned.current({ day, moment });
        } else {
          show(key, { message: job.message, pct: null, failed: true });
        }
      } catch (error) {
        if (!stop.signal.aborted) {
          show(key, { message: error instanceof ApiError ? error.message : 'The video could not be sent', failed: true });
        }
      }
    }

    const onEnter = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      depth += 1;
      setDragging(true);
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
      const video = Array.from(event.dataTransfer?.files ?? []).find(isVideo);
      if (video) void scan(video);
    };

    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      stop.abort();
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [dismiss]);

  return (
    <>
      {dragging && (
        <div className="video-drop" role="region" aria-label="Drop a video">
          <Film size={44} strokeWidth={1.5} aria-hidden />
          <span>Drop to scan</span>
        </div>
      )}
      {chips.length > 0 && (
        <div className="video-drop__chips">
          {chips.map((chip) => (
            <div key={chip.key} className="video-drop__chip" role="status" aria-label="Video scan" data-failed={chip.failed}>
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
            </div>
          ))}
        </div>
      )}
    </>
  );
};
