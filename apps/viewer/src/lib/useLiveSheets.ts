import { useEffect, useState } from 'react';
import { ApiError, type LiveAnswer, type LiveFrame } from '@daycube/api-client';
import { backendBridge } from './backendBridge';
import { decodeDepth, type Sheet, sheetOf } from './liveSheet';

/** How often a job's live frames are asked for. A frame is published about once a second, so a quarter of a
 *  second adds on average an eighth of a second, a twelfth of the 3 s that the first 3D view has to come in, and
 *  the answer is a few hundred bytes of JSON. */
export const LIVE_POLL_MS = 250;

/** A live frame ready to draw: its sheet and its picture. */
export interface LiveSheet {
  key: string;
  sheet: Sheet;
  bitmap: ImageBitmap;
}

export interface LiveSheets {
  stage: LiveAnswer['stage'];
  /** The frames on show, the first of the stage first. */
  sheets: LiveSheet[];
}

const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener('abort', () => { clearTimeout(timer); resolve(); }, { once: true });
  });

async function build(id: string, frame: LiveFrame, signal: AbortSignal): Promise<LiveSheet> {
  const [picture, depth] = await Promise.all([
    backendBridge.liveFile(id, frame.image.name, signal),
    backendBridge.liveFile(id, frame.depth.name, signal),
  ]);
  const bitmap = await createImageBitmap(new Blob([picture], { type: 'image/jpeg' }));
  return { key: frame.key, sheet: sheetOf(frame, decodeDepth(depth, frame.depth.w, frame.depth.h)), bitmap };
}

/**
 * The live frames of job ``id`` (docs/live.md), from the first answer on: ``/live`` is asked for every
 * ``LIVE_POLL_MS`` until the job ends (404) or the view is left, and each frame's picture and depth are fetched
 * once, whatever the answers after say, keyed by the frame's ``key``. A frame that could not be fetched is asked
 * for again at the next answer. What is on show changes only when the answer's first frame is in, so that the view
 * is never without its first frame and the camera is fitted to that frame's.
 */
export function useLiveSheets(id: string | null): LiveSheets {
  const [shown, setShown] = useState<LiveSheets>({ stage: 'none', sheets: [] });

  useEffect(() => {
    if (!id) return;
    const stop = new AbortController();
    const built = new Map<string, LiveSheet>();
    const asked = new Set<string>();
    let version = 0;
    let stage: LiveAnswer['stage'] = 'none';
    let keys: string[] = []; // the answer's frames, first first

    const show = () => {
      if (!keys.length || !built.has(keys[0])) return; // the answer's first frame is not in: leave the view as it is
      for (const [key, frame] of built) {
        if (keys.includes(key)) continue;
        frame.bitmap.close();
        built.delete(key);
      }
      setShown({ stage, sheets: keys.flatMap((key) => built.get(key) ?? []) });
    };

    const fetchFrame = (frame: LiveFrame) => {
      asked.add(frame.key);
      build(id, frame, stop.signal).then(
        (made) => {
          if (stop.signal.aborted || !keys.includes(frame.key)) return made.bitmap.close(); // the view or the answer has moved on
          built.set(frame.key, made);
          show();
        },
        () => asked.delete(frame.key),
      );
    };

    (async () => {
      while (!stop.signal.aborted) {
        try {
          const answer = await backendBridge.liveFrames(id, stop.signal);
          if (answer.version !== version) {
            [version, stage, keys] = [answer.version, answer.stage, answer.frames.map((frame) => frame.key)];
            show();
          }
          for (const frame of answer.frames) if (!built.has(frame.key) && !asked.has(frame.key)) fetchFrame(frame);
        } catch (error) {
          if (stop.signal.aborted || (error instanceof ApiError && error.status === 404)) return; // left, or the job has ended
          // a dropped connection or a busy server: the next answer is tried
        }
        await sleep(LIVE_POLL_MS, stop.signal);
      }
    })();

    return () => {
      stop.abort();
      for (const { bitmap } of built.values()) bitmap.close();
    };
  }, [id]);

  return shown;
}
