/**
 * The video as the clock of the track: the time of the picture it shows, so that the 3D shows that moment.
 *
 * Where the browser has ``requestVideoFrameCallback`` the clock is the media time of each frame as it is presented, and
 * the playing between frames is that API's. Where it has not, it is ``currentTime``, read on ``timeupdate`` (about four
 * times a second) and on every animation frame while the video plays. In both, a seek or a scrub moves the clock at once,
 * paused or not (``seeking``, ``seeked``), and a video that has not been played is at its start: 0.
 */

/** The part of a media element the clock reads: a ``<video>``, or a stand-in in the unit tests. */
export interface ClockedMedia extends EventTarget {
  currentTime: number;
  paused: boolean;
  ended: boolean;
  requestVideoFrameCallback?: (callback: (now: number, metadata: { mediaTime: number }) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
}

/** Animation frames, which the fallback reads the time on while the video plays. */
export interface Frames {
  request: (callback: () => void) => number;
  cancel: (handle: number) => void;
}

export interface VideoClock {
  /** Seconds into the video, as of the picture on show (see above). */
  read: () => number;
  dispose: () => void;
}

/** Events that move the time without a frame being presented: a jump of the playhead, and the video's start or end. */
const JUMPS = ['seeking', 'seeked', 'loadedmetadata', 'emptied'] as const;

const browserFrames = (): Frames => ({ request: (callback) => requestAnimationFrame(callback), cancel: (handle) => cancelAnimationFrame(handle) });

export function createVideoClock(media: ClockedMedia, frames: Frames = browserFrames()): VideoClock {
  let time = media.currentTime;
  const sync = () => {
    time = media.currentTime;
  };
  const stops: (() => void)[] = [];
  const on = (names: readonly string[], handler: () => void) => {
    for (const name of names) {
      media.addEventListener(name, handler);
      stops.push(() => media.removeEventListener(name, handler));
    }
  };
  on(JUMPS, sync);

  if (typeof media.requestVideoFrameCallback === 'function' && typeof media.cancelVideoFrameCallback === 'function') {
    const request = media.requestVideoFrameCallback.bind(media);
    const cancel = media.cancelVideoFrameCallback.bind(media);
    let handle = 0;
    const presented = (_now: number, metadata: { mediaTime: number }) => {
      time = metadata.mediaTime;
      handle = request(presented);
    };
    handle = request(presented);
    stops.push(() => cancel(handle));
  } else {
    let raf = 0;
    const loop = () => {
      sync();
      raf = frames.request(loop);
    };
    const start = () => {
      if (!raf) raf = frames.request(loop);
    };
    const stop = () => {
      if (raf) frames.cancel(raf);
      raf = 0;
      sync();
    };
    on(['timeupdate'], sync);
    on(['play', 'playing'], start);
    on(['pause', 'ended'], stop);
    stops.push(() => {
      if (raf) frames.cancel(raf);
      raf = 0;
    });
    if (!media.paused && !media.ended) start();
  }

  return { read: () => time, dispose: () => stops.splice(0).forEach((stop) => stop()) };
}
