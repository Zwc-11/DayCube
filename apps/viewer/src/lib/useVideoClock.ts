import { useCallback, useEffect, useRef } from 'react';
import { createVideoClock, type VideoClock } from './videoClock';

/**
 * The clock of ``media`` (``createVideoClock``) as a function to read the time with, which is the same function for as
 * long as the component lives: 0 until there is a media element, and while it has none.
 */
export function useVideoClock(media: HTMLMediaElement | null): () => number {
  const clock = useRef<VideoClock | null>(null);
  useEffect(() => {
    if (!media) return;
    const made = createVideoClock(media);
    clock.current = made;
    return () => {
      made.dispose();
      if (clock.current === made) clock.current = null;
    };
  }, [media]);
  return useCallback(() => clock.current?.read() ?? 0, []);
}
