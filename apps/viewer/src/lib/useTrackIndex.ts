import { useEffect, useState } from 'react';
import type { TrackIndex } from '@daycube/api-client';
import { parseTrack } from './trackPlayer';

/**
 * A track's ``frames.json``, fetched once from ``framesUrl`` (a moment's ``track.frames``) and checked (``parseTrack``). Null
 * while it loads, with no URL, and when it cannot be had or does not hold: a track that is not whole is left out, and the
 * scan is as it was without one.
 */
export function useTrackIndex(framesUrl: string | null): TrackIndex | null {
  const [loaded, setLoaded] = useState<{ url: string; index: TrackIndex } | null>(null);
  useEffect(() => {
    if (!framesUrl) return;
    const stop = new AbortController();
    fetch(framesUrl, { signal: stop.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`The track's frames did not load (${response.status})`);
        return response.json() as Promise<unknown>;
      })
      .then(parseTrack)
      .then(
        (index) => {
          if (!stop.signal.aborted) setLoaded({ url: framesUrl, index });
        },
        (error: unknown) => {
          if (!stop.signal.aborted) console.warn('The track is not drawn:', error);
        },
      );
    return () => stop.abort();
  }, [framesUrl]);
  return framesUrl && loaded?.url === framesUrl ? loaded.index : null;
}
