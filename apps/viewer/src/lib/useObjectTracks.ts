import { useEffect, useState } from 'react';
import type { TrackIndex } from '@daycube/api-client';
import { type ObjectTracks, agreesWithCameras, objectsUrl, parseObjectTracks, prepareObjects } from './objectTracks';

/**
 * A track's ``objects.json`` (the name ``index.objects`` gives, beside ``framesUrl``): fetched once, checked (``parseObjectTracks``) and made
 * ready to ask at a time (``prepareObjects``). Null while it loads, for a track with no objects file, for one with no objects in it, and when it
 * cannot be had or does not hold: the track is then as it was without objects, with no figures and no toggle.
 *
 * A file whose ``up`` points the other way from the track's cameras' own would hang its figures from the sky: it is not used (a warning says why).
 */
export function useObjectTracks(framesUrl: string | null, index: TrackIndex | null): ObjectTracks | null {
  const [loaded, setLoaded] = useState<{ url: string; tracks: ObjectTracks } | null>(null);
  const url = framesUrl && index ? objectsUrl(framesUrl, index.objects) : null;
  useEffect(() => {
    if (!url || !index) return;
    const stop = new AbortController();
    fetch(url, { signal: stop.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`The track's objects did not load (${response.status})`);
        return response.json() as Promise<unknown>;
      })
      .then((json) => {
        const tracks = prepareObjects(parseObjectTracks(json));
        if (!tracks.objects.length) return null;
        if (!agreesWithCameras(tracks.up, index.frames)) throw new Error("The objects' up points the other way from the track's cameras'");
        return tracks;
      })
      .then(
        (tracks) => {
          if (tracks && !stop.signal.aborted) setLoaded({ url, tracks });
        },
        (error: unknown) => {
          if (!stop.signal.aborted) console.warn('The objects are not drawn:', error);
        },
      );
    return () => stop.abort();
  }, [url, index]);
  return url && loaded?.url === url ? loaded.tracks : null;
}
