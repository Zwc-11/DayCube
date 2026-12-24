import { useEffect, useState } from 'react';
import type { PaintedPages, TrackFrame } from '@daycube/api-client';
import { backendBridge } from './backendBridge';
import { isPaintedView, parsePainted } from './replay';

/** Views that a model painted of a scan's place (``scene.json``'s ``replay.painted``, docs/scan-replay.md, "Painted pages"), and where their files are. */
export interface PaintedProp {
  pages: PaintedPages;
  frames: readonly TrackFrame[];
  /** The URL of the views' own list: their pictures are beside it. */
  base: string;
  /** The URL of one of the moment's files. */
  file: (name: string) => string;
}

/** How often a scan that somebody walks in is asked for new ones, ms: a painter makes a block of views in some seconds. */
export const PAINTED_POLL_MS = 3000;

/** The painted views of the scan ``moment``, asked for while ``active`` (somebody walks in it) and again every ``PAINTED_POLL_MS``; null while there are none. */
export function usePainted(date: string, moment: string, active: boolean): PaintedProp | null {
  const [made, setMade] = useState<{ moment: string; prop: PaintedProp } | null>(null);
  useEffect(() => {
    if (!active) return;
    let alive = true;
    let timer = 0;
    let had = '';
    const file = (name: string): string => backendBridge.assetUrl(date, `moments/${moment}/${name}`);
    const look = async (): Promise<void> => {
      const answer = await backendBridge.moment(date, moment);
      const pages = parsePainted((answer?.scene.replay as { painted?: unknown } | null | undefined)?.painted);
      const now = JSON.stringify(pages);
      if (!alive || !pages || now === had) return;
      const base = file(pages.views);
      const response = await fetch(base, { cache: 'no-cache' }); // the list grows under one name
      if (!response.ok) throw new Error(`${pages.views} did not load (${response.status})`);
      const { frames } = (await response.json()) as { frames?: TrackFrame[] };
      if (!alive) return;
      if (!Array.isArray(frames) || frames.length < pages.frames || !frames.every(isPaintedView)) throw new Error('its list is not whole');
      had = now;
      setMade({ moment, prop: { pages, frames: frames.slice(0, pages.frames), base, file } }); // one listed since is of the next entry
    };
    const again = (): void => {
      look()
        .catch((error: unknown) => alive && console.warn("The scan's painted views did not load:", error))
        .finally(() => alive && (timer = window.setTimeout(again, PAINTED_POLL_MS)));
    };
    again();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [date, moment, active]);
  return active && made?.moment === moment ? made.prop : null;
}
