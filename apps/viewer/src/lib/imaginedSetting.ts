import { useEffect, useState } from 'react';

/**
 * Whether what a model painted (docs/imagined.md) is shown: one choice for every view that has it, off until a person asks for it,
 * and remembered by this browser.
 */

const STORE = 'daycube.imagined.v1';

const watchers = new Set<() => void>();
/** The choice for this visit; null until it is read. It holds where storage is blocked. */
let chosen: boolean | null = null;

/** The choice, from local storage the first time (which can be empty or throw: off then). */
export function imaginedShown(): boolean {
  if (chosen === null) {
    try {
      chosen = globalThis.localStorage?.getItem(STORE) === 'on';
    } catch {
      chosen = false;
    }
  }
  return chosen;
}

/** Sets the choice, for every view open now and the visits to come. */
export function showImagined(on: boolean): void {
  chosen = on;
  try {
    globalThis.localStorage?.setItem(STORE, on ? 'on' : 'off');
  } catch {
    // a private window or blocked storage: the choice lasts this visit
  }
  for (const watcher of watchers) watcher();
}

/** Calls ``watcher`` when the choice changes, until the returned function is called. */
export function watchImagined(watcher: () => void): () => void {
  watchers.add(watcher);
  return () => void watchers.delete(watcher);
}

/** The choice in a view, and whether the view was ever asked for the layer: its files are fetched from then on, and never before. */
export function useImaginedShown(): { on: boolean; wanted: boolean } {
  const [on, setOn] = useState(imaginedShown);
  const [wanted, setWanted] = useState(on);
  useEffect(() => {
    const read = () => {
      setOn(imaginedShown());
      if (imaginedShown()) setWanted(true);
    };
    read(); // it may have changed since the view was first drawn
    return watchImagined(read);
  }, []);
  return { on, wanted };
}
