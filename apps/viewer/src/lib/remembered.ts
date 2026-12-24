import { useEffect, useState } from 'react';

/** A choice that every view shares and this browser remembers. */
export interface Remembered<T extends string> {
  now(): T;
  set(choice: T): void;
  /** The choice in a view, and a way to change it. */
  use(): [T, (choice: T) => void];
}

/** The choice among ``options`` kept in local storage under ``store``; ``fallback`` where none is, or storage is blocked. */
export function remembered<T extends string>(store: string, options: readonly T[], fallback: T): Remembered<T> {
  const watchers = new Set<() => void>();
  let chosen: T | null = null; // for this visit: it holds where storage is blocked
  const now = (): T => {
    if (chosen === null) {
      let kept: string | null | undefined;
      try {
        kept = globalThis.localStorage?.getItem(store);
      } catch {
        kept = null;
      }
      chosen = options.find((option) => option === kept) ?? fallback;
    }
    return chosen;
  };
  const set = (choice: T): void => {
    chosen = choice;
    try {
      globalThis.localStorage?.setItem(store, choice);
    } catch {
      // a private window: the choice lasts this visit
    }
    for (const watcher of watchers) watcher();
  };
  const use = (): [T, (choice: T) => void] => {
    const [choice, setChoice] = useState(now);
    useEffect(() => {
      const read = () => setChoice(now());
      read(); // it may have changed since the view was first drawn
      watchers.add(read);
      return () => void watchers.delete(read);
    }, []);
    return [choice, set];
  };
  return { now, set, use };
}
