/** What the end-to-end tests read of what Live draws of the present (``window.__present``, development and test builds): whether it is drawn
 *  as splats (``PresentLayer``) or as sheets (``TrackLayer``), both over the place, the video time drawn, the frames on show (their keys,
 *  oldest first), the present splats drawn, and each followed object's offset from where its frame saw it, metres, by id. */
export interface PresentStatus {
  mode: 'splats' | 'sheet';
  t: number;
  alive: string[];
  splats: number;
  offsets: Record<string, [number, number, number]>;
}

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';

export function publishPresent(status: PresentStatus): void {
  if (publishes) (window as unknown as { __present?: PresentStatus }).__present = status;
}
