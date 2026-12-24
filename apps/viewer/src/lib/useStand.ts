import { useState } from 'react';
import { STANDS, type Stand } from './meshStand';
import { remembered } from './remembered';
import { LIVE_STAND } from './trackPlayer';

/** The stand that Live opens at for a scan with a replay: the phone's own path, where the replay is at its best (docs/scan-replay.md), until a person picks another. */
const replayStand = remembered<Stand>('daycube.livestand.v1', ['phone', ...STANDS], 'phone');

/**
 * Where the camera of ``scan``'s view stands, and what picks another stand. With none picked it is the phone's own in Memory, and in Live the Live stand; with a ``replay`` it is
 * the stand last picked in the Live of such a scan (``replayStand``). A scan without one opens as it did before there were replays, whatever is remembered.
 */
export function useStand(scan: string, live: boolean, replay: boolean): [Stand, (stand: Stand) => void] {
  const [picked, setPicked] = useState<{ scan: string; stand: Stand } | null>(null);
  const [opens, remember] = replayStand.use();
  const own = picked?.scan === scan && (replay || picked.stand !== 'phone') ? picked.stand : null;
  const stand = own ?? (!live ? 'camera' : replay ? opens : LIVE_STAND);
  const pick = (next: Stand): void => {
    setPicked({ scan, stand: next });
    if (live && replay) remember(next);
  };
  return [stand, pick];
}
