import type { PackInfo } from '@daycube/api-client';

// What the chip of a video that waits for its pack says (components/shell/PackChip.tsx), and when. The pack's own
// words, its label and its size, are the API's (`GET /packs/{name}`, which has them from the app's tools page); the
// rest is here.

/** How often the pack is looked at while a chip waits for it. An install takes minutes and the chip counts seconds;
 *  the look is a stat and a small file on the API's side. */
export const PACK_POLL_MS = 1000;

/** How long after Install is clicked the chip says "installing" before the app has said so. The API starts the app and
 *  the app writes its state a moment later (a second or two); until then what the API says is the last install's, which
 *  may be a failure. Where the app has not said so by then, the install did not start, and the chip is as it was. */
export const INSTALL_START_GRACE_MS = 15_000;

/** The click of Install, and whether the install has been seen to run since. */
export interface Ask {
  at: number;
  seen: boolean;
}

export type PackPhase = 'needs' | 'installing' | 'failed';

/** "45 s", "2 min 10 s", "2 min": whole seconds, the way a person reads a clock that counts an install. */
export function elapsedWords(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  if (minutes === 0) return `${seconds} s`;
  return seconds === 0 ? `${minutes} min` : `${minutes} min ${seconds} s`;
}

/** Which of the chip's three faces the pack is at. An installed pack is "installing" too: the video's job leaves its wait
 *  within a second or two, and the chip is replaced then; "needs its pack" would be a lie in the meantime. A pack that the
 *  app is updating is installing (`updating` is a kind of `installing`), so it has this face, which asks nothing of the
 *  person: no Install and no Cancel. */
export function phaseOf(pack: PackInfo, ask: Ask | null, now: number): PackPhase {
  if (pack.installing || pack.installed) return 'installing';
  if (ask && !ask.seen && now - ask.at < INSTALL_START_GRACE_MS) return 'installing';
  return pack.failed ? 'failed' : 'needs';
}

export const needsWords = (pack: PackInfo): string => `${pack.label} needs its pack · about ${pack.size_gb} GB, downloaded once`;
export const installingWords = (pack: PackInfo, ms: number): string => `Installing the ${pack.label} pack · ${elapsedWords(ms)}`;
/** The same for the app's update of a pack that is installed: it is there, and is being brought up to the app's own lock. */
export const updatingWords = (pack: PackInfo, ms: number): string => `Updating the ${pack.label} pack · ${elapsedWords(ms)}`;
/** What the chip says while the pack is installing: an update's words where the pack is being updated, or was seen to be
 *  (`sawUpdate`: the moment after the update, when the pack is installed and the video's job has not left its wait yet, is
 *  still the update's). */
export const progressWords = (pack: PackInfo, ms: number, sawUpdate: boolean): string =>
  pack.updating || sawUpdate ? updatingWords(pack, ms) : installingWords(pack, ms);
export const failedWords = (pack: PackInfo): string => `The ${pack.label} pack did not install: ${pack.failed ?? 'it did not finish'}`;

/** The last line of the install's log, for a line of small text; empty where there is none yet. */
export const lastLine = (pack: PackInfo): string => pack.log[pack.log.length - 1] ?? '';

/** The painter's offer, on the chip of a scan that is done (`Imagined views`: what a video never saw, painted). */
export const offerWords = (pack: PackInfo): string =>
  `Imagine what the video did not see · ${pack.label} pack, about ${pack.size_gb} GB`;
/** What the chip says once Install is clicked: the scan that is done is not changed by it. */
export const OFFER_ASKED = 'Installing… the next video is painted';

/** Whether the depth models run on a graphics card: a painting on a processor takes days (`imagined.job.wanted`). */
export const onGpu = (device: string | null): boolean => device !== null && device !== 'cpu';

/** Whether the done chip of a scan offers the painter pack: it is not there, nothing installs it, the API can ask the
 *  app to, and the card can paint. */
export const offersPainter = (pack: PackInfo, device: string | null): boolean =>
  !pack.installed && !pack.installing && pack.can_install && onGpu(device);
