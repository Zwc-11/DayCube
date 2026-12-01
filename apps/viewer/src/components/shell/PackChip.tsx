import React, { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { ApiError, type PackInfo } from '@daycube/api-client';
import { backendBridge } from '../../lib/backendBridge';
import {
  OFFER_ASKED,
  PACK_POLL_MS,
  failedWords,
  lastLine,
  needsWords,
  offerWords,
  phaseOf,
  progressWords,
  type Ask,
} from '../../lib/packWording';

const messageOf = (error: unknown, fallback: string): string => (error instanceof ApiError ? error.message : fallback);

/**
 * The inside of the chip of a video that waits for its GPU pack (VideoDrop). The video is on the API already; the
 * pack, which is large, is installed once, and the person decides to here, where they dropped the video: Install asks
 * the app (the same install as the tools window's button), and the chip follows it, with the time it has taken and
 * the install log's last line. When it is in, the video's job leaves its wait and the chip becomes the scan's own.
 * Where the app is updating a pack that is installed (`PackInfo.updating`) the chip says so, with the same time and log
 * line, and has no buttons: nothing is asked of the person, and the video goes on when the update is done.
 * `message` is the job's own words, shown until the pack has been looked at. Cancel ends the job (`onCancel`).
 */
export const PackChip: React.FC<{ name: string; message: string; onCancel: () => Promise<void> }> = ({ name, message, onCancel }) => {
  const [pack, setPack] = useState<PackInfo | null>(null);
  const [ask, setAsk] = useState<Ask | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const began = useRef<number | null>(null);
  // That the pack was seen updating: the moment after the update, when the pack is installed and the job has not left its
  // wait yet, still says "updating", not "installing".
  const updated = useRef(false);

  useEffect(() => {
    const stop = new AbortController();
    const look = async () => {
      try {
        const found = await backendBridge.pack(name, stop.signal);
        if (found.updating) updated.current = true;
        setPack(found);
        setAsk((was) => (was && found.installing && !was.seen ? { ...was, seen: true } : was));
      } catch {
        // The API did not answer this time: the chip keeps what it showed, and the next look tries again.
      }
      setNow(Date.now());
    };
    void look();
    const timer = setInterval(() => void look(), PACK_POLL_MS);
    return () => {
      stop.abort();
      clearInterval(timer);
    };
  }, [name]);

  const phase = pack ? phaseOf(pack, ask, now) : null;
  if (phase === 'installing') began.current ??= ask?.at ?? now;
  else began.current = null;

  const install = async () => {
    setBusy(true);
    setError(null);
    setAsk({ at: Date.now(), seen: false });
    try {
      await backendBridge.installPack(name);
    } catch (failure) {
      setAsk(null);
      setError(messageOf(failure, 'The install could not be started'));
    } finally {
      setBusy(false);
    }
  };

  const cancel = async () => {
    setBusy(true);
    setError(null);
    try {
      await onCancel();
    } catch (failure) {
      setError(messageOf(failure, 'The video could not be cancelled'));
    } finally {
      setBusy(false);
    }
  };

  const cancelButton = (
    <button type="button" className="btn btn--sm btn--ghost" disabled={busy} onClick={() => void cancel()}>
      Cancel
    </button>
  );

  return (
    <div className="video-drop__pack">
      {pack === null || phase === null ? (
        <span className="video-drop__text">{message}</span>
      ) : phase === 'installing' ? (
        <>
          <span className="video-drop__text">{progressWords(pack, now - (began.current ?? now), updated.current)}</span>
          {lastLine(pack) && <span className="video-drop__log">{lastLine(pack)}</span>}
        </>
      ) : phase === 'failed' ? (
        <>
          <span className="video-drop__text video-drop__text--wrap">{failedWords(pack)}</span>
          {pack.log.length > 0 && <span className="video-drop__lines">{pack.log.join('\n')}</span>}
          <span className="video-drop__actions">
            {pack.can_install && (
              <button type="button" className="btn btn--sm btn--primary" disabled={busy} onClick={() => void install()}>
                Try again
              </button>
            )}
            {cancelButton}
          </span>
        </>
      ) : (
        <>
          <span className="video-drop__text">{needsWords(pack)}</span>
          {!pack.can_install && <code className="video-drop__command">{pack.checkout}</code>}
          <span className="video-drop__actions">
            {pack.can_install && (
              <button type="button" className="btn btn--sm btn--primary" disabled={busy} onClick={() => void install()}>
                Install
              </button>
            )}
            {cancelButton}
          </span>
        </>
      )}
      {error && <span className="video-drop__error">{error}</span>}
    </div>
  );
};

/**
 * The line a finished scan's chip offers: the painter pack, which paints what the video did not see. The scan that is
 * done is not changed by it; the next one is painted. The install goes on while the person looks at their world: the
 * chip says so once and does not follow it.
 */
export const PainterOffer: React.FC<{ pack: PackInfo; onDismiss: () => void }> = ({ pack, onDismiss }) => {
  const [asked, setAsked] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const install = async () => {
    setError(null);
    setAsked(true);
    try {
      await backendBridge.installPack(pack.name);
    } catch (failure) {
      setAsked(false);
      setError(messageOf(failure, 'The install could not be started'));
    }
  };

  return (
    <>
      <span className="video-drop__text">{asked ? OFFER_ASKED : error ?? offerWords(pack)}</span>
      {!asked && (
        <button type="button" className="btn btn--sm btn--primary" onClick={() => void install()}>
          Install
        </button>
      )}
      <button type="button" className="video-drop__close" aria-label="Dismiss" onClick={onDismiss}>
        <X size={14} aria-hidden />
      </button>
    </>
  );
};
