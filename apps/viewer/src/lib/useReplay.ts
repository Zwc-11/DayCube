import { useEffect, useMemo } from 'react';
import type { TrackIndex } from '@daycube/api-client';
import type { ReplayProp } from '../components/live/ReplayLayer';
import { backendBridge } from './backendBridge';
import { remembered } from './remembered';
import { isListed, parseReplay } from './replay';

/** Whether Live shows the replay near the phone's path (on until a person switches it off): off is Live without it. */
export const replayShown = remembered('daycube.replay.v1', ['on', 'off'], 'on');

type Scene = Record<string, unknown>;

/**
 * The replay that the scan whose ``scene.json`` is ``scene`` (null while it is read) and whose track is ``track`` has listed as it is opened: null where there is none, and while it is switched off.
 *
 * A track that could have one and was not given it (its frames say whether their cameras were put right, ``refined``, either way, and there is no entry) has it asked for, once, and shows it the next time
 * the scan is opened: the view that a person is in does not change under them. A track of before that says neither, and is asked for none: its Live stays as it is.
 */
export function useReplay(date: string, moment: string, scene: Scene | null, track: TrackIndex | null): ReplayProp | null {
  const on = replayShown.use()[0] === 'on';
  const listed = scene?.replay;
  const missing = on && scene !== null && listed === undefined && !!track?.frames.some((frame) => frame.refined !== undefined);
  useEffect(() => {
    if (missing) backendBridge.makeReplay(moment, date).catch(() => undefined); // no token, or an older API: Live is what it is without
  }, [missing, moment, date]);
  return useMemo(() => {
    const index = on && track && isListed(listed) ? parseReplay(listed, track.frames.length) : null;
    return index && { index, file: (name) => backendBridge.assetUrl(date, `moments/${moment}/${name}`) };
  }, [on, listed, track, moment, date]);
}

/** Whether the scan whose ``scene.json`` is ``scene`` opens with a replay: it is listed, so the view need not wait for it to know, and it is not switched off. */
export function useOpensWithReplay(scene: Scene | null): boolean {
  return replayShown.use()[0] === 'on' && isListed(scene?.replay);
}
