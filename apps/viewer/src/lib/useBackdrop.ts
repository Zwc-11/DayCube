import { useEffect, useMemo, useState } from 'react';
import type { SceneBackdrop } from '@daycube/api-client';
import { type BackdropProp, backdropOf } from './backdrop';
import { backendBridge } from './backendBridge';

type Scene = Record<string, unknown>;

/** Whether the scan is a video's world, which can be given a backdrop: a depth model made its depth. */
const ofVideo = (scene: Scene): boolean => (scene.splat as { depth_by?: string } | null | undefined)?.depth_by === 'model';

/**
 * The backdrop of the scan whose ``scene.json`` is ``scene`` (null while it is read). A video's scan made before there were backdrops has no entry: it is
 * asked for once, when the scan is opened, and drawn when it comes. A scan that cannot have one is drawn without.
 */
export function useBackdrop(date: string, moment: string, scene: Scene | null): BackdropProp | null {
  const [made, setMade] = useState<{ moment: string; entry: SceneBackdrop | null } | null>(null);
  const listed = scene?.backdrop as SceneBackdrop | null | undefined;
  const missing = scene !== null && listed === undefined && ofVideo(scene);
  useEffect(() => {
    if (!missing) return;
    let alive = true;
    backendBridge.makeBackdrop(moment, date).then(
      (entry) => alive && setMade({ moment, entry }),
      () => undefined, // no token, or an older API: the scan is drawn as it was
    );
    return () => {
      alive = false;
    };
  }, [missing, moment, date]);
  const entry = listed ?? (made?.moment === moment ? made.entry : null);
  return useMemo(() => backdropOf(entry, (name) => backendBridge.assetUrl(date, `moments/${moment}/${name}`)), [entry, date, moment]);
}
