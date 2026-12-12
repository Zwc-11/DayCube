import React, { useEffect, useRef, useState } from 'react';
import type { ScanReplay } from '@daycube/schemas';
import { openReplay, type ReplayInput, type ReplayMode } from '../../lib/replay';
import { SceneResources } from '../../lib/sceneResources';
import { backendBridge } from '../../lib/backendBridge';

interface Props {
  date: string;
  replay: ScanReplay;
  clock: () => number;
  following: boolean;
  onLookAround: () => void;
  onFollow: () => void;
  onFailure: () => void;
}

export default function ReplayView({ date, replay, clock, following, onLookAround, onFollow, onFailure }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false);
  const [elevated, setElevated] = useState(true);
  const [mode, setMode] = useState<ReplayMode>('offline');
  const input = useRef<ReplayInput>({ clock, following, elevated, mode, lookaheadMs: 500, inspect: 'composite' }).current;
  const failure = useRef(onFailure);
  input.clock = clock;
  input.following = following;
  input.elevated = elevated;
  input.mode = mode;
  failure.current = onFailure;
  const offlinePoses = (replay.reconstruction_scope ?? 'offline') === 'offline';

  useEffect(() => {
    const resources = new SceneResources();
    let alive = true;
    setReady(false);
    const fail = () => {
      if (!alive) return;
      alive = false;
      resources.dispose();
      failure.current();
    };
    const base = backendBridge.assetUrl(date, `moments/${replay.moment}/replay/${replay.revision}/`);
    openReplay(root.current!, replay, base, input, resources, fail).then((live) => {
      if (!alive || !live) return;
      if (import.meta.env.DEV) {
        const debug = window as Window & { __replay?: typeof live };
        debug.__replay = live;
        resources.own(() => { if (debug.__replay === live) delete debug.__replay; });
      }
      setReady(true);
    }).catch(fail);
    return () => { alive = false; resources.dispose(); };
  }, [date, replay, input]);

  return (
    <div className="splat" role="group" aria-label="3D replay from recorded frames and estimated geometry">
      <div className="splat__canvas" ref={root} data-testid="replay-view" data-state={ready ? 'ready' : 'loading'}
        data-mode={mode} data-scope={offlinePoses ? 'offline' : 'causal'}
        onPointerDown={() => following && onLookAround()} onWheel={() => following && onLookAround()} />
      {!ready && <div className="splat__status" role="status">Loading 3D replay…</div>}
      <div className="splat__gpu" style={{ display: 'flex', gap: 6, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
        <div className="seg seg--sm" role="group" aria-label="Replay timing">
          <button type="button" className="seg__item" aria-pressed={mode === 'offline'}
            title="Reference full-clip replay"
            onClick={() => setMode('offline')}>Full</button>
          <button type="button" className="seg__item" aria-pressed={mode === 'past'}
            title={offlinePoses ? 'Past observations only (0 ms lookahead; upstream poses offline)' : 'Past observations only (0 ms lookahead)'}
            onClick={() => setMode('past')}>Live</button>
          <button type="button" className="seg__item" aria-pressed={mode === 'buffered-fill'}
            title={offlinePoses ? '500 ms buffered gap-fill preserving past pixels (upstream poses offline)' : '500 ms buffered gap-fill preserving past pixels'}
            onClick={() => setMode('buffered-fill')}>+0.5s</button>
        </div>
        <div className="seg seg--sm" role="group" aria-label="Replay camera">
          <button type="button" className="seg__item" aria-pressed={following && !elevated}
            onClick={() => { setElevated(false); onFollow(); }}>Eye level</button>
          <button type="button" className="seg__item" aria-pressed={following && elevated}
            title="Rise above the walk where nearby frames agree"
            onClick={() => { setElevated(true); onFollow(); }}>Raised</button>
        </div>
      </div>
    </div>
  );
}
