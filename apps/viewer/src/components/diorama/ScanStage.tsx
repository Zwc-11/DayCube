import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { Footprints, Maximize2 } from 'lucide-react';
import type { SceneMesh, SceneSplat, SplatCameras } from '@daycube/api-client';
import type { ScanReplay } from '@daycube/schemas';
import { backendBridge } from '../../lib/backendBridge';
import { PLAYBACK_TICK_MS, type PlayClock, type Walk, advancePlayhead, daySchedule } from '../../lib/walkRoute';
import type { Layer } from '../../types/daycube';

/**
 * A visit's own scan on the day's stage. Use the time-indexed replay when prepared.
 * The static scene stays available. Dragging lets the viewer look around.
 */

const SplatView = lazy(() => import('../modals/SplatView'));
const MeshView = lazy(() => import('../modals/MeshView'));
const ReplayView = lazy(() => import('../modals/ReplayView'));

export interface ScanScene {
  kind: 'splat' | 'mesh';
  url: string;
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  label: string;
}

/** Hours since local midnight of an ISO time written with its offset ("…T16:27:49-04:00": 16.46). */
export function hoursOf(iso: string): number {
  const m = /T(\d{2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?/.exec(iso);
  return m ? Number(m[1]) + Number(m[2]) / 60 + Number(m[3] ?? 0) / 3600 : Number.NaN;
}

/** Seconds into a capture that started at ``startHours`` and lasted ``duration`` s, at the
 * timeline's ``tod`` (hours): before it, its start; after it, its end. */
export function captureSeconds(tod: number, startHours: number, duration: number): number {
  return Math.min(Math.max((tod - startHours) * 3600, 0), Math.max(duration, 0));
}

/** The playhead after ``seconds`` of playback while a scan is on the stage: over the scan's
 * span (hours), the walk plays at its own speed times ``speed``; elsewhere at the day's pace, which
 * stops at the scan's start rather than jumping over its seconds. */
export function advanceOverScan(walks: Walk[], tod: number, seconds: number, speed: number, span: [number, number] | null): number {
  if (span && tod >= span[0] && tod < span[1]) return Math.min(span[1], tod + (seconds * speed) / 3600);
  const next = advancePlayhead(walks, tod, seconds, speed);
  return span && tod < span[0] && next > span[0] ? span[0] : next;
}

/** The best static scene available for a scan. */
export function bestScene(
  scene: Record<string, unknown>,
  file: (name: string) => string
): ScanScene | null {
  const splat = scene.splat && typeof scene.splat === 'object' ? (scene.splat as SceneSplat) : null;
  const mesh = scene.mesh && typeof scene.mesh === 'object' ? (scene.mesh as SceneMesh) : null;
  if (splat?.trained) {
    const psnr = splat.training?.psnr_db ? `, ${splat.training.psnr_db.toFixed(1)} dB` : '';
    return { kind: 'splat', url: file(splat.trained), bounds: splat.bounds, label: `trained splat, ${(splat.splats ?? 0).toLocaleString()} splats${psnr}` };
  }
  if (mesh?.file) return { kind: 'mesh', url: file(mesh.file), bounds: mesh.bounds, label: `mesh, ${mesh.triangles.toLocaleString()} triangles` };
  if (splat?.lidar) return { kind: 'splat', url: file(splat.lidar), bounds: splat.bounds, label: `${splat.depth_by === 'model' ? 'Estimated' : 'LiDAR'} points, ${splat.points.toLocaleString()}` };
  return null;
}

/** Short replays can start and end in the same minute. */
function clock(hours: number, seconds = false): string {
  const ticks = Math.round(hours * (seconds ? 3600 : 60));
  const minutes = seconds ? Math.floor(ticks / 60) : ticks;
  const parts = [Math.floor(minutes / 60), minutes % 60];
  if (seconds) parts.push(ticks % 60);
  return parts.map(value => String(value).padStart(2, '0')).join(':');
}

interface Loaded {
  scene: ScanScene | null;
  replay: ScanReplay | null;
  replayError: boolean;
  cameras: SplatCameras | null;
  start: number;
  duration: number;
}

interface ScanStageProps {
  date: string;
  momentId: string;
  /** The timeline's time, in hours. */
  tod: number;
  /** Playback, so the camera moves every frame between the app's 10 Hz ticks (as the diorama's
   * walker does). */
  playing: boolean;
  speed: number;
  layers: Layer[];
  /** The scan has no 3D scene (no depth, nothing made yet): the stage shows the diorama. */
  onNoScene: (momentId: string) => void;
  /** Open the scan's own view: its video, the walk on the map, the other scenes. */
  onOpen: (momentId: string) => void;
  /** The scan's span in hours once known, for the app's playback (``advanceOverScan``). */
  onSpan?: (span: [number, number] | null) => void;
}

export const ScanStage: React.FC<ScanStageProps> = ({ date, momentId, tod, playing, speed, layers, onNoScene, onOpen, onSpan }) => {
  const [loaded, setLoaded] = useState<Loaded | null | 'loading'>('loading');
  const [following, setFollowing] = useState(true);
  const [original, setOriginal] = useState(false);
  const play = useRef<PlayClock>({ tod, at: performance.now(), playing, speed, walks: [] }).current;
  if (play.tod !== tod) {
    play.tod = tod;
    play.at = performance.now();
  }
  play.playing = playing;
  play.speed = speed;
  play.walks = daySchedule(layers);
  const span = useRef({ start: 0, duration: 0 });
  if (loaded && loaded !== 'loading') span.current = { start: loaded.start, duration: loaded.duration };
  const readTime = useCallback(() => {
    const { start, duration } = span.current;
    // Between the app's ticks, carried on as the app will carry it.
    const elapsed = play.playing ? Math.min(PLAYBACK_TICK_MS, Math.max(0, performance.now() - play.at)) / 1000 : 0;
    const now = elapsed ? advanceOverScan(play.walks, play.tod, elapsed, play.speed, [start, start + duration / 3600]) : play.tod;
    return captureSeconds(now, start, duration);
  }, [play]);

  useEffect(() => {
    let live = true;
    setLoaded('loading');
    setFollowing(true);
    setOriginal(false);
    backendBridge.moment(date, momentId).then(
      (m) => {
        if (!live) return;
        const id = m?.meta.id ?? momentId;
        const scene = m ? bestScene(m.scene, (name) => backendBridge.assetUrl(date, `moments/${id}/${name}`)) : null;
        if (!m || (!scene && !m.replay)) {
          setLoaded(null);
          onNoScene(momentId);
          return;
        }
        const start = hoursOf(m.meta.t0);
        setLoaded({ scene, replay: m.replay, replayError: m.replayError, cameras: m.splatCameras, start, duration: m.meta.duration_s });
        onSpan?.([start, start + m.meta.duration_s / 3600]);
      },
      () => {
        if (!live) return;
        setLoaded(null);
        onNoScene(momentId);
      }
    );
    return () => {
      live = false;
      onSpan?.(null);
    };
  }, [date, momentId, onNoScene, onSpan]);

  if (loaded === null) return null;
  if (loaded === 'loading') {
    return (
      <div className="scan-stage" data-testid="scan-stage" data-state="loading">
        <div className="splat__status">Loading the scan…</div>
      </div>
    );
  }
  const t = captureSeconds(tod, loaded.start, loaded.duration);
  const end = loaded.start + loaded.duration / 3600;
  const during = tod >= loaded.start && tod <= end;
  const { scene, replayError } = loaded;
  const replay = !original && loaded.replay;
  const precise = !!loaded.replay && loaded.duration < 60;
  const View = scene?.kind === 'mesh' ? MeshView : SplatView;
  const description = replay ? `3D replay · ${replay.depth_source === 'model' ? 'estimated depth' : 'provided depth'}` : scene?.label;
  return (
    <div className="scan-stage" data-testid="scan-stage" data-state="ready" data-kind={replay ? 'replay' : scene?.kind}>
      <Suspense fallback={<div className="splat__status">Loading the 3D view…</div>}>
        {replay ? (
          <ReplayView date={date} replay={replay} clock={readTime} following={following}
            onLookAround={() => setFollowing(false)} onFollow={() => setFollowing(true)}
            onFailure={() => { setLoaded({ ...loaded, replay: null, replayError: true }); setFollowing(true); }} />
        ) : scene && <View
          url={scene.url}
          cameras={loaded.cameras}
          bounds={scene.bounds}
          t={t}
          clock={readTime}
          following={following}
          onLookAround={() => setFollowing(false)}
          label={`The scan made here in 3D: ${scene.label}`}
        />}
      </Suspense>
      <div className="scan-stage__bar">
        <span className="scan-stage__caption num" data-testid="scan-caption">
          Scan {clock(loaded.start, precise)}–{clock(end, precise)} · {replayError && '3D replay unavailable · '}{description}
          {during ? '' : ` · the timeline is at ${clock(tod, precise)}, outside the scan`}
        </span>
        {loaded.replay && scene && (
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => { setOriginal(!original); setFollowing(true); }}>
            {original ? '3D replay' : scene.kind === 'mesh' ? 'Mesh' : 'Splat'}
          </button>
        )}
        {!following && (replay || loaded.cameras) && (
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => setFollowing(true)}>
            <Footprints size={14} aria-hidden /> Follow the walk
          </button>
        )}
        <button type="button" className="btn btn--secondary btn--sm" onClick={() => onOpen(momentId)}>
          <Maximize2 size={14} aria-hidden /> Video and scenes
        </button>
      </div>
    </div>
  );
};

export default ScanStage;
