import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { Footprints, Maximize2 } from 'lucide-react';
import type { MeshFramesIndex, MomentImagined, SceneMesh, SceneSplat, SplatCameras } from '@daycube/api-client';
import { backendBridge } from '../../lib/backendBridge';
import { DEFAULT_HISTORY_S } from '../../lib/lifetime';
import { BACKDROP_HINT, meshCaption, pointsCaption } from '../../lib/scanWording';
import { type ImaginedSplats, imaginedSplats } from '../../lib/splatImagined';
import { useBackdrop } from '../../lib/useBackdrop';
import { useObjectTracks } from '../../lib/useObjectTracks';
import { useOpensWithReplay, useReplay } from '../../lib/useReplay';
import { useStand } from '../../lib/useStand';
import { useTrackIndex } from '../../lib/useTrackIndex';
import type { TrackProp } from '../live/TrackLayer';
import { StandButtons } from '../modals/StandButtons';
import { PLAYBACK_TICK_MS, type PlayClock, type Walk, advancePlayhead, daySchedule } from '../../lib/walkRoute';
import type { Layer } from '../../types/daycube';

/**
 * A visit's own 3D world on the day's stage: the scan made there (a trained splat, else its
 * mesh, else the LiDAR's points), in place of the diorama drawn for every place of its kind. The
 * camera walks where the phone walked at the timeline's time, so playing the day plays the walk;
 * dragging looks around. Loads only when a visit with a scan is shown.
 *
 * While the playhead is inside the scan's span and the scan has a track, the stage is the scan's Live at the
 * matching video time, as the scan's own dialog shows it (the same views, the same layers), with the camera at
 * the Live stand and nothing of another time: no history, no path walked. Outside the span it is the place.
 */

const SplatView = lazy(() => import('../modals/SplatView'));
const MeshView = lazy(() => import('../modals/MeshView'));

export interface ScanScene {
  kind: 'splat' | 'mesh';
  /** The splat is the trained one, whose Live draws the present as splats (``SplatView``'s ``present``). */
  trained: boolean;
  /** The trained splat's imagined part, drawn with it under its badge while the person has it switched on (no switch on the stage); null without one. */
  imagined: ImaginedSplats | null;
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

/** The best 3D a scan has: the trained splat, else its mesh, else its points (a LiDAR's, or a depth
 * model's for a plain video's scan); null with none. */
export function bestScene(
  scene: Record<string, unknown>,
  file: (name: string) => string
): ScanScene | null {
  const splat = scene.splat && typeof scene.splat === 'object' ? (scene.splat as SceneSplat) : null;
  const mesh = scene.mesh && typeof scene.mesh === 'object' ? (scene.mesh as SceneMesh) : null;
  if (splat?.trained) {
    const psnr = splat.training?.psnr_db ? `, ${splat.training.psnr_db.toFixed(1)} dB` : '';
    const imagined = imaginedSplats(splat, file);
    return { kind: 'splat', trained: true, imagined, url: file(splat.trained), bounds: splat.bounds, label: `trained splat, ${(splat.splats ?? 0).toLocaleString()} splats${psnr}` };
  }
  if (mesh?.file) {
    return { kind: 'mesh', trained: false, imagined: null, url: file(mesh.file), bounds: mesh.bounds, label: meshCaption(mesh) };
  }
  if (splat?.lidar) return { kind: 'splat', trained: false, imagined: null, url: file(splat.lidar), bounds: splat.bounds, label: pointsCaption(splat) };
  return null;
}

/** "16:28": to the nearest minute, as the timeline and the itinerary show times. */
function clock(hours: number): string {
  const minutes = Math.round(hours * 60);
  return `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
}

interface Loaded {
  scene: ScanScene;
  /** The scan's ``scene.json``. */
  raw: Record<string, unknown>;
  cameras: SplatCameras | null;
  /** A mesh's frames, when it is to be coloured from the ones that saw each spot, and the folder of their pictures. */
  frames: MeshFramesIndex | null;
  pictures: string;
  /** What a model painted of the scan's surroundings, once it has. */
  imagined: MomentImagined | null;
  /** The URL of the scan's track (``frames.json``), when it has one: the stage plays its Live inside the span. */
  track: string | null;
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
  // The Imagined layer is the one thing read again when a model finishes painting: the rest of what is loaded
  // keeps its identity, so the mesh view is not rebuilt for it.
  const readImagined = useCallback(
    () =>
      void backendBridge.moment(date, momentId).then((m) => m && setLoaded((now) => (now && now !== 'loading' ? { ...now, imagined: m.imagined } : now))),
    [date, momentId]
  );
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
    backendBridge.moment(date, momentId).then(
      (m) => {
        if (!live) return;
        const id = m?.meta.id ?? momentId;
        const file = (name: string) => backendBridge.assetUrl(date, `moments/${id}/${name}`);
        const scene = m ? bestScene(m.scene, file) : null;
        if (!m || !scene) {
          setLoaded(null);
          onNoScene(momentId);
          return;
        }
        const start = hoursOf(m.meta.t0);
        setLoaded({ scene, raw: m.scene, cameras: m.splatCameras, frames: m.meshFrames, pictures: file('mesh/frames/'), imagined: m.imagined, track: m.track?.frames ?? null, start, duration: m.meta.duration_s });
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

  const trackUrl = loaded && loaded !== 'loading' ? loaded.track : null;
  const trackIndex = useTrackIndex(trackUrl);
  const followed = useObjectTracks(trackUrl, trackIndex);
  const raw = loaded && loaded !== 'loading' ? loaded.raw : null;
  const backdrop = useBackdrop(date, momentId, raw);
  const replay = useReplay(date, momentId, raw, trackIndex);
  const opensWithReplay = useOpensWithReplay(raw);
  // Live inside the span: the video's time is the capture's (the moment's span is its video's).
  const { start, duration } = span.current;
  const during = raw !== null && tod >= start && tod <= start + duration / 3600;
  const live = during && trackIndex !== null && trackUrl !== null;
  const [stand, pickStand] = useStand(momentId, live, opensWithReplay);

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
  // No figures and no history: the stage draws the
  // recording's own pixels at that time and nothing else. Before the span the first frames are built ahead (``warm``), so that the scan's
  // Live begins with a frame and not with the place alone while it is built.
  const track: TrackProp | undefined =
    trackIndex && trackUrl
      ? { index: trackIndex, base: trackUrl, live, warm: tod < loaded.start, historyS: DEFAULT_HISTORY_S, clock: readTime, objects: null, followed }
      : undefined;
  const view = {
    url: loaded.scene.url,
    cameras: loaded.cameras,
    bounds: loaded.scene.bounds,
    t,
    clock: readTime,
    following,
    onLookAround: () => setFollowing(false),
    label: `The scan made here in 3D: ${loaded.scene.label}`,
    track,
    backdrop,
    replay,
  };
  return (
    <div className="scan-stage" data-testid="scan-stage" data-state="ready" data-kind={loaded.scene.kind} data-live={live}>
      <Suspense fallback={<div className="splat__status">Loading the 3D view…</div>}>
        {loaded.scene.kind === 'mesh' ? (
          <MeshView {...view} frames={loaded.frames} pictures={loaded.pictures} stand={stand} trail={!live} imagined={{ moment: momentId, layer: loaded.imagined, onMade: readImagined }} />
        ) : (
          <SplatView {...view} stand={opensWithReplay ? stand : undefined} present={loaded.scene.trained} imagined={loaded.scene.imagined} imaginedSwitch={false} />
        )}
      </Suspense>
      <div className="scan-stage__bar">
        <span className="scan-stage__caption num" data-testid="scan-caption" title={backdrop ? BACKDROP_HINT : undefined}>
          Scan {clock(loaded.start)}–{clock(end)} · {loaded.scene.label}
          {during ? '' : ` · the timeline is at ${clock(tod)}, outside the scan`}
        </span>
        {live && <span className="splat__badge">Live · depth estimate</span>}
        {(loaded.scene.kind === 'mesh' || (live && opensWithReplay)) && loaded.cameras && (
          <StandButtons stand={stand} replay={opensWithReplay} following={following} onPick={(next) => { pickStand(next); setFollowing(true); }} />
        )}
        {!following && loaded.cameras && (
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
