import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Footprints, PersonStanding, X } from 'lucide-react';
import type { MomentSpeech, SceneMesh, SceneSplat } from '@daycube/api-client';
import { backendBridge } from '../../lib/backendBridge';
import { BACKDROP_HINT, meshSummary, pointsTab, splatSummary } from '../../lib/scanWording';
import { imaginedSplats } from '../../lib/splatImagined';
import { useBackdrop } from '../../lib/useBackdrop';
import { replayShown, useOpensWithReplay, useReplay } from '../../lib/useReplay';
import { useStand } from '../../lib/useStand';
import { DEFAULT_HISTORY_S } from '../../lib/lifetime';
import { MAX_FPS, historyLimitS } from '../../lib/trackPlayer';
import { useObjectTracks } from '../../lib/useObjectTracks';
import { usePainted } from '../../lib/usePainted';
import { useTrackIndex } from '../../lib/useTrackIndex';
import { useSplatJob } from '../../lib/useSplatJob';
import { useTrackJob } from '../../lib/useTrackJob';
import { useVideoClock } from '../../lib/useVideoClock';
import type { TrackProp } from '../live/TrackLayer';
import type { WalkProp } from '../live/WalkLayer';
import { Dialog } from '../ui';
import { CameraMap } from './CameraMap';
import { StandButtons } from './StandButtons';
import { SplatJobLine } from './SplatJobLine';
import { TrackJobLine } from './TrackJobLine';

/** A moment recorded on the phone and imported into the vault (a voice memo, a LiDAR scan): its
 * own media, transcript and camera path, not the sample reconstruction. */
interface RecordedMomentModalProps {
  date: string;
  momentId: string;
  placeName?: string;
  onClose: () => void;
}

type Loaded = NonNullable<Awaited<ReturnType<typeof backendBridge.moment>>>;

// three.js's splat renderer loads only when a scan is opened in 3D.
const SplatView = lazy(() => import('./SplatView'));
const MeshView = lazy(() => import('./MeshView'));

function clockS(s: number): string {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, '0')}`;
}

function localTime(iso: string): string {
  const match = /T(\d{2}):(\d{2})/.exec(iso);
  return match ? `${match[1]}:${match[2]}` : iso;
}

/** A person id as a name: ``person:ana-maria`` is Ana Maria, ``person:me`` is You. */
export function personName(id: string | null | undefined): string | null {
  if (!id) return null;
  if (id === 'person:me') return 'You';
  const words = id.replace(/^person:/, '').split(/[-_]+/).filter(Boolean);
  return words.map((w) => w.slice(0, 1).toUpperCase() + w.slice(1)).join(' ') || null;
}

/** A typed name as a person id (letters of any script, digits, hyphens), or null when empty. */
export function personId(name: string): string | null {
  const slug = name.normalize('NFC').trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}_-]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 80);
  if (!slug) return null;
  return slug === 'you' || slug === 'me' ? 'person:me' : `person:${slug}`;
}

/** The history slider's step, seconds: a frame of the track at its own rate (``MAX_FPS``), so each step brings in or takes out one. */
const HISTORY_STEP_S = 1 / MAX_FPS;

// emotion2vec+ labels worth a tag; neutral, other and unknown are not.
const FEELINGS = new Set(['angry', 'disgusted', 'fearful', 'happy', 'sad', 'surprised']);
// Sound events worth a tag on the lines they overlap (SenseVoice, 10 s windows).
const SOUNDS = new Set(['laughter', 'applause', 'crying']);

/** How a turn sounded, as short tags: its emotion when the model is sure enough, and laughter or
 * the like heard while it was said. */
function soundTags(speech: MomentSpeech, index: number, start: number, end: number): string[] {
  const out: string[] = [];
  const turn = speech.turns?.find((x) => x.segment === index);
  const feeling = turn?.emotion;
  if (feeling && FEELINGS.has(feeling.label) && (feeling.scores[feeling.label] ?? 0) >= 0.5) out.push(feeling.label);
  for (const e of speech.events ?? []) {
    if (e.end <= start || e.start >= end) continue;
    for (const kind of e.events) if (SOUNDS.has(kind) && !out.includes(kind)) out.push(kind);
  }
  return out;
}

interface Speaker {
  label: string;
  shown: string;
  person: string | null;
  how: 'confirmed' | 'same voice' | 'you' | null;
}

const HOW: Record<string, string> = {
  confirmed: 'Named by you',
  'same voice': 'The same voice as one you named in another recording',
  you: 'You: the voice in the most of your recordings',
};
const HOW_SHORT: Record<string, string> = { 'same voice': 'same voice', you: 'by voice' };

/** The recording's speakers as chips; a chip opens a field to name them. The name goes with their
 * voice, to every recording where it speaks. */
const SpeakerChips: React.FC<{ speakers: Speaker[]; onName: (label: string, person: string) => Promise<void> }> = ({ speakers, onName }) => {
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = async (label: string) => {
    const person = personId(draft);
    if (!person) {
      setError('Type a name.');
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await onName(label, person);
      setEditing(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The name was not saved.');
    } finally {
      setSaving(false);
    }
  };
  return (
    <div className="speaker-pick" role="group" aria-label="Speakers">
      {speakers.map((s) =>
        editing === s.label ? (
          <form
            key={s.label}
            className="row"
            style={{ gap: 6 }}
            onSubmit={(e) => {
              e.preventDefault();
              void save(s.label);
            }}
          >
            <input
              className="input"
              style={{ height: 24, width: 140 }}
              aria-label={`Name of ${s.shown}`}
              value={draft}
              autoFocus
              disabled={saving}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.stopPropagation();
                  setEditing(null);
                }
              }}
            />
            <button type="submit" className="btn btn--secondary btn--sm" disabled={saving}>
              {saving ? 'Saving…' : 'Save'}
            </button>
            <button type="button" className="btn btn--ghost btn--sm" onClick={() => setEditing(null)}>
              Cancel
            </button>
          </form>
        ) : (
          <button
            key={s.label}
            type="button"
            className="chip"
            title={`${s.how ? HOW[s.how] : 'Not named yet'}. Click to name.`}
            onClick={() => {
              setEditing(s.label);
              setDraft(s.person && s.person !== 'person:me' ? s.shown : s.person === 'person:me' ? 'You' : '');
              setError(null);
            }}
          >
            {s.shown}
            {s.how && HOW_SHORT[s.how] ? <span className="faint"> · {HOW_SHORT[s.how]}</span> : null}
          </button>
        )
      )}
      {error ? (
        <span role="alert" style={{ color: 'var(--danger)' }}>
          {error}
        </span>
      ) : null}
    </div>
  );
};

export const RecordedMomentModal: React.FC<RecordedMomentModalProps> = ({ date, momentId, placeName, onClose }) => {
  const [moment, setMoment] = useState<Loaded | null | 'loading'>('loading');
  const [t, setT] = useState(0);
  const [view, setView] = useState<'video' | '3d' | null>(null); // null: 3D when there is a scene
  const [following, setFollowing] = useState(true);
  const [source, setSource] = useState<'trained' | 'lidar' | 'mesh' | null>(null);
  const mediaRef = useRef<HTMLMediaElement | null>(null);
  const activeRowRef = useRef<HTMLButtonElement>(null);
  // The track (docs/live.md): the inset video is its clock, and the person chooses Live or Memory and how much past Live shows.
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const attachVideo = useCallback((el: HTMLVideoElement | null) => {
    mediaRef.current = el;
    setVideoEl(el);
  }, []);
  const videoClock = useVideoClock(videoEl);
  const [layer, setLayer] = useState<'live' | 'memory'>('live'); // Live is the default for a moment that has a track
  const [chosenHistory, setChosenHistory] = useState<number | null>(null); // null: DEFAULT_HISTORY_S, none
  const trackUrl = moment && moment !== 'loading' ? moment.track?.frames ?? null : null;
  const trackIndex = useTrackIndex(trackUrl);
  const listed = moment && moment !== 'loading' ? moment.scene : null;
  const replay = useReplay(date, momentId, listed, trackIndex);
  const photos = replayShown.use()[0] === 'on';
  const opensWithReplay = useOpensWithReplay(listed);
  // Where the view's camera stands: Live, with a track, follows from behind, or with a replay from the phone's path, unless another stand was picked; the scan alone from the phone.
  const [stand, pickStand] = useStand(momentId, layer === 'live' && !!trackIndex && !!trackUrl, opensWithReplay);
  // What the track found in the video (docs/live.md "Things as objects"), drawn as figures in Live: on whenever the track has any, until the person turns them off.
  const objectTracks = useObjectTracks(trackUrl, trackIndex);
  const [standsFigures, setStandsFigures] = useState(true);
  // Walking in the scan (docs/scan-replay.md, "Walk"): only where its photographs are drawn, in Live. Time goes on meanwhile, round and round, and is as it was when the walk is left.
  const [wantsWalk, setWalk] = useState(false);
  const walking = wantsWalk && replay !== null && layer === 'live' && view !== 'video';
  useEffect(() => {
    if (wantsWalk && !walking) setWalk(false); // Memory, the video or the switch of the photographs ended it
  }, [wantsWalk, walking]);
  // A walk is among the people as they were filmed: it begins without the figures, has its own switch of them, and leaves the stands' as it was.
  const [walksFigures, setWalksFigures] = useState(false);
  useEffect(() => {
    if (!walking) setWalksFigures(false);
  }, [walking]);
  const [figures, setFigures] = walking ? [walksFigures, setWalksFigures] : [standsFigures, setStandsFigures];
  const [paused, setPaused] = useState(false);
  const painted = usePainted(date, momentId, walking);
  const leaveWalk = useCallback(() => {
    setWalk(false);
    setFollowing(true); // back to the stand
  }, []);
  useEffect(() => {
    if (!walking || !videoEl) return;
    const { paused: was, loop } = videoEl;
    const say = () => setPaused(videoEl.paused);
    videoEl.loop = true;
    videoEl.addEventListener('play', say);
    videoEl.addEventListener('pause', say);
    videoEl.play().catch(say); // a browser that wants a press first: the walk goes on in a moment that stands still
    say();
    return () => {
      videoEl.removeEventListener('play', say);
      videoEl.removeEventListener('pause', say);
      videoEl.loop = loop;
      if (was) videoEl.pause();
    };
  }, [walking, videoEl]);

  useEffect(() => {
    let live = true;
    setMoment('loading');
    backendBridge.moment(date, momentId).then((m) => live && setMoment(m), () => live && setMoment(null));
    return () => {
      live = false;
    };
  }, [date, momentId]);

  const refresh = () => backendBridge.moment(date, momentId).then((m) => m && setMoment(m));
  // The Imagined layer is the one thing read again when a model finishes painting: the scan's own data keep
  // their identity, so the mesh view is not rebuilt for it.
  const readImagined = () =>
    backendBridge.moment(date, momentId).then((m) => m && setMoment((now) => (now && now !== 'loading' ? { ...now, imagined: m.imagined } : now)));
  // The track is the same: read again when its job ends well, so that the toggle, the history and Live come without reopening the
  // moment, and Live is the layer, as for a moment opened with a track; and with it its replay, which its job makes too.
  const readTrack = () =>
    backendBridge.moment(date, momentId).then((m) => {
      if (!m?.track) return;
      setMoment((now) => (now && now !== 'loading' ? { ...now, track: m.track, scene: { ...now.scene, replay: m.scene.replay } } : now));
      setLayer('live');
    });
  // The track job is followed, and the track offered, for a scan that can have one (``trackPossible``: a depth model's capture and its kept
  // video) and has none yet. A LiDAR scan, a recording, and an API that does not say, are asked nothing.
  const trackable = moment !== 'loading' && moment !== null && moment.trackPossible && moment.track === null;
  const trackJob = useTrackJob(trackable ? momentId : null, date, readTrack);
  // The splat's training job is followed the same way for a scan that is a depth model's world, trained or not (the API trains a splat that holds its people again on its own: docs/splat.md),
  // or that the API says can be trained: a LiDAR scan is asked nothing. When it ends well the scene's splat is read again, and the view the person is on is kept: ``which`` is held as the
  // chosen scene before the trained splat becomes the default one.
  const whichNow = useRef<'trained' | 'lidar' | 'mesh'>('mesh');
  const readSplat = () =>
    backendBridge.moment(date, momentId).then((m) => {
      if (!m) return;
      setSource((chosen) => chosen ?? whichNow.current);
      setMoment((now) => (now && now !== 'loading' ? { ...now, scene: { ...now.scene, splat: m.scene.splat }, splatPossible: m.splatPossible } : now));
    });
  const splatable =
    moment !== 'loading' && moment !== null && (moment.splatPossible || (moment.scene.splat as SceneSplat | undefined)?.depth_by === 'model');
  const splatJob = useSplatJob(splatable ? momentId : null, date, readSplat);
  const backdrop = useBackdrop(date, momentId, moment && moment !== 'loading' ? moment.scene : null);
  const segments = moment && moment !== 'loading' ? moment.transcript.segments : [];
  const active = segments.findIndex((s) => t >= s.start && t <= s.end);
  useEffect(() => {
    activeRowRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [active]);

  if (moment === 'loading' || moment === null) {
    return (
      <Dialog onClose={onClose} title="Moment" className="viewer">
        <div className="dialog__head">
          <h2 className="dialog__title">Moment</h2>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
            <X size={18} />
          </button>
        </div>
        <p className="faint" style={{ padding: 16 }}>
          {moment === 'loading' ? 'Opening the moment…' : 'This moment is in your vault. Connect the vault to open it.'}
        </p>
      </Dialog>
    );
  }

  const { meta, scene, camera } = moment;
  const file = (name: unknown) => (typeof name === 'string' ? backendBridge.assetUrl(date, `moments/${meta.id}/${name}`) : null);
  const audio = file(scene.audio);
  // The whole video the track counts its seconds in, when the moment kept it. Otherwise the import's upright, smaller copy when
  // there is one, the original otherwise: for a dropped scan both are its keyframes alone, whose time is not the track's.
  const video = moment.track?.video ?? file(scene.preview ?? scene.video);
  const keyframes = Array.isArray(scene.keyframes) ? (scene.keyframes as { file: string; t: number }[]) : [];
  const seek = (s: number) => {
    setT(s);
    if (mediaRef.current) mediaRef.current.currentTime = s;
  };
  const onTime = (e: React.SyntheticEvent<HTMLMediaElement>) => setT(e.currentTarget.currentTime);
  // The 3D camera reads the video's time every frame: timeupdate comes about 4 times a second.
  const readVideo = () => mediaRef.current?.currentTime ?? t;
  const reason = typeof scene.reason === 'string' ? scene.reason : null;
  const untranscribed = typeof scene.transcript === 'string' ? scene.transcript : null;
  // A phone held upright records sideways: the import turns the preview and keyframes upright.
  const turn = typeof scene.rotate_deg === 'number' ? scene.rotate_deg : 0;
  const sideways = turn === 90 || turn === 270;
  const fit = (scene.georeferenced ?? null) as { rmse_m: number } | null;
  const isScan = scene.kind === 'camera-path';
  const splat = isScan && scene.splat && typeof scene.splat === 'object' ? (scene.splat as SceneSplat) : null;
  const mesh = isScan && scene.mesh && typeof scene.mesh === 'object' ? (scene.mesh as SceneMesh) : null;
  const showing3d = (splat !== null || mesh !== null) && (view ?? '3d') === '3d';
  const which = source ?? (splat?.trained ? 'trained' : splat ? 'lidar' : 'mesh');
  whichNow.current = which;
  const splatUrl = splat && which !== 'mesh' ? file(which === 'trained' && splat.trained ? splat.trained : splat.lidar) : null;
  const meshUrl = mesh && which === 'mesh' ? file(mesh.file) : null;
  // The trained splat's imagined part (docs/imagined.md), in its Splat view with the place.
  const imaginedPart = which === 'trained' && splat?.trained ? imaginedSplats(splat, (name) => file(name) ?? '') : null;
  // The ground as the cameras' pixels, when the scan made one (``mesh.ground.texture``): drawn under the splats or the mesh, with either.
  const groundTexture = mesh?.ground?.texture;
  // (``GroundLayer`` depends on the fields, not on this object, so that a new one at each render does not redraw it.)
  const ground = groundTexture ? { ...groundTexture, colour: file(groundTexture.colour) ?? '', alpha: file(groundTexture.alpha) ?? '' } : null;
  // Who spoke (services/speech): each speaker label with its name, given here or by the same voice
  // elsewhere; S1 speaks most.
  const speech = moment.speech;
  const names = moment.transcript.speaker_map ?? {};
  const labels = speech?.speakers?.length
    ? speech.speakers.map((x) => x.label)
    : [...new Set(segments.map((x) => x.speaker).filter((x): x is string => !!x))];
  const speakers: Speaker[] = labels.map((label, k) => {
    const person = names[label] ?? speech?.voices?.[label]?.person ?? null;
    return { label, person, shown: personName(person) ?? `Speaker ${k + 1}`, how: person ? speech?.voices?.[label]?.how ?? 'confirmed' : null };
  });
  const speakerOf = new Map(speakers.map((x) => [x.label, x]));
  const nameSpeaker = async (label: string, person: string) => {
    await backendBridge.confirmSpeaker(date, meta.id, label, person);
    await refresh();
  };
  const scenes = [
    ...(splat?.trained ? [['trained', 'Splat'] as const] : []),
    ...(splat ? [['lidar', pointsTab(splat)] as const] : []),
    ...(mesh ? [['mesh', 'Mesh'] as const] : []),
  ];
  // The track, drawn with the scan at the video's time while Live. Its past is none until the person asks for some, up to what the track offers
  // (and memory holds): at the video's time the replay draws that time alone (``DEFAULT_HISTORY_S``).
  const live = layer === 'live';
  const maxHistory = trackIndex ? historyLimitS(trackIndex.fps, trackIndex.history_s) : 0;
  const history = Math.min(chosenHistory ?? DEFAULT_HISTORY_S, maxHistory);
  const track: TrackProp | undefined =
    trackIndex && trackUrl
      ? { index: trackIndex, base: trackUrl, live, historyS: history, clock: videoClock, objects: figures ? objectTracks : null, followed: objectTracks }
      : undefined;

  const walkable = live && replay !== null && !!track && mesh !== null && !!moment.splatCameras;
  const walk: WalkProp | null =
    walking && walkable
      ? {
          mesh: file(mesh.file) ?? '', ground: mesh.ground?.height ?? null, painted, paused, onLeave: leaveWalk,
          onPause: () => void (videoEl?.paused ? videoEl.play().catch(() => undefined) : videoEl?.pause()),
        }
      : null;

  return (
    <Dialog onClose={onClose} title={meta.title ?? 'Moment'} className="viewer">
      <div className="dialog__head">
        <div>
          <h2 className="dialog__title">{meta.title ?? 'Moment'}</h2>
          <div className="dialog__sub num">
            {placeName ? `${placeName}, ` : ''}
            {localTime(meta.t0)}, {Math.floor(meta.duration_s / 60) ? `${Math.floor(meta.duration_s / 60)} min ` : ''}
            {Math.round(meta.duration_s % 60)} s
          </div>
        </div>
        <div className="row">
          {(splat || mesh) && (
            <div className="seg seg--sm" role="group" aria-label="Show">
              <button type="button" className="seg__item" aria-pressed={!showing3d} onClick={() => setView('video')}>
                Video
              </button>
              <button type="button" className="seg__item" aria-pressed={showing3d} title={backdrop ? BACKDROP_HINT : undefined} onClick={() => setView('3d')}>
                3D
              </button>
            </div>
          )}
          <span className="tag tag--live" title="Recorded on your phone and imported into the vault.">
            Recorded
          </span>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
            <X size={18} />
          </button>
        </div>
      </div>

      <div className="viewer__body">
        <div className="viewer__main" style={{ display: 'flex', flexDirection: 'column', alignItems: 'stretch', justifyContent: 'center', position: 'relative' }}>
          {showing3d && (splatUrl || meshUrl) ? (
            <Suspense fallback={<div className="splat__status">Loading the 3D view…</div>}>
              {meshUrl ? (
                <MeshView
                  url={meshUrl}
                  cameras={moment.splatCameras}
                  bounds={mesh!.bounds}
                  frames={moment.meshFrames}
                  pictures={backendBridge.assetUrl(date, `moments/${meta.id}/mesh/frames/`)}
                  t={t}
                  clock={readVideo}
                  following={following && !walk}
                  stand={walk ? 'phone' : stand}
                  walk={walk}
                  imagined={{ moment: meta.id, layer: moment.imagined, onMade: readImagined }}
                  track={track}
                  ground={ground}
                  backdrop={backdrop}
                  replay={replay}
                  onLookAround={() => setFollowing(false)}
                  label={`The scan's surfaces: ${meshSummary(mesh!)}`}
                />
              ) : (
                <SplatView
                  url={splatUrl!}
                  cameras={moment.splatCameras}
                  bounds={splat!.bounds}
                  t={t}
                  clock={readVideo}
                  following={following && !walk}
                  stand={walk ? 'phone' : opensWithReplay ? stand : undefined}
                  walk={walk}
                  track={track}
                  ground={ground}
                  backdrop={backdrop}
                  replay={replay}
                  present={which === 'trained'}
                  imagined={imaginedPart}
                  onLookAround={() => setFollowing(false)}
                  label={`The scan in 3D: ${splat ? splatSummary(splat) : ''}`}
                />
              )}
              <div className={`splat__controls${walkable ? ' splat__controls--walk' : ''}${walk ? ' splat__controls--walking' : ''}`}>
                {!track && trackable && <TrackJobLine track={trackJob} />}
                {splatable && <SplatJobLine splat={splatJob} possible={moment.splatPossible} />}
                {track && (
                  <>
                    <div className="seg seg--sm" role="group" aria-label="Layer">
                      <button type="button" className="seg__item" aria-pressed={live} title="The video's moment, as it was then" onClick={() => setLayer('live')}>
                        Live
                      </button>
                      <button type="button" className="seg__item" aria-pressed={!live} title="The scan as a whole" onClick={() => setLayer('memory')}>
                        Memory
                      </button>
                    </div>
                    {live && (
                      <>
                        <label className="splat__history num" title="Seconds before the video's moment that Live shows">
                          History
                          <input
                            type="range"
                            min={0}
                            max={maxHistory}
                            step={HISTORY_STEP_S}
                            value={history}
                            onChange={(e) => setChosenHistory(Number(e.currentTarget.value))}
                          />
                          {history.toFixed(1)} s
                        </label>
                        {objectTracks && (
                          <div className="seg seg--sm">
                            <button type="button" className="seg__item" aria-pressed={figures} title="Figures stand in for the people and things found in the video; off shows their own pixels" onClick={() => setFigures((was) => !was)}>
                              Figures
                            </button>
                          </div>
                        )}
                        {(replay || !photos) && (
                          <div className="seg seg--sm">
                            <button type="button" className="seg__item" aria-pressed={photos} title="The video's own photographs, where the view stands near the phone; off shows Live without them" onClick={() => replayShown.set(photos ? 'off' : 'on')}>
                              Photos
                            </button>
                          </div>
                        )}
                        <span className="splat__badge">Live · depth estimate</span>
                        {objectTracks && figures && <span className="splat__badge" data-testid="figures-badge">Figures mark people and things found in the video</span>}
                      </>
                    )}
                  </>
                )}
                {!following && !walk && moment.splatCameras && (
                  <button type="button" className="btn btn--secondary btn--sm" onClick={() => setFollowing(true)}>
                    <Footprints size={14} aria-hidden /> Follow the walk
                  </button>
                )}
                {(meshUrl || (track && live && opensWithReplay)) && moment.splatCameras && (
                  <StandButtons stand={stand} replay={opensWithReplay} following={following && !walk} onPick={(picked) => { setWalk(false); pickStand(picked); setFollowing(true); }} />
                )}
                {walkable && (
                  <div className="seg seg--sm">
                    <button type="button" className="seg__item" aria-pressed={walk !== null} title="Walk around in the scan, at a person's height" onClick={() => (walk ? leaveWalk() : setWalk(true))}>
                      <PersonStanding size={14} aria-hidden /> Walk
                    </button>
                  </div>
                )}
                {scenes.length > 1 && (
                  <div className="seg seg--sm" role="group" aria-label="Scene">
                    {scenes.map(([key, name]) => (
                      <button key={key} type="button" className="seg__item" aria-pressed={which === key} onClick={() => setSource(key)}>
                        {name}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </Suspense>
          ) : null}
          {video ? (
            <video
              className={showing3d ? 'splat__pip' : undefined}
              ref={attachVideo}
              src={video}
              poster={keyframes[0] ? file(keyframes[0].file) ?? undefined : undefined}
              controls
              preload="metadata"
              onTimeUpdate={onTime}
              style={showing3d ? undefined : { width: '100%', flex: '1 1 0', minHeight: 0, objectFit: 'contain', background: '#000' }}
            />
          ) : null}
          {audio ? (
            <div style={{ padding: 24 }}>
              <audio
                ref={(el) => {
                  mediaRef.current = el;
                }}
                src={audio}
                controls
                preload="metadata"
                onTimeUpdate={onTime}
                style={{ width: '100%' }}
              />
            </div>
          ) : null}
          {keyframes.length ? (
            <div className="row" style={{ gap: 6, padding: '10px 12px', overflowX: 'auto', flexWrap: 'nowrap', flexShrink: 0 }} role="list" aria-label="Keyframes">
              {keyframes.map((k) => (
                <button
                  key={k.file}
                  type="button"
                  role="listitem"
                  className="btn btn--ghost"
                  style={{ padding: 0, height: 'auto', outline: Math.abs(k.t - t) < 4 ? '2px solid var(--fg-2)' : undefined }}
                  onClick={() => seek(k.t)}
                  aria-label={`Frame at ${clockS(k.t)}`}
                >
                  <img
                    src={file(k.file) ?? undefined}
                    alt=""
                    width={sideways ? 54 : 96}
                    height={72}
                    style={{ objectFit: 'cover', display: 'block' }}
                  />
                </button>
              ))}
            </div>
          ) : null}
          {reason ? (
            <p className="faint" style={{ padding: '0 12px 12px', fontSize: 12 }}>
              {reason}
            </p>
          ) : null}
        </div>

        <div className="viewer__side">
          {isScan ? (
            <div className="section" style={{ paddingBottom: 12 }}>
              <h3 className="section__title" style={{ margin: 0 }}>
                Capture
              </h3>
              <dl className="faint num" style={{ fontSize: 13, margin: '8px 0 0', display: 'grid', gridTemplateColumns: 'auto 1fr', gap: '4px 12px' }}>
                <dt>Frames</dt>
                <dd style={{ margin: 0 }}>{String(scene.frames ?? '')}</dd>
                <dt>On the map</dt>
                <dd style={{ margin: 0 }}>{fit ? `to ${fit.rmse_m} m, fitted to the GPS track` : 'not placed (no GPS then)'}</dd>
                <dt>3D scene</dt>
                <dd style={{ margin: 0 }} data-testid="splat-summary">
                  {splat ? splatSummary(splat) : reason ? 'needs the depth folder' : 'not made yet (daycube splat)'}
                </dd>
                {mesh ? (
                  <>
                    <dt>Surfaces</dt>
                    <dd style={{ margin: 0 }} data-testid="mesh-summary">
                      {meshSummary(mesh)}
                    </dd>
                  </>
                ) : null}
              </dl>
              {camera ? (
                <div style={{ marginTop: 12 }}>
                  <CameraMap camera={camera} t={t} />
                </div>
              ) : null}
            </div>
          ) : null}
          <div className="section" style={{ paddingBottom: 12 }}>
            <h3 className="section__title" style={{ margin: 0 }}>
              Transcript
            </h3>
            {speakers.length ? (
              <SpeakerChips speakers={speakers} onName={nameSpeaker} />
            ) : segments.length ? (
              <div className="faint" style={{ fontSize: 12, marginTop: 4 }}>
                Speakers are told apart once the speech worker has run on this recording.
              </div>
            ) : null}
          </div>
          <div className="scroll" style={{ flex: 1, minHeight: 0 }}>
            {segments.length === 0 ? (
              <p className="faint" style={{ padding: '0 16px', fontSize: 13 }}>
                {untranscribed ?? (isScan ? 'The capture has no sound.' : 'Nothing was said, or there is no sound.')}
              </p>
            ) : (
              segments.map((seg, i) => {
                const said =
                  seg.words.length && i === active
                    ? seg.words.map((w, wi) => (
                        <span key={wi} className={t >= w.start && t <= w.end + 0.3 ? 'word--active' : undefined}>
                          {w.word}{' '}
                        </span>
                      ))
                    : seg.text;
                const who = seg.speaker ? speakerOf.get(seg.speaker) : undefined;
                if (!who) {
                  return (
                    <button
                      key={`${seg.start}-${i}`}
                      ref={i === active ? activeRowRef : undefined}
                      type="button"
                      className="seg-row"
                      style={{ gridTemplateColumns: '40px 1fr' }}
                      aria-current={i === active}
                      onClick={() => seek(seg.start)}
                    >
                      <span className="faint num" style={{ fontSize: 12, paddingTop: 2 }}>
                        {clockS(seg.start)}
                      </span>
                      <span className="quote__text">{said}</span>
                    </button>
                  );
                }
                const tags = speech ? soundTags(speech, i, seg.start, seg.end) : [];
                return (
                  <button
                    key={`${seg.start}-${i}`}
                    ref={i === active ? activeRowRef : undefined}
                    type="button"
                    className="seg-row"
                    aria-current={i === active}
                    onClick={() => seek(seg.start)}
                  >
                    <span className={`avatar${who.person === 'person:me' ? ' avatar--you' : ''}`} aria-hidden>
                      {who.shown.slice(0, 1).toUpperCase()}
                    </span>
                    <span>
                      <span className="quote__head">
                        <span className="quote__who">{who.shown}</span>
                        <span className="faint num">{clockS(seg.start)}</span>
                        {tags.map((tag) => (
                          <span key={tag} className="tag" data-testid="sound-tag">
                            {tag}
                          </span>
                        ))}
                      </span>
                      <span className="quote__text" style={{ display: 'block' }}>
                        {said}
                      </span>
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </div>
      </div>
    </Dialog>
  );
};
