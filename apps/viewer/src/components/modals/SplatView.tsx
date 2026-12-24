import React, { useEffect, useRef, useState } from 'react';
import type { SplatCameras, TrackIndex } from '@daycube/api-client';
import { SceneResources } from '../../lib/sceneResources';
import { createCameraPose, poseAt, type CameraPose } from '../../lib/cameraPose';
import { LIVE_STAND, trackHeadings, trackPoseAt } from '../../lib/trackPlayer';
import { FIRST_HEADING, type Bounds, type Heading, type Stand, onPhone, smoothedHeading, smoothedPose, standLens, standView } from '../../lib/meshStand';
import { BackdropLayer } from '../live/BackdropLayer';
import { GroundLayer, type GroundProp } from '../live/GroundLayer';
import { ObjectLayer } from '../live/ObjectLayer';
import { type PresentHost, PresentLayer } from '../live/PresentLayer';
import { ReplayLayer, type ReplayProp } from '../live/ReplayLayer';
import { Receivers, ShadowRig } from '../live/shadowRig';
import { TrackLayer, type TrackHost, type TrackProp } from '../live/TrackLayer';
import { WalkLayer, type WalkProp } from '../live/WalkLayer';
import type { BackdropProp } from '../../lib/backdrop';
import { showImagined, useImaginedShown } from '../../lib/imaginedSetting';
import { imaginedBadge } from '../../lib/scanWording';
import type { ImaginedSplats } from '../../lib/splatImagined';
import { ImaginedSwitch } from './ImaginedBar';
export { poseAt } from '../../lib/cameraPose';
import {
  type Budget,
  type GpuInfo,
  GpuTimer,
  MAX_SPLATS,
  budgetLabel,
  classifyGpu,
  median,
  nextBudget,
  rendererName,
  startBudget,
} from '../../lib/splatBudget';

/**
 * A scan in 3D: Gaussian splats (the trained scene, or the LiDAR's points as dots) rendered with
 * Spark (World Labs, MIT) on three.js. Following, the camera walks where the phone walked, at the
 * video's time, upright and level whatever way the phone was held; dragging looks around freely
 * from there. The renderer loads only when a scan's 3D view opens.
 *
 * Smooth with millions of splats (a 3 M-splat trail lagged in GaussianSplats3D, which sorted every
 * splat on the CPU each frame, 2026-10-25):
 * - level of detail: Spark builds a splat tree in a worker as the scene loads and draws part of
 *   it, the nearest finest: at most ``LOD_SPLATS``, fewer on a slower GPU, held to a frame time
 *   (``lib/splatBudget.ts``);
 * - centres in float32 (``extSplats``): float16 centres are 6-12 cm apart 100 m from the origin;
 * - no MSAA, and at most 1.25 device pixels per CSS pixel (fewer on a slower GPU): splats are
 *   drawn by fill rate;
 * - the camera reads the time every frame (``clock``), not at the 10 Hz of the app's playback
 *   ticks or the 4 Hz of a video's timeupdate;
 * - frames are drawn only while something changes (``DRAW_TAIL_MS`` after the camera, the time,
 *   the size or the scene's sort and detail last did), so a still view costs nothing.
 *
 * A trained splat whose training used painted views has an imagined part (``imagined``, docs/imagined.md): what no real frame saw, a second
 * mesh in the place's own Spark pass, with its badge, while the person has it switched on (``lib/imaginedSetting.ts``: off until they do); the
 * scan's dialog has the switch.
 */

/** How long frames keep being drawn after the last change: Spark sorts and fetches detail in its
 * workers, and the frames after a move show their results. */
export const DRAW_TAIL_MS = 600;

/** Splats drawn per frame at most. Spark's desktop default is 2.5 M. */
export const LOD_SPLATS = MAX_SPLATS;
/** How often the budget follows the measured frame time. */
const BUDGET_EVERY_MS = 500;
/** A main-thread block this long right after a drawn frame is the GPU falling behind. */
const STALL_MS = 100;
/** Scenes smaller than this are drawn whole, with no splat tree (it is built for large scenes,
 * and Spark 2.3's builder fails on some tiny ones). */
export const LOD_ABOVE = 500_000;

/** The longest the view waits for its Spark renderers to be idle before it frees them, ms. A Spark renderer sorts in a worker and reads the
 *  splats back from the GPU first, and refines its splat tree in another worker; freed with such a call in flight it rejects the call where
 *  nothing catches it ("Worker terminate", "No target": page errors on switching Splat to Mesh, before request 78 too). A sort or a step of the
 *  splat tree runs while the view draws a frame, so it ends well within this; and a worker that never answers still lets the GPU's memory go soon. */
export const SPARK_IDLE_MS = 3000;
const SPARK_IDLE_POLL_MS = 50;

/** What of a Spark renderer says it has work in flight: its sort, and the calls waiting on its sort and splat tree workers. */
interface SparkWork {
  sorting: boolean;
  sortWorker?: { messages: object } | null;
  lodWorker?: { messages: object } | null;
}

const busy = (spark: SparkWork): boolean => spark.sorting || [spark.sortWorker, spark.lodWorker].some((worker) => !!worker && Object.keys(worker.messages).length > 0);

/** The splats a mesh holds: with a splat tree, Spark keeps them in the tree (the base set reads 0). */
function splatCount(mesh: import('@sparkjsdev/spark').SplatMesh): number {
  const source = mesh.extSplats ?? mesh.packedSplats;
  return Math.max(source?.numSplats ?? 0, source?.lodSplats?.numSplats ?? 0);
}

/** Calls ``then`` once none of ``sparks`` has work in flight, or after ``SPARK_IDLE_MS``. */
function whenIdle(sparks: readonly SparkWork[], then: () => void): void {
  const until = performance.now() + SPARK_IDLE_MS;
  const check = (): void => {
    if (sparks.some(busy) && performance.now() < until) window.setTimeout(check, SPARK_IDLE_POLL_MS);
    else then();
  };
  check();
}

interface SplatViewProps {
  url: string;
  cameras: SplatCameras | null;
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  /** Seconds into the capture (the video's time). */
  t: number;
  /** The capture's time now, in seconds, read every frame while following: smoother than ``t``,
   * which arrives with the app's ticks. */
  clock?: () => number;
  following: boolean;
  onLookAround: () => void;
  label: string;
  /** The moment's track, when the view is to draw it (``TrackLayer``): in Live, drawn at the video's time, and followed by the
   * camera in place of the keyframes' path. */
  track?: TrackProp;
  /** Where the camera stands in Live (``meshStand.ts``): the Live stand unless the scan has a replay and a person picked another. */
  stand?: Stand;
  /** The track's replay (``ReplayLayer``); none, and Live is the track alone. Over a trained splat it is drawn at the stands on the phone alone: there it gives what moves and what the splat leaves
   *  open, and the splat the still place but on the phone's path. */
  replay?: ReplayProp | null;
  /** The ground as the cameras' pixels (``GroundLayer``), when the scan has one; drawn in Memory and in Live. */
  ground?: GroundProp | null;
  /** Soft sky and ground behind everything (``BackdropLayer``), when the scan has them. */
  backdrop?: BackdropProp | null;
  /** The scene is the place's trained splat: Live draws the track's frame as splats (``PresentLayer``). Otherwise (the points of a depth model
   *  or a LiDAR), and where those splats cannot be built, as sheets (``TrackLayer``). Either is drawn over the place. */
  present?: boolean;
  /** The trained splat's imagined part (``imaginedSplats``), drawn with the place, sorted among its splats, under its badge; none for a scene
   *  without one, which draws as it did before there was one. */
  imagined?: ImaginedSplats | null;
  /** The view has the switch of the imagined part (the scan's dialog). The day's stage has none, and goes by the same choice. */
  imaginedSwitch?: boolean;
  /** A person walks in the scan (``WalkLayer``): the camera is theirs, and ``following`` is false. */
  walk?: WalkProp | null;
}

type Live = {
  pose: CameraPose;
  /** The heading the Live stand last took (``smoothedHeading``), kept for when no heading can be had. */
  heading: Heading;
  /** The three.js scene the track's layer is added to: drawn after the splats, over them (``scene`` below is the splat budget's). */
  threeScene: import('three').Scene;
  camera: import('three').PerspectiveCamera;
  /** The camera's vertical field, degrees, but where the stand has its own (``standLens``). */
  fov: number;
  controls: { target: import('three').Vector3; update: () => void; enabled: boolean };
  /** Keep drawing for a while: something changed. */
  touch: (ms?: number) => void;
  /** Frames drawn, for the end-to-end tests. */
  frames: number;
  /** What draws, the budget now, and each drawn frame's GPU milliseconds (timer query) or
   * interval, for `scripts/profile-splat.mjs`. */
  gpu?: GpuInfo;
  budget?: Budget;
  timed?: boolean;
  frameMs?: number[];
  /** Long tasks right after a drawn frame (ms), each of which cut the budget. */
  stalls?: number[];
  /** The scene as the budget last saw it. */
  scene?: { splats: number; lod: boolean };
  /** The place's scene (the Spark pass the trained splat is drawn in), and a mesh of a ``.splat`` file for it, with a splat tree or without. */
  place: import('three').Scene;
  splatMesh: (url: string, lod: boolean) => import('@sparkjsdev/spark').SplatMesh;
  /** The imagined part's mesh once it is in the place's scene. */
  imagined: import('@sparkjsdev/spark').SplatMesh | null;
};

/** The camera where the phone was at ``t``, looking where it looked, kept level: by the keyframes' path, or, given the
 * ``track``, at ``stand`` of the track's pose at ``t`` (the mesh view's stands; the Live stand, "Behind", unless another is given). The orbit controls aim the camera at their target every frame, so the target moves with it. */
export function follow(v: Live, cameras: SplatCameras, t: number, track: TrackIndex | null = null, bounds: Bounds | null = null, stand: Stand = LIVE_STAND): void {
  if (track) {
    const path = trackHeadings(track.frames);
    const pose = stand === 'phone' ? smoothedPose(path, t) : trackPoseAt(track.frames, t, v.pose);
    v.heading = smoothedHeading(path.times, path.forwards, t, v.heading);
    const view = standView(stand, pose.position, pose.forward, v.heading, bounds);
    v.camera.fov = standLens(stand, v.fov, track.frames[0]);
    v.camera.updateProjectionMatrix();
    v.camera.position.set(...view.position);
    v.controls.target.set(...view.target);
  } else {
    const pose = poseAt(cameras, t, v.pose);
    const [x, y, z] = pose.position;
    v.camera.position.set(x, y, z);
    v.controls.target.set(x + pose.forward[0] * 3, y + pose.forward[1] * 3, z + pose.forward[2] * 3);
  }
  v.controls.update();
  v.touch();
}

/** The corner's tooltip: which GPU draws, and how to give the browser the faster one. */
function gpuHint(gpu: GpuInfo): string {
  const drawn = `Drawn with ${gpu.name || 'an unknown GPU'}; fewer splats a frame keep it smooth.`;
  if (gpu.kind === 'discrete') return drawn;
  return `${drawn} On a laptop with an NVIDIA GPU, set this browser to High performance: Windows Settings › System › Display › Graphics.`;
}

const SplatView: React.FC<SplatViewProps> = ({ url, cameras, bounds, t, clock, following, onLookAround, label, track, stand = LIVE_STAND, replay, ground, backdrop, present = false, imagined = null, imaginedSwitch = true, walk = null }) => {
  const root = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const { on, wanted } = useImaginedShown();
  const [imaginedIn, setImaginedIn] = useState(false); // its mesh is in the place's scene
  const [progress, setProgress] = useState(0);
  const [quality, setQuality] = useState<{ gpu: GpuInfo; budget: Budget } | null>(null);
  const [host, setHost] = useState<TrackHost | null>(null);
  const covers = useRef(false);
  const [painted, setPainted] = useState(false); // painted views are drawn, for somebody who walks
  const [presentHost, setPresentHost] = useState<PresentHost | null>(null);
  // The present's splats could not be built for this scene: Live falls back to the sheets until another scene is opened.
  const [sheetsOnly, setSheetsOnly] = useState(false);
  const followRef = useRef(following);
  followRef.current = following;
  const clockRef = useRef(clock);
  clockRef.current = clock;
  const presentRef = useRef(present);
  presentRef.current = present;
  // The camera follows the track's frames in Live, and the keyframes' path otherwise.
  const trackRef = useRef<TrackIndex | null>(null);
  trackRef.current = track?.live ? track.index : null;
  const standRef = useRef(stand);
  standRef.current = stand;

  useEffect(() => {
    let alive = true;
    const resources = new SceneResources();
    setState('loading');
    setProgress(0);
    setQuality(null);
    setSheetsOnly(false);
    (async () => {
      const THREE = await import('three');
      const { OrbitControls } = await import('three/examples/jsm/controls/OrbitControls.js');
      const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
      const el = root.current;
      if (!alive || !el) return;
      // powerPreference picks the discrete GPU where the browser lets a page choose (macOS); on
      // Windows the browser's own GPU setting decides.
      const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: import.meta.env.DEV });
      // The canvas goes at once; the Spark renderers (``sparks``) and then the WebGL renderer are freed when the sparks are idle (``whenIdle``).
      const sparks: InstanceType<typeof SparkRenderer>[] = [];
      resources.own(() => {
        renderer.domElement.remove();
        whenIdle(sparks as unknown as SparkWork[], () => {
          for (const spark of sparks) spark.dispose();
          renderer.dispose();
          renderer.forceContextLoss(); // what the layers free after this, and what they do not, goes with it
        });
      });
      const gl = renderer.getContext();
      const gpu = classifyGpu(rendererName(gl));
      const first = startBudget(gpu.kind, LOD_SPLATS);
      const timer = GpuTimer.create(gl);
      resources.own(() => timer?.dispose());
      // Measured by timer query, a fast GPU may draw more than its kind started with.
      const ceiling = timer ? LOD_SPLATS : first.splats;
      let budget = first;
      // Set once: a change reallocates every render target (7.8 s of the main thread when the
      // budget changed it, 2026-10-26).
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, budget.pixels));
      renderer.setSize(el.clientWidth, el.clientHeight);
      ShadowRig.enable(renderer); // the sun's shadow map (``ObjectLayer``), drawn with the overlay pass
      el.appendChild(renderer.domElement);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color('#0b0c0e');
      // The present (the track's frame at the video's time: its sheets, or over a trained splat its splats, ``PresentLayer``) and the figures are
      // drawn in a pass of their own, over the place and the ground's picture: the memory layer's blurred walkers and its splats nearer than the
      // live frame's depth would otherwise hide the live frame, which is the picture to see, and from the Live stand, 8 m behind and above the
      // phone, the place between the viewer and the frame does. Measured on a real 23.5 s walk (22 in-between track frames against the nearest
      // keyframe): the live depth differs from the memory's by a median 6.8 % (the depth model's own error), with a signed bias of +1.6 %, but
      // 10 % of the frames are 30 % or more off: with depth testing the memory's splats hid the sheet over its whole footprint.
      const overlay = new THREE.Scene();
      renderer.autoClear = false; // the scene's background clears the first pass; the second keeps its colours
      let loading = true; // drawn every frame until the scene is in
      let drawUntil = 0;
      const touch = (ms = DRAW_TAIL_MS) => {
        drawUntil = Math.max(drawUntil, performance.now() + ms);
      };
      const spark = new SparkRenderer({ renderer, lodSplatCount: budget.splats, onDirty: () => touch() });
      sparks.push(spark);
      scene.add(spark);
      // Over a trained splat the present's splats have a Spark renderer of their own in the overlay: it sorts them apart from the place's, and
      // the place's budget and splat tree stay the place's alone.
      if (presentRef.current) {
        const presentSpark = new SparkRenderer({ renderer, enableLod: false, onDirty: () => touch() });
        sparks.push(presentSpark);
        overlay.add(presentSpark);
      }
      setQuality({ gpu, budget });
      // The phone saw its long side upright: a field of view like the video's.
      const camera = new THREE.PerspectiveCamera(cameras ? Math.min(80, cameras.fov_long_deg) : 60, el.clientWidth / Math.max(1, el.clientHeight), 0.05, 3000);
      camera.up.set(0, 1, 0);
      const controls = new OrbitControls(camera, renderer.domElement);
      resources.own(() => controls.dispose());
      controls.enableDamping = false;
      const start = cameras ? poseAt(cameras, 0) : null;
      const centre = bounds ? bounds.min.map((v, k) => (v + bounds.max[k]) / 2) : [0, 0, 0];
      const from = start ? start.position : [centre[0], centre[1] + 20, centre[2] + 20];
      const at = start ? start.position.map((v, k) => v + start.forward[k] * 4) : centre;
      camera.position.set(from[0], from[1], from[2]);
      controls.target.set(at[0], at[1], at[2]);
      controls.update();
      controls.addEventListener('change', () => touch());
      const splatMesh = (from: string, lod: boolean, onProgress?: (e: ProgressEvent) => void) =>
        new SplatMesh({ url: from, fileType: SplatFileType.SPLAT, lod, lodAbove: LOD_ABOVE, extSplats: true, onProgress });
      const v: Live = {
        camera, fov: camera.fov, controls, touch, threeScene: overlay, frames: 0, pose: createCameraPose(), heading: FIRST_HEADING, gpu, budget, timed: Boolean(timer), frameMs: [], stalls: [],
        place: scene, splatMesh, imagined: null,
      };
      live.current = v;
      setHost({ scene: overlay, touch, camera, receivers: new Receivers(), memory: scene, maxTexture: renderer.capabilities.maxTextureSize, element: el, controls });
      // A new budget shows in the next frame drawn anyway; it does not draw one itself, so the
      // view still rests when still.
      const apply = (next: Budget) => {
        budget = next;
        v.budget = next;
        spark.lodSplatCount = next.splats;
        if (alive) setQuality({ gpu, budget: next });
      };
      if (import.meta.env.DEV) {
        // For the end-to-end tests: the view's own state, and the imagined splats drawn now (0 while switched off or not in).
        Object.defineProperty(v, 'imaginedDrawn', { get: () => (v.imagined?.visible ? splatCount(v.imagined) : 0), configurable: true });
        (window as unknown as { __splat?: unknown }).__splat = v;
      }
      const load = (lod: boolean) => {
        const mesh = splatMesh(url, lod, (e: ProgressEvent) => alive && e.lengthComputable && setProgress(Math.round((100 * e.loaded) / e.total)));
        const release = resources.own(() => { scene.remove(mesh); mesh.dispose(); });
        return { mesh, release };
      };
      let loaded = load(true);
      let splats = loaded.mesh;
      scene.add(splats);
      let lastT = Number.NaN;
      let lastTrack: TrackIndex | null = null;
      let lastStand: Stand | null = null;
      // Each drawn frame's GPU time (timer query), else the interval since the frame before when
      // that one was drawn too. Every half second their median proposes a budget; it is taken when
      // the next half second proposes the same direction (each change has Spark choose and upload
      // its splats again: 8 MB of indices at 2 M splats).
      let samples: number[] = [];
      let lastDrawn = Number.NaN;
      let lastFrameAt = Number.NEGATIVE_INFINITY;
      let budgetAt = performance.now();
      let proposed = 0;
      // Without a timer, a GPU far behind shows as the page blocked in WebGL calls for seconds at
      // a time, so that few frames are drawn back to back at all (software rendering here: one
      // frame every 15 s, each blocking 15 s): a long task within a second of a drawn frame cuts
      // the budget at once. With a timer, the timer decides: a long task can also be Spark
      // uploading its splats, which the GPU's frame time does not show.
      let stalled = 0;
      const stalls =
        !timer && typeof PerformanceObserver !== 'undefined' && PerformanceObserver.supportedEntryTypes?.includes('longtask')
          ? new PerformanceObserver((list) => {
              for (const entry of list.getEntries()) {
                if (loading || entry.duration < STALL_MS || entry.startTime - lastFrameAt > 1000) continue;
                stalled = Math.max(stalled, entry.duration);
                if (import.meta.env.DEV) v.stalls?.push(Math.round(entry.duration));
              }
            })
          : null;
      resources.own(() => stalls?.disconnect());
      stalls?.observe({ type: 'longtask' });
      resources.own(() => renderer.setAnimationLoop(null));
      renderer.setAnimationLoop((now: number) => {
        if (document.visibilityState !== 'visible') return;
        const read = clockRef.current;
        if (cameras && followRef.current && read) {
          const at = read();
          const source = trackRef.current;
          const wants = standRef.current;
          if (at !== lastT || source !== lastTrack || wants !== lastStand) {
            [lastT, lastTrack, lastStand] = [at, source, wants];
            follow(v, cameras, at, source, bounds, wants);
          }
        } else lastT = Number.NaN;
        if (!loading && now > drawUntil) {
          lastDrawn = Number.NaN;
          return;
        }
        timer?.begin();
        renderer.render(scene, camera);
        renderer.clearDepth();
        renderer.render(overlay, camera);
        timer?.end();
        v.frames++;
        lastFrameAt = performance.now();
        const measured = timer ? timer.poll() : Number.isNaN(lastDrawn) ? [] : [now - lastDrawn];
        lastDrawn = now;
        if (loading) return;
        samples.push(...measured);
        if (import.meta.env.DEV && v.frameMs && v.frameMs.length < 20_000) v.frameMs.push(...measured);
        // The pass's splats: the place's, and the imagined part's while it is shown.
        const parts = v.imagined?.visible ? [splats, v.imagined] : [splats];
        const sceneSplats = parts.reduce((sum, mesh) => sum + splatCount(mesh), 0);
        const measure = { timed: Boolean(timer), ceiling, sceneSplats, lod: parts.some((mesh) => Boolean((mesh.extSplats ?? mesh.packedSplats)?.lodSplats)) };
        v.scene = { splats: measure.sceneSplats, lod: measure.lod };
        if (stalled) {
          // As far over the frame time as the page was blocked: the most a step cuts (half).
          const next = nextBudget(budget, stalled, { ...measure, timed: true });
          stalled = 0;
          samples = [];
          budgetAt = now;
          if (next !== budget) apply(next);
          return;
        }
        if (now - budgetAt < BUDGET_EVERY_MS) return;
        budgetAt = now;
        if (samples.length < 3) return;
        const next = nextBudget(budget, median(samples), measure);
        samples = [];
        const direction = Math.sign(next.splats - budget.splats);
        if (direction && direction === proposed) {
          proposed = 0;
          apply(next);
        } else proposed = direction;
      });
      const resize = new ResizeObserver(() => {
        camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
        camera.updateProjectionMatrix();
        renderer.setSize(el.clientWidth, el.clientHeight);
        touch();
      });
      resources.own(() => resize.disconnect());
      resize.observe(el);
      try {
        await splats.initialized;
      } catch (error) {
        // Without the splat tree: drawn whole, slower on a large scene, but drawn.
        console.warn('The splat tree could not be built; drawing every splat:', error);
        loaded.release();
        if (!alive) return;
        loaded = load(false);
        splats = loaded.mesh;
        scene.add(splats);
        await splats.initialized;
      }
      loading = false;
      touch(2000); // the splat tree's first refinements
      if (alive) {
        setState('ready');
        setPresentHost({ scene: overlay, touch });
      }
    })().catch((error: unknown) => {
      console.warn('The splat scene did not load:', error);
      resources.dispose();
      live.current = null;
      if (alive) {
        setState('failed');
        setHost(null);
        setPresentHost(null);
      }
    });
    return () => {
      alive = false;
      live.current = null;
      resources.dispose();
      setHost(null);
      setPresentHost(null);
    };
  }, [url, cameras, bounds]);

  // The imagined part: loaded once the place is drawn, into the place's own pass (the same Spark renderer, sorted among the place's splats, under
  // the same budget), and freed with the view or when the scene's entry changes. A part that cannot be loaded is left out; the place stays.
  // Its file is not asked for until the person has switched it on.
  const imaginedUrl = (wanted && imagined?.url) || null;
  useEffect(() => {
    const v = live.current;
    if (!v || !imaginedUrl || state !== 'ready') return;
    let alive = true;
    let mesh = v.splatMesh(imaginedUrl, true);
    (async () => {
      try {
        await mesh.initialized;
      } catch (error) {
        if (!alive) return; // freed meanwhile
        console.warn('The splat tree of the imagined part could not be built; drawing every splat:', error);
        mesh.dispose();
        mesh = v.splatMesh(imaginedUrl, false);
        await mesh.initialized;
      }
      if (!alive) return;
      v.place.add(mesh);
      v.imagined = mesh;
      setImaginedIn(true);
    })().catch((error: unknown) => alive && console.warn('The imagined splats did not load:', error));
    return () => {
      alive = false;
      mesh.removeFromParent();
      mesh.dispose();
      v.imagined = null;
      setImaginedIn(false);
      v.touch();
    };
  }, [imaginedUrl, state]);

  useEffect(() => {
    const v = live.current;
    if (!v?.imagined) return;
    v.imagined.visible = on;
    v.touch(2000);
  }, [imaginedIn, on]);

  // Following without a clock: the camera moves when ``t`` does.
  const source = track?.live ? track.index : null;
  useEffect(() => {
    const v = live.current;
    if (!v || !cameras || !following || state !== 'ready' || clock) return;
    follow(v, cameras, t, source, bounds, stand);
  }, [t, following, cameras, bounds, state, clock, source, stand]);

  const gpuLine = state === 'ready' && quality && (quality.gpu.kind !== 'discrete' || quality.budget.splats < LOD_SPLATS);
  // The corner is beside the picture, not in it: what is inside a ``role="img"`` is not reached by assistive technology.
  return (
    <>
      <div className="splat" aria-label={label} role="img">
        <div
          ref={root}
          className="splat__canvas"
          data-testid="splat-view"
          data-state={state}
          onPointerDown={() => followRef.current && onLookAround()}
          onWheel={() => followRef.current && onLookAround()}
        />
        {state !== 'ready' && (
          <div className="splat__status" role="status">
            {state === 'failed' ? 'This browser could not draw the scene (it needs WebGL 2).' : `Loading the scene… ${progress}%`}
          </div>
        )}
      </div>
      {state === 'ready' && (gpuLine || imagined || walk?.painted) && (
        <div className="splat__corner">
          {painted ? <span className="imagined__badge">Imagined</span> : imagined && imaginedIn && on && <span className="imagined__badge">{imaginedBadge(imagined.share)}</span>}
          {(imagined || walk?.painted) && imaginedSwitch && <ImaginedSwitch on={on} onToggle={() => showImagined(!on)} />}
          {gpuLine && quality && (
            <div className="splat__gpu num" data-testid="splat-gpu" data-kind={quality.gpu.kind} title={gpuHint(quality.gpu)}>
              {budgetLabel(quality.gpu, quality.budget)}
            </div>
          )}
        </div>
      )}
      {backdrop && state === 'ready' && <BackdropLayer host={host} backdrop={backdrop} />}
      {ground && <GroundLayer host={host} ground={ground} />}
      {track &&
        (present && !sheetsOnly ? (
          <PresentLayer host={presentHost} {...track} covers={covers} onFail={() => setSheetsOnly(true)} />
        ) : (
          <TrackLayer host={host} {...track} covers={covers} />
        ))}
      {track && replay && (!present || onPhone(stand)) && <ReplayLayer host={host} replay={replay} splat={present} track={track} walking={!!walk} covers={covers} />}
      {track && walk && state === 'ready' && <WalkLayer host={host} {...walk} track={track} imagined={on} onPainted={setPainted} />}
      {track?.objects && <ObjectLayer host={host} objects={track.objects} live={track.live} clock={track.clock} />}
    </>
  );
};

export default SplatView;
