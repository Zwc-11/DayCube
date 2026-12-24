import React, { useEffect, useRef, useState } from 'react';
import type { MeshFramesIndex, SplatCameras, TrackIndex } from '@daycube/api-client';
import { SceneResources, disposeMaterials, disposeObject } from '../../lib/sceneResources';
import { DRAW_TAIL_MS } from './SplatView';
import { createCameraPose, poseAt, type CameraPose } from '../../lib/cameraPose';
import { trackHeadings, trackPoseAt } from '../../lib/trackPlayer';
import { BackdropLayer } from '../live/BackdropLayer';
import { GroundLayer, type GroundProp } from '../live/GroundLayer';
import { ObjectLayer } from '../live/ObjectLayer';
import { Receivers, ShadowRig } from '../live/shadowRig';
import { ReplayLayer, type ReplayProp } from '../live/ReplayLayer';
import { TrackLayer, type TrackHost, type TrackProp } from '../live/TrackLayer';
import { WalkLayer, type WalkProp } from '../live/WalkLayer';
import type { BackdropProp } from '../../lib/backdrop';
import type { FrameTexturing } from '../../lib/frameTexturing';
import { type ImaginedLayer, loadImaginedLayer } from '../../lib/imaginedLayer';
import { showImagined, useImaginedShown } from '../../lib/imaginedSetting';
import type { Vec3 } from '../../lib/meshFrames';
import { FIRST_HEADING, type Bounds, type Heading, type Stand, onPhone, smoothedHeading, smoothedPose, standLens, standUnit, standView } from '../../lib/meshStand';
import type { PhoneTrail } from '../../lib/phoneTrail';
import { ImaginedBar, type ImaginedProp } from './ImaginedBar';

/**
 * A scan's surfaces as a mesh (the LiDAR's depth fused at ARKit's poses, coloured from the video):
 * where the ground and walls are, metric, with no training. Drawn unlit, in the video's own
 * colours: the vertex colours (4 cm), or, when the scan kept its frames, each pixel from the frames
 * that saw that spot (``lib/frameTexturing.ts``). Following, the camera walks where the phone walked,
 * as in the splat view, standing on the phone, behind it or above it (``lib/meshStand.ts``; behind and
 * above mark the phone and the path walked); dragging looks around. When a model has painted what the
 * video never saw, that is drawn over the mesh as its Imagined layer, under the real picture
 * (``lib/imaginedLayer.ts``) once the person switches it on, with its badge, the switch and the fly-through (``ImaginedBar``). In Live, the moment's
 * track is drawn over all of that, in a pass of its own (``TrackLayer``; see ``overlay`` below). three.js and
 * its glTF loader load only when the mesh view opens.
 */

interface MeshViewProps {
  url: string;
  cameras: SplatCameras | null;
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  /** The scan's ``mesh/frames/index.json`` (a moment carries it), when the mesh is to be coloured from frames. */
  frames?: MeshFramesIndex | null;
  /** The URL of the folder the frames' pictures are in, ending in a slash; read with ``frames``. */
  pictures: string;
  t: number;
  /** The capture's time now, in seconds, read every frame while following (see SplatView). */
  clock?: () => number;
  following: boolean;
  /** Where the camera stands while following: on the phone (the default), behind it or above it. */
  stand?: Stand;
  /** The moment's Imagined layer, when the view is to show it; none for a view that does not. */
  imagined?: ImaginedProp;
  onLookAround: () => void;
  label: string;
  /** The moment's track, when the view is to draw it (``TrackLayer``): in Live, drawn at the video's time, and followed by the
   * camera in place of the keyframes' path. */
  track?: TrackProp;
  /** The track's replay, drawn over it near the phone's path (``ReplayLayer``); none, and Live is the track's sheet. */
  replay?: ReplayProp | null;
  /** The ground as the cameras' pixels (``GroundLayer``), when the scan has one; drawn in Memory and in Live. */
  ground?: GroundProp | null;
  /** Soft sky and ground behind everything (``BackdropLayer``), when the scan has them. */
  backdrop?: BackdropProp | null;
  /** The phone's marker and the path walked are drawn on the stands behind and above (the default); false leaves them out, as the day's
   *  replay does while it plays the scan's Live (nothing of another time is drawn then). */
  trail?: boolean;
  /** A person walks in the scan (``WalkLayer``): the camera is theirs, and ``following`` is false. */
  walk?: WalkProp | null;
}

type Live = {
  /** The end-to-end tests hold the camera still (``pin``): following and the controls leave it. */
  pinned: boolean;
  /** The mesh, the Imagined layer and the frame texturing's scene: all that picking or raycasting would see. */
  scene: import('three').Scene;
  /** What is drawn over ``scene`` with the depth cleared between: the track's sheets and the phone's marker and path. */
  overlay: import('three').Scene;
  pose: CameraPose;
  camera: import('three').PerspectiveCamera;
  controls: { target: import('three').Vector3; update: () => void; enabled: boolean };
  touch: (ms?: number) => void;
  frames: number;
  /** The frames the mesh is coloured from now (indices into the frames' index), for the end-to-end tests. */
  active: readonly number[];
  /** The camera's vertical field, degrees, but where the stand has its own (``standLens``). */
  fov: number;
  /** Where the camera stands, as last applied (``window.__mesh.stand``, for the end-to-end tests). */
  stand: Stand;
  /** The phone's marker and the path walked, shown on the stands behind and above while ``trailShown``; none without a camera path. */
  trail: PhoneTrail | null;
  trailShown: boolean;
  /** The heading the stands behind and above last took (``smoothedHeading``), kept for when no heading can be had. */
  heading: Heading;
  /** What colours the mesh from its frames, once they are in; none for a scan without frames. */
  texturing: FrameTexturing | null;
  /** The Imagined layer's points, once they are in the scene (``window.__mesh.imagined`` counts those drawn). */
  layer: ImaginedLayer | null;
};

/** Whether the phone's pose has to be applied now: to the camera while following, and to the marker
 * and path while standing off the phone (and once more when the stand goes back to it, to hide them). */
const tracks = (v: Live, stand: Stand, following: boolean): boolean => following || !onPhone(stand) || !onPhone(v.stand);

/** The phone's pose at ``t`` seconds applied: to the trail always, to the camera while ``following``. The pose is the
 * keyframes' path's, or the ``track``'s frames' when given. */
function follow(v: Live, cameras: SplatCameras, bounds: Bounds | null, t: number, stand: Stand, following: boolean, track: TrackIndex | null): void {
  v.stand = stand;
  const pose = track ? trackPoseAt(track.frames, t, v.pose) : poseAt(cameras, t, v.pose);
  // The camera on the phone is exactly where the phone was; behind and above stand by its smoothed heading.
  let seen: { position: Vec3; forward: Vec3 } = pose;
  if (stand !== 'camera') {
    // The heading is the one of the path the pose is of: the track's frames' in Live, the keyframes' otherwise.
    const path = track ? trackHeadings(track.frames) : { times: cameras.t, positions: cameras.position, forwards: cameras.forward };
    v.heading = smoothedHeading(path.times, path.forwards, t, v.heading);
    if (stand === 'phone') seen = smoothedPose(path, t);
  }
  if (v.trail) {
    v.trail.object.visible = !onPhone(stand) && v.trailShown;
    v.trail.update(pose.position, pose.forward, t);
  }
  if (following && !v.pinned) {
    const view = standView(stand, seen.position, seen.forward, v.heading, bounds);
    v.camera.fov = standLens(stand, v.fov, track?.frames[0] ?? null);
    v.camera.updateProjectionMatrix();
    v.camera.position.set(...view.position);
    v.controls.target.set(...view.target);
    v.controls.update();
  }
  v.touch();
}

/**
 * For the end-to-end tests (``window.__mesh.pin``, development builds only): the camera at
 * ``position`` looking along ``forward``, with ``up`` up and ``fovDeg`` degrees of vertical field of
 * view, and kept there: the walk and the controls no longer move it.
 */
function pin(v: Live, position: Vec3, forward: Vec3, up: Vec3, fovDeg: number): void {
  v.pinned = true;
  v.controls.enabled = false;
  v.camera.position.set(...position);
  v.camera.up.set(...up);
  v.camera.fov = fovDeg;
  v.camera.updateProjectionMatrix();
  v.camera.lookAt(position[0] + forward[0], position[1] + forward[1], position[2] + forward[2]);
  v.touch();
}

/** Open3D, which writes a scan's mesh, puts the colours it was given in the file as they are, and it is given the video's: sRGB. glTF has them
 *  linear, and so three.js takes them: a pavement of 192 levels was drawn at 225. Made linear here, for the meshes that are on disk already too. */
function madeLinear(geometry: import('three').BufferGeometry, colour: import('three').Color): void {
  const colours = geometry.getAttribute('color');
  if (!colours) return;
  for (let k = 0; k < colours.count; k++) {
    colour.fromBufferAttribute(colours as import('three').BufferAttribute, k).convertSRGBToLinear();
    colours.setXYZ(k, colour.r, colour.g, colour.b);
  }
}

const MeshView: React.FC<MeshViewProps> = ({ url, cameras, bounds, frames, pictures, t, clock, following, stand = 'camera', imagined, onLookAround, label, track, replay, ground, backdrop, trail = true, walk = null }) => {
  const root = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const { on, wanted } = useImaginedShown(); // the Imagined layer
  const [layer, setLayer] = useState<ImaginedLayer | null>(null);
  const [host, setHost] = useState<TrackHost | null>(null);
  const covers = useRef(false);
  const [painted, setPainted] = useState(false); // painted views are drawn, for somebody who walks
  const paintedRef = useRef(painted);
  paintedRef.current = painted;
  const followRef = useRef(following);
  followRef.current = following;
  const standRef = useRef(stand);
  standRef.current = stand;
  const clockRef = useRef(clock);
  clockRef.current = clock;
  const trailRef = useRef(trail);
  trailRef.current = trail;
  // The camera follows the track's frames in Live, and the keyframes' path otherwise.
  const trackRef = useRef<TrackIndex | null>(null);
  trackRef.current = track?.live ? track.index : null;

  useEffect(() => {
    let alive = true;
    const resources = new SceneResources();
    setState('loading');
    (async () => {
      const THREE = await import('three');
      const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
      const { OrbitControls } = await import('three/examples/jsm/controls/OrbitControls.js');
      const el = root.current;
      if (!alive || !el) return;
      const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
      // The layers free their textures after the view that holds them, when this renderer no longer knows of them: they go with its context.
      resources.own(() => { renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove(); });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(el.clientWidth, el.clientHeight);
      ShadowRig.enable(renderer); // the sun's shadow map (``ObjectLayer``), drawn with the overlay pass
      el.appendChild(renderer.domElement);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color('#0b0d10');
      // The track's sheets are drawn in a pass of their own, over the mesh, as ``SplatView`` does over its splats: the current moment wins over
      // memory, as in the reference, whatever the depths say. Measured on a real 23.5 s walk (22 in-between track frames against the nearest
      // keyframe): the live depth differs from the memory's by a median 6.8 %, and 10 % of the frames are 30 % or more off, so with depth testing
      // a mesh surface nearer than the sheet hid it (225 000 to 248 000 points drawn, the sheet all but invisible). The phone's marker and path
      // are drawn in this pass too: they have no depth test, so that the phone is always found, and a sheet drawn after them would cover them.
      const overlay = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(cameras ? Math.min(80, cameras.fov_long_deg) : 60, el.clientWidth / el.clientHeight, 0.05, 2000);
      camera.up.set(0, 1, 0);
      const controls = new OrbitControls(camera, renderer.domElement);
      resources.own(() => controls.dispose());
      controls.enableDamping = false;
      const start = cameras ? poseAt(cameras, 0) : null;
      const centre = bounds ? bounds.min.map((v, k) => (v + bounds.max[k]) / 2) : [0, 0, 0];
      const from = start ? start.position : [centre[0], centre[1] + 20, centre[2] + 20];
      const at = start ? start.position.map((v, k) => v + start.forward[k] * 3) : centre;
      camera.position.set(from[0], from[1], from[2]);
      controls.target.set(at[0], at[1], at[2]);
      controls.update();
      let drawUntil = 0;
      const touch = (ms = DRAW_TAIL_MS) => {
        drawUntil = Math.max(drawUntil, performance.now() + ms);
      };
      controls.addEventListener('change', () => touch());
      const v: Live = { camera, fov: camera.fov, controls, touch, scene, overlay, frames: 0, active: [], pinned: false, pose: createCameraPose(), stand: 'camera', trail: null, trailShown: trailRef.current, heading: FIRST_HEADING, texturing: null, layer: null };
      live.current = v;
      if (import.meta.env.DEV) {
        // For the end-to-end tests: the view's own state, a way to hold its camera, the mix's sharpness
        // (set when given; NaN while the mesh has no frames in to mix) and the Imagined points drawn now.
        const hold = (position: Vec3, forward: Vec3, up: Vec3, fovDeg: number) => pin(v, position, forward, up, fovDeg);
        const sharp = (value?: number): number => {
          if (!v.texturing) return Number.NaN;
          if (value !== undefined) v.texturing.sharpness = value;
          touch();
          return v.texturing.sharpness;
        };
        Object.defineProperty(v, 'imagined', { get: () => v.layer?.drawn ?? 0, configurable: true });
        (window as unknown as { __mesh?: unknown }).__mesh = Object.assign(v, { pin: hold, sharp });
      }
      const gltf = await new GLTFLoader().loadAsync(url);
      resources.own(() => disposeObject(gltf.scene));
      if (!alive) return;
      const originals = new Set<import('three').Material>();
      const releaseOriginals = resources.own(() => disposeMaterials(originals));
      const meshes: import('three').Mesh[] = [];
      gltf.scene.traverse((node) => {
        const mesh = node as import('three').Mesh;
        if (mesh.isMesh) {
          if (gltf.asset.generator === 'Open3D') madeLinear(mesh.geometry, new THREE.Color());
          for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) originals.add(material);
          mesh.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
          meshes.push(mesh);
        }
      });
      releaseOriginals();
      scene.add(gltf.scene);
      // The mesh takes the sun's shadow, by a copy of its geometry in the overlay (``shadowRig.ts``); it casts none.
      const receivers = new Receivers();
      gltf.scene.updateMatrixWorld(true);
      for (const mesh of meshes) resources.own(receivers.add({ geometry: mesh.geometry, matrix: mesh.matrixWorld.clone() }));
      if (cameras) {
        const { PhoneTrail } = await import('../../lib/phoneTrail');
        if (!alive) return;
        const trail = new PhoneTrail(cameras, standUnit(bounds));
        resources.own(() => trail.dispose());
        overlay.add(trail.object);
        v.trail = trail;
      }
      let frame = 0;
      let lastT = Number.NaN;
      let lastFollowing = followRef.current;
      let lastTrack: TrackIndex | null = null;
      const draw = (now: number) => {
        frame = requestAnimationFrame(draw);
        if (document.visibilityState !== 'visible') return;
        const read = clockRef.current;
        const [at, wants, source] = [read?.(), standRef.current, trackRef.current];
        const following = followRef.current;
        if (cameras && at !== undefined && tracks(v, wants, following)) {
          if (at !== lastT || wants !== v.stand || following !== lastFollowing || source !== lastTrack) {
            [lastT, lastFollowing, lastTrack] = [at, following, source];
            follow(v, cameras, bounds, at, wants, following, source);
          }
        } else lastT = Number.NaN;
        if (now > drawUntil) return;
        if (v.texturing) {
          // Where no frame covers the mesh, the Imagined layer's points or the painted views behind it show, while they are drawn.
          v.texturing.discardUncovered = (v.layer?.drawn ?? 0) > 0 || paintedRef.current;
          v.active = v.texturing.update(camera);
        }
        renderer.render(scene, camera);
        // The overlay keeps the colours just drawn (its scene has no background to clear them with) and starts from a clean depth. The clear
        // is switched off for this pass only: the frame texturing's depth maps are drawn by this renderer too, and need theirs.
        renderer.autoClear = false;
        renderer.clearDepth();
        renderer.render(overlay, camera);
        renderer.autoClear = true;
        v.frames++;
      };
      touch(1000);
      resources.own(() => cancelAnimationFrame(frame));
      frame = requestAnimationFrame(draw);
      const resize = new ResizeObserver(() => {
        camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
        camera.updateProjectionMatrix();
        renderer.setSize(el.clientWidth, el.clientHeight);
        touch();
      });
      resources.own(() => resize.disconnect());
      resize.observe(el);
      setState('ready');
      // The camera holder's figure, when it is drawn (``ObjectLayer``), stands where the phone's marker does: the marker comes off, the path stays.
      setHost({
        scene: overlay, touch, camera, onEgo: (drawn) => v.trail?.setMarkerShown(!drawn), receivers, memory: scene, maxTexture: renderer.capabilities.maxTextureSize,
        element: el, controls, surfaces: () => meshes.map((mesh) => (mesh.matrixWorld.equals(new THREE.Matrix4()) ? mesh.geometry : mesh.geometry.clone().applyMatrix4(mesh.matrixWorld))),
      });
      // The mesh is shown at once, in its vertex colours; the frames take over when they are in. A scan
      // whose frames cannot be had keeps its vertex colours.
      if (frames) {
        try {
          const { createFrameTexturing } = await import('../../lib/frameTexturing');
          const made = createFrameTexturing(renderer, meshes, frames, pictures, touch);
          if (made) {
            resources.own(() => made.dispose());
            if (alive) {
              const plain = new Set(meshes.map((mesh) => mesh.material as import('three').Material));
              for (const mesh of meshes) mesh.material = made.material;
              disposeMaterials(plain);
              v.texturing = made;
              touch(1000);
            }
          }
        } catch (error) {
          console.warn("The mesh's frames did not load; drawing its vertex colours:", error);
        }
      }
    })().catch(() => {
      resources.dispose();
      live.current = null;
      if (alive) {
        setState('failed');
        setHost(null);
      }
    });
    return () => {
      alive = false;
      live.current = null;
      resources.dispose();
      setHost(null);
    };
  }, [url, cameras, bounds, frames, pictures]);

  // The Imagined layer: loaded once the mesh is drawn and again when a new one was made, and not with the
  // mesh (a layer that finishes minutes after the view opened does not rebuild it). Its points are not asked for
  // until the person has switched it on.
  const made = imagined?.layer ?? null;
  const madeKey = made && `${made.points}|${made.made}`;
  useEffect(() => {
    const v = live.current;
    if (!v || !made || !wanted || state !== 'ready') return;
    const stop = new AbortController();
    loadImaginedLayer(made, stop.signal).then(
      (loaded) => {
        if (stop.signal.aborted) return loaded.dispose();
        v.scene.add(loaded.object);
        v.layer = loaded;
        setLayer(loaded);
      },
      (error: unknown) => {
        if (!stop.signal.aborted) console.warn('The imagined layer did not load:', error);
      }
    );
    return () => {
      stop.abort();
      v.layer?.dispose();
      v.layer = null;
      setLayer(null);
      v.touch();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [madeKey, wanted, state]);

  useEffect(() => {
    if (!layer) return;
    layer.object.visible = on;
    live.current?.touch(1000);
  }, [layer, on]);

  useEffect(() => {
    const v = live.current;
    if (!v) return;
    v.trailShown = trail;
    if (v.trail) v.trail.object.visible = !onPhone(v.stand) && trail;
    v.touch();
  }, [trail, state]);

  const source = track?.live ? track.index : null;
  useEffect(() => {
    const v = live.current;
    if (!v || !cameras || state !== 'ready' || clock || !tracks(v, stand, following)) return;
    follow(v, cameras, bounds, t, stand, following, source);
  }, [t, following, stand, cameras, bounds, state, clock, source]);

  // The Imagined corner is beside the picture, not in it: what is inside a ``role="img"`` is not reached by assistive technology.
  return (
    <>
      <div className="splat" aria-label={label} role="img">
        <div
          ref={root}
          className="splat__canvas"
          data-testid="mesh-view"
          data-state={state}
          onPointerDown={() => followRef.current && onLookAround()}
          onWheel={() => followRef.current && onLookAround()}
        />
        {state !== 'ready' && (
          <div className="splat__status" role="status">
            {state === 'failed' ? 'This browser could not draw the mesh (it needs WebGL 2).' : 'Loading the mesh…'}
          </div>
        )}
      </div>
      {imagined && state === 'ready' && <ImaginedBar imagined={imagined} on={on} drawn={layer !== null && on} painted={{ listed: !!walk?.painted, drawn: painted }} onToggle={() => showImagined(!on)} />}
      {backdrop && state === 'ready' && <BackdropLayer host={host} backdrop={backdrop} />}
      {ground && <GroundLayer host={host} ground={ground} />}
      {track && <TrackLayer host={host} {...track} covers={covers} />}
      {track && replay && <ReplayLayer host={host} replay={replay} track={track} walking={!!walk} covers={covers} />}
      {track && walk && state === 'ready' && <WalkLayer host={host} {...walk} track={track} imagined={on} onPainted={setPainted} />}
      {track?.objects && <ObjectLayer host={host} objects={track.objects} live={track.live} clock={track.clock} />}
    </>
  );
};

export default MeshView;
