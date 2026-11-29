import React, { useEffect, useRef, useState } from 'react';
import type { MeshFramesIndex, SplatCameras } from '@daycube/api-client';
import { SceneResources, disposeMaterials, disposeObject } from '../../lib/sceneResources';
import { DRAW_TAIL_MS } from './SplatView';
import { createCameraPose, poseAt, type CameraPose } from '../../lib/cameraPose';
import type { FrameTexturing } from '../../lib/frameTexturing';
import { type ImaginedLayer, loadImaginedLayer } from '../../lib/imaginedLayer';
import type { Vec3 } from '../../lib/meshFrames';
import { FIRST_HEADING, type Bounds, type Heading, type Stand, smoothedHeading, standUnit, standView } from '../../lib/meshStand';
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
 * (``lib/imaginedLayer.ts``), with its badge, a switch and the fly-through (``ImaginedBar``). three.js and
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
}

type Live = {
  /** The end-to-end tests hold the camera still (``pin``): following and the controls leave it. */
  pinned: boolean;
  scene: import('three').Scene;
  pose: CameraPose;
  camera: import('three').PerspectiveCamera;
  controls: { target: import('three').Vector3; update: () => void; enabled: boolean };
  touch: (ms?: number) => void;
  frames: number;
  /** The frames the mesh is coloured from now (indices into the frames' index), for the end-to-end tests. */
  active: readonly number[];
  /** Where the camera stands, as last applied (``window.__mesh.stand``, for the end-to-end tests). */
  stand: Stand;
  /** The phone's marker and the path walked, shown on the stands behind and above; none without a camera path. */
  trail: PhoneTrail | null;
  /** The heading the stands behind and above last took (``smoothedHeading``), kept for when no heading can be had. */
  heading: Heading;
  /** What colours the mesh from its frames, once they are in; none for a scan without frames. */
  texturing: FrameTexturing | null;
  /** The Imagined layer's points, once they are in the scene (``window.__mesh.imagined`` counts those drawn). */
  layer: ImaginedLayer | null;
};

/** Whether the phone's pose has to be applied now: to the camera while following, and to the marker
 * and path while standing off the phone (and once more when the stand goes back to it, to hide them). */
const tracks = (v: Live, stand: Stand, following: boolean): boolean => following || stand !== 'camera' || v.stand !== 'camera';

/** The phone's pose at ``t`` seconds applied: to the trail always, to the camera while ``following``. */
function follow(v: Live, cameras: SplatCameras, bounds: Bounds | null, t: number, stand: Stand, following: boolean): void {
  v.stand = stand;
  const pose = poseAt(cameras, t, v.pose);
  // The camera on the phone is exactly where the phone was; behind and above stand by its smoothed heading.
  if (stand !== 'camera') v.heading = smoothedHeading(cameras.t, cameras.forward, t, v.heading);
  if (v.trail) {
    v.trail.object.visible = stand !== 'camera';
    v.trail.update(pose.position, pose.forward, t);
  }
  if (following && !v.pinned) {
    const view = standView(stand, pose.position, pose.forward, v.heading, bounds);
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

const MeshView: React.FC<MeshViewProps> = ({ url, cameras, bounds, frames, pictures, t, clock, following, stand = 'camera', imagined, onLookAround, label }) => {
  const root = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [on, setOn] = useState(true); // the Imagined layer, on whenever there is one
  const [layer, setLayer] = useState<ImaginedLayer | null>(null);
  const followRef = useRef(following);
  followRef.current = following;
  const standRef = useRef(stand);
  standRef.current = stand;
  const clockRef = useRef(clock);
  clockRef.current = clock;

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
      resources.own(() => { renderer.dispose(); renderer.domElement.remove(); });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(el.clientWidth, el.clientHeight);
      el.appendChild(renderer.domElement);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color('#0b0d10');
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
      const v: Live = { camera, controls, touch, scene, frames: 0, active: [], pinned: false, pose: createCameraPose(), stand: 'camera', trail: null, heading: FIRST_HEADING, texturing: null, layer: null };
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
          for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) originals.add(material);
          mesh.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
          meshes.push(mesh);
        }
      });
      releaseOriginals();
      scene.add(gltf.scene);
      if (cameras) {
        const { PhoneTrail } = await import('../../lib/phoneTrail');
        if (!alive) return;
        const trail = new PhoneTrail(cameras, standUnit(bounds));
        resources.own(() => trail.dispose());
        scene.add(trail.object);
        v.trail = trail;
      }
      let frame = 0;
      let lastT = Number.NaN;
      let lastFollowing = followRef.current;
      const draw = (now: number) => {
        frame = requestAnimationFrame(draw);
        if (document.visibilityState !== 'visible') return;
        const read = clockRef.current;
        const [at, wants] = [read?.(), standRef.current];
        const following = followRef.current;
        if (cameras && at !== undefined && tracks(v, wants, following)) {
          if (at !== lastT || wants !== v.stand || following !== lastFollowing) {
            [lastT, lastFollowing] = [at, following];
            follow(v, cameras, bounds, at, wants, following);
          }
        } else lastT = Number.NaN;
        if (now > drawUntil) return;
        if (v.texturing) {
          // Where no frame covers the mesh, the Imagined layer's points behind it show, while the layer is drawn.
          v.texturing.discardUncovered = (v.layer?.drawn ?? 0) > 0;
          v.active = v.texturing.update(camera);
        }
        renderer.render(scene, camera);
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
      if (alive) setState('failed');
    });
    return () => {
      alive = false;
      live.current = null;
      resources.dispose();
    };
  }, [url, cameras, bounds, frames, pictures]);

  // The Imagined layer: loaded once the mesh is drawn and again when a new one was made, and not with the
  // mesh (a layer that finishes minutes after the view opened does not rebuild it).
  const made = imagined?.layer ?? null;
  const madeKey = made && `${made.points}|${made.made}`;
  useEffect(() => {
    const v = live.current;
    if (!v || !made || state !== 'ready') return;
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
  }, [madeKey, state]);

  useEffect(() => {
    if (!layer) return;
    layer.object.visible = on;
    live.current?.touch(1000);
  }, [layer, on]);

  useEffect(() => {
    const v = live.current;
    if (!v || !cameras || state !== 'ready' || clock || !tracks(v, stand, following)) return;
    follow(v, cameras, bounds, t, stand, following);
  }, [t, following, stand, cameras, bounds, state, clock]);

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
      {imagined && state === 'ready' && <ImaginedBar imagined={imagined} on={on} drawn={layer !== null && on} onToggle={() => setOn((was) => !was)} />}
    </>
  );
};

export default MeshView;
