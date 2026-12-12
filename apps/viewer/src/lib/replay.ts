import * as THREE from 'three';
import type { ReplayFrame, ScanReplay } from '@daycube/schemas';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SceneResources } from './sceneResources';
import {
  DEFAULT_LOOKAHEAD_MS,
  MAX_CACHED_PHOTOS,
  MAX_PHOTO_CACHE_BYTES,
  type PassBracket,
  type ReplayInspect,
  type ReplayMode,
  boundedLiftAt,
  planReplayStep,
  selectEvictions,
  supportBitForPrefix,
} from './replayPolicy';

export type { ReplayInspect, ReplayMode } from './replayPolicy';

/** A single shared grid. The GPU lifts each vertex along its calibrated source
 * ray. PNGs and photos both use the top-left origin (unflipped ImageBitmaps).
 * The packed PNG is data, so it must never go through an sRGB conversion. */
const gridShader = `
  uniform sampler2D atlas;
  uniform vec2 tile, size;
  uniform vec4 lens;
  varying vec2 photoUV;
  varying float axial, valid;
  vec3 sampleGrid(vec2 p) {
    return floor(255.0 * texture2D(atlas, (tile + p * size) / vec2(textureSize(atlas, 0))).rgb + 0.5);
  }
  float metres(vec3 raw) { return (raw.r * 256.0 + raw.g) * 0.001; }
`;

const vertexShader = gridShader + `
  void main() {
    photoUV = (uv * (size - 1.0) + 0.5) / size;
    axial = metres(sampleGrid(photoUV));
    valid = step(0.201, axial);
    vec2 ray = (photoUV - lens.zw) / lens.xy;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(vec3(ray.x, -ray.y, -1.) * max(0.2, axial), 1.);
  }
`;

const fragmentShader = gridShader + `
  uniform sampler2D photo;
  uniform float rank;
  uniform float supportBit;
  uniform float strictStatic;
  uniform vec2 viewport;
  void main() {
    vec3 raw = sampleGrid(photoUV);
    // A depth jump at the original pose still has a perfectly good photograph.
    // Keep its colour as a last resort only while the triangle has limited stretch.
    vec2 dx = dFdx(photoUV) * viewport.x, dy = dFdy(photoUV) * viewport.y;
    float area = abs(dx.x * dy.y - dx.y * dy.x);
    bool seam = abs(metres(raw) - axial) > 0.025 + 0.055 * axial;
    float conf = mod(raw.b, 4.0);
    bool confirmed = floor(mod(raw.b / supportBit, 2.0)) > 0.5;
    if (valid < 0.9999 || metres(raw) <= 0.2) discard;
    // In guarded buffered gap-fill mode, future frames may only supply corroborated non-seam static surfaces.
    if (strictStatic > 0.5 && (seam || !confirmed || conf < 0.5)) discard;
    if (seam && (rank > 0.0 || area < 0.03)) discard;
    if (rank > 0.0 && !confirmed) discard;
    // Disjoint depth intervals preserve true self-occlusion within each source.
    // Historical surfaces can only appear through holes in the nearer-time layer.
    gl_FragDepth = ((seam ? 3.0 : rank) + gl_FragCoord.z) * 0.25;
    gl_FragColor = vec4(texture2D(photo, photoUV).rgb, seam ? 0.3 : confirmed ? 1.0 : conf > 0.0 ? 0.6 : 0.5);
  }
`;

// The two time neighbours were both rendered into the SAME virtual camera.
// Cross-fade agreeing surfaces. Disagreements (e.g. two positions of a person)
// stay with the closest time. The other end of a short interval can supply
// medium/high confidence depth between captures. History always needs a vote.
const resolveShader = `
  uniform sampler2D before, after;
  uniform float phase;
  uniform float adjacent;
  varying vec2 vUv;
  void main() {
    vec4 a = texture2D(before, vUv), b = texture2D(after, vUv);
    vec4 primary = phase <= 0.5 ? a : b;
    vec4 other = phase <= 0.5 ? b : a;
    if (primary.a < 0.4 && other.a > 0.75) primary = other;
    if (primary.a < 0.25 && adjacent > 0.5 && other.a > 0.55) primary = other;
    float agreement = 1.0 - smoothstep(0.08, 0.28, distance(a.rgb, b.rgb));
    vec3 color = mix(primary.rgb, mix(a.rgb, b.rgb, phase), agreement * step(0.75, min(a.a, b.a)));
    gl_FragColor = primary.a > 0.25 ? vec4(color, 1.) : vec4(0.);
  }
`;

// Preserve every covered past pixel bit-for-bit; fill empty pixels from the buffered candidate only.
// Supports independent inspection of observed, newly filled, unknown, and provenance status layers.
const fillCompositeShader = `
  uniform sampler2D pastTex, bufTex;
  uniform float inspectMode;
  varying vec2 vUv;
  void main() {
    vec4 past = texture2D(pastTex, vUv);
    vec4 buf = texture2D(bufTex, vUv);
    bool hasPast = past.a > 0.5;
    bool hasFill = !hasPast && buf.a > 0.5;
    if (inspectMode < 0.5) {
      gl_FragColor = hasPast ? vec4(past.rgb, 1.0) : hasFill ? vec4(buf.rgb, 1.0) : vec4(0.0);
    } else if (inspectMode < 1.5) {
      gl_FragColor = hasPast ? vec4(past.rgb, 1.0) : vec4(0.0);
    } else if (inspectMode < 2.5) {
      gl_FragColor = hasFill ? vec4(buf.rgb, 1.0) : vec4(0.0);
    } else if (inspectMode < 3.5) {
      gl_FragColor = (!hasPast && !hasFill) ? vec4(1.0, 0.25, 0.25, 1.0) : vec4(0.0);
    } else {
      gl_FragColor = hasPast ? vec4(0.18, 0.78, 0.42, 1.0) : hasFill ? vec4(0.24, 0.58, 1.0, 1.0) : vec4(0.0);
    }
  }
`;

function inspectCode(mode: ReplayInspect): number {
  switch (mode) {
    case 'observed': return 1;
    case 'filled': return 2;
    case 'unknown': return 3;
    case 'status': return 4;
    default: return 0;
  }
}

export function interval(frames: ReplayFrame[], t: number): number {
  let lo = 0, hi = frames.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

async function texture(url: string, signal: AbortSignal, grid = false) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Replay image unavailable (${response.status})`);
  const image = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' });
  if (signal.aborted || image.width > (grid ? 1536 : 960) || image.height > (grid ? 1920 : 960)) {
    image.close();
    throw new Error('Invalid or cancelled replay texture');
  }
  const result = new THREE.Texture(image);
  result.flipY = false;
  result.generateMipmaps = false;
  result.magFilter = result.minFilter = grid ? THREE.NearestFilter : THREE.LinearFilter;
  result.needsUpdate = true;
  result.addEventListener('dispose', () => image.close());
  return result;
}

export type ReplayInput = {
  clock: () => number;
  following: boolean;
  elevated: boolean;
  mode?: ReplayMode;
  lookaheadMs?: number;
  inspect?: ReplayInspect;
};

export interface ReplayStats {
  mode: ReplayMode;
  inspect: ReplayInspect;
  lookaheadMs: number;
  reconstructionScope: 'offline' | 'causal';
  supportEncoding: 'offline-bit2' | 'prefix-bits234';
  targetTimeS: number;
  pastCutoffS: number;
  bufferCutoffS: number;
  effectiveDelayMs: number;
  achievedLiftM: number;
  cachedPhotos: number;
  cachedBytes: number;
  draws: number;
  lastDrawMs: number;
}

/** The caller owns resources even when loading fails or is cancelled midway. */
export async function openReplay(
  root: HTMLElement, data: ScanReplay, base: string, input: ReplayInput,
  resources: SceneResources, onError: () => void
) {
  const cancel = new AbortController();
  resources.own(() => cancel.abort());
  const atlas = await texture(base + 'grid.png', cancel.signal, true);
  resources.own(() => atlas.dispose());
  const { frames, width, height } = data;
  if (atlas.image.width !== width * 8 || atlas.image.height !== Math.ceil(frames.length / 8) * height) {
    throw new Error('Depth grid and camera list differ');
  }
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: false, preserveDrawingBuffer: import.meta.env.DEV });
  resources.own(() => { renderer.dispose(); renderer.domElement.remove(); });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.25));
  renderer.setClearColor(0, 0);
  renderer.debug.onShaderError = () => { throw new Error('Could not compile the replay shaders'); };
  root.appendChild(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 150);
  const controls = new OrbitControls(camera, renderer.domElement);
  // A small translation can already expose a surface the phone never saw.
  controls.rotateSpeed = 0.25;
  controls.panSpeed = 0.5;
  controls.zoomSpeed = 0.5;
  resources.own(() => controls.dispose());
  let dirty = true;
  controls.addEventListener('change', () => { dirty = true; });

  const sheet = new THREE.PlaneGeometry(1, 1, width - 1, height - 1);
  const size = new THREE.Vector2();
  const scene = new THREE.Scene();
  resources.own(() => sheet.dispose());
  const hasPrefixBits = data.support_encoding === 'prefix-bits234';
  const layers = Array.from({ length: 3 }, (_, rank) => {
    const material = new THREE.ShaderMaterial({
      vertexShader, fragmentShader, side: THREE.DoubleSide,
      uniforms: {
        atlas: { value: atlas }, size: { value: new THREE.Vector2(width, height) },
        viewport: { value: size },
        tile: { value: new THREE.Vector2() }, lens: { value: new THREE.Vector4() },
        photo: { value: null }, rank: { value: rank },
        supportBit: { value: 4.0 }, strictStatic: { value: 0.0 },
      },
    });
    const mesh = new THREE.Mesh(sheet, material);
    mesh.frustumCulled = false;
    scene.add(mesh);
    resources.own(() => material.dispose());
    return mesh;
  });
  const rtOpts = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: true };
  const colorRtOpts = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false };
  const a = new THREE.WebGLRenderTarget(1, 1, rtOpts);
  const b = new THREE.WebGLRenderTarget(1, 1, rtOpts);
  const pastRT = new THREE.WebGLRenderTarget(1, 1, colorRtOpts);
  const bufRT = new THREE.WebGLRenderTarget(1, 1, colorRtOpts);
  resources.own(() => { a.dispose(); b.dispose(); pastRT.dispose(); bufRT.dispose(); });
  const resolve = new THREE.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }',
    fragmentShader: resolveShader,
    uniforms: { before: { value: a.texture }, after: { value: b.texture }, phase: { value: 0 }, adjacent: { value: 0 } },
    depthTest: false, depthWrite: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), resolve);
  quad.frustumCulled = false;
  resources.own(() => { resolve.dispose(); quad.geometry.dispose(); });
  const fillComposite = new THREE.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }',
    fragmentShader: fillCompositeShader,
    uniforms: { pastTex: { value: pastRT.texture }, bufTex: { value: bufRT.texture }, inspectMode: { value: 0 } },
    depthTest: false, depthWrite: false,
  });
  const fillQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), fillComposite);
  fillQuad.frustumCulled = false;
  resources.own(() => { fillComposite.dispose(); fillQuad.geometry.dispose(); });
  function resize() {
    const w = Math.max(1, root.clientWidth), h = Math.max(1, root.clientHeight);
    camera.aspect = w / h;
    renderer.setSize(w, h);
    renderer.getDrawingBufferSize(size);
    a.setSize(size.x, size.y);
    b.setSize(size.x, size.y);
    pastRT.setSize(size.x, size.y);
    bufRT.setSize(size.x, size.y);
    camera.updateProjectionMatrix();
    dirty = true;
  }
  const observer = new ResizeObserver(resize);
  observer.observe(root);
  resources.own(() => observer.disconnect());
  resize();

  // Bounded incremental photo cache enforcing both slot count and decoded RGBA byte limits.
  // Strict past mode never fetches any frame beyond pastMaxIndex.
  const photos = new Map<
    number,
    { abort: AbortController; image?: THREE.Texture; bytes: number; lastUsed: number; ready: Promise<void> }
  >();
  let useTick = 0;
  let cachedBytes = 0;
  function drop(i: number) {
    const entry = photos.get(i);
    if (!entry) return;
    photos.delete(i);
    cachedBytes = Math.max(0, cachedBytes - entry.bytes);
    entry.abort.abort();
    entry.image?.dispose();
  }
  resources.own(() => { for (const i of [...photos.keys()]) drop(i); });

  function enforceCacheBounds(pinned: Set<number>) {
    const list = [...photos.entries()].map(([index, entry]) => ({
      index,
      bytes: entry.bytes,
      lastUsed: entry.lastUsed,
    }));
    for (const evictIdx of selectEvictions(list, pinned, MAX_CACHED_PHOTOS, MAX_PHOTO_CACHE_BYTES)) {
      drop(evictIdx);
    }
  }

  function loadPlanWindow(windowRange: [number, number], required: number[], maxAllowedIndex: number) {
    const [lo, hi] = windowRange;
    const pinned = new Set<number>(required);
    useTick++;
    for (const i of required) {
      const existing = photos.get(i);
      if (existing) existing.lastUsed = useTick;
    }
    for (const i of [...photos.keys()]) {
      if ((i < lo || i > hi || i > maxAllowedIndex) && !pinned.has(i)) drop(i);
    }
    for (let i = lo; i <= Math.min(hi, maxAllowedIndex); i++) {
      const existing = photos.get(i);
      if (existing) {
        existing.lastUsed = useTick;
        continue;
      }
      const abort = new AbortController();
      const entry: { abort: AbortController; image?: THREE.Texture; bytes: number; lastUsed: number; ready: Promise<void> } = {
        abort,
        bytes: 0,
        lastUsed: useTick,
        ready: Promise.resolve(),
      };
      entry.ready = texture(base + String(i).padStart(5, '0') + '.jpg', abort.signal).then((image) => {
        if (abort.signal.aborted) { image.dispose(); return; }
        const item = photos.get(i);
        if (!item) { image.dispose(); return; }
        item.image = image;
        item.bytes = image.image.width * image.image.height * 4;
        cachedBytes += item.bytes;
        enforceCacheBounds(pinned);
        dirty = true;
      }).catch(() => { if (!abort.signal.aborted) onError(); });
      photos.set(i, entry);
    }
    enforceCacheBounds(pinned);
  }

  const look = new THREE.Vector3(), forward = new THREE.Vector3(), end = new THREE.Vector3();
  let achievedLiftM = 0;
  function follow(bracket: PassBracket, mode: ReplayMode) {
    const first = frames[bracket.left], second = frames[bracket.right];
    const k = bracket.left === bracket.right ? 0 : bracket.phase;
    camera.position.fromArray(first.position).lerp(end.fromArray(second.position), k);
    forward.fromArray(first.forward).lerp(end.fromArray(second.forward), k).normalize();
    controls.target.copy(camera.position).addScaledVector(forward, 3);
    const l0 = boundedLiftAt(frames, bracket.left, bracket.maxIndex, mode);
    const l1 = boundedLiftAt(frames, bracket.right, bracket.maxIndex, mode);
    const lift = input.elevated ? THREE.MathUtils.lerp(l0, l1, k) : 0;
    achievedLiftM = Math.round(lift * 10000) / 10000;
    // Retreat along the horizontal component only. Pitch must not change the rise.
    camera.position.addScaledVector(end.set(forward.x, 0, forward.z), -0.75 * lift);
    camera.position.y += lift;
    // Fit the narrower of the two capture axes. The phone is often portrait
    // while the application is landscape. Leave a small margin for its roll.
    const fx = THREE.MathUtils.lerp(first.fx, second.fx, k);
    const fy = THREE.MathUtils.lerp(first.fy, second.fy, k);
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(0.43 / Math.max(fy, fx * camera.aspect)));
    camera.updateProjectionMatrix();
    controls.update();
  }

  function projectPrefix(
    target: THREE.WebGLRenderTarget,
    startIndex: number,
    step: number,
    maxIndex: number,
    mode: ReplayMode,
    strictAfterTimeS: number | null,
  ) {
    for (let rank = 0; rank < layers.length; rank++) {
      const i = startIndex + step * rank;
      const mesh = layers[rank];
      if (i < 0 || i > maxIndex) {
        mesh.visible = false;
        continue;
      }
      const f = frames[i];
      const entry = photos.get(i);
      const photo = entry?.image;
      mesh.visible = !!photo && Math.abs(f.t - frames[startIndex].t) <= 2;
      if (!mesh.visible) continue;
      if (entry) entry.lastUsed = ++useTick;
      mesh.position.fromArray(f.position);
      mesh.up.fromArray(f.up);
      // Mesh.lookAt points local +Z at its target. The source camera looks down -Z.
      mesh.lookAt(look.fromArray(f.forward).negate().add(mesh.position));
      const u = mesh.material.uniforms;
      u.lens.value.set(f.fx, f.fy, f.cx, f.cy);
      u.tile.value.set((i % 8) * width, Math.floor(i / 8) * height);
      u.photo.value = photo;
      u.supportBit.value = mode === 'offline' ? 4.0 : supportBitForPrefix(i, maxIndex, hasPrefixBits);
      u.strictStatic.value = strictAfterTimeS !== null && f.t > strictAfterTimeS + 1e-8 ? 1.0 : 0.0;
    }
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
  }

  function renderResolved(
    outTarget: THREE.WebGLRenderTarget | null,
    bracket: PassBracket,
    mode: ReplayMode,
    strictAfterTimeS: number | null,
  ) {
    projectPrefix(a, bracket.startA, -1, bracket.maxIndex, mode, strictAfterTimeS);
    projectPrefix(b, bracket.startB, 1, bracket.maxIndex, mode, strictAfterTimeS);
    resolve.uniforms.phase.value = bracket.phase;
    resolve.uniforms.adjacent.value = bracket.adjacent;
    renderer.setRenderTarget(outTarget);
    renderer.render(quad, camera);
  }

  const stats: ReplayStats = {
    mode: input.mode ?? 'offline',
    inspect: input.inspect ?? 'composite',
    lookaheadMs: input.lookaheadMs ?? DEFAULT_LOOKAHEAD_MS,
    reconstructionScope: data.reconstruction_scope ?? 'offline',
    supportEncoding: data.support_encoding ?? 'offline-bit2',
    targetTimeS: 0,
    pastCutoffS: 0,
    bufferCutoffS: 0,
    effectiveDelayMs: 0,
    achievedLiftM: 0,
    cachedPhotos: 0,
    cachedBytes: 0,
    draws: 0,
    lastDrawMs: 0,
  };

  let last = NaN,
    lastMode: ReplayMode = input.mode ?? 'offline',
    lastInspect: ReplayInspect = input.inspect ?? 'composite',
    lastLookaheadMs = input.lookaheadMs ?? DEFAULT_LOOKAHEAD_MS,
    wasFollowing = false,
    raised = false;

  const live = {
    camera, controls, frames: 0, stats,
    invalidate() { dirty = true; },
    get settled() {
      const mode = input.mode ?? 'offline';
      const inspect = input.inspect ?? 'composite';
      const lookaheadMs = input.lookaheadMs ?? DEFAULT_LOOKAHEAD_MS;
      if (
        dirty ||
        last !== input.clock() ||
        mode !== lastMode ||
        inspect !== lastInspect ||
        lookaheadMs !== lastLookaheadMs ||
        input.following !== wasFollowing ||
        raised !== input.elevated
      ) return false;
      for (const p of photos.values()) if (!p.image) return false;
      return true;
    },
  };

  const initialPlan = planReplayStep(data, input.clock(), {
    mode: lastMode,
    lookaheadMs: lastLookaheadMs,
    following: input.following,
  });
  const initMax = lastMode === 'past' ? initialPlan.pastMaxIndex : initialPlan.bufferMaxIndex;
  loadPlanWindow(initialPlan.prefetchWindow, initialPlan.requiredIndices, initMax);
  await Promise.all(initialPlan.requiredIndices.map((idx) => photos.get(idx)!.ready));
  if (cancel.signal.aborted) return;

  function draw() {
    if (document.visibilityState !== 'visible' || !root.clientWidth || !root.clientHeight) return;
    const t = input.clock();
    const mode: ReplayMode = input.mode ?? 'offline';
    const inspect: ReplayInspect = input.inspect ?? 'composite';
    const lookaheadMs = input.lookaheadMs ?? DEFAULT_LOOKAHEAD_MS;
    if (
      !dirty &&
      t === last &&
      mode === lastMode &&
      inspect === lastInspect &&
      lookaheadMs === lastLookaheadMs &&
      input.following === wasFollowing &&
      raised === input.elevated
    ) return;

    const plan = planReplayStep(data, t, { mode, lookaheadMs, following: input.following });
    const maxAllowed = mode === 'past' ? plan.pastMaxIndex : plan.bufferMaxIndex;
    loadPlanWindow(plan.prefetchWindow, plan.requiredIndices, maxAllowed);
    for (const idx of plan.requiredIndices) {
      if (!photos.get(idx)?.image) return;
    }

    const drawStart = performance.now();
    if (input.following || !live.frames) follow(plan.poseBracket, mode);
    else achievedLiftM = 0;

    if (mode === 'buffered-fill' || mode === 'buffered-guarded') {
      // Pass 1: strict past view (<= targetTimeS), identical camera pose, lens, and viewport.
      renderResolved(pastRT, plan.pastPass, 'past', null);
      // Pass 2: buffered candidate (<= targetTimeS + lookaheadS), optionally gating future frames to static corroborated pixels.
      const strictCutoff = mode === 'buffered-guarded' ? plan.targetTimeS : null;
      renderResolved(bufRT, plan.bufferPass!, mode, strictCutoff);
      fillComposite.uniforms.inspectMode.value = inspectCode(inspect);
      renderer.setRenderTarget(null);
      renderer.render(fillQuad, camera);
    } else if (mode === 'buffered') {
      renderResolved(null, plan.bufferPass!, 'buffered', null);
    } else if (mode === 'past') {
      renderResolved(null, plan.pastPass, 'past', null);
    } else {
      renderResolved(null, plan.pastPass, 'offline', null);
    }

    live.frames++;
    stats.mode = mode;
    stats.inspect = inspect;
    stats.lookaheadMs = lookaheadMs;
    stats.targetTimeS = plan.targetTimeS;
    stats.pastCutoffS = plan.pastCutoffS;
    stats.bufferCutoffS = plan.bufferCutoffS;
    stats.effectiveDelayMs = plan.effectiveDelayMs;
    stats.achievedLiftM = achievedLiftM;
    stats.cachedPhotos = photos.size;
    stats.cachedBytes = cachedBytes;
    stats.draws = live.frames;
    stats.lastDrawMs = Math.round((performance.now() - drawStart) * 100) / 100;

    dirty = false;
    last = t;
    lastMode = mode;
    lastInspect = inspect;
    lastLookaheadMs = lookaheadMs;
    wasFollowing = input.following;
    raised = input.elevated;
  }
  draw();
  renderer.setAnimationLoop(draw);
  resources.own(() => renderer.setAnimationLoop(null));
  return live;
}
