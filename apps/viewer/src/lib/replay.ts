import * as THREE from 'three';
import type { ReplayFrame, ScanReplay } from '@daycube/schemas';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SceneResources } from './sceneResources';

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
  uniform vec2 viewport;
  void main() {
    vec3 raw = sampleGrid(photoUV);
    // A depth jump at the original pose still has a perfectly good photograph.
    // Keep its colour as a last resort only while the triangle has limited stretch.
    vec2 dx = dFdx(photoUV) * viewport.x, dy = dFdy(photoUV) * viewport.y;
    float area = abs(dx.x * dy.y - dx.y * dy.x);
    bool seam = abs(metres(raw) - axial) > 0.025 + 0.055 * axial;
    if (valid < 0.9999 || metres(raw) <= 0.2 || (seam && (rank > 0.0 || area < 0.03))) discard;
    bool confirmed = raw.b >= 4.0;
    if (rank > 0.0 && !confirmed) discard;
    // Disjoint depth intervals preserve true self-occlusion within each source.
    // Historical surfaces can only appear through holes in the nearer-time layer.
    gl_FragDepth = ((seam ? 3.0 : rank) + gl_FragCoord.z) * 0.25;
    gl_FragColor = vec4(texture2D(photo, photoUV).rgb, seam ? 0.3 : confirmed ? 1.0 : raw.b > 0.0 ? 0.6 : 0.5);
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

export type ReplayInput = { clock: () => number; following: boolean; elevated: boolean };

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
  const layers = Array.from({ length: 3 }, (_, rank) => {
    const material = new THREE.ShaderMaterial({
      vertexShader, fragmentShader, side: THREE.DoubleSide,
      uniforms: {
        atlas: { value: atlas }, size: { value: new THREE.Vector2(width, height) },
        viewport: { value: size },
        tile: { value: new THREE.Vector2() }, lens: { value: new THREE.Vector4() },
        photo: { value: null }, rank: { value: rank },
      },
    });
    const mesh = new THREE.Mesh(sheet, material);
    mesh.frustumCulled = false;
    scene.add(mesh);
    resources.own(() => material.dispose());
    return mesh;
  });
  const a = new THREE.WebGLRenderTarget(), b = new THREE.WebGLRenderTarget();
  resources.own(() => { a.dispose(); b.dispose(); });
  const resolve = new THREE.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }',
    fragmentShader: resolveShader,
    uniforms: { before: { value: a.texture }, after: { value: b.texture }, phase: { value: 0 }, adjacent: { value: 0 } },
    depthTest: false, depthWrite: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), resolve);
  quad.frustumCulled = false;
  resources.own(() => { resolve.dispose(); quad.geometry.dispose(); });
  function resize() {
    const w = Math.max(1, root.clientWidth), h = Math.max(1, root.clientHeight);
    camera.aspect = w / h;
    renderer.setSize(w, h);
    renderer.getDrawingBufferSize(size);
    a.setSize(size.x, size.y);
    b.setSize(size.x, size.y);
    camera.updateProjectionMatrix();
    dirty = true;
  }
  const observer = new ResizeObserver(resize);
  observer.observe(root);
  resources.own(() => observer.disconnect());
  resize();

  // Keep two extra frames on either side of the six visible slots. A seek
  // cancels out-of-window loads. Each texture belongs to one manifest revision.
  const photos = new Map<number, { abort: AbortController; image?: THREE.Texture; ready: Promise<void> }>();
  function drop(i: number) {
    const entry = photos.get(i)!;
    photos.delete(i);
    entry.abort.abort();
    entry.image?.dispose();
  }
  resources.own(() => { for (const i of photos.keys()) drop(i); });
  function loadWindow(left: number) {
    for (const i of photos.keys()) if (i < left - 4 || i > left + 5) drop(i);
    for (let i = Math.max(0, left - 4); i <= Math.min(frames.length - 1, left + 5); i++) {
      if (photos.has(i)) continue;
      const abort = new AbortController();
      const ready = texture(base + String(i).padStart(5, '0') + '.jpg', abort.signal).then((image) => {
        if (abort.signal.aborted) { image.dispose(); return; }
        photos.get(i)!.image = image;
        dirty = true;
      }).catch(() => { if (!abort.signal.aborted) onError(); });
      photos.set(i, { abort, ready });
    }
  }

  const look = new THREE.Vector3(), forward = new THREE.Vector3(), end = new THREE.Vector3();
  function follow(first: ReplayFrame, second: ReplayFrame, k: number) {
    camera.position.fromArray(first.position).lerp(end.fromArray(second.position), k);
    forward.fromArray(first.forward).lerp(end.fromArray(second.forward), k).normalize();
    controls.target.copy(camera.position).addScaledVector(forward, 3);
    const lift = input.elevated ? THREE.MathUtils.lerp(first.lift_m, second.lift_m, k) : 0;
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

  function project(target: THREE.WebGLRenderTarget, index: number, step: number) {
    for (let rank = 0; rank < layers.length; rank++) {
      const i = index + step * rank, f = frames[i], mesh = layers[rank];
      const photo = photos.get(i)?.image;
      mesh.visible = !!photo && Math.abs(f.t - frames[index].t) <= 2;
      if (!mesh.visible) continue;
      mesh.position.fromArray(f.position);
      mesh.up.fromArray(f.up);
      // Mesh.lookAt points local +Z at its target. The source camera looks down -Z.
      mesh.lookAt(look.fromArray(f.forward).negate().add(mesh.position));
      const u = mesh.material.uniforms;
      u.lens.value.set(f.fx, f.fy, f.cx, f.cy);
      u.tile.value.set((i % 8) * width, Math.floor(i / 8) * height);
      u.photo.value = photo;
    }
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
  }

  const live = {
    camera, controls, frames: 0,
    get settled() {
      if (dirty || last !== input.clock()) return false;
      for (const p of photos.values()) if (!p.image) return false;
      return true;
    },
  };
  let last = NaN, left = interval(frames, input.clock()), wasFollowing = false, raised = false;
  loadWindow(left);
  await Promise.all([photos.get(left)!.ready, photos.get(left + 1)!.ready]);
  if (cancel.signal.aborted) return;
  function draw() {
    if (document.visibilityState !== 'visible' || !root.clientWidth || !root.clientHeight) return;
    const t = input.clock();
    if (!dirty && t === last && input.following === wasFollowing && raised === input.elevated) return;
    const next = interval(frames, t);
    if (next !== left) { left = next; loadWindow(left); }
    if (!photos.get(left)?.image || !photos.get(left + 1)?.image) return;
    const first = frames[left], second = frames[left + 1];
    let k = THREE.MathUtils.clamp((t - first.t) / (second.t - first.t), 0, 1);
    if (second.t - first.t > 2) k = k <= 0.5 ? 0 : 1;
    if (input.following || !live.frames) follow(first, second, k);
    const gap = second.t - first.t > 2;
    project(a, gap && k === 1 ? left + 1 : left, -1);
    project(b, gap && k === 0 ? left : left + 1, 1);
    resolve.uniforms.phase.value = k;
    resolve.uniforms.adjacent.value = k > 0 && k < 1 && Math.max(k, 1 - k) * (second.t - first.t) <= 0.8 ? 1 : 0;
    renderer.setRenderTarget(null);
    renderer.render(quad, camera);
    live.frames++;
    dirty = false;
    last = t;
    wasFollowing = input.following;
    raised = input.elevated;
  }
  draw();
  renderer.setAnimationLoop(draw);
  resources.own(() => renderer.setAnimationLoop(null));
  return live;
}
