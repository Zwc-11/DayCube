// WebGL2 4D World Model layer: 5-keyframe photographic textured 3D street frustum ring (replaces coarse
// flat confetti surfels in Live world) + sharp 0.15 m/cell rolling BEV road + color-matched Wan2.1-VACE+LoRA
// diffused BEV + continuous wet-sheen night asphalt horizon + true 3D lofted Quicksilver Tesla Model Y
// + solid electric-blue FSD path carpet + floating double-stroke neon turn chevrons.
import * as THREE from "/three/three.module.js";
import { buildLoftedAutomotiveGeometry } from "./actors.js";
import { BEV_UPSERT_BYTES, DYNAMIC_PT_BYTES, UPSERT_BYTES, rolloutEgoPose, scrollBevRgba } from "./world-protocol.js";

const ASPHALT_VERT = /* glsl */ `
varying vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const ASPHALT_FRAG = /* glsl */ `
uniform vec3 uEgoPos;
uniform vec2 uEgoFwd;
uniform vec3 uHorizonColor;
uniform float uBraking;

varying vec3 vWorldPos;

float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

void main() {
  vec2 rel = vWorldPos.xz - uEgoPos.xz;
  float dist = length(rel);
  float fade = 1.0 - smoothstep(32.0, 122.0, dist);
  if (fade <= 0.005) discard;

  // World-locked micro-grain wet night asphalt (never swims when driving).
  float g1 = hash21(floor(vWorldPos.xz * 7.0));
  float g2 = hash21(floor(vWorldPos.xz * 26.0));
  float grain = 0.88 + 0.12 * (0.65 * g1 + 0.35 * g2);
  vec3 baseAsphalt = vec3(0.052, 0.055, 0.068) * grain;

  vec2 fwd = normalize(uEgoFwd);
  vec2 right = vec2(-fwd.y, fwd.x);
  float ahead = dot(rel, fwd);
  float lat = dot(rel, right);

  // Soft warm-white dual headlight cone illuminating the wet asphalt ahead.
  float coneHalfW = 2.25 + max(0.0, ahead) * 0.38;
  float beamAhead = smoothstep(0.4, 3.6, ahead) * (1.0 - smoothstep(13.0, 34.0, ahead));
  float beamLat = exp(-pow(lat / coneHalfW, 2.0) * 1.85);
  float dualLobe = 0.78 + 0.22 * (exp(-pow((lat - 0.85) / (1.0 + ahead * 0.16), 2.0)) +
                                  exp(-pow((lat + 0.85) / (1.0 + ahead * 0.16), 2.0)));
  vec3 headLit = vec3(0.19, 0.165, 0.125) * beamAhead * beamLat * dualLobe;

  // Broad crimson rear taillight / brake-light wash on wet asphalt behind ego.
  float behind = -ahead;
  float tailBack = smoothstep(1.6, 3.2, behind) * (1.0 - smoothstep(4.6, 12.5, behind));
  float tailLat = exp(-pow(lat / (2.3 + behind * 0.34), 2.0) * 1.45);
  float brakeGain = mix(0.55, 1.02, uBraking);
  vec3 tailLit = vec3(0.60, 0.055, 0.035) * tailBack * tailLat * brakeGain;

  vec3 lit = baseAsphalt + headLit + tailLit;
  vec3 col = mix(uHorizonColor, lit, fade);
  gl_FragColor = vec4(col, fade);
  #include <colorspace_fragment>
}
`;

const FRUSTUM_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorldPos;
void main() {
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const FRUSTUM_FRAG = /* glsl */ `
uniform sampler2D uMap;
uniform vec3 uEgoPos;
uniform vec2 uEgoFwd;
uniform vec3 uHorizonColor;
uniform float uMaxDist;
uniform float uOpacity;
uniform float uNightTint;
uniform float uBraking;
uniform float uMaskOnly;

varying vec2 vUv;
varying vec3 vWorldPos;

void main() {
  if (uMaskOnly > 0.5) {
    gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }
  vec2 rel = vWorldPos.xz - uEgoPos.xz;
  float dist = length(rel);
  float fade = 1.0 - smoothstep(uMaxDist * 0.62, uMaxDist, dist);
  if (fade <= 0.01) discard;

  // Soft vignette fade on frame borders so projected 3D photographic street keyframes blend cleanly.
  float edgeX = smoothstep(0.0, 0.045, vUv.x) * smoothstep(0.0, 0.045, 1.0 - vUv.x);
  float edgeY = smoothstep(0.0, 0.05, vUv.y) * smoothstep(0.0, 0.04, 1.0 - vUv.y);
  float borderA = edgeX * edgeY;
  if (borderA <= 0.02) discard;

  vec3 texRgb = texture2D(uMap, vUv).rgb;
  vec3 col = texRgb;
  if (uNightTint > 0.01) {
    // Preserve sharp photographic detail (windows, crosswalks, trees, curbs) in moody Tesla night lighting.
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 nightBase = mix(col * 0.72, vec3(luma * 0.68) * vec3(0.95, 0.97, 1.06), 0.12);
    col = mix(col, nightBase, uNightTint);

    vec2 fwd = normalize(uEgoFwd);
    vec2 right = vec2(-fwd.y, fwd.x);
    float ahead = dot(rel, fwd);
    float lat = dot(rel, right);
    float beam = smoothstep(0.4, 3.6, ahead) * (1.0 - smoothstep(14.0, 36.0, ahead))
               * exp(-pow(lat / (2.5 + max(0.0, ahead) * 0.36), 2.0) * 1.65);
    float tail = smoothstep(1.4, 3.0, -ahead) * (1.0 - smoothstep(4.5, 11.5, -ahead))
               * exp(-pow(lat / (2.4 + max(0.0, -ahead) * 0.32), 2.0) * 1.45)
               * mix(0.42, 0.85, uBraking);
    col += col * vec3(0.40, 0.35, 0.25) * beam + vec3(0.045, 0.038, 0.026) * beam;
    col += vec3(0.38, 0.035, 0.022) * tail;
  }

  col = mix(uHorizonColor, col, 0.18 + 0.82 * fade);
  gl_FragColor = vec4(col, borderA * fade * uOpacity);
  #include <colorspace_fragment>
}
`;

const BEV_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorldPos;
void main() {
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const BEV_FRAG = /* glsl */ `
uniform sampler2D uMap;
uniform vec3 uEgoPos;
uniform vec2 uEgoFwd;
uniform float uMaxDist;
uniform vec3 uHorizonColor;
uniform float uOpacity;
uniform float uMaskOnly;
uniform float uTexel;
uniform float uNightTint;
uniform float uBraking;

varying vec2 vUv;
varying vec3 vWorldPos;

void main() {
  vec4 tex = texture2D(uMap, vUv);
  if (tex.a < 0.04) discard;
  if (uMaskOnly > 0.5) {
    gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }

  float aL = texture2D(uMap, vUv + vec2(-uTexel * 2.5, 0.0)).a;
  float aR = texture2D(uMap, vUv + vec2(uTexel * 2.5, 0.0)).a;
  float aU = texture2D(uMap, vUv + vec2(0.0, uTexel * 2.5)).a;
  float aD = texture2D(uMap, vUv + vec2(0.0, -uTexel * 2.5)).a;
  float featherA = smoothstep(0.10, 0.88, 0.42 * tex.a + 0.145 * (aL + aR + aU + aD));

  vec2 rel = vWorldPos.xz - uEgoPos.xz;
  float dist = length(rel);
  float fade = 1.0 - smoothstep(uMaxDist * 0.50, uMaxDist, dist);
  if (fade <= 0.01) discard;

  vec3 roadRgb = tex.rgb;
  if (uNightTint > 0.01) {
    float luma = dot(roadRgb, vec3(0.299, 0.587, 0.114));
    vec3 moody = mix(roadRgb * 0.66, vec3(luma * 0.64) * vec3(0.95, 0.97, 1.05), 0.16);
    roadRgb = mix(roadRgb, moody, uNightTint);

    vec2 fwd = normalize(uEgoFwd);
    vec2 right = vec2(-fwd.y, fwd.x);
    float ahead = dot(rel, fwd);
    float lat = dot(rel, right);
    float beam = smoothstep(0.4, 3.6, ahead) * (1.0 - smoothstep(13.0, 34.0, ahead))
               * exp(-pow(lat / (2.35 + max(0.0, ahead) * 0.38), 2.0) * 1.85);
    float tail = smoothstep(1.6, 3.2, -ahead) * (1.0 - smoothstep(4.6, 12.0, -ahead))
               * exp(-pow(lat / (2.3 + max(0.0, -ahead) * 0.34), 2.0) * 1.45)
               * mix(0.42, 0.85, uBraking);
    roadRgb += roadRgb * vec3(0.36, 0.32, 0.23) * beam + vec3(0.052, 0.045, 0.032) * beam;
    roadRgb += vec3(0.44, 0.04, 0.025) * tail;
  }

  vec3 col = mix(uHorizonColor, roadRgb, 0.20 + 0.80 * fade);
  gl_FragColor = vec4(col, featherA * fade * uOpacity);
  #include <colorspace_fragment>
}
`;

const SURFEL_VERT = /* glsl */ `
attribute vec4 aPosRad;
attribute vec4 aNormFlags;
attribute vec4 aColorAlpha;

varying vec2 vUv;
varying vec3 vColor;
varying float vAlpha;
varying float vFade;
varying float vHeadGlow;

uniform vec3 uEgoPos;
uniform vec2 uEgoFwd;
uniform float uMaxDist;

void main() {
  float rad = aPosRad.w;
  if (rad <= 0.0001 || aColorAlpha.a <= 0.01) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vColor = vec3(0.0);
    vAlpha = 0.0;
    vFade = 0.0;
    vHeadGlow = 0.0;
    return;
  }
  vec3 center = aPosRad.xyz;
  vec3 n = normalize(aNormFlags.xyz + vec3(0.0, 0.0001, 0.0));
  vec3 refAxis = abs(n.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 tangentU = normalize(cross(refAxis, n));
  vec3 tangentV = cross(n, tangentU);
  float scale = rad * 1.48;
  vec3 worldPos = center + (tangentU * position.x + tangentV * position.y) * scale;
  vec2 rel = worldPos.xz - uEgoPos.xz;
  float dist = length(worldPos - uEgoPos);
  vFade = 1.0 - smoothstep(uMaxDist * 0.56, uMaxDist, dist);

  vec2 fwd = normalize(uEgoFwd);
  vec2 right = vec2(-fwd.y, fwd.x);
  float ahead = dot(rel, fwd);
  float lat = abs(dot(rel, right));
  vHeadGlow = smoothstep(1.0, 4.0, ahead) * (1.0 - smoothstep(14.0, 32.0, ahead))
            * exp(-pow(lat / (4.2 + max(0.0, ahead) * 0.28), 2.0));

  vUv = position.xy;
  vColor = aColorAlpha.rgb;
  vAlpha = aColorAlpha.a;
  gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
`;

const SURFEL_FRAG = /* glsl */ `
varying vec2 vUv;
varying vec3 vColor;
varying float vAlpha;
varying float vFade;
varying float vHeadGlow;

uniform vec3 uHorizonColor;
uniform float uMaskOnly;
uniform float uNightTint;

void main() {
  float r2 = dot(vUv, vUv);
  if (r2 > 1.0 || vFade <= 0.01) discard;
  float kernel = exp(-1.8 * r2);
  if (kernel * vAlpha < 0.24) discard;
  if (uMaskOnly > 0.5) {
    gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }
  vec3 base = vColor;
  if (uNightTint > 0.01) {
    vec3 lit = base * (0.52 + 0.54 * vHeadGlow) + vec3(0.08, 0.068, 0.04) * vHeadGlow;
    base = mix(base, lit, uNightTint);
  }
  vec3 col = mix(uHorizonColor, base, 0.16 + 0.84 * vFade);
  gl_FragColor = vec4(col, 1.0);
}
`;

const DYN_VERT = /* glsl */ `
attribute vec4 aPosRad;
attribute vec4 aColorAlpha;

varying vec2 vUv;
varying vec3 vColor;
varying float vAlpha;

void main() {
  float rad = aPosRad.w;
  if (rad <= 0.0001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vColor = vec3(0.0);
    vAlpha = 0.0;
    return;
  }
  vec4 mvCenter = modelViewMatrix * vec4(aPosRad.xyz, 1.0);
  mvCenter.xy += position.xy * (rad * 1.45);
  vUv = position.xy;
  vColor = aColorAlpha.rgb;
  vAlpha = aColorAlpha.a;
  gl_Position = projectionMatrix * mvCenter;
}
`;

const DYN_FRAG = /* glsl */ `
varying vec2 vUv;
varying vec3 vColor;
varying float vAlpha;
uniform float uMaskOnly;

void main() {
  float r2 = dot(vUv, vUv);
  if (r2 > 1.0) discard;
  float k = exp(-2.0 * r2);
  if (k < 0.18) discard;
  if (uMaskOnly > 0.5) {
    gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }
  gl_FragColor = vec4(vColor, k * vAlpha);
}
`;

const RIBBON_VERT = /* glsl */ `
attribute vec2 aRibbonUv;
varying vec2 vRuv;
void main() {
  vRuv = aRibbonUv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const RIBBON_FRAG = /* glsl */ `
varying vec2 vRuv;
uniform float uPhase;
void main() {
  float lat = abs(vRuv.x * 2.0 - 1.0);
  float body = 1.0 - smoothstep(0.82, 1.0, lat);
  float edgeHighlight = smoothstep(0.68, 0.90, lat) * (1.0 - smoothstep(0.90, 1.0, lat));
  float nearFade = smoothstep(0.0, 0.04, vRuv.y);
  float farFade = 1.0 - smoothstep(0.62, 1.0, vRuv.y);
  float flow = 0.94 + 0.06 * sin(vRuv.y * 14.0 - uPhase * 5.0);

  vec3 teslaBlue = vec3(0.04, 0.54, 1.0);
  vec3 brightCenter = vec3(0.16, 0.68, 1.0);
  vec3 col = mix(teslaBlue, brightCenter, (1.0 - lat) * 0.45 + edgeHighlight * 0.55) * flow;
  float alpha = body * nearFade * farFade * 0.88;
  if (alpha < 0.01) discard;
  gl_FragColor = vec4(col, alpha);
}
`;

function createUnitQuadInstanced(capacity) {
  const geo = new THREE.InstancedBufferGeometry();
  const quad = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
  geo.setAttribute("position", new THREE.BufferAttribute(quad, 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  geo.instanceCount = capacity;
  return geo;
}

function createEgoWarmBeamTexture() {
  const c = document.createElement("canvas");
  c.width = 192;
  c.height = 256;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, 192, 256);
  for (const [cx, rx] of [
    [76, 56],
    [116, 56],
  ]) {
    ctx.save();
    ctx.translate(cx, 138);
    ctx.scale(rx / 118, 1.0);
    const g = ctx.createRadialGradient(0, 88, 6, 0, 12, 118);
    g.addColorStop(0.0, "rgba(255, 246, 218, 0.72)");
    g.addColorStop(0.32, "rgba(255, 234, 188, 0.30)");
    g.addColorStop(0.68, "rgba(255, 218, 158, 0.08)");
    g.addColorStop(1.0, "rgba(255, 210, 148, 0.0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 12, 118, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function createRadialGlowCanvas(stops) {
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(48, 48, 2, 48, 48, 46);
  for (const [offset, rgba] of stops) g.addColorStop(offset, rgba);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 96, 96);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

/**
 * 5-slot GPU ring buffer of world-locked photographic 3D street frustum meshes.
 * Slot 0 always holds the live current-frame static-masked depth mesh textured with the full-res video frame;
 * Slots 1..4 snapshot persistent world-space keyframes as ego drives, replacing coarse confetti surfels.
 */
function createPhotographicFrustumRing(slotCount = 5, horizonHex = 0x07070c) {
  const group = new THREE.Group();
  const maxCols = 196;
  const maxRows = 128;
  const maxVerts = maxCols * maxRows;
  const maxIndices = (maxCols - 1) * (maxRows - 1) * 6;
  const texW = 480;
  const texH = 224;

  const sharedUniforms = {
    uEgoPos: new THREE.Vector3(),
    uEgoFwd: new THREE.Vector2(0, -1),
    uHorizonColor: new THREE.Color(horizonHex),
    uBraking: { value: 0.0 },
    uNightTint: { value: 0.62 },
    uMaskOnly: { value: 0.0 },
  };

  const slots = Array.from({ length: slotCount }, (_, idx) => {
    const canvas = document.createElement("canvas");
    canvas.width = texW;
    canvas.height = texH;
    const ctx = canvas.getContext("2d", { alpha: false });
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;

    const positions = new Float32Array(maxVerts * 3);
    const uvs = new Float32Array(maxVerts * 2);
    const indices = new Uint32Array(maxIndices);
    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage);
    const uvAttr = new THREE.BufferAttribute(uvs, 2).setUsage(THREE.DynamicDrawUsage);
    const idxAttr = new THREE.BufferAttribute(indices, 1).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", posAttr);
    geo.setAttribute("uv", uvAttr);
    geo.setIndex(idxAttr);
    geo.setDrawRange(0, 0);

    const mat = new THREE.ShaderMaterial({
      vertexShader: FRUSTUM_VERT,
      fragmentShader: FRUSTUM_FRAG,
      uniforms: {
        uMap: { value: tex },
        uEgoPos: { value: sharedUniforms.uEgoPos },
        uEgoFwd: { value: sharedUniforms.uEgoFwd },
        uHorizonColor: { value: sharedUniforms.uHorizonColor },
        uMaxDist: { value: 48.0 },
        uOpacity: { value: idx === 0 ? 0.98 : 0.88 },
        uNightTint: sharedUniforms.uNightTint,
        uBraking: sharedUniforms.uBraking,
        uMaskOnly: sharedUniforms.uMaskOnly,
      },
      transparent: true,
      depthWrite: true,
      depthTest: true,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.visible = false;
    mesh.renderOrder = idx === 0 ? 1 : 0;
    group.add(mesh);

    return {
      canvas,
      ctx,
      tex,
      positions,
      uvs,
      indices,
      geo,
      posAttr,
      uvAttr,
      idxAttr,
      mat,
      mesh,
      active: false,
      poseX: 0,
      poseZ: 0,
      poseYaw: 0,
      cols: 0,
      rows: 0,
    };
  });

  let nextKeySlot = 1;
  let lastKeyX = 1e9;
  let lastKeyZ = 1e9;
  let lastKeyYaw = 0;
  let hasAny = false;

  function writeSlot(slot, meshMeta, cm, colorSource) {
    const w = Math.min(meshMeta.width, maxCols);
    const h = Math.min(meshMeta.height, maxRows);
    if (w < 4 || h < 4 || cm.length < meshMeta.width * meshMeta.height) return false;
    const c2w = meshMeta.c2w; // 12 floats row-major [r00,r01,r02,tx, r10,r11,r12,ty, r20,r21,r22,tz]
    const r00 = c2w[0], r01 = c2w[1], r02 = c2w[2], tx = c2w[3];
    const r10 = c2w[4], r11 = c2w[5], r12 = c2w[6], ty = c2w[7];
    const r20 = c2w[8], r21 = c2w[9], r22 = c2w[10], tz = c2w[11];

    const focal = w / (2 * Math.tan(THREE.MathUtils.degToRad((meshMeta.hfov_deg || 75) / 2)));
    const cx = (w - 1) * 0.5;
    const cy = (h - 1) * 0.5;
    const srcW = meshMeta.width;
    const pos = slot.positions;
    const uvs = slot.uvs;
    const idx = slot.indices;
    const uvDirty = slot.cols !== w || slot.rows !== h;

    // Back-project static pixels straight into world space via c2w_gl; invalid/masked pixels carry z=0.
    for (let y = 0; y < h; y++) {
      const rowOff = y * srcW;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const z = cm[rowOff + x] * 0.01;
        if (z > 0.05) {
          const px = ((x - cx) * z) / focal;
          const py = ((cy - y) * z) / focal;
          const pz = -z;
          pos[i * 3] = r00 * px + r01 * py + r02 * pz + tx;
          pos[i * 3 + 1] = r10 * px + r11 * py + r12 * pz + ty;
          pos[i * 3 + 2] = r20 * px + r21 * py + r22 * pz + tz;
        } else {
          pos[i * 3] = 0;
          pos[i * 3 + 1] = -999;
          pos[i * 3 + 2] = 0;
        }
        if (uvDirty) {
          uvs[i * 2] = (x + 0.5) / w;
          uvs[i * 2 + 1] = 1 - (y + 0.5) / h;
        }
      }
    }

    let cursor = 0;
    function tri(a, b, c) {
      const za = cm[Math.floor(a / w) * srcW + (a % w)] * 0.01;
      const zb = cm[Math.floor(b / w) * srcW + (b % w)] * 0.01;
      const zc = cm[Math.floor(c / w) * srcW + (c % w)] * 0.01;
      const near = Math.min(za, zb, zc);
      if (near <= 0.05) return;
      const far = Math.max(za, zb, zc);
      // Tear triangles strictly at depth jumps so poles/trees/curbs never rubber-stretch across voids.
      if (far - near <= Math.max(0.45, near * 0.14)) {
        idx[cursor++] = a;
        idx[cursor++] = b;
        idx[cursor++] = c;
      }
    }
    for (let y = 1; y < h; y++) {
      for (let x = 1; x < w; x++) {
        const i = y * w + x;
        tri(i - w - 1, i - 1, i);
        tri(i - w - 1, i, i - w);
      }
    }

    slot.cols = w;
    slot.rows = h;
    slot.ctx.drawImage(colorSource, 0, 0, texW, texH);
    slot.tex.needsUpdate = true;
    slot.posAttr.needsUpdate = true;
    if (uvDirty) slot.uvAttr.needsUpdate = true;
    slot.idxAttr.needsUpdate = true;
    slot.geo.setDrawRange(0, cursor);
    slot.active = cursor > 0;
    slot.mesh.visible = slot.active;
    slot.poseX = tx;
    slot.poseZ = tz;
    slot.poseYaw = Math.atan2(r02, r22);
    return slot.active;
  }

  function update(meshMeta, cm, colorSource) {
    const ok = writeSlot(slots[0], meshMeta, cm, colorSource);
    if (!ok) return false;
    hasAny = true;

    // Live-only mode (slotCount === 1) skips persistent uncarved slots so stale sky walls never block driving.
    if (slotCount <= 1) return true;

    const tx = meshMeta.c2w[3];
    const tz = meshMeta.c2w[11];
    const yaw = Math.atan2(meshMeta.c2w[2], meshMeta.c2w[10]);
    const distMoved = Math.hypot(tx - lastKeyX, tz - lastKeyZ);
    const yawDiff = Math.abs(Math.atan2(Math.sin(yaw - lastKeyYaw), Math.cos(yaw - lastKeyYaw)));
    if (distMoved >= 2.4 || yawDiff >= 0.18) {
      writeSlot(slots[nextKeySlot], meshMeta, cm, colorSource);
      nextKeySlot = 1 + (nextKeySlot % (slotCount - 1));
      lastKeyX = tx;
      lastKeyZ = tz;
      lastKeyYaw = yaw;
    }

    // Evict stale world keyframes that are far behind the ego car (> 28 m).
    const fx = -meshMeta.c2w[2];
    const fz = -meshMeta.c2w[10];
    for (let s = 1; s < slotCount; s++) {
      const slot = slots[s];
      if (!slot.active) continue;
      const along = (slot.poseX - tx) * fx + (slot.poseZ - tz) * fz;
      const d = Math.hypot(slot.poseX - tx, slot.poseZ - tz);
      if (d > 42 || along < -26) {
        slot.active = false;
        slot.mesh.visible = false;
        slot.geo.setDrawRange(0, 0);
      }
    }
    return true;
  }

  function clear() {
    hasAny = false;
    nextKeySlot = 1;
    lastKeyX = 1e9;
    lastKeyZ = 1e9;
    lastKeyYaw = 0;
    for (const slot of slots) {
      slot.active = false;
      slot.mesh.visible = false;
      slot.geo.setDrawRange(0, 0);
    }
  }

  return {
    group,
    sharedUniforms,
    update,
    clear,
    hasActive: () => hasAny,
    setVisible(show) {
      group.visible = show;
    },
    dispose() {
      for (const slot of slots) {
        slot.tex.dispose();
        slot.geo.dispose();
        slot.mat.dispose();
      }
    },
  };
}

function createEgoCar() {
  // True multi-station 3D lofted Quicksilver Metallic Tesla Model Y Juniper matching Elon's FSD V15 video.
  const group = new THREE.Group();
  const chassisMat = new THREE.MeshPhysicalMaterial({
    color: 0x7a8494, // Legible Quicksilver metallic grey that gleams cleanly under night streetlights!
    roughness: 0.20,
    metalness: 0.78,
    clearcoat: 1.0,
    clearcoatRoughness: 0.06,
    envMapIntensity: 1.75,
  });
  const cabinMat = new THREE.MeshPhysicalMaterial({
    color: 0x101722,
    roughness: 0.05,
    metalness: 0.94,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    envMapIntensity: 1.95,
  });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x1a1e26, roughness: 0.48, metalness: 0.35 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x111317, roughness: 0.88, metalness: 0.06 });
  const rimMat = new THREE.MeshPhysicalMaterial({
    color: 0xe2e8f2,
    roughness: 0.14,
    metalness: 0.94,
    clearcoat: 0.85,
    envMapIntensity: 1.7,
  });
  const headMat = new THREE.MeshBasicMaterial({ color: 0xfffdf2, toneMapped: false });
  const tailMat = new THREE.MeshBasicMaterial({ color: 0xff1e16, toneMapped: false });

  const shadowTex = createRadialGlowCanvas([
    [0.0, "rgba(0,0,0,0.96)"],
    [0.54, "rgba(0,0,0,0.62)"],
    [1.0, "rgba(0,0,0,0)"],
  ]);
  const brakeTex = createRadialGlowCanvas([
    [0.0, "rgba(255,34,20,0.96)"],
    [0.32, "rgba(255,24,14,0.52)"],
    [0.68, "rgba(215,16,10,0.18)"],
    [1.0, "rgba(180,10,8,0)"],
  ]);
  const beamTex = createEgoWarmBeamTexture();
  const textures = [shadowTex, brakeTex, beamTex];

  const shadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
  });
  const beamMat = new THREE.MeshBasicMaterial({
    map: beamTex,
    color: 0xfff0cc,
    transparent: true,
    opacity: 0.26,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  const brakeGlowMat = new THREE.MeshBasicMaterial({
    map: brakeTex,
    color: 0xff2416,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });

  // Sculpted 3D lofted Model Y lower metallic body with tapered nose, crowned hood, flared rear haunches.
  const bodyGeo = buildLoftedAutomotiveGeometry([
    { z: -0.50, yBot: 0.18, yTop: 0.36, wBot: 0.36, wMid: 0.41, wTop: 0.36, crown: 0.03 },
    { z: -0.42, yBot: 0.15, yTop: 0.49, wBot: 0.45, wMid: 0.49, wTop: 0.44, crown: 0.045 },
    { z: -0.22, yBot: 0.14, yTop: 0.56, wBot: 0.47, wMid: 0.50, wTop: 0.46, crown: 0.035 },
    { z: 0.22, yBot: 0.14, yTop: 0.60, wBot: 0.47, wMid: 0.50, wTop: 0.47, crown: 0.025 },
    { z: 0.42, yBot: 0.17, yTop: 0.61, wBot: 0.46, wMid: 0.50, wTop: 0.45, crown: 0.02 },
    { z: 0.50, yBot: 0.22, yTop: 0.52, wBot: 0.39, wMid: 0.44, wTop: 0.39, crown: 0.015 },
  ]);
  const body = new THREE.Mesh(bodyGeo, chassisMat);
  body.scale.set(1.94, 0.92, 4.72);
  body.position.set(0, 0.18, 0.35);

  // Sweeping panoramic glass cabin with strong inward tumblehome & fastback rear glass.
  const cabinGeo = buildLoftedAutomotiveGeometry([
    { z: -0.26, yBot: 0.0, yTop: 0.08, wBot: 0.42, wMid: 0.40, wTop: 0.36, crown: 0.02 },
    { z: -0.06, yBot: 0.0, yTop: 0.92, wBot: 0.43, wMid: 0.38, wTop: 0.31, crown: 0.07 },
    { z: 0.18, yBot: 0.0, yTop: 0.94, wBot: 0.43, wMid: 0.38, wTop: 0.30, crown: 0.06 },
    { z: 0.38, yBot: 0.0, yTop: 0.46, wBot: 0.41, wMid: 0.37, wTop: 0.31, crown: 0.03 },
    { z: 0.47, yBot: 0.0, yTop: 0.08, wBot: 0.38, wMid: 0.36, wTop: 0.32, crown: 0.01 },
  ]);
  const cabin = new THREE.Mesh(cabinGeo, cabinMat);
  cabin.scale.set(1.74, 0.68, 3.05);
  cabin.position.set(0, 0.92, 0.42);

  // Sculpted side mirrors + rear lower bumper diffuser + inset rear trunk accent.
  const mirrorGeo = new THREE.BoxGeometry(0.18, 0.10, 0.18);
  const mirrorL = new THREE.Mesh(mirrorGeo, chassisMat);
  mirrorL.position.set(-1.02, 0.96, -0.35);
  const mirrorR = new THREE.Mesh(mirrorGeo, chassisMat);
  mirrorR.position.set(1.02, 0.96, -0.35);

  const diffuser = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.18, 0.14), trimMat);
  diffuser.position.set(0, 0.32, 2.66);

  // 4 sculpted tires + gleaming silver spoked alloy rims.
  const tireGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.25, 22);
  tireGeo.rotateZ(Math.PI / 2);
  const rimGeo = new THREE.CylinderGeometry(0.25, 0.25, 0.265, 16);
  rimGeo.rotateZ(Math.PI / 2);
  const wheelGroups = [];
  for (const sx of [-0.90, 0.90]) {
    for (const sz of [-1.06, 1.72]) {
      const wg = new THREE.Group();
      wg.position.set(sx, 0.36, sz);
      wg.add(new THREE.Mesh(tireGeo, tireMat), new THREE.Mesh(rimGeo, rimMat));
      group.add(wg);
      wheelGroups.push(wg);
    }
  }

  // Signature Juniper full-width crisp white front LED lightbar + glowing crimson rear tail lightbar.
  const lightBarFront = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.06, 0.08), headMat);
  lightBarFront.position.set(0, 0.66, -1.96);
  const lightBarRear = new THREE.Mesh(new THREE.BoxGeometry(1.58, 0.072, 0.08), tailMat);
  lightBarRear.position.set(0, 0.90, 2.66);
  const rearHalo = new THREE.Mesh(new THREE.PlaneGeometry(2.25, 0.68), brakeGlowMat);
  rearHalo.position.set(0, 0.90, 2.74);
  rearHalo.renderOrder = 4;

  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(3.15, 6.3), shadowMat);
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(0, 0.025, 0.35);
  shadow.renderOrder = 2;

  const beam = new THREE.Mesh(new THREE.PlaneGeometry(8.8, 21.5), beamMat);
  beam.rotation.x = -Math.PI / 2;
  beam.position.set(0, 0.042, -12.7);
  beam.renderOrder = 3;

  const brakePool = new THREE.Mesh(new THREE.PlaneGeometry(5.6, 6.2), brakeGlowMat);
  brakePool.rotation.x = -Math.PI / 2;
  brakePool.position.set(0, 0.044, 5.20);
  brakePool.renderOrder = 3;

  group.add(shadow, beam, brakePool, body, cabin, mirrorL, mirrorR, diffuser, lightBarFront, lightBarRear, rearHalo);

  let wheelSpin = 0;
  return {
    group,
    setState(braking, speedMps = 0, dtS = 0.016) {
      brakeGlowMat.opacity = braking ? 0.90 : 0.62;
      brakePool.scale.set(braking ? 1.22 : 1.0, braking ? 1.26 : 1.0, 1);
      if (speedMps > 0.2) {
        wheelSpin -= (speedMps * dtS) / 0.36;
        for (const wg of wheelGroups) wg.rotation.x = wheelSpin;
      }
    },
    dispose() {
      for (const t of textures) t.dispose();
      const geos = new Set();
      const mats = new Set();
      group.traverse((node) => {
        if (node.isMesh) {
          geos.add(node.geometry);
          mats.add(node.material);
        }
      });
      geos.forEach((g) => g.dispose());
      mats.forEach((m) => m.dispose());
    },
  };
}

function createTurnChevrons(count = 5) {
  function makeChevronOutline(offsetX = 0, scale = 1) {
    const s = new THREE.Shape();
    s.moveTo((-0.44 + offsetX) * scale, -0.62 * scale);
    s.lineTo((0.12 + offsetX) * scale, 0.0);
    s.lineTo((-0.44 + offsetX) * scale, 0.62 * scale);
    s.lineTo((-0.24 + offsetX) * scale, 0.62 * scale);
    s.lineTo((0.34 + offsetX) * scale, 0.0);
    s.lineTo((-0.24 + offsetX) * scale, -0.62 * scale);
    s.closePath();
    return s;
  }
  const outerGeo = new THREE.ShapeGeometry(makeChevronOutline(0, 1.0));
  const innerGeo = new THREE.ShapeGeometry(makeChevronOutline(-0.26, 0.72));
  const mat = new THREE.MeshBasicMaterial({
    color: 0x38b8ff,
    transparent: true,
    opacity: 0.82,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  const outerMesh = new THREE.InstancedMesh(outerGeo, mat, count);
  const innerMesh = new THREE.InstancedMesh(innerGeo, mat, count);
  for (const m of [outerMesh, innerMesh]) {
    m.frustumCulled = false;
    m.count = 0;
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.renderOrder = 6;
  }
  const container = new THREE.Group();
  container.add(outerMesh, innerMesh);

  const dummy = new THREE.Object3D();
  const c = new THREE.Color();
  function update(egoPos, egoYaw, groundY, speedMps, yawRateRps, phase) {
    if (Math.abs(yawRateRps) < 0.06 || speedMps < 1.3) {
      outerMesh.count = innerMesh.count = 0;
      return;
    }
    const turnLeft = yawRateRps > 0;
    const effSpeed = Math.max(8.0, speedMps);
    const stepBase = (phase * 0.45) % 1;
    let placed = 0;
    for (let i = 0; i < count; i++) {
      const frac = (i + stepBase) / count;
      const p = rolloutEgoPose(egoPos, egoYaw, effSpeed, yawRateRps, 0.9 + frac * 2.4);
      dummy.position.set(p.x, groundY + 4.2 + frac * 0.3, p.z);
      dummy.rotation.set(0, egoYaw + (turnLeft ? Math.PI : 0), 0);
      const sc = 1.25 - frac * 0.55;
      dummy.scale.set(sc, sc, 1);
      dummy.updateMatrix();
      outerMesh.setMatrixAt(placed, dummy.matrix);
      innerMesh.setMatrixAt(placed, dummy.matrix);
      const pulse = 0.48 + 0.52 * Math.sin(frac * Math.PI);
      c.setRGB(0.22 * pulse, 0.72 * pulse, 1.0 * pulse);
      outerMesh.setColorAt(placed, c);
      innerMesh.setColorAt(placed, c);
      placed++;
    }
    outerMesh.count = innerMesh.count = placed;
    outerMesh.instanceMatrix.needsUpdate = innerMesh.instanceMatrix.needsUpdate = true;
    if (outerMesh.instanceColor) outerMesh.instanceColor.needsUpdate = true;
    if (innerMesh.instanceColor) innerMesh.instanceColor.needsUpdate = true;
  }

  return {
    mesh: container,
    update,
    dispose() {
      outerMesh.dispose();
      innerMesh.dispose();
      outerGeo.dispose();
      innerGeo.dispose();
      mat.dispose();
    },
  };
}

function createCurvedDriveRibbon(segments = 24) {
  const verts = new Float32Array((segments + 1) * 2 * 3);
  const uvs = new Float32Array((segments + 1) * 2 * 2);
  const idx = [];
  for (let i = 0; i < segments; i++) {
    const a = i * 2;
    idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
  }
  for (let i = 0; i <= segments; i++) {
    const v = i / segments;
    uvs[i * 4] = 0;
    uvs[i * 4 + 1] = v;
    uvs[i * 4 + 2] = 1;
    uvs[i * 4 + 3] = v;
  }
  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(verts, 3).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute("position", posAttr);
  geo.setAttribute("aRibbonUv", new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(idx);
  const mat = new THREE.ShaderMaterial({
    vertexShader: RIBBON_VERT,
    fragmentShader: RIBBON_FRAG,
    uniforms: { uPhase: { value: 0 } },
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 4;

  function update(egoPos, egoYaw, groundY, speedMps, yawRateRps, phase = 0) {
    const halfW = 0.88;
    const effSpeed = Math.max(7.2, speedMps);
    const totalS = 3.2;
    const startOffset = 2.05;
    const y = groundY + 0.055;
    for (let i = 0; i <= segments; i++) {
      const frac = i / segments;
      const t = startOffset / effSpeed + frac * totalS;
      const p = rolloutEgoPose(egoPos, egoYaw, effSpeed, yawRateRps, t);
      const rx = Math.cos(p.yaw) * halfW;
      const rz = -Math.sin(p.yaw) * halfW;
      const base = i * 6;
      verts[base] = p.x - rx;
      verts[base + 1] = y;
      verts[base + 2] = p.z - rz;
      verts[base + 3] = p.x + rx;
      verts[base + 4] = y;
      verts[base + 5] = p.z + rz;
    }
    mat.uniforms.uPhase.value = phase;
    posAttr.needsUpdate = true;
  }

  return {
    mesh,
    update,
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

export function createWorldLayer({
  maxSurfels = 36000,
  maxDynamic = 3000,
  maxTrail = 240,
  bevSize = 320,
  bevCellM = 0.15,
} = {}) {
  const group = new THREE.Group();
  const horizonHex = 0x07070c;

  // 0. Continuous world-locked wet-sheen night asphalt horizon plane.
  const asphaltGeo = new THREE.PlaneGeometry(260, 260);
  asphaltGeo.rotateX(-Math.PI / 2);
  const asphaltMat = new THREE.ShaderMaterial({
    vertexShader: ASPHALT_VERT,
    fragmentShader: ASPHALT_FRAG,
    uniforms: {
      uEgoPos: { value: new THREE.Vector3() },
      uEgoFwd: { value: new THREE.Vector2(0, -1) },
      uHorizonColor: { value: new THREE.Color(horizonHex) },
      uBraking: { value: 0.0 },
    },
    transparent: true,
    depthWrite: false,
  });
  const asphaltMesh = new THREE.Mesh(asphaltGeo, asphaltMat);
  asphaltMesh.frustumCulled = false;
  asphaltMesh.renderOrder = -1;
  group.add(asphaltMesh);

  // 1A. Continuous rolling egocentric OBSERVED BEV road-texture plane.
  let currentBevSize = bevSize;
  let currentBevCellM = bevCellM;
  let bevRgba = new Uint8Array(bevSize * bevSize * 4);
  let bevScratch = new Uint8Array(bevSize * bevSize * 4);
  let bevTex = new THREE.DataTexture(bevRgba, bevSize, bevSize, THREE.RGBAFormat);
  bevTex.colorSpace = THREE.SRGBColorSpace;
  bevTex.magFilter = THREE.LinearFilter;
  bevTex.minFilter = THREE.LinearFilter;
  bevTex.generateMipmaps = false;
  bevTex.flipY = true;
  bevTex.needsUpdate = true;

  const bevSpan = bevSize * bevCellM;
  const bevGeo = new THREE.PlaneGeometry(bevSpan, bevSpan);
  bevGeo.rotateX(-Math.PI / 2);
  const bevMat = new THREE.ShaderMaterial({
    vertexShader: BEV_VERT,
    fragmentShader: BEV_FRAG,
    uniforms: {
      uMap: { value: bevTex },
      uEgoPos: { value: new THREE.Vector3() },
      uEgoFwd: { value: new THREE.Vector2(0, -1) },
      uMaxDist: { value: 50.0 },
      uHorizonColor: { value: new THREE.Color(horizonHex) },
      uOpacity: { value: 1.0 },
      uMaskOnly: { value: 0.0 },
      uTexel: { value: 1.0 / bevSize },
      uNightTint: { value: 0.68 },
      uBraking: { value: 0.0 },
    },
    transparent: true,
    depthWrite: true,
  });
  const bevMesh = new THREE.Mesh(bevGeo, bevMat);
  bevMesh.frustumCulled = false;
  bevMesh.renderOrder = 1;
  group.add(bevMesh);

  // 1B. Separate world-locked color-matched Wan2.1-VACE+LoRA DIFFUSION BEV completion plane.
  let diffSize = bevSize;
  let diffRgba = new Uint8Array(bevSize * bevSize * 4);
  let diffTex = new THREE.DataTexture(diffRgba, bevSize, bevSize, THREE.RGBAFormat);
  diffTex.colorSpace = THREE.SRGBColorSpace;
  diffTex.magFilter = THREE.LinearFilter;
  diffTex.minFilter = THREE.LinearFilter;
  diffTex.generateMipmaps = false;
  diffTex.flipY = true;
  diffTex.needsUpdate = true;

  const diffGeo = new THREE.PlaneGeometry(bevSpan, bevSpan);
  diffGeo.rotateX(-Math.PI / 2);
  const diffMat = new THREE.ShaderMaterial({
    vertexShader: BEV_VERT,
    fragmentShader: BEV_FRAG,
    uniforms: {
      uMap: { value: diffTex },
      uEgoPos: { value: new THREE.Vector3() },
      uEgoFwd: { value: new THREE.Vector2(0, -1) },
      uMaxDist: { value: 46.0 },
      uHorizonColor: { value: new THREE.Color(horizonHex) },
      uOpacity: { value: 0.90 },
      uMaskOnly: { value: 0.0 },
      uTexel: { value: 1.0 / bevSize },
      uNightTint: { value: 0.72 },
      uBraking: { value: 0.0 },
    },
    transparent: true,
    depthWrite: false,
  });
  const diffMesh = new THREE.Mesh(diffGeo, diffMat);
  diffMesh.frustumCulled = false;
  diffMesh.visible = false;
  diffMesh.renderOrder = 0;
  group.add(diffMesh);
  let hasDiffusionBev = false;
  let showDiffusionBev = true;
  let observedOnlyMode = false;

  // 1C. Live photographic textured 3D roadside frustum (crisp buildings/trees/barriers, zero stale sky walls).
  const photoRing = createPhotographicFrustumRing(1, horizonHex);
  group.add(photoRing.group);

  // 2. Rolling 3D structural surfel pool (shown in Observed-Only inspection & VACE mask capture, hidden when
  //    the photographic 3D street frustum mesh is active in Live world so buildings/trees stay photographic!).
  const posRad = new Float32Array(maxSurfels * 4);
  const normFlags = new Float32Array(maxSurfels * 4);
  const colorAlpha = new Float32Array(maxSurfels * 4);
  const surfelGeo = createUnitQuadInstanced(maxSurfels);
  const posRadAttr = new THREE.InstancedBufferAttribute(posRad, 4).setUsage(THREE.DynamicDrawUsage);
  const normFlagsAttr = new THREE.InstancedBufferAttribute(normFlags, 4).setUsage(THREE.DynamicDrawUsage);
  const colorAlphaAttr = new THREE.InstancedBufferAttribute(colorAlpha, 4).setUsage(THREE.DynamicDrawUsage);
  surfelGeo.setAttribute("aPosRad", posRadAttr);
  surfelGeo.setAttribute("aNormFlags", normFlagsAttr);
  surfelGeo.setAttribute("aColorAlpha", colorAlphaAttr);

  const surfelMat = new THREE.ShaderMaterial({
    vertexShader: SURFEL_VERT,
    fragmentShader: SURFEL_FRAG,
    uniforms: {
      uEgoPos: { value: new THREE.Vector3() },
      uEgoFwd: { value: new THREE.Vector2(0, -1) },
      uMaxDist: { value: 58.0 },
      uHorizonColor: { value: new THREE.Color(horizonHex) },
      uMaskOnly: { value: 0.0 },
      uNightTint: { value: 0.72 },
    },
    side: THREE.DoubleSide,
    transparent: false,
    depthWrite: true,
    depthTest: true,
  });
  const surfelMesh = new THREE.Mesh(surfelGeo, surfelMat);
  surfelMesh.frustumCulled = false;
  group.add(surfelMesh);

  // 3. Ephemeral current-frame observed dynamic splats (shown in Observed-Only mode).
  const dynPosRad = new Float32Array(maxDynamic * 4);
  const dynColorAlpha = new Float32Array(maxDynamic * 4);
  const dynGeo = createUnitQuadInstanced(0);
  const dynPosAttr = new THREE.InstancedBufferAttribute(dynPosRad, 4).setUsage(THREE.DynamicDrawUsage);
  const dynColorAttr = new THREE.InstancedBufferAttribute(dynColorAlpha, 4).setUsage(THREE.DynamicDrawUsage);
  dynGeo.setAttribute("aPosRad", dynPosAttr);
  dynGeo.setAttribute("aColorAlpha", dynColorAttr);
  const dynMat = new THREE.ShaderMaterial({
    vertexShader: DYN_VERT,
    fragmentShader: DYN_FRAG,
    uniforms: { uMaskOnly: { value: 0.0 } },
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: true,
    depthTest: true,
  });
  const dynMesh = new THREE.Mesh(dynGeo, dynMat);
  dynMesh.frustumCulled = false;
  dynMesh.visible = false;
  group.add(dynMesh);

  // 4. Per-actor 2.5s predicted future trajectory ribbons.
  const maxPredVerts = 24 * 6 * 2;
  const predPos = new Float32Array(maxPredVerts * 3);
  const predCol = new Float32Array(maxPredVerts * 3);
  const predGeo = new THREE.BufferGeometry();
  const predPosAttr = new THREE.BufferAttribute(predPos, 3).setUsage(THREE.DynamicDrawUsage);
  const predColAttr = new THREE.BufferAttribute(predCol, 3).setUsage(THREE.DynamicDrawUsage);
  predGeo.setAttribute("position", predPosAttr);
  predGeo.setAttribute("color", predColAttr);
  predGeo.setDrawRange(0, 0);
  const predLines = new THREE.LineSegments(
    predGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.56 }),
  );
  predLines.frustumCulled = false;
  group.add(predLines);

  // 5. Ego trajectory breadcrumb line (shown only in Observed-Only inspection mode).
  const trailBuf = new Float32Array(maxTrail * 3);
  const trailGeo = new THREE.BufferGeometry();
  const trailAttr = new THREE.BufferAttribute(trailBuf, 3).setUsage(THREE.DynamicDrawUsage);
  trailGeo.setAttribute("position", trailAttr);
  trailGeo.setDrawRange(0, 0);
  const trailLine = new THREE.Line(
    trailGeo,
    new THREE.LineBasicMaterial({ color: 0x3ba8ff, transparent: true, opacity: 0.55 }),
  );
  trailLine.frustumCulled = false;
  trailLine.visible = false;
  group.add(trailLine);
  let trailCount = 0;

  // 6. True 3D lofted Quicksilver Tesla Model Y + vivid blue FSD path carpet + floating double-stroke chevrons.
  const egoCar = createEgoCar();
  const driveRibbon = createCurvedDriveRibbon(24);
  const turnChevrons = createTurnChevrons(5);
  group.add(egoCar.group, driveRibbon.mesh, turnChevrons.mesh);

  const fwdVec = new THREE.Vector3();
  let lastGroundY = -1.55;
  let prevUpdateMs = 0;

  function syncStructureVisibility() {
    const usePhoto = !observedOnlyMode && photoRing.hasActive();
    photoRing.setVisible(usePhoto);
    surfelMesh.visible = !usePhoto;
  }

  function resizeBevIfNeeded(size, cellM) {
    if (size === currentBevSize && Math.abs(cellM - currentBevCellM) < 1e-6) return;
    currentBevSize = size;
    currentBevCellM = cellM;
    bevRgba = new Uint8Array(size * size * 4);
    bevScratch = new Uint8Array(size * size * 4);
    bevTex.dispose();
    bevTex = new THREE.DataTexture(bevRgba, size, size, THREE.RGBAFormat);
    bevTex.colorSpace = THREE.SRGBColorSpace;
    bevTex.magFilter = THREE.LinearFilter;
    bevTex.minFilter = THREE.LinearFilter;
    bevTex.generateMipmaps = false;
    bevTex.flipY = true;
    bevMat.uniforms.uMap.value = bevTex;
    bevMat.uniforms.uTexel.value = 1.0 / size;
    const span = size * cellM;
    bevMesh.geometry.dispose();
    const g = new THREE.PlaneGeometry(span, span);
    g.rotateX(-Math.PI / 2);
    bevMesh.geometry = g;
  }

  function applyDiffusionBev(rgbaBytes, meta) {
    const size = meta.size ?? currentBevSize;
    const cellM = meta.cell_m ?? currentBevCellM;
    const span = size * cellM;
    if (size !== diffSize || Math.abs(diffMesh.geometry.parameters.width - span) > 1e-3) {
      diffSize = size;
      diffRgba = new Uint8Array(size * size * 4);
      diffTex.dispose();
      diffTex = new THREE.DataTexture(diffRgba, size, size, THREE.RGBAFormat);
      diffTex.colorSpace = THREE.SRGBColorSpace;
      diffTex.magFilter = THREE.LinearFilter;
      diffTex.minFilter = THREE.LinearFilter;
      diffTex.generateMipmaps = false;
      diffTex.flipY = true;
      diffMat.uniforms.uMap.value = diffTex;
      diffMat.uniforms.uTexel.value = 1.0 / size;
      diffMesh.geometry.dispose();
      const g = new THREE.PlaneGeometry(span, span);
      g.rotateX(-Math.PI / 2);
      diffMesh.geometry = g;
    }
    if (rgbaBytes.byteLength !== diffRgba.byteLength) return;
    diffRgba.set(rgbaBytes);
    diffTex.needsUpdate = true;
    const halfSpan = span / 2;
    diffMesh.position.set((meta.origin_x ?? 0) + halfSpan, lastGroundY - 0.025, (meta.origin_z ?? 0) + halfSpan);
    hasDiffusionBev = true;
    diffMesh.visible = showDiffusionBev;
  }

  function clearDiffusionBev() {
    diffRgba.fill(0);
    diffTex.needsUpdate = true;
    hasDiffusionBev = false;
    diffMesh.visible = false;
  }

  function clear() {
    for (let i = 0; i < maxSurfels; i++) posRad[i * 4 + 3] = 0;
    posRadAttr.needsUpdate = true;
    bevRgba.fill(0);
    bevTex.needsUpdate = true;
    clearDiffusionBev();
    photoRing.clear();
    dynGeo.instanceCount = 0;
    predGeo.setDrawRange(0, 0);
    trailCount = 0;
    trailGeo.setDrawRange(0, 0);
    syncStructureVisibility();
  }

  function updateLiveMesh(meshMeta, cm, colorSource) {
    if (photoRing.update(meshMeta, cm, colorSource)) {
      syncStructureVisibility();
    }
  }

  function applyDelta(delta, meta) {
    if (meta.reset) clear();
    lastGroundY = meta.ego.ground_y;
    const {
      view,
      upsertsCount,
      evictedCount,
      dynamicCount,
      bevCount,
      upsertsOffset,
      evictedOffset,
      dynamicOffset,
      bevOffset,
    } = delta;
    let touchedPos = meta.reset;
    let touchedNorm = false;
    let touchedColor = false;

    for (let i = 0; i < evictedCount; i++) {
      const slot = view.getUint32(evictedOffset + i * 4, true);
      if (slot < maxSurfels) {
        posRad[slot * 4 + 3] = 0;
        touchedPos = true;
      }
    }

    for (let i = 0; i < upsertsCount; i++) {
      const base = upsertsOffset + i * UPSERT_BYTES;
      const slot = view.getUint32(base, true);
      if (slot >= maxSurfels) continue;
      const p4 = slot * 4;
      posRad[p4] = view.getFloat32(base + 4, true);
      posRad[p4 + 1] = view.getFloat32(base + 8, true);
      posRad[p4 + 2] = view.getFloat32(base + 12, true);
      posRad[p4 + 3] = view.getFloat32(base + 16, true);
      normFlags[p4] = view.getInt8(base + 20) / 127;
      normFlags[p4 + 1] = view.getInt8(base + 21) / 127;
      normFlags[p4 + 2] = view.getInt8(base + 22) / 127;
      normFlags[p4 + 3] = view.getUint8(base + 23) & 1;
      colorAlpha[p4] = view.getUint8(base + 24) / 255;
      colorAlpha[p4 + 1] = view.getUint8(base + 25) / 255;
      colorAlpha[p4 + 2] = view.getUint8(base + 26) / 255;
      colorAlpha[p4 + 3] = view.getUint8(base + 27) / 255;
      touchedPos = touchedNorm = touchedColor = true;
    }

    if (touchedPos) posRadAttr.needsUpdate = true;
    if (touchedNorm) normFlagsAttr.needsUpdate = true;
    if (touchedColor) colorAlphaAttr.needsUpdate = true;

    if (meta.bev) {
      resizeBevIfNeeded(meta.bev.size, meta.bev.cell_m);
      let bevDirty = meta.reset;
      if (!meta.reset && (meta.bev.shift_x !== 0 || meta.bev.shift_z !== 0)) {
        scrollBevRgba(bevRgba, bevScratch, currentBevSize, meta.bev.shift_x, meta.bev.shift_z);
        bevDirty = true;
      }
      const totalCells = currentBevSize * currentBevSize;
      for (let i = 0; i < bevCount; i++) {
        const base = bevOffset + i * BEV_UPSERT_BYTES;
        const cell = view.getUint32(base, true);
        if (cell >= totalCells) continue;
        const p4 = cell * 4;
        bevRgba[p4] = view.getUint8(base + 4);
        bevRgba[p4 + 1] = view.getUint8(base + 5);
        bevRgba[p4 + 2] = view.getUint8(base + 6);
        bevRgba[p4 + 3] = view.getUint8(base + 7);
        bevDirty = true;
      }
      if (bevDirty) bevTex.needsUpdate = true;
      const halfSpan = (meta.bev.size * meta.bev.cell_m) / 2;
      bevMesh.position.set(meta.bev.origin_x + halfSpan, meta.ego.ground_y - 0.015, meta.bev.origin_z + halfSpan);
      if (hasDiffusionBev) diffMesh.position.y = meta.ego.ground_y - 0.025;
    }

    const nDyn = Math.min(dynamicCount, maxDynamic);
    for (let i = 0; i < nDyn; i++) {
      const base = dynamicOffset + i * DYNAMIC_PT_BYTES;
      const p4 = i * 4;
      dynPosRad[p4] = view.getFloat32(base, true);
      dynPosRad[p4 + 1] = view.getFloat32(base + 4, true);
      dynPosRad[p4 + 2] = view.getFloat32(base + 8, true);
      dynPosRad[p4 + 3] = view.getFloat32(base + 12, true);
      dynColorAlpha[p4] = view.getUint8(base + 16) / 255;
      dynColorAlpha[p4 + 1] = view.getUint8(base + 17) / 255;
      dynColorAlpha[p4 + 2] = view.getUint8(base + 18) / 255;
      dynColorAlpha[p4 + 3] = view.getUint8(base + 19) / 255;
    }
    dynGeo.instanceCount = nDyn;
    if (nDyn > 0) {
      dynPosAttr.needsUpdate = true;
      dynColorAttr.needsUpdate = true;
    }
  }

  function updateEgo(ego, showAvatar, showPaths, rolloutS = 0, nowMs = 0) {
    const [ex, ey, ez] = ego.position;
    const r = ego.rotation;
    fwdVec.set(-r[2], -r[5], -r[8]);
    if (fwdVec.lengthSq() < 1e-6) fwdVec.set(0, 0, -1);
    else fwdVec.normalize();
    const baseYaw = Math.atan2(-fwdVec.x, -fwdVec.z);
    const rolled =
      rolloutS > 0
        ? rolloutEgoPose(ego.position, baseYaw, ego.speed_mps, ego.yaw_rate_rps ?? 0, rolloutS)
        : { x: ex, z: ez, yaw: baseYaw };

    const fx = -Math.sin(rolled.yaw);
    const fz = -Math.cos(rolled.yaw);
    const braking = ego.motion_state === "stationary" || ego.speed_mps < 0.8;
    const brakeVal = braking ? 1.0 : 0.0;

    asphaltMesh.position.set(rolled.x, ego.ground_y - 0.036, rolled.z);
    asphaltMat.uniforms.uEgoPos.value.set(rolled.x, ey, rolled.z);
    asphaltMat.uniforms.uEgoFwd.value.set(fx, fz);
    asphaltMat.uniforms.uBraking.value = brakeVal;

    photoRing.sharedUniforms.uEgoPos.set(rolled.x, ey, rolled.z);
    photoRing.sharedUniforms.uEgoFwd.set(fx, fz);
    photoRing.sharedUniforms.uBraking.value = brakeVal;

    surfelMat.uniforms.uEgoPos.value.set(rolled.x, ey, rolled.z);
    surfelMat.uniforms.uEgoFwd.value.set(fx, fz);
    bevMat.uniforms.uEgoPos.value.set(rolled.x, ey, rolled.z);
    bevMat.uniforms.uEgoFwd.value.set(fx, fz);
    bevMat.uniforms.uBraking.value = brakeVal;
    diffMat.uniforms.uEgoPos.value.set(rolled.x, ey, rolled.z);
    diffMat.uniforms.uEgoFwd.value.set(fx, fz);
    diffMat.uniforms.uBraking.value = brakeVal;

    const dtS = prevUpdateMs > 0 ? Math.min(0.1, Math.max(0.001, (nowMs - prevUpdateMs) * 0.001)) : 0.016;
    prevUpdateMs = nowMs;

    egoCar.group.position.set(rolled.x, ego.ground_y, rolled.z);
    egoCar.group.rotation.set(0, rolled.yaw, 0);
    egoCar.setState(braking, ego.speed_mps ?? 0, dtS);
    egoCar.group.visible = showAvatar;

    const phase = nowMs * 0.001;
    driveRibbon.mesh.visible = showAvatar && showPaths;
    turnChevrons.mesh.visible = showAvatar && showPaths;
    if (driveRibbon.mesh.visible) {
      driveRibbon.update([rolled.x, ey, rolled.z], rolled.yaw, ego.ground_y, ego.speed_mps, ego.yaw_rate_rps ?? 0, phase);
      turnChevrons.update([rolled.x, ey, rolled.z], rolled.yaw, ego.ground_y, ego.speed_mps, ego.yaw_rate_rps ?? 0, phase);
    }

    if (rolloutS === 0) {
      const ty = ego.ground_y + 0.08;
      if (
        trailCount === 0 ||
        Math.hypot(ex - trailBuf[(trailCount - 1) * 3], ez - trailBuf[(trailCount - 1) * 3 + 2]) >= 0.35
      ) {
        if (trailCount < maxTrail) {
          trailBuf[trailCount * 3] = ex;
          trailBuf[trailCount * 3 + 1] = ty;
          trailBuf[trailCount * 3 + 2] = ez;
          trailCount++;
        } else {
          trailBuf.copyWithin(0, 3);
          trailBuf[(maxTrail - 1) * 3] = ex;
          trailBuf[(maxTrail - 1) * 3 + 1] = ty;
          trailBuf[(maxTrail - 1) * 3 + 2] = ez;
        }
        trailGeo.setDrawRange(0, trailCount);
        trailAttr.needsUpdate = true;
      }
    }
  }

  function updatePredictions(actors, groundY, showPaths) {
    predLines.visible = showPaths;
    if (!showPaths) return;
    let cursor = 0;
    const y = groundY + 0.12;
    for (const actor of actors) {
      if (!actor.dynamic || !actor.future || !actor.future.length || actor.opacity < 0.25) continue;
      const highRisk = (actor.risk ?? 0) >= 0.45;
      const cr = highRisk ? 1.0 : 0.24;
      const cg = highRisk ? 0.32 : 0.72;
      const cb = highRisk ? 0.20 : 1.0;
      let px = actor.position[0];
      let pz = actor.position[2];
      for (const wp of actor.future) {
        if (cursor + 2 > maxPredVerts) break;
        const b0 = cursor * 3;
        predPos[b0] = px;
        predPos[b0 + 1] = y;
        predPos[b0 + 2] = pz;
        predCol[b0] = cr;
        predCol[b0 + 1] = cg;
        predCol[b0 + 2] = cb;
        const b1 = (cursor + 1) * 3;
        predPos[b1] = wp[0];
        predPos[b1 + 1] = y;
        predPos[b1 + 2] = wp[1];
        predCol[b1] = cr * 0.55;
        predCol[b1 + 1] = cg * 0.55;
        predCol[b1 + 2] = cb * 0.55;
        cursor += 2;
        px = wp[0];
        pz = wp[1];
      }
    }
    predGeo.setDrawRange(0, cursor);
    if (cursor > 0) {
      predPosAttr.needsUpdate = true;
      predColAttr.needsUpdate = true;
    }
  }

  function setShowObservedDynamic(show) {
    observedOnlyMode = Boolean(show);
    dynMesh.visible = observedOnlyMode;
    asphaltMesh.visible = !observedOnlyMode;
    trailLine.visible = observedOnlyMode;
    const night = observedOnlyMode ? 0.0 : 0.68;
    bevMat.uniforms.uNightTint.value = night;
    surfelMat.uniforms.uNightTint.value = night;
    photoRing.sharedUniforms.uNightTint.value = observedOnlyMode ? 0.0 : 0.55;
    syncStructureVisibility();
  }

  function setShowDiffusionBev(show) {
    showDiffusionBev = Boolean(show);
    diffMesh.visible = showDiffusionBev && hasDiffusionBev;
  }

  let savedOverlayState = null;
  function setMaskCaptureMode(on, pureObservedPass = false) {
    const flag = on ? 1.0 : 0.0;
    bevMat.uniforms.uMaskOnly.value = flag;
    surfelMat.uniforms.uMaskOnly.value = flag;
    dynMat.uniforms.uMaskOnly.value = flag;
    photoRing.sharedUniforms.uMaskOnly.value = flag;
    if (on || pureObservedPass) {
      if (!savedOverlayState) {
        savedOverlayState = {
          asphalt: asphaltMesh.visible,
          diff: diffMesh.visible,
          pred: predLines.visible,
          trail: trailLine.visible,
          ribbon: driveRibbon.mesh.visible,
          chevrons: turnChevrons.mesh.visible,
          ego: egoCar.group.visible,
          bevTint: bevMat.uniforms.uNightTint.value,
          surfelTint: surfelMat.uniforms.uNightTint.value,
          photoTint: photoRing.sharedUniforms.uNightTint.value,
        };
      }
      asphaltMesh.visible = false;
      diffMesh.visible = false;
      predLines.visible = false;
      trailLine.visible = false;
      driveRibbon.mesh.visible = false;
      turnChevrons.mesh.visible = false;
      egoCar.group.visible = false;
      bevMat.uniforms.uNightTint.value = 0.0;
      surfelMat.uniforms.uNightTint.value = 0.0;
      photoRing.sharedUniforms.uNightTint.value = 0.0;
      syncStructureVisibility();
    } else if (savedOverlayState) {
      asphaltMesh.visible = savedOverlayState.asphalt;
      diffMesh.visible = showDiffusionBev && hasDiffusionBev;
      predLines.visible = savedOverlayState.pred;
      trailLine.visible = savedOverlayState.trail;
      driveRibbon.mesh.visible = savedOverlayState.ribbon;
      turnChevrons.mesh.visible = savedOverlayState.chevrons;
      egoCar.group.visible = savedOverlayState.ego;
      bevMat.uniforms.uNightTint.value = savedOverlayState.bevTint;
      surfelMat.uniforms.uNightTint.value = savedOverlayState.surfelTint;
      photoRing.sharedUniforms.uNightTint.value = savedOverlayState.photoTint;
      savedOverlayState = null;
      syncStructureVisibility();
    }
  }

  return {
    group,
    clear,
    clearDiffusionBev,
    applyDelta,
    applyDiffusionBev,
    updateLiveMesh,
    updateEgo,
    updatePredictions,
    setShowObservedDynamic,
    setShowDiffusionBev,
    setMaskCaptureMode,
    dispose() {
      asphaltMesh.geometry.dispose();
      asphaltMat.dispose();
      bevMesh.geometry.dispose();
      bevMat.dispose();
      bevTex.dispose();
      diffMesh.geometry.dispose();
      diffMat.dispose();
      diffTex.dispose();
      photoRing.dispose();
      surfelGeo.dispose();
      surfelMat.dispose();
      dynGeo.dispose();
      dynMat.dispose();
      predGeo.dispose();
      predLines.material.dispose();
      trailGeo.dispose();
      trailLine.material.dispose();
      egoCar.dispose();
      driveRibbon.dispose();
      turnChevrons.dispose();
    },
  };
}
