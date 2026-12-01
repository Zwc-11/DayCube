// True multi-station lofted 3D automotive models + roadside cantilever traffic-light gantries.
// Replaces flat 2D ExtrudeGeometry blocks with tapered 3D sculpted hoods, tumblehome glass cabins,
// flared fenders, side mirrors, alloy rims, warm soft headlights, and crimson taillight asphalt washes.
import * as THREE from "/three/three.module.js";

/**
 * Build a smooth closed 3D automotive body/cabin mesh by lofting contoured cross-section stations
 * along Z (-0.5 front .. +0.5 rear). Unlike ExtrudeGeometry, each station varies smoothly in width,
 * bottom clearance, shoulder flare, inward window tumblehome, and roof/hood crown across X.
 */
export function buildLoftedAutomotiveGeometry(stations) {
  // 10-point symmetric cross-section ring (counter-clockwise looking down +Z):
  // bottom-left, sill-left, fender-left, shoulder-left, crown-left, crown-right, shoulder-right, fender-right, sill-right, bottom-right.
  const ringPts = 10;
  const positions = [];
  const indices = [];

  function pushRing(st) {
    const { z, yBot, yTop, wBot, wMid, wTop, crown = 0.04 } = st;
    const h = Math.max(1e-4, yTop - yBot);
    const ySill = yBot + h * 0.16;
    const yFend = yBot + h * 0.56;
    const yShld = yTop - h * 0.08;
    const yCrwn = yTop + crown;
    const pts = [
      [-wBot * 0.84, yBot],
      [-wBot, ySill],
      [-wMid, yFend],
      [-wTop, yShld],
      [-wTop * 0.52, yCrwn],
      [wTop * 0.52, yCrwn],
      [wTop, yShld],
      [wMid, yFend],
      [wBot, ySill],
      [wBot * 0.84, yBot],
    ];
    for (const [x, y] of pts) positions.push(x, y, z);
  }

  for (const st of stations) pushRing(st);

  // Side skin quads between consecutive stations.
  for (let s = 0; s < stations.length - 1; s++) {
    const a0 = s * ringPts;
    const b0 = (s + 1) * ringPts;
    for (let i = 0; i < ringPts; i++) {
      const ni = (i + 1) % ringPts;
      indices.push(a0 + i, a0 + ni, b0 + ni);
      indices.push(a0 + i, b0 + ni, b0 + i);
    }
  }

  // Front cap (station 0) and rear cap (last station).
  const first = stations[0];
  const frontCenter = positions.length / 3;
  positions.push(0, (first.yBot + first.yTop) * 0.5, first.z);
  for (let i = 0; i < ringPts; i++) {
    const ni = (i + 1) % ringPts;
    indices.push(frontCenter, ni, i);
  }

  const last = stations[stations.length - 1];
  const lastBase = (stations.length - 1) * ringPts;
  const rearCenter = positions.length / 3;
  positions.push(0, (last.yBot + last.yTop) * 0.5, last.z);
  for (let i = 0; i < ringPts; i++) {
    const ni = (i + 1) % ringPts;
    indices.push(rearCenter, lastBase + i, lastBase + ni);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeBoundingBox();
  const box = geo.boundingBox;
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  geo.translate(-center.x, -box.min.y, -center.z);
  geo.scale(1 / Math.max(1e-4, size.x), 1 / Math.max(1e-4, size.y), 1 / Math.max(1e-4, size.z));
  geo.computeVertexNormals();
  return geo;
}

function buildLoftedSedanBody() {
  return buildLoftedAutomotiveGeometry([
    { z: -0.50, yBot: 0.16, yTop: 0.36, wBot: 0.36, wMid: 0.41, wTop: 0.37, crown: 0.02 },
    { z: -0.44, yBot: 0.14, yTop: 0.47, wBot: 0.44, wMid: 0.48, wTop: 0.44, crown: 0.04 },
    { z: -0.22, yBot: 0.13, yTop: 0.56, wBot: 0.47, wMid: 0.50, wTop: 0.46, crown: 0.03 },
    { z: 0.24, yBot: 0.13, yTop: 0.59, wBot: 0.47, wMid: 0.50, wTop: 0.47, crown: 0.02 },
    { z: 0.43, yBot: 0.16, yTop: 0.58, wBot: 0.45, wMid: 0.49, wTop: 0.44, crown: 0.02 },
    { z: 0.50, yBot: 0.20, yTop: 0.50, wBot: 0.38, wMid: 0.43, wTop: 0.38, crown: 0.01 },
  ]);
}

function buildLoftedSedanCabin() {
  // Strong automotive tumblehome (inward-tapered side windows & swept fastback roof).
  return buildLoftedAutomotiveGeometry([
    { z: -0.25, yBot: 0.0, yTop: 0.08, wBot: 0.42, wMid: 0.41, wTop: 0.37, crown: 0.02 },
    { z: -0.06, yBot: 0.0, yTop: 0.94, wBot: 0.43, wMid: 0.39, wTop: 0.32, crown: 0.06 },
    { z: 0.18, yBot: 0.0, yTop: 0.92, wBot: 0.43, wMid: 0.39, wTop: 0.31, crown: 0.05 },
    { z: 0.37, yBot: 0.0, yTop: 0.48, wBot: 0.41, wMid: 0.38, wTop: 0.32, crown: 0.03 },
    { z: 0.45, yBot: 0.0, yTop: 0.08, wBot: 0.39, wMid: 0.37, wTop: 0.33, crown: 0.01 },
  ]);
}

function buildLoftedSuvBody() {
  // Sculpted Jeep/SUV body with muscular fenders & tall beltline.
  return buildLoftedAutomotiveGeometry([
    { z: -0.50, yBot: 0.19, yTop: 0.48, wBot: 0.40, wMid: 0.45, wTop: 0.41, crown: 0.02 },
    { z: -0.42, yBot: 0.17, yTop: 0.57, wBot: 0.46, wMid: 0.50, wTop: 0.46, crown: 0.03 },
    { z: -0.20, yBot: 0.16, yTop: 0.62, wBot: 0.48, wMid: 0.50, wTop: 0.47, crown: 0.02 },
    { z: 0.42, yBot: 0.16, yTop: 0.63, wBot: 0.48, wMid: 0.50, wTop: 0.47, crown: 0.02 },
    { z: 0.50, yBot: 0.20, yTop: 0.58, wBot: 0.43, wMid: 0.46, wTop: 0.43, crown: 0.01 },
  ]);
}

function buildLoftedSuvCabin() {
  return buildLoftedAutomotiveGeometry([
    { z: -0.22, yBot: 0.0, yTop: 0.12, wBot: 0.44, wMid: 0.43, wTop: 0.40, crown: 0.01 },
    { z: -0.10, yBot: 0.0, yTop: 0.96, wBot: 0.45, wMid: 0.42, wTop: 0.36, crown: 0.04 },
    { z: 0.36, yBot: 0.0, yTop: 0.95, wBot: 0.45, wMid: 0.42, wTop: 0.36, crown: 0.04 },
    { z: 0.46, yBot: 0.0, yTop: 0.24, wBot: 0.43, wMid: 0.41, wTop: 0.37, crown: 0.01 },
  ]);
}

function buildLoftedPickupBody() {
  // American crew-cab pickup with contoured front hood, upright cab, and sculpted cargo bed.
  return buildLoftedAutomotiveGeometry([
    { z: -0.50, yBot: 0.19, yTop: 0.48, wBot: 0.41, wMid: 0.46, wTop: 0.42, crown: 0.02 },
    { z: -0.42, yBot: 0.17, yTop: 0.55, wBot: 0.47, wMid: 0.50, wTop: 0.46, crown: 0.03 },
    { z: -0.20, yBot: 0.16, yTop: 0.59, wBot: 0.48, wMid: 0.50, wTop: 0.47, crown: 0.02 },
    { z: -0.10, yBot: 0.16, yTop: 0.95, wBot: 0.48, wMid: 0.49, wTop: 0.40, crown: 0.04 },
    { z: 0.10, yBot: 0.16, yTop: 0.95, wBot: 0.48, wMid: 0.49, wTop: 0.40, crown: 0.04 },
    { z: 0.13, yBot: 0.16, yTop: 0.58, wBot: 0.48, wMid: 0.50, wTop: 0.47, crown: 0.01 },
    { z: 0.47, yBot: 0.17, yTop: 0.57, wBot: 0.47, wMid: 0.50, wTop: 0.46, crown: 0.01 },
    { z: 0.50, yBot: 0.20, yTop: 0.53, wBot: 0.43, wMid: 0.46, wTop: 0.43, crown: 0.01 },
  ]);
}

function buildLoftedVanBody() {
  return buildLoftedAutomotiveGeometry([
    { z: -0.50, yBot: 0.16, yTop: 0.50, wBot: 0.42, wMid: 0.47, wTop: 0.42, crown: 0.02 },
    { z: -0.40, yBot: 0.15, yTop: 0.94, wBot: 0.48, wMid: 0.50, wTop: 0.44, crown: 0.04 },
    { z: 0.44, yBot: 0.15, yTop: 0.95, wBot: 0.48, wMid: 0.50, wTop: 0.45, crown: 0.04 },
    { z: 0.50, yBot: 0.18, yTop: 0.88, wBot: 0.45, wMid: 0.48, wTop: 0.43, crown: 0.02 },
  ]);
}

function createRadialTexture(stops) {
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

function createWarmHeadlightBeamTexture() {
  // Pure soft radial dual-headlamp wash with zero hard polygon or canvas edges.
  const c = document.createElement("canvas");
  c.width = 160;
  c.height = 192;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, 160, 192);
  for (const cx of [62, 98]) {
    ctx.save();
    ctx.translate(cx, 102);
    ctx.scale(0.46, 1.0);
    const g = ctx.createRadialGradient(0, 66, 5, 0, 8, 86);
    g.addColorStop(0.0, "rgba(255, 246, 218, 0.72)");
    g.addColorStop(0.34, "rgba(255, 232, 186, 0.28)");
    g.addColorStop(0.70, "rgba(255, 214, 152, 0.08)");
    g.addColorStop(1.0, "rgba(255, 205, 145, 0.0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 8, 86, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

export function createActors(capacity = 24) {
  const group = new THREE.Group();
  const transform = new THREE.Object3D();
  const localPos = new THREE.Vector3();
  const rotQ = new THREE.Quaternion();
  const upAxis = new THREE.Vector3(0, 1, 0);
  const tmpColor = new THREE.Color();

  const shadowTex = createRadialTexture([
    [0.0, "rgba(0,0,0,0.95)"],
    [0.52, "rgba(0,0,0,0.58)"],
    [1.0, "rgba(0,0,0,0)"],
  ]);
  const brakeWashTex = createRadialTexture([
    [0.0, "rgba(255,34,20,0.92)"],
    [0.32, "rgba(255,24,14,0.48)"],
    [0.68, "rgba(210,16,10,0.16)"],
    [1.0, "rgba(180,10,8,0)"],
  ]);
  const haloTex = createRadialTexture([
    [0.0, "rgba(255,255,255,1.0)"],
    [0.24, "rgba(255,255,255,0.62)"],
    [0.62, "rgba(255,255,255,0.16)"],
    [1.0, "rgba(255,255,255,0)"],
  ]);
  const beamTex = createWarmHeadlightBeamTexture();
  const textures = [shadowTex, brakeWashTex, haloTex, beamTex];

  function batchClearcoat(geometry, baseColor, maxCount = capacity, roughness = 0.22, metalness = 0.72, clearcoat = 1.0) {
    const mat = new THREE.MeshPhysicalMaterial({
      color: baseColor,
      roughness,
      metalness,
      clearcoat,
      clearcoatRoughness: 0.08,
      envMapIntensity: 1.65,
    });
    const mesh = new THREE.InstancedMesh(geometry, mat, maxCount);
    mesh.frustumCulled = false;
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < maxCount; i++) mesh.setColorAt(i, tmpColor.setHex(0xffffff));
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    group.add(mesh);
    return mesh;
  }

  function batchMatte(geometry, baseColor, maxCount = capacity, roughness = 0.78, metalness = 0.16) {
    const mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      roughness,
      metalness,
      envMapIntensity: 0.95,
    });
    const mesh = new THREE.InstancedMesh(geometry, mat, maxCount);
    mesh.frustumCulled = false;
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < maxCount; i++) mesh.setColorAt(i, tmpColor.setHex(0xffffff));
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    group.add(mesh);
    return mesh;
  }

  function batchEmissive(
    geometry,
    baseColor,
    maxCount = capacity * 2,
    { opacity = 1, map = null, additive = false } = {},
  ) {
    const mat = new THREE.MeshBasicMaterial({
      color: baseColor,
      map,
      transparent: opacity < 1 || Boolean(map) || additive,
      opacity,
      depthWrite: !additive && !map && opacity >= 1,
      blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      side: map ? THREE.DoubleSide : THREE.FrontSide,
      toneMapped: false,
    });
    const mesh = new THREE.InstancedMesh(geometry, mat, maxCount);
    mesh.frustumCulled = false;
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < maxCount; i++) mesh.setColorAt(i, tmpColor.setHex(0xffffff));
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    group.add(mesh);
    return mesh;
  }

  const sedanBody = batchClearcoat(buildLoftedSedanBody(), 0xffffff, capacity, 0.21, 0.74, 1.0);
  const sedanGlass = batchClearcoat(buildLoftedSedanCabin(), 0x16202e, capacity, 0.06, 0.92, 1.0);
  const suvBody = batchClearcoat(buildLoftedSuvBody(), 0xffffff, capacity, 0.24, 0.68, 0.95);
  const suvGlass = batchClearcoat(buildLoftedSuvCabin(), 0x16202e, capacity, 0.07, 0.90, 1.0);
  const truckBody = batchClearcoat(buildLoftedPickupBody(), 0xffffff, capacity, 0.26, 0.66, 0.88);
  const vanBody = batchClearcoat(buildLoftedVanBody(), 0xffffff, capacity * 2, 0.30, 0.52, 0.65);
  const trimBox = batchClearcoat(new THREE.BoxGeometry(1, 1, 1), 0x171d27, capacity * 4, 0.14, 0.82, 0.8);
  const wheels = batchMatte(new THREE.CylinderGeometry(0.5, 0.5, 1, 18), 0x131518, capacity * 5, 0.86, 0.08);
  const rims = batchClearcoat(new THREE.CylinderGeometry(0.33, 0.33, 1.05, 14), 0xdce4ee, capacity * 4, 0.14, 0.94, 0.85);
  const pole = batchMatte(new THREE.CylinderGeometry(0.5, 0.5, 1, 10), 0x454c58, capacity * 3, 0.48, 0.55);
  const head = batchMatte(new THREE.SphereGeometry(0.5, 12, 10), 0xd8c3a8, capacity * 2, 0.58, 0.05);
  const lights = batchEmissive(new THREE.BoxGeometry(1, 1, 1), 0xffffff, capacity * 6);

  const unitPlane = new THREE.PlaneGeometry(1, 1);
  unitPlane.rotateX(-Math.PI / 2);
  const shadows = batchEmissive(unitPlane, 0x000000, capacity, { opacity: 0.90, map: shadowTex });
  const headBeams = batchEmissive(unitPlane, 0xfff0cc, capacity, { opacity: 0.30, map: beamTex, additive: true });
  const brakePools = batchEmissive(unitPlane, 0xff281c, capacity, { opacity: 0.72, map: brakeWashTex, additive: true });

  const haloGeo = new THREE.PlaneGeometry(1, 1);
  const signalHalos = batchEmissive(haloGeo, 0xffffff, capacity * 3, { opacity: 0.82, map: haloTex, additive: true });
  shadows.renderOrder = 2;
  headBeams.renderOrder = 3;
  brakePools.renderOrder = 3;
  signalHalos.renderOrder = 5;

  function resetAll() {
    for (const mesh of group.children) mesh.count = 0;
  }

  function commitAll() {
    for (const mesh of group.children) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  function placePart(mesh, cx, cy, cz, yaw, lx, ly, lz, sx, sy, sz, colorHexOrRgb, rollHalfPi = false) {
    if (mesh.count >= mesh.instanceMatrix.count) return;
    localPos.set(lx, ly, lz).applyAxisAngle(upAxis, yaw);
    transform.position.set(cx + localPos.x, cy + localPos.y, cz + localPos.z);
    rotQ.setFromAxisAngle(upAxis, yaw);
    if (rollHalfPi) {
      transform.quaternion.copy(rotQ);
      transform.rotateZ(Math.PI / 2);
    } else {
      transform.quaternion.copy(rotQ);
    }
    transform.scale.set(sx, sy, sz);
    transform.updateMatrix();
    const idx = mesh.count++;
    mesh.setMatrixAt(idx, transform.matrix);
    if (Array.isArray(colorHexOrRgb)) {
      // Lift dark night-dashcam car paint clearly so metallic red/silver/white/slate bodies gleam cleanly in 3D.
      const r = Math.min(1, (colorHexOrRgb[0] / 255) * 1.48 + 0.16);
      const g = Math.min(1, (colorHexOrRgb[1] / 255) * 1.48 + 0.16);
      const b = Math.min(1, (colorHexOrRgb[2] / 255) * 1.48 + 0.16);
      tmpColor.setRGB(r, g, b);
    } else {
      tmpColor.setHex(colorHexOrRgb);
    }
    mesh.setColorAt(idx, tmpColor);
  }

  function drawActor(label, x, groundY, z, yaw, size, colorRgb, brake, opacity = 1, actorId = 0, egoPos = null, egoYaw = 0) {
    const [w, h, l] = size;
    const s = Math.max(0.15, opacity);
    const sw = w * s;
    const sh = h * s;
    const sl = l * s;

    if (label === "car" || label === "truck" || label === "bus") {
      placePart(shadows, x, groundY + 0.022, z, yaw, 0, 0, 0, sw * 1.46, 1, sl * 1.24, 0xffffff);

      const beamLen = Math.min(13.0, sl * 2.45);
      placePart(
        headBeams,
        x,
        groundY + 0.036,
        z,
        yaw,
        0,
        0,
        -(sl * 0.48 + beamLen * 0.48),
        sw * 2.5,
        1,
        beamLen,
        0xfff0cc,
      );

      const braking = brake > 0.28;
      const poolScale = braking ? 1.65 : 1.08;
      placePart(
        brakePools,
        x,
        groundY + 0.038,
        z,
        yaw,
        0,
        0,
        sl * 0.50 + 1.1 * poolScale,
        sw * 2.1 * poolScale,
        1,
        3.1 * poolScale,
        braking ? 0xff2214 : 0xc21c14,
      );

      const isSuv = label === "car" && (h >= 1.56 || actorId % 3 === 1);
      if (label === "truck") {
        placePart(truckBody, x, groundY + 0.15 * s, z, yaw, 0, 0, 0, sw, sh * 0.85, sl, colorRgb);
        placePart(trimBox, x, groundY, z, yaw, 0, sh * 0.72, -sl * 0.02, sw * 0.76, sh * 0.22, sl * 0.22, 0x16202e);
      } else if (label === "bus") {
        placePart(vanBody, x, groundY + 0.14 * s, z, yaw, 0, 0, 0, sw, sh * 0.86, sl, colorRgb);
        placePart(trimBox, x, groundY, z, yaw, 0, sh * 0.68, -sl * 0.46, sw * 0.82, sh * 0.28, 0.12, 0x141d2b);
      } else if (isSuv) {
        placePart(suvBody, x, groundY + 0.16 * s, z, yaw, 0, 0, 0, sw, sh * 0.50, sl, colorRgb);
        placePart(suvGlass, x, groundY + 0.56 * sh, z, yaw, 0, 0, sl * 0.06, sw * 0.86, sh * 0.41, sl * 0.64, 0x182332);
        if (actorId % 6 === 1) {
          placePart(wheels, x, groundY, z, yaw, 0, sh * 0.48, sl * 0.52, 0.56 * s, 0.20 * s, 0.56 * s, 0x15171a, false);
        }
      } else {
        placePart(sedanBody, x, groundY + 0.14 * s, z, yaw, 0, 0, 0, sw, sh * 0.48, sl, colorRgb);
        placePart(sedanGlass, x, groundY + 0.54 * sh, z, yaw, 0, 0, sl * 0.04, sw * 0.84, sh * 0.42, sl * 0.62, 0x182332);
      }

      // Sculpted side mirrors so cars read unmistakably as real vehicles from chase & side angles.
      for (const sx of [-1, 1]) {
        placePart(trimBox, x, groundY, z, yaw, sx * sw * 0.51, sh * 0.58, -sl * 0.12, 0.14 * s, 0.09 * s, 0.16 * s, colorRgb);
      }

      // 4 dark tires + bright multi-spoke silver alloy rims.
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const wx = sx * sw * 0.46;
          const wy = 0.32 * s;
          const wz = sz * sl * 0.305;
          placePart(wheels, x, groundY, z, yaw, wx, wy, wz, 0.62 * s, 0.23 * s, 0.62 * s, 0x141619, true);
          placePart(rims, x, groundY, z, yaw, wx, wy, wz, 0.58 * s, 0.24 * s, 0.58 * s, 0xdce4ee, true);
        }
      }

      // Warm headlights + bright crimson rear lamps & subtle rear lamp halos.
      const tailColor = braking ? 0xff2618 : 0xe32418;
      for (const sx of [-1, 1]) {
        placePart(lights, x, groundY, z, yaw, sx * sw * 0.33, sh * 0.41, -sl * 0.495, sw * 0.20, 0.10 * s, 0.07, 0xfff8e2);
      }
      if (braking) {
        placePart(lights, x, groundY, z, yaw, 0, sh * 0.47, sl * 0.496, sw * 0.80, 0.11 * s, 0.07, tailColor);
        placePart(signalHalos, x, groundY, z, yaw, 0, sh * 0.47, sl * 0.54, sw * 1.1, 0.65 * s, 1, 0xff2818);
      } else {
        for (const sx of [-1, 1]) {
          placePart(lights, x, groundY, z, yaw, sx * sw * 0.32, sh * 0.47, sl * 0.496, sw * 0.23, 0.11 * s, 0.07, tailColor);
          placePart(signalHalos, x, groundY, z, yaw, sx * sw * 0.32, sh * 0.47, sl * 0.54, 0.58 * s, 0.50 * s, 1, 0xff2818);
        }
      }
    } else if (label === "motorcycle" || label === "bicycle") {
      placePart(shadows, x, groundY + 0.022, z, yaw, 0, 0, 0, sw * 1.8, 1, sl * 1.4, 0xffffff);
      placePart(headBeams, x, groundY + 0.036, z, yaw, 0, 0, -(sl * 0.5 + 2.6), sw * 2.4, 1, 5.2, 0xfff0cc);
      placePart(trimBox, x, groundY, z, yaw, 0, 0.55 * s, 0, sw * 0.45, 0.42 * s, sl * 0.72, colorRgb);
      placePart(pole, x, groundY, z, yaw, 0, 1.05 * s, 0.12 * sl, 0.34 * s, 0.65 * s, 0.34 * s, colorRgb);
      placePart(head, x, groundY, z, yaw, 0, 1.52 * s, 0.08 * sl, 0.28 * s, 0.30 * s, 0.28 * s, 0xe6d4b3);
      for (const sz of [-0.34, 0.34]) {
        placePart(wheels, x, groundY, z, yaw, 0, 0.30 * s, sz * sl, 0.54 * s, 0.14 * s, 0.54 * s, 0x16181c, true);
      }
      placePart(lights, x, groundY, z, yaw, 0, 0.75 * s, -sl * 0.44, 0.18 * s, 0.14 * s, 0.08, 0xfff6dc);
      placePart(lights, x, groundY, z, yaw, 0, 0.66 * s, sl * 0.44, 0.16 * s, 0.12 * s, 0.08, 0xff2b1c);
    } else if (label === "person") {
      placePart(shadows, x, groundY + 0.022, z, yaw, 0, 0, 0, 1.0 * s, 1, 1.0 * s, 0xffffff);
      placePart(pole, x, groundY, z, yaw, 0, sh * 0.42, 0, sw * 0.58, sh * 0.72, sw * 0.48, colorRgb);
      placePart(head, x, groundY, z, yaw, 0, sh * 0.89, 0, 0.28 * s, 0.30 * s, 0.28 * s, 0xe8cfb0);
    } else {
      // Roadside overhead cantilever traffic-light gantry: vertical mast ALWAYS planted off-road on the curb/sidewalk,
      // with a sleek horizontal mast-arm reaching over to the observed signal head (zero poles inside the lane!).
      const height = Math.max(4.6, groundY === -1.55 ? 5.0 : Math.abs(sh) + 4.1);
      const rx = Math.cos(egoYaw);
      const rz = -Math.sin(egoYaw);
      let latFromEgo = 0;
      if (egoPos) {
        latFromEgo = (x - egoPos[0]) * rx + (z - egoPos[2]) * rz;
      } else {
        latFromEgo = x;
      }
      const sideSign = latFromEgo >= 0 ? 1 : -1;
      const curbLat = Math.max(Math.abs(latFromEgo), 6.2) * sideSign;
      const armOffset = curbLat - latFromEgo; // lateral offset from signal head to off-road curb mast

      // Vertical curb mast off to the side of the street.
      placePart(pole, x, groundY, z, egoYaw, armOffset, height * 0.52, 0, 0.14, height * 1.04, 0.14, 0x323844);
      // Horizontal cantilever arm connecting curb mast to signal head overhead.
      if (Math.abs(armOffset) > 0.35) {
        placePart(
          pole,
          x,
          groundY,
          z,
          egoYaw,
          armOffset * 0.5,
          height + 0.18,
          0,
          0.09,
          Math.abs(armOffset),
          0.09,
          0x323844,
          true,
        );
      }
      // Sleek signal head housing + crisp night lens halo.
      placePart(trimBox, x, groundY, z, egoYaw, 0, height - 0.18, 0, 0.28, 0.72, 0.24, 0x0f1218);
      const lensColor =
        colorRgb[0] > colorRgb[1] + 25
          ? 0xff2c20
          : colorRgb[1] > colorRgb[0] + 15
            ? 0x24ff7a
            : 0xffc430;
      placePart(lights, x, groundY, z, egoYaw, 0, height - 0.18, 0.14, 0.17, 0.17, 0.06, lensColor);
      placePart(signalHalos, x, groundY, z, egoYaw, 0, height - 0.18, 0.20, 1.35, 1.35, 1, lensColor);
    }
  }

  const legacySizes = {
    car: [1.85, 1.45, 4.2],
    truck: [2.45, 3.2, 7.5],
    bus: [2.55, 3.1, 9.5],
    motorcycle: [0.85, 1.48, 2.05],
    bicycle: [0.72, 1.5, 1.75],
    person: [0.58, 1.68, 0.52],
    "traffic light": [0.42, 0.95, 0.42],
  };

  function update(objects, tanHalfFov, scale) {
    resetAll();
    const ground = -1.55;
    for (let i = 0; i < objects.length; i++) {
      const { label, box, depth_m } = objects[i];
      if (depth_m === null) continue;
      const depth = depth_m * scale;
      const x = (box[0] + box[2] - 1) * tanHalfFov * depth;
      const z = -depth;
      drawActor(label, x, ground, z, 0, legacySizes[label] ?? legacySizes.car, [190, 200, 212], 0, 1, i);
    }
    commitAll();
  }

  function updateWorld(actors, defaultGroundY, egoPos = null, egoYaw = 0) {
    resetAll();
    for (const actor of actors) {
      const [x, y, z] = actor.position;
      const groundY = actor.dynamic ? y : defaultGroundY;
      drawActor(
        actor.label,
        x,
        groundY,
        z,
        actor.yaw,
        actor.size,
        actor.color,
        actor.brake,
        actor.opacity ?? 1,
        actor.id ?? 0,
        egoPos,
        egoYaw,
      );
    }
    commitAll();
  }

  return {
    group,
    update,
    updateWorld,
    clear() {
      resetAll();
      commitAll();
    },
    dispose() {
      for (const tex of textures) tex.dispose();
      for (const mesh of group.children) {
        mesh.dispose();
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
    },
  };
}
