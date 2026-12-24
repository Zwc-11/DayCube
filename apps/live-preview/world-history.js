// Pure validated photographic keyframe history, free-space depth-contradiction carving,
// stretched/grazing triangle filtering, 500 ms buffered timeline with deadline enforcement,
// and evidence-based adaptive vs fixed camera offset selection.
// Zero Three.js / DOM dependencies so every invariant is unit-tested directly in Node.

export const DEFAULT_HISTORY_MAX_BYTES = 24 * 1024 * 1024;
export const DEFAULT_BUFFERED_LOOKAHEAD_S = 0.5;
export const DEFAULT_BUFFERED_DEADLINE_S = 1.0;
export const DEFAULT_BUFFERED_HARD_DROP_S = 2.0;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function yawFromC2w(c2w) {
  return Math.atan2(c2w[2], c2w[10]);
}

export function forwardXZFromC2w(c2w) {
  const fx = -c2w[2];
  const fz = -c2w[10];
  const len = Math.hypot(fx, fz);
  return len > 1e-6 ? [fx / len, fz / len] : [0, -1];
}

export function angleDiffRad(a, b) {
  return Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
}

/**
 * Rebuild validated triangles for a depth mesh given world-space vertex positions,
 * centimetre depths, and a per-vertex validity bitmask (1 = active, 0 = invalid/carved).
 * Rejects depth jumps, grazing silhouette triangles, and overly stretched seams.
 */
export function rebuildValidatedIndices(
  positions,
  cm,
  validMask,
  width,
  height,
  srcWidth,
  c2w,
  hfovDeg,
  outIndices,
  {
    maxJumpAbsM = 0.42,
    maxJumpRel = 0.16,
    minViewCos = 0.12,
    maxStretchPixels = 10.5,
    maxEdgeFloorM = 0.9,
  } = {},
) {
  const focal = width / (2 * Math.tan(((hfovDeg || 75) * Math.PI) / 360));
  const ex = c2w[3];
  const ey = c2w[7];
  const ez = c2w[11];
  let cursor = 0;
  let rejectedStretched = 0;

  function tryTri(a, b, c) {
    if (!validMask[a] || !validMask[b] || !validMask[c]) return;
    const ra = Math.floor(a / width);
    const ca = a - ra * width;
    const rb = Math.floor(b / width);
    const cb = b - rb * width;
    const rc = Math.floor(c / width);
    const cc = c - rc * width;
    const za = cm[ra * srcWidth + ca] * 0.01;
    const zb = cm[rb * srcWidth + cb] * 0.01;
    const zc = cm[rc * srcWidth + cc] * 0.01;
    const near = Math.min(za, zb, zc);
    if (near <= 0.05) return;
    const far = Math.max(za, zb, zc);
    if (far - near > Math.max(maxJumpAbsM, near * maxJumpRel)) {
      rejectedStretched++;
      return;
    }

    const ax = positions[a * 3],
      ay = positions[a * 3 + 1],
      az = positions[a * 3 + 2];
    const bx = positions[b * 3],
      by = positions[b * 3 + 1],
      bz = positions[b * 3 + 2];
    const cxp = positions[c * 3],
      cyp = positions[c * 3 + 1],
      czp = positions[c * 3 + 2];

    const abx = bx - ax,
      aby = by - ay,
      abz = bz - az;
    const acx = cxp - ax,
      acy = cyp - ay,
      acz = czp - az;
    const bcx = cxp - bx,
      bcy = cyp - by,
      bcz = czp - bz;

    // Edge-stretch rejection relative to expected pixel footprint at depth `near`.
    const maxEdgeLim = Math.max(maxEdgeFloorM, (near / focal) * maxStretchPixels);
    const maxEdgeLim2 = maxEdgeLim * maxEdgeLim;
    const e1 = abx * abx + aby * aby + abz * abz;
    const e2 = acx * acx + acy * acy + acz * acz;
    const e3 = bcx * bcx + bcy * bcy + bcz * bcz;
    if (e1 > maxEdgeLim2 || e2 > maxEdgeLim2 || e3 > maxEdgeLim2) {
      rejectedStretched++;
      return;
    }

    // Grazing-angle rejection only on depth ramps (prevents 1 cm uint16 quantization from punching holes in flat floors).
    if (far - near > Math.max(0.08, near * 0.025)) {
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen <= 1e-7) {
        rejectedStretched++;
        return;
      }
      const vx = ex - (ax + bx + cxp) / 3;
      const vy = ey - (ay + by + cyp) / 3;
      const vz = ez - (az + bz + czp) / 3;
      const vLen = Math.hypot(vx, vy, vz);
      if (vLen <= 1e-6) return;
      const viewCos = Math.abs((nx * vx + ny * vy + nz * vz) / (nLen * vLen));
      if (viewCos < minViewCos) {
        rejectedStretched++;
        return;
      }
    }

    outIndices[cursor++] = a;
    outIndices[cursor++] = b;
    outIndices[cursor++] = c;
  }

  for (let y = 1; y < height; y++) {
    for (let x = 1; x < width; x++) {
      const i = y * width + x;
      tryTri(i - width - 1, i - 1, i);
      tryTri(i - width - 1, i, i - width);
    }
  }

  return {
    indexCount: cursor,
    triangleCount: cursor / 3,
    rejectedStretched,
  };
}

/**
 * Back-project a centimetre depth grid into world-space positions, UVs, validity mask, and validated triangles.
 */
export function buildPhotographicGeometry(
  cm,
  width,
  height,
  srcWidth,
  c2w,
  hfovDeg,
  outPositions,
  outUvs,
  outIndices,
  outValidMask,
  { uvDirty = true, triangleOptions = {} } = {},
) {
  const r00 = c2w[0],
    r01 = c2w[1],
    r02 = c2w[2],
    tx = c2w[3];
  const r10 = c2w[4],
    r11 = c2w[5],
    r12 = c2w[6],
    ty = c2w[7];
  const r20 = c2w[8],
    r21 = c2w[9],
    r22 = c2w[10],
    tz = c2w[11];

  const focal = width / (2 * Math.tan(((hfovDeg || 75) * Math.PI) / 360));
  const cx = (width - 1) * 0.5;
  const cy = (height - 1) * 0.5;
  let validVertexCount = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * srcWidth;
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const z = cm[rowOff + x] * 0.01;
      if (z > 0.05) {
        const px = ((x - cx) * z) / focal;
        const py = ((cy - y) * z) / focal;
        const pz = -z;
        outPositions[i * 3] = r00 * px + r01 * py + r02 * pz + tx;
        outPositions[i * 3 + 1] = r10 * px + r11 * py + r12 * pz + ty;
        outPositions[i * 3 + 2] = r20 * px + r21 * py + r22 * pz + tz;
        outValidMask[i] = 1;
        validVertexCount++;
      } else {
        outPositions[i * 3] = 0;
        outPositions[i * 3 + 1] = -999;
        outPositions[i * 3 + 2] = 0;
        outValidMask[i] = 0;
      }
      if (uvDirty && outUvs) {
        outUvs[i * 2] = (x + 0.5) / width;
        outUvs[i * 2 + 1] = 1 - (y + 0.5) / height;
      }
    }
  }

  const tri = rebuildValidatedIndices(
    outPositions,
    cm,
    outValidMask,
    width,
    height,
    srcWidth,
    c2w,
    hfovDeg,
    outIndices,
    triangleOptions,
  );
  return {
    ...tri,
    validVertexCount,
  };
}

/**
 * Free-space depth-contradiction carving on a historical photographic slot using the latest live depth frame.
 * Distinguishes:
 * - closer live surface (occlusion -> keep stored point),
 * - missing/zero live depth (dynamic mask or unknown -> keep stored point),
 * - reliable farther live depth along the same ray (free-space contradiction -> carve stored point!).
 */
export function carveHistorySlotAgainstLive(
  slotPositions,
  slotValidMask,
  vertexCount,
  liveCm,
  liveW,
  liveH,
  liveC2w,
  liveHfovDeg,
  {
    marginAbsM = 0.28,
    marginRel = 0.11,
    egoClearRadiusM = 1.25,
    edgeSmoothRel = 0.12,
    edgeSmoothAbsM = 0.35,
  } = {},
) {
  if (!liveCm || liveW < 4 || liveH < 4 || vertexCount <= 0) {
    return { carvedCount: 0, remainingValid: 0, totalChecked: 0 };
  }
  const r00 = liveC2w[0],
    r01 = liveC2w[1],
    r02 = liveC2w[2],
    ex = liveC2w[3];
  const r10 = liveC2w[4],
    r11 = liveC2w[5],
    r12 = liveC2w[6],
    ey = liveC2w[7];
  const r20 = liveC2w[8],
    r21 = liveC2w[9],
    r22 = liveC2w[10],
    ez = liveC2w[11];

  const focal = liveW / (2 * Math.tan(((liveHfovDeg || 75) * Math.PI) / 360));
  const cx = (liveW - 1) * 0.5;
  const cy = (liveH - 1) * 0.5;
  const egoClear2 = egoClearRadiusM * egoClearRadiusM;

  let carvedCount = 0;
  let remainingValid = 0;
  let totalChecked = 0;

  for (let i = 0; i < vertexCount; i++) {
    if (!slotValidMask[i]) continue;
    totalChecked++;
    const dx = slotPositions[i * 3] - ex;
    const dy = slotPositions[i * 3 + 1] - ey;
    const dz = slotPositions[i * 3 + 2] - ez;

    // Carve stale geometry that ends up inside the ego camera safety volume.
    if (dx * dx + dy * dy + dz * dz < egoClear2) {
      slotValidMask[i] = 0;
      carvedCount++;
      continue;
    }

    // World -> live camera (R^T * (p - eye))
    const camX = r00 * dx + r10 * dy + r20 * dz;
    const camY = r01 * dx + r11 * dy + r21 * dz;
    const camZ = r02 * dx + r12 * dy + r22 * dz;
    const zProj = -camZ;
    if (zProj <= 0.4 || zProj > 52.0) {
      remainingValid++;
      continue;
    }

    const u = Math.round((camX * focal) / zProj + cx);
    const v = Math.round(cy - (camY * focal) / zProj);
    if (u < 1 || u >= liveW - 1 || v < 1 || v >= liveH - 1) {
      remainingValid++;
      continue;
    }

    const idx = v * liveW + u;
    const zLive = liveCm[idx] * 0.01;
    // Zero live depth = masked mover, sky, or unknown -> never carve on missing data.
    if (zLive <= 0.4) {
      remainingValid++;
      continue;
    }

    const margin = Math.max(marginAbsM, marginRel * zProj);
    if (zLive <= zProj + margin) {
      // Either agreeing surface or closer occluder -> preserve stored point.
      remainingValid++;
      continue;
    }

    // Verify smooth neighborhood in live depth so object silhouette edges don't falsely carve behind corners.
    const smoothTol = Math.max(edgeSmoothAbsM, edgeSmoothRel * zLive);
    const zL = liveCm[idx - 1] * 0.01;
    const zR = liveCm[idx + 1] * 0.01;
    const zU = liveCm[idx - liveW] * 0.01;
    const zD = liveCm[idx + liveW] * 0.01;
    const smooth =
      (zL <= 0.05 || Math.abs(zL - zLive) <= smoothTol) &&
      (zR <= 0.05 || Math.abs(zR - zLive) <= smoothTol) &&
      (zU <= 0.05 || Math.abs(zU - zLive) <= smoothTol) &&
      (zD <= 0.05 || Math.abs(zD - zLive) <= smoothTol);
    if (smooth) {
      slotValidMask[i] = 0;
      carvedCount++;
    } else {
      remainingValid++;
    }
  }

  return { carvedCount, remainingValid, totalChecked };
}

/**
 * Pure slot admission, expiry, byte-budget eviction, and top-K viewpoint selection policy
 * for a configurable 1 / 3 / 5 / 8 photographic keyframe memory.
 */
export function createHistoryPolicy({
  maxSlots = 5,
  maxBytes = DEFAULT_HISTORY_MAX_BYTES,
  maxRenderHistory = 3,
  maxAgeS = 8.0,
  minPoseQuality = 0.45,
  minMoveM = 1.15,
  minYawRad = 0.11,
  minSharpness = 1.2,
  maxDistM = 42.0,
  maxBehindM = 22.0,
  minSurvivingRatio = 0.22,
} = {}) {
  let slotLimit = clamp(Math.round(maxSlots), 1, 8);
  let byteLimit = Math.max(1024 * 1024, Math.round(maxBytes));
  let renderLimit = Math.max(1, Math.round(maxRenderHistory));
  let generation = null;
  let totalCarvedVertices = 0;
  let totalEvictions = 0;
  let lastAdmitX = 1e9;
  let lastAdmitZ = 1e9;
  let lastAdmitYaw = 0;
  let lastAdmitTimeS = -1e9;

  // Map<slotId, slotRecord> for historical slots only (slot 0 is always the live slot).
  const entries = new Map();

  function reset(nextGen = null) {
    generation = nextGen;
    entries.clear();
    lastAdmitX = 1e9;
    lastAdmitZ = 1e9;
    lastAdmitYaw = 0;
    lastAdmitTimeS = -1e9;
  }

  function setMaxSlots(n) {
    slotLimit = clamp(Math.round(n), 1, 8);
    return enforceBounds(null, null, 0);
  }

  function totalHistoryBytes() {
    let bytes = 0;
    for (const e of entries.values()) bytes += e.byteSize;
    return bytes;
  }

  function shouldAdmitKeyframe(frame) {
    if (slotLimit <= 1) return { admit: false, reason: "single_slot_mode" };
    if (frame.trackingOk === false) return { admit: false, reason: "tracking_degraded" };
    if ((frame.poseQuality ?? 1) < minPoseQuality) return { admit: false, reason: "low_pose_quality" };
    if (frame.motionState === "cut") return { admit: false, reason: "scene_cut" };
    if ((frame.sharpness ?? minSharpness) < minSharpness && entries.size > 0) {
      return { admit: false, reason: "blurry_frame" };
    }
    const tx = frame.c2w[3];
    const tz = frame.c2w[11];
    const yaw = yawFromC2w(frame.c2w);

    if (entries.size === 0) {
      return { admit: true, reason: "initial_anchor" };
    }
    const distFromLast = Math.hypot(tx - lastAdmitX, tz - lastAdmitZ);
    const yawFromLast = angleDiffRad(yaw, lastAdmitYaw);
    const dtFromLast = Math.max(0, (frame.mediaTimeS ?? 0) - lastAdmitTimeS);

    // Avoid filling history with redundant identical poses while stationary.
    let minDistAll = Infinity;
    let minYawAll = Infinity;
    for (const e of entries.values()) {
      const d = Math.hypot(tx - e.poseX, tz - e.poseZ);
      const y = angleDiffRad(yaw, e.poseYaw);
      if (d < minDistAll) minDistAll = d;
      if (y < minYawAll) minYawAll = y;
    }
    if (minDistAll < minMoveM * 0.55 && minYawAll < minYawRad * 0.6) {
      return { admit: false, reason: "redundant_viewpoint" };
    }
    if (distFromLast >= minMoveM || yawFromLast >= minYawRad || (dtFromLast >= 1.5 && distFromLast >= 0.45)) {
      return { admit: true, reason: "viewpoint_gain" };
    }
    return { admit: false, reason: "insufficient_parallax" };
  }

  function enforceBounds(liveC2w, currentTimeS, liveBytes = 0) {
    const evicted = [];
    const maxHistorySlots = Math.max(0, slotLimit - 1);

    // 1. Expire stale, far-behind, or heavily carved slots first.
    if (liveC2w && currentTimeS != null) {
      const ex = liveC2w[3];
      const ez = liveC2w[11];
      const [fx, fz] = forwardXZFromC2w(liveC2w);
      for (const [id, e] of [...entries.entries()]) {
        const ageS = currentTimeS - e.mediaTimeS;
        const dx = e.poseX - ex;
        const dz = e.poseZ - ez;
        const dist = Math.hypot(dx, dz);
        const along = dx * fx + dz * fz;
        const ratio = e.initialVertices > 0 ? e.validVertices / e.initialVertices : 0;
        if (
          ageS > maxAgeS ||
          ageS < -0.5 ||
          dist > maxDistM ||
          along < -maxBehindM ||
          ratio < minSurvivingRatio
        ) {
          entries.delete(id);
          evicted.push(id);
          totalEvictions++;
        }
      }
    }

    // 2. Enforce slot count and byte budget by evicting lowest-utility (oldest/farthest/lowest quality) slots.
    while (entries.size > maxHistorySlots || (entries.size > 0 && liveBytes + totalHistoryBytes() > byteLimit)) {
      let worstId = null;
      let worstUtility = Infinity;
      for (const [id, e] of entries.entries()) {
        const agePenalty = currentTimeS != null ? Math.max(0, currentTimeS - e.mediaTimeS) * 0.8 : 0;
        const distPenalty = liveC2w ? Math.hypot(e.poseX - liveC2w[3], e.poseZ - liveC2w[11]) * 0.12 : 0;
        const surviveBonus = e.initialVertices > 0 ? (e.validVertices / e.initialVertices) * 1.5 : 0;
        const utility = (e.poseQuality ?? 1) * 2.0 + surviveBonus - agePenalty - distPenalty;
        if (utility < worstUtility) {
          worstUtility = utility;
          worstId = id;
        }
      }
      if (worstId === null) break;
      entries.delete(worstId);
      evicted.push(worstId);
      totalEvictions++;
    }
    return evicted;
  }

  function recordAdmitted(slotId, frame, { byteSize, initialVertices }) {
    if (generation !== null && frame.generation !== generation) {
      reset(frame.generation);
    } else if (generation === null) {
      generation = frame.generation ?? 1;
    }
    const poseX = frame.c2w[3];
    const poseZ = frame.c2w[11];
    const poseYaw = yawFromC2w(frame.c2w);
    entries.set(slotId, {
      slotId,
      sessionId: frame.sessionId ?? "local",
      generation: frame.generation ?? 1,
      seq: frame.seq ?? 0,
      sourceFrameId: frame.sourceFrameId ?? 0,
      mediaTimeS: frame.mediaTimeS ?? 0,
      poseX,
      poseZ,
      poseYaw,
      poseQuality: frame.poseQuality ?? 1,
      sharpness: frame.sharpness ?? 0,
      byteSize,
      initialVertices,
      validVertices: initialVertices,
      carvedVertices: 0,
    });
    lastAdmitX = poseX;
    lastAdmitZ = poseZ;
    lastAdmitYaw = poseYaw;
    lastAdmitTimeS = frame.mediaTimeS ?? 0;
  }

  function recordCarving(slotId, carvedDelta, remainingValid) {
    const e = entries.get(slotId);
    if (!e) return;
    e.carvedVertices += carvedDelta;
    e.validVertices = remainingValid;
    totalCarvedVertices += carvedDelta;
  }

  /** Choose the top-K historical slots to render for the current camera viewpoint (avoids overdraw & double edges). */
  function selectRenderSlots(queryC2w, currentTimeS) {
    if (entries.size === 0 || slotLimit <= 1) return [];
    const ex = queryC2w[3];
    const ez = queryC2w[11];
    const qYaw = yawFromC2w(queryC2w);
    const scored = [];
    for (const e of entries.values()) {
      const dist = Math.hypot(e.poseX - ex, e.poseZ - ez);
      const yawDiff = angleDiffRad(e.poseYaw, qYaw);
      const ageS = Math.max(0, (currentTimeS ?? e.mediaTimeS) - e.mediaTimeS);
      const survive = e.initialVertices > 0 ? e.validVertices / e.initialVertices : 0;
      const score =
        (e.poseQuality ?? 1) * 2.2 +
        survive * 1.6 +
        Math.min(1.0, (e.sharpness ?? 0) / 10.0) * 0.4 -
        dist * 0.08 -
        yawDiff * 1.4 -
        ageS * 0.25;
      scored.push({ slotId: e.slotId, score, mediaTimeS: e.mediaTimeS });
    }
    scored.sort((a, b) => b.score - a.score);
    const k = Math.min(renderLimit, Math.max(0, slotLimit - 1), scored.length);
    return scored.slice(0, k).map((s) => s.slotId);
  }

  function getStats(liveBytes = 0) {
    let historyValid = 0;
    let historyCarved = 0;
    for (const e of entries.values()) {
      historyValid += e.validVertices;
      historyCarved += e.carvedVertices;
    }
    return {
      maxSlots: slotLimit,
      activeHistorySlots: entries.size,
      totalBytes: liveBytes + totalHistoryBytes(),
      maxBytes: byteLimit,
      historyValidVertices: historyValid,
      historyCarvedVertices: historyCarved,
      totalCarvedVertices,
      totalEvictions,
    };
  }

  return {
    reset,
    setMaxSlots,
    getMaxSlots: () => slotLimit,
    getEntries: () => [...entries.values()],
    shouldAdmitKeyframe,
    enforceBounds,
    recordAdmitted,
    recordCarving,
    selectRenderSlots,
    getStats,
  };
}

function lerpVec3(a, b, k) {
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
}

function lerpAngle(a, b, k) {
  const diff = Math.atan2(Math.sin(b - a), Math.cos(b - a));
  return a + diff * k;
}

/**
 * Non-mutating local pose & actor refinement over an immutable 500 ms buffered window.
 */
export function refineBufferedState(primary, fillEntries, targetTimeS) {
  if (!primary) return { ego: null, actors: [] };
  if (!fillEntries.length) {
    return { ego: primary.ego, actors: primary.actors };
  }
  const next = fillEntries[0];
  const dt = next.mediaTimeS - primary.mediaTimeS;
  if (!(dt > 1e-4 && targetTimeS >= primary.mediaTimeS && targetTimeS <= next.mediaTimeS)) {
    return { ego: primary.ego, actors: primary.actors };
  }
  const k = clamp((targetTimeS - primary.mediaTimeS) / dt, 0, 1);
  if (k <= 1e-4) return { ego: primary.ego, actors: primary.actors };

  const refinedPos = lerpVec3(primary.ego.position, next.ego.position, k);
  const refinedVel = lerpVec3(primary.ego.velocity, next.ego.velocity, k);
  const yaw0 = Math.atan2(primary.ego.rotation[2], primary.ego.rotation[8]);
  const yaw1 = Math.atan2(next.ego.rotation[2], next.ego.rotation[8]);
  const yaw = lerpAngle(yaw0, yaw1, k);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const refinedEgo = {
    ...primary.ego,
    position: refinedPos,
    rotation: [cy, 0, sy, 0, 1, 0, -sy, 0, cy],
    velocity: refinedVel,
    speed_mps: primary.ego.speed_mps + (next.ego.speed_mps - primary.ego.speed_mps) * k,
    ground_y: primary.ego.ground_y + (next.ego.ground_y - primary.ego.ground_y) * k,
  };

  // Interpolate matching actor tracks cleanly without leaking unconfirmed future-only actors into t.
  const nextById = new Map(next.actors.map((a) => [a.id, a]));
  const refinedActors = primary.actors.map((a) => {
    const b = nextById.get(a.id);
    if (!b || !a.dynamic) return a;
    return {
      ...a,
      position: lerpVec3(a.position, b.position, k),
      velocity: lerpVec3(a.velocity, b.velocity, k),
      yaw: lerpAngle(a.yaw, b.yaw, k),
    };
  });
  return { ego: refinedEgo, actors: refinedActors };
}

/**
 * Immutable Live vs Buffered (+500 ms) timeline scheduler with strict zero-future isolation in Live mode
 * and explicit 1.0 s deadline / 2.0 s hard-drop recovery in Buffered mode.
 */
export function createBufferedTimeline({
  lookaheadS = DEFAULT_BUFFERED_LOOKAHEAD_S,
  maxDeadlineS = DEFAULT_BUFFERED_DEADLINE_S,
  hardDropS = DEFAULT_BUFFERED_HARD_DROP_S,
  maxEntries = 24,
  maxBytes = 20 * 1024 * 1024,
  maxFillFrames = 2,
} = {}) {
  const queue = [];
  let totalBytes = 0;
  let activeGeneration = null;
  let displayedSeq = null;
  let deadlineMisses = 0;
  let optionalDrops = 0;

  function clear() {
    queue.length = 0;
    totalBytes = 0;
    activeGeneration = null;
    displayedSeq = null;
  }

  function evictOldest() {
    if (!queue.length) return;
    const removed = queue.shift();
    totalBytes = Math.max(0, totalBytes - (removed.byteSize || 0));
  }

  function push(entry) {
    if (activeGeneration !== null && entry.generation !== activeGeneration) {
      clear();
    }
    // When entering Buffered mid-stream, the live map already contains this predecessor.
    if (activeGeneration === null) displayedSeq = entry.meta?.base_seq ?? null;
    activeGeneration = entry.generation;
    queue.push(entry);
    totalBytes += entry.byteSize || 0;
    while (queue.length > maxEntries || (queue.length > 1 && totalBytes > maxBytes)) {
      evictOldest();
    }
  }

  // The transport can run ahead of presentation. Validate the whole prefix before mutating
  // the map, apply each incremental delta once, and retain the primary for repeated draws.
  function applyThrough(primary, applyDelta) {
    const end = queue.indexOf(primary);
    if (end < 0 || primary.generation !== activeGeneration) return false;
    const start = queue[0].seq === displayedSeq ? 1 : 0;
    let predecessor = displayedSeq;
    for (let i = start; i <= end; i++) {
      const { meta, delta, seq, generation } = queue[i];
      if (!delta || meta?.seq !== seq || meta.generation !== generation || meta.base_seq !== predecessor) {
        return false;
      }
      predecessor = seq;
    }
    for (let i = start; i <= end; i++) {
      const entry = queue[i];
      applyDelta(entry.delta, entry.meta);
      displayedSeq = entry.seq;
    }
    while (queue[0] !== primary) evictOldest();
    return true;
  }

  function select(nowMs, ingestMediaTimeS, mode = "live", interpolate = true) {
    if (!queue.length) return null;
    const latest = queue[queue.length - 1];
    const safeIngestS = Number.isFinite(ingestMediaTimeS) ? Math.max(ingestMediaTimeS, latest.mediaTimeS) : latest.mediaTimeS;

    // Live path: strict 0 ms lookahead — never reads or delays for future frames.
    if (mode !== "buffered") {
      const actualDelayMs = Math.max(0, (safeIngestS - latest.mediaTimeS) * 1000);
      return {
        mode: "live",
        primary: latest,
        fillEntries: [],
        refinedEgo: latest.ego,
        refinedActors: latest.actors,
        targetTimeS: latest.mediaTimeS,
        ingestTimeS: safeIngestS,
        actualDelayMs: Number(actualDelayMs.toFixed(1)),
        deadlineMissed: false,
        droppedOptional: false,
        bufferedCount: queue.length,
        bufferedBytes: totalBytes,
      };
    }

    // Buffered path: follow ~500 ms behind ingest, collect validated static fill frames in (t, t + 500 ms].
    const desiredTargetS = Math.max(0, safeIngestS - lookaheadS);
    let primaryIdx = 0;
    for (let i = queue.length - 1; i >= 0; i--) {
      if (queue[i].mediaTimeS <= desiredTargetS + 1e-6) {
        primaryIdx = i;
        break;
      }
    }
    let primary = queue[primaryIdx];
    let targetTimeS = primary.mediaTimeS;
    let actualDelayMs = Math.max(0, (safeIngestS - targetTimeS) * 1000);
    const wallAgeMs = Math.max(0, nowMs - (primary.receivedMs ?? nowMs));

    // Hard drop: never allow displayed timeline to fall > 2 s behind; drop optional gap-fill and jump to latest.
    let droppedOptional = false;
    let deadlineMissed = false;
    if (actualDelayMs > hardDropS * 1000 || wallAgeMs > hardDropS * 1000) {
      primary = latest;
      primaryIdx = queue.length - 1;
      targetTimeS = primary.mediaTimeS;
      actualDelayMs = Math.max(0, (safeIngestS - targetTimeS) * 1000);
      droppedOptional = true;
      deadlineMissed = true;
      optionalDrops++;
      deadlineMisses++;
    } else if (actualDelayMs > maxDeadlineS * 1000 || wallAgeMs > maxDeadlineS * 1000) {
      // Stop waiting at the 1.0 s deadline and publish the best supported frame immediately.
      deadlineMissed = true;
      deadlineMisses++;
    }

    const fillEntries = [];
    if (!droppedOptional) {
      const horizonS = targetTimeS + lookaheadS + 1e-6;
      for (let i = primaryIdx + 1; i < queue.length && fillEntries.length < maxFillFrames; i++) {
        const cand = queue[i];
        if (cand.mediaTimeS > horizonS) break;
        if (cand.generation !== primary.generation) break;
        if (cand.ego?.tracking_ok === false || (cand.ego?.pose_quality ?? 1) < 0.45) continue;
        fillEntries.push(cand);
      }
    }

    const refined = interpolate
      ? refineBufferedState(primary, fillEntries, clamp(desiredTargetS, primary.mediaTimeS, targetTimeS + lookaheadS))
      : primary;
    return {
      mode: "buffered",
      primary,
      fillEntries,
      refinedEgo: refined.ego,
      refinedActors: refined.actors,
      targetTimeS,
      ingestTimeS: safeIngestS,
      actualDelayMs: Number(actualDelayMs.toFixed(1)),
      deadlineMissed,
      droppedOptional,
      bufferedCount: queue.length,
      bufferedBytes: totalBytes,
    };
  }

  return {
    push,
    select,
    applyThrough,
    displayed: () => (queue.length && queue[0].seq === displayedSeq ? queue[0] : null),
    clear,
    getStats: () => ({
      displayedSeq,
      bufferedCount: queue.length,
      bufferedBytes: totalBytes,
      maxBytes,
      deadlineMisses,
      optionalDrops,
    }),
  };
}

// Signed distances from the rendered ego along its axes, after orbit and camera clamps.
export function cameraDisplacement(camera, ego, yaw, report) {
  const dx = camera.x - ego.x;
  const dz = camera.z - ego.z;
  report.egoBackM = Number((dx * Math.sin(yaw) + dz * Math.cos(yaw)).toFixed(4));
  report.egoRightM = Number((dx * Math.cos(yaw) - dz * Math.sin(yaw)).toFixed(4));
  report.egoRiseM = Number((camera.y - ego.y).toFixed(4));
}

/**
 * Source mesh quality heuristic. Target-view support is unmeasured.
 * When `fixedMode` is true, requested height/back offsets are returned strictly unchanged (revealing gaps honestly).
 * When `fixedMode` is false, tests candidate fractions [0, 0.25, 0.5, 0.75, 1.0] against observed support and eases smoothly.
 */
export function selectAdaptiveCameraOffset({
  requestedHeightM = 0,
  requestedBackM = 0,
  fixedMode = true,
  coverageScore = 1.0,
  poseQuality = 1.0,
  stretchFraction = 0.0,
  prevAchievedHeightM = null,
  prevAchievedBackM = null,
  smoothing = 0.25,
} = {}) {
  const reqH = Math.max(0, Number(requestedHeightM) || 0);
  const reqB = Math.max(0, Number(requestedBackM) || 0);
  if (fixedMode) {
    return {
      fixedMode: true,
      requestedHeightM: Number(reqH.toFixed(4)),
      achievedHeightM: Number(reqH.toFixed(4)),
      requestedBackM: Number(reqB.toFixed(4)),
      achievedBackM: Number(reqB.toFixed(4)),
      supportScore: null,
      chosenFraction: 1,
    };
  }
  const cov = clamp(Number(coverageScore) || 0, 0, 1);
  const pq = clamp(Number(poseQuality) || 0, 0, 1);
  const stretch = clamp(Number(stretchFraction) || 0, 0, 1);
  const supportScore = clamp(cov * 0.55 + pq * 0.35 + (1 - stretch) * 0.1, 0, 1);

  // Pick the largest candidate offset fraction supported by observed evidence.
  const candidates = [0.0, 0.25, 0.5, 0.75, 1.0];
  let chosenFraction = 0.0;
  for (const frac of candidates) {
    // Higher offsets demand proportionally higher support score.
    const requiredSupport = frac === 0 ? 0 : 0.22 + frac * 0.58;
    if (supportScore >= requiredSupport) chosenFraction = frac;
  }

  const targetH = reqH * chosenFraction;
  const targetB = reqB * chosenFraction;
  const alpha = clamp(smoothing, 0.05, 1.0);
  const achievedH =
    prevAchievedHeightM === null ? targetH : prevAchievedHeightM + (targetH - prevAchievedHeightM) * alpha;
  const achievedB =
    prevAchievedBackM === null ? targetB : prevAchievedBackM + (targetB - prevAchievedBackM) * alpha;

  return {
    fixedMode: false,
    requestedHeightM: Number(reqH.toFixed(4)),
    achievedHeightM: Number(achievedH.toFixed(4)),
    requestedBackM: Number(reqB.toFixed(4)),
    achievedBackM: Number(achievedB.toFixed(4)),
    supportScore: Number(supportScore.toFixed(3)),
    chosenFraction,
  };
}
