// Pure binary unpacker for DCW2 deltas and DCW3 atomic frame+mesh packets, sync state machine,
// BEV scroller, and 60 FPS actor/ego rollout.
// Zero Three.js/DOM dependencies so Node unit tests verify every wire, ownership, and kinematic invariant directly.

export const WORLD_SCHEMA_VERSION = 2;
export const WORLD_MAGIC = "DCW2";
export const WORLD_PACKET_MAGIC = "DCW3";
export const HEADER_BYTES = 20;
export const PACKET_HEADER_BYTES = 20;
export const UPSERT_BYTES = 28;
export const EVICT_BYTES = 4;
export const DYNAMIC_PT_BYTES = 20;
export const BEV_UPSERT_BYTES = 8;

export function unpackWorldDelta(buffer, byteOffset = 0, byteLength = buffer?.byteLength ?? 0) {
  if (
    !(buffer instanceof ArrayBuffer) ||
    byteOffset < 0 ||
    byteLength < HEADER_BYTES ||
    byteOffset + byteLength > buffer.byteLength
  ) {
    throw Error("Incomplete live-world header.");
  }
  const view = new DataView(buffer, byteOffset, byteLength);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  if (magic !== WORLD_MAGIC) throw Error("Unexpected live-world packet magic.");
  const upsertsCount = view.getUint32(4, true);
  const evictedCount = view.getUint32(8, true);
  const dynamicCount = view.getUint32(12, true);
  const bevCount = view.getUint32(16, true);
  const expected =
    HEADER_BYTES +
    upsertsCount * UPSERT_BYTES +
    evictedCount * EVICT_BYTES +
    dynamicCount * DYNAMIC_PT_BYTES +
    bevCount * BEV_UPSERT_BYTES;
  if (byteLength !== expected) {
    throw Error(`Live-world packet length mismatch: got ${byteLength}, expected ${expected}.`);
  }
  const evictedOffset = HEADER_BYTES + upsertsCount * UPSERT_BYTES;
  const dynamicOffset = evictedOffset + evictedCount * EVICT_BYTES;
  const bevOffset = dynamicOffset + dynamicCount * DYNAMIC_PT_BYTES;
  return {
    view,
    upsertsCount,
    evictedCount,
    dynamicCount,
    bevCount,
    upsertsOffset: HEADER_BYTES,
    evictedOffset,
    dynamicOffset,
    bevOffset,
  };
}

function isFiniteArray(arr, expectedLen) {
  if (!Array.isArray(arr) || arr.length !== expectedLen) return false;
  for (let i = 0; i < expectedLen; i++) {
    if (typeof arr[i] !== "number" || !Number.isFinite(arr[i])) return false;
  }
  return true;
}

/** Validate v2 live-world metadata identity, timestamps, units, and mesh bounds before mutating scene state. */
export function validateWorldMeta(meta) {
  if (!meta || typeof meta !== "object") throw Error("Missing live-world metadata.");
  if (meta.schema_version !== WORLD_SCHEMA_VERSION) {
    throw Error(`Unsupported live-world schema_version: ${meta.schema_version}.`);
  }
  if (typeof meta.session_id !== "string" || !meta.session_id) {
    throw Error("Missing live-world session_id.");
  }
  if (!Number.isInteger(meta.generation) || meta.generation < 1) {
    throw Error(`Invalid live-world generation: ${meta.generation}.`);
  }
  if (!Number.isInteger(meta.seq) || meta.seq < 0) {
    throw Error(`Invalid live-world seq: ${meta.seq}.`);
  }
  if (typeof meta.reset !== "boolean") {
    throw Error("Invalid live-world reset flag.");
  }
  if (meta.reset) {
    if (meta.seq !== 0 || meta.base_seq !== null) {
      throw Error(`Reset frame must have seq=0 and base_seq=null (got seq=${meta.seq}, base_seq=${meta.base_seq}).`);
    }
  } else if (!Number.isInteger(meta.base_seq) || meta.base_seq !== meta.seq - 1) {
    throw Error(`Incremental frame must have base_seq=seq-1 (got seq=${meta.seq}, base_seq=${meta.base_seq}).`);
  }
  if (typeof meta.media_time_s !== "number" || !Number.isFinite(meta.media_time_s) || meta.media_time_s < 0) {
    throw Error("Invalid live-world media_time_s.");
  }
  if (typeof meta.target_time_s !== "number" || !Number.isFinite(meta.target_time_s) || meta.target_time_s < 0) {
    throw Error("Invalid live-world target_time_s.");
  }
  if (meta.time_unit !== "s") {
    throw Error(`Unsupported live-world time_unit: ${meta.time_unit}.`);
  }
  if (typeof meta.synthetic !== "boolean") {
    throw Error("Missing live-world synthetic flag.");
  }
  if (!meta.ego || !isFiniteArray(meta.ego.position, 3) || !isFiniteArray(meta.ego.rotation, 9)) {
    throw Error("Invalid live-world ego pose.");
  }
  if (!meta.mesh || typeof meta.mesh !== "object") {
    throw Error("Missing live-world mesh descriptor.");
  }
  const { width, height, encoding, units, zero_means: zeroMeans, byte_length: byteLength, c2w } = meta.mesh;
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
    throw Error("Invalid live-world mesh dimensions.");
  }
  if (encoding !== "uint16-le" || units !== "cm" || zeroMeans !== "unknown") {
    throw Error(`Unsupported live-world mesh format (${encoding}/${units}/${zeroMeans}).`);
  }
  if (byteLength !== width * height * 2) {
    throw Error(`Live-world mesh byte_length mismatch: got ${byteLength}, expected ${width * height * 2}.`);
  }
  if (!isFiniteArray(c2w, 12)) {
    throw Error("Invalid live-world mesh c2w transform.");
  }
  return meta;
}

/**
 * Unpack an atomic DCW3 frame response binding the inner DCW2 delta and its matching uint16-le cm depth grid.
 * When ``meta`` is provided, validates schema, generation, sequence, units, and exact byte counts before returning.
 */
export function unpackWorldFramePacket(buffer, meta = null) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < PACKET_HEADER_BYTES) {
    throw Error("Incomplete live-world frame packet header.");
  }
  const header = new DataView(buffer, 0, PACKET_HEADER_BYTES);
  const magic = String.fromCharCode(
    header.getUint8(0),
    header.getUint8(1),
    header.getUint8(2),
    header.getUint8(3),
  );
  if (magic !== WORLD_PACKET_MAGIC) {
    throw Error(`Unexpected live-world frame packet magic: ${magic}.`);
  }
  const generation = header.getUint32(4, true);
  const seq = header.getUint32(8, true);
  const deltaBytes = header.getUint32(12, true);
  const meshBytes = header.getUint32(16, true);
  if (generation < 1) throw Error(`Invalid DCW3 packet generation: ${generation}.`);
  if (PACKET_HEADER_BYTES + deltaBytes + meshBytes !== buffer.byteLength) {
    throw Error(
      `DCW3 packet length mismatch: got ${buffer.byteLength}, expected ${PACKET_HEADER_BYTES + deltaBytes + meshBytes}.`,
    );
  }
  if (meshBytes % 2 !== 0) {
    throw Error(`DCW3 mesh byte length must be even (uint16-le cm), got ${meshBytes}.`);
  }
  const delta = unpackWorldDelta(buffer, PACKET_HEADER_BYTES, deltaBytes);
  const meshOffset = PACKET_HEADER_BYTES + deltaBytes;
  const meshCm =
    meshOffset % 2 === 0
      ? new Uint16Array(buffer, meshOffset, meshBytes / 2)
      : new Uint16Array(buffer.slice(meshOffset, meshOffset + meshBytes));

  if (meta !== null) {
    validateWorldMeta(meta);
    if (generation !== meta.generation || seq !== meta.seq) {
      throw Error(
        `DCW3 identity mismatch: packet=(gen ${generation}, seq ${seq}) vs meta=(gen ${meta.generation}, seq ${meta.seq}).`,
      );
    }
    if (meshBytes !== meta.mesh.byte_length) {
      throw Error(`DCW3 mesh byte length mismatch: packet=${meshBytes}, meta=${meta.mesh.byte_length}.`);
    }
  }
  return {
    format: WORLD_PACKET_MAGIC,
    generation,
    seq,
    deltaBytes,
    meshBytes,
    delta,
    meshCm,
  };
}

/**
 * Pure ownership and ordering state machine for live-world updates and async diffusion overlays.
 * Rejects stale sessions/generations, prevents delayed replies from resetting a newer generation,
 * detects missing map predecessors before mutating scene state, and invalidates stale overlays.
 */
export function createWorldSyncTracker() {
  let sessionId = null;
  let sourceId = null;
  let cameraId = "default";
  let calibrationRev = 0;
  let appliedGeneration = null;
  let appliedSeq = null;
  let appliedMediaTimeS = null;
  let appliedTargetTimeS = null;
  let viewRev = 0;
  let state = "idle"; // "idle" | "initializing" | "live" | "recovering" | "unavailable"
  let lastReason = null;
  const counters = {
    sourceCallbacks: 0,
    skippedInputs: 0,
    acceptedUpdates: 0,
    rejectedStale: 0,
    missingPredecessors: 0,
    cutResets: 0,
    recoveryResets: 0,
    overlayInvalidations: 0,
  };

  function beginSession({
    sessionId: nextSessionId,
    sourceId: nextSourceId,
    cameraId: nextCameraId = "default",
    calibrationRev: nextCalRev = calibrationRev,
  }) {
    sessionId = nextSessionId;
    sourceId = nextSourceId;
    cameraId = nextCameraId;
    calibrationRev = nextCalRev;
    appliedGeneration = null;
    appliedSeq = null;
    appliedMediaTimeS = null;
    appliedTargetTimeS = null;
    state = "initializing";
    lastReason = null;
  }

  function markIdle() {
    sessionId = null;
    sourceId = null;
    appliedGeneration = null;
    appliedSeq = null;
    appliedMediaTimeS = null;
    appliedTargetTimeS = null;
    state = "idle";
    lastReason = null;
  }

  function markRecovering(reason) {
    state = "recovering";
    lastReason = reason;
    counters.recoveryResets++;
  }

  function markUnavailable(reason) {
    state = "unavailable";
    lastReason = reason;
  }

  function setCalibrationRev(nextRev) {
    calibrationRev = nextRev;
  }

  function bumpViewRev() {
    viewRev += 1;
    return viewRev;
  }

  function recordSourceCallback() {
    counters.sourceCallbacks++;
  }

  function recordSkippedInput(count = 1) {
    counters.skippedInputs += Math.max(0, count);
  }

  function evaluateFrameReply(meta, request = {}) {
    try {
      validateWorldMeta(meta);
    } catch (error) {
      counters.missingPredecessors++;
      return { ok: false, reason: error.message || "invalid_meta", requireReset: true };
    }
    if (meta.synthetic) {
      counters.rejectedStale++;
      return { ok: false, reason: "synthetic_frame_rejected", requireReset: false };
    }
    if (sessionId !== null && meta.session_id !== sessionId) {
      counters.rejectedStale++;
      return { ok: false, reason: "stale_session", requireReset: false };
    }
    if (request.sessionId && meta.session_id !== request.sessionId) {
      counters.rejectedStale++;
      return { ok: false, reason: "mismatched_session", requireReset: false };
    }
    if (request.sourceId && meta.source_id !== request.sourceId) {
      counters.rejectedStale++;
      return { ok: false, reason: "stale_source", requireReset: false };
    }
    if (request.sourceFrameId != null && meta.source_frame_id !== request.sourceFrameId) {
      counters.rejectedStale++;
      return { ok: false, reason: "stale_source_frame", requireReset: false };
    }
    if (request.calibrationRev != null && meta.calibration_rev !== request.calibrationRev) {
      counters.rejectedStale++;
      return { ok: false, reason: "stale_calibration", requireReset: false };
    }

    if (meta.reset) {
      // A delayed reset reply from an earlier (or already active) generation cannot reset the current generation.
      if (appliedGeneration !== null && meta.generation <= appliedGeneration) {
        counters.rejectedStale++;
        return { ok: false, reason: "stale_generation_reset", requireReset: false };
      }
      return { ok: true, action: "reset_and_apply" };
    }

    if (appliedGeneration === null || appliedSeq === null) {
      counters.missingPredecessors++;
      return { ok: false, reason: "missing_initial_reset", requireReset: true };
    }
    if (meta.generation < appliedGeneration) {
      counters.rejectedStale++;
      return { ok: false, reason: "stale_generation", requireReset: false };
    }
    if (meta.generation > appliedGeneration) {
      counters.missingPredecessors++;
      return { ok: false, reason: "missing_generation_reset", requireReset: true };
    }
    if (meta.base_seq !== appliedSeq || meta.seq !== appliedSeq + 1) {
      counters.missingPredecessors++;
      return { ok: false, reason: "missing_predecessor", requireReset: true };
    }
    return { ok: true, action: "apply_delta" };
  }

  function commitFrame(meta) {
    appliedGeneration = meta.generation;
    appliedSeq = meta.seq;
    appliedMediaTimeS = meta.media_time_s;
    appliedTargetTimeS = meta.target_time_s;
    state = "live";
    lastReason = null;
    counters.acceptedUpdates++;
    if (meta.reset_reason === "cut") counters.cutResets++;
  }

  function evaluateOverlayReply(diffMeta, captureStamp = null, displayedSeq = appliedSeq) {
    if (!diffMeta || typeof diffMeta !== "object") {
      counters.overlayInvalidations++;
      return { ok: false, reason: "invalid_overlay_meta" };
    }
    if (diffMeta.schema_version !== WORLD_SCHEMA_VERSION) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "unsupported_overlay_schema" };
    }
    if (sessionId === null || appliedGeneration === null) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "no_active_world" };
    }
    if (diffMeta.session_id !== sessionId) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "overlay_session_changed" };
    }
    if (diffMeta.generation !== appliedGeneration) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "overlay_generation_changed" };
    }
    if (sourceId !== null && diffMeta.source_id !== null && diffMeta.source_id !== sourceId) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "overlay_source_changed" };
    }
    if (diffMeta.calibration_rev !== null && diffMeta.calibration_rev !== calibrationRev) {
      counters.overlayInvalidations++;
      return { ok: false, reason: "overlay_calibration_changed" };
    }
    if (diffMeta.kind === "view" && captureStamp) {
      if (diffMeta.world_seq !== captureStamp.worldSeq || displayedSeq !== captureStamp.worldSeq) {
        counters.overlayInvalidations++;
        return { ok: false, reason: "overlay_world_advanced" };
      }
      if (diffMeta.view_rev !== captureStamp.viewRev || viewRev !== captureStamp.viewRev) {
        counters.overlayInvalidations++;
        return { ok: false, reason: "overlay_view_changed" };
      }
      if (Math.abs((diffMeta.rollout_s ?? 0) - (captureStamp.rolloutS ?? 0)) > 1e-3) {
        counters.overlayInvalidations++;
        return { ok: false, reason: "overlay_rollout_changed" };
      }
    }
    return { ok: true, reason: null };
  }

  function snapshot() {
    return {
      sessionId,
      sourceId,
      cameraId,
      calibrationRev,
      appliedGeneration,
      appliedSeq,
      appliedMediaTimeS,
      appliedTargetTimeS,
      viewRev,
      state,
      lastReason,
      counters: { ...counters },
    };
  }

  return {
    beginSession,
    markIdle,
    markRecovering,
    markUnavailable,
    setCalibrationRev,
    bumpViewRev,
    recordSourceCallback,
    recordSkippedInput,
    evaluateFrameReply,
    commitFrame,
    evaluateOverlayReply,
    snapshot,
  };
}

/** Scroll a square RGBA BEV buffer by (-shiftZ, -shiftX) using a caller-owned scratch buffer (zero allocs). */
export function scrollBevRgba(dst, scratch, size, shiftX, shiftZ) {
  if (shiftX === 0 && shiftZ === 0) return;
  if (Math.abs(shiftX) >= size || Math.abs(shiftZ) >= size) {
    dst.fill(0);
    return;
  }
  scratch.fill(0);
  const rowBytes = size * 4;
  const srcX0 = Math.max(0, shiftX);
  const dstX0 = Math.max(0, -shiftX);
  const copyCols = size - Math.abs(shiftX);
  const copyBytes = copyCols * 4;
  for (let dstZ = 0; dstZ < size; dstZ++) {
    const srcZ = dstZ + shiftZ;
    if (srcZ < 0 || srcZ >= size) continue;
    const srcStart = srcZ * rowBytes + srcX0 * 4;
    const dstStart = dstZ * rowBytes + dstX0 * 4;
    scratch.set(dst.subarray(srcStart, srcStart + copyBytes), dstStart);
  }
  dst.set(scratch);
}

export function wrapAngle(angle) {
  const twoPi = Math.PI * 2;
  return ((((angle + Math.PI) % twoPi) + twoPi) % twoPi) - Math.PI;
}

export function lerpAngle(from, to, t) {
  return wrapAngle(from + wrapAngle(to - from) * t);
}

/** Bicycle-model ego forward rollout [x, z, yaw] at horizon t >= 0 seconds. */
export function rolloutEgoPose(pos, yaw, speedMps, yawRateRps, horizonS) {
  const [x, , z] = pos;
  const t = Math.max(0, horizonS);
  if (t <= 1e-4 || speedMps < 0.2) return { x, z, yaw };
  if (Math.abs(yawRateRps) < 1e-3) {
    return {
      x: x - Math.sin(yaw) * speedMps * t,
      z: z - Math.cos(yaw) * speedMps * t,
      yaw,
    };
  }
  const r = speedMps / yawRateRps;
  const theta = yaw + yawRateRps * t;
  return {
    x: x + r * (Math.cos(theta) - Math.cos(yaw)),
    z: z - r * (Math.sin(theta) - Math.sin(yaw)),
    yaw: wrapAngle(theta),
  };
}

/**
 * Maintains smoothly interpolated 60 FPS world poses for tracked road actors between 10–20 Hz
 * neural updates, and supports interactive World Model forward rollout (+0..+3 s).
 */
export function createActorInterpolator({ fadeOutMs = 180, maxExtrapolateS = 0.16 } = {}) {
  const entries = new Map();
  let lastIngestMs = 0;

  function clear() {
    entries.clear();
    lastIngestMs = 0;
  }

  function ingest(actors, nowMs) {
    lastIngestMs = nowMs;
    const seen = new Set();
    for (const actor of actors) {
      seen.add(actor.id);
      const prev = entries.get(actor.id);
      if (!prev) {
        entries.set(actor.id, {
          id: actor.id,
          label: actor.label,
          dynamic: actor.dynamic,
          confidence: actor.confidence,
          box: actor.box,
          age: actor.age,
          missed: actor.missed,
          fromPos: [...actor.position],
          toPos: [...actor.position],
          vel: [...actor.velocity],
          fromYaw: actor.yaw,
          toYaw: actor.yaw,
          size: [...actor.size],
          color: [...actor.color],
          brake: actor.brake,
          risk: actor.risk ?? 0,
          future: actor.future ?? [],
          updatedMs: nowMs,
          vanishedMs: null,
        });
      } else {
        const cur = sampleEntry(prev, nowMs, 0);
        prev.label = actor.label;
        prev.dynamic = actor.dynamic;
        prev.confidence = actor.confidence;
        prev.box = actor.box;
        prev.age = actor.age;
        prev.missed = actor.missed;
        prev.fromPos = cur.position;
        prev.toPos = [...actor.position];
        prev.vel = [...actor.velocity];
        prev.fromYaw = cur.yaw;
        prev.toYaw = actor.yaw;
        prev.size = [
          prev.size[0] * 0.65 + actor.size[0] * 0.35,
          prev.size[1] * 0.65 + actor.size[1] * 0.35,
          prev.size[2] * 0.65 + actor.size[2] * 0.35,
        ];
        prev.color = [...actor.color];
        prev.brake = actor.brake;
        prev.risk = actor.risk ?? 0;
        prev.future = actor.future ?? [];
        prev.updatedMs = nowMs;
        prev.vanishedMs = null;
      }
    }
    for (const entry of entries.values()) {
      if (!seen.has(entry.id) && entry.vanishedMs === null) {
        const cur = sampleEntry(entry, nowMs, 0);
        entry.fromPos = cur.position;
        entry.toPos = cur.position;
        entry.fromYaw = cur.yaw;
        entry.toYaw = cur.yaw;
        entry.vanishedMs = nowMs;
      }
    }
  }

  function sampleEntry(entry, nowMs, rolloutS = 0) {
    const dtMs = Math.max(0, nowMs - entry.updatedMs);
    const blend = rolloutS > 0 ? 1 : Math.min(1, dtMs / 95);
    let extraS = 0;
    if (entry.dynamic) {
      if (rolloutS > 0) {
        extraS = (1 - Math.exp(-0.22 * rolloutS)) / 0.22;
      } else {
        extraS = Math.min(maxExtrapolateS, Math.max(0, (dtMs - 55) / 1000));
      }
    }
    const x = entry.fromPos[0] + (entry.toPos[0] - entry.fromPos[0]) * blend + entry.vel[0] * extraS;
    const y = entry.fromPos[1] + (entry.toPos[1] - entry.fromPos[1]) * blend + (rolloutS > 0 ? 0 : entry.vel[1] * extraS * 0.25);
    const z = entry.fromPos[2] + (entry.toPos[2] - entry.fromPos[2]) * blend + entry.vel[2] * extraS;
    const yaw = lerpAngle(entry.fromYaw, entry.toYaw, blend);
    let opacity = 1;
    if (entry.vanishedMs !== null) {
      opacity = Math.max(0, 1 - (nowMs - entry.vanishedMs) / fadeOutMs);
    } else if (entry.missed > 0) {
      opacity = Math.max(0.35, 1 - entry.missed * 0.2);
    }
    return {
      id: entry.id,
      label: entry.label,
      dynamic: entry.dynamic,
      confidence: entry.confidence,
      box: entry.box,
      position: [x, y, z],
      velocity: entry.vel,
      yaw,
      size: entry.size,
      color: entry.color,
      brake: entry.brake,
      risk: entry.risk,
      future: entry.future,
      opacity,
      age: entry.age,
      missed: entry.missed,
    };
  }

  function sample(nowMs, rolloutS = 0) {
    const items = [];
    let animating = false;
    for (const [id, entry] of entries) {
      if (entry.vanishedMs !== null && nowMs - entry.vanishedMs >= fadeOutMs) {
        entries.delete(id);
        continue;
      }
      const item = sampleEntry(entry, nowMs, rolloutS);
      if (item.opacity > 0.02) items.push(item);
      const speed = Math.hypot(entry.vel[0], entry.vel[2]);
      if (
        rolloutS === 0 &&
        (entry.vanishedMs !== null ||
          nowMs - entry.updatedMs < 130 ||
          (entry.dynamic && speed > 0.25 && nowMs - entry.updatedMs < 55 + maxExtrapolateS * 1000))
      ) {
        animating = true;
      }
    }
    return {
      items,
      animating: rolloutS === 0 && (animating || (lastIngestMs > 0 && nowMs - lastIngestMs < 130)),
    };
  }

  return { clear, ingest, sample };
}
