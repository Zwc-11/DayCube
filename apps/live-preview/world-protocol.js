// Pure binary unpacker for DCW2 live world-model deltas, BEV scroller, and 60 FPS actor/ego rollout.
// Zero Three.js/DOM dependencies so Node unit tests verify every wire and kinematic invariant directly.

export const WORLD_MAGIC = "DCW2";
export const HEADER_BYTES = 20;
export const UPSERT_BYTES = 28;
export const EVICT_BYTES = 4;
export const DYNAMIC_PT_BYTES = 20;
export const BEV_UPSERT_BYTES = 8;

export function unpackWorldDelta(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < HEADER_BYTES) {
    throw Error("Incomplete live-world header.");
  }
  const view = new DataView(buffer);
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
  if (buffer.byteLength !== expected) {
    throw Error(`Live-world packet length mismatch: got ${buffer.byteLength}, expected ${expected}.`);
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
