import assert from "node:assert/strict";
import test from "node:test";
import {
  BEV_UPSERT_BYTES,
  DYNAMIC_PT_BYTES,
  HEADER_BYTES,
  PACKET_HEADER_BYTES,
  UPSERT_BYTES,
  WORLD_SCHEMA_VERSION,
  createActorInterpolator,
  createWorldSyncTracker,
  lerpAngle,
  rolloutEgoPose,
  scrollBevRgba,
  unpackWorldDelta,
  unpackWorldFramePacket,
} from "../apps/live-preview/world-protocol.js";

function makePacket({ upserts = [], evicted = [], dynamic = [], bev = [] }) {
  const total =
    HEADER_BYTES +
    upserts.length * UPSERT_BYTES +
    evicted.length * 4 +
    dynamic.length * DYNAMIC_PT_BYTES +
    bev.length * BEV_UPSERT_BYTES;
  const buf = new ArrayBuffer(total);
  const view = new DataView(buf);
  view.setUint8(0, 68); // D
  view.setUint8(1, 67); // C
  view.setUint8(2, 87); // W
  view.setUint8(3, 50); // 2
  view.setUint32(4, upserts.length, true);
  view.setUint32(8, evicted.length, true);
  view.setUint32(12, dynamic.length, true);
  view.setUint32(16, bev.length, true);
  let off = HEADER_BYTES;
  for (const u of upserts) {
    view.setUint32(off, u.slot, true);
    view.setFloat32(off + 4, u.x, true);
    view.setFloat32(off + 8, u.y, true);
    view.setFloat32(off + 12, u.z, true);
    view.setFloat32(off + 16, u.radius, true);
    view.setInt8(off + 20, u.nx);
    view.setInt8(off + 21, u.ny);
    view.setInt8(off + 22, u.nz);
    view.setUint8(off + 23, u.flags);
    view.setUint8(off + 24, u.r);
    view.setUint8(off + 25, u.g);
    view.setUint8(off + 26, u.b);
    view.setUint8(off + 27, u.alpha);
    off += UPSERT_BYTES;
  }
  for (const slot of evicted) {
    view.setUint32(off, slot, true);
    off += 4;
  }
  for (const p of dynamic) {
    view.setFloat32(off, p.x, true);
    view.setFloat32(off + 4, p.y, true);
    view.setFloat32(off + 8, p.z, true);
    view.setFloat32(off + 12, p.radius, true);
    view.setUint8(off + 16, p.r);
    view.setUint8(off + 17, p.g);
    view.setUint8(off + 18, p.b);
    view.setUint8(off + 19, p.alpha);
    off += DYNAMIC_PT_BYTES;
  }
  for (const b of bev) {
    view.setUint32(off, b.cell, true);
    view.setUint8(off + 4, b.r);
    view.setUint8(off + 5, b.g);
    view.setUint8(off + 6, b.b);
    view.setUint8(off + 7, b.a);
    off += BEV_UPSERT_BYTES;
  }
  return buf;
}

test("unpackWorldDelta validates DCW2 magic, exact length, and BEV section offset", () => {
  const buf = makePacket({
    upserts: [{ slot: 7, x: 1.5, y: -1.5, z: -12, radius: 0.2, nx: 0, ny: 127, nz: 0, flags: 0, r: 90, g: 100, b: 110, alpha: 255 }],
    evicted: [3, 9],
    dynamic: [{ x: 0, y: -1, z: -6, radius: 0.15, r: 220, g: 30, b: 30, alpha: 240 }],
    bev: [{ cell: 42, r: 150, g: 155, b: 160, a: 255 }],
  });
  const parsed = unpackWorldDelta(buf);
  assert.equal(parsed.upsertsCount, 1);
  assert.equal(parsed.evictedCount, 2);
  assert.equal(parsed.dynamicCount, 1);
  assert.equal(parsed.bevCount, 1);
  assert.equal(parsed.view.getUint32(parsed.bevOffset, true), 42);
  assert.equal(parsed.view.getUint8(parsed.bevOffset + 4), 150);

  assert.throws(() => unpackWorldDelta(buf.slice(0, 12)), /Incomplete/);
  assert.throws(() => unpackWorldDelta(buf.slice(0, buf.byteLength - 4)), /mismatch/);
});

test("scrollBevRgba shifts texels in-place and clears newly exposed borders", () => {
  const size = 4;
  const buf = new Uint8Array(size * size * 4);
  const scratch = new Uint8Array(size * size * 4);
  // Put a marker pixel at (x=2, z=2).
  const idx = (2 * size + 2) * 4;
  buf.set([10, 20, 30, 255], idx);
  // Shift origin by (+1, +1) -> world texel at (2, 2) moves to (1, 1).
  scrollBevRgba(buf, scratch, size, 1, 1);
  assert.deepEqual([...buf.subarray((1 * size + 1) * 4, (1 * size + 1) * 4 + 4)], [10, 20, 30, 255]);
  assert.deepEqual([...buf.subarray(idx, idx + 4)], [0, 0, 0, 0]);
});

test("rolloutEgoPose integrates straight and curved paths and interpolator supports forward rollout", () => {
  const straight = rolloutEgoPose([0, 0, 0], 0, 10, 0, 2);
  assert.ok(Math.abs(straight.x) < 1e-6 && Math.abs(straight.z - -20) < 1e-6);
  // Positive yaw_rate turns left (-X) while advancing forward (-Z).
  const leftTurn = rolloutEgoPose([0, 0, 0], 0, 10, 0.4, 1.5);
  assert.ok(leftTurn.x < -2 && leftTurn.z < -10 && leftTurn.yaw > 0.5);

  const mid = lerpAngle(Math.PI - 0.1, -Math.PI + 0.1, 0.5);
  assert.ok(Math.abs(Math.abs(mid) - Math.PI) < 1e-6);

  const interp = createActorInterpolator({ fadeOutMs: 150, maxExtrapolateS: 0.15 });
  interp.ingest(
    [
      {
        id: 1,
        label: "car",
        dynamic: true,
        confidence: 0.9,
        box: [0.4, 0.4, 0.5, 0.6],
        position: [0, -1.5, -10],
        velocity: [10, 0, 0],
        yaw: -Math.PI / 2,
        size: [1.85, 1.48, 4.3],
        color: [210, 40, 40],
        brake: 0,
        risk: 0.2,
        future: [[5, -10]],
        age: 4,
        missed: 0,
      },
    ],
    1000,
  );
  // Forward rollout by +2.0 s moves car significantly along +X and marks static (non-animating).
  const rolled = interp.sample(1000, 2.0);
  assert.equal(rolled.items.length, 1);
  assert.ok(rolled.items[0].position[0] > 15);
  assert.equal(rolled.animating, false);
});

function makeMeta(overrides = {}) {
  const width = overrides.mesh?.width ?? 4;
  const height = overrides.mesh?.height ?? 2;
  const reset = overrides.reset ?? true;
  const seq = overrides.seq ?? (reset ? 0 : 1);
  return {
    schema_version: WORLD_SCHEMA_VERSION,
    session_id: "sess-a",
    generation: 2,
    seq,
    base_seq: reset ? null : seq - 1,
    source_id: "clip-a",
    source_frame_id: 0,
    camera_id: "sample",
    calibration_rev: 0,
    media_time_s: 0.1,
    target_time_s: 0.1,
    time_unit: "s",
    reset,
    reset_reason: reset ? "client" : "none",
    synthetic: false,
    ego: { position: [0, 0, 0], rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1] },
    mesh: {
      width,
      height,
      encoding: "uint16-le",
      units: "cm",
      zero_means: "unknown",
      byte_length: width * height * 2,
      hfov_deg: 75,
      ground_y: -1.55,
      c2w: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    },
    ...overrides,
  };
}

function makeDcw3Packet({ generation = 2, seq = 0, deltaBuf, meshCm = new Uint16Array(8) }) {
  const deltaBytes = new Uint8Array(deltaBuf);
  const meshBytes = new Uint8Array(meshCm.buffer, meshCm.byteOffset, meshCm.byteLength);
  const out = new ArrayBuffer(PACKET_HEADER_BYTES + deltaBytes.byteLength + meshBytes.byteLength);
  const view = new DataView(out);
  view.setUint8(0, 68); // D
  view.setUint8(1, 67); // C
  view.setUint8(2, 87); // W
  view.setUint8(3, 51); // 3
  view.setUint32(4, generation, true);
  view.setUint32(8, seq, true);
  view.setUint32(12, deltaBytes.byteLength, true);
  view.setUint32(16, meshBytes.byteLength, true);
  new Uint8Array(out, PACKET_HEADER_BYTES, deltaBytes.byteLength).set(deltaBytes);
  new Uint8Array(out, PACKET_HEADER_BYTES + deltaBytes.byteLength, meshBytes.byteLength).set(meshBytes);
  return out;
}

test("unpackWorldFramePacket validates DCW3 framing, inner DCW2 delta, mesh units, and identity match", () => {
  const deltaBuf = makePacket({
    upserts: [{ slot: 2, x: 1, y: -1, z: -8, radius: 0.2, nx: 0, ny: 127, nz: 0, flags: 0, r: 100, g: 120, b: 140, alpha: 255 }],
  });
  const meshCm = new Uint16Array([0, 450, 920, 0, 1100, 1250, 0, 600]);
  const meta = makeMeta({ generation: 4, seq: 0, reset: true });
  const packetBuf = makeDcw3Packet({ generation: 4, seq: 0, deltaBuf, meshCm });

  const parsed = unpackWorldFramePacket(packetBuf, meta);
  assert.equal(parsed.generation, 4);
  assert.equal(parsed.seq, 0);
  assert.equal(parsed.delta.upsertsCount, 1);
  assert.deepEqual([...parsed.meshCm], [...meshCm]);

  // Reject identity mismatch, wrong byte length, wrong units, and truncation before mutating state.
  assert.throws(() => unpackWorldFramePacket(packetBuf, makeMeta({ generation: 5, seq: 0 })), /identity mismatch/);
  assert.throws(() => unpackWorldFramePacket(packetBuf, makeMeta({ generation: 4, seq: 1, reset: false })), /identity mismatch/);
  assert.throws(() => unpackWorldFramePacket(packetBuf.slice(0, packetBuf.byteLength - 2), meta), /length mismatch/);
  assert.throws(
    () => unpackWorldFramePacket(packetBuf, makeMeta({ generation: 4, seq: 0, mesh: { ...meta.mesh, units: "mm" } })),
    /Unsupported live-world mesh format/,
  );
});

test("createWorldSyncTracker guards stale replies, repeated seq=0 resets, missing predecessors, and stale overlays", () => {
  const sync = createWorldSyncTracker();
  sync.beginSession({ sessionId: "sess-a", sourceId: "clip-a", cameraId: "sample", calibrationRev: 1 });

  // Incremental delta before initial reset is rejected with requireReset=true.
  const noInit = sync.evaluateFrameReply(
    makeMeta({ generation: 2, seq: 1, base_seq: 0, reset: false, source_frame_id: 0, calibration_rev: 1 }),
    { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 0, calibrationRev: 1 },
  );
  assert.equal(noInit.ok, false);
  assert.equal(noInit.requireReset, true);

  // Valid initial reset gen=2 seq=0 succeeds.
  const m0 = makeMeta({ generation: 2, seq: 0, reset: true, source_frame_id: 1, calibration_rev: 1 });
  assert.equal(
    sync.evaluateFrameReply(m0, { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 1, calibrationRev: 1 }).ok,
    true,
  );
  sync.commitFrame(m0);

  // Valid incremental gen=2 seq=1 (base_seq=0) succeeds.
  const m1 = makeMeta({ generation: 2, seq: 1, base_seq: 0, reset: false, source_frame_id: 2, calibration_rev: 1 });
  assert.equal(
    sync.evaluateFrameReply(m1, { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 2, calibrationRev: 1 }).ok,
    true,
  );
  sync.commitFrame(m1);

  // Delayed reset from an older generation (gen=1, seq=0) must NOT reset current generation 2.
  const delayedReset = sync.evaluateFrameReply(
    makeMeta({ generation: 1, seq: 0, reset: true, source_frame_id: 3, calibration_rev: 1 }),
    { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 3, calibrationRev: 1 },
  );
  assert.equal(delayedReset.ok, false);
  assert.equal(delayedReset.reason, "stale_generation_reset");
  assert.equal(delayedReset.requireReset, false);

  // Missing predecessor (gen=2, seq=3, base_seq=2 while client is at seq=1) must fail and request reset.
  const missingPred = sync.evaluateFrameReply(
    makeMeta({ generation: 2, seq: 3, base_seq: 2, reset: false, source_frame_id: 4, calibration_rev: 1 }),
    { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 4, calibrationRev: 1 },
  );
  assert.equal(missingPred.ok, false);
  assert.equal(missingPred.reason, "missing_predecessor");
  assert.equal(missingPred.requireReset, true);

  // Synthetic warm-up frame and stale-session replies are rejected cleanly.
  assert.equal(
    sync.evaluateFrameReply(
      makeMeta({ generation: 3, seq: 0, reset: true, synthetic: true, source_frame_id: 5, calibration_rev: 1 }),
      { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 5, calibrationRev: 1 },
    ).reason,
    "synthetic_frame_rejected",
  );
  assert.equal(
    sync.evaluateFrameReply(
      makeMeta({ session_id: "sess-other", generation: 3, seq: 0, reset: true, source_frame_id: 5, calibration_rev: 1 }),
      { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 5, calibrationRev: 1 },
    ).reason,
    "stale_session",
  );

  // Repeated seq=0 after a valid scene cut (strictly newer generation 3) is accepted.
  const cut = makeMeta({
    generation: 3,
    seq: 0,
    reset: true,
    reset_reason: "cut",
    source_frame_id: 6,
    calibration_rev: 1,
  });
  assert.equal(
    sync.evaluateFrameReply(cut, { sessionId: "sess-a", sourceId: "clip-a", sourceFrameId: 6, calibrationRev: 1 }).action,
    "reset_and_apply",
  );
  sync.commitFrame(cut);
  assert.equal(sync.snapshot().appliedGeneration, 3);
  assert.equal(sync.snapshot().appliedSeq, 0);
  assert.equal(sync.snapshot().counters.cutResets, 1);

  // Overlay validation: accepts matching viewRev/worldSeq, rejects after camera orbit or rollout change.
  const viewRev = sync.bumpViewRev();
  const stamp = { worldSeq: 0, viewRev, rolloutS: 0 };
  const overlayMeta = {
    schema_version: WORLD_SCHEMA_VERSION,
    kind: "view",
    session_id: "sess-a",
    generation: 3,
    world_seq: 0,
    source_id: "clip-a",
    calibration_rev: 1,
    view_rev: viewRev,
    rollout_s: 0,
  };
  assert.equal(sync.evaluateOverlayReply(overlayMeta, stamp).ok, true);
  assert.equal(sync.evaluateOverlayReply(overlayMeta, stamp, 1).reason, "overlay_world_advanced");
  sync.commitFrame({ ...cut, seq: 1, base_seq: 0, reset: false, reset_reason: null });
  assert.equal(sync.evaluateOverlayReply(overlayMeta, stamp).reason, "overlay_world_advanced");
  assert.equal(sync.evaluateOverlayReply(overlayMeta, stamp, 0).ok, true);
  sync.bumpViewRev();
  assert.equal(sync.evaluateOverlayReply(overlayMeta, stamp, 0).reason, "overlay_view_changed");
  assert.equal(
    sync.evaluateOverlayReply({ ...overlayMeta, kind: "bev", generation: 2 }).reason,
    "overlay_generation_changed",
  );
});
