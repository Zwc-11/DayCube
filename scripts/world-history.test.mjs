import assert from "node:assert/strict";
import test from "node:test";
import {
  buildPhotographicGeometry,
  cameraDisplacement,
  carveHistorySlotAgainstLive,
  createBufferedTimeline,
  createHistoryPolicy,
  rebuildValidatedIndices,
  selectAdaptiveCameraOffset,
} from "../apps/live-preview/world-history.js";

const IDENTITY_C2W = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

function c2wAt(x, y, z, yaw = 0) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return [c, 0, s, x, 0, 1, 0, y, -s, 0, c, z];
}

test("buildPhotographicGeometry handles portrait frames without truncation and rejects stretched seams", () => {
  // Portrait 16x24 depth wall at 6 m with a sharp depth cliff to 20 m on the right half.
  const w = 16;
  const h = 24;
  const cm = new Uint16Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      cm[y * w + x] = x < 8 ? 600 : 2000;
    }
  }
  const pos = new Float32Array(w * h * 3);
  const uvs = new Float32Array(w * h * 2);
  const idx = new Uint32Array((w - 1) * (h - 1) * 6);
  const mask = new Uint8Array(w * h);

  const built = buildPhotographicGeometry(cm, w, h, w, IDENTITY_C2W, 65, pos, uvs, idx, mask);
  assert.equal(built.validVertexCount, w * h);
  assert.ok(built.triangleCount > 200, "Both flat halves must produce clean triangles");
  assert.ok(built.rejectedStretched >= (h - 1) * 2, "Depth cliff seam column must be torn/rejected");
  // Bottom row of portrait frame is preserved (non-zero Y in world space, not truncated).
  const bottomIdx = (h - 1) * w + 4;
  assert.equal(mask[bottomIdx], 1);
  assert.ok(pos[bottomIdx * 3 + 1] < -1.0, "Portrait bottom row must be back-projected cleanly");
});

test("carveHistorySlotAgainstLive erases stale walls while preserving occluded and missing-depth regions", () => {
  const w = 24;
  const h = 16;
  // Historical keyframe has a stale ghost wall at 5.0 m in the middle and background at 12.0 m.
  const histCm = new Uint16Array(w * h).fill(1200);
  for (let y = 4; y < 12; y++) {
    for (let x = 6; x < 18; x++) {
      histCm[y * w + x] = 500;
    }
  }
  const pos = new Float32Array(w * h * 3);
  const uvs = new Float32Array(w * h * 2);
  const idx = new Uint32Array((w - 1) * (h - 1) * 6);
  const mask = new Uint8Array(w * h);
  buildPhotographicGeometry(histCm, w, h, w, IDENTITY_C2W, 75, pos, uvs, idx, mask);

  // Live frame sees cleanly through the right side of the ghost (12 m), has an occluder on the left (3 m),
  // and has missing/masked depth (0) on rows 4..5.
  const liveCm = new Uint16Array(w * h).fill(1200);
  for (let y = 4; y < 12; y++) {
    for (let x = 6; x < 10; x++) liveCm[y * w + x] = 300; // closer occluder
  }
  for (let y = 4; y < 6; y++) {
    for (let x = 10; x < 18; x++) liveCm[y * w + x] = 0; // missing/dynamic depth
  }

  const carved = carveHistorySlotAgainstLive(pos, mask, w * h, liveCm, w, h, IDENTITY_C2W, 75);
  assert.ok(carved.carvedCount >= 20, "Stale ghost seen through by farther live depth must be carved");
  // Missing-depth region must NOT be carved.
  assert.equal(mask[4 * w + 14], 1, "Missing live depth must not carve stored geometry");
  // Closer-occluder region must NOT be carved.
  assert.equal(mask[8 * w + 7], 1, "Closer occluder must not carve stored geometry behind it");
  // Contradicted interior of stale wall MUST be carved.
  assert.equal(mask[8 * w + 14], 0, "Reliable farther live depth must carve stale wall");

  const rebuilt = rebuildValidatedIndices(pos, histCm, mask, w, h, w, IDENTITY_C2W, 75, idx);
  assert.ok(rebuilt.indexCount > 0);
});

test("createHistoryPolicy enforces 1/3/5/8 slot caps, byte budgets, pose quality gating, and expiry", () => {
  const policy = createHistoryPolicy({
    maxSlots: 3,
    maxBytes: 2_500_000,
    maxRenderHistory: 2,
    maxAgeS: 4.0,
    minPoseQuality: 0.45,
  });

  // Degraded pose is never admitted into persistent history.
  assert.equal(
    policy.shouldAdmitKeyframe({ c2w: c2wAt(0, 0, -2), trackingOk: false, poseQuality: 0.9, mediaTimeS: 0.2 }).admit,
    false,
  );
  assert.equal(
    policy.shouldAdmitKeyframe({ c2w: c2wAt(0, 0, -2), trackingOk: true, poseQuality: 0.2, mediaTimeS: 0.2 }).admit,
    false,
  );

  // Admit 3 historical frames while driving forward; slot cap (3 total = 1 live + 2 history) & byte cap evict oldest.
  const f1 = { generation: 1, seq: 1, mediaTimeS: 1.0, c2w: c2wAt(0, 0, -1), trackingOk: true, poseQuality: 0.9, sharpness: 5 };
  assert.equal(policy.shouldAdmitKeyframe(f1).admit, true);
  policy.recordAdmitted(1, f1, { byteSize: 900_000, initialVertices: 1000 });

  const f2 = { generation: 1, seq: 5, mediaTimeS: 2.0, c2w: c2wAt(0, 0, -3), trackingOk: true, poseQuality: 0.9, sharpness: 5 };
  assert.equal(policy.shouldAdmitKeyframe(f2).admit, true);
  policy.recordAdmitted(2, f2, { byteSize: 900_000, initialVertices: 1000 });

  const f3 = { generation: 1, seq: 9, mediaTimeS: 3.0, c2w: c2wAt(0, 0, -5), trackingOk: true, poseQuality: 0.9, sharpness: 5 };
  assert.equal(policy.shouldAdmitKeyframe(f3).admit, true);
  policy.recordAdmitted(3, f3, { byteSize: 900_000, initialVertices: 1000 });

  const evicted = policy.enforceBounds(c2wAt(0, 0, -5), 3.0, 400_000);
  assert.ok(evicted.length >= 1);
  const stats = policy.getStats(400_000);
  assert.ok(stats.activeHistorySlots <= 2, "History slot count bounded by maxSlots - 1");
  assert.ok(stats.totalBytes <= 2_500_000, "Total bytes bounded by maxBytes");

  // Switching to single-slot fallback (1) immediately clears all historical slots.
  const cleared = policy.setMaxSlots(1);
  assert.ok(cleared.length >= 1);
  assert.equal(policy.getStats(400_000).activeHistorySlots, 0);
});

test("createBufferedTimeline isolates Live mode, refines 500 ms window, and enforces 1 s / 2 s deadlines", () => {
  const tl = createBufferedTimeline({ lookaheadS: 0.5, maxDeadlineS: 1.0, hardDropS: 2.0, maxEntries: 12 });
  const makeEntry = (seq, t, x, receivedMs) => ({
    generation: 2,
    seq,
    mediaTimeS: t,
    receivedMs,
    ego: {
      position: [x, 0, -x],
      rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      velocity: [1, 0, -1],
      speed_mps: 1.4,
      ground_y: -1.5,
      tracking_ok: true,
      pose_quality: 0.9,
    },
    actors: [{ id: 1, dynamic: true, position: [x + 2, 0, -5], velocity: [1, 0, 0], yaw: 0 }],
    byteSize: 100_000,
  });

  tl.push(makeEntry(0, 1.0, 0.0, 1000));
  tl.push(makeEntry(1, 1.25, 0.25, 1250));
  tl.push(makeEntry(2, 1.5, 0.5, 1500));
  tl.push(makeEntry(3, 1.75, 0.75, 1750));

  // Live mode strictly returns latest with zero future fill entries.
  const livePlan = tl.select(1780, 1.78, "live");
  assert.equal(livePlan.primary.seq, 3);
  assert.equal(livePlan.fillEntries.length, 0);

  // Buffered mode at ingest=1.78 selects primary <= 1.28 (seq 1 @ 1.25s) and fill frames in (1.25, 1.75].
  const bufPlan = tl.select(1780, 1.78, "buffered");
  assert.equal(bufPlan.primary.seq, 1);
  assert.equal(bufPlan.fillEntries.length, 2);
  assert.deepEqual(
    bufPlan.fillEntries.map((e) => e.seq),
    [2, 3],
  );
  assert.equal(bufPlan.deadlineMissed, false);
  // Raw primary entry stays immutable while refinedEgo interpolates smoothly.
  assert.equal(bufPlan.primary.ego.position[0], 0.25);
  assert.ok(bufPlan.refinedEgo.position[0] > 0.25 && bufPlan.refinedEgo.position[0] < 0.5);
  const aligned = tl.select(1780, 1.78, "buffered", false);
  assert.equal(aligned.refinedEgo, aligned.primary.ego);
  assert.equal(aligned.refinedActors, aligned.primary.actors);

  // Hard drop (> 2 s behind) drops optional fill and catches up to latest.
  const latePlan = tl.select(4500, 4.5, "buffered");
  assert.equal(latePlan.droppedOptional, true);
  assert.equal(latePlan.deadlineMissed, true);
  assert.equal(latePlan.fillEntries.length, 0);
  assert.equal(latePlan.primary.seq, 3);
});

test("buffered rendering applies each map delta once, only through the displayed primary", () => {
  const timeline = createBufferedTimeline();
  const applied = [];
  const write = (delta, meta) => applied.push([delta.id, meta.seq, meta.reset]);
  for (let seq = 0; seq <= 4; seq++) {
    timeline.push({
      seq, generation: 2, mediaTimeS: seq * 0.125, receivedMs: seq * 125, byteSize: 128,
      meta: { seq, generation: 2, reset: seq === 0, base_seq: seq ? seq - 1 : null },
      delta: { id: seq },
    });
  }
  const start = timeline.select(500, 0.5, "buffered");
  assert.equal(timeline.applyThrough(start.primary, write), true);
  assert.equal(timeline.applyThrough(start.primary, write), true);
  assert.deepEqual(applied, [[0, 0, true]]);
  const jump = timeline.select(750, 0.75, "buffered");
  assert.equal(timeline.applyThrough(jump.primary, write), true);
  assert.equal(timeline.displayed().seq, 2);
  assert.equal(timeline.getStats().bufferedBytes, 384);
  assert.deepEqual(applied.slice(1), [[1, 1, false], [2, 2, false]]);
  const latest = timeline.select(750, 0.75, "live");
  assert.equal(timeline.applyThrough(latest.primary, write), true);
  assert.deepEqual(applied.slice(3), [[3, 3, false], [4, 4, false]]);
  timeline.clear();
  assert.equal(timeline.displayed(), null);
  assert.equal(timeline.applyThrough(latest.primary, write), false);
});

test("a lost buffered predecessor never applies a partial chain, and a fresh generation recovers", () => {
  const timeline = createBufferedTimeline({ maxBytes: 256 });
  const applied = [];
  const write = (delta) => applied.push(delta.id);
  function push(generation, seq) {
    const frame = {
      seq, generation, mediaTimeS: seq, byteSize: 128, delta: { id: seq },
      meta: { seq, generation, base_seq: seq ? seq - 1 : null },
    };
    timeline.push(frame);
    return frame;
  }
  assert.equal(timeline.applyThrough(push(1, 7), write), true);
  push(1, 8);
  push(1, 9);
  assert.equal(timeline.applyThrough(push(1, 10), write), false);
  assert.deepEqual(applied, [7]);
  assert.equal(timeline.applyThrough(push(2, 0), write), true);
  assert.deepEqual(applied, [7, 0]);
});

test("camera displacement measures the rendered position from the ego along rotated axes", () => {
  const report = {};
  const ego = { x: 0, y: 1.55, z: 0 };
  cameraDisplacement({ x: 0, y: 6.25, z: 16.8 - 5.6 }, ego, 0, report);
  assert.deepEqual(report, { egoBackM: 11.2, egoRightM: 0, egoRiseM: 4.7 });
  cameraDisplacement({ x: 2, y: 1.55, z: -4 }, ego, Math.PI / 2, report);
  assert.deepEqual(report, { egoBackM: 2, egoRightM: 4, egoRiseM: 0 });
});

test("selectAdaptiveCameraOffset preserves fixed heights exactly and reports achieved adaptive retreat", () => {
  for (const rise of [0, 0.25, 0.5, 1.0]) {
    const fixed = selectAdaptiveCameraOffset({
      requestedHeightM: rise,
      requestedBackM: 2.0,
      fixedMode: true,
      coverageScore: 0.1,
      poseQuality: 0.1,
    });
    assert.equal(fixed.achievedHeightM, rise);
    assert.equal(fixed.supportScore, null);
    assert.equal(fixed.achievedBackM, 2.0);
  }
  const lowSupport = selectAdaptiveCameraOffset({
    requestedHeightM: 1.0,
    requestedBackM: 2.0,
    fixedMode: false,
    coverageScore: 0.25,
    poseQuality: 0.3,
    stretchFraction: 0.4,
  });
  assert.ok(lowSupport.achievedHeightM < 1.0, "Adaptive camera must retreat when support is low");
  assert.equal(lowSupport.requestedHeightM, 1.0, "Requested height must still be reported truthfully");
});
