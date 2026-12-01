import assert from "node:assert/strict";
import test from "node:test";
import {
  BEV_UPSERT_BYTES,
  DYNAMIC_PT_BYTES,
  HEADER_BYTES,
  UPSERT_BYTES,
  createActorInterpolator,
  lerpAngle,
  rolloutEgoPose,
  scrollBevRgba,
  unpackWorldDelta,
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
