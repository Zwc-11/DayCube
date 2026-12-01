import assert from "node:assert/strict";
import test from "node:test";
import { fitScale, referenceAt } from "../apps/live-preview/calibration.js";

test("off-axis ranges recover axial scale and the median resists one bad measurement", () => {
  const cm = new Uint16Array(101 * 61).fill(400);
  const range = 2 * Math.hypot(1, 60 / 101);
  const off = referenceAt(cm, 101, 61, 80, 30, range);
  const centre = referenceAt(cm, 101, 61, 50, 30, 2);
  assert.equal(fitScale([], 90), 1);
  assert.ok(Math.abs(fitScale([off], 90) - 0.5) < 1e-12);
  assert.equal(fitScale([centre, off, { ...centre, rangeM: 52 }], 90), 0.5);
  assert.throws(() => fitScale([centre], 180));
});

test("a reference needs a valid centre on a consistent, observed surface", () => {
  const cm = new Uint16Array(49).fill(100);
  const read = () => referenceAt(cm, 7, 7, 3, 3, 1);
  assert.throws(() => referenceAt(cm, 7, 7, 1, 3, 1), /image edge/);
  assert.throws(() => referenceAt(cm, 7, 7, 3, 3, NaN), /distance/);
  cm[24] = 0;
  assert.throws(read, /missing/);
  cm[24] = 500;
  assert.throws(read, /changes/);
  cm.fill(100);
  for (const i of [15, 16, 17, 18, 19, 22]) cm[i] = 800;
  assert.throws(read, /changes/);
  for (const i of [15, 16, 17, 18, 19, 22]) cm[i] = 0;
  assert.throws(read, /missing/);
});
