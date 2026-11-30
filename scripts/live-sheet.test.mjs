import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/liveSheet.ts: a live frame's half-float depth as a sheet of triangles, and where the
// view starts. The camera frame is OpenCV's (x right, y down, z forward); the scene's is three.js's.
const source = await readFile(new URL('../apps/viewer/src/lib/liveSheet.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { BACK_FRACTION, EDGE, RISE_FRACTION, decodeDepth, halfToFloat, medianDepth, scanPlacement, sheetOf, startView, threeFromOpenCV } =
  await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

const IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
/** A frame whose picture is 8 x 6 (fx = fy = 8, the principal point at its middle) and whose depth is 4 x 3. */
const frame = (c2w = IDENTITY) => ({
  key: 'f0', index: 0, t: 0, K: [[8, 0, 4], [0, 8, 3], [0, 0, 1]], c2w,
  image: { name: 'f0.jpg', w: 8, h: 6 }, depth: { name: 'f0.f16', w: 4, h: 3 },
});
/** A depth of 4 x 3, row by row, from ``at(column, row)``. */
const depthOf = (at) => Float32Array.from({ length: 12 }, (_, k) => at(k % 4, Math.floor(k / 4)));
const triangles = (sheet) => Array.from({ length: sheet.indices.length / 3 }, (_, k) => Array.from(sheet.indices.slice(3 * k, 3 * k + 3)));
/** A point carried by a column-major matrix, as three.js applies a ``Matrix4``. */
const apply = (m, [x, y, z]) => plain([0, 1, 2].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]));
/** The numbers with a negative zero made zero: a flip of 0 is -0, which three.js reads as 0. */
function plain(numbers) {
  return Array.from(numbers, (v) => v + 0);
}

test('half-floats decode: zero, one, minus two, the largest, subnormals, infinities and NaN', () => {
  assert.equal(halfToFloat(0x0000), 0);
  assert.ok(Object.is(halfToFloat(0x8000), -0));
  assert.equal(halfToFloat(0x3c00), 1);
  assert.equal(halfToFloat(0xc000), -2);
  assert.equal(halfToFloat(0x3800), 0.5);
  assert.equal(halfToFloat(0x7bff), 65504);
  assert.equal(halfToFloat(0x0400), 2 ** -14); // the smallest normal
  assert.equal(halfToFloat(0x0001), 2 ** -24); // the smallest subnormal
  assert.equal(halfToFloat(0x03ff), 1023 * 2 ** -24); // the largest
  assert.equal(halfToFloat(0x8001), -(2 ** -24));
  assert.equal(halfToFloat(0x7c00), Infinity);
  assert.equal(halfToFloat(0xfc00), -Infinity);
  assert.ok(Number.isNaN(halfToFloat(0x7e00)));
  assert.ok(Number.isNaN(halfToFloat(0xfc01)));
});

test('a depth file is little-endian, row-major, and exactly w x h halves', () => {
  const raw = new ArrayBuffer(8);
  [0x3c00, 0x4000, 0x0000, 0xc000].forEach((bits, k) => new DataView(raw).setUint16(2 * k, bits, true));
  assert.deepEqual(Array.from(decodeDepth(raw, 2, 2)), [1, 2, 0, -2]); // row 0 is 1 and 2
  assert.throws(() => decodeDepth(raw, 3, 2), RangeError);
});

test('a sheet has a vertex for each depth sample, on its pixel\'s ray, with the picture\'s UVs at pixel centres', () => {
  const sheet = sheetOf(frame(), depthOf(() => 2));
  assert.equal(sheet.positions.length, 3 * 12);
  assert.equal(sheet.uvs.length, 2 * 12);
  // A plane at depth 2: z = 2 in the camera's frame everywhere.
  assert.deepEqual(new Set(Array.from({ length: 12 }, (_, k) => sheet.positions[3 * k + 2])), new Set([2]));
  // K at the picture's size (fx = 8, cx = 4, cy = 3) is halved for the 4 x 3 depth (fx = 4, cx = 2, cy = 1.5):
  // the first sample's centre, (0.5, 0.5), is (0.5 - 2) / 4 * 2 = -0.75 across and -0.5 down; the last, (3.5, 2.5), is the mirror of it.
  assert.deepEqual(Array.from(sheet.positions.slice(0, 3)), [-0.75, -0.5, 2]);
  assert.deepEqual(Array.from(sheet.positions.slice(-3)), [0.75, 0.5, 2]);
  assert.deepEqual(Array.from(sheet.uvs.slice(0, 2)), [0.5 / 4, 0.5 / 3].map(Math.fround));
  assert.deepEqual(Array.from(sheet.uvs.slice(-2)), [3.5 / 4, 2.5 / 3].map(Math.fround));
  // No silhouette, no unknown sample: every quad is two triangles, (4 - 1) x (3 - 1) quads.
  assert.equal(triangles(sheet).length, 12);
  assert.ok(sheet.indices.every((k) => k < 12));
});

test('a step in depth drops the triangles across it, a gentle slope keeps them', () => {
  // Two near columns and two far: the quads between columns 1 and 2 (two of them, four triangles) are silhouette.
  const step = sheetOf(frame(), depthOf((column) => (column < 2 ? 2 : 4)));
  const across = triangles(step).filter((t) => t.some((k) => k % 4 < 2) && t.some((k) => k % 4 >= 2));
  assert.deepEqual(across, []);
  assert.equal(triangles(step).length, 12 - 4);
  // The rule is a step of log depth under EDGE from sample to sample: 5% a column is a surface, 7% is not.
  assert.ok(Math.log(1.05) < EDGE && Math.log(1.07) > EDGE);
  assert.equal(triangles(sheetOf(frame(), depthOf((column) => 2 * 1.05 ** column))).length, 12);
  assert.equal(triangles(sheetOf(frame(), depthOf((column) => 2 * 1.07 ** column))).length, 0);
});

test('a sample with no depth drops the triangles that use it, and keeps its place finite', () => {
  // Sample 5 (column 1, row 1) is used by six of the twelve triangles.
  for (const unknown of [0, NaN, Infinity]) {
    const sheet = sheetOf(frame(), depthOf((column, row) => (column === 1 && row === 1 ? unknown : 2)));
    assert.equal(triangles(sheet).length, 6);
    assert.ok(!sheet.indices.includes(5));
    assert.ok(sheet.positions.every(Number.isFinite));
  }
});

test('the median is of the known depths only', () => {
  assert.equal(medianDepth(Float32Array.from([0, NaN, 1, 3, 2, Infinity])), 2);
  assert.equal(medianDepth(Float32Array.from([0, 0])), 0);
  assert.equal(sheetOf(frame(), depthOf(() => 3)).median, 3);
});

test('OpenCV axes become three.js axes: y and z flip, for the world and the camera alike', () => {
  const placement = threeFromOpenCV(IDENTITY);
  assert.deepEqual(plain(placement), [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);
  // A point 2 in front of an identity camera is at z = -2 in the scene, where three.js's default camera looks.
  assert.deepEqual(apply(placement, [0, 0, 2]), [0, 0, -2]);
  assert.deepEqual(apply(placement, [0, 1, 0]), [0, -1, 0]); // down stays down
  // A camera at (1, 2, 3) in OpenCV's world is at (1, -2, -3) in the scene.
  const moved = IDENTITY.map((row, r) => (r < 3 ? [...row.slice(0, 3), [1, 2, 3][r]] : row));
  assert.deepEqual(plain(threeFromOpenCV(moved).slice(12)), [1, -2, -3, 1]);
  // A camera turned to look along the world's +x (its z is the world's x; its x is the world's -z):
  const turned = [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]];
  assert.deepEqual(apply(threeFromOpenCV(turned), [0, 0, 2]), [2, 0, 0]);
  assert.deepEqual(apply(threeFromOpenCV(turned), [1, 0, 0]), [0, 0, 1]); // x right is the world's -z, which three.js's z flips
  // The sheet carries it, and its own vertices stay in the camera's frame.
  assert.deepEqual(plain(sheetOf(frame(moved), depthOf(() => 2)).placement.slice(12)), [1, -2, -3, 1]);
});

test('the view starts behind and above the first frame\'s camera, looking at its median depth', () => {
  const sheet = sheetOf(frame(), depthOf(() => 2));
  const view = startView(sheet);
  // Three.js's default camera, 2 from the picture: back by BACK_FRACTION and up by RISE_FRACTION of 2, the target 2 ahead.
  assert.deepEqual(plain(view.position), [0, RISE_FRACTION * 2, BACK_FRACTION * 2]);
  assert.deepEqual(plain(view.target), [0, 0, -2]);
  assert.equal(view.depth, 2);
  // Camera turned to look along +x at (1, 2, 3): the same, in its own frame.
  const turned = [[0, 0, 1, 1], [0, 1, 0, 2], [-1, 0, 0, 3], [0, 0, 0, 1]];
  const there = startView(sheetOf(frame(turned), depthOf(() => 2)));
  const eye = [1, -2, -3]; // where three.js has it
  assert.deepEqual(plain(there.target), [eye[0] + 2, eye[1], eye[2]]);
  assert.deepEqual(plain(there.position), [eye[0] - BACK_FRACTION * 2, eye[1] + RISE_FRACTION * 2, eye[2]]);
  // No known depth, no scale: the unit is 1.
  const unscaled = startView({ placement: threeFromOpenCV(IDENTITY), median: 0 });
  assert.deepEqual([plain(unscaled.target), unscaled.depth], [[0, 0, -1], 1]);
});

test("a mask puts the triangles that touch a mover last, so that a draw range of the first `still` leaves what moved out", () => {
  // 4 x 3 samples, a plane at depth 2; the sample at column 1, row 1 moved: it is a corner of the four quads around it.
  const mask = new Uint8Array(12);
  mask[1 * 4 + 1] = 1;
  const plain = sheetOf(frame(), depthOf(() => 2));
  const masked = sheetOf(frame(), depthOf(() => 2), { mask });
  assert.equal(plain.still, plain.indices.length); // no mask: all of it is still
  assert.equal(plain.points, 12);
  assert.equal(plain.stillPoints, 12);
  assert.equal(masked.indices.length, plain.indices.length); // the same triangles ...
  assert.deepEqual(triangles(masked).map((t) => t.join()).sort(), triangles(plain).map((t) => t.join()).sort()); // ... in another order
  const still = triangles({ indices: masked.indices.slice(0, masked.still) });
  const moved = triangles({ indices: masked.indices.slice(masked.still) });
  assert.ok(still.length > 0 && moved.length > 0);
  for (const triangle of still) assert.ok(!triangle.includes(5), `${triangle} touches the mover`);
  for (const triangle of moved) assert.ok(triangle.includes(5), `${triangle} does not`);
  assert.equal(masked.points, 12); // every sample is on some triangle of the whole sheet
  assert.equal(masked.stillPoints, 10); // all but the mover itself and the corner (column 0, row 2), whose only triangles touch the mover
  // A silhouette is still dropped, in either part: a step of depth beside the mover.
  const stepped = sheetOf(frame(), depthOf((column) => (column >= 2 ? 6 : 2)), { mask });
  assert.ok(stepped.indices.length < masked.indices.length);
  assert.equal(sheetOf(frame(), depthOf(() => 2), { mask: new Uint8Array(12).fill(1) }).still, 0); // all moved: none still
  assert.throws(() => sheetOf(frame(), depthOf(() => 2), { mask: new Uint8Array(11) }), RangeError);
});

test('a track frame is placed by its c2w as it is: the scan\'s world is three.js\'s, only the camera has OpenCV\'s axes', () => {
  const c2w = [[0, 0, 1, 5], [0, 1, 0, 1.5], [-1, 0, 0, -2], [0, 0, 0, 1]]; // turned a quarter about y, at (5, 1.5, -2)
  assert.deepEqual(scanPlacement(c2w), [0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 5, 1.5, -2, 1]);
  assert.deepEqual(sheetOf(frame(c2w), depthOf(() => 2), { place: scanPlacement }).placement, scanPlacement(c2w));
  assert.deepEqual(sheetOf(frame(c2w), depthOf(() => 2)).placement, threeFromOpenCV(c2w)); // a live frame's is flipped, by default
  assert.notDeepEqual(scanPlacement(c2w), threeFromOpenCV(c2w));
  assert.deepEqual(apply(scanPlacement(c2w), [0, 0, 1]), [6, 1.5, -2]); // one along the camera's z: one along where it looks
});
