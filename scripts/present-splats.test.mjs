import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/presentSplats.ts (docs/live.md, "Present splats"): a track frame's pixels as surfels in the scan's world. Loaded as the
// other unit tests load the viewer's modules (transpiled, as data: URLs, a module's relative imports first).
const urls = new Map();
async function urlOf(name) {
  if (urls.has(name)) return urls.get(name);
  const source = await readFile(new URL(`../apps/viewer/src/lib/${name}.ts`, import.meta.url), 'utf8');
  let js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
  for (const [whole, dependency] of [...js.matchAll(/from\s+['"]\.\/(\w+)['"]/g)]) js = js.replace(whole, `from '${await urlOf(dependency)}'`);
  const url = `data:text/javascript;base64,${Buffer.from(js).toString('base64')}`;
  urls.set(name, url);
  return url;
}
const { PRESENT_SPLATS, SURFEL_SIGMA, SURFEL_THIN, boxResample, presentSplats, presentStride } = await import(await urlOf('presentSplats'));

const near = (a, b, eps = 1e-5, message = '') => assert.ok(Math.abs(a - b) <= eps, `${message} ${a} is not ${b} (within ${eps})`);
const nearVec = (a, b, eps = 1e-5, message = '') => [...a].forEach((v, k) => near(v, b[k], eps, `${message}[${k}]`));

// A frame of 8 x 6 depth samples and a 32 x 24 picture (K at the picture's size: 4 times the depth's). Its camera stands at (1, 2, 3) and looks
// along the world's -z with the world's y up: OpenCV's x right is +x, its y down is -y, its z forward is -z.
const [W, H] = [8, 6];
const FRAME = {
  K: [[40, 0, 16], [0, 40, 12], [0, 0, 1]],
  c2w: [[1, 0, 0, 1], [0, -1, 0, 2], [0, 0, -1, 3], [0, 0, 0, 1]],
  image: { w: 32, h: 24 },
  depth: { w: W, h: H },
};
const ORIGIN = [1, 2, 3];
const LENS = { f: 10, cx: 4, cy: 3 }; // K at the depth's size
const at = (i, j) => j * W + i;
/** Depth 2 m everywhere, 3 m on a block, unknown at two samples (0 and NaN). */
function inputs({ ids = true } = {}) {
  const depth = new Float32Array(W * H).fill(2);
  const mask = new Uint8Array(W * H);
  const objectIds = new Uint8Array(W * H);
  for (const [i, j] of [[4, 2], [5, 2], [4, 3], [5, 3]]) {
    depth[at(i, j)] = 3;
    mask[at(i, j)] = 1;
    objectIds[at(i, j)] = 7;
  }
  mask[at(1, 4)] = 1; // a mover followed as no object
  objectIds[at(1, 4)] = 255;
  mask[at(6, 5)] = 1; // a mover the ids leave out
  depth[at(0, 0)] = 0;
  depth[at(7, 5)] = Number.NaN;
  const rgba = new Uint8Array(4 * W * H);
  for (let k = 0; k < W * H; k++) rgba.set([k, 255 - k, (7 * k) % 256, 255], 4 * k);
  return { rgba, depth, mask, ids: ids ? objectIds : null };
}

/** Where sample (i, j) at depth ``d`` is in the world, counted here apart from the module. */
const truth = (i, j, d) => [ORIGIN[0] + ((i + 0.5 - LENS.cx) / LENS.f) * d, ORIGIN[1] - ((j + 0.5 - LENS.cy) / LENS.f) * d, ORIGIN[2] - d];

/** The splat of each depth sample, found by its colour (every sample's colour is its own). */
function bySample(splats) {
  const out = new Map();
  for (let s = 0; s < splats.count; s++) out.set(splats.colours[3 * s], s); // red is the sample's index
  return out;
}

/** ``v`` turned by the quaternion (x, y, z, w). */
function rotate([x, y, z, w], v) {
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

test('one surfel a known depth sample, on its pixel\'s ray in the world, from the camera\'s place', () => {
  const splats = presentSplats(FRAME, inputs(), { stride: 1 });
  assert.deepEqual(splats.origin, ORIGIN);
  assert.equal(splats.count, W * H - 2); // the unknown (0) and the NaN have none
  const found = bySample(splats);
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const k = at(i, j);
      if (k === at(0, 0) || k === at(7, 5)) {
        assert.ok(!found.has(k), `sample ${i}, ${j} has no depth and no splat`);
        continue;
      }
      const s = found.get(k);
      const d = [4, 5].includes(i) && [2, 3].includes(j) ? 3 : 2;
      const world = [0, 1, 2].map((axis) => ORIGIN[axis] + splats.centers[3 * s + axis]);
      nearVec(world, truth(i, j, d), 1e-5, `sample ${i}, ${j}`);
      assert.deepEqual([...splats.colours.subarray(3 * s, 3 * s + 3)], [k, 255 - k, (7 * k) % 256]);
    }
  }
});

test('a disc as wide as the pixel\'s footprint at its depth, thin along its ray, facing the camera that took it', () => {
  const splats = presentSplats(FRAME, inputs(), { stride: 1 });
  const found = bySample(splats);
  for (const [i, j, d] of [[3, 2, 2], [4, 3, 3], [0, 5, 2], [7, 0, 2]]) {
    const s = found.get(at(i, j));
    const across = (SURFEL_SIGMA * d) / LENS.f;
    nearVec(splats.scales.subarray(3 * s, 3 * s + 3), [across, across, SURFEL_THIN * across], 1e-6, `sample ${i}, ${j}`);
    const q = [...splats.quaternions.subarray(4 * s, 4 * s + 4)];
    near(Math.hypot(...q), 1, 1e-6, 'a unit quaternion');
    // The disc's z is along the ray from the camera to it (either way: a disc is the same from both sides).
    const centre = [...splats.centers.subarray(3 * s, 3 * s + 3)];
    const ray = centre.map((v) => v / Math.hypot(...centre));
    const z = rotate(q, [0, 0, 1]);
    near(Math.abs(z[0] * ray[0] + z[1] * ray[1] + z[2] * ray[2]), 1, 1e-6, `sample ${i}, ${j} faces its camera`);
  }
});

test('runs: the still part first, then by object id, the movers after the still of each id; each splat knows its id', () => {
  const splats = presentSplats(FRAME, inputs(), { stride: 1 });
  assert.deepEqual(splats.runs.map(({ id, mover, count }) => ({ id, mover, count })), [
    { id: 0, mover: false, count: W * H - 2 - 4 - 2 }, // all but the unknown, the block and the two lone movers
    { id: 0, mover: true, count: 1 }, // the mover the ids leave out
    { id: 7, mover: true, count: 4 }, // the block: object 7
    { id: 255, mover: true, count: 1 },
  ]);
  let start = 0;
  for (const run of splats.runs) {
    assert.equal(run.start, start);
    for (let s = run.start; s < run.start + run.count; s++) assert.equal(splats.ids[s], run.id);
    start += run.count;
  }
  assert.equal(start, splats.count);
  const found = bySample(splats);
  for (const k of [at(4, 2), at(5, 2), at(4, 3), at(5, 3)]) assert.equal(splats.ids[found.get(k)], 7);
  // Without ids every splat is no object's: the still and the movers.
  const plain = presentSplats(FRAME, inputs({ ids: false }), { stride: 1 });
  assert.deepEqual(plain.runs.map(({ id, mover, count }) => ({ id, mover, count })), [{ id: 0, mover: false, count: W * H - 2 - 6 }, { id: 0, mover: true, count: 6 }]);
  assert.ok(plain.ids.every((id) => id === 0));
});

test('a stride takes the middle sample of each block, and widens its disc by as much', () => {
  const splats = presentSplats(FRAME, inputs(), { stride: 2 });
  assert.equal(splats.count, 4 * 3 - 1); // samples 1, 3, 5, 7 of each row 1, 3, 5, of which (7, 5) has no depth
  const found = bySample(splats);
  assert.ok(!found.has(at(0, 0)) && !found.has(at(2, 2)), 'samples off the middles are not taken');
  for (const [i, j] of [[1, 1], [3, 3], [7, 3], [5, 3]]) {
    const s = found.get(at(i, j));
    assert.ok(s !== undefined, `sample ${i}, ${j}`);
    const d = i === 5 && j === 3 ? 3 : 2;
    near(splats.scales[3 * s], (2 * SURFEL_SIGMA * d) / LENS.f, 1e-6);
    nearVec([0, 1, 2].map((axis) => ORIGIN[axis] + splats.centers[3 * s + axis]), truth(i, j, d));
  }
});

test('the stride keeps a frame within the budget: one splat a sample at the server\'s depth size', () => {
  assert.equal(PRESENT_SPLATS, 65_536);
  assert.equal(presentStride(256, 192), 1);
  assert.equal(presentStride(256, 256), 1);
  assert.equal(presentStride(512, 384), 2);
  assert.equal(presentStride(1024, 768), 4);
  for (const [w, h] of [[300, 300], [1920, 1080], [257, 255]]) {
    const s = presentStride(w, h);
    assert.ok(Math.ceil(w / s) * Math.ceil(h / s) <= PRESENT_SPLATS);
    assert.ok(s === 1 || Math.ceil(w / (s - 1)) * Math.ceil(h / (s - 1)) > PRESENT_SPLATS, `${w} x ${h}: ${s} is the smallest`);
  }
});

test('inputs of another size than the depth\'s are refused', () => {
  const good = inputs();
  assert.throws(() => presentSplats(FRAME, { ...good, depth: new Float32Array(3) }), RangeError);
  assert.throws(() => presentSplats(FRAME, { ...good, mask: new Uint8Array(3) }), RangeError);
  assert.throws(() => presentSplats(FRAME, { ...good, ids: new Uint8Array(3) }), RangeError);
  assert.throws(() => presentSplats(FRAME, { ...good, rgba: new Uint8Array(3) }), RangeError);
});

test('the picture at the depth\'s size: each sample the mean of the pixels it covers, nothing from beside it', () => {
  // 8 x 4 pixels to 2 x 1 samples: the left half red, the right half blue but for one white pixel.
  const [iw, ih] = [8, 4];
  const picture = new Uint8Array(4 * iw * ih);
  for (let y = 0; y < ih; y++) for (let x = 0; x < iw; x++) picture.set(x < 4 ? [200, 20, 20, 255] : [20, 40, 200, 255], 4 * (y * iw + x));
  picture.set([255, 255, 255, 255], 4 * (1 * iw + 6));
  const out = boxResample(picture, iw, ih, 2, 1);
  assert.deepEqual([...out.subarray(0, 4)], [200, 20, 20, 255]); // no blue bleeds into the red sample
  assert.deepEqual([...out.subarray(4, 8)], [Math.round((15 * 20 + 255) / 16), Math.round((15 * 40 + 255) / 16), Math.round((15 * 200 + 255) / 16), 255]);
  // A size that does not divide: every pixel goes to the sample its centre is in.
  const odd = boxResample(new Uint8Array(4 * 5 * 3).fill(100), 5, 3, 2, 2);
  assert.ok([...odd].every((v) => v === 100));
  assert.throws(() => boxResample(new Uint8Array(3), 5, 3, 2, 2), RangeError);
});
