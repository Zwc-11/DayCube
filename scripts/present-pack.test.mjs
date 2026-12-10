import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import * as spark from '@sparkjsdev/spark';

// apps/viewer/src/lib/presentPack.ts (docs/live.md, "Present splats"): the present's splats packed as Spark packs them, without Spark, so that
// the present's worker can pack them. Checked word for word against Spark 2.3.1's own ``setPackedSplat``, with Node's half-float conversion
// (Spark's own, when there is no Float16Array) and again in a child Node that has Float16Array, as the browser does.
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
const { SPLAT_TEX_WIDTH, packPresent, packSplat, paddedSplats } = await import(await urlOf('presentPack'));
const { presentSplats } = await import(await urlOf('presentSplats'));

/** A deterministic stream of numbers in [0, 1) (a linear congruential generator), so that a failure repeats. */
function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

/** Splats that reach every branch of the encoding: scales from none to large, turns of every kind (zero, identity, w < 0, axes below the
 *  equator), centres near and far, colours and opacities over and outside 0 to 1, and floats that are not halves. */
function splats(n) {
  const next = random(7);
  const out = [];
  const turns = [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, -1], [1, 0, 0, 0], [0, 0, -1, 0], [0.5, -0.5, -0.5, -0.5], [1e-9, 0, 0, 1]];
  const scales = [0, 1e-14, Math.exp(-30), Math.exp(-12), Math.exp(9), 50, 1e-3];
  for (let k = 0; k < n; k++) {
    const turn = turns[k] ?? [next() * 2 - 1, next() * 2 - 1, next() * 2 - 1, next() * 2 - 1];
    const scale = (axis) => scales[(k + axis) % (3 * scales.length)] ?? Math.exp(next() * 24 - 14);
    const centre = () => (next() * 2 - 1) * [0.01, 3, 70, 70000][k % 4];
    out.push([centre(), centre(), centre(), scale(0), scale(1), scale(2), ...turn, next() * 1.2 - 0.1, next() * 1.4 - 0.2, next(), next()]);
  }
  return out;
}

test('a splat packs to the words Spark packs it to', () => {
  const all = splats(20000);
  const [ours, theirs] = [new Uint32Array(4 * all.length), new Uint32Array(4 * all.length)];
  all.forEach((values, k) => {
    packSplat(ours, k, ...values);
    spark.setPackedSplat(theirs, k, ...values);
  });
  for (let k = 0; k < all.length; k++) {
    assert.deepEqual([...ours.subarray(4 * k, 4 * k + 4)], [...theirs.subarray(4 * k, 4 * k + 4)], `splat ${k}: ${all[k]}`);
  }
});

// A frame of 80 x 60 depth samples and a 160 x 120 picture: its still part and a moving block of object 3, a camera away from the origin.
const [W, H] = [80, 60];
const FRAME = { K: [[150, 0, 80], [0, 150, 60], [0, 0, 1]], c2w: [[0.8, 0, 0.6, 12], [0, -1, 0, 1.5], [0.6, 0, -0.8, -40], [0, 0, 0, 1]], image: { w: 160, h: 120 }, depth: { w: W, h: H } };
function inputs() {
  const next = random(11);
  const depth = new Float32Array(W * H);
  const mask = new Uint8Array(W * H);
  const ids = new Uint8Array(W * H);
  for (let k = 0; k < W * H; k++) {
    const block = Math.abs((k % W) - 30) < 9 && Math.abs(Math.floor(k / W) - 30) < 12;
    depth[k] = k % 97 === 0 ? 0 : block ? 2.5 + next() * 0.01 : 3 + next() * 20;
    mask[k] = block ? 1 : 0;
    ids[k] = block ? 3 : 0;
  }
  const rgba = new Uint8Array(4 * W * H).map(() => Math.floor(next() * 256));
  return { rgba, depth, mask, ids };
}

test("a frame's runs pack to the arrays Spark's own PackedSplats held, padded to whole rows of its texture", () => {
  const made = presentSplats(FRAME, inputs(), { stride: 1 });
  const packed = packPresent(made);
  assert.deepEqual(packed.origin, made.origin);
  assert.equal(packed.count, made.count);
  assert.equal(packed.runs.length, 2);
  for (const [k, run] of made.runs.entries()) {
    // As the page packed a run before the worker did (``presentParts.ts``, request 78).
    const before = new spark.PackedSplats({ maxSplats: run.count });
    const array = before.ensureSplats(run.count);
    for (let n = 0; n < run.count; n++) {
      const s = run.start + n;
      const [c, q] = [3 * s, 4 * s];
      spark.setPackedSplat(
        array, n, made.centers[c], made.centers[c + 1], made.centers[c + 2], made.scales[c], made.scales[c + 1], made.scales[c + 2],
        made.quaternions[q], made.quaternions[q + 1], made.quaternions[q + 2], made.quaternions[q + 3], 1,
        made.colours[c] / 255, made.colours[c + 1] / 255, made.colours[c + 2] / 255,
      );
    }
    const now = packed.runs[k];
    assert.deepEqual({ id: now.id, mover: now.mover, count: now.count }, { id: run.id, mover: run.mover, count: run.count });
    assert.equal(now.packed.length, array.length, `run ${k}'s padding`);
    assert.ok(now.packed.every((word, at) => word === array[at]), `run ${k}'s words`);
    // Given the array, Spark keeps every splat of the run (an array shorter than whole rows would lose the last row's).
    const after = new spark.PackedSplats({ packedArray: now.packed, numSplats: now.count });
    assert.equal(after.numSplats, run.count);
    assert.equal(after.maxSplats, paddedSplats(run.count));
  }
});

test('a run is padded to whole rows of Spark\'s texture, one at least', () => {
  for (const count of [1, SPLAT_TEX_WIDTH - 1, SPLAT_TEX_WIDTH, SPLAT_TEX_WIDTH + 1, 49152, 65536]) {
    assert.equal(paddedSplats(count), new spark.PackedSplats({ maxSplats: count }).ensureSplats(count).length / 4, `${count} splats`);
  }
});

test('the same, with the browser\'s half-floats (Float16Array)', { skip: 'Float16Array' in globalThis }, () => {
  // Its own run, not a part of this one's: without the runner's NODE_TEST_CONTEXT it reports in TAP.
  const { NODE_TEST_CONTEXT: _, ...env } = process.env;
  const child = spawnSync(process.execPath, ['--js-float16array', '--test-reporter=tap', fileURLToPath(import.meta.url)], { encoding: 'utf8', env });
  assert.equal(child.status, 0, child.stdout + child.stderr);
  assert.match(child.stdout, /^# pass 3$/m, 'the child ran the three tests above');
});
