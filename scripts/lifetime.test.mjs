import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/lifetime.ts (docs/live.md, "Present splats"): which track frame is alive at the video's time, and how far a followed
// thing has moved since its frame saw it. Loaded as the other unit tests load the viewer's modules (transpiled, as data: URLs, a module's
// relative imports first).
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
const { DEFAULT_HISTORY_S, LATE_HOLD_S, MAX_HOLD, aliveAt, heldFrame, holdS, nearestAt, offsetAt, offsetsAt, presentWanted, shownLimitS, velocityAt } = await import(await urlOf('lifetime'));
const { PREFETCH_AHEAD_S, historyAt } = await import(await urlOf('trackPlayer'));

/** ``count`` frames at ``fps``, from ``start``: t = start, start + 1/fps, ... */
const frames = (count = 12, fps = 2, start = 0) => Array.from({ length: count }, (_, k) => ({ key: `f${String(k).padStart(6, '0')}`, t: start + k / fps }));
const keys = (list) => list.map((frame) => frame.key);
const near = (a, b, eps = 1e-9, message = '') => assert.ok(Math.abs(a - b) <= eps, `${message} ${a} is not ${b} (within ${eps})`);
const nearVec = (a, b, eps = 1e-9, message = '') => a.forEach((v, k) => near(v, b[k], eps, `${message}[${k}]`));

test('the default history is none, and a frame lives one frame interval at most', () => {
  assert.equal(DEFAULT_HISTORY_S, 0);
  assert.equal(MAX_HOLD, 1);
  near(holdS(10), 0.1);
  near(holdS(2), 0.5);
  assert.equal(holdS(0), 0);
});

test('at history 0 exactly one frame is alive at any time inside the track: the nearest, the later from the midpoint on', () => {
  const all = frames(12, 2); // 0, 0.5, ..., 5.5
  for (let t = 0; t <= 5.5 + 1e-9; t += 0.01) {
    const alive = aliveAt(all, t, 2, 0);
    assert.equal(alive.length, 1, `at ${t}`);
    const best = Math.min(...all.map((frame) => Math.abs(frame.t - t)));
    assert.ok(Math.abs(alive[0].t - t) <= best + 1e-9, `at ${t} the alive frame ${alive[0].key} is not the nearest`);
  }
  assert.equal(nearestAt(all, 0.2499, 2).key, 'f000000');
  assert.equal(nearestAt(all, 0.25, 2).key, 'f000001'); // the hand-over is at the midpoint
  assert.equal(nearestAt(all, 0.5, 2).key, 'f000001');
  assert.equal(nearestAt(all, 2.74, 2).key, 'f000005');
  assert.equal(nearestAt(all, 4.26, 2).key, 'f000009'); // the next frame, ahead of the time
  // At 10 a second, sums such as 0.1 * 3 are not exact in doubles: still one, the right one.
  const ten = frames(51, 10);
  for (let k = 0; k <= 50; k++) assert.deepEqual(keys(aliveAt(ten, k * 0.1, 10, 0)), [`f${String(k).padStart(6, '0')}`]);
});

test('no frame is alive outside the track, past the hold; within it, the end frame is', () => {
  const all = frames(12, 2, 1); // 1.0 ... 6.5
  assert.deepEqual(keys(aliveAt(all, 0.5, 2, 0)), ['f000000']); // half a second before the first: the hold
  assert.deepEqual(aliveAt(all, 0.49, 2, 0), []);
  assert.deepEqual(aliveAt(all, -3, 2, 0), []);
  assert.deepEqual(keys(aliveAt(all, 7.0, 2, 0)), ['f000011']);
  assert.deepEqual(aliveAt(all, 7.01, 2, 0), []);
  assert.deepEqual(aliveAt(all, 60, 2, 0), []);
  assert.deepEqual(aliveAt([], 1, 2, 0), []);
});

test('a gap in the track: one missing frame is covered by its neighbours, a longer one shows no frame', () => {
  const one = frames(6, 2).filter((frame) => frame.t !== 1.0); // 0, 0.5, 1.5, 2.0, 2.5
  for (let t = 0; t <= 2.5; t += 0.05) assert.equal(aliveAt(one, t, 2, 0).length, 1, `at ${t}`);
  const two = frames(6, 2).filter((frame) => frame.t !== 1.0 && frame.t !== 1.5); // 0, 0.5, 2.0, 2.5
  assert.deepEqual(keys(aliveAt(two, 1.0, 2, 0)), ['f000001']); // a hold from 0.5
  assert.deepEqual(aliveAt(two, 1.25, 2, 0), []); // the middle of the gap: the place alone, no one held from before it
  assert.deepEqual(keys(aliveAt(two, 1.5, 2, 0)), ['f000004']);
});

test('with a history, the frames of (t - h, t], and the frame at t within the hold when the window is shorter than a frame', () => {
  const ten = frames(51, 10);
  assert.deepEqual(keys(aliveAt(ten, 3, 10, 1)), keys(historyAt(ten, 3, 1))); // 2.0 < t <= 3.0: ten frames
  assert.equal(aliveAt(ten, 3, 10, 1).length, 10);
  assert.equal(aliveAt(ten, 3, 10, 1).at(-1).key, 'f000030');
  const two = frames(12, 2);
  assert.deepEqual(keys(aliveAt(two, 3.0, 2, 0.1)), ['f000006']);
  assert.deepEqual(keys(aliveAt(two, 3.2, 2, 0.1)), ['f000006']); // (3.1, 3.2] has none: the frame at 3.0, 0.2 s back, within the hold
  assert.deepEqual(keys(aliveAt(two, 3.2, 2, 1)), ['f000005', 'f000006']); // 2.2 < t <= 3.2
  assert.deepEqual(aliveAt(two, 9, 2, 1), []); // past the track: nothing, with or without a history
});

test('what to build: the alive frames newest first, then the next second, each once', () => {
  const ten = frames(51, 10);
  const wanted = keys(presentWanted(ten, 2.04, 10, 0));
  assert.equal(wanted[0], 'f000020');
  assert.deepEqual(wanted, ['f000020', ...Array.from({ length: Math.round(PREFETCH_AHEAD_S * 10) }, (_, k) => `f${String(21 + k).padStart(6, '0')}`)]);
  const ahead = keys(presentWanted(ten, 2.06, 10, 0)); // the alive frame (2.1) is ahead of the time, and is not asked twice
  assert.equal(ahead[0], 'f000021');
  assert.equal(new Set(ahead).size, ahead.length);
  const history = keys(presentWanted(ten, 3, 10, 0.3));
  assert.deepEqual(history.slice(0, 3), ['f000030', 'f000029', 'f000028']);
});

/** A thing at constant velocity ``v`` from ``p0``, sampled at the frames' times. */
const walker = (all, p0, v, speed = Math.hypot(...v)) => all.map((frame) => ({ t: frame.t, foot: p0.map((p, k) => p + v[k] * frame.t), speed }));

test('velocity: the central difference of the places around the frame, one-sided at the ends; none without a sample, a second one, or a speed', () => {
  const all = frames(12, 2);
  const samples = walker(all, [-1.4, 0, -3], [0.5, 0, 0.1]);
  nearVec(velocityAt(samples, 2.5), [0.5, 0, 0.1], 1e-12);
  nearVec(velocityAt(samples, 0), [0.5, 0, 0.1], 1e-12); // the first sample: forward
  nearVec(velocityAt(samples, 5.5), [0.5, 0, 0.1], 1e-12); // the last: backward
  // A turn: the central difference is the mean of the two segments.
  const turn = [{ t: 0, foot: [0, 0, 0], speed: 1 }, { t: 1, foot: [1, 0, 0], speed: 1 }, { t: 2, foot: [1, 0, 1], speed: 1 }];
  nearVec(velocityAt(turn, 1), [0.5, 0, 0.5]);
  assert.deepEqual(velocityAt(samples, 2.75), [0, 0, 0]); // no sample at that time
  assert.deepEqual(velocityAt([samples[3]], 1.5), [0, 0, 0]);
  assert.deepEqual(velocityAt(walker(all, [0, 0, 0], [0.5, 0, 0], 0), 1.5), [0, 0, 0]); // the tracker says it stands
});

test('offset: 0 at the frame\'s own time, velocity times the time since, never past the time a frame is on show', () => {
  nearVec(offsetAt([0.5, 0, 0], 2.5, 2.5, 2), [0, 0, 0]);
  nearVec(offsetAt([0.5, 0, 0], 2.5, 2.74, 2), [0.12, 0, 0], 1e-12);
  nearVec(offsetAt([0.5, 0, 0], 4.5, 4.26, 2), [-0.12, 0, 0], 1e-12); // before the frame's time: back along the way it came
  near(shownLimitS(2), 0.5 + LATE_HOLD_S);
  nearVec(offsetAt([0.5, 0, 0], 2.5, 9, 2), [0.5 * shownLimitS(2), 0, 0], 1e-12); // held at the hold and the late hold (1 s at 2 a second)
  nearVec(offsetAt([0.5, 0, 0], 2.5, -9, 2), [-0.5 * shownLimitS(2), 0, 0], 1e-12);
});

test('at a hand-over the two frames\' predictions of a constant-velocity thing agree, and each is the truth', () => {
  for (const fps of [2, 10]) {
    const all = frames(12, fps);
    const v = [0.5, 0, -0.2];
    const samples = walker(all, [-1.4, 0, -3], v);
    const tracks = { objects: [{ id: 4, samples }] };
    for (let k = 0; k + 1 < all.length; k++) {
      const [a, b] = [all[k], all[k + 1]];
      for (const t of [(a.t + b.t) / 2, a.t + 0.3 / fps, b.t - 0.3 / fps]) {
        const fromA = samples[k].foot.map((p, axis) => p + offsetsAt(tracks, [4], a.t, t, fps).get(4)[axis]);
        const fromB = samples[k + 1].foot.map((p, axis) => p + offsetsAt(tracks, [4], b.t, t, fps).get(4)[axis]);
        nearVec(fromA, fromB, 1e-9, `fps ${fps}, frames ${k} and ${k + 1} at ${t}`);
        nearVec(fromA, [-1.4, 0, -3].map((p, axis) => p + v[axis] * t), 1e-9, 'the truth');
      }
    }
  }
});

test('offsets: by id, zero for an id the object tracks do not have and without object tracks', () => {
  const all = frames(4, 2);
  const tracks = { objects: [{ id: 2, samples: walker(all, [0, 0, 0], [1, 0, 0]) }] };
  const offsets = offsetsAt(tracks, [2, 9], 0.5, 0.7, 2);
  nearVec(offsets.get(2), [0.2, 0, 0], 1e-12);
  assert.deepEqual(offsets.get(9), [0, 0, 0]);
  assert.deepEqual(offsetsAt(null, [2], 0.5, 0.7, 2).get(2), [0, 0, 0]);
});

test('while the frame alive is not built, the one on show before stays, within the late hold; never outside the track', () => {
  const all = frames(51, 10);
  const built = (keys) => (key) => keys.includes(key);
  const [f20, f21, f25] = [all[20], all[21], all[25]];
  assert.equal(LATE_HOLD_S, 0.5);
  assert.equal(heldFrame(f21, f20, built(['f000020', 'f000021']), 2.1, 10), f21); // built: the frame alive
  assert.equal(heldFrame(f21, f20, built(['f000020']), 2.1, 10), f20); // not yet: the last stays, the place does not blink
  assert.equal(heldFrame(f21, f20, built(['f000020']), 2.0 + shownLimitS(10), 10), f20);
  assert.equal(heldFrame(f25, f20, built(['f000020']), 2.5 + shownLimitS(10), 10), null); // too far from the time: the place
  assert.equal(heldFrame(f21, f20, built([]), 2.1, 10), null); // the last one left the cache
  assert.equal(heldFrame(f21, null, built([]), 2.1, 10), null);
  assert.equal(heldFrame(null, f20, built(['f000020']), 2.05, 10), null); // no frame alive (outside the track or in a gap): none held
  // Played at 10 a second with each frame built late by up to 0.4 s: a frame is on show at every time inside the track.
  for (let t = 0.45; t <= 4.9; t += 0.01) { // from the first frame built on
    const newest = aliveAt(all, t, 10, 0)[0];
    const ready = all.filter((frame) => frame.t + 0.4 <= t).map((frame) => frame.key);
    const last = all.filter((frame) => ready.includes(frame.key)).at(-1) ?? null;
    assert.ok(heldFrame(newest, last, built(ready), t, 10), `at ${t}`);
  }
});
