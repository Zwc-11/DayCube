import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// Walking in a scan: lib/walk.ts (pace, look, eye), lib/solid.ts (what stops it), lib/reach.ts (how far the picture holds) and lib/fillers.ts (which photographs of any time fill a view).
const load = async (name) => {
  const source = await readFile(new URL(`../apps/viewer/src/lib/${name}.ts`, import.meta.url), 'utf8');
  const { outputText } = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } });
  return import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
};
const { FAST_MPS, WALK_MPS, eyeOver, forwardOf, stepped, turned, walkerAt } = await load('walk');
const { BODY_M, solidOf } = await load('solid');
const { GONE_M, WHOLE_M, paceOf, reachOf } = await load('reach');
const { FILLS, fillersOf, placesIn, shotOf, worth } = await load('fillers');

const free = { blocked: () => false, pace: () => 1 };
const near = (a, b, by = 1e-6) => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);
const start = walkerAt([0, 1.3, 0], [0, 0, -1]);
/** ``seconds`` of ``wish`` at 60 frames a second. */
const walk = (walker, wish, seconds, ground = free, fps = 60) => {
  for (let k = 0; k < Math.round(seconds * fps); k++) walker = stepped(walker, { ahead: 0, right: 0, fast: false, ...wish }, 1 / fps, ground);
  return walker;
};

test('a walk is at a person\'s pace, faster with Shift, and no faster over two keys', () => {
  const settled = walk(start, { ahead: 1 }, 1);
  const on = walk(settled, { ahead: 1 }, 2);
  near(settled.z - on.z, 2 * WALK_MPS, 0.01);
  near(on.x, 0);
  const run = walk(start, { ahead: 1, fast: true }, 1);
  near(run.z - walk(run, { ahead: 1, fast: true }, 2).z, 2 * FAST_MPS, 0.01);
  const aslant = walk(start, { ahead: 1, right: 1 }, 2);
  near(Math.hypot(aslant.vx, aslant.vz), WALK_MPS, 1e-3);
  assert.ok(aslant.x > 1 && aslant.z < -1);
  near(Math.hypot(...Object.values((({ vx, vz }) => ({ vx, vz }))(walk(start, { ahead: 0.5 }, 2)))), WALK_MPS / 2, 1e-3); // a stick half way
  const stopped = walk(on, {}, 1);
  near(Math.hypot(stopped.vx, stopped.vz), 0, 1e-3);
  assert.ok(Math.hypot(stopped.x - on.x, stopped.z - on.z) < 0.2);
});

test('the pace is the same however often the view is drawn, and a view that stood still does not jump on', () => {
  for (const fps of [10, 30, 144]) near(walk(start, { ahead: 1 }, 4, free, fps).z, walk(start, { ahead: 1 }, 4).z, 0.12);
  assert.ok(Math.abs(stepped(walk(start, { ahead: 1 }, 1), { ahead: 1, right: 0, fast: false }, 30, free).z) < 2 * WALK_MPS);
});

test('the look turns about the eye and stops short of straight up; ahead is where it looks, on the level', () => {
  const left = turned(start, Math.PI / 2, 0);
  forwardOf(left).forEach((v, k) => near(v, [-1, 0, 0][k]));
  near(walk(left, { ahead: 1 }, 2).z, 0);
  assert.ok(walk(left, { ahead: 1 }, 2).x < -2);
  const up = turned(left, 0, 9);
  assert.ok(up.pitch < Math.PI / 2 && forwardOf(up)[1] > 0.99);
  near(walk(up, { ahead: 1 }, 2).x, walk(left, { ahead: 1 }, 2).x);
  const back = walkerAt([1, 2, 3], forwardOf(up));
  near(back.yaw, up.yaw);
  near(back.pitch, up.pitch);
});

const path = Array.from({ length: 40 }, (_, k) => [0, 1.3 + 0.1 * Math.sin(k), -k / 4]);

test('the eye keeps the phone\'s height over the ground: level where the hand alone moves, and up where the path climbs', () => {
  const level = eyeOver(path, 0);
  near(level.up, 1.3, 0.05);
  for (const [x, z] of [[0, 0], [3, -5], [-8, -20]]) near(level.at(x, z), 1.3, 0.05);
  const hill = eyeOver(path.map(([x, , z]) => [x, 1.3 - 0.3 * z, z]), 0);
  assert.ok(hill.at(0, -9) - hill.at(0, -1) > 1.6);
  near(hill.at(4, -9), hill.at(0, -9), 0.05); // beside the path as on it
  assert.ok(eyeOver(path, null).up > 1);
});

/** Vertices every 4 cm over a rectangle: from ``a``, along ``u`` and ``v`` (metres). */
const sheet = (a, u, v) => {
  const [m, n] = [u, v].map((w) => Math.ceil(Math.hypot(...w) / 0.04));
  return Float32Array.from({ length: 3 * (m + 1) * (n + 1) }, (_, k) => a[k % 3] + (u[k % 3] * (Math.floor(k / 3) % (m + 1))) / m + (v[k % 3] * Math.floor(k / 3 / (m + 1))) / n);
};
const floor = sheet([-4, 0, -12], [8, 0, 0], [0, 0, 14]);

test('a wall stops the walk at half a person\'s width, and is walked along; the floor, a kerb, a table top and a lamp do not', () => {
  const eye = eyeOver(path, 0);
  const wall = solidOf([floor, sheet([2, 0, -12], [0, 0, 14], [0, 2.5, 0])], eye, path);
  const ground = { ...free, blocked: wall.blocked };
  const to = walk(turned(start, -Math.PI / 2, 0), { ahead: 1 }, 5, ground);
  assert.ok(to.x > 2 - BODY_M - 0.2 && to.x < 2 - BODY_M + 0.1, `stopped at ${to.x}`);
  const along = walk(turned(start, -Math.PI / 4, 0), { ahead: 1 }, 5, ground);
  assert.ok(along.x < 2 && along.z < -4, `${along.x} ${along.z}`);
  const run = walk(turned(start, -Math.PI / 2, 0), { ahead: 1, fast: true }, 5, ground, 4); // four frames a second: no step over it
  assert.ok(run.x < 2);
  const small = solidOf([floor, sheet([-2, 0, -6], [4, 0, 0], [0, 0.3, 0]), sheet([-2, 0.75, -6], [4, 0, 0], [0, 0, 1]), sheet([-2, 2, -6], [4, 0, 0], [0, 0.4, 0])], eye, path);
  assert.equal(small.cells, 0);
});

test('where the phone went is free, whatever the mesh says', () => {
  const across = solidOf([sheet([-3, 0, -5], [6, 0, 0], [0, 2, 0])], eyeOver(path, 0), path);
  const ground = { ...free, blocked: across.blocked };
  assert.ok(walk(start, { ahead: 1 }, 6, ground).z < -7);
  assert.ok(walk({ ...start, x: 1.5 }, { ahead: 1 }, 6, ground).z > -5);
});

/** A photograph 60 degrees wide and 45 high from ``x``, ``z``, turned ``yaw`` to the left. */
const shot = (x, z, yaw = 0) => {
  const [s, c] = [Math.sin(yaw), Math.cos(yaw)];
  return shotOf({ K: [[554, 0, 320], [0, 554, 230], [0, 0, 1]], image: { file: '', w: 640, h: 460 }, c2w: [[c, 0, -s, x], [0, -1, 0, 1.3], [-s, 0, -c, z], [0, 0, 0, 1]] });
};

test('the picture holds beside the photographs and the way they look, and less and less from there', () => {
  const reach = reachOf(path.map(([x, , z]) => shot(x, z)), 1);
  assert.equal(reach([0, -5], 0), 1);
  assert.equal(reach([WHOLE_M, -5], 0), 1);
  assert.equal(reach([0, -5], Math.PI), 0); // nothing looked back
  assert.equal(reach([0, -5]), 1); // the place is as good as ever
  const off = [2, 3, 4, 5, 6].map((x) => reach([x, -5], 0));
  assert.ok(off.every((v, k) => v > 0 && v < 1 && (k === 0 || v < off[k - 1])));
  assert.equal(reach([GONE_M + 0.1, -5], 0), 0);
  const turned_ = [0.2, 0.6, 1].map((yaw) => reach([0, -5], yaw));
  assert.ok(turned_[0] > turned_[1] && turned_[1] > turned_[2]);
});

test('the walker slows on the way out and not on the way back, and painted views widen the reach', () => {
  const shots = path.map(([x, , z]) => shot(x, z));
  const pace = paceOf(reachOf(shots, 1));
  assert.equal(pace([0.2, -5], [0.4, -5]), 1);
  assert.ok(pace([4, -5], [4.1, -5]) < 0.6);
  assert.equal(pace([4.1, -5], [4, -5]), 1);
  const ground = { ...free, pace };
  const out = walk(turned(start, -Math.PI / 2, 0), { ahead: 1, fast: true }, 60, ground);
  assert.ok(out.x > 4 && out.x < GONE_M, `${out.x}`);
  assert.ok(walk(turned(out, Math.PI, 0), { ahead: 1 }, 4, ground).x < 1.5);
  const wider = paceOf(reachOf([...shots, shot(4, 0), shot(8, 0)], 1));
  assert.ok(walk(turned(start, -Math.PI / 2, 0), { ahead: 1 }, 5, { ...free, pace: wider }).x > 6);
});

test('a view is filled by the photographs that look its way from near it, the most useful first, and by none where the time\'s own cover it', () => {
  const shots = [...path.map(([x, , z]) => shot(x, z)), shot(0, -5, 1), shot(0, -5, -1), shot(30, 30)];
  const view = (yaw, wide = 0.5) => {
    const [s, c] = [Math.sin(yaw), Math.cos(yaw)];
    return { eye: [0, 1.3, -5], right: [c, 0, -s], up: [0, 1, 0], forward: [-s, 0, -c], wide, high: 0.35 };
  };
  assert.equal(fillersOf(shots, view(1), [], [])[0], 40);
  assert.equal(fillersOf(shots, view(-1), [], [])[0], 41);
  assert.deepEqual(fillersOf(shots, view(0), [20], []), []);
  const both = fillersOf(shots, view(0, 2), [20], []);
  assert.ok(both.includes(40) && both.includes(41) && both.length <= FILLS && !both.includes(42));
  assert.ok(fillersOf(shots, view(1), [], []).length <= FILLS);
  assert.deepEqual(fillersOf([], view(0), [], []), []);
});

test('what somebody hides is asked of a photograph from before the time and one from after it, and of none that looks elsewhere', () => {
  const still = Array.from({ length: 60 }, (_, k) => shot(0, k < 50 ? 0 : -20, 0)); // a phone that stands for five seconds, and then is far on
  const taken = still.map((_, k) => k / 10);
  const view = { eye: [0, 1.3, 0], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1], wide: 0.5, high: 0.35 };
  const near = [22, 23, 24, 25, 26, 27];
  assert.deepEqual(fillersOf(still, view, near, []), []);
  const [before, after, ...more] = fillersOf(still, view, near, [], { taken, shown: 2.4 });
  assert.ok(taken[before] <= 1.4 && taken[after] >= 3.4 && taken[after] < 5 && more.length === 0);
  const late = fillersOf(still, view, [47, 48, 49], [], { taken, shown: 4.8 });
  assert.ok(late.length === 1 && taken[late[0]] <= 3.8); // after it the phone has gone
  const alone = fillersOf(still, view, [], [], { taken, shown: null }); // nobody of the time: the most alike, and one a second from it
  assert.ok(alone.length >= 2 && Math.abs(taken[alone[0]] - taken[alone[1]]) >= 1);
});

test('a photograph is worth the more the more its look is the view\'s, and nothing out of its picture', () => {
  const at = [0, 1.3, -5];
  assert.equal(worth(shot(0, 0), at, [0, 1.3, 5]), 0);
  assert.equal(worth(shot(0, 0), at, [9, 1.3, -6]), 0);
  assert.ok(Math.abs(worth(shot(0, -5), at, [0, 1.3, -9]) - 1) < 1e-6);
  assert.ok(worth(shot(0, -3), at, [0.3, 1.3, -9]) > worth(shot(0, 5), at, [0.3, 1.3, -9]));
  assert.equal(new Set(placesIn({ eye: at, right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1], wide: 1, high: 1 }).map(String)).size, 252);
});
