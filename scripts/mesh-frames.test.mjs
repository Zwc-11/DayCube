import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/meshFrames.ts: which frames of a scan's video the viewer draws its mesh from (by what
// the view shows, then by where the viewer looks), and where a world point lands in a frame's picture.
const source = await readFile(new URL('../apps/viewer/src/lib/meshFrames.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { ALPHA_MOVER, ALPHA_STILL, isMover, packMask, ACTIVE, PICTURE_FAR_M, PICTURE_NEAR_M, coveringFrames, nearestFrames, pictureMatrix } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

const frame = (more) => ({ file: '000000.jpg', t: 0, position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0], fx: 1, fy: 1, cx: 0.5, cy: 0.5, ...more });
/** A forward turned ``deg`` degrees about y from -z. */
const turned = (deg) => [-Math.sin((deg * Math.PI) / 180), 0, -Math.cos((deg * Math.PI) / 180)];

test('the nearest frames are chosen by the direction they looked, then by how far they stood', () => {
  const eye = [0, 0, 0];
  const looking = [0, 0, -1];
  // All at the eye, in no order: the one looking the viewer's way first, the opposite one last.
  const turns = [90, 0, 180, 30, 60];
  const here = turns.map((deg) => frame({ forward: turned(deg) }));
  assert.deepEqual(nearestFrames(here, eye, looking, 3), [1, 3, 4]);
  assert.deepEqual(nearestFrames(here, eye, looking, 5), [1, 3, 4, 0, 2]);
  // Looking the same way, the nearer first.
  const far = [3, 0.5, 2, 1].map((metres) => frame({ position: [0, 0, -metres] }));
  assert.deepEqual(nearestFrames(far, eye, looking, 4), [1, 3, 2, 0]);
  // Direction outweighs a metre, not twenty: a frame 1 m off looking the same way beats one at the
  // eye turned 90 degrees, which beats one 20 m away looking the same way.
  const mixed = [frame({ position: [20, 0, 0] }), frame({ forward: turned(90) }), frame({ position: [1, 0, 0] })];
  assert.deepEqual(nearestFrames(mixed, eye, looking, 3), [2, 1, 0]);
  // Only the direction of a forward counts, not its length; the viewer's too.
  assert.deepEqual(nearestFrames(here.map((f) => ({ ...f, forward: f.forward.map((v) => v * 3) })), eye, [0, 0, -0.2], 3), [1, 3, 4]);
});

test('equal frames tie by index, and the count is a ceiling', () => {
  const same = Array.from({ length: ACTIVE + 2 }, () => frame());
  assert.deepEqual(nearestFrames(same, [0, 0, 0], [0, 0, -1], ACTIVE), Array.from({ length: ACTIVE }, (_, k) => k));
  assert.deepEqual(nearestFrames(same.slice(0, 2), [0, 0, 0], [0, 0, -1], ACTIVE), [0, 1]);
  assert.deepEqual(nearestFrames(same, [0, 0, 0], [0, 0, -1], 0), []);
  assert.deepEqual(nearestFrames([], [0, 0, 0], [0, 0, -1], ACTIVE), []);
});

/** What the shader does with the matrix: (u*w, v*w, d*w, w) for a world point, as column-major numbers. */
function apply(m, [x, y, z]) {
  const at = (row) => m[row] * x + m[4 + row] * y + m[8 + row] * z + m[12 + row];
  return { u: at(0) / at(3), v: at(1) / at(3), depth: at(2) / at(3), w: at(3) };
}

test('the picture matrix sends a point to the picture coordinates the frame is defined by', () => {
  // The camera at (1, 2, 3) looking down -z: a point 2 m ahead, 0.5 m right and 0.25 m up.
  const a = frame({ position: [1, 2, 3], fx: 1.2, fy: 0.9, cx: 0.45, cy: 0.55 });
  const hit = apply(pictureMatrix(a), [1.5, 2.25, 1]);
  assert.ok(Math.abs(hit.u - (0.45 + (1.2 * 0.5) / 2)) < 1e-9, `u ${hit.u}`);
  assert.ok(Math.abs(hit.v - (0.55 - (0.9 * 0.25) / 2)) < 1e-9, `v ${hit.v}`); // up is toward v = 0
  assert.ok(Math.abs(hit.w - 2) < 1e-9);
  // Turned to look down +x, where its right is +z.
  const b = frame({ forward: [1, 0, 0], fx: 1.2, fy: 0.9, cx: 0.45, cy: 0.55 });
  const side = apply(pictureMatrix(b), [2, 0.5, 1]);
  assert.ok(Math.abs(side.u - (0.45 + (1.2 * 1) / 2)) < 1e-9);
  assert.ok(Math.abs(side.v - (0.55 - (0.9 * 0.5) / 2)) < 1e-9);
  // Tilted down with an up that is not square to it: the point on the forward axis is the principal point.
  const tilt = frame({ position: [4, 1, -2], forward: [0, -0.5, -1], up: [0, 1, 0.3], cx: 0.4, cy: 0.6 });
  const axis = apply(pictureMatrix(tilt), [4, 1 - 1.5, -2 - 3]);
  assert.ok(Math.abs(axis.u - 0.4) < 1e-9 && Math.abs(axis.v - 0.6) < 1e-9);
});

test('a point behind the camera is rejected, and depth runs from the near plane to the far one', () => {
  const m = pictureMatrix(frame({ position: [1, 2, 3] }));
  const behind = apply(m, [1, 2, 5]);
  assert.ok(behind.w <= 0, 'behind: w is not positive, so it is not in the picture');
  assert.ok(apply(m, [1, 2, 3 - PICTURE_NEAR_M]).depth < 1e-9);
  assert.ok(Math.abs(apply(m, [1, 2, 3 - PICTURE_FAR_M]).depth - 1) < 1e-9);
  const ahead = apply(m, [1, 2, 3 - 2]);
  assert.ok(ahead.w > PICTURE_NEAR_M && ahead.depth > 0 && ahead.depth < 1);
  // Nearer is smaller, so a depth map can be compared against.
  assert.ok(apply(m, [1, 2, 3 - 1]).depth < ahead.depth);
});

// A camera at the origin looking down -z with fx = fy = 1 holds the points of a plane d ahead within d / 2 to each side.
const eye = [0, 0, 0];
const looking = [0, 0, -1];
/** Four points of a 2 m square 4 m in front of ``at``, looking down -z. */
const square = ([x, y, z]) => [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([dx, dy]) => [x + dx, y + dy, z - 4]);

test('the covering frames take one from each of two groups the nearest frames would take one group of', () => {
  const near = square([0, 0, 0]);
  const far = square([100, 0, 0]);
  // Two frames at the eye and one 100 m off to the side, each holding its group's points and none the other's.
  const frames = [frame(), frame({ position: [0.5, 0, 0] }), frame({ position: [100, 0, 0] })];
  assert.deepEqual(nearestFrames(frames, eye, looking, 2), [0, 1]);
  assert.deepEqual(coveringFrames([...near, ...far], frames, eye, looking, 2), [0, 2]);
  // The pick that adds nothing waits for the slots no point asks for: the rest follow the nearest's order.
  assert.deepEqual(coveringFrames([...near, ...far], frames, eye, looking, 3), [0, 2, 1]);
});

test('the covering frames are chosen by how many points they add, the ties by the nearest rule', () => {
  // At 4 m ahead a camera holds the plane within 2 m to each side. Left holds x from -5 to -1, middle from -1.5 to 2.5, right from 1 to 5.
  const points = [-3, -2.5, -1.2, 0, 0.5, 2, 3, 3.5].map((x) => [x, 0, -4]);
  const left = frame({ position: [-3, 0, 0] }); // holds three points
  const middle = frame({ position: [0.5, 0, 0] }); // holds four, the most
  const right = frame({ position: [3, 0, 0] }); // holds three
  // The middle first; then the left and the right add two each, as far from the eye as each other: the lower index first.
  assert.deepEqual(coveringFrames(points, [left, middle, right], eye, looking, 3), [1, 0, 2]);
  assert.deepEqual(coveringFrames(points, [right, left, middle], eye, looking, 3), [2, 0, 1]);
  // Two frames holding the same points: the better ranked (the one at the eye) is picked, and the other adds nothing.
  const twin = [frame({ position: [0, 0, -1] }), frame()];
  assert.deepEqual(coveringFrames(square([0, 0, 0]), twin, eye, looking, 1), [1]);
});

test('a frame that holds none of the points is not picked before the slots are filled, whatever its rank', () => {
  // The first looks away 90 degrees from the eye, which ranks it above the second, 6 m behind the eye and looking its way.
  const frames = [frame({ forward: turned(90) }), frame({ position: [0, 0, 6] })];
  assert.deepEqual(nearestFrames(frames, eye, looking, 1), [0]);
  assert.deepEqual(coveringFrames(square([0, 0, 0]), frames, eye, looking, 1), [1]);
  // A point behind the camera, one beyond a border of its picture and one past its far plane are not held: the frame at the eye
  // (the better ranked) would win the tie with the frame 30 m off, which holds one point, if it held any of them.
  const out = [[0, 0, 5], [5, 0, -4], [0, 0, -PICTURE_FAR_M - 1], [30, 0, -4]];
  assert.deepEqual(coveringFrames(out, [frame(), frame({ position: [30, 0, 0] })], eye, looking, 1), [1]);
});

test('the covering frames never exceed the count, repeat a frame or fall short of what there is', () => {
  const frames = Array.from({ length: 5 }, (_, k) => frame({ position: [k, 0, 0] }));
  const points = square([2, 0, 0]);
  for (const count of [0, 1, 2, 3, 5, 9]) {
    const got = coveringFrames(points, frames, eye, looking, count);
    assert.equal(got.length, Math.min(count, frames.length), `count ${count}`);
    assert.equal(new Set(got).size, got.length);
  }
  assert.deepEqual(coveringFrames(points, [], eye, looking, ACTIVE), []);
});

test('with no points in view the covering frames are the nearest frames', () => {
  const frames = [90, 0, 180, 30, 60].map((deg, k) => frame({ forward: turned(deg), position: [0, 0, -k] }));
  for (const count of [0, 2, ACTIVE]) {
    assert.deepEqual(coveringFrames([], frames, eye, looking, count), nearestFrames(frames, eye, looking, count));
  }
});

test("a frame's mover mask is packed into its picture's alpha, read at the nearest pixel from a smaller map; a set pixel does not cover the spot", () => {
  // A 4 x 4 picture and a 2 x 2 mask (top-right set): each mask pixel is a 2 x 2 block of the picture.
  const rgba = new Uint8ClampedArray(4 * 4 * 4).fill(77);
  packMask(rgba, 4, 4, [0, 255, 0, 0], 2, 2);
  const alpha = (x, y) => rgba[4 * (y * 4 + x) + 3];
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) assert.equal(alpha(x, y), x >= 2 && y < 2 ? ALPHA_MOVER : ALPHA_STILL, `pixel ${x},${y}`);
  assert.equal(rgba[0], 77); // the colours are left alone
  // The per-pixel choice: of two frames at a spot, the one whose alpha is set there is not a candidate, so the other gives the colour.
  const choose = (frames) => frames.find((f) => !isMover(f.alpha / 255))?.name ?? 'vertex';
  assert.equal(choose([{ name: 'a', alpha: ALPHA_MOVER }, { name: 'b', alpha: ALPHA_STILL }]), 'b');
  assert.equal(choose([{ name: 'a', alpha: ALPHA_STILL }, { name: 'b', alpha: ALPHA_STILL }]), 'a'); // no mask: covers as before
  assert.equal(choose([{ name: 'a', alpha: ALPHA_MOVER }]), 'vertex'); // none covers: the vertex colour
  assert.equal(isMover(1), false);
  assert.equal(isMover(0), true);
});
