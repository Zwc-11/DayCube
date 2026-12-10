import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/trackPlayer.ts (which frames of a track are on show at the video's time, what to load, the cache of decoded
// frames), videoClock.ts (the video as the clock) and the track's world (liveSheet.ts' scanPlacement against cameraPose.ts' poseAt).
async function load(name) {
  const source = await readFile(new URL(`../apps/viewer/src/lib/${name}.ts`, import.meta.url), 'utf8');
  const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
  return import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
}
const player = await load('trackPlayer');
const { createVideoClock } = await load('videoClock');
const { poseAt, createCameraPose } = await load('cameraPose');
const { scanPlacement, threeFromOpenCV } = await load('liveSheet');
const { standView, smoothedHeading, standUnit } = await load('meshStand');
const { TIME_EPS_S, MAX_SHEETS, SPARE_SHEETS, MAX_FPS, PREFETCH_AHEAD_S, SheetCache, frameAt, historyAt, prefetchAt, shownAt, wantedAt, historyLimitS, trackPoseAt, trackHeadings, LIVE_STAND, siblingUrl, parseTrack, idsOf } = player;

/** Frames at 10 a second, ``count`` of them: t = 0, 0.1, ... */
const frames = (count = 51, fps = 10) => Array.from({ length: count }, (_, k) => ({ key: `f${String(k).padStart(6, '0')}`, t: k / fps }));
const keys = (list) => list.map((frame) => frame.key);
const at = (k) => `f${String(k).padStart(6, '0')}`;

test('frameAt: the last frame not after the time; none before the first; the last after the last', () => {
  const all = frames();
  assert.equal(frameAt(all, -0.5), null);
  assert.equal(frameAt(all, -1e-9)?.key, at(0)); // within TIME_EPS_S of the first: it is the first
  assert.equal(frameAt(all, 0).key, at(0));
  assert.equal(frameAt(all, 0.05).key, at(0));
  assert.equal(frameAt(all, 0.1).key, at(1)); // exactly at a frame
  assert.equal(frameAt(all, 0.1 - 1e-4).key, at(0)); // a hair before it: not yet
  assert.equal(frameAt(all, 3.3).key, at(33)); // 33 / 10 is not 3.3 in every arithmetic: a sum would be off
  assert.equal(frameAt(all, 3.3000000000000003).key, at(33));
  assert.equal(frameAt(all, 5).key, at(50));
  assert.equal(frameAt(all, 5.04).key, at(50));
  assert.equal(frameAt(all, 1e9).key, at(50)); // past the last: the last
  assert.equal(frameAt([], 1), null);
});

test('frameAt: a track that starts after 0 has no frame before it, and frames at equal times give the last of them', () => {
  const late = [{ key: 'a', t: 0.5 }, { key: 'b', t: 0.6 }];
  assert.equal(frameAt(late, 0), null);
  assert.equal(frameAt(late, 0.5).key, 'a');
  const twice = [{ key: 'a', t: 1 }, { key: 'b', t: 1 }, { key: 'c', t: 2 }];
  assert.equal(frameAt(twice, 1.5).key, 'b');
});

test('historyAt: the frames after t - historyS up to and including t, oldest first', () => {
  const all = frames();
  const window = (t, s) => keys(historyAt(all, t, s));
  assert.deepEqual(window(1, 0.3), [at(8), at(9), at(10)]); // 0.7 < t <= 1: 0.8, 0.9, 1.0 (0.7 itself is out)
  assert.equal(window(3.2, 3).length, 30); // 0.2 < t <= 3.2: 0.3 ... 3.2
  assert.equal(window(3.2, 3)[0], at(3));
  assert.equal(window(3.2, 3).at(-1), at(32)); // the frame at t is the last
  assert.equal(window(3.3, 3)[0], at(4)); // 3.3 - 3 is 0.2999999999999998 in doubles; the frame at 0.3 is exactly 3 s back: out
  assert.equal(window(5, 3).length, 30);
});

test('historyAt: a history of 0 is none, negative and not-a-number too; before the first frame there is none; past the last, what is within the window', () => {
  const all = frames();
  assert.deepEqual(historyAt(all, 2, 0), []); // the frame at t is shownAt's `current`, not history
  assert.deepEqual(historyAt(all, 2, -1), []);
  assert.deepEqual(historyAt(all, 2, Number.NaN), []);
  assert.deepEqual(historyAt(all, -1, 3), []);
  assert.deepEqual(keys(historyAt(all, 0, 3)), [at(0)]); // at the first frame: the first alone
  assert.deepEqual(keys(historyAt(all, 5.5, 0.3)), []); // past the last by more than the window: none (the last is `current`)
  assert.deepEqual(keys(historyAt(all, 5.2, 0.3)), [at(50)]);
  assert.deepEqual(historyAt([], 1, 3), []);
});

test('shownAt: the frame at t is drawn on its own, and the history is the frames before it', () => {
  const all = frames();
  const shown = shownAt(all, 3.2, 3);
  assert.equal(shown.current.key, at(32));
  assert.equal(shown.past.length, 29);
  assert.ok(!shown.past.includes(shown.current));
  const none = shownAt(all, 3.2, 0);
  assert.equal(none.current.key, at(32));
  assert.deepEqual(none.past, []); // history 0: one frame
  const before = shownAt(all, -1, 3);
  assert.equal(before.current, null);
  assert.deepEqual(before.past, []);
});

test('prefetchAt: the frames after t within aheadS, the next first; none past the end', () => {
  const all = frames();
  assert.deepEqual(keys(prefetchAt(all, 1, 0.3)), [at(11), at(12), at(13)]); // 1 < t <= 1.3
  assert.equal(prefetchAt(all, 1, PREFETCH_AHEAD_S).length, 10);
  assert.deepEqual(keys(prefetchAt(all, 4.8, 1)), [at(49), at(50)]);
  assert.deepEqual(prefetchAt(all, 5, 1), []);
  assert.deepEqual(prefetchAt(all, 1, 0), []);
  assert.deepEqual(keys(prefetchAt(all, -0.35, 0.5)), [at(0), at(1)]); // before the first: the frames that come
  assert.deepEqual(prefetchAt([], 0, 1), []);
});

test('wantedAt: the frame at t, then the history newest first, then the frames ahead nearest first', () => {
  const all = frames();
  assert.deepEqual(keys(wantedAt(all, 1, 0.2, 0.2)), [at(10), at(9), at(11), at(12)]);
  assert.deepEqual(keys(wantedAt(all, 1, 0, 0.2)), [at(10), at(11), at(12)]); // history 0: no past
  assert.deepEqual(keys(wantedAt(all, -1, 3, 0.2)), []);
  const full = wantedAt(all, 3.2, 3, PREFETCH_AHEAD_S);
  assert.equal(full.length, 30 + 10);
  assert.equal(new Set(keys(full)).size, full.length);
});

test('what the reference shows fits the cache, with the spare', () => {
  assert.equal(MAX_SHEETS, 48);
  const needed = Math.ceil(3 * MAX_FPS) + 1 + Math.ceil(PREFETCH_AHEAD_S * MAX_FPS); // 3 s of history, the frame at t, a second ahead
  assert.ok(needed + SPARE_SHEETS <= MAX_SHEETS, `${needed} + ${SPARE_SHEETS} of ${MAX_SHEETS}`);
  assert.equal(historyLimitS(10, 3), 3);
  assert.ok(historyLimitS(10, 100) <= (MAX_SHEETS - SPARE_SHEETS - 1) / MAX_FPS - PREFETCH_AHEAD_S + 1e-9);
  assert.equal(historyLimitS(2, 3), 3); // a track at 2 a second (no GPU) holds 3 s of history easily
  assert.equal(historyLimitS(10, 0), 0);
});

/** A track frame at ``t`` with the camera of ``c2w`` (rows). */
const poseFrame = (t, c2w) => ({ key: `p${t}`, t, c2w });
const translate = (x, y, z, fwd = [0, 0, 1]) => [[1, 0, 0, x], [0, 1, 0, y], [0, 0, fwd[2], z], [0, 0, 0, 1]].map((row, k) => (k === 2 ? [0, 0, 1, z] : row));

test('trackPoseAt: exactly the frame\'s own pose at its time, between two frames by time, the ends beyond them', () => {
  // OpenCV camera, identity turn: it stands at the translation and looks along +z.
  const list = [poseFrame(0, translate(0, 1, 0)), poseFrame(1, translate(2, 1, -4)), poseFrame(2, translate(4, 1, -8))];
  const out = createCameraPose();
  assert.deepEqual(trackPoseAt(list, 1, out).position, [2, 1, -4]);
  assert.deepEqual(out.forward, [0, 0, 1]);
  assert.equal(trackPoseAt(list, 1, out), out); // written into the output
  assert.deepEqual(trackPoseAt(list, 0.5, out).position, [1, 1, -2]);
  assert.deepEqual(trackPoseAt(list, 1.25, out).position, [2.5, 1, -5]);
  assert.deepEqual(trackPoseAt(list, -3, out).position, [0, 1, 0]);
  assert.deepEqual(trackPoseAt(list, 9, out).position, [4, 1, -8]);
  // Forward is a direction: halfway between two turns it is a unit vector between them.
  const turned = [poseFrame(0, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), poseFrame(1, [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])];
  const half = trackPoseAt(turned, 0.5, createCameraPose()).forward;
  assert.ok(Math.abs(Math.hypot(...half) - 1) < 1e-12);
  assert.ok(Math.abs(half[0] - Math.SQRT1_2) < 1e-12 && Math.abs(half[2] - Math.SQRT1_2) < 1e-12);
});

/** What ``splat/run.py``'s ``camera_poses`` writes for an OpenGL camera-to-world matrix (rows): its position and forward. */
const cameraEntry = (gl) => ({ position: [0, 1, 2].map((r) => gl[r][3]), forward: [0, 1, 2].map((r) => -gl[r][2]) });
/** The OpenCV matrix of an OpenGL one: the camera's y and z axes (columns) negated, the world kept (``dataset``'s ``c2w[:, :3, 1:3] *= -1``, undone). */
const openCvOf = (gl) => gl.map((row) => [row[0], -row[1], -row[2], row[3]]);
const apply = (m, [x, y, z]) => [0, 1, 2].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);

test('a track frame at a keyframe\'s time lands on that keyframe: its camera is cameras.json\'s, in the world the scan\'s views draw in', () => {
  // Three keyframes of a camera that turns and climbs: OpenGL matrices, y up, as the capture has them.
  const turn = (a) => [[Math.cos(a), 0, Math.sin(a)], [0, 1, 0], [-Math.sin(a), 0, Math.cos(a)]]; // about y
  const gl = [0, 0.4, 1.1].map((a, k) => turn(a).map((row, r) => [...row, [0.5 * k, 1.5 + 0.1 * k, -2 * k][r]]).concat([[0, 0, 0, 1]]));
  const cameras = { t: gl.map((_, k) => k), ...Object.fromEntries(['position', 'forward'].map((name) => [name, gl.map((m) => cameraEntry(m)[name])])) };
  gl.forEach((matrix, k) => {
    const wanted = { position: cameras.position[k], forward: cameras.forward[k] };
    // What the views take of cameras.json at that time (poseAt lifts the first half second to 0.5 s: ARKit's settling).
    if (k > 0) {
      const views = poseAt(cameras, k, createCameraPose());
      for (let axis = 0; axis < 3; axis++) assert.ok(Math.abs(views.position[axis] - wanted.position[axis]) < 1e-9 && Math.abs(views.forward[axis] - wanted.forward[axis]) < 1e-9);
    }
    // The track's c2w of that keyframe: OpenCV camera axes, the same world.
    const track = [poseFrame(k, openCvOf(matrix))];
    const pose = trackPoseAt(track, k, createCameraPose());
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(Math.abs(pose.position[axis] - wanted.position[axis]) < 1e-9, `position ${axis} of ${k}`);
      assert.ok(Math.abs(pose.forward[axis] - wanted.forward[axis]) < 1e-9, `forward ${axis} of ${k}`);
    }
    // And the sheet's placement puts the camera's origin there and a point 1 along its z (the way it looks) one step along forward:
    const placement = scanPlacement(openCvOf(matrix));
    const origin = apply(placement, [0, 0, 0]);
    const ahead = apply(placement, [0, 0, 1]);
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(Math.abs(origin[axis] - wanted.position[axis]) < 1e-9, `placed at ${axis}`);
      assert.ok(Math.abs(ahead[axis] - origin[axis] - wanted.forward[axis]) < 1e-9, `placed to look ${axis}`);
    }
    // A step down the picture (OpenCV's y) is a step against the OpenGL camera's up: the world's own, y up.
    const down = apply(placement, [0, 1, 0]);
    for (let axis = 0; axis < 3; axis++) assert.ok(Math.abs(down[axis] - origin[axis] + matrix[axis][1]) < 1e-9, `placed down ${axis}`);
  });
  // The live view's flip is for a world that is OpenCV's: applied here it would put the camera at (x, -y, -z).
  const flipped = apply(threeFromOpenCV(openCvOf(gl[1])), [0, 0, 0]);
  assert.deepEqual(flipped.map((v) => +v.toFixed(9)), [gl[1][0][3], -gl[1][1][3], -gl[1][2][3]].map((v) => +v.toFixed(9)));
});

test('a frame\'s files are beside frames.json', () => {
  assert.equal(siblingUrl('/api/vault/2026-10-21/moments/mo_x/track/frames.json', 'f000012.jpg'), '/api/vault/2026-10-21/moments/mo_x/track/f000012.jpg');
  assert.equal(siblingUrl('http://127.0.0.1:7701/api/vault/d/moments/m/track/frames.json', 'a b.u8'), 'http://127.0.0.1:7701/api/vault/d/moments/m/track/a%20b.u8');
});

const file = (name, w, h) => ({ file: name, w, h });
const goodFrame = (k) => ({
  key: `f${k}`, index: k, t: k / 10, keyframe: k === 0, K: [[8, 0, 4], [0, 8, 3], [0, 0, 1]], c2w: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  image: file(`f${k}.jpg`, 8, 6), depth: file(`f${k}.f16`, 4, 3), mask: file(`f${k}.u8`, 4, 3),
});
const goodTrack = (over = {}) => ({ version: 1, stage: 'track', fps: 10, history_s: 3, frames: [goodFrame(0), goodFrame(1)], ...over });

test('parseTrack takes a whole track and says what is wrong with one that is not', () => {
  const ok = goodTrack();
  assert.equal(parseTrack(ok), ok);
  assert.throws(() => parseTrack(null), /track/);
  assert.throws(() => parseTrack(goodTrack({ stage: 'first' })), /"track" stage/);
  assert.throws(() => parseTrack(goodTrack({ fps: 0 })), /rate/);
  assert.throws(() => parseTrack(goodTrack({ history_s: -1 })), /history/);
  assert.throws(() => parseTrack(goodTrack({ frames: [] })), /no frames/);
  assert.throws(() => parseTrack(goodTrack({ frames: [goodFrame(1), goodFrame(0)] })), /time order/);
  assert.throws(() => parseTrack(goodTrack({ frames: [goodFrame(0), { ...goodFrame(1), key: 'f0' }] })), /unique key/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), t: Number.NaN }] })), /time order/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), c2w: [[1]] }] })), /K and c2w/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), K: [[1, 0, Number.NaN], [0, 1, 0], [0, 0, 1]] }] })), /K and c2w/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), mask: undefined }] })), /lacks a file/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), image: { file: 'a.jpg', w: 0, h: 4 } }] })), /lacks a file/);
  assert.throws(() => parseTrack(goodTrack({ frames: [{ ...goodFrame(0), mask: file('m.u8', 5, 3) }] })), /depth's size/);
});

test('idsOf: a frame\'s object ids where it lists a file of its mask\'s size; none for an older frame or one that does not hold', () => {
  const frame = goodFrame(0);
  assert.equal(idsOf(frame), null); // a track from before ids: nothing moves
  const ids = file('f000000.id8', frame.mask.w, frame.mask.h);
  assert.deepEqual(idsOf({ ...frame, ids }), ids);
  const warn = console.warn;
  console.warn = () => undefined;
  try {
    assert.equal(idsOf({ ...frame, ids: file('f000000.id8', frame.mask.w + 1, frame.mask.h) }), null);
    assert.equal(idsOf({ ...frame, ids: { w: frame.mask.w, h: frame.mask.h } }), null);
    assert.equal(idsOf({ ...frame, ids: null }), null);
  } finally {
    console.warn = warn;
  }
});

test('the cache keeps the newest uses, evicts the oldest and says so, and a read is a use', () => {
  const evicted = [];
  const cache = new SheetCache(3, (key, value) => evicted.push([key, value]));
  cache.set('a', 1);
  cache.set('b', 2);
  cache.set('c', 3);
  assert.deepEqual(cache.keys(), ['a', 'b', 'c']);
  assert.equal(cache.get('a'), 1); // a is the newest use now
  assert.deepEqual(cache.keys(), ['b', 'c', 'a']);
  assert.equal(cache.peek('b'), 2); // a peek is not
  assert.deepEqual(cache.keys(), ['b', 'c', 'a']);
  cache.set('d', 4); // over capacity: b, the oldest, goes
  assert.deepEqual(evicted, [['b', 2]]);
  assert.deepEqual(cache.keys(), ['c', 'a', 'd']);
  assert.equal(cache.has('b'), false);
  assert.equal(cache.get('b'), undefined);
  assert.equal(cache.size, 3);
  cache.get('c');
  cache.set('e', 5); // a is the oldest now
  assert.deepEqual(evicted.at(-1), ['a', 1]);
});

test('the cache: a replaced value is evicted, the same value is not, clear evicts all, and the default holds MAX_SHEETS', () => {
  const evicted = [];
  const cache = new SheetCache(2, (key, value) => evicted.push(`${key}:${value}`));
  cache.set('a', 'x');
  cache.set('a', 'x');
  assert.deepEqual(evicted, []);
  cache.set('a', 'y');
  assert.deepEqual(evicted, ['a:x']);
  cache.set('b', 'z');
  cache.clear();
  assert.deepEqual(evicted.slice(1).sort(), ['a:y', 'b:z']);
  assert.equal(cache.size, 0);
  assert.equal(new SheetCache().capacity, MAX_SHEETS);
  assert.throws(() => new SheetCache(0), RangeError);
  const big = new SheetCache();
  for (let k = 0; k < MAX_SHEETS + 5; k++) big.set(`k${k}`, k);
  assert.equal(big.size, MAX_SHEETS);
  assert.equal(big.has('k4'), false);
  assert.equal(big.has('k5'), true);
});

/** A media element that only has what the clock reads. */
class FakeVideo extends EventTarget {
  currentTime = 0;
  paused = true;
  ended = false;
}
/** ...with ``requestVideoFrameCallback``: ``present`` is a frame reaching the screen. */
class FrameVideo extends FakeVideo {
  callbacks = new Map();
  next = 1;
  requestVideoFrameCallback(callback) {
    this.callbacks.set(this.next, callback);
    return this.next++;
  }
  cancelVideoFrameCallback(handle) {
    this.callbacks.delete(handle);
  }
  present(mediaTime) {
    const [[handle, callback]] = [...this.callbacks];
    this.callbacks.delete(handle);
    callback(0, { mediaTime });
  }
}
const fire = (video, name) => video.dispatchEvent(new Event(name));
/** Animation frames by hand. */
function manualFrames() {
  const queue = new Map();
  let next = 1;
  return {
    request: (callback) => (queue.set(next, callback), next++),
    cancel: (handle) => queue.delete(handle),
    pending: () => queue.size,
    step() {
      const [[handle, callback]] = [...queue];
      queue.delete(handle);
      callback();
    },
  };
}

test('the clock with requestVideoFrameCallback: 0 before the video is played, the media time of each frame shown, a seek at once', () => {
  const video = new FrameVideo();
  const clock = createVideoClock(video);
  assert.equal(clock.read(), 0); // not played yet
  video.paused = false;
  video.currentTime = 0.07; // the playhead runs ahead of the picture on show
  fire(video, 'timeupdate');
  assert.equal(clock.read(), 0); // timeupdate is not the clock here: the frame shown is
  video.present(0.033);
  assert.equal(clock.read(), 0.033);
  video.present(0.066);
  assert.equal(clock.read(), 0.066);
  assert.equal(video.callbacks.size, 1); // one callback is always waiting for the next frame
  video.paused = true;
  video.currentTime = 7.5; // a seek, paused: the clock moves with it before any frame is shown
  fire(video, 'seeking');
  assert.equal(clock.read(), 7.5);
  video.present(7.4667); // and the frame that is shown settles it
  assert.equal(clock.read(), 7.4667);
  video.currentTime = 2;
  fire(video, 'seeked');
  assert.equal(clock.read(), 2);
  clock.dispose();
  assert.equal(video.callbacks.size, 0);
  video.currentTime = 9;
  fire(video, 'seeking');
  assert.equal(clock.read(), 2); // disposed: it listens no more
});

test('the clock without it: timeupdate and a seek while paused, every animation frame while playing', () => {
  const video = new FakeVideo();
  const frames = manualFrames();
  const clock = createVideoClock(video, frames);
  assert.equal(clock.read(), 0);
  assert.equal(frames.pending(), 0); // paused: no frame loop
  video.currentTime = 4;
  fire(video, 'seeking');
  assert.equal(clock.read(), 4);
  video.currentTime = 4.5;
  fire(video, 'timeupdate');
  assert.equal(clock.read(), 4.5);

  video.paused = false;
  fire(video, 'play');
  assert.equal(frames.pending(), 1);
  fire(video, 'playing'); // not a second loop
  assert.equal(frames.pending(), 1);
  video.currentTime = 4.6;
  frames.step();
  assert.equal(clock.read(), 4.6);
  video.currentTime = 4.63;
  frames.step();
  assert.equal(clock.read(), 4.63); // read on each frame, between the timeupdates
  video.currentTime = 4.7;
  video.paused = true;
  fire(video, 'pause');
  assert.equal(frames.pending(), 0); // the loop stops
  assert.equal(clock.read(), 4.7); // with the time where the video stopped
  video.currentTime = 1;
  fire(video, 'seeked');
  assert.equal(clock.read(), 1);
  clock.dispose();
});

test('the clock without it starts the loop for a video that is already playing, and disposing stops it', () => {
  const video = new FakeVideo();
  video.paused = false;
  video.currentTime = 12;
  const frames = manualFrames();
  const clock = createVideoClock(video, frames);
  assert.equal(clock.read(), 12);
  assert.equal(frames.pending(), 1);
  clock.dispose();
  assert.equal(frames.pending(), 0);
  fire(video, 'play');
  assert.equal(frames.pending(), 0);
  assert.equal(TIME_EPS_S < 1e-3 && TIME_EPS_S > 1e-9, true);
});

test('Live stands behind: the track\'s pose and heading at the time, put through meshStand\'s own Behind offsets', () => {
  // A walk along -z (the camera's z column is the forward: -z here), a metre a second, from z = 0 to -8.
  const walk = Array.from({ length: 9 }, (_, k) => poseFrame(k, [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, -1, -k], [0, 0, 0, 1]]));
  assert.equal(LIVE_STAND, 'behind');
  const heads = trackHeadings(walk);
  assert.deepEqual(heads.times, walk.map((f) => f.t));
  assert.deepEqual(heads.forwards[3], [0, 0, -1]); // a frame's forward is its c2w's z column
  assert.equal(trackHeadings(walk), heads); // kept for as long as the frames are
  const bounds = { min: [-6, 0, -12], max: [6, 2, 4] };
  const pose = trackPoseAt(walk, 4, createCameraPose());
  const heading = smoothedHeading(heads.times, heads.forwards, 4, [0, -1]);
  assert.deepEqual(heading, [0, -1]);
  const view = standView(LIVE_STAND, pose.position, pose.forward, heading, bounds);
  const unit = standUnit(bounds); // 2 m: 3 m back, 1.5 m up, looking 4 m ahead
  assert.deepEqual(view.position.map((v) => +v.toFixed(6)), [0, 1 + 0.75 * unit, -4 + 1.5 * unit]);
  assert.deepEqual(view.target.map((v) => +v.toFixed(6)), [0, 1, -4 - 2 * unit]);
});
