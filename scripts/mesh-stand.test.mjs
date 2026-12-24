import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/meshStand.ts: where the mesh view's camera stands while it follows the phone.
const source = await readFile(new URL('../apps/viewer/src/lib/meshStand.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { FIRST_HEADING, PHONE_BACK_M, STANDS, onPhone, smoothedHeading, smoothedPose, standLens, standUnit, standView } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

/** A scan's bounds, ``side`` metres on its longest side. */
const scan = (side) => ({ min: [-1, 0, -2], max: [-1 + side, 2.5, -2 + side / 2] });
const near = (got, want, message) => got.forEach((v, k) => assert.ok(Math.abs(v - want[k]) < 1e-9, `${message}: ${got} is not ${want}`));
const away = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

const phone = [2, 1.4, -4];
const walking = [0, 0, -1]; // looking along -z
/** The stand with the heading the phone's own forward gives (what ``smoothedHeading`` of a steady walk is). */
const stand = (name, bounds, forward = walking) => {
  const run = Math.hypot(forward[0], forward[2]);
  return standView(name, phone, forward, [forward[0] / run, forward[2] / run], bounds);
};

test('the three stands are the camera, behind and above', () => {
  assert.deepEqual([...STANDS], ['camera', 'behind', 'above']);
});

test('the unit follows the scan\'s longest side, between 0.6 m and 4 m', () => {
  assert.equal(standUnit(scan(4)), 0.6);
  assert.equal(standUnit(scan(12)), 1.5);
  assert.equal(standUnit(scan(40)), 4);
  assert.equal(standUnit(scan(400)), 4);
  assert.equal(standUnit(scan(0.1)), 0.6);
  // The longest side, whichever axis it is on.
  assert.equal(standUnit({ min: [0, 0, 0], max: [2, 24, 3] }), 3);
  assert.equal(standUnit(null), 1);
});

test('on the camera, the camera is where the phone is and looks 3 m ahead of it', () => {
  const { position, target } = stand('camera', scan(12), [0, -0.6, -0.8]);
  near(position, phone, 'position');
  near(target, [2, 1.4 - 1.8, -4 - 2.4], 'target');
});

test('behind, the camera is back and up from the phone by a fraction of the scan, looking ahead of it', () => {
  // A 4 m scan: 0.6 m units, 0.9 m back, 0.45 m up; the look-at 1.2 m ahead of the phone at its height.
  const room = stand('behind', scan(4));
  near(room.position, [2, 1.4 + 0.45, -4 + 0.9], 'room position');
  near(room.target, [2, 1.4, -4 - 1.2], 'room target');
  // A 40 m scan: 4 m units, 6 m back, 3 m up, the look-at 8 m ahead.
  const street = stand('behind', scan(40));
  near(street.position, [2, 1.4 + 3, -4 + 6], 'street position');
  near(street.target, [2, 1.4, -4 - 8], 'street target');
});

test('above, the camera is over the phone and a little behind it, looking down ahead of it', () => {
  // A 4 m scan: 0.6 m units, 1.2 m up and 0.12 m back, the look-at 0.48 m ahead; a 40 m scan: 8 m up, 0.8 m back, 3.2 m ahead.
  const room = stand('above', scan(4));
  near(room.position, [2, 1.4 + 1.2, -4 + 0.12], 'room position');
  near(room.target, [2, 1.4, -4 - 0.48], 'room target');
  const street = stand('above', scan(40));
  near(street.position, [2, 1.4 + 8, -4 + 0.8], 'street position');
  near(street.target, [2, 1.4, -4 - 3.2], 'street target');
});

test('both stands are well off the phone and look toward it, for any scan and heading', () => {
  for (const side of [1, 4, 12, 40, 200]) {
    for (const forward of [[0, 0, -1], [1, 0, 0], [-0.6, -0.3, 0.74], [0.7, 0.1, 0.7]]) {
      for (const name of ['behind', 'above']) {
        const { position, target } = stand(name, scan(side), forward);
        assert.ok(away(position, phone) > 0.5, `${name} ${side} m: ${away(position, phone)} m off`);
        // The phone is between the camera and what it looks at, not behind it.
        const toPhone = phone.map((v, k) => v - position[k]);
        const toTarget = target.map((v, k) => v - position[k]);
        assert.ok(toPhone.reduce((sum, v, k) => sum + v * toTarget[k], 0) > 0, `${name} ${side} m: the phone is behind the camera's view`);
      }
    }
  }
});

/** A path of ``rate`` samples a second over ``seconds``, the phone's forward at each from ``yaw(t)`` degrees about y from -z, level or pitched down ``pitch`` degrees. */
function walk(seconds, rate, yaw, pitch = 0) {
  const times = Array.from({ length: Math.round(seconds * rate) + 1 }, (_, k) => k / rate);
  const rad = (deg) => (deg * Math.PI) / 180;
  const forwards = times.map((t) => [-Math.sin(rad(yaw(t))) * Math.cos(rad(pitch)), -Math.sin(rad(pitch)), -Math.cos(rad(yaw(t))) * Math.cos(rad(pitch))]);
  return { times, forwards };
}
/** The angle of a heading, degrees about y from -z. */
const yawOf = ([x, z]) => (Math.atan2(-x, -z) * 180) / Math.PI;
/** The angle between two yaws, degrees. */
const apart = (a, b) => Math.abs(((a - b + 540) % 360) - 180);

test('a constant heading is unchanged, whatever the pitch', () => {
  for (const [yaw, pitch] of [[0, 0], [37, 0], [-120, 25], [90, -60]]) {
    const { times, forwards } = walk(10, 10, () => yaw, pitch);
    for (const at of [0, 0.4, 5, 9.7, 10, 25, -3]) {
      assert.ok(apart(yawOf(smoothedHeading(times, forwards, at, FIRST_HEADING)), yaw) < 1e-9, `yaw ${yaw} pitch ${pitch} at ${at}`);
    }
  }
});

test("a hand's shake, 10 degrees either side at 4 Hz, comes out within 2 degrees of the heading", () => {
  // A sine and a square wave (the worst of it: every sample 10 degrees off, one way or the other), at the path's rates. A square
  // wave sampled at 10 or 20 a second has its harmonics folded onto the heading itself (5 x 4 Hz is 20 Hz): no smoothing can undo
  // that, so it is not tried there.
  const sine = (base) => (t) => base + 10 * Math.sin(2 * Math.PI * 4 * t);
  const square = (base) => (t) => base + (Math.floor(8 * t) % 2 === 0 ? 10 : -10);
  for (const [shake, rates] of [[sine, [10, 20, 30]], [square, [30, 60]]]) {
    for (const rate of rates) {
      for (const base of [0, 60, -150]) {
        const { times, forwards } = walk(12, rate, shake(base));
        for (let at = 1; at <= 11; at += 0.37) {
          const got = yawOf(smoothedHeading(times, forwards, at, FIRST_HEADING));
          assert.ok(apart(got, base) < 2, `${shake.name} at ${rate} a second, base ${base}, at ${at}: ${got}`);
        }
      }
    }
  }
});

test('a turn of 90 degrees taking 4 s is followed, with an error under the window', () => {
  // From heading 0 to 90 degrees from t = 4 to t = 8 at 22.5 degrees a second, 10 samples a second.
  const turn = (t) => 90 * Math.min(Math.max((t - 4) / 4, 0), 1);
  const { times, forwards } = walk(14, 10, turn);
  for (let at = 0; at <= 14; at += 0.25) {
    const error = apart(yawOf(smoothedHeading(times, forwards, at, FIRST_HEADING)), turn(at));
    // The window is 1 s: a lag of that much is 22.5 degrees of the turn. This one is symmetric, and well within it.
    assert.ok(error < 22.5, `at ${at}: ${error} degrees behind`);
  }
  // Before the turn the heading is the old one and after it the new one, once the window has passed it.
  assert.ok(apart(yawOf(smoothedHeading(times, forwards, 2.9, FIRST_HEADING)), 0) < 1e-9);
  assert.ok(apart(yawOf(smoothedHeading(times, forwards, 9.1, FIRST_HEADING)), 90) < 1e-9);
});

test('with no heading to be had, the heading last taken stays', () => {
  const last = [1, 0];
  // Straight down, there is no heading; and headings that cancel (a spin a half turn each way) have none.
  const down = walk(5, 10, () => 0, 90);
  assert.deepEqual(smoothedHeading(down.times, down.forwards, 2, last), last);
  const spin = walk(5, 10, (t) => (Math.floor(2 * t) % 2 === 0 ? 0 : 180));
  assert.deepEqual(smoothedHeading(spin.times, spin.forwards, 2.5, last), last);
  assert.deepEqual(smoothedHeading([], [], 2, last), last);
  // Straight down for a second and then a heading: only the samples that have one count.
  const mixed = { times: [0, 1, 2, 3], forwards: [[0, -1, 0], [0, -1, 0], [1, 0, 0], [1, 0, 0]] };
  assert.ok(apart(yawOf(smoothedHeading(mixed.times, mixed.forwards, 1.5, last)), -90) < 1e-9);
});

test('the stands use the phone\'s own position, not a smoothed one, and the given heading', () => {
  const room = standView('behind', phone, walking, [1, 0], scan(4));
  // Heading +x: 0.9 m back along -x, 0.45 m up, look-at 1.2 m along +x, from the phone's actual place.
  near(room.position, [2 - 0.9, 1.4 + 0.45, -4], 'position');
  near(room.target, [2 + 1.2, 1.4, -4], 'target');
  // The camera on the phone ignores the heading altogether.
  near(standView('camera', phone, walking, [1, 0], scan(4)).target, [2, 1.4, -7], 'camera target');
});

test('the stand on the phone\'s path is half a metre behind it and looks as the phone does', () => {
  const down = [0, -0.6, -0.8];
  const seen = stand('phone', scan(40), down);
  near(seen.position, [2, 1.4, -4 + PHONE_BACK_M], 'position');
  near(seen.target, [2, 1.4 - 1.8, -4 + PHONE_BACK_M - 2.4], 'target');
  assert.deepEqual(['phone', 'camera', 'behind', 'above'].map(onPhone), [true, true, false, false]);
});

test('the phone\'s path loses its shake and keeps its way', () => {
  const times = Array.from({ length: 101 }, (_, k) => k / 10);
  // A walk along -z at 1 m/s, shaken 4 cm to the side and 3 degrees in turn, at 2 Hz.
  const shake = times.map((t) => Math.sin(2 * Math.PI * 2 * t + 0.3));
  const path = {
    times, positions: times.map((t, k) => [0.04 * shake[k], 1.4, -t]),
    forwards: shake.map((s) => [Math.sin((3 * Math.PI * s) / 180), 0, -Math.cos((3 * Math.PI * s) / 180)]),
  };
  for (const at of [2, 5.03, 7.77]) {
    const { position, forward } = smoothedPose(path, at);
    assert.ok(Math.abs(position[0]) < 0.002 && Math.abs(position[2] + at) < 1e-3, `${at}: ${position}`);
    assert.ok(Math.abs(forward[0]) < 0.003 && Math.abs(Math.hypot(...forward) - 1) < 1e-9);
  }
  // Before its start and after its end it is held there; one sample is itself.
  assert.deepEqual(smoothedPose(path, -3), smoothedPose(path, 0));
  assert.deepEqual(smoothedPose({ times: [1], positions: [[1, 2, 3]], forwards: [[0, 0, -1]] }, 9), { position: [1, 2, 3], forward: [0, 0, -1] });
});

test('on the phone\'s path the view is no wider, up and down, than the photograph; at every other stand it is the view\'s own', () => {
  const photo = (f, h) => ({ K: [[f, 0, 320], [0, f, h / 2], [0, 0, 1]], image: { h } });
  const level = standLens('phone', 80, photo(270, 360));
  assert.ok(Math.abs(Math.tan((level * Math.PI) / 360) - 180 / 270) < 1e-9 && level < 68);
  assert.equal(standLens('phone', 80, photo(270, 640)), 80); // held upright it sees more than the view shows
  assert.equal(standLens('phone', 80, null), 80);
  for (const name of STANDS) assert.equal(standLens(name, 80, photo(270, 360)), 80);
});
