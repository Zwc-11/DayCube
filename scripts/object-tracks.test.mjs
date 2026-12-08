import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/objectTracks.ts (the things found in a video, at the video's time) and figure.ts (what they look like): the file's checks,
// interpolation of the place, the heading's turn the short way round, absence outside the samples, the walk phase from the distance walked, a
// person's parts from the height, and a vehicle's from its size. Modules are loaded the way the other unit tests load them (transpiled, as data:
// URLs); figure.ts imports objectTracks.ts, so a module's relative imports are loaded first and put in its place.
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
const load = async (name) => import(await urlOf(name));
const tracksModule = await load('objectTracks');
const figure = await load('figure');
const {
  DEFAULT_SIZE_M, EDGE_EPS_S, GAIT_RAMP_MPS, STEP_PER_STATURE, WALKING_MPS, agreesWithCameras, gaitScale, groundBasis, isAlive, objectAt, objectsUrl, parseObjectTracks,
  prepareObjects, statesAt, strideM, turnBetween, walkedAlong,
} = tracksModule;
const {
  ANKLE_H, BODY_INSET_WHEELS, CAPSULES, FORE_ARM_H, HIP_H, HIP_SWING_RAD, LEG_H, SHANK_H, SHOULDER_H, STANDING, THIGH_H, TORSO_ABOVE_HIP_H, TORSO_ABOVE_SHOULDER_H, WHEELS,
  basisOf, bikeParts, boxParts, figureParts, partToWorld, partsOf, verticalExtent, walkPose, vehicleParts,
} = figure;

const UP = [0, 1, 0];
const deg = (d) => (d * Math.PI) / 180;
const near = (a, b, eps = 1e-9, message) => assert.ok(Math.abs(a - b) <= eps, `${message ?? ''} ${a} is not ${b} (within ${eps})`);
const nearVec = (a, b, eps = 1e-9, message) => a.forEach((v, k) => near(v, b[k], eps, `${message ?? ''}[${k}]`));

/** A heading in the ground plane of ``up = (0, 1, 0)`` at ``degrees`` from the basis' first axis (``groundBasis``). */
function headingAt(degrees, up = UP) {
  const { e1, e2 } = groundBasis(up);
  const a = deg(degrees);
  return [0, 1, 2].map((k) => Math.cos(a) * e1[k] + Math.sin(a) * e2[k]);
}

/** A sample: at time ``t``, ``foot`` (x, z; on the ground), a heading, ``speed`` and whether it was seen. */
const sample = (t, [x, z], heading = headingAt(0), speed = 1, seen = true) => ({ t, foot: [x, 0, z], heading, speed, seen, score: seen ? 0.9 : null });
const object = (id, samples, over = {}) => ({
  id, kind: 'person', class: 'person', ego: false, height_m: 1.75, width_m: 0.5, length_m: null, colours: { upper: [200, 30, 30], lower: [30, 30, 120] }, samples, ...over,
});
const file = (objects, over = {}) => ({ version: 1, stage: 'objects', fps: 10, up: UP, ground: { point: [0, 0, 0], normal: UP }, objects, ...over });
const prepare = (objects, over) => prepareObjects(parseObjectTracks(file(objects, over)));

test('the file\'s own structure is checked (stage, version, up, ground, the list); what is wrong inside a thing is repaired or left out, and the rest is kept', () => {
  const good = file([object(0, [sample(0, [0, 0]), sample(0.1, [0.1, 0])])]);
  assert.deepEqual(parseObjectTracks(good), good);
  const warn = console.warn;
  console.warn = () => {};
  try {
    const bad = (change, pattern) => assert.throws(() => parseObjectTracks(change(structuredClone(good))), pattern);
    assert.throws(() => parseObjectTracks(null), /objects/);
    assert.throws(() => parseObjectTracks({ ...good, stage: 'track' }), /"objects" stage/);
    bad((f) => ({ ...f, version: 'one' }), /version/);
    bad((f) => ({ ...f, up: [0, 0, 0] }), /up is not a direction/);
    bad((f) => ({ ...f, up: [0, NaN, 0] }), /up is not a direction/);
    bad((f) => ({ ...f, ground: { point: [0, 0, 0] } }), /ground/);
    bad((f) => ({ ...f, objects: 'none' }), /objects list/);
    const fixed = (change) => parseObjectTracks(change(structuredClone(good))).objects;
    // An unknown kind is "other"; sizes that are null, zero, negative or not numbers are the kind's typical; a bad length is null; bad colours are null.
    assert.equal(fixed((f) => ((f.objects[0].kind = 'dragon'), f))[0].kind, 'other');
    assert.deepEqual([fixed((f) => ((f.objects[0].height_m = null), f))[0].height_m, fixed((f) => ((f.objects[0].height_m = 0), f))[0].height_m], [DEFAULT_SIZE_M.person.height_m, DEFAULT_SIZE_M.person.height_m]);
    assert.equal(fixed((f) => ((f.objects[0].width_m = -1), f))[0].width_m, DEFAULT_SIZE_M.person.width_m);
    assert.equal(fixed((f) => ((f.objects[0].kind = 'truck'), (f.objects[0].height_m = null), f))[0].height_m, DEFAULT_SIZE_M.truck.height_m);
    assert.equal(fixed((f) => ((f.objects[0].length_m = NaN), f))[0].length_m, null);
    assert.equal(fixed((f) => ((f.objects[0].ego = 'yes'), f))[0].ego, false);
    assert.equal(fixed((f) => ((f.objects[0].colours.upper = [0, 0, 256]), f))[0].colours.upper, null);
    assert.deepEqual(fixed((f) => ((f.objects[0].colours.lower = [1, 2]), f))[0].colours.lower, null);
    assert.equal(fixed((f) => ((f.objects[0].colours = null), f))[0].colours, null);
    // Samples that are wrong are left out one by one; a thing with none left, with a repeated id or none is dropped; the others stay.
    assert.equal(fixed((f) => ((f.objects[0].samples[1].t = 0), f))[0].samples.length, 1);
    assert.equal(fixed((f) => ((f.objects[0].samples[1].foot = [0, NaN, 0]), f))[0].samples.length, 1);
    assert.equal(fixed((f) => ((f.objects[0].samples[1].speed = -1), f))[0].samples.length, 1);
    assert.equal(fixed((f) => ((f.objects[0].samples[1].seen = 1), f))[0].samples[1].seen, false);
    assert.equal(fixed((f) => ((f.objects[0].samples = []), f)).length, 0);
    assert.equal(fixed((f) => (f.objects.push(structuredClone(f.objects[0])), f)).length, 1);
    assert.equal(fixed((f) => (f.objects.push({ kind: 'person' }, null, 7), f)).length, 1);
    // A wrong thing costs only itself.
    assert.deepEqual(fixed((f) => (f.objects.push({ ...structuredClone(f.objects[0]), id: 1, samples: [] }), f)).map((o) => o.id), [0]);
  } finally {
    console.warn = warn;
  }
  // Allowed: no colours (a vehicle with only an upper one), a null length, no score, and the writer's extra fields (``foot_from``, ``cut``, ``range_sd`` that may be null, ``height_from``).
  const extra = parseObjectTracks(file([object(0, [{ ...sample(0, [0, 0]), foot_from: 'ground+depth', cut: '', range_sd: null }], { colours: { upper: [1, 2, 3], lower: null }, length_m: 4.2, height_from: 'measured' }), object(1, [sample(0, [0, 0])], { colours: null })]));
  assert.equal(extra.objects.length, 2);
  assert.equal(extra.objects[0].samples[0].foot_from, 'ground+depth');
  assert.equal(extra.objects[0].samples[0].range_sd, null);
});

test('the objects file is a plain name beside frames.json', () => {
  assert.equal(objectsUrl('/api/vault/d/moments/m/track/frames.json', 'objects.json'), '/api/vault/d/moments/m/track/objects.json');
  for (const name of ['../objects.json', 'a/b.json', '', undefined, null, 7, '..', '.hidden', 'x..y.json']) assert.equal(objectsUrl('/t/frames.json', name), null, String(name));
});

test('the place is linear between samples; the speed too; seen is the sample at or before', () => {
  const tracks = prepare([object(0, [sample(1, [0, 0], headingAt(0), 1, true), sample(1.1, [1, 2], headingAt(0), 3, false), sample(1.2, [1, 2], headingAt(0), 3, true)])]);
  const [o] = tracks.objects;
  const at = (t) => objectAt(tracks, o, t);
  nearVec(at(1).foot, [0, 0, 0]);
  nearVec(at(1.05).foot, [0.5, 0, 1]);
  near(at(1.05).speed, 2);
  nearVec(at(1.025).foot, [0.25, 0, 0.5]);
  assert.equal(at(1.05).seen, true); // the sample at 1.0 was seen
  assert.equal(at(1.1).seen, false); // exactly at the predicted sample: predicted
  assert.equal(at(1.15).seen, false); // between a predicted and a seen: the one before
  assert.equal(at(1.2).seen, true);
  nearVec(at(1.2).foot, [1, 0, 2]);
  // A time a hair before a sample is in the segment before it; one a hair past is in the one after (no jump).
  nearVec(at(1.1 - 1e-9).foot, [1, 0, 2], 1e-6);
  nearVec(at(1.1 + 1e-9).foot, [1, 0, 2], 1e-6);
});

test('the heading turns the short way in the ground plane, across +-180 degrees too', () => {
  const turned = (from, to, t = 0.5) => {
    const tracks = prepare([object(0, [sample(0, [0, 0], headingAt(from)), sample(1, [0, 0], headingAt(to))])]);
    return objectAt(tracks, tracks.objects[0], t).heading;
  };
  nearVec(turned(10, 30), headingAt(20));
  nearVec(turned(170, -170), headingAt(180)); // through the half turn, not back through 0
  nearVec(turned(-170, 170), headingAt(180));
  nearVec(turned(179, -179), headingAt(180));
  nearVec(turned(170, -170, 0.25), headingAt(175));
  nearVec(turned(170, -170, 0.75), headingAt(185));
  nearVec(turned(0, 180), headingAt(90)); // exactly opposite: a half turn the same way each time
  nearVec(turned(180, 0), headingAt(270));
  nearVec(turned(-90, 90), headingAt(0), 1e-9); // 180 from -90 is +90: the turn is positive, through 0
  near(turnBetween(deg(170), deg(-170)), deg(20));
  near(turnBetween(deg(-170), deg(170)), deg(-20));
  near(turnBetween(0, 7 * Math.PI), Math.PI);
  // Unit and level whatever the file's: a tilted, unnormalised heading is its level direction.
  const tilted = prepare([object(0, [sample(0, [0, 0], [3, 5, 0]), sample(1, [0, 0], [3, 5, 0])])]);
  const heading = objectAt(tilted, tilted.objects[0], 0.5).heading;
  near(Math.hypot(...heading), 1);
  near(heading[1], 0);
  nearVec(heading, [1, 0, 0]);
  // Any up: the heading stays a unit vector along the ground (here a ground whose up is along -y: y down).
  const down = prepare([object(0, [sample(0, [0, 0], headingAt(170, [0, -1, 0])), sample(1, [0, 0], headingAt(-170, [0, -1, 0]))])], { up: [0, -1, 0] });
  const mid = objectAt(down, down.objects[0], 0.5).heading;
  nearVec(mid, headingAt(180, [0, -1, 0]));
  near(mid[1], 0);
});

test('the ground basis is level, unit and right-handed for any up', () => {
  for (const up of [[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1], [0.3, 0.9, -0.2].map((v) => v / Math.hypot(0.3, 0.9, 0.2))]) {
    const { e1, e2 } = groundBasis(up);
    near(Math.hypot(...e1), 1);
    near(Math.hypot(...e2), 1);
    near(e1[0] * up[0] + e1[1] * up[1] + e1[2] * up[2], 0);
    near(e2[0] * up[0] + e2[1] * up[1] + e2[2] * up[2], 0);
    near(e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2], 0);
    // up x e1 = e2
    nearVec([up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]], e2);
  }
});

test('an object is absent before its first sample and after its last, present at both', () => {
  const tracks = prepare([object(0, [sample(3, [0, 0]), sample(3.1, [1, 0]), sample(3.2, [2, 0])])]);
  const [o] = tracks.objects;
  assert.equal(objectAt(tracks, o, 2.99), null);
  assert.equal(objectAt(tracks, o, 3 - 2 * EDGE_EPS_S), null);
  assert.notEqual(objectAt(tracks, o, 3 - EDGE_EPS_S / 2), null); // within the time's own rounding of the first
  assert.notEqual(objectAt(tracks, o, 3), null);
  nearVec(objectAt(tracks, o, 3.2).foot, [2, 0, 0]);
  assert.notEqual(objectAt(tracks, o, 3.2 + EDGE_EPS_S / 2), null);
  nearVec(objectAt(tracks, o, 3.2 + EDGE_EPS_S / 2).foot, [2, 0, 0]);
  assert.equal(objectAt(tracks, o, 3.2 + 2 * EDGE_EPS_S), null);
  assert.equal(objectAt(tracks, o, 99), null);
  assert.equal(isAlive(o, 3.1), true);
  assert.equal(isAlive(o, 3.3), false);
  // 3.3 - 3.0 style sums: the sample time written as 3.3000000000000003 is still at 3.3.
  const late = prepare([object(0, [sample(3.3, [0, 0]), sample(3.4, [1, 0])])]);
  assert.notEqual(objectAt(late, late.objects[0], 3.3000000000000003 - 1e-15), null);
  // One sample: present at its time, there and nowhere else.
  const once = prepare([object(0, [sample(5, [1, 1])])]);
  nearVec(objectAt(once, once.objects[0], 5).foot, [1, 0, 1]);
  assert.equal(objectAt(once, once.objects[0], 5.1), null);
});

test('statesAt lists the objects that exist at the time, in the file\'s order; the most alive at once is counted', () => {
  const tracks = prepare([
    object(7, [sample(0, [0, 0]), sample(1, [1, 0])]),
    object(3, [sample(0.5, [0, 1]), sample(2, [1, 1])]),
    object(9, [sample(1.5, [0, 2]), sample(2.5, [1, 2])], { ego: true }),
  ]);
  const ids = (t) => statesAt(tracks, t).map((s) => s.object.id);
  assert.deepEqual(ids(-1), []);
  assert.deepEqual(ids(0.2), [7]);
  assert.deepEqual(ids(0.7), [7, 3]);
  assert.deepEqual(ids(1.2), [3]);
  assert.deepEqual(ids(1.7), [3, 9]);
  assert.deepEqual(ids(2.2), [9]);
  assert.deepEqual(ids(3), []);
  assert.equal(tracks.peakAlive, 2);
  assert.equal(tracks.ego.id, 9);
  // Touching ends count as alive together (both ends are included), and one object that begins as another ends is two at that moment.
  assert.equal(prepare([object(0, [sample(0, [0, 0]), sample(1, [0, 0])]), object(1, [sample(1, [0, 0]), sample(2, [0, 0])])]).peakAlive, 2);
  assert.equal(prepare([object(0, [sample(0, [0, 0]), sample(1, [0, 0])]), object(1, [sample(1.1, [0, 0]), sample(2, [0, 0])])]).peakAlive, 1);
  assert.equal(prepare([]).peakAlive, 0);
});

test('the walk phase counts the distance walked over a stride from the height; standing and jitter add none', () => {
  const H = 1.75;
  const stride = 2 * STEP_PER_STATURE * H;
  near(strideM(H), stride);
  near(STEP_PER_STATURE, 0.413);
  // Walking at 1.3 m/s along x for 2 s, then standing 1 s with a tracker's wobble, then walking 1 s more.
  const samples = [];
  let x = 0;
  for (let k = 0; k <= 20; k++) samples.push(sample(k / 10, [(x = 1.3 * (k / 10)), 0], headingAt(0), 1.3));
  for (let k = 1; k <= 10; k++) samples.push(sample(2 + k / 10, [x + 0.02 * (k % 2), 0.02 * (k % 3)], headingAt(0), 0.05));
  for (let k = 1; k <= 10; k++) samples.push(sample(3 + k / 10, [x + 1.3 * (k / 10), 0], headingAt(0), 1.3));
  const tracks = prepare([object(0, samples)]);
  const [o] = tracks.objects;
  const at = (t) => objectAt(tracks, o, t);
  near(at(0).phase, 0);
  near(at(1).phase, 1.3 / stride, 1e-9);
  near(at(2).walked, 2.6, 1e-9);
  near(at(2).phase, 2.6 / stride, 1e-9);
  assert.ok(at(1.5).phase > at(1).phase);
  // Standing: the wobble adds nothing (the tracker's speed is under WALKING_MPS), the phase holds. The first standing segment is still 'walking' by its start's speed.
  near(at(3).phase, at(2.1).phase, 1e-9);
  assert.ok(at(3).phase - at(2).phase < 0.1 / stride + 1e-9);
  // Walking again: it goes on from where it was.
  near(at(4).phase - at(3).phase, 1.3 / stride, 0.15 / stride);
  // The half-way between two samples is the half of the distance.
  near(at(0.05).walked, 0.065, 1e-9);
  // walkedAlong on its own: a segment counts if the mean of its two speeds is at least WALKING_MPS; the height of the foot over the ground does not count.
  const w = walkedAlong([{ foot: [0, 0, 0], speed: 1 }, { foot: [3, 9, 4], speed: 1 }, { foot: [3, 9, 4.1], speed: 0.1 }, { foot: [3, 9, 4.2], speed: 0.1 }], UP);
  near(w[1], 5 - 0 + 0, 1e-9); // 3 and 4 along the ground; the 9 up does not count: 5
  near(w[2], 5.1, 1e-9);
  near(w[3], 5.1, 1e-9);
  // A taller person has a longer stride: the same distance is fewer cycles.
  const tall = prepare([object(0, [sample(0, [0, 0], headingAt(0), 1.3), sample(1, [1.3, 0], headingAt(0), 1.3)], { height_m: 1.95 })]);
  assert.ok(objectAt(tall, tall.objects[0], 1).phase < at(1).phase);
});

test('limbs hang under WALKING_MPS and swing fully by GAIT_RAMP_MPS above it', () => {
  assert.equal(gaitScale(0), 0);
  assert.equal(gaitScale(WALKING_MPS - 0.01), 0);
  assert.equal(gaitScale(WALKING_MPS), 0);
  near(gaitScale(WALKING_MPS + GAIT_RAMP_MPS / 2), 0.5);
  assert.equal(gaitScale(WALKING_MPS + GAIT_RAMP_MPS), 1);
  assert.equal(gaitScale(5), 1);
  assert.equal(walkPose(0.37, 0), STANDING);
  assert.notEqual(walkPose(0.37, 1), STANDING);
});

test('a person\'s parts come from the height: in proportion, standing on the ground with the head at the full height', () => {
  for (const H of [0.6, 1.2, 1.74, 2.05]) {
    const parts = figureParts(H);
    assert.equal(parts.length, 15); // head, torso, hips, and left and right of arm (3), leg (3: thigh, shank, foot)... 3 + 2 x (3 + 3)
    const { low, high } = verticalExtent(parts);
    near(low, 0, 1e-9 * H, `H ${H}: the soles`);
    near(high, H, 1e-9 * H, `H ${H}: the head's top`);
    // Parts are as a fraction of the height: those of 1 m scaled.
    const unit = figureParts(1);
    parts.forEach((part, k) => {
      near(part.centre[1], unit[k].centre[1] * H, 1e-9 * H);
      near(part.centre[2], unit[k].centre[2] * H, 1e-9 * H);
      part.scale.forEach((v, axis) => near(v, unit[k].scale[axis] * H, 1e-9 * H));
    });
    // The pieces: a thigh and a shank are their fractions of the height, and the torso from the hips to just over the shoulders.
    const by = (shape) => parts.filter((p) => p.shape === shape);
    for (const name of ['thigh', 'shank', 'upperArm', 'foreArm', 'head']) {
      by(name).forEach((p) => p.scale.forEach((v) => near(v, H)));
      assert.ok(CAPSULES[name].lengthH > 2 * CAPSULES[name].radiusH, `${name} is longer than it is wide`);
    }
    near(CAPSULES.thigh.lengthH, 0.245);
    near(CAPSULES.shank.lengthH, 0.246);
    near(CAPSULES.foreArm.lengthH, FORE_ARM_H);
    const torso = by('box').find((p) => p.slot === 'upper');
    near(torso.scale[1], (SHOULDER_H + TORSO_ABOVE_SHOULDER_H - HIP_H - TORSO_ABOVE_HIP_H) * H);
    near(torso.centre[1] + torso.scale[1] / 2, (SHOULDER_H + TORSO_ABOVE_SHOULDER_H) * H);
    // The two legs and the two arms are mirrors of each other standing.
    const [thighA, thighB] = by('thigh');
    near(thighA.centre[0], -thighB.centre[0]);
    near(thighA.centre[1], thighB.centre[1]);
    assert.ok(Math.abs(thighA.centre[0]) > 0);
    // The leg from hip to ankle is as long as the hips are high less the foot's height: it stands on the ground.
    near(LEG_H + ANKLE_H, HIP_H, 1e-12);
  }
});

test('walking: a foot is always on the ground, the pelvis bobs by the geometry, and the feet are a step apart at the widest', () => {
  const H = 1.74;
  const standing = verticalExtent(figureParts(H));
  let lowestBob = 0;
  for (let k = 0; k < 40; k++) {
    const phase = k / 40;
    const parts = figureParts(H, walkPose(phase, 1));
    const { low, high } = verticalExtent(parts);
    near(low, 0, 1e-9, `phase ${phase}: the lower foot's sole`);
    assert.ok(high <= standing.high + 1e-9, `phase ${phase}: never taller than standing`);
    lowestBob = Math.max(lowestBob, standing.high - high);
    // No part under the ground (a swinging foot is above it).
    for (const part of parts) {
      const { low: partLow } = verticalExtent([part]);
      assert.ok(partLow >= -1e-9, `phase ${phase}: a ${part.shape} under the ground (${partLow})`);
    }
  }
  assert.ok(lowestBob > 0.005 * H && lowestBob < 0.06 * H, `the bob is ${lowestBob / H} of the height`); // a few centimetres: a gait's own 4 to 5 cm over 1.75 m is 0.025
  // At a quarter cycle the left thigh is furthest forward and the right furthest back, both knees straight: the ankles are a step apart.
  const parts = figureParts(H, walkPose(0.25, 1));
  const feet = parts.filter((p) => p.slot === 'shoe');
  const heels = feet.map((p) => p.centre[2] - (0.152 / 2 - 0.045) * H); // the ankle's z: the foot's centre less its offset
  near(Math.abs(heels[0] - heels[1]), STEP_PER_STATURE * H, 1e-9);
  near(2 * LEG_H * Math.sin(HIP_SWING_RAD), STEP_PER_STATURE, 1e-12);
  assert.ok(HIP_SWING_RAD > deg(15) && HIP_SWING_RAD < deg(35));
  // The arm on a side swings against the leg on it.
  const pose = walkPose(0.25, 1);
  assert.ok(pose.thigh[0] > 0 && pose.arm[0] < 0 && pose.thigh[1] < 0 && pose.arm[1] > 0);
  // A knee bends only while its thigh swings forward; both straight at a quarter cycle.
  near(walkPose(0.25, 1).knee[0], 0, 1e-12);
  assert.ok(walkPose(0, 1).knee[0] > deg(50));
  assert.equal(walkPose(0, 1).knee[1] < 1e-12 + 0, true);
  // Half the swing at half the scale.
  near(walkPose(0.25, 0.5).thigh[0], HIP_SWING_RAD / 2);
  // A cycle is a cycle: the phase one stride on is the same pose.
  near(walkPose(0.3, 1).thigh[0], walkPose(1.3, 1).thigh[0], 1e-9);
});

test('a part is put in the world by its basis: the figure faces its heading, stands on its ground', () => {
  const up = [0, 1, 0];
  const heading = [0, 0, -1];
  const basis = basisOf(up, heading);
  nearVec(basis.right, [-1, 0, 0]); // right x up = forward
  const out = new Float32Array(16);
  // A part 1 m forward and 2 m up, unit-sized, at the foot (5, 0, 7): at (5, 2, 6).
  partToWorld({ shape: 'box', slot: 'upper', centre: [0, 2, 1], tilt: 0, scale: [1, 1, 1] }, basis, [5, 0, 7], out);
  nearVec(Array.from(out.slice(12, 16)), [5, 2, 6, 1], 1e-6);
  // Its x axis is the figure's right (world -x), its y up, its z forward.
  nearVec(Array.from(out.slice(0, 3)), [-1, 0, 0], 1e-6);
  nearVec(Array.from(out.slice(4, 7)), [0, 1, 0], 1e-6);
  nearVec(Array.from(out.slice(8, 11)), [0, 0, -1], 1e-6);
  // Scale takes the part's own axes: a 0.2 x 3 x 0.4 box.
  partToWorld({ shape: 'box', slot: 'upper', centre: [0, 0, 0], tilt: 0, scale: [0.2, 3, 0.4] }, basis, [0, 0, 0], out);
  near(Math.hypot(...out.slice(0, 3)), 0.2, 1e-6);
  near(Math.hypot(...out.slice(4, 7)), 3, 1e-6);
  near(Math.hypot(...out.slice(8, 11)), 0.4, 1e-6);
  // A tilt about the figure's x axis takes the part's y towards the front.
  partToWorld({ shape: 'box', slot: 'upper', centre: [0, 0, 0], tilt: Math.PI / 2, scale: [1, 1, 1] }, basis, [0, 0, 0], out);
  nearVec(Array.from(out.slice(4, 7)), [0, 0, -1], 1e-6); // y -> forward
  // A lying cylinder has its axis (y) along the figure's x: here world -x.
  partToWorld({ shape: 'cylinder', slot: 'wheel', centre: [0, 0, 0], tilt: 0, scale: [1, 0.2, 1], lying: true }, basis, [0, 0, 0], out);
  nearVec(Array.from(out.slice(4, 7)), [0.2, 0, 0], 1e-6);
  // The same figure on ground whose up is along -y (a flipped world): it stands on the other side, nothing else changes.
  const flipped = basisOf([0, -1, 0], [0, 0, -1]);
  partToWorld({ shape: 'box', slot: 'upper', centre: [0, 2, 1], tilt: 0, scale: [1, 1, 1] }, flipped, [0, 0, 0], out);
  nearVec(Array.from(out.slice(12, 15)), [0, -2, -1], 1e-6);
});

test('a vehicle is a box of its measured size on its own wheels; a bike has two; the rest is a plain box', () => {
  const size = { height_m: 1.5, width_m: 1.8, length_m: 4.6 };
  const car = vehicleParts('car', size);
  assert.equal(car.length, 5); // the body and four wheels
  const body = car[0];
  const wheels = car.slice(1);
  assert.ok(wheels.every((w) => w.shape === 'cylinder' && w.lying && w.slot === 'wheel'));
  near(body.centre[1] + body.scale[1] / 2, size.height_m); // the roof is at the measured height
  near(body.scale[2], size.length_m); // the body is as long as the thing
  near(body.scale[0], size.width_m - BODY_INSET_WHEELS * WHEELS.car.widthM);
  // The wheels' outer faces are the thing's width, they are on the ground, and the body clears it.
  for (const w of wheels) {
    near(Math.abs(w.centre[0]) + w.scale[1] / 2, size.width_m / 2, 1e-12);
    near(w.centre[1], w.scale[0]); // the hub's height is the radius: the tyre is on the ground
    assert.ok(Math.abs(w.centre[2]) < size.length_m / 2);
  }
  assert.ok(body.centre[1] - body.scale[1] / 2 > 0);
  const { low, high } = verticalExtent(car);
  near(low, 0, 1e-12);
  near(high, size.height_m, 1e-12);
  assert.equal(new Set(wheels.map((w) => Math.sign(w.centre[0]))).size, 2); // both sides
  assert.equal(new Set(wheels.map((w) => Math.sign(w.centre[2]))).size, 2); // front and back
  // A thing of no known length takes its kind's typical one; wheels do not outgrow a small thing.
  const typical = vehicleParts('bus', { height_m: 3.2, width_m: 2.5, length_m: null });
  near(typical[0].scale[2], 12);
  const little = vehicleParts('car', { height_m: 0.5, width_m: 0.6, length_m: 1 });
  assert.ok(little[1].scale[0] <= 0.4 * 0.5 + 1e-12);
  // Bikes: two wheels in line, a handlebar as high as the bike.
  const bike = bikeParts('bicycle', { height_m: 1.05, width_m: 0.6, length_m: null });
  const bikeWheels = bike.filter((p) => p.shape === 'cylinder');
  assert.equal(bikeWheels.length, 2);
  near(Math.abs(bikeWheels[0].centre[2] - bikeWheels[1].centre[2]), 1.75 - 2 * 0.34, 1e-12); // hub to hub: the length less a wheel's diameter
  near(verticalExtent(bike).high, 1.05, 1e-9);
  assert.equal(bikeParts('motorcycle', { height_m: 1.2, width_m: 0.8, length_m: 2.1 }).filter((p) => p.shape === 'cylinder').length, 2);
  // The rest: a box of the thing's size, its length its width where it has none.
  const [animal] = partsOf('animal', { height_m: 0.8, width_m: 0.4, length_m: null });
  assert.deepEqual(animal.scale, [0.4, 0.8, 0.4]);
  assert.deepEqual(boxParts({ height_m: 1, width_m: 2, length_m: 3 }, 'other')[0].scale, [2, 1, 3]);
  assert.equal(partsOf('person', { height_m: 1.7, width_m: 0.5, length_m: null }).length, 15);
});

test('the file\'s up must be the cameras\' up: a track whose cameras are held upright', () => {
  // OpenCV camera, x right, y down, z forward, in a y-up world: c2w's y column is (0, -1, 0).
  const upright = { c2w: [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]] };
  assert.equal(agreesWithCameras([0, 1, 0], [upright, upright]), true);
  assert.equal(agreesWithCameras([0, -1, 0], [upright, upright]), false);
  assert.equal(agreesWithCameras([0.1, 0.99, 0], [upright]), true);
  // A camera pitched down 30 degrees still has its image's top on the up side.
  const [c, s] = [Math.cos(deg(30)), Math.sin(deg(30))];
  const pitched = { c2w: [[1, 0, 0, 0], [0, -c, -s, 0], [0, s, -c, 0], [0, 0, 0, 1]] };
  assert.equal(agreesWithCameras([0, 1, 0], [pitched]), true);
});
