import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/characters.ts (which character, how fast it walks, the clothes' split, which vehicle model), shadowFit.ts (the sun's shadow camera) and groundTexture.ts
// (the ground picture's quad), and the shape of a real ``objects.json`` (a trimmed copy made by hand: the owner's recording is not kept in the repository). Modules are loaded
// as in object-tracks.test.mjs: transpiled, as data: URLs, their relative imports first.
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
const C = await load('characters');
const S = await load('shadowFit');
const G = await load('groundTexture');
const { parseObjectTracks, prepareObjects, WALKING_MPS, GAIT_RAMP_MPS } = await load('objectTracks');

const near = (a, b, eps = 1e-9, message = '') => assert.ok(Math.abs(a - b) <= eps, `${message} ${a} is not ${b} (within ${eps})`);

test('a person is always the same character, and a crowd shows both', () => {
  assert.equal(C.characterOf(4), 'male');
  assert.equal(C.characterOf(7), 'female');
  assert.equal(C.characterOf(-3), 'female');
  assert.equal(C.characterOf(12), C.characterOf(12));
  const seen = new Set(Array.from({ length: 10 }, (_, id) => C.characterOf(id)));
  assert.deepEqual([...seen].sort(), ['female', 'male']);
});

test('the class picks the vehicle model, by height for cars and trucks', () => {
  assert.equal(C.vehicleModelFor('car', 1.45), 'sedan');
  assert.equal(C.vehicleModelFor('car', C.SUV_FROM_HEIGHT_M), 'suv');
  assert.equal(C.vehicleModelFor('car', 1.7), 'suv');
  assert.equal(C.vehicleModelFor('car', C.VAN_FROM_HEIGHT_M), 'van');
  assert.equal(C.vehicleModelFor('truck', 1.9), 'truck');
  assert.equal(C.vehicleModelFor('truck', C.BOX_TRUCK_FROM_HEIGHT_M), 'delivery');
  assert.equal(C.vehicleModelFor('bus', 3), 'bus');
  assert.equal(C.vehicleModelFor('bicycle', 1.1), 'bicycle');
  for (const kind of ['person', 'motorcycle', 'animal', 'other']) assert.equal(C.vehicleModelFor(kind, 1.5), null, kind);
  assert.equal(C.modelUrl('/', 'sedan'), '/models/vehicles/sedan.glb');
  assert.equal(C.modelUrl('/app/', 'male'), '/app/models/characters/male.glb');
  assert.equal(C.modelUrl('/', 'motion'), '/models/characters/motion.glb');
});

test('a model is scaled to the length, width and height it is to have', () => {
  assert.deepEqual(C.fitScale([2, 1, 4], [1.8, 1.5, 4.5]), [0.9, 1.5, 1.125]);
  near(C.scaleFor('male', 1.8101), 1);
  near(C.scaleFor('female', 1.7666 / 2), 0.5);
});

test('the walk clip is played at the speed that plants the feet: the rate follows the speed over the stride', () => {
  for (const name of C.CHARACTER_NAMES) {
    const stride = C.walkStrideM(name, 1.75);
    near(C.walkCyclesPerSecond(name, 1.75, stride), 1, 1e-12, 'one stride a second at a stride a second');
    near(C.playbackRate(name, 1.75, stride), C.MOTION.walkS, 1e-12);
    near(C.playbackRate(name, 1.75, 2 * stride), 2 * C.MOTION.walkS, 1e-12);
    near(C.playbackRate(name, 1.75, 0), 0);
    // A taller person has the longer stride, in proportion.
    near(C.walkStrideM(name, 3.5) / C.walkStrideM(name, 1.75), 2, 1e-12);
    // The clip's phase is the walked distance over the stride, wrapped, and is the same on a seek back to the same place.
    near(C.walkClipTime(name, 1.75, 0), 0);
    near(C.walkClipTime(name, 1.75, stride / 2), C.MOTION.walkS / 2, 1e-9);
    near(C.walkClipTime(name, 1.75, 3 * stride + stride / 4), C.MOTION.walkS / 4, 1e-9);
    assert.ok(C.walkClipTime(name, 1.75, -0.3) >= 0 && C.walkClipTime(name, 1.75, -0.3) < C.MOTION.walkS);
  }
  // At the clip's own stride (1.3 m for the mannequin's 0.9167 m pelvis) a mannequin-sized person plays at rate 1 at 1.3 / 1.3333 m/s.
  near(C.MOTION.walkStrideM / C.MOTION.walkS, 0.975, 1e-3);
});

test('idle and walk are cross-faded by speed: idle under the walking speed, walk from the ramp\'s end, the weights add to one', () => {
  assert.deepEqual(C.clipWeights(0), { idle: 1, walk: 0 });
  assert.deepEqual(C.clipWeights(WALKING_MPS), { idle: 1, walk: 0 });
  assert.deepEqual(C.clipWeights(WALKING_MPS + GAIT_RAMP_MPS), { idle: 0, walk: 1 });
  assert.deepEqual(C.clipWeights(10), { idle: 0, walk: 1 });
  let before = 0;
  for (let speed = 0; speed <= 3; speed += 0.05) {
    const { idle, walk } = C.clipWeights(speed);
    near(idle + walk, 1, 1e-12);
    assert.ok(walk >= before - 1e-12, 'the walk weight never falls as the speed grows');
    before = walk;
  }
  near(C.idleClipTime(0), 0);
  near(C.idleClipTime(C.MOTION.idleS + 0.5), 0.5, 1e-9);
  assert.ok(C.idleClipTime(-0.5) >= 0 && C.idleClipTime(-0.5) < C.MOTION.idleS);
});

test('the tint split: the upper colour on the upper body, the lower on the lower, shoes on the feet, skin where no bone of the clothes moves', () => {
  const sum = (w) => w.upper + w.lower + w.shoes + w.skin;
  const pure = [[[1, 0, 0], 'upper'], [[0, 1, 0], 'lower'], [[0, 0, 1], 'shoes'], [[0, 0, 0], 'skin']];
  for (const [region, part] of pure) {
    const w = C.clothesWeights(region);
    near(w[part], 1, 1e-12, part);
    near(sum(w), 1, 1e-12);
  }
  // The belt, where the skin weights are half on each: shared between upper and lower, never over one in all.
  const belt = C.clothesWeights([0.5, 0.5, 0]);
  near(belt.upper, belt.lower, 1e-12);
  near(sum(belt), 1, 1e-12);
  assert.ok(belt.upper > 0 && belt.upper < 1);
  // A weak influence is skin (a head's neck bone), a strong one is clothes.
  assert.equal(C.clothesWeights([0.2, 0, 0]).upper, 0);
  assert.equal(C.clothesWeights([0.8, 0, 0]).upper, 1);
  for (const r of [[0.9, 0.9, 0.9], [0.4, 0.6, 0.5], [1, 1, 0]]) {
    const w = C.clothesWeights(r);
    near(sum(w), 1, 1e-12);
    for (const k of ['upper', 'lower', 'shoes', 'skin']) assert.ok(w[k] >= 0, k);
  }
});

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

test('the sun is above the ground at its elevation, and the shadow camera holds every object, with the pad, in front of the far plane', () => {
  const up = [0, 1, 0];
  const sun = S.sunDirection(up, [1, 0, 0]);
  near(Math.hypot(...sun), 1, 1e-12);
  near(dot(sun, up), Math.sin((S.SUN_ELEVATION_DEG * Math.PI) / 180), 1e-12);
  assert.equal(S.fitShadow([], sun, up), null);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let round = 0; round < 50; round++) {
    const casters = Array.from({ length: 1 + Math.floor(rand() * 60) }, () => ({
      centre: [(rand() - 0.5) * 80, 0.8 + rand(), (rand() - 0.5) * 80], radius: 0.5 + rand() * 3,
    }));
    const box = S.fitShadow(casters, sun, up);
    for (const c of casters) assert.ok(S.insideShadow(box, c, sun, up), `round ${round}: a caster is outside the box`);
    assert.ok(box.right - box.left >= 2 * S.SHADOW_PAD_M && box.top - box.bottom >= 2 * S.SHADOW_PAD_M);
    assert.ok(box.near > 0 && box.far > box.near);
    // The ground under each caster, the foot, is inside the box's depth too: it is where the shadow falls.
    for (const c of casters) {
      const foot = { centre: [c.centre[0], 0, c.centre[2]], radius: 0 };
      if (c.centre[1] < 2) assert.ok(S.insideShadow(box, foot, sun, up), 'the ground under a caster is in the box');
    }
  }
  // A thing that is not among the casters, far off, is not in the box.
  const box = S.fitShadow([{ centre: [0, 1, 0], radius: 1 }], sun, up);
  assert.equal(S.insideShadow(box, { centre: [50, 1, 0], radius: 1 }, sun, up), false);
  // Straight overhead has no preferred axis, and still gives a box.
  const noon = S.fitShadow([{ centre: [0, 1, 0], radius: 1 }], [0, 1, 0], up);
  assert.ok(noon && Number.isFinite(noon.left) && Number.isFinite(noon.distance));
});

test('the ground quad lies on the texture\'s frame, lifted, with row 0 at the picture\'s top', () => {
  const texture = { origin: [-3, 0, -8], u: [1, 0, 0], v: [0, 0, 1], texel_m: 0.1, width: 60, height: 30 };
  const { positions, uvs, indices } = G.groundQuad(texture);
  assert.deepEqual(Array.from(positions), [-3, G.GROUND_LIFT_M, -8, 3, G.GROUND_LIFT_M, -8, -3, G.GROUND_LIFT_M, -5, 3, G.GROUND_LIFT_M, -5].map((v) => Math.fround(v)));
  assert.deepEqual(Array.from(uvs), [0, 0, 1, 0, 0, 1, 1, 1]);
  assert.deepEqual(Array.from(indices), [0, 1, 2, 1, 3, 2]);
  assert.equal(G.groundQuad(texture, 0).positions[1], 0);
  assert.equal(G.groundTextureProblem({ colour: 'c', alpha: 'a', ...texture }, 4096), null);
  assert.match(G.groundTextureProblem({ colour: 'c', alpha: 'a', ...texture, texel_m: 0 }, 4096), /texel/);
  assert.match(G.groundTextureProblem({ colour: 'c', alpha: 'a', ...texture, width: 5000 }, 4096), /over the GPU/);
  assert.match(G.groundTextureProblem({ colour: 'c', alpha: 'a', ...texture, v: [1, 0, 0] }, 4096), /one line/);
  assert.match(G.groundTextureProblem({ colour: 'c', alpha: 'a', ...texture, origin: [0, NaN, 0] }, 4096), /frame/);
});

// A trimmed copy, by hand, of the shape of a real ``track/objects.json`` (23 people at 2 frames a second, the ground not at the origin, an extra ``foot_from`` on each sample,
// a person only predicted at its ends, small heights and a null length).
const REAL_SHAPE = {
  version: 1, stage: 'objects', fps: 2.0, up: [0.0, 1.0, 0.0], ground: { point: [0.0, -1.4, 0.0], normal: [0.0, 1.0, 0.0] },
  objects: [
    {
      id: 0, kind: 'person', class: 'person', ego: false, height_m: 0.96, width_m: 0.307, length_m: null, colours: { upper: [101, 73, 65], lower: [30, 20, 33] },
      samples: [
        { t: 0.0, foot: [1.486, -1.4, -3.475], heading: [-0.3808, -0.0, 0.9246], speed: 2.113, seen: true, score: 0.329, foot_from: 'ground' },
        { t: 0.5, foot: [1.2, -1.4, -3.0], heading: [-0.3808, -0.0, 0.9246], speed: 1.9, seen: true, score: 0.4, foot_from: 'ground' },
        { t: 1.0, foot: [1.0, -1.4, -2.6], heading: [-0.3808, -0.0, 0.9246], speed: 1.9, seen: false, score: null, foot_from: 'predicted' },
      ],
    },
    {
      id: 1, kind: 'person', class: 'person', ego: true, height_m: 1.62, width_m: 0.5, length_m: null, colours: { upper: null, lower: null },
      samples: [{ t: 0.0, foot: [0, -1.4, 0], heading: [0, 0, -1], speed: 0.0, seen: true, score: 0.9, foot_from: 'ground' }],
    },
  ],
};

test('the real objects file\'s shape parses and is prepared: extra sample fields, a ground off the origin, no colours', () => {
  const file = parseObjectTracks(structuredClone(REAL_SHAPE));
  assert.equal(file.objects.length, 2);
  const tracks = prepareObjects(file);
  assert.equal(tracks.objects.length, 2);
  assert.equal(tracks.objects[0].height_m, 0.96);
});

test('the shape a real track of December has: a truck, an "other" and a person with a null height, extra sample fields; each gets a size and a model or the figure', () => {
  const extra = { foot_from: 'ground+depth', cut: '', range_sd: null };
  const sample = (t) => ({ t, foot: [-1.2, -1.38, -14.2], heading: [0.11, 0, 0.99], speed: 0, seen: true, score: 0.68, ...extra });
  const file = {
    version: 1, stage: 'objects', fps: 2, up: [0, 1, 0], ground: { point: [0, -1.38, 0], normal: [0, 1, 0] },
    objects: [
      { id: 0, kind: 'truck', class: 'truck', ego: false, height_m: 1.996, height_from: 'measured', width_m: 2.5, length_m: 7.5, colours: { upper: [145, 128, 114], lower: null }, samples: [sample(2)] },
      { id: 1, kind: 'other', class: 'bench', ego: false, height_m: 0.865, width_m: 0.845, length_m: null, colours: { upper: [1, 2, 3], lower: null }, samples: [sample(2)] },
      { id: 2, kind: 'person', class: 'person', ego: false, height_m: null, width_m: null, length_m: null, colours: null, samples: [sample(2), { ...sample(2.5), range_sd: 0.3 }] },
    ],
  };
  const warn = console.warn;
  console.warn = () => {};
  const parsed = parseObjectTracks(file);
  console.warn = warn;
  assert.equal(parsed.objects.length, 3);
  const [truck, other, person] = parsed.objects;
  assert.equal(C.vehicleModelFor(truck.kind, truck.height_m), 'truck'); // under the box truck's height
  assert.equal(C.vehicleModelFor(other.kind, other.height_m), null); // no model of its own: the figure's box
  assert.equal(person.height_m, 1.7); // the person's typical height
  assert.equal(person.width_m, 0.5);
  assert.equal(prepareObjects(parsed).objects.length, 3);
});
