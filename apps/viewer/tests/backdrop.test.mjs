import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// src/lib/backdrop.ts (docs/live.md, "The backdrop"): what of a scan's ``backdrop`` entry is drawn, and the colours over the horizon by the degree.
const source = await readFile(new URL('../src/lib/backdrop.ts', import.meta.url), 'utf8');
const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { RAMP_TEXELS, backdropOf, rampTexels } = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);

const file = (name) => `/m/${name}`;
const SKY = [{ deg: 0, rgb: [200, 210, 220] }, { deg: 10, rgb: [100, 110, 120] }, { deg: 90, rgb: [20, 30, 40] }];
const GROUND = { plane: -1.4, file: 'splat/backdrop.jpg', bounds: { min: [-30, -40], max: [34, 24] } };
const ENTRY = { file: 'splat/backdrop.json', sky: SKY, room: null, ground: GROUND };

test('an entry is drawn with its sky and its ground, whose file is a URL', () => {
  assert.deepEqual(backdropOf(ENTRY, file), { above: SKY, ground: { plane: -1.4, url: '/m/splat/backdrop.jpg', min: [-30, -40], max: [34, 24] } });
});

test('a room\'s tone is what is over the horizon indoors, and either half may be missing', () => {
  assert.equal(backdropOf({ ...ENTRY, sky: null, room: SKY }, file).above, SKY);
  assert.equal(backdropOf({ ...ENTRY, sky: null }, file).above, null);
  assert.equal(backdropOf({ ...ENTRY, ground: null }, file).ground, null);
});

test('nothing to draw, or nothing that can be, is no backdrop', () => {
  for (const entry of [null, undefined, { ...ENTRY, sky: null, ground: null }]) assert.equal(backdropOf(entry, file), null);
  assert.equal(backdropOf({ ...ENTRY, sky: [{ deg: 0, rgb: [1, 2] }], ground: { ...GROUND, plane: null } }, file), null);
  assert.equal(backdropOf({ ...ENTRY, sky: [...SKY].reverse() }, file).above, null);
  assert.equal(backdropOf({ ...ENTRY, ground: { ...GROUND, bounds: { min: [0, 0], max: [0, 5] } } }, file).ground, null);
});

test('the colours are the stops\' at their degrees and linear between them', () => {
  const texels = rampTexels(SKY);
  const at = (deg) => [...texels.subarray(4 * deg, 4 * deg + 4)];
  assert.equal(texels.length, 4 * RAMP_TEXELS);
  assert.deepEqual(at(0), [200, 210, 220, 255]);
  assert.deepEqual(at(5), [150, 160, 170, 255]);
  assert.deepEqual(at(10), [100, 110, 120, 255]);
  assert.deepEqual(at(50), [60, 70, 80, 255]);
  assert.deepEqual(at(90), [20, 30, 40, 255]);
  assert.deepEqual([...rampTexels([{ deg: 20, rgb: [1, 2, 3] }]).subarray(0, 4)], [1, 2, 3, 255]); // one stop: one colour
});
