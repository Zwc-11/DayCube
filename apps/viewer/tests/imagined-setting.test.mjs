import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// src/lib/imaginedSetting.ts (docs/imagined.md): the one choice of whether what a model painted is shown. The module keeps it for the visit, so each test loads its own.
const source = (await readFile(new URL('../src/lib/imaginedSetting.ts', import.meta.url), 'utf8')).replace(/^import .* from 'react';$/m, 'const useEffect = null, useState = null;');
const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
let visit = 0;
const load = () => import(`data:text/javascript;base64,${Buffer.from(`${js}\n// visit ${visit++}`).toString('base64')}`);

/** ``localStorage`` as this browser has it: a store, or one whose every use throws. */
function browser(storage) {
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, ...storage });
}
const store = () => {
  const kept = new Map();
  return { value: { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => void kept.set(k, v) } };
};

test('it is off until it is switched on, and the next visit has the last choice', async () => {
  browser(store());
  const first = await load();
  assert.equal(first.imaginedShown(), false);
  first.showImagined(true);
  assert.equal(first.imaginedShown(), true);
  const second = await load();
  assert.equal(second.imaginedShown(), true);
  second.showImagined(false);
  assert.equal((await load()).imaginedShown(), false);
});

test('every view that watches is told, until it stops', async () => {
  browser(store());
  const setting = await load();
  const told = [];
  const stop = setting.watchImagined(() => told.push(setting.imaginedShown()));
  setting.showImagined(true);
  stop();
  setting.showImagined(false);
  assert.deepEqual(told, [true]);
});

test('storage that throws is off, and a choice still holds for the visit', async () => {
  browser({ get: () => { throw new Error('blocked'); } });
  const setting = await load();
  assert.equal(setting.imaginedShown(), false);
  setting.showImagined(true);
  assert.equal(setting.imaginedShown(), true);
});
