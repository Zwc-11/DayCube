import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/splatImagined.ts (docs/imagined.md, "The imagined world"): the imagined part of a trained splat, as the Splat view and
// the day's stage take it from ``scene.splat.imagined``.
const source = await readFile(new URL('../apps/viewer/src/lib/splatImagined.ts', import.meta.url), 'utf8');
const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { imaginedSplats } = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);

const file = (name) => `/api/vault/2026-01-01/moments/mo_example/${name}`;
const ENTRY = { file: 'splat/imagined.splat', splats: 1200, share: 0.41, views: 81, painter: { sampler: 'rcm', steps: 4 } };

test('an entry with a file and a share is drawn from its file in the moment\'s folder, with its share', () => {
  assert.deepEqual(imaginedSplats({ imagined: ENTRY }, file), { url: '/api/vault/2026-01-01/moments/mo_example/splat/imagined.splat', share: 0.41 });
  assert.deepEqual(imaginedSplats({ imagined: { ...ENTRY, share: 0 } }, file)?.share, 0);
  assert.deepEqual(imaginedSplats({ imagined: { ...ENTRY, share: 1 } }, file)?.share, 1);
});

test('no splat, no entry, or a null one: nothing to draw', () => {
  assert.equal(imaginedSplats(null, file), null);
  assert.equal(imaginedSplats({ status: 'trained' }, file), null);
  assert.equal(imaginedSplats({ imagined: null }, file), null);
});

test('an entry of no splats is nothing to draw: no file, no switch, no badge, and nothing amiss', (t) => {
  const warn = t.mock.method(console, 'warn', () => undefined);
  assert.equal(imaginedSplats({ imagined: { ...ENTRY, splats: 0 } }, file), null);
  assert.equal(warn.mock.callCount(), 0);
});

test('an entry without a file, a count of splats or a share from 0 to 1 is not drawn: nothing generated is drawn without its badge\'s number', (t) => {
  const warn = t.mock.method(console, 'warn', () => undefined);
  const wrong = [
    { ...ENTRY, file: '' }, { ...ENTRY, file: 3 }, { ...ENTRY, splats: undefined }, { ...ENTRY, splats: -1 }, { ...ENTRY, splats: 2.5 }, { ...ENTRY, splats: '1200' },
    { ...ENTRY, share: undefined }, { ...ENTRY, share: '0.4' }, { ...ENTRY, share: Number.NaN }, { ...ENTRY, share: 1.2 }, { ...ENTRY, share: -0.1 }, 'splat/imagined.splat',
  ];
  for (const imagined of wrong) assert.equal(imaginedSplats({ imagined }, file), null, JSON.stringify(imagined));
  assert.equal(warn.mock.callCount(), wrong.length);
});
