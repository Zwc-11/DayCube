import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/replay.ts: which photographs a time takes, where their tiles are, and how much of the replay a place beside the path shows.
const source = (await readFile(new URL('../apps/viewer/src/lib/replay.ts', import.meta.url), 'utf8')).replace(/^import \{ TIME_EPS_S \}.*$/m, 'const TIME_EPS_S = 1e-6;');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { MAX_PHOTOS, NEAR_S, RANKS, REACH_M, SPLAT_REACH_M, STILL_FULL_M, STILL_GONE_M, isListed, isShownAt, matteOf, parseReplay, planAt, stillAt, tileOf, wantedPhotos } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

const frames = Array.from({ length: 40 }, (_, k) => ({ key: `f${k}`, t: k / 10 }));

test('a time between two photographs takes three on each side, and what moves from the nearest alone', () => {
  const plan = planAt(frames, 1.03);
  assert.deepEqual(plan.sources.map((s) => s.frame), [10, 9, 8, 11, 12, 13]);
  assert.equal(plan.nearest, 10);
  assert.ok(Math.abs(plan.phase - 0.3) < 1e-9);
  assert.deepEqual(plan.sources.filter((s) => !s.still).map((s) => s.frame), [10]);
  assert.equal(planAt(frames, 1.07).nearest, 11);
});

test('no photograph is farther in time than NEAR_S, whatever the track', () => {
  for (const t of [0, 0.02, 1.05, 2.345, 3.9, 4.2]) for (const s of planAt(frames, t).sources) assert.ok(Math.abs(frames[s.frame].t - t) <= NEAR_S && s.rank < RANKS);
  assert.deepEqual(planAt(frames, 0).sources.map((s) => s.frame), [0, 1, 2, 3]);
  const gap = [{ t: 0 }, { t: 0.1 }, { t: 3 }];
  assert.equal(planAt(gap, 1.5), null);
  assert.deepEqual(planAt(gap, 0.3).sources.map((s) => s.frame), [1, 0]);
  assert.equal(planAt(gap, 2.9).nearest, 2);
  assert.equal(planAt(frames, 9), null);
  assert.equal(planAt([], 0), null);
});

test('with figures for what moves, no photograph shows it', () => {
  assert.ok(planAt(frames, 1.03, true).sources.every((s) => s.still));
});

test('the nearest photograph is loaded first, and never more than are kept', () => {
  const wanted = wantedPhotos(frames, planAt(frames, 2.02));
  assert.equal(wanted[0].key, 'f20');
  assert.equal(wanted.length, MAX_PHOTOS);
  assert.equal(new Set(wanted).size, MAX_PHOTOS);
  assert.ok(wantedPhotos(frames, planAt(frames, 3.9)).length <= MAX_PHOTOS);
});

const index = { version: 1, track: 'a'.repeat(32), width: 144, height: 192, columns: 8, rows: 2, frames: 40, pages: [0, 1, 2].map((k) => `replay/${'b'.repeat(32)}/grid00${k}.png`), mattes: `replay/${'b'.repeat(32)}/matte` };

test('a frame has its two tiles on its page, and its matte', () => {
  assert.deepEqual(tileOf(index, 0), { page: 0, x: 0, y: 0 });
  assert.deepEqual(tileOf(index, 9), { page: 0, x: 288, y: 192 });
  assert.deepEqual(tileOf(index, 33), { page: 2, x: 288, y: 0 });
  assert.equal(matteOf(index, 33), `${index.mattes}/000033.png`);
});

test('an index that is not this track’s, or not whole, is not drawn', (t) => {
  t.mock.method(console, 'warn', () => {});
  assert.equal(parseReplay(index, 40), index);
  for (const wrong of [null, {}, { ...index, version: 2 }, { ...index, pages: index.pages.slice(1) }, { ...index, width: 0 }, { ...index, mattes: undefined }, { ...index, mattes: '../matte' }, { ...index, pages: ['../../x.png', ...index.pages.slice(1)] }]) assert.equal(parseReplay(wrong, 40), null);
  assert.equal(parseReplay(index, 41), null);
});

test('the replay is there whole as far as it was measured better, and not at all beyond', () => {
  for (const [splat, reach] of [[false, REACH_M], [true, SPLAT_REACH_M]]) {
    for (const away of [0, 0.5, reach / 2, reach]) assert.equal(isShownAt(away, splat), true);
    for (const away of [reach + 0.01, 2 * reach, 500]) assert.equal(isShownAt(away, splat), false);
  }
  assert.ok(SPLAT_REACH_M < REACH_M);
});

test('the still place is the photographs\u2019, but over a trained splat, where it is the splat\u2019s off the phone\u2019s path', () => {
  for (const away of [0, 1, 5]) assert.equal(stillAt(away, false), 1);
  assert.equal(stillAt(STILL_FULL_M, true), 1);
  assert.equal(stillAt(STILL_GONE_M, true), 0);
  let last = 1;
  for (let m = 0; m < 3; m += 0.05) { const s = stillAt(m, true); assert.ok(s <= last); last = s; }
  assert.ok(STILL_GONE_M < SPLAT_REACH_M);
});

test('one that could not be made is none, and is said nothing of', (t) => {
  const warn = t.mock.method(console, 'warn', () => {});
  for (const entry of [undefined, null, { track: 'a'.repeat(32), failed: true }]) {
    assert.equal(isListed(entry), false);
    assert.equal(parseReplay(entry, 40), null);
  }
  assert.equal(isListed(index), true);
  assert.equal(warn.mock.callCount(), 0);
});
