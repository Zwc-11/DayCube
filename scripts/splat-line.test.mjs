import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/splatLine.ts: which line the splat's training shows over the 3D view, from the moment's job and what the moment says (transpiled and loaded as a data: URL, as the other unit tests do).
const source = await readFile(new URL('../apps/viewer/src/lib/splatLine.ts', import.meta.url), 'utf8');
const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { splatLine, SPLAT_LABEL } = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);

const job = (status, message = '', pct = 0) => ({ status, message, pct });

test('a job queued or running gives its own message and a bar from pct, kept between 0 and 100, whatever else the moment says', () => {
  assert.deepEqual(splatLine(job('running', 'Training the photographic 3D, step 300 of 3000', 10), false, false, null), { state: 'going', text: 'Training the photographic 3D, step 300 of 3000', pct: 10 });
  assert.deepEqual(splatLine(job('queued', 'Preparing the pictures for training', 0), false, true, null), { state: 'going', text: 'Preparing the pictures for training', pct: 0 });
  assert.equal(splatLine(job('running', 'x', 140), false, true, null).pct, 100);
  assert.equal(splatLine(job('running', 'x', -3), false, true, null).pct, 0);
  assert.equal(splatLine(job('running', 'x', undefined), false, true, null).pct, 0);
  assert.equal(splatLine(job('running', '', 5), false, true, null).text, SPLAT_LABEL);
});

test('no job and a moment that says it is possible: the label and the button; not possible: nothing; before the first answer: nothing', () => {
  assert.deepEqual(splatLine(null, true, true, null), { state: 'make', text: 'Photographic 3D' });
  assert.equal(splatLine(null, true, false, null), null);
  assert.equal(splatLine(null, false, true, null), null); // no answer yet
  assert.equal(splatLine(null, false, false, null), null);
});

test('a failed job gives its message and the button; a complete one nothing', () => {
  assert.deepEqual(splatLine(job('failed', 'The trainer stopped'), false, false, null), { state: 'failed', text: 'The trainer stopped' });
  assert.equal(splatLine(job('failed', ''), false, true, null).text, SPLAT_LABEL);
  assert.equal(splatLine(job('complete', 'done', 100), false, true, null), null);
});

test('a refusal gives the server\'s reason and no button, over every other state', () => {
  const reason = 'The depth models are not on a GPU';
  for (const [j, none, possible] of [[null, true, true], [job('failed', 'x'), false, true], [null, false, false]]) assert.deepEqual(splatLine(j, none, possible, reason), { state: 'refused', text: reason });
});
