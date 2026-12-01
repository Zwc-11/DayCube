import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/packWording.ts: what the chip of a video that waits for its GPU pack says, and which face it has.
const source = await readFile(new URL('../apps/viewer/src/lib/packWording.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const words = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
const { INSTALL_START_GRACE_MS, OFFER_ASKED, PACK_POLL_MS, elapsedWords, failedWords, installingWords, lastLine, needsWords, offerWords, offersPainter, onGpu, phaseOf, progressWords, updatingWords } = words;

const pack = (more) => ({ name: 'poses', installed: false, installing: false, updating: false, failed: null, log: [], size_gb: 7, label: '3D from video',
  can_install: true, checkout: 'uv sync --project services/poses', ...more });

test('the elapsed time is read as a clock counts it', () => {
  assert.deepEqual([0, 999, 1000, 45_000, 59_999].map(elapsedWords), ['0 s', '0 s', '1 s', '45 s', '59 s']);
  assert.deepEqual([60_000, 130_000, 120_000, 3_725_000].map(elapsedWords), ['1 min', '2 min 10 s', '2 min', '62 min 5 s']);
  assert.equal(elapsedWords(-5), '0 s');
});

test('the chip says the pack\'s label and size, which the API gives, and nothing the viewer made up of them', () => {
  assert.equal(needsWords(pack()), '3D from video needs its pack · about 7 GB, downloaded once');
  assert.equal(installingWords(pack(), 130_000), 'Installing the 3D from video pack · 2 min 10 s');
  assert.equal(failedWords(pack({ failed: 'uv failed (exit status: 2)' })), 'The 3D from video pack did not install: uv failed (exit status: 2)');
  assert.equal(failedWords(pack()), 'The 3D from video pack did not install: it did not finish');
  const painter = pack({ name: 'painter', label: 'Imagined views', size_gb: 30 });
  assert.equal(offerWords(painter), 'Imagine what the video did not see · Imagined views pack, about 30 GB');
  assert.equal(OFFER_ASKED, 'Installing… the next video is painted');
  assert.equal(lastLine(pack({ log: ['a', 'Downloading torch 55%'] })), 'Downloading torch 55%');
  assert.equal(lastLine(pack()), '');
  assert.equal(PACK_POLL_MS, 1000);
});

test('the app\'s update of an installed pack is not an install: the chip says so, asks nothing, and is never "needs its pack"', () => {
  const now = 1_000_000;
  const updating = pack({ installing: true, updating: true });
  assert.equal(updatingWords(updating, 41_000), 'Updating the 3D from video pack · 41 s');
  assert.equal(progressWords(updating, 41_000, false), 'Updating the 3D from video pack · 41 s');
  assert.equal(progressWords(pack({ installing: true }), 41_000, false), 'Installing the 3D from video pack · 41 s'); // an install is one
  // The update has ended and the video's job has not left its wait yet: still the update's words, not an install's.
  assert.equal(progressWords(pack({ installed: true }), 41_000, true), 'Updating the 3D from video pack · 41 s');
  assert.equal(progressWords(pack({ installed: true }), 41_000, false), 'Installing the 3D from video pack · 41 s');
  // The face is the one an install has, which has no Install and no Cancel; nothing else is possible while it updates.
  assert.equal(phaseOf(updating, null, now), 'installing');
  assert.equal(phaseOf(updating, { at: now - 60_000, seen: true }, now), 'installing');
  assert.equal(phaseOf(updating, { at: now - INSTALL_START_GRACE_MS - 1, seen: false }, now), 'installing');
  assert.notEqual(phaseOf(updating, null, now), 'needs');
});

test('the chip is at one of three faces, and a click of Install is believed for a while before the app says so', () => {
  const now = 1_000_000;
  assert.equal(phaseOf(pack(), null, now), 'needs');
  assert.equal(phaseOf(pack({ installing: true }), null, now), 'installing'); // started from the tools window, say
  assert.equal(phaseOf(pack({ failed: 'no network' }), null, now), 'failed');
  assert.equal(phaseOf(pack({ installed: true }), null, now), 'installing'); // in, and the job is about to leave its wait
  // Install clicked: the API says what the last install said until the app writes its state.
  const ask = { at: now - 2000, seen: false };
  assert.equal(phaseOf(pack({ failed: 'the last one' }), ask, now), 'installing');
  assert.equal(phaseOf(pack(), ask, now), 'installing');
  // The app never began: after the grace the chip is as it was, with the reason of the last failure if there is one.
  const late = { at: now - INSTALL_START_GRACE_MS - 1, seen: false };
  assert.equal(phaseOf(pack(), late, now), 'needs');
  assert.equal(phaseOf(pack({ failed: 'the last one' }), late, now), 'failed');
  // The install was seen to run: what it ends as is believed at once.
  assert.equal(phaseOf(pack({ failed: 'uv failed' }), { at: now - 60_000, seen: true }, now), 'failed');
  assert.equal(phaseOf(pack({ failed: 'uv failed' }), { at: now - 1000, seen: true }, now), 'failed');
});

test('a finished scan offers the painter only where it would paint the next video', () => {
  const painter = (more) => pack({ name: 'painter', label: 'Imagined views', size_gb: 30, ...more });
  assert.deepEqual(['NVIDIA GeForce RTX 5070', 'cpu', null].map(onGpu), [true, false, false]);
  assert.equal(offersPainter(painter(), 'NVIDIA GeForce RTX 5070'), true);
  assert.equal(offersPainter(painter(), 'cpu'), false); // a painting on a processor takes days
  assert.equal(offersPainter(painter(), null), false);
  assert.equal(offersPainter(painter({ installed: true }), 'NVIDIA GeForce RTX 5070'), false);
  assert.equal(offersPainter(painter({ installing: true }), 'NVIDIA GeForce RTX 5070'), false);
  assert.equal(offersPainter(painter({ can_install: false }), 'NVIDIA GeForce RTX 5070'), false);
  assert.equal(offersPainter(painter({ failed: 'no network' }), 'NVIDIA GeForce RTX 5070'), true); // try again, as the chip says
});
