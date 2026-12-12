import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../apps/viewer/src/lib/replayPolicy.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 },
}).outputText;
const {
  SUPPORT_BIT_CAUSAL,
  SUPPORT_BIT_FULL,
  SUPPORT_BIT_PLUS1,
  boundedLiftAt,
  lastIndexAtOrBefore,
  planReplayStep,
  selectEvictions,
  supportBitForPrefix,
} = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

function makeFrames(times, causalLifts = null) {
  return times.map((t, i) => ({
    frame: i,
    t,
    position: [0, 0, -i],
    forward: [0, 0, -1],
    up: [0, 1, 0],
    fx: 1,
    fy: 1,
    cx: 0.5,
    cy: 0.5,
    lift_m: 0.5,
    causal_lift_m: causalLifts ? causalLifts[i] : Math.min(0.6, 0.1 * i),
  }));
}

test('supportBitForPrefix selects exact prefix corroboration bit without future leakage', () => {
  assert.equal(supportBitForPrefix(5, 5, true), SUPPORT_BIT_CAUSAL);
  assert.equal(supportBitForPrefix(4, 5, true), SUPPORT_BIT_PLUS1);
  assert.equal(supportBitForPrefix(3, 5, true), SUPPORT_BIT_FULL);
  assert.equal(supportBitForPrefix(0, 5, true), SUPPORT_BIT_FULL);
  // Legacy atlas without prefix bits falls back to full bit 2 (+4).
  assert.equal(supportBitForPrefix(5, 5, false), SUPPORT_BIT_FULL);
});

test('past mode never loads, brackets, or smooths lift from frames past target time', () => {
  const frames = makeFrames([0.0, 0.4, 0.8, 1.2, 1.6, 2.0], [0.0, 0.3, 0.45, 0.05, 0.05, 0.05]);
  assert.equal(lastIndexAtOrBefore(frames, 0.95), 2);
  const plan = planReplayStep({ frames }, 0.95, { mode: 'past', following: true });
  assert.equal(plan.pastMaxIndex, 2);
  assert.equal(plan.bufferMaxIndex, 2);
  assert.equal(plan.effectiveDelayMs, 0);
  assert.ok(plan.requiredIndices.every((i) => i <= 2), 'past mode must not require future frames');
  assert.ok(plan.prefetchWindow[1] <= 2, 'past mode must not prefetch beyond pastMaxIndex');
  assert.equal(plan.pastPass.maxIndex, 2);
  assert.equal(plan.pastPass.right, 2);
  // Causal lift at frame 2 ignores the sudden drop to 0.05 at future frame 3.
  assert.equal(boundedLiftAt(frames, 2, 2, 'past'), 0.45);
  // Modifying future frame 3 cannot change past lift at frame 2.
  const mutated = makeFrames([0.0, 0.4, 0.8, 1.2, 1.6, 2.0], [0.0, 0.3, 0.45, 0.85, 0.85, 0.85]);
  assert.equal(boundedLiftAt(mutated, 2, 2, 'past'), 0.45);
});

test('buffered-fill separates live playback delay from fixed-pose eval and bounds future lift', () => {
  const frames = makeFrames([0.0, 0.4, 0.8, 1.2, 1.6, 2.0], [0.0, 0.4, 0.45, 0.05, 0.4, 0.4]);

  // Fixed-pose evaluation (following=false): targetTimeS is clockTimeS, past<=0.95, buffered<=1.45.
  const evalPlan = planReplayStep({ frames }, 0.95, { mode: 'buffered-fill', lookaheadMs: 500, following: false });
  assert.equal(evalPlan.targetTimeS, 0.95);
  assert.equal(evalPlan.pastMaxIndex, 2); // t=0.8
  assert.equal(evalPlan.bufferMaxIndex, 3); // t=1.2 <= 1.45; t=1.6 excluded!
  assert.equal(evalPlan.pastPass.maxIndex, 2);
  assert.equal(evalPlan.bufferPass.maxIndex, 3);
  assert.equal(evalPlan.effectiveDelayMs, 0);
  // Buffered lift at index 2 may anticipate index 3 (t=1.2, dt=0.4 -> 0.05 + 0.16 = 0.21), never index 4.
  assert.ok(Math.abs(boundedLiftAt(frames, 2, 3, 'buffered-fill') - 0.21) < 1e-6);

  // Live playback (following=true): displayed target time lags incoming clock by 500 ms so future context is already recorded.
  const playPlan = planReplayStep({ frames }, 1.45, { mode: 'buffered-fill', lookaheadMs: 500, following: true });
  assert.ok(Math.abs(playPlan.targetTimeS - 0.95) < 1e-6);
  assert.equal(playPlan.effectiveDelayMs, 500);
  assert.equal(playPlan.pastMaxIndex, 2);
  assert.equal(playPlan.bufferMaxIndex, 3);
});

test('selectEvictions enforces both photo count and byte limits while preserving pinned frames', () => {
  const entries = Array.from({ length: 12 }, (_, i) => ({
    index: i,
    bytes: 4 * 1024 * 1024, // 4 MiB each -> 48 MiB total
    lastUsed: i + 1,
  }));
  const pinned = new Set([0, 1, 10, 11]);
  // Count cap 10 evicts the 2 oldest non-pinned entries (indices 2 and 3).
  assert.deepEqual(selectEvictions(entries, pinned, 10, 64 * 1024 * 1024), [2, 3]);
  // Tight byte budget (24 MiB -> 6 entries) evicts the 6 oldest non-pinned entries while keeping pinned 0, 1, 10, 11.
  const evicted = selectEvictions(entries, pinned, 10, 24 * 1024 * 1024);
  assert.deepEqual(evicted, [2, 3, 4, 5, 6, 7]);
  assert.ok(evicted.every((idx) => !pinned.has(idx)));
});
