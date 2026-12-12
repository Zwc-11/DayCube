import type { ReplayFrame, ScanReplay } from '@daycube/schemas';

export type ReplayMode = 'offline' | 'past' | 'buffered' | 'buffered-fill' | 'buffered-guarded';
export type ReplayInspect = 'composite' | 'observed' | 'filled' | 'unknown' | 'status';

export const DEFAULT_LOOKAHEAD_MS = 500;
export const MAX_CACHED_PHOTOS = 10;
export const MAX_PHOTO_CACHE_BYTES = 48 * 1024 * 1024;
export const SUPPORT_BIT_FULL = 4;
export const SUPPORT_BIT_CAUSAL = 8;
export const SUPPORT_BIT_PLUS1 = 16;

const TIME_EPS = 1e-8;

/** Return the largest frame index whose timestamp is <= cutoff, or 0 if cutoff precedes the first frame. */
export function lastIndexAtOrBefore(frames: readonly ReplayFrame[], cutoff: number): number {
  if (!frames.length) return -1;
  if (cutoff <= frames[0].t + TIME_EPS) return 0;
  const last = frames.length - 1;
  if (cutoff >= frames[last].t - TIME_EPS) return last;
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= cutoff + TIME_EPS) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Binary search for the bracketing left index inside the prefix [0 .. maxIndex]. */
export function prefixInterval(frames: readonly ReplayFrame[], t: number, maxIndex: number): number {
  const hiBound = Math.max(0, Math.min(frames.length - 1, maxIndex));
  if (hiBound === 0) return 0;
  let lo = 0;
  let hi = hiBound;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * Select the exact corroboration bit in grid.png's blue channel matching a prefix ending at ``maxIndex``:
 * - ``i <= maxIndex - 2``: both i+1 and i+2 are in the prefix -> full bit (+4)
 * - ``i === maxIndex - 1``: only i+1 is in the prefix -> +1 bit (+16)
 * - ``i === maxIndex``: no future neighbor is in the prefix -> causal bit (+8)
 */
export function supportBitForPrefix(index: number, maxIndex: number, hasPrefixBits: boolean): number {
  if (!hasPrefixBits) return SUPPORT_BIT_FULL;
  if (index <= maxIndex - 2) return SUPPORT_BIT_FULL;
  if (index === maxIndex - 1) return SUPPORT_BIT_PLUS1;
  return SUPPORT_BIT_CAUSAL;
}

/** Compute causal or prefix-bounded lift for frame ``index`` without reading any frame past ``maxIndex``. */
export function boundedLiftAt(
  frames: readonly ReplayFrame[],
  index: number,
  maxIndex: number,
  mode: ReplayMode,
): number {
  const frame = frames[index];
  if (!frame) return 0;
  if (mode === 'offline') return frame.lift_m;
  const causal = frame.causal_lift_m ?? frame.lift_m;
  if (mode === 'past' || index >= maxIndex) return causal;
  // In buffered modes, allow backward anticipation ONLY using frames within [index .. maxIndex].
  let best = causal;
  const last = Math.min(frames.length - 1, maxIndex);
  for (let j = index + 1; j <= last; j++) {
    const other = frames[j].causal_lift_m ?? frames[j].lift_m;
    const dt = Math.max(0, frames[j].t - frame.t);
    best = Math.min(best, other + 0.4 * dt);
  }
  return Math.max(0, Math.min(0.85, best));
}

export interface PassBracket {
  maxIndex: number;
  left: number;
  right: number;
  phase: number;
  gap: boolean;
  adjacent: number;
  startA: number;
  startB: number;
}

/** Compute exact two-sided projection bracket restricted strictly to frames [0 .. maxIndex]. */
export function bracketForPrefix(frames: readonly ReplayFrame[], targetTime: number, maxIndex: number): PassBracket {
  const bound = Math.max(0, Math.min(frames.length - 1, maxIndex));
  if (bound === 0) {
    return { maxIndex: 0, left: 0, right: 0, phase: 0, gap: false, adjacent: 0, startA: 0, startB: 0 };
  }
  const left = prefixInterval(frames, targetTime, bound);
  const right = Math.min(bound, left + 1);
  const first = frames[left];
  const second = frames[right];
  const span = second.t - first.t;
  let phase = span > 0 ? Math.max(0, Math.min(1, (targetTime - first.t) / span)) : 0;
  const gap = span > 2;
  if (gap) phase = phase <= 0.5 ? 0 : 1;
  const adjacent = phase > 0 && phase < 1 && Math.max(phase, 1 - phase) * span <= 0.8 ? 1 : 0;
  const startA = gap && phase === 1 ? right : left;
  const startB = gap && phase === 0 ? left : right;
  return { maxIndex: bound, left, right, phase, gap, adjacent, startA, startB };
}

export interface ReplayWindowPlan {
  mode: ReplayMode;
  targetTimeS: number;
  pastCutoffS: number;
  bufferCutoffS: number;
  effectiveDelayMs: number;
  pastMaxIndex: number;
  bufferMaxIndex: number;
  poseBracket: PassBracket;
  pastPass: PassBracket;
  bufferPass: PassBracket | null;
  requiredIndices: number[];
  prefetchWindow: [number, number];
}

/**
 * Plan exact frame cutoffs, pose bracket, render passes, and bounded prefetch window for a target clock time.
 * Guarantees that:
 * - ``past`` never loads or projects any frame with t > targetTimeS.
 * - ``buffered*`` modes never project any frame with t > targetTimeS + lookaheadMs / 1000.
 * - When ``following`` is true in buffered modes, displayed target time trails clock time by ``lookaheadMs``
 *   so frames up to ``targetTime + lookahead`` are already recorded.
 */
export function planReplayStep(
  data: Pick<ScanReplay, 'frames'>,
  clockTimeS: number,
  options: {
    mode: ReplayMode;
    lookaheadMs?: number;
    following: boolean;
  },
): ReplayWindowPlan {
  const { frames } = data;
  const last = frames.length - 1;
  const mode = options.mode;
  const lookaheadS = Math.max(0, (options.lookaheadMs ?? DEFAULT_LOOKAHEAD_MS) / 1000);
  const isBuffered = mode === 'buffered' || mode === 'buffered-fill' || mode === 'buffered-guarded';

  if (mode === 'offline') {
    const bracket = bracketForPrefix(frames, clockTimeS, last);
    const lo = Math.max(0, bracket.left - 4);
    const hi = Math.min(last, bracket.left + 5);
    return {
      mode,
      targetTimeS: clockTimeS,
      pastCutoffS: frames[last].t,
      bufferCutoffS: frames[last].t,
      effectiveDelayMs: 0,
      pastMaxIndex: last,
      bufferMaxIndex: last,
      poseBracket: bracket,
      pastPass: bracket,
      bufferPass: null,
      requiredIndices: bracket.left === bracket.right ? [bracket.left] : [bracket.left, bracket.right],
      prefetchWindow: [lo, hi],
    };
  }

  // In live playback (following=true), buffered display lags incoming video by lookaheadS so context is available.
  // In manual/eval pose mode (following=false), clockTimeS is the exact requested target timestamp.
  const targetTimeS =
    isBuffered && options.following ? Math.max(frames[0].t, clockTimeS - lookaheadS) : clockTimeS;
  const effectiveDelayMs = isBuffered && options.following ? Math.max(0, (clockTimeS - targetTimeS) * 1000) : 0;

  const pastMaxIndex = lastIndexAtOrBefore(frames, targetTimeS);
  const bufferCutoffS = isBuffered ? targetTimeS + lookaheadS : targetTimeS;
  const bufferMaxIndex = isBuffered ? lastIndexAtOrBefore(frames, bufferCutoffS) : pastMaxIndex;

  const pastPass = bracketForPrefix(frames, targetTimeS, pastMaxIndex);
  const bufferPass = isBuffered ? bracketForPrefix(frames, targetTimeS, bufferMaxIndex) : null;
  const poseBracket = bufferPass ?? pastPass;

  const requiredSet = new Set<number>([pastPass.left, pastPass.right]);
  if (bufferPass) {
    requiredSet.add(bufferPass.left);
    requiredSet.add(bufferPass.right);
  }
  const activeMax = isBuffered ? bufferMaxIndex : pastMaxIndex;
  // Never prefetch past activeMax in strict past mode; in buffered mode stay within activeMax + 2 (still bounded <= MAX_CACHED_PHOTOS).
  const prefetchHi = mode === 'past' ? activeMax : Math.min(last, activeMax + 2);
  const prefetchLo = Math.max(0, Math.min(pastPass.left - 4, prefetchHi - (MAX_CACHED_PHOTOS - 1)));
  return {
    mode,
    targetTimeS,
    pastCutoffS: targetTimeS,
    bufferCutoffS,
    effectiveDelayMs: Math.round(effectiveDelayMs * 10) / 10,
    pastMaxIndex,
    bufferMaxIndex,
    poseBracket,
    pastPass,
    bufferPass,
    requiredIndices: [...requiredSet].sort((a, b) => a - b),
    prefetchWindow: [prefetchLo, Math.min(prefetchHi, prefetchLo + MAX_CACHED_PHOTOS - 1)],
  };
}

/** Enforce both count and byte-budget LRU eviction on cached photo entries while preserving pinned indices. */
export function selectEvictions(
  entries: ReadonlyArray<{ index: number; bytes: number; lastUsed: number }>,
  pinned: ReadonlySet<number>,
  maxCount = MAX_CACHED_PHOTOS,
  maxBytes = MAX_PHOTO_CACHE_BYTES,
): number[] {
  let count = entries.length;
  let totalBytes = 0;
  for (const e of entries) totalBytes += e.bytes;
  if (count <= maxCount && totalBytes <= maxBytes) return [];
  const candidates = entries
    .filter((e) => !pinned.has(e.index))
    .sort((a, b) => a.lastUsed - b.lastUsed || a.index - b.index);
  const evict: number[] = [];
  for (const item of candidates) {
    if (count <= maxCount && totalBytes <= maxBytes) break;
    evict.push(item.index);
    count -= 1;
    totalBytes -= item.bytes;
  }
  return evict;
}
