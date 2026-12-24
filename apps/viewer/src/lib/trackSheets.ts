import type { TrackFrame } from '@daycube/api-client';
import { decodeDepth, scanPlacement, type Sheet, sheetOf } from './liveSheet';
import { type PresentInputs, boxResample } from './presentSplats';
import { LOADS_AT_ONCE, MAX_SHEETS, SheetCache, idsOf, siblingUrl } from './trackPlayer';

/** A track frame ready to draw: its sheet (the triangles that did not move first, ``Sheet.still``) and its picture. */
export interface TrackSheet {
  key: string;
  sheet: Sheet;
  bitmap: ImageBitmap;
}

/** The files of a track frame, fetched from the folder ``frames.json`` is in; rejects on a missing one. */
function fetcher(framesUrl: string, signal: AbortSignal): (name: string) => Promise<ArrayBuffer> {
  return async (name) => {
    const response = await fetch(siblingUrl(framesUrl, name), { signal });
    if (!response.ok) throw new Error(`The track's ${name} did not load (${response.status})`);
    return response.arrayBuffer();
  };
}

/**
 * A track frame's picture, depth and mask fetched (from the folder ``frames.json`` is in) and made into a sheet: the
 * live view's own decoder (``decodeDepth``, ``sheetOf``), placed in the scan's world (``scanPlacement``), with the mask
 * putting the triangles that touch a mover last. Rejects when a file is missing or is not the size ``frames.json`` says.
 */
export async function loadSheet(framesUrl: string, frame: TrackFrame, signal: AbortSignal): Promise<TrackSheet> {
  const file = fetcher(framesUrl, signal);
  const [picture, depth, mask] = await Promise.all([file(frame.image.file), file(frame.depth.file), file(frame.mask.file)]);
  const bitmap = await createImageBitmap(new Blob([picture], { type: 'image/jpeg' }));
  try {
    const sheet = sheetOf(frame, decodeDepth(depth, frame.depth.w, frame.depth.h), { place: scanPlacement, mask: new Uint8Array(mask) });
    return { key: frame.key, sheet, bitmap };
  } catch (error) {
    bitmap.close();
    throw error;
  }
}

/**
 * What a track frame's present splats are made of (``presentSplats``): its picture at the depth's size (``boxResample``: each sample the mean
 * of the pixels it covers), its depth, its mask and, where ``frames.json`` lists them, its object ids. Rejects when a file is missing or is
 * not the size ``frames.json`` says.
 */
export async function loadPresent(framesUrl: string, frame: TrackFrame, signal: AbortSignal): Promise<PresentInputs> {
  const file = fetcher(framesUrl, signal);
  const ids = idsOf(frame);
  const [picture, depth, mask, objects] = await Promise.all([
    file(frame.image.file), file(frame.depth.file), file(frame.mask.file), ids ? file(ids.file) : Promise.resolve(null),
  ]);
  const { w, h } = frame.depth;
  for (const [name, raw] of [['mask', mask], ['ids', objects]] as const) {
    if (raw && raw.byteLength !== w * h) throw new RangeError(`The track's ${name} of ${frame.key} is ${raw.byteLength} bytes, not ${w * h}`);
  }
  const bitmap = await createImageBitmap(new Blob([picture], { type: 'image/jpeg' }));
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('No 2D canvas to read the picture with');
    context.drawImage(bitmap, 0, 0);
    const rgba = boxResample(context.getImageData(0, 0, bitmap.width, bitmap.height).data, bitmap.width, bitmap.height, w, h);
    return { rgba, depth: decodeDepth(depth, w, h), mask: new Uint8Array(mask), ids: objects ? new Uint8Array(objects) : null };
  } finally {
    bitmap.close();
  }
}

/** How many times a frame is tried before it is given up: a file that failed once (a dropped connection, a server busy writing it) is asked
 *  again, and one that is not what it should be costs three fetches, not one at every frame of the video. */
export const LOAD_TRIES = 3;

/** How long after a failed try the next one may start, milliseconds, times the tries so far: half a second, then a second, so a server that
 *  is restarting has a moment. */
export const RETRY_AFTER_MS = 500;

/**
 * The frames of one track that are loaded, as ``load`` makes them: ``request`` the frames wanted now, in the order of need, and what is
 * ready is ``get``. At most ``LOADS_AT_ONCE`` are being fetched; a request that no longer wants a frame still being fetched ends it.
 * Loaded frames are kept in a ``SheetCache`` (``MAX_SHEETS``), ``release``d as they leave (a bitmap closed, a GPU buffer freed). ``onReady``
 * is called when a frame lands. A frame that fails is tried again while it is wanted, up to ``LOAD_TRIES`` times; then it is not asked for
 * again by this object, and ``onFail`` is told of it.
 */
export class TrackFrames<V> {
  private readonly cache: SheetCache<V>;
  private readonly loading = new Map<string, AbortController>();
  /** Failed tries of a frame, and when the next one may start (``performance.now()``). */
  private readonly failed = new Map<string, { tries: number; after: number }>();
  private retry = 0;
  private wanted: readonly TrackFrame[] = [];
  private ended = false;

  constructor(
    private readonly framesUrl: string,
    private readonly load: (framesUrl: string, frame: TrackFrame, signal: AbortSignal) => Promise<V>,
    private readonly release: (value: V) => void,
    private readonly onReady: (key: string) => void,
    private readonly onLeave: (key: string) => void = () => undefined,
    private readonly onFail: (key: string, error: unknown) => void = () => undefined,
    capacity: number = MAX_SHEETS,
  ) {
    this.cache = new SheetCache<V>(capacity, (key, value) => {
      this.release(value);
      this.onLeave(key);
    });
  }

  /** The loaded frame ``key``, if it is, counted as used. */
  get(key: string): V | undefined {
    return this.cache.get(key);
  }

  /** The loaded frame ``key``, if it is, without counting it as used. */
  peek(key: string): V | undefined {
    return this.cache.peek(key);
  }

  /** Whether frame ``key`` failed ``LOAD_TRIES`` times and is not asked for again. */
  gaveUp(key: string): boolean {
    return (this.failed.get(key)?.tries ?? 0) >= LOAD_TRIES;
  }

  get loaded(): number {
    return this.cache.size;
  }

  /** What is wanted now, most needed first: frames not wanted that are being fetched are stopped, the rest are started as room allows. */
  request(wanted: readonly TrackFrame[]): void {
    if (this.ended) return;
    this.wanted = wanted;
    const keys = new Set(wanted.map((frame) => frame.key));
    for (const [key, stop] of this.loading) if (!keys.has(key)) stop.abort();
    this.pump();
  }

  private pump(): void {
    const now = performance.now();
    for (const frame of this.wanted) {
      if (this.loading.size >= LOADS_AT_ONCE) return;
      const failed = this.failed.get(frame.key);
      if (this.cache.has(frame.key) || this.loading.has(frame.key) || (failed && (failed.tries >= LOAD_TRIES || now < failed.after))) continue;
      this.start(frame);
    }
  }

  private start(frame: TrackFrame): void {
    const stop = new AbortController();
    this.loading.set(frame.key, stop);
    this.load(this.framesUrl, frame, stop.signal).then(
      (made) => {
        this.loading.delete(frame.key);
        if (this.ended || stop.signal.aborted) this.release(made);
        else {
          this.cache.set(frame.key, made);
          this.onReady(frame.key);
        }
        this.pump();
      },
      (error: unknown) => {
        this.loading.delete(frame.key);
        if (!this.ended && !stop.signal.aborted) {
          const tries = (this.failed.get(frame.key)?.tries ?? 0) + 1;
          this.failed.set(frame.key, { tries, after: performance.now() + RETRY_AFTER_MS * tries });
          if (tries >= LOAD_TRIES) {
            console.warn(`The track's frame ${frame.key} did not load after ${tries} tries:`, error);
            this.onFail(frame.key, error);
          } else {
            window.clearTimeout(this.retry);
            this.retry = window.setTimeout(() => this.pump(), RETRY_AFTER_MS * tries);
          }
        }
        this.pump();
      },
    );
  }

  dispose(): void {
    this.ended = true;
    window.clearTimeout(this.retry);
    for (const stop of this.loading.values()) stop.abort();
    this.loading.clear();
    this.cache.clear();
  }
}
