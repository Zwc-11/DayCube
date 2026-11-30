import type { TrackFrame } from '@daycube/api-client';
import { decodeDepth, scanPlacement, type Sheet, sheetOf } from './liveSheet';
import { LOADS_AT_ONCE, MAX_SHEETS, SheetCache, siblingUrl } from './trackPlayer';

/** A track frame ready to draw: its sheet (the triangles that did not move first, ``Sheet.still``) and its picture. */
export interface TrackSheet {
  key: string;
  sheet: Sheet;
  bitmap: ImageBitmap;
}

/**
 * A track frame's picture, depth and mask fetched (from the folder ``frames.json`` is in) and made into a sheet: the
 * live view's own decoder (``decodeDepth``, ``sheetOf``), placed in the scan's world (``scanPlacement``), with the mask
 * putting the triangles that touch a mover last. Rejects when a file is missing or is not the size ``frames.json`` says.
 */
export async function loadSheet(framesUrl: string, frame: TrackFrame, signal: AbortSignal): Promise<TrackSheet> {
  const file = async (name: string): Promise<ArrayBuffer> => {
    const response = await fetch(siblingUrl(framesUrl, name), { signal });
    if (!response.ok) throw new Error(`The track's ${name} did not load (${response.status})`);
    return response.arrayBuffer();
  };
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
 * The frames of one track that are decoded: ``request`` the frames wanted now, in the order of need, and what is ready is
 * ``get``. At most ``LOADS_AT_ONCE`` are being fetched; a request that no longer wants a frame still being fetched
 * ends it. Decoded frames are kept in a ``SheetCache`` (``MAX_SHEETS``), their bitmaps closed as they leave. ``onReady``
 * is called when a frame lands. A frame that could not be had is not asked for again by this object.
 */
export class TrackSheets {
  private readonly cache: SheetCache<TrackSheet>;
  private readonly loading = new Map<string, AbortController>();
  private readonly failed = new Set<string>();
  private wanted: readonly TrackFrame[] = [];
  private ended = false;

  constructor(
    private readonly framesUrl: string,
    private readonly onReady: (key: string) => void,
    private readonly onLeave: (key: string) => void = () => undefined,
    capacity: number = MAX_SHEETS,
    private readonly load: typeof loadSheet = loadSheet,
  ) {
    this.cache = new SheetCache<TrackSheet>(capacity, (key, sheet) => {
      sheet.bitmap.close();
      this.onLeave(key);
    });
  }

  /** The decoded frame ``key``, if it is, counted as used. */
  get(key: string): TrackSheet | undefined {
    return this.cache.get(key);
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
    for (const frame of this.wanted) {
      if (this.loading.size >= LOADS_AT_ONCE) return;
      if (this.cache.has(frame.key) || this.loading.has(frame.key) || this.failed.has(frame.key)) continue;
      this.start(frame);
    }
  }

  private start(frame: TrackFrame): void {
    const stop = new AbortController();
    this.loading.set(frame.key, stop);
    this.load(this.framesUrl, frame, stop.signal).then(
      (made) => {
        this.loading.delete(frame.key);
        if (this.ended || stop.signal.aborted) made.bitmap.close();
        else {
          this.cache.set(frame.key, made);
          this.onReady(frame.key);
        }
        this.pump();
      },
      (error: unknown) => {
        this.loading.delete(frame.key);
        if (!this.ended && !stop.signal.aborted) {
          this.failed.add(frame.key);
          console.warn(`The track's frame ${frame.key} did not load:`, error);
        }
        this.pump();
      },
    );
  }

  dispose(): void {
    this.ended = true;
    for (const stop of this.loading.values()) stop.abort();
    this.loading.clear();
    this.cache.clear();
  }
}
