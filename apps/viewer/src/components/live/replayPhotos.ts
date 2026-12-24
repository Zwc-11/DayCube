import { LinearFilter, LinearMipmapLinearFilter, NearestFilter, NoColorSpace, type PixelFormat, RedFormat, RGBAFormat, Texture, type WebGLRenderer } from 'three';
import type { PaintedPages, SceneReplay, TrackFrame } from '@daycube/api-client';
import { matteOf, tileOf } from '../../lib/replay';
import { siblingUrl } from '../../lib/trackPlayer';
import { TrackFrames } from '../../lib/trackSheets';

/** The photographs of a replay as the card takes them (``ReplayLayer.tsx``, and ``PaintedLayer.tsx`` for painted views): each its picture, its matte and its own two tiles of depth. */

/** Pages kept decoded. A page is about a minute's tenth of a track, and what a view draws is of the time and of a few others. A page of 2048 x 2016 is 16 MB. */
const PAGES = 6;

export interface Photo {
  picture: Texture;
  /** How much of each pixel is a piece's; null for a photograph with none. */
  matte: Texture | null;
  /** The still world's tile and, to its right, the pieces'. */
  tile: Texture;
  /** The card has it. */
  sent: boolean;
}

/** A picture as a texture of its bytes as they are: colours are not converted, and row 0 is the top. */
function plain(image: ImageBitmap, mipmaps: boolean, format: PixelFormat = RGBAFormat): Texture {
  const texture = new Texture(image);
  texture.format = format;
  texture.flipY = false;
  texture.colorSpace = NoColorSpace;
  texture.generateMipmaps = mipmaps;
  texture.magFilter = mipmaps ? LinearFilter : NearestFilter;
  texture.minFilter = mipmaps ? LinearMipmapLinearFilter : NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

const AS_IT_IS: ImageBitmapOptions = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

async function bitmapOf(url: string, signal?: AbortSignal): Promise<ImageBitmap> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${url} did not load (${response.status})`);
  return createImageBitmap(await response.blob(), AS_IT_IS);
}

interface Page {
  image: Promise<ImageBitmap>;
  /** Parts being cut out of it, and whether it is to go when they are. */
  cuts: number;
  gone: boolean;
}

/** The pages last used, each decoded once and off the page's thread. A photograph takes its own part of one: a quarter of a megabyte for the card, and not the page's sixteen. */
class Pages {
  private readonly kept = new Map<string, Page>();

  async cut(url: string, x: number, y: number, width: number, height: number): Promise<ImageBitmap> {
    const page = this.kept.get(url) ?? { image: bitmapOf(url), cuts: 0, gone: false };
    this.kept.delete(url);
    this.kept.set(url, page); // the last used is the last to go
    for (const old of [...this.kept.keys()].slice(0, -PAGES)) this.drop(old);
    page.cuts++;
    try {
      return await createImageBitmap(await page.image, x, y, width, height, AS_IT_IS);
    } catch (error) {
      if (this.kept.get(url) === page) this.kept.delete(url); // asked for again with the photograph's next try
      throw error;
    } finally {
      page.cuts--;
      this.free(page);
    }
  }

  private drop(url: string): void {
    const page = this.kept.get(url);
    this.kept.delete(url);
    if (page) this.free(Object.assign(page, { gone: true }));
  }

  private free(page: Page): void {
    if (page.gone && !page.cuts) void page.image.then((image) => image.close(), () => undefined);
  }

  dispose(): void {
    for (const url of [...this.kept.keys()]) this.drop(url);
  }
}

/** What of a replay's entry says where a photograph's tiles and matte are. */
export type Tiled = Pick<SceneReplay, 'width' | 'height' | 'columns' | 'rows' | 'pages'> & Pick<PaintedPages, 'mattes'>;

/** A replay's photographs, loaded as they are wanted (``TrackFrames``) and kept up to ``capacity``. */
export class ReplayPhotos {
  private readonly pages = new Pages();
  private readonly photos: TrackFrames<Photo>;
  private order = new Map<string, number>();

  /** ``base``: the URL of the frames' own list, beside which their pictures are. ``file``: the URL of one of the moment's files. */
  constructor(base: string, frames: readonly TrackFrame[], private index: Tiled, file: (name: string) => string, capacity: number, onChange: () => void) {
    this.list(frames, index);
    const cut = (k: number): Promise<ImageBitmap> => {
      const { page, x, y } = tileOf(this.index, k);
      return this.pages.cut(file(this.index.pages[page]), x, y, 2 * this.index.width, this.index.height);
    };
    this.photos = new TrackFrames<Photo>(
      base,
      async (base_, frame, signal) => {
        const k = this.order.get(frame.key)!;
        const { mattes } = this.index;
        const parts = await Promise.allSettled([bitmapOf(siblingUrl(base_, frame.image.file), signal), cut(k), mattes ? bitmapOf(file(matteOf({ mattes }, k)), signal) : null]);
        const failed = parts.find((part) => part.status === 'rejected');
        const [picture, tile, matte] = parts.map((part) => (part.status === 'fulfilled' ? part.value : null));
        if (failed) {
          for (const bitmap of [picture, tile, matte]) bitmap?.close();
          throw (failed as PromiseRejectedResult).reason;
        }
        return { picture: plain(picture!, true), tile: plain(tile!, false), matte: matte && plain(matte, true, RedFormat), sent: false };
      },
      ({ picture, tile, matte }) => {
        for (const texture of [picture, tile, matte]) {
          (texture?.image as ImageBitmap | undefined)?.close();
          texture?.dispose();
        }
      },
      onChange, undefined, onChange, capacity,
    );
  }

  /** The photographs there are from now on. One listed before under the same key is the same, and is kept if it is loaded. */
  list(frames: readonly TrackFrame[], index: Tiled): void {
    this.index = index;
    this.order = new Map(frames.map((frame, k) => [frame.key, k]));
  }

  request(frames: readonly TrackFrame[]): void {
    this.photos.request(frames);
  }

  /** The photograph ``key``, if it is loaded, counted as used. */
  get(key: string): Photo | undefined {
    return this.photos.get(key);
  }

  /** Whether ``key`` is loaded, or will not be: it was tried and failed. */
  settled(key: string): boolean {
    return !!this.photos.peek(key) || this.photos.gaveUp(key);
  }

  /** Gives the card one of the photographs ``keys`` that it does not have yet, so that a frame of the view waits for one and not for six; whether it has them all. */
  send(renderer: WebGLRenderer, keys: readonly string[]): boolean {
    const next = keys.map((key) => this.photos.peek(key)).filter((photo) => photo && !photo.sent);
    if (!next.length) return true;
    const { picture, tile, matte } = next[0]!;
    for (const texture of [picture, tile, matte]) if (texture) renderer.initTexture(texture);
    next[0]!.sent = true;
    return next.length === 1;
  }

  dispose(): void {
    this.photos.dispose();
    this.pages.dispose();
  }
}
