import React, { useEffect, useRef } from 'react';
import type { Scene } from 'three';
import type { TrackFrame, TrackIndex } from '@daycube/api-client';
import { aliveAt, heldFrame, offsetsAt, presentWanted } from '../../lib/lifetime';
import type { ObjectTracks } from '../../lib/objectTracks';
import { PresentBuilder } from '../../lib/presentBuilder';
import { historyLimitS } from '../../lib/trackPlayer';
import { TrackFrames } from '../../lib/trackSheets';
import { type PresentPart, type Spark, disposePresentPart, isObject, presentPart } from './presentParts';
import { publishPresent } from './presentStatus';
import type { TrackProp } from './TrackLayer';

/**
 * Live's present as splats (docs/live.md, "Present splats"): at the video's time the track frame alive then (``lifetime.ts``) is drawn as
 * surfels of its own pixels in the view's overlay pass, over the place and the ground's picture, as the sheets and the figures are; the
 * overlay has a Spark renderer of its own, which sorts the present's splats alone. A frame's surfels are made and packed in a worker
 * (``PresentBuilder``: ``presentSplats.ts``, ``presentPack.ts``); the page makes Spark's meshes of the arrays (``presentParts.ts``). A followed object's
 * pixels move with its velocity until the next frame takes over; with figures on, the movers' pixels are left out, as the sheets leave them.
 * With a history, the earlier frames of it are drawn too, their still pixels only, as the sheets do. While the frame alive is being built, the
 * one on show stays (``heldFrame``); a frame that cannot be built is skipped, and the view falls back to the sheets only when frames keep
 * failing (``FAILED_FRAMES_TO_SHEETS``).
 *
 * Built frames are kept in a cache of ``MAX_SHEETS`` (``TrackFrames``; a frame of the server's 256 x 192 depth is 49,152 splats, 16 bytes each
 * on the GPU, 0.8 MB, so the cache holds about 38 MB at most), and the second ahead of the time is built before it is needed (``presentWanted``).
 * This component draws nothing in React: it keeps the frames' meshes in the overlay as the clock says.
 */

/** What the view gives the layer: its overlay scene (drawn after the place and the ground, the depth cleared between), which holds a Spark
 *  renderer of its own, and a way to say that something changed. */
export interface PresentHost {
  scene: Scene;
  touch: (ms?: number) => void;
}

/** How many frames may fail to build, each after ``LOAD_TRIES`` tries, before the view draws the track as sheets: one bad file is skipped (the
 *  frame before it stays, within ``LATE_HOLD_S``); three mean that this browser cannot make splats of this track's frames. */
export const FAILED_FRAMES_TO_SHEETS = 3;

/** A metre to the millimetre, for telling whether an offset changed what is drawn. */
const mm = (v: number): number => Math.round(v * 1000);

class PresentDrawing {
  private readonly frames: TrackFrames<PresentPart>;
  private readonly inScene = new Set<PresentPart>();
  private dirty = true;
  private covered = false;
  private lastT = Number.NaN;
  private drawn = '';
  /** The frame on show as the current one at the last update, kept while the next is built. */
  private last: TrackFrame | null = null;
  private failures = 0;

  constructor(
    private readonly host: PresentHost,
    private readonly index: TrackIndex,
    base: string,
    spark: Spark,
    private readonly builder: PresentBuilder,
    onFail: (error: unknown) => void,
  ) {
    this.frames = new TrackFrames<PresentPart>(
      base,
      async (url, frame, signal) => presentPart(spark, frame, await builder.build(url, frame, signal)),
      (part) => {
        this.inScene.delete(part);
        disposePresentPart(part);
      },
      () => {
        this.dirty = true;
      },
      () => {
        this.dirty = true;
      },
      (_key, error) => {
        this.dirty = true;
        if (++this.failures >= FAILED_FRAMES_TO_SHEETS) onFail(error);
      },
    );
  }

  invalidate(): void {
    this.dirty = true;
  }

  update(t: number, live: boolean, warm: boolean, historyS: number, followed: ObjectTracks | null, figures: boolean, covered: boolean): void {
    if (!this.dirty && t === this.lastT && covered === this.covered) return;
    this.covered = covered;
    this.dirty = false;
    this.lastT = t;
    const { frames, fps, history_s } = this.index;
    const history = Math.min(historyS, historyLimitS(fps, history_s));
    const alive = live ? aliveAt(frames, t, fps, history) : [];
    this.frames.request(live || warm ? presentWanted(frames, t, fps, live ? history : 0) : []);
    // Only a frame that is built is on show; while the one alive is built, the one on show before stays, for as long as ``heldFrame`` allows.
    this.last = heldFrame(alive[alive.length - 1] ?? null, this.last, (key) => this.frames.peek(key) !== undefined, t, fps);
    const newest = this.last ? this.frames.get(this.last.key) ?? null : null;
    const past = alive.slice(0, -1).map((frame) => this.frames.get(frame.key)).filter((part): part is PresentPart => !!part && part !== newest);
    const current = covered ? null : newest; // built where the replay covers it too: its splats are there the moment the replay is not
    const shown = new Set([...past, ...(current ? [current] : [])]);
    for (const part of this.inScene) if (!shown.has(part)) part.group.removeFromParent();
    this.inScene.clear();

    let splats = 0;
    const offsets: Record<string, [number, number, number]> = {};
    const moved = current ? offsetsAt(followed, [...new Set(current.runs.map((run) => run.id).filter(isObject))], current.t, t, fps) : new Map();
    for (const part of shown) {
      if (part.group.parent !== this.host.scene) this.host.scene.add(part.group);
      this.inScene.add(part);
      for (const run of part.runs) {
        // The current frame whole, but for the movers while figures stand in for them; an earlier frame's still pixels alone.
        run.mesh.visible = part === current ? !(figures && run.mover) : !run.mover;
        const offset = part === current && isObject(run.id) ? moved.get(run.id) ?? [0, 0, 0] : [0, 0, 0];
        run.mesh.position.set(offset[0], offset[1], offset[2]);
        if (run.mesh.visible) splats += run.count;
        if (part === current && isObject(run.id)) offsets[String(run.id)] = offset as [number, number, number];
      }
    }

    const now = [...shown].map((part) => part.key).join(',') + `|${figures}|` + Object.entries(offsets).map(([id, o]) => `${id}:${o.map(mm)}`).join(',');
    if (now !== this.drawn) {
      this.drawn = now;
      this.host.touch();
    }
    publishPresent({ mode: 'splats', t, alive: [...shown].map((part) => part.key), splats, offsets, builder: this.builder.where });
  }

  dispose(): void {
    this.frames.dispose();
    this.builder.dispose();
    this.host.touch();
    publishPresent({ mode: 'splats', t: this.lastT, alive: [], splats: 0, offsets: {} });
  }
}

interface PresentLayerProps extends TrackProp {
  /** The view's overlay and its way to draw; null until the place is drawn. */
  host: PresentHost | null;
  /** The frames cannot be built as splats: the view draws the track as sheets instead (``TrackLayer``). Called once. */
  onFail: (error: unknown) => void;
}

export const PresentLayer: React.FC<PresentLayerProps> = ({ host, index, base, live, warm = false, historyS, clock, objects, followed, covers, onFail }) => {
  const figures = !!objects;
  const now = useRef({ live, warm, historyS, clock, followed: followed ?? null, figures, covers });
  now.current = { live, warm, historyS, clock, followed: followed ?? null, figures, covers };
  const failed = useRef(onFail);
  failed.current = onFail;
  const drawing = useRef<PresentDrawing | null>(null);

  useEffect(() => {
    if (!host) return;
    let ended = false;
    let frame = 0;
    let told = false;
    const fail = (error: unknown) => {
      if (told || ended) return;
      told = true;
      console.warn('The present is drawn as sheets: its splats could not be built.', error);
      failed.current(error);
    };
    import('@sparkjsdev/spark').then((spark) => {
      if (ended) return;
      const made = new PresentDrawing(host, index, base, spark, new PresentBuilder(), fail);
      drawing.current = made;
      const tick = () => {
        frame = requestAnimationFrame(tick);
        if (document.visibilityState !== 'visible') return;
        const n = now.current;
        made.update(n.clock(), n.live, n.warm, n.historyS, n.followed, n.figures, !!n.covers?.current);
      };
      frame = requestAnimationFrame(tick);
    }, fail);
    return () => {
      ended = true;
      cancelAnimationFrame(frame);
      drawing.current?.dispose();
      drawing.current = null;
    };
  }, [host, index, base]);

  useEffect(() => {
    drawing.current?.invalidate();
  }, [live, warm, historyS, figures, followed]);

  return null;
};
