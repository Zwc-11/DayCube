import React, { useEffect, useRef } from 'react';
import { Group, Mesh, type Scene } from 'three';
import type { TrackIndex } from '@daycube/api-client';
import { historyLimitS, shownAt, wantedAt } from '../../lib/trackPlayer';
import { TrackSheets } from '../../lib/trackSheets';
import { disposeSheetParts, sheetParts, type SheetParts } from './sheetParts';

/**
 * A scan's track (``track/frames.json``) drawn in the scan's own world, in the Points view and in the Mesh view alike, at
 * the video's time: the frame at that time as a real-pixel sheet (``liveSheet``'s grid lift, silhouettes dropped by
 * ``EDGE``, every pixel, what moved too), and under it the frames of the history, each with only the pixels that did
 * not move (the first ``Sheet.still`` indices). What moved is drawn from the frame at the time alone, so no walker is smeared
 * along the walk; a frame shows once, at its own place. Nothing fades: a frame is in the history or it is not.
 *
 * The decoding is the live view's (``trackSheets.ts`` over ``liveSheet.ts``), and so is the sheet's mesh (``sheetParts``).
 * This component draws nothing in React: it puts a group in the scene of the view that holds it and keeps it, each
 * animation frame, as the clock says.
 */

/** What the view that holds the layer gives it: the scene to put the sheets in, and a way to say that something changed (the view
 *  draws only while something does). The Points view gives a scene of its own that it draws after the splats, over them: the memory
 *  layer's blurred walkers and its splats nearer than the live frame's depth would hide the live frame, which is the picture to see.
 *  The Mesh view does the same, for the same reason, with the memory mesh's surfaces. */
export interface TrackHost {
  scene: Scene;
  touch: (ms?: number) => void;
}

/** What a view is told of its moment's track. */
export interface TrackProp {
  /** The track's frames, as ``frames.json`` has them. */
  index: TrackIndex;
  /** ``frames.json``'s URL: its frames' files are beside it. */
  base: string;
  /** Live draws the track; Memory leaves it out. The view follows the track's camera in Live. */
  live: boolean;
  /** How many seconds of past are drawn with the frame at the time: from 0 to the track's own ``history_s``. */
  historyS: number;
  /** The video's time now, seconds (``videoClock.ts``). */
  clock: () => number;
}

/** What the end-to-end tests read (``window.__track``, development and test builds): the frame drawn as the one at the time (its
 *  key; null when none is), the time, and what is drawn of the track: frames, and points, the samples that triangles use. */
export interface TrackStatus {
  frame: string | null;
  t: number;
  drawnFrames: number;
  drawnPoints: number;
}

/** The depth-test offset of a sheet, in polygon-offset units (and factor): a sheet lies on the surfaces of the memory layer, which
 *  was fused from the same pictures, and at equal depth the two fight for each pixel. -1 is the smallest step toward the viewer: the
 *  newer picture wins the tie, and nothing moves in the scene. */
export const SHEET_OFFSET = -1;

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';

function publish(status: TrackStatus): void {
  if (publishes) (window as unknown as { __track?: TrackStatus }).__track = status;
}

interface Drawn {
  mesh: Mesh;
  parts: SheetParts;
}

/** The three.js side of the layer: a group of sheets in ``host``'s scene, one for each decoded frame that is on show. */
class TrackDrawing {
  readonly group = new Group();
  private readonly sheets: TrackSheets;
  private readonly drawn = new Map<string, Drawn>();
  private dirty = true;
  private lastT = Number.NaN;
  private shown = '';

  constructor(
    private readonly host: TrackHost,
    private readonly index: TrackIndex,
    base: string,
  ) {
    this.sheets = new TrackSheets(
      base,
      () => {
        this.dirty = true;
      },
      (key) => this.drop(key),
    );
    host.scene.add(this.group);
  }

  /** Something other than the time changed: look again at the next ``update``. */
  invalidate(): void {
    this.dirty = true;
  }

  update(t: number, live: boolean, historyS: number): void {
    if (!this.dirty && t === this.lastT) return;
    this.dirty = false;
    this.lastT = t;
    const { frames, fps, history_s } = this.index;
    if (!live) {
      this.sheets.request([]);
      this.show([], null, t);
      return;
    }
    const history = Math.min(historyS, historyLimitS(fps, history_s));
    this.sheets.request(wantedAt(frames, t, history));
    const { current, past } = shownAt(frames, t, history);
    // Only a frame that is decoded is on show: the layer has holes while a seek loads, and never an old frame in the place of the new.
    const ready = (frame: { key: string } | null): string | null => (frame && this.sheets.get(frame.key) ? frame.key : null);
    this.show(past.map(ready).filter((key): key is string => key !== null), ready(current), t);
  }

  /** Puts on show the sheets of ``past`` (their still triangles) and of ``current`` (all of them), by key. */
  private show(past: string[], current: string | null, t: number): void {
    const roles = new Map<string, 'current' | 'past'>(past.map((key) => [key, 'past']));
    if (current) roles.set(current, 'current');
    let points = 0;
    for (const [key, role] of roles) {
      const made = this.sheets.get(key);
      if (!made) continue;
      let entry = this.drawn.get(key);
      if (!entry) {
        const parts = sheetParts(made.sheet, made.bitmap, { polygonOffset: true, polygonOffsetFactor: SHEET_OFFSET, polygonOffsetUnits: SHEET_OFFSET });
        const mesh = new Mesh(parts.geometry, parts.material);
        mesh.matrixAutoUpdate = false;
        mesh.matrix.copy(parts.matrix);
        mesh.matrixWorld.copy(parts.matrix);
        mesh.matrixWorldNeedsUpdate = true;
        this.group.add(mesh);
        entry = { mesh, parts };
        this.drawn.set(key, entry);
      }
      entry.mesh.visible = true;
      entry.parts.geometry.setDrawRange(0, role === 'current' ? made.sheet.indices.length : made.sheet.still);
      points += role === 'current' ? made.sheet.points : made.sheet.stillPoints;
    }
    for (const [key, entry] of this.drawn) if (!roles.has(key)) entry.mesh.visible = false;
    const now = [...roles].map(([key, role]) => `${role}:${key}`).join(',');
    if (now !== this.shown) {
      this.shown = now;
      this.host.touch();
    }
    publish({ frame: current, t, drawnFrames: roles.size, drawnPoints: points });
  }

  /** A decoded frame left the cache: its sheet goes with it. */
  private drop(key: string): void {
    const entry = this.drawn.get(key);
    if (!entry) return;
    this.drawn.delete(key);
    this.group.remove(entry.mesh);
    disposeSheetParts(entry.parts);
  }

  dispose(): void {
    this.sheets.dispose();
    for (const key of [...this.drawn.keys()]) this.drop(key);
    this.group.removeFromParent();
    this.host.touch();
    publish({ frame: null, t: this.lastT, drawnFrames: 0, drawnPoints: 0 });
  }
}

interface TrackLayerProps extends TrackProp {
  /** The view's scene and its way to draw; null until the view has made them. */
  host: TrackHost | null;
}

export const TrackLayer: React.FC<TrackLayerProps> = ({ host, index, base, live, historyS, clock }) => {
  const now = useRef({ live, historyS, clock });
  now.current = { live, historyS, clock };
  const drawing = useRef<TrackDrawing | null>(null);

  useEffect(() => {
    if (!host) return;
    const made = new TrackDrawing(host, index, base);
    drawing.current = made;
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      const { live, historyS, clock } = now.current;
      made.update(clock(), live, historyS);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      drawing.current = null;
      made.dispose();
    };
  }, [host, index, base]);

  useEffect(() => {
    drawing.current?.invalidate();
  }, [live, historyS]);

  return null;
};
