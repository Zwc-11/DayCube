import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Footprints, Pause, Play } from 'lucide-react';
import type { BufferGeometry, Mesh, PerspectiveCamera } from 'three';
import type { TrackIndex } from '@daycube/api-client';
import { shotOf } from '../../lib/fillers';
import { type Reach, SAID_UNDER, UNSAID_OVER, paceOf, reachOf } from '../../lib/reach';
import { type Solid, solidOf } from '../../lib/solid';
import { trackHeadings, trackPoseAt } from '../../lib/trackPlayer';
import { createCameraPose } from '../../lib/cameraPose';
import { type Eye, type Walker, type Wish, eyeOver, forwardOf, stepped, turned, walkerAt } from '../../lib/walk';
import type { PaintedProp } from '../../lib/usePainted';
import { PaintedLayer } from './PaintedLayer';
import type { TrackHost } from './TrackLayer';
import { WalkStick } from './WalkStick';

/**
 * Walking in a scan (docs/scan-replay.md, "Walk"): the view's camera at a person's eye height, moved over the ground by W, A, S and D or the arrows (Shift: faster) or by a stick under the thumb, and
 * turned by the mouse, held by the page while it may be (pointer lock) and by a drag where it may not, or by one finger. The time is the video's and goes on; Space stops it and starts it.
 * Escape leaves. The mesh stops the walker, and off the path the picture gets worse, which slows them (``lib/reach.ts``) and is said.
 *
 * The keys are the walk's alone while it lasts: they are read before the page's own shortcuts, and never while a person types, holds Ctrl, Alt or Cmd, or has another dialog open over this one.
 */

/** The view's vertical field while walking, degrees: as wide as a phone's video held level (67 on seven of ten walks) and a little more. Chosen. */
export const WALK_FOV_DEG = 70;
/** How far the held mouse turns the look, radians a pixel: a turn round in 2500 pixels. Chosen. */
const TURN = (2 * Math.PI) / 2500;
/** After a held mouse is let go, the browser says that the window lost the focus within this time, ms, where that was why: a person who switched windows has not left the walk. */
const FOCUS_MS = 150;

const MOVES: Record<string, readonly [number, number]> = {
  KeyW: [1, 0], ArrowUp: [1, 0], KeyS: [-1, 0], ArrowDown: [-1, 0], KeyD: [0, 1], ArrowRight: [0, 1], KeyA: [0, -1], ArrowLeft: [0, -1],
};
const FAST = ['ShiftLeft', 'ShiftRight'];

/** Things that take the keys themselves: anything typed in, and of the arrows and the space bar also sliders, menus and players. */
const typed = (target: EventTarget | null): boolean =>
  target instanceof HTMLElement && (target.isContentEditable || target.matches('textarea, select, input:not([type=range]):not([type=checkbox]):not([type=radio]):not([type=button])'));
const usesArrows = (target: EventTarget | null): boolean => target instanceof HTMLElement && target.matches('input, video, audio, [role=slider], [role=tree], [role=listbox], [role=menu]');

/** What the end-to-end tests read (``window.__walk``, development and test builds). */
export interface WalkStatus extends Walker {
  y: number;
  /** How well the picture holds here, looking this way (``lib/reach.ts``). */
  reach: number;
  locked: boolean;
  /** Whether the walls are known: until then nothing blocks. */
  solid: boolean;
}
const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';
const publish = (status: WalkStatus | null): void => {
  if (publishes) (window as unknown as { __walk?: WalkStatus | null }).__walk = status;
};

/** What walking needs of the scan. */
export interface WalkProp {
  /** The mesh's file, for a view that does not draw it. */
  mesh: string;
  /** The ground's height (``mesh.ground``); null where the scan has none. */
  ground: number | null;
  /** The views that a model painted of the place; null while there are none. */
  painted: PaintedProp | null;
  paused: boolean;
  onPause: () => void;
  onLeave: () => void;
}

interface WalkLayerProps extends WalkProp {
  host: TrackHost | null;
  track: { index: TrackIndex; clock: () => number };
  /** What a model painted is switched on. */
  imagined: boolean;
  /** Told when some of it is drawn, and when none is. */
  onPainted: (drawn: boolean) => void;
}

/** The vertices of the mesh in ``url``, in the scan's metres. */
async function verticesOf(url: string): Promise<BufferGeometry[]> {
  const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
  const { scene } = await new GLTFLoader().loadAsync(url);
  scene.updateMatrixWorld(true);
  const found: BufferGeometry[] = [];
  scene.traverse((node) => (node as Mesh).isMesh && found.push((node as Mesh).geometry.applyMatrix4(node.matrixWorld)));
  return found;
}

export const WalkLayer: React.FC<WalkLayerProps> = ({ host, track, mesh, ground, painted, imagined, paused, onPainted, onPause, onLeave }) => {
  const now = useRef({ onLeave, onPause });
  now.current = { onLeave, onPause };
  const stick = useRef<readonly [number, number]>([0, 0]);
  const reach = useRef<Reach>(() => 1);
  const [off, setOff] = useState(false);
  const { index, clock } = track;

  // Where a model has painted, the picture holds as beside a photograph.
  const more = useMemo(() => (imagined && painted ? painted.frames.map(shotOf) : []), [imagined, painted]);
  useEffect(() => {
    const width = 2 * Math.atan(Math.tan((WALK_FOV_DEG * Math.PI) / 360) * ((host?.camera as PerspectiveCamera | undefined)?.aspect ?? 1));
    reach.current = reachOf([...index.frames.map(shotOf), ...more], width);
  }, [host, index, more]);

  useEffect(() => {
    const [camera, element] = [host?.camera as PerspectiveCamera | undefined, host?.element];
    if (!host || !camera || !element) return;
    const path = trackHeadings(index.frames).positions;
    const eye: Eye = eyeOver(path, ground);
    const start = trackPoseAt(index.frames, clock(), createCameraPose());
    let walker = walkerAt(start.position, start.forward);
    let solid: Solid | null = null;
    const held = new Set<string>();
    let alive = true;
    const { fov } = camera;
    if (host.controls) host.controls.enabled = false;
    camera.fov = WALK_FOV_DEG;
    camera.updateProjectionMatrix();
    camera.up.set(0, 1, 0);
    (host.surfaces ? Promise.resolve(host.surfaces()) : verticesOf(mesh)).then(
      (list) => {
        if (alive) solid = solidOf(list.map((geometry) => geometry.getAttribute('position').array), eye, path);
        if (!host.surfaces) for (const geometry of list) geometry.dispose();
      },
      (error: unknown) => console.warn('Walls do not stop the walk: the mesh did not load:', error),
    );

    // The keys, before the page's own shortcuts.
    const mine = (e: KeyboardEvent): boolean => {
      const dialogs = document.querySelectorAll('.dialog');
      const top = dialogs[dialogs.length - 1];
      return !typed(e.target) && (!top || top.contains(element));
    };
    const onKey = (e: KeyboardEvent): void => {
      if (!mine(e) || e.ctrlKey || e.altKey || e.metaKey) return;
      if (e.code === 'Escape') now.current.onLeave();
      else if (e.code === 'Space' && !usesArrows(e.target)) {
        if (!e.repeat) now.current.onPause();
      } else if (MOVES[e.code] && !(e.code.startsWith('Arrow') && usesArrows(e.target))) held.add(e.code);
      else {
        if (FAST.includes(e.code)) held.add(e.code);
        return;
      }
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    const onKeyUp = (e: KeyboardEvent): void => {
      held.delete(e.code);
      if (e.code === 'Space' && mine(e) && !usesArrows(e.target)) e.preventDefault(); // a button that has the focus is not pressed by it
    };
    const letGo = (): void => held.clear();
    let given = false; // the mouse was given back here, and not by the person's Escape
    const onFocus = (e: FocusEvent): void => {
      if (!typed(e.target)) return;
      letGo();
      given = locked();
      if (given) document.exitPointerLock();
    };

    // The look: the held mouse turns it, and a drag holds the place under the finger.
    let drag: { id: number; x: number; y: number } | null = null;
    const locked = (): boolean => document.pointerLockElement === element;
    const hold = (): void => {
      try {
        void Promise.resolve(element.requestPointerLock?.()).catch(() => undefined); // refused (a sandboxed page, no mouse): a drag turns
      } catch {
        // the same, in a browser whose call answers nothing
      }
    };
    const onDown = (e: PointerEvent): void => {
      if (e.pointerType === 'mouse' && !locked()) hold();
      if (drag) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
      element.setPointerCapture?.(e.pointerId);
    };
    const onMove = (e: PointerEvent): void => {
      if (locked()) walker = turned(walker, -e.movementX * TURN, -e.movementY * TURN);
      else if (drag?.id === e.pointerId) {
        const each = (camera.fov * Math.PI) / 180 / Math.max(1, element.clientHeight);
        walker = turned(walker, (e.clientX - drag.x) * each, (e.clientY - drag.y) * each);
        drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
      }
    };
    const onUp = (e: PointerEvent): void => {
      if (drag?.id === e.pointerId) drag = null;
    };
    let was = false;
    const onLock = (): void => {
      drag = null;
      // The browser keeps the Escape that lets the mouse go to itself: it means what it means here.
      if (was && !locked() && !given) window.setTimeout(() => alive && !locked() && document.hasFocus() && now.current.onLeave(), FOCUS_MS);
      [was, given] = [locked(), false];
    };

    const listen: [EventTarget, string, EventListener, boolean][] = [
      [window, 'keydown', onKey as EventListener, true], [window, 'keyup', onKeyUp as EventListener, true], [window, 'blur', letGo, false], [window, 'focusin', onFocus as EventListener, false],
      [element, 'pointerdown', onDown as EventListener, false], [element, 'pointermove', onMove as EventListener, false], [element, 'pointerup', onUp as EventListener, false],
      [element, 'pointercancel', onUp as EventListener, false], [document, 'pointerlockchange', onLock, false],
    ];
    for (const [target, name, handler, first] of listen) target.addEventListener(name, handler, first);
    if (window.matchMedia('(pointer: fine)').matches) hold(); // the press on Walk allows it

    const wish = (): Wish => {
      let [ahead, right] = stick.current;
      for (const [code, [a, r]] of Object.entries(MOVES)) if (held.has(code)) [ahead, right] = [ahead + a, right + r];
      const most = (v: number): number => Math.max(-1, Math.min(1, v)); // W and the arrow up together are one
      return { ahead: most(ahead), right: most(right), fast: FAST.some((code) => held.has(code)) };
    };
    let [frame, last, y, seen] = [0, performance.now(), camera.position.y, ''];
    let said = false;
    const tick = (at: number): void => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      walker = stepped(walker, wish(), (at - last) / 1000, { blocked: (x, z) => !!solid?.blocked(x, z), pace: paceOf(reach.current) });
      last = at;
      y = eye.at(walker.x, walker.z);
      const [forward, state] = [forwardOf(walker), [walker.x, y, walker.z, walker.yaw, walker.pitch].join()];
      const holds = reach.current([walker.x, walker.z], walker.yaw);
      publish({ ...walker, y, reach: holds, locked: locked(), solid: solid !== null });
      if (said !== (said ? holds < UNSAID_OVER : holds < SAID_UNDER)) setOff((said = !said));
      if (state === seen) return;
      seen = state;
      camera.position.set(walker.x, y, walker.z);
      camera.lookAt(walker.x + forward[0], y + forward[1], walker.z + forward[2]);
      host.touch();
    };
    frame = requestAnimationFrame(tick);
    return () => {
      alive = false;
      cancelAnimationFrame(frame);
      for (const [target, name, handler, first] of listen) target.removeEventListener(name, handler, first);
      if (locked()) document.exitPointerLock();
      camera.fov = fov;
      camera.updateProjectionMatrix();
      if (host.controls) host.controls.enabled = true;
      publish(null);
      host.touch();
    };
  }, [host, index, clock, mesh, ground]);

  // Over the picture alone: what is under it in the scan's dialog is not covered.
  const [high, setHigh] = useState(0);
  useEffect(() => {
    const element = host?.element;
    if (!element) return;
    const size = new ResizeObserver(() => setHigh(element.clientHeight));
    size.observe(element);
    return () => size.disconnect();
  }, [host]);

  return (
    <div className="walk" style={{ height: high }}>
      {imagined && painted && <PaintedLayer host={host} painted={painted} onShown={onPainted} />}
      {off && <p className="walk__note" role="status">Little was filmed here. The picture falls apart.</p>}
      <div className="walk__bar">
        <button type="button" className="btn btn--secondary btn--sm" onClick={onPause}>
          {paused ? <Play size={14} aria-hidden /> : <Pause size={14} aria-hidden />} {paused ? 'Play' : 'Pause'}
        </button>
        <button type="button" className="btn btn--secondary btn--sm" onClick={onLeave}>
          <Footprints size={14} aria-hidden /> Stop walking
        </button>
        <span className="walk__keys">W A S D to walk, Shift faster, mouse to look, Space pauses, Esc leaves</span>
      </div>
      <WalkStick value={stick} />
    </div>
  );
};
