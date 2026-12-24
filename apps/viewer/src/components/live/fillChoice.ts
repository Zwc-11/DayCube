import type { PerspectiveCamera, WebGLRenderer } from 'three';
import type { TrackFrame } from '@daycube/api-client';
import { type Shot, type View, fillersOf, shotOf } from '../../lib/fillers';
import type { Vec3 } from '../../lib/meshFrames';
import type { ReplayPlan } from '../../lib/replay';
import type { ReplayPhotos } from './replayPhotos';

/** The choice is made again once the eye has moved 15 cm or turned 5 degrees since it last was, as the mesh's frames are chosen (``lib/frameTexturing.ts``), or the time has gone half a second on. */
const MOVE_M = 0.15;
const COS_TURN = Math.cos((5 * Math.PI) / 180);
const FRAMES_ON = 5;
/** ... but not before the last choice is drawn, or a view that moves would never see one; nor later than this after it, ms, where a photograph is slow to come. */
const LATE_MS = 1000;

/** What ``camera`` sees, as the choice of photographs takes it. */
export function viewOf(camera: PerspectiveCamera): View {
  camera.updateMatrixWorld();
  const [m, p] = [camera.matrixWorld.elements, camera.projectionMatrix.elements];
  const axis = (k: number, sign = 1): Vec3 => [sign * m[4 * k], sign * m[4 * k + 1], sign * m[4 * k + 2]];
  return { right: axis(0), up: axis(1), forward: axis(2, -1), eye: axis(3), wide: 1 / p[0], high: 1 / p[5] };
}

/** Which of a list of photographs fill the view (``lib/fillers.ts``), and that a new choice is drawn only when all of it is on the card: until then the one before stays, so that no hole opens. */
export class FillChoice {
  private shots: Shot[] = [];
  private frames: readonly TrackFrame[] = [];
  private taken: readonly number[] = [];
  private order = new Map<string, number>();
  private view: View | null = null;
  private time = Number.NaN;
  private drawn: readonly TrackFrame[] = [];
  private next: readonly TrackFrame[] = [];
  private sent = true;
  private chosen = 0;

  constructor(frames: readonly TrackFrame[], private readonly photos: ReplayPhotos) {
    this.list(frames);
  }

  /** The photographs there are from now on: those before them in the list stay as they are. */
  list(frames: readonly TrackFrame[]): void {
    this.shots = [...this.shots, ...frames.slice(this.shots.length).map(shotOf)];
    this.frames = frames;
    this.taken = frames.map((frame) => frame.t);
    this.order = new Map(frames.map((frame, k) => [frame.key, k]));
    this.view = null; // look again
  }

  /** The photographs to draw for ``camera``, the most useful first, beside those that ``plan`` draws of the still world; null: views that a model painted, which have no time. */
  at(camera: PerspectiveCamera, plan: ReplayPlan | null): number[] {
    if (this.sent && this.next.every((frame) => this.photos.settled(frame.key))) this.drawn = this.next;
    const view = viewOf(camera);
    const covered = plan ? plan.sources.filter((s) => s.rank >= 0).map((s) => s.frame) : [];
    const time = covered.length ? Math.floor(plan!.nearest / FRAMES_ON) : -1;
    const now = performance.now();
    if ((this.settled || now - this.chosen > LATE_MS) && (!this.same(view) || time !== this.time)) {
      [this.view, this.time, this.chosen] = [view, time, now];
      this.next = fillersOf(this.shots, view, covered, this.places(this.next), plan ? { taken: this.taken, shown: covered.length ? this.taken[plan.nearest] : null } : undefined).map((k) => this.frames[k]);
      this.sent = false;
    }
    return this.places(this.drawn);
  }

  private places(some: readonly TrackFrame[]): number[] {
    return some.map((frame) => this.order.get(frame.key)!);
  }

  private same({ eye, forward, wide, high }: View): boolean {
    const was = this.view;
    return (
      !!was && was.wide === wide && was.high === high && Math.hypot(...eye.map((v, k) => v - was.eye[k])) < MOVE_M && forward.reduce((sum, v, k) => sum + v * was.forward[k], 0) > COS_TURN
    );
  }

  /** What is to be loaded, the new choice first. */
  wanted(): TrackFrame[] {
    return [...this.next, ...this.drawn];
  }

  get settled(): boolean {
    return this.drawn === this.next;
  }

  /** While the view draws: gives the card the next photograph of a new choice, one a frame. */
  send(renderer: WebGLRenderer): void {
    if (!this.sent && this.next.every((frame) => this.photos.settled(frame.key))) this.sent = this.photos.send(renderer, this.next.map((frame) => frame.key));
  }
}
