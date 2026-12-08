import React, { useEffect, useRef } from 'react';
import { Group } from 'three';
import { KEEP_CHARACTER_BIAS, MAX_CHARACTERS, type CharacterName, characterOf, vehicleModelFor } from '../../lib/characters';
import { type Part, STANDING, basisOf, figureParts, lengthOf, partsOf, poseOf } from '../../lib/figure';
import { type ObjectState, type ObjectTracks, type PreparedObject, statesAt } from '../../lib/objectTracks';
import type { Caster } from '../../lib/shadowFit';
import { ModelLibrary, Person, Vehicle } from './characterMeshes';
import { FigureSet, SHADOW_PAD, SHADOW_PERSON_PER_HEIGHT } from './figureMeshes';
import { ShadowRig } from './shadowRig';
import type { TrackHost } from './TrackLayer';

/**
 * The things found in a scan's video (``track/objects.json``) drawn in the scan's world as 3D models at the video's time: a person is a character
 * (``characterMeshes.ts``) that walks when the track says it walks, a car, bus or bicycle a model of its kind in its measured size and colour. Where a
 * model is not to be had, or is not worth its cost (the people past the nearest ``MAX_CHARACTERS``), the thing is a figure (``figure.ts``): a person of
 * capsules, a car a box on wheels, anything else a box. They are stand-ins that mark where a thing was, not reconstructions of it (the badge says so).
 * A sun with a shadow map lights them all (``shadowRig.ts``); the shadows fall on the surfaces that registered with ``TrackHost.receivers``.
 *
 * Drawn in the overlay pass that the track's sheets are drawn in (``TrackHost.scene``), after the memory layer, with depth testing among
 * themselves and against the live sheet: a figure stands in front of what is behind it in the current frame, and the sheet hides what is
 * behind it. In Live only. The camera holder (``ego``) is drawn like any person, in the place of the phone's marker (``TrackHost.onEgo``).
 * Like the track's layer this draws nothing in React: it keeps a set of instanced shapes (``FigureSet``) as the clock says.
 */

export interface ObjectLayerProps {
  /** The view's overlay scene, camera and way to draw; null until the view has made them. */
  host: TrackHost | null;
  objects: ObjectTracks;
  /** Live draws the figures; Memory leaves them out. */
  live: boolean;
  /** The video's time now, seconds (``videoClock.ts``). */
  clock: () => number;
}

/** What the end-to-end tests read (``window.__objects``, development and test builds): how many objects the file has, how many are drawn now,
 *  whether the camera holder's is one of them, and the time. */
export interface ObjectStatus {
  count: number;
  drawn: number;
  ego: boolean;
  t: number;
  /** Of those drawn: people drawn as characters, vehicles drawn as models, and the rest, which are figures. */
  characters: number;
  models: number;
  figures: number;
  /** The files that did not load (the layer drew figures instead), and how many surfaces take the sun's shadow now. */
  failed: string[];
  receivers: number;
  /** The unit vector from the ground to the sun (the shadows fall the other way). */
  sun: [number, number, number];
}

/** What the end-to-end tests switch (``window.__objectSwitches``, development and test builds): shadows off, to compare a picture with and without them; the
 *  detailed models off, to see the figures. Read at each update. */
export interface ObjectSwitches {
  shadows: boolean;
  models: boolean;
  /** How many people are drawn as characters at most (``MAX_CHARACTERS`` until a test sets another, to measure the cost of each number). */
  characters: number;
}

/** A figure is not drawn when the camera is within this many metres of its axis (the vertical line over its foot, as high as it is tall): the lens
 *  would be inside a head or a car and see the inside of its shapes. A body's half-width (0.3 m for a stout one) and the camera's near plane
 *  (0.05 m), with a margin. It is what keeps the camera holder's own figure off the screen when the camera is where its eyes were. */
export const NEAR_CAMERA_M = 0.6;

/** The camera has moved if it is this many metres from where it was when the figures were last drawn: a millimetre, far under what changes which of them
 *  are near it (``NEAR_CAMERA_M``) and far over a float's rounding at a hundred metres. */
const CAMERA_MOVED_M = 1e-3;

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';

function publish(status: ObjectStatus): void {
  if (publishes) (window as unknown as { __objects?: ObjectStatus }).__objects = status;
}

const SWITCHES: ObjectSwitches = { shadows: true, models: true, characters: MAX_CHARACTERS };
if (publishes) (window as unknown as { __objectSwitches?: ObjectSwitches }).__objectSwitches = SWITCHES;

/** The size of a thing's shadow on the ground: a person's from its height, the rest from their width and length. */
function shadowOf(object: PreparedObject): [number, number] {
  if (object.kind === 'person') return [SHADOW_PERSON_PER_HEIGHT * object.height_m, SHADOW_PERSON_PER_HEIGHT * object.height_m];
  return [SHADOW_PAD * object.width_m, SHADOW_PAD * lengthOf(object.kind, object)];
}

/** Whether ``camera`` is within ``NEAR_CAMERA_M`` of the axis of a thing standing at ``foot``, ``height`` tall, on ground whose unit normal is ``up``. */
function nearAxis(camera: readonly number[], foot: readonly number[], up: readonly number[], height: number): boolean {
  const d = [camera[0] - foot[0], camera[1] - foot[1], camera[2] - foot[2]];
  const along = Math.min(height, Math.max(0, d[0] * up[0] + d[1] * up[1] + d[2] * up[2]));
  return Math.hypot(d[0] - along * up[0], d[1] - along * up[1], d[2] - along * up[2]) < NEAR_CAMERA_M;
}

/** The sphere that holds a figure, for the shadow's box: from its foot, half its height up, and as far across as it is tall (a car's length, a person's height). */
function sphereOf(object: PreparedObject, state: ObjectState, up: readonly number[]): Caster {
  const height = object.kind === 'person' ? object.height_m : Math.max(object.height_m, lengthOf(object.kind, object) / 2);
  const half = (object.kind === 'person' ? object.height_m * 0.6 : Math.hypot(object.width_m, object.height_m, lengthOf(object.kind, object)) / 2) || 1;
  return { centre: [state.foot[0] + up[0] * height * 0.5, state.foot[1] + up[1] * height * 0.5, state.foot[2] + up[2] * height * 0.5], radius: half };
}

/** The three.js side of the layer: the models, a set of instanced figures for what has none, and the sun, all in ``host``'s scene, refilled as the time or the camera changes. */
class ObjectDrawing {
  private readonly set: FigureSet;
  private readonly rig: ShadowRig;
  private readonly library: ModelLibrary;
  private readonly models = new Group();
  private readonly people = new Map<number, Person>();
  private readonly vehicles = new Map<number, Vehicle>();
  private readonly spare: Record<CharacterName, Person[]> = { male: [], female: [] };
  private cloner: ((object: import('three').Object3D) => import('three').Object3D) | null = null;
  private dirty = true;
  private lastT = Number.NaN;
  private lastLive: boolean | null = null;
  private readonly lastCamera: [number, number, number] = [Number.NaN, 0, 0];
  private egoDrawn = false;
  private lastModels = true;
  private lastLimit = MAX_CHARACTERS;
  /** The parts of a thing that does not walk or does not move its limbs, by object: made once. A walking person's are made at each time. */
  private readonly still = new Map<number, Part[]>();

  constructor(
    private readonly host: TrackHost,
    private readonly tracks: ObjectTracks,
  ) {
    this.rig = new ShadowRig(tracks.up, tracks.basis.e1);
    this.set = new FigureSet(tracks.peakAlive, tracks.up, true);
    this.library = new ModelLibrary(import.meta.env.BASE_URL, () => {
      this.dirty = true;
      host.touch();
    });
    host.scene.add(this.set.group, this.models, this.rig.group);
    host.receivers?.attach(this.rig, host.scene);
    void this.library.cloner().then((clone) => {
      this.cloner = clone;
      this.dirty = true;
      host.touch();
    });
  }

  /** Something other than the time changed: look again at the next ``update``. */
  invalidate(): void {
    this.dirty = true;
  }

  private partsFor(state: ObjectState): Part[] {
    const { object } = state;
    const pose = object.kind === 'person' ? poseOf(state.phase, state.speed) : STANDING;
    if (pose !== STANDING) return figureParts(object.height_m, pose);
    let parts = this.still.get(object.id);
    if (!parts) {
      parts = partsOf(object.kind, object);
      this.still.set(object.id, parts);
    }
    return parts;
  }

  private acquire(id: number, name: CharacterName): Person | null {
    const have = this.people.get(id);
    if (have) return have;
    const template = this.library.character(name);
    if (!template || !this.cloner) return null;
    const person = this.spare[name].pop() ?? new Person(name, template, this.cloner);
    this.people.set(id, person);
    this.models.add(person.group);
    return person;
  }

  /** The people to draw as characters: the nearest ``MAX_CHARACTERS`` of those ``wanted``, the ones that already are one counting as nearer by ``KEEP_CHARACTER_BIAS``. */
  private chosen(wanted: ObjectState[], from: readonly number[]): Set<number> {
    const ranked = wanted
      .map((state) => {
        const d = Math.hypot(state.foot[0] - from[0], state.foot[1] - from[1], state.foot[2] - from[2]);
        return { id: state.object.id, d: this.people.has(state.object.id) ? d * KEEP_CHARACTER_BIAS : d };
      })
      .sort((a, b) => a.d - b.d);
    return new Set(ranked.slice(0, SWITCHES.characters).map((r) => r.id));
  }

  update(t: number, live: boolean): void {
    const { camera } = this.host;
    if (camera) this.set.aim(camera);
    const [x, y, z] = camera ? [camera.position.x, camera.position.y, camera.position.z] : [0, 0, 0];
    const moved = camera !== undefined && Math.hypot(x - this.lastCamera[0], y - this.lastCamera[1], z - this.lastCamera[2]) > CAMERA_MOVED_M;
    const switched = this.rig.enabled !== SWITCHES.shadows || this.lastModels !== SWITCHES.models || this.lastLimit !== SWITCHES.characters;
    this.lastLimit = SWITCHES.characters;
    this.rig.enabled = SWITCHES.shadows;
    this.lastModels = SWITCHES.models;
    if (!this.dirty && !moved && t === this.lastT && live === this.lastLive && !switched) return;
    [this.dirty, this.lastT, this.lastLive] = [false, t, live];
    [this.lastCamera[0], this.lastCamera[1], this.lastCamera[2]] = [x, y, z];

    this.set.begin();
    const casters: Caster[] = [];
    const usedPeople = new Set<number>();
    const usedVehicles = new Set<number>();
    let [drawn, characters, models] = [0, 0, 0];
    let ego = false;
    if (live) {
      const visible = statesAt(this.tracks, t).filter((state) => !(camera && nearAxis([x, y, z], state.foot, this.tracks.up, state.object.height_m)));
      const people = SWITCHES.models ? this.chosen(visible.filter((state) => state.object.kind === 'person'), [x, y, z]) : new Set<number>();
      for (const state of visible) {
        const { object } = state;
        const basis = basisOf(this.tracks.up, state.heading);
        const upper = object.colours?.upper ?? null;
        const lower = object.colours?.lower ?? null;
        let model: Person | Vehicle | null = null;
        if (SWITCHES.models && object.kind === 'person' && people.has(object.id)) {
          const person = this.acquire(object.id, characterOf(object.id));
          if (person) {
            person.show(basis, state.foot, object.height_m, upper, lower, t, state.speed, state.walked);
            usedPeople.add(object.id);
            characters++;
            model = person;
          }
        } else if (SWITCHES.models && object.kind !== 'person') {
          const name = vehicleModelFor(object.kind, object.height_m);
          const template = name ? this.library.vehicle(name) : null;
          if (name && template) {
            let vehicle = this.vehicles.get(object.id);
            if (!vehicle) {
              vehicle = new Vehicle(name, template);
              this.vehicles.set(object.id, vehicle);
              this.models.add(vehicle.group);
            }
            vehicle.show(basis, state.foot, object.width_m, object.height_m, lengthOf(object.kind, object), upper);
            usedVehicles.add(object.id);
            models++;
            model = vehicle;
          }
        }
        if (model) {
          model.setGhost(!state.seen);
          casters.push(model.sphere);
        } else {
          this.set.add(this.partsFor(state), basis, state.foot, { upper, lower }, !state.seen, shadowOf(object));
          casters.push(sphereOf(object, state, this.tracks.up));
        }
        drawn++;
        if (object.ego) ego = true;
      }
    }
    for (const [id, person] of this.people) {
      if (usedPeople.has(id)) continue;
      person.group.visible = false;
      person.group.removeFromParent();
      this.people.delete(id);
      this.spare[person.character].push(person);
    }
    for (const [id, vehicle] of this.vehicles) {
      if (usedVehicles.has(id)) continue;
      vehicle.dispose();
      this.vehicles.delete(id);
    }
    this.set.end();
    // With receivers for the sun's shadow the figures' own ground discs would be a second shadow.
    this.set.setDiscs(this.host.receivers === undefined || this.host.receivers.count === 0 || !SWITCHES.shadows);
    this.rig.fit(casters);
    this.host.receivers?.sync();
    if (ego !== this.egoDrawn) {
      this.egoDrawn = ego;
      this.host.onEgo?.(ego);
    }
    this.host.touch();
    publish({
      count: this.tracks.objects.length,
      drawn,
      ego,
      t,
      characters,
      models,
      figures: drawn - characters - models,
      failed: [...this.library.failed],
      receivers: this.host.receivers?.count ?? 0,
      sun: this.rig.direction,
    });
  }

  dispose(): void {
    this.host.receivers?.detach();
    this.set.dispose();
    for (const person of [...this.people.values(), ...Object.values(this.spare).flat()]) person.dispose();
    for (const vehicle of this.vehicles.values()) vehicle.dispose();
    this.people.clear();
    this.vehicles.clear();
    this.models.removeFromParent();
    this.rig.dispose();
    this.library.dispose();
    if (this.egoDrawn) this.host.onEgo?.(false);
    this.host.touch();
    publish({ count: this.tracks.objects.length, drawn: 0, ego: false, t: this.lastT, characters: 0, models: 0, figures: 0, failed: [], receivers: 0, sun: this.rig.direction });
  }
}

export const ObjectLayer: React.FC<ObjectLayerProps> = ({ host, objects, live, clock }) => {
  const now = useRef({ live, clock });
  now.current = { live, clock };
  const drawing = useRef<ObjectDrawing | null>(null);

  useEffect(() => {
    if (!host) return;
    const made = new ObjectDrawing(host, objects);
    drawing.current = made;
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      made.update(now.current.clock(), now.current.live);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      drawing.current = null;
      made.dispose();
    };
  }, [host, objects]);

  useEffect(() => {
    drawing.current?.invalidate();
  }, [live]);

  return null;
};
