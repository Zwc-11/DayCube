import type { Page } from '@playwright/test';
import type { ObjectsFile, ObjectSample, TrackObject } from '@daycube/api-client';
import { DAY, MOMENT } from './scanScene';
import { EYE_M, FPS, FRAMES, PLANE_M, framesJson, timeOf } from './track';

// The things found in the track's video (docs/live.md "Things as objects"), for the specs of the figures that stand for them
// (components/live/ObjectLayer.tsx): in the world of fixtures/track.ts, whose camera walks along -z at 1 m/s, a metre over the floor, with a plane 2 m ahead
// of it and a patch of that plane marked as moved. A person walks in that patch's place (so the person's own pixels and the figure are the same thing
// seen two ways), the camera holder stands under the camera, and there are things on either side: two people (one the tracker only predicted) and a car.
// Nothing here is a person's.

const SCAN = `/api/vault/${DAY}/moments/${MOMENT}`;

/** The camera's eye height over a person's stature: ``EYE_TO_STATURE`` of the server's own, a stated ratio (about 0.94), so that the fixture's camera,
 *  EYE_M up, belongs to a person ``EYE_M / EYE_TO_STATURE`` tall. */
export const EYE_TO_STATURE = 0.936;
export const EGO_HEIGHT_M = EYE_M / EYE_TO_STATURE;

/** The upper colours (sRGB), each far from the track fixture's palette and from the phone's marker, so that what is on screen says what it is. */
export const WALKER_UPPER = [150, 90, 40] as const;
export const EGO_UPPER = [40, 110, 150] as const;
export const STILL_UPPER = [150, 150, 30] as const;
export const FRONT_UPPER = [170, 60, 100] as const;
export const HIDDEN_UPPER = [60, 150, 120] as const;
export const CAR_UPPER = [20, 120, 60] as const;
export const WALKER_LOWER = [40, 40, 110] as const;

/** Where the walker is at ``t``: in the mover patch's place, 2 m ahead of the camera at its height, so that its torso is where the patch is. */
export const walkerFoot = (t: number): [number, number, number] => [0, 0, -t - PLANE_M];
/** The camera holder: under the camera. */
export const egoFoot = (t: number): [number, number, number] => [0, 0, -t];
/** The two people standing either side, and the car (parked across the way). */
export const STILL_FOOT: [number, number, number] = [-1.5, 0, -4];
export const GHOST_FOOT: [number, number, number] = [1.5, 0, -4];
export const CAR_FOOT: [number, number, number] = [3, 0, -9];
/** Two more standing people, either side of the track's plane (which is at z = -t - 2 = -4 when t = 2): one 0.7 m in front of it, between it and the viewer, and
 *  one 0.6 m behind it, where the viewer's line of sight to it goes through the sheet. */
export const FRONT_FOOT: [number, number, number] = [-0.7, 0, -3.3];
export const HIDDEN_FOOT: [number, number, number] = [0.7, 0, -4.6];
/** The times (s) between which the people on the sides are there: frames 10 to 30. */
export const SIDES_FROM_S = 1;
export const SIDES_TO_S = 3;

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, k) => from + k);
const sample = (k: number, foot: [number, number, number], heading: [number, number, number], speed: number, seen = true): ObjectSample => ({
  t: timeOf(k), foot, heading, speed, seen, score: seen ? 0.9 : null,
});

/** ``objects.json`` for the fixture's track; ``crowd`` adds that many more people standing in rows behind the car (for a draw-cost test). */
export function objectsJson(crowd = 0): ObjectsFile {
  const person = (id: number, over: Partial<TrackObject>): TrackObject => ({
    id, kind: 'person', class: 'person', ego: false, height_m: 1.74, width_m: 0.52, length_m: null,
    colours: { upper: [...WALKER_UPPER], lower: [...WALKER_LOWER] }, samples: [], ...over,
  });
  const sides = range(SIDES_FROM_S * FPS, SIDES_TO_S * FPS);
  const objects: TrackObject[] = [
    person(0, { samples: range(0, FRAMES - 1).map((k) => sample(k, walkerFoot(timeOf(k)), [0, 0, -1], 1)) }),
    person(1, {
      ego: true, height_m: EGO_HEIGHT_M, colours: { upper: [...EGO_UPPER], lower: [...WALKER_LOWER] },
      samples: range(0, FRAMES - 1).map((k) => sample(k, egoFoot(timeOf(k)), [0, 0, -1], 1)),
    }),
    person(2, { height_m: 1.7, colours: { upper: [...STILL_UPPER], lower: [...WALKER_LOWER] }, samples: sides.map((k) => sample(k, STILL_FOOT, [1, 0, 0], 0)) }),
    person(3, { height_m: 1.7, colours: { upper: [...STILL_UPPER], lower: [...WALKER_LOWER] }, samples: sides.map((k) => sample(k, GHOST_FOOT, [0, 0, -1], 0, false)) }), // facing away from the viewer: no arm of its own in front of its torso
    person(5, { colours: { upper: [...FRONT_UPPER], lower: [...WALKER_LOWER] }, samples: sides.map((k) => sample(k, FRONT_FOOT, [0, 0, -1], 0)) }),
    person(6, { colours: { upper: [...HIDDEN_UPPER], lower: [...WALKER_LOWER] }, samples: sides.map((k) => sample(k, HIDDEN_FOOT, [0, 0, -1], 0)) }),
    {
      id: 4, kind: 'car', class: 'car', ego: false, height_m: 1.5, width_m: 1.8, length_m: 4.5, colours: { upper: [...CAR_UPPER], lower: null },
      samples: range(0, FRAMES - 1).map((k) => sample(k, CAR_FOOT, [1, 0, 0], 0)),
    },
  ];
  for (let n = 0; n < crowd; n++) {
    objects.push(person(10 + n, { samples: range(0, FRAMES - 1).map((k) => sample(k, [-8 + (n % 10) * 1.6, 0, -12 - Math.floor(n / 10) * 1.6], [0, 0, -1], n % 2 ? 1.2 : 0)) }));
  }
  return { version: 1, stage: 'objects', fps: FPS, up: [0, 1, 0], ground: { point: [0, 0, 0], normal: [0, 1, 0] }, objects };
}

/** What ``serveObjects`` answers now: ``frames.json`` names the file, and the file is ``file`` (null: it is not found). */
export interface ObjectsAnswers {
  /** ``frames.json``'s ``objects``: the file's name, or none (a track made before objects). */
  name: string | undefined;
  /** The file's answer: its JSON, or null for a 404. */
  file: unknown;
  /** The same track as ``serveTrack``'s: its camera's wobble and history. */
  wobble: number;
  historyS: number;
  asked: Map<string, number>;
}

/**
 * Over ``serveTrack``'s answers (call it after, the last route registered answers first): ``frames.json`` names an objects file, and the file is served.
 */
export async function serveObjects(page: Page, over: Partial<ObjectsAnswers> = {}): Promise<ObjectsAnswers> {
  const answers: ObjectsAnswers = { name: 'objects.json', file: objectsJson(), wobble: 0, historyS: 3, asked: new Map(), ...over };
  await page.route(new RegExp(`${SCAN}/track/frames\\.json$`), (route) =>
    route.fulfill({ json: { ...(framesJson(answers.wobble, answers.historyS) as object), ...(answers.name ? { objects: answers.name } : {}) } }),
  );
  await page.route(new RegExp(`${SCAN}/track/[^/?]+\\.json$`), (route) => {
    const name = /\/track\/([^/?]+)$/.exec(route.request().url())![1];
    if (name === 'frames.json') return route.fallback();
    answers.asked.set(name, (answers.asked.get(name) ?? 0) + 1);
    if (name === answers.name && answers.file !== null) return route.fulfill({ json: answers.file });
    return route.fulfill({ status: 404, body: '' });
  });
  return answers;
}
