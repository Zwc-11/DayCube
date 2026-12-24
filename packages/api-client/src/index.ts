import {
  askResultSchema, dataCenterSchema, dayNotesSchema, dayReviewSchema, gazeLearningSchema, dayResponseSchema, entitySchema,
  eventSchema, graphSchema, knowledgeGraphSchema, momentSchema, noteGraphSchema, noteSchema, searchResultSchema, skeletonSchema,
  trainingListSchema, trainingSeriesSchema, transcriptSchema,
  type AskResult, type DataCenter, type Day, type DayReview, type GazeLearning, type DayNotes, type DayResponse, type Entity,
  type Event, type KnowledgeGraph, type Note, type NoteGraph, type SearchResult, type TrainingListed, type TrainingSeries,
} from '@daycube/schemas';

/** A correction of what a window or page, or a whole app or site, is: `category` absent leaves it,
 *  `project: null` means none, `clear` goes back to the rules. */
export interface LabelCorrection {
  date: string; key: string; category?: string; project?: string | null; clear?: boolean;
}
import { consumeSse } from './sse.mjs';

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); this.name = 'ApiError'; }

  static async from(response: Response): Promise<ApiError> {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    return new ApiError(response.status, typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail));
  }
}

/** `capture`: the day has computer capture logs (a day with no places has only those);
 *  `records`: its searchable record count, once indexed. */
/** A span deleted from a day (``deletions.jsonl``): what went, per kind of record. */
export interface Deletion {
  t0: string;
  t1: string;
  at: string;
  date: string;
  reason: string | null;
  removed: Record<string, number>;
  /** The files that a program held open and that are still there, from the vault's root; absent where all went. Deleting the span again takes them. */
  left?: string[];
}

/** What was on screen through a day, page by page (``GET /day/{date}/seen``). */
export interface SeenItem {
  t: string;
  kind: 'read' | 'stay' | 'look' | 'copy' | 'click' | 'media' | 'search';
  text: string;
  value: number | null; // a read's share of the lines; seconds of a stay or look
}
export interface SeenPage {
  key: string;
  title: string;
  site: string;
  spans: [string, string][];
  seconds: number;
  items: SeenItem[];
}
/** A thing found in a scan or a video (docs/items.md): where it was, how big, when it was seen. */
export interface Item {
  id: string;
  label: string;
  labels: Record<string, number>;
  position: [number, number, number];
  size_m: number;
  spread_m: number;
  seen: number;
  first_s: number;
  last_s: number;
  depth: 'lidar' | 'estimate' | 'model';
  shot: number | null;
  crop: string;
}
export interface ItemSetListed {
  date: string;
  id: string;
  source: { kind: 'scan' | 'video'; file: string } | null;
  frame: 'world' | 'shot';
  items: number;
  frames: number;
  made: string;
}
/** A frame things were looked for in; a video has one a shot, with the shot's times and what was read in it. */
export interface ItemFrame { index: number; t: number; caption?: string; text?: string; shot?: number; t0?: number; t1?: number; items?: string[] }
export interface ItemSet { id: string; made: string; frame: 'world' | 'shot'; source: ItemSetListed['source']; frames?: ItemFrame[]; items: Item[] }
/** A stretch of a day that stayed with one thing (docs/recall.md), with how much of it is left now. */
export interface Episode {
  id: string;
  t: string;
  until: string;
  kind: 'desk' | 'talk' | 'place';
  title: string;
  category: string | null;
  project: string | null;
  minutes: number;
  signals: { attention: number; feeling: number; novelty: number; importance: number };
  /** What the records say happened in it: searches made, lines read most closely, text copied
   *  (absent on episodes written before this was kept). */
  highlights?: EpisodeHighlight[];
  strength: { stability_days: number; left: number; recalls: number };
}
export interface EpisodeHighlight { kind: 'search' | 'read' | 'copy'; text: string }
export type RecallOutcome = 'remembered' | 'partly' | 'forgot';
export interface RecallQuestion {
  id: string; episode: string; day: string; cue: string; answer: string; highlights: EpisodeHighlight[];
  kind: Episode['kind']; t: string; until: string; left: number;
}
export interface RecallCard {
  episode: string; day: string; title: string; kind: Episode['kind']; when: string; t: string; until: string; left: number;
}
/** Today's questions with the answers given so far, and the cue cards (``GET /recall/today``). */
export interface RecallToday {
  date: string;
  questions: RecallQuestion[];
  answers: Record<string, RecallOutcome>;
  cards: RecallCard[];
}
export interface RecallStatus {
  recalls: Record<RecallOutcome | 'opened', number>;
  graded: number;
  came_back: number | null;
  fit_from: number;
  fitted: boolean;
  weights: Record<string, number>;
}
/** What was recorded in the ten minutes before a feeling report (docs/feeling.md). */
export interface FeelingEvidence {
  keys_per_min: number;
  clicks_per_min: number;
  move_px_per_min: number;
  switches_per_min: number;
  doing: string;
  part: string;
}
export interface FeelingReport { id: string; t: string; energy: number; mood: number; note?: string; evidence: FeelingEvidence }
export interface FeelingModel {
  reports: number;
  enough: number;
  verdict: 'collecting' | 'kept' | 'dropped';
  targets: Record<string, { usual_error: number; model_error: number; kept: boolean }>;
}
/** A video's world (docs/world.md): islands of the user's footage, georeferenced. */
export interface WorldOrigin { lat: number; lon: number; ground_m: number }
export interface WorldIsland {
  id: string;
  splat: string;
  points: number;
  enu: number[][];
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  located_by: string;
  error_m: number | null;
  kind: 'seen' | 'imagined';
  shots?: unknown;
}
export interface World {
  id: string; date: string; title: string; source?: unknown; made?: string;
  origin: WorldOrigin; islands: WorldIsland[];
}
/** A row of ``GET /worlds``: a world made from a video, or a scan moment that has a world to show. */
export type WorldSummary = { date: string; id: string; title: string } & (
  | { kind: 'video'; islands: number; origin: WorldOrigin }
  | { kind: 'scan' }
);
export interface MapsConfig { google_tiles_key: string | null }

export interface Seen {
  date: string;
  pages: SeenPage[];
  totals: { seconds: number; pages: number; read: number };
}

export interface DaySummary {
  date: string; stats: Day['stats']; kinds?: string[]; capture?: boolean; records?: number | null;
}

/** A capture's camera path (``camera.json`` of a phone scan): ARKit positions and, when placed on
 *  the map, latitude, longitude and the compass heading the camera looked along. */
export interface MomentCamera {
  fit: { offset_s: number; rmse_m: number; rotation_deg: number } | null;
  points: { t: number; xyz: [number, number, number]; lat?: number; lon?: number; heading_deg?: number }[];
}

/** A trained splat's imagined part (``scene.splat.imagined``, docs/imagined.md "The imagined world in the Splat view"): the splats no
 *  real frame saw, in a file of their own beside the place's, written by a training that used painted views. Absent when it used none, or
 *  when none of its splats came out imagined. */
export interface SceneSplatImagined {
  /** ``splat/imagined.splat``, from the moment's folder: the place's own format. */
  file: string;
  /** Splats in ``file``. */
  splats: number;
  /** The painted share of the imagined clip its views came from, 0 to 1: the badge's number. */
  share: number;
  /** The painted views the training used. */
  views: number;
  /** The painter that made them: its sampler (``rcm``, ``unipc``; null from a painter that did not say) and steps. */
  painter: { sampler: string | null; steps: number };
}

/** A scan's splats (``scene.splat``): the point preview (the LiDAR's, or a depth model's when
 *  ``depth_by`` is ``'model'``: a plain video's scan), then the trained splat when it is done. */
export interface SceneSplat {
  status: 'lidar' | 'training' | 'trained' | 'failed';
  /** Absent for a LiDAR scan; ``'model'`` when the depth is a model's estimate, not a measurement. */
  depth_by?: 'model';
  lidar: string;
  trained?: string;
  cameras: string;
  points: number;
  splats?: number;
  /** The trained splat's held-out picture quality (dB) and the seconds the training took, as the job wrote them. */
  psnr_db?: number;
  seconds?: number;
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  training?: {
    trainer: string; steps: number; minutes: number; psnr_db: number | null; ssim: number | null;
    /** Whether the movers were left out of what was learned (their masks), and the mean share of the training pictures' pixels that were;
     *  absent from a splat trained before masks. */
    masked?: boolean;
    masked_share?: number;
    /** The painted views it trained on, 0 without; absent from a splat trained before they were kept. */
    imagined_views?: number;
    /** The track's frames it trained on beside the keyframes, 0 without; whether there was a track; and, where they were trained on, the seconds
     *  around a held-out picture that have none. All absent from a splat trained before them. */
    track_frames?: number;
    track_tried?: boolean;
    heldout_gap_s?: number | null;
    /** The median seconds from a held-out picture to the nearest trained one: the nearer, the easier the held-out score. */
    heldout_nearest_s?: number | null;
    /** The held-out score (dB) without the pixels of people, who are not in the splat; null where they could not be told. */
    psnr_people_free_db?: number | null;
  };
  /** The trained splat's imagined part; absent without one. */
  imagined?: SceneSplatImagined;
  error?: string;
}

/** The video frames a mesh is coloured from (``mesh.frames``): ``index`` is ``mesh/frames/index.json``,
 *  which lists each picture with its camera, and the pictures sit beside it. */
export interface SceneMeshFrames {
  index: string;
  count: number;
  /** The pictures' width and height in pixels. */
  size: [number, number];
  bytes: number;
}

/** The level ground plane a depth model's mesh was given where its frames saw ground that the fusion could not
 *  confirm (``mesh.ground``): a prior, not a measurement. */
export interface SceneMeshGround {
  /** The plane's height in the scene's metres, y up. */
  height: number;
  /** Square cells in the plane, two triangles each. */
  cells: number;
  area_m2: number;
  /** The ground as the cameras' own pixels, laid on the plane (``splat/groundtex.py``); absent where none was made. */
  texture?: SceneMeshGroundTexture | null;
}

/** The ground texture of a scan: ``colour`` (a JPEG) and ``alpha`` (a PNG, 255 where a frame saw the ground, 0 where none did), paths from the
 *  moment's folder. Texel (column c, row r) is the square whose near corner is ``origin + c * texel_m * u + r * texel_m * v``, in the scan's
 *  world (metres, y up); row 0 is the picture's top. ``u`` and ``v`` are unit vectors along the plane. */
export interface SceneMeshGroundTexture {
  colour: string;
  alpha: string;
  origin: [number, number, number];
  u: [number, number, number];
  v: [number, number, number];
  texel_m: number;
  /** The pictures' width and height in texels. */
  width: number;
  height: number;
}

/** A scan's surfaces as a mesh (scene.json ``mesh``): the scan's depth fused at its camera poses
 *  (the LiDAR's at ARKit's, or a depth model's: ``depth_by``, as for ``SceneSplat``). */
export interface SceneMesh {
  status: 'made';
  depth_by?: 'model';
  /** The ground plane added to the mesh: null when none was (a scanner's mesh never gets one); absent
   *  from a mesh made before it existed. */
  ground?: SceneMeshGround | null;
  /** Present when the mesh can be coloured from the frames that saw each surface. */
  frames?: SceneMeshFrames;
  file: string;
  triangles: number;
  vertices: number;
  voxel_m: number;
  bounds: { min: [number, number, number]; max: [number, number, number] } | null;
  check: { points: number; median_m: number | null; p90_m: number | null };
}

/** A scan's replay (scene.json ``replay``, made by ``ingest.splat.replay``): its track's depths, votes and movers as tiles of ``width`` x ``height`` samples, in the track's
 *  frame order, ``columns`` to a row and ``rows`` rows to a page. Absent for a scan that has none, or was not given one yet (``makeReplay``); ``{track, failed: true}`` for
 *  one that could not be made of that track. */
export interface SceneReplay {
  version: 1;
  /** The hash of the ``track/frames.json`` that it was made from. */
  track: string;
  width: number;
  height: number;
  columns: number;
  rows: number;
  frames: number;
  /** The pages' files, from the moment's folder. */
  pages: string[];
  /** The folder of the photographs' mattes there: ``000000.png`` and on. */
  mattes: string;
  bytes: number;
  seconds: number;
  /** What a model painted beside the photographs, for the walk; absent until one has. */
  painted?: PaintedPages | null;
}

/** Views of a scan's place that a model painted where nothing was filmed (``SceneReplay.painted``): pages as the replay's, in the order of ``views``. More may be listed while a person walks;
 *  a file and a key once listed never change. */
export interface PaintedPages extends Pick<SceneReplay, 'version' | 'width' | 'height' | 'columns' | 'rows' | 'frames' | 'pages'> {
  /** The model that painted them. */
  model: string;
  /** The painted views' own list, a file in the form of ``track/frames.json`` (of a frame: ``key``, ``t``, ``K``, ``c2w`` and ``image``), with their pictures beside it. */
  views: string;
  /** As the replay's; absent where nothing painted moves. */
  mattes?: string;
}

/** A colour of a scan's backdrop at an elevation: ``rgb`` (sRGB, 0 to 255) at ``deg`` degrees over the horizon. */
export interface SceneBackdropStop { deg: number; rgb: [number, number, number] }

/** What stands behind a video's scan where no frame saw anything (scene.json ``backdrop``, ``splat/backdrop.py``): soft colours of the video's
 *  own, no model's, and not filmed there. Null in ``scene.json`` for a scan whose video saw neither sky nor ground; absent from one that has not been
 *  given it yet (``makeBackdrop``). */
export interface SceneBackdrop {
  /** ``splat/backdrop.json``: this entry with its counts. */
  file: string;
  /** The sky's colours, from the horizon up; null in a room, and where no sky could be told. */
  sky: SceneBackdropStop[] | null;
  /** Without a ``sky``, one colour for all over the horizon, the tone of the walls and ceiling, or of the street; null with one. */
  room: SceneBackdropStop[] | null;
  /** The ground: a small JPEG of its colour over the level plane ``y = plane`` (the scan's metres), between ``bounds``, each x and z; row 0 is the
   *  least z. Past its edge the ground is the edge's colour. Null where none was seen. */
  ground: { plane: number; file: string; bounds: { min: [number, number]; max: [number, number] } } | null;
}

/** One picture of a mesh's frames and the camera that took it, in the world's own frame (metres, y up)
 *  and the convention of ``SplatCameras``: an OpenGL camera, which looks along its -z. */
export interface MeshFrame {
  /** The picture, beside the index. */
  file: string;
  /** Seconds into the capture. */
  t: number;
  position: [number, number, number];
  forward: [number, number, number];
  up: [number, number, number];
  /** Focal lengths and the principal point, as fractions of the picture's width (``fx``, ``cx``)
   *  and height (``fy``, ``cy``). */
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  /** An 8-bit grey PNG beside the picture, 255 where the frame saw something that moved and 0 elsewhere, at the size of the
   *  capture's mover map (smaller than the picture). Absent for a frame with no movers and for every scanner capture. */
  mover?: string;
}

/** ``mesh/frames/index.json``, as a moment carries it: the pictures a mesh is coloured from, at most
 *  120 of the ``count`` written. */
export interface MeshFramesIndex {
  /** The pictures' width and height in pixels. */
  size: [number, number];
  frames: MeshFrame[];
}

/** A recording's speech (``speech.json``, services/speech): who spoke, how each turn sounded, sound
 *  events, and whose voice each speaker is across recordings. */
export interface MomentSpeech {
  languages: Record<string, number> | null;
  speakers: { label: string; talk_s: number; turns: number }[] | null;
  turns: {
    segment: number; speaker: string; start: number; end: number; language: string | null;
    emotion: { label: string; scores: Record<string, number> } | null;
    fillers: Record<string, number>;
  }[] | null;
  events: { start: number; end: number; events: string[] }[] | null;
  /** Per speaker label: the voice it is, its name, and how the name is known: given here
   *  ('confirmed'), given to the same voice in another recording ('same voice'), or found as you,
   *  the voice in the most recordings ('you'). */
  voices: Record<string, { voice: string | null; person: string | null; how: 'confirmed' | 'same voice' | 'you' | null }> | null;
  models: Record<string, string> | null;
}

/** What a model painted where a video's scan saw nothing (``imagined`` of a moment, docs/imagined.md): the Imagined
 *  layer, kept apart from the world's real frames. Absent (null) until the painting is done. */
export interface MomentImagined {
  /** ``points.bin``, as a URL: ``count`` records of 16 bytes (x, y, z as float32 in the mesh's frame, r, g, b, a pad byte), little-endian. */
  points: string;
  count: number;
  /** The size of a point's voxel, metres: what each point stands for. */
  voxel_m: number;
  /** ``chase.mp4``, as a URL: a 5 s fly-through from behind the camera, with the badge burned in. */
  chase: string;
  /** The share of the fly-through's picture that is painted, from 0 to 1. */
  painted_share: number;
  /** When it was made, ISO 8601. */
  made: string;
}

/** What a video scan's track is (``track`` of a moment, written next to its world): every frame at about ``fps``, with
 *  depth, pose and a mask of what moved, for the viewer to draw at the video's own time. ``frames`` is ``frames.json``'s
 *  URL; the frames' files are beside it (``TrackIndex``). Null on a moment that has none. */
export interface MomentTrack {
  /** ``track/frames.json``, as a URL. */
  frames: string;
  /** Frames a second the track was made at. */
  fps: number;
  /** How many frames it has. */
  count: number;
  /** The share of the scan's keyframe pixels that were marked as moving, from 0 to 1. */
  movers_share: number;
  /** How long the track took to make, in seconds. */
  seconds: number;
  /** The card or processor that made it. */
  device: string;
  /** The whole video the track's ``t`` count seconds into, as a URL: the moment keeps the video as it was dropped beside the
   *  track. The moment's own video (``scene.video``, ``scene.preview``) of a dropped scan is its keyframes alone (``rgb.mp4``), whose time is
   *  not the track's. Absent from a track made before the moment kept it. */
  video?: string;
  /** How many things (people, vehicles, ...) the track found in the video, and how many of them are people (the camera holder
   *  included): the counts of ``objects.json`` (``ObjectsFile``). Absent from a track made before objects. The file's own name is
   *  ``TrackIndex.objects``. */
  objects?: number;
  people?: number;
}

/** A file of a track frame: its ``file`` name in the track's folder (a live frame's is ``name``) and its size in samples
 *  (a picture's pixels; a depth map's and a mask's columns and rows). */
export interface TrackFile { file: string; w: number; h: number }

/** One frame of a track (``track/frames.json``): the ``Live`` frame of ``videoscan/live.py`` plus a mask. ``K`` (3x3, rows) is
 *  at the picture's size. ``c2w`` (4x4, rows) takes the camera, in OpenCV axes (x right, y down, z forward), into the frame
 *  of ``splat/cameras.json``: the scan's own world, metres, y up, so a frame at a keyframe's time lands on that keyframe's
 *  camera. ``depth`` is little-endian float16 metres along the camera's z (0 unknown); ``mask`` is one byte a pixel at the
 *  depth's size (1 moved, 0 static). */
export interface TrackFrame {
  key: string;
  index: number;
  /** Seconds into the video. */
  t: number;
  keyframe: boolean;
  /** Its camera was matched against the scan's refined keyframes (a refined keyframe's is true as well); absent from a track made before scans were refined. */
  refined?: boolean;
  /** In a refined scan the scan's one lens, the same in every frame. */
  K: number[][];
  c2w: number[][];
  image: TrackFile;
  depth: TrackFile;
  mask: TrackFile;
}

/** ``track/frames.json``. The frames are in time order. */
export interface TrackIndex {
  version: number;
  stage: 'track';
  fps: number;
  /** How much past the viewer may show with the frame at the video's time, seconds. */
  history_s: number;
  frames: TrackFrame[];
  /** The name of the track's objects file, beside this one (``ObjectsFile``); absent when the track has none (made before objects). */
  objects?: string;
}

/** What an object found in the video is: ``person``, the vehicles, ``animal`` (COCO's animals) or ``other`` (any other class the
 *  person model reports). */
export type ObjectKind = 'person' | 'car' | 'bicycle' | 'motorcycle' | 'bus' | 'truck' | 'animal' | 'other';

/** One sighting or prediction of an object: ``t`` is a track frame's time. ``foot`` is on the ground plane and ``heading`` is a unit
 *  vector in it, both in the world of ``TrackFrame.c2w``. ``seen`` is false where the object was not found and the place is the
 *  tracker's prediction. */
export interface ObjectSample {
  t: number;
  foot: [number, number, number];
  heading: [number, number, number];
  /** Metres a second, along the ground. */
  speed: number;
  seen: boolean;
  /** The detector's score for the sighting, from 0 to 1; absent for a prediction. */
  score?: number | null;
  /** Where the foot's height came from (the ground plane, the depth under it...), as the server says; the viewer does not read it. */
  foot_from?: string;
}

/** An object of ``track/objects.json``: one thing, followed from its first sighting to its last. Sizes are medians over its seen samples,
 *  metres. Figures stand in for it; they are not reconstructions of it. */
export interface TrackObject {
  id: number;
  kind: ObjectKind;
  /** The detector's own class name (``person``, ``suitcase``, ...). */
  class: string;
  /** The camera holder: one object, a ``person``, standing where the camera was. */
  ego: boolean;
  height_m: number;
  width_m: number;
  /** A vehicle's length along its heading; null for a person. */
  length_m: number | null;
  /** The median colour (sRGB, 0-255) of its upper and lower halves; a vehicle has ``upper`` only. Null where none was measured. */
  colours: { upper: [number, number, number] | null; lower: [number, number, number] | null } | null;
  samples: ObjectSample[];
}

/** ``track/objects.json`` (``TrackIndex.objects``), written by the track job: the things found in the video, as places on the
 *  ground in the frame of ``track/frames.json``'s ``c2w`` (the scan's world, metres). ``up`` is a unit vector pointing away from the
 *  ground in that frame; ``ground`` is the plane the feet are on. */
export interface ObjectsFile {
  version: number;
  stage: 'objects';
  fps: number;
  up: [number, number, number];
  ground: { point: [number, number, number]; normal: [number, number, number] };
  objects: TrackObject[];
}

/** Where a scan's camera was every few frames (world metres, y up), for following the walk in 3D. */
export interface SplatCameras {
  t: number[];
  position: [number, number, number][];
  forward: [number, number, number][];
  up: [number, number, number][];
  fov_long_deg: number;
  fov_short_deg: number;
}

/** Where a video scan's time went, in milliseconds from the moment its upload arrived (server clock); null
 *  until that point is reached. `first_3d_ms` is the viewer's own measure, from the drop to the first 3D
 *  frame drawn (`seen`). For tests and the scans log; the viewer shows none of it. */
export interface JobTimeline {
  received_ms: number | null;
  first_live_ms: number | null;
  first_window_ms: number | null;
  complete_ms: number | null;
  first_3d_ms: number | null;
  /** How long the install of the pack that the video waited for took, in seconds: where the job waited for one and the
   *  API saw the install. The wait is not in `first_3d_ms`, which the viewer measures from when the pack was in. */
  pack_install_s?: number | null;
  /** Where the video waited for its pack: the milliseconds from the drop to when it was let go to be scanned. Every other
   *  mark counts from the drop, so a scan's own times are those less this one. */
  admitted_ms?: number | null;
}

/** A job as `GET /jobs/{id}` reports it. A video scan's `message` is the step it is at; when that step has
 *  a count (`total` over 0) `pct` is how far it is, and otherwise `pct` is not of this step. Its `result` is
 *  the `day` and `moment` it made; its `timeline` and the `device` its depth models ran on are for tests. */
export interface Job {
  status: 'queued' | 'running' | 'complete' | 'failed';
  message: string;
  pct?: number;
  total?: number;
  result?: Record<string, unknown>;
  timeline?: JobTimeline;
  device?: string;
  /** The GPU pack a queued video waits for (`poses`: "3D from video"), until it is installed; then the key is gone.
   *  `GET /packs/{name}` says how the install is going. */
  waiting?: string | null;
}

/** `GET /packs/{name}`: a GPU pack of the desktop app, and its install. `installed` is that it can be used (its
 *  environment is there and no install is running or has failed); `updating` is that the install that runs (`installing`)
 *  is the app bringing an installed pack up to its own lock, which asks nothing of the person; `failed` is why an install
 *  did not finish; `log` is
 *  the last lines of the install's log; `label` and `size_gb` are what the app's tools page calls it and says it takes;
 *  `can_install` is whether the API can ask the app to install it, and `checkout` what to run where it cannot. */
export interface PackInfo {
  name: string;
  installed: boolean;
  installing: boolean;
  updating: boolean;
  failed: string | null;
  log: string[];
  size_gb: number;
  label: string;
  can_install: boolean;
  checkout: string;
}

/** What `GET /health` says of the depth models a video scan uses (`state` is `loading`, `ready`, `failed` or `off`);
 *  `device` is the card they run on, "cpu", or null before they load. */
export interface DepthStatus {
  state: string;
  device: string | null;
  load_s: number | null;
  warm_s: number | null;
  error: string | null;
}

/** A file of a live frame: its name for `liveFile`, and its size in samples (a picture's pixels; a depth map's
 *  columns and rows, at most 256 columns). */
export interface LiveFile { name: string; w: number; h: number }

/** One keyframe of a scan under way (docs/live.md). `K` (3x3, rows) is at the picture's size; `c2w` (4x4,
 *  rows) takes the camera to the live frame of reference, in OpenCV axes: x right, y down, z forward. */
export interface LiveFrame {
  key: string;
  index: number;
  t: number;
  K: number[][];
  c2w: number[][];
  image: LiveFile;
  depth: LiveFile;
}

/** `GET /jobs/{id}/live`. `none` (version 0) is nothing yet; `first` is the video's frame 0 alone, with an
 *  identity camera; `windows` is every keyframe so far in one frame of reference. */
export interface LiveAnswer {
  version: number;
  stage: 'none' | 'first' | 'windows';
  frames: LiveFrame[];
}

/** A scan takes minutes and its messages come seconds apart: once a second keeps what is shown current
 *  without busy-polling the API. */
export const JOB_POLL_MS = 1000;

export interface ClientOptions {
  baseUrl?: string;
  token?: () => string;
  fetch?: typeof globalThis.fetch;
}

export class DaycubeClient {
  private baseUrl: string;
  private getToken: () => string;
  private transport: typeof globalThis.fetch;

  constructor(options: ClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? '/api').replace(/\/$/, '');
    this.getToken = options.token ?? (() => '');
    this.transport = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  private async response(path: string, init: RequestInit = {}): Promise<Response> {
    const headers = new Headers(init.headers);
    if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
    if (init.method && init.method !== 'GET') {
      const token = this.getToken();
      if (!token) throw new ApiError(401, 'Connect your vault token to use this action.');
      headers.set('Authorization', `Bearer ${token}`);
    }
    const response = await this.transport(`${this.baseUrl}${path}`, { ...init, headers });
    if (!response.ok) throw await ApiError.from(response);
    return response;
  }

  private async request(path: string, init: RequestInit = {}): Promise<unknown> {
    return (await this.response(path, init)).json();
  }

  health() {
    return this.request('/health') as Promise<{ status: string; version: string; capabilities: Record<string, unknown>; depth?: DepthStatus }>;
  }
  days() { return this.request('/days') as Promise<DaySummary[]>; }
  async day(date: string): Promise<DayResponse> {
    return dayResponseSchema.parse(await this.request(`/day/${encodeURIComponent(date)}`));
  }
  /** Conditional load: resolves to null when the server's copy still matches `etag` (HTTP 304). */
  async dayIfChanged(date: string, etag?: string | null): Promise<{ etag: string | null; day: DayResponse } | null> {
    const headers = new Headers(etag ? { 'If-None-Match': etag } : undefined);
    const response = await this.transport(`${this.baseUrl}/day/${encodeURIComponent(date)}`, { headers });
    if (response.status === 304) return null;
    if (!response.ok) throw await ApiError.from(response);
    return { etag: response.headers.get('ETag'), day: dayResponseSchema.parse(await response.json()) };
  }
  async events(date: string) {
    const data = await this.request(`/day/${encodeURIComponent(date)}/events`);
    if (!Array.isArray(data)) throw new Error('Invalid events response');
    return data.map(event => eventSchema.parse(event));
  }
  async skeleton(date: string) { return skeletonSchema.parse(await this.request(`/day/${encodeURIComponent(date)}/skeleton`)); }
  async graph(date: string) { return graphSchema.parse(await this.request(`/day/${encodeURIComponent(date)}/graph`)); }
  /** The knowledge graph across the vault: the most mentioned entities between `since` and `until`
   *  (dates or ISO times) and the links among them. */
  async knowledgeGraph(
    options: { since?: string; until?: string; kinds?: string[]; limit?: number } = {}, signal?: AbortSignal,
  ): Promise<KnowledgeGraph> {
    const query = new URLSearchParams();
    if (options.since) query.set('since', options.since);
    if (options.until) query.set('until', options.until);
    if (options.kinds?.length) query.set('kinds', options.kinds.join(','));
    if (options.limit) query.set('limit', String(options.limit));
    const suffix = query.size ? `?${query}` : '';
    return knowledgeGraphSchema.parse(await this.request(`/graph${suffix}`, { signal }));
  }
  async entity(id: number, signal?: AbortSignal): Promise<Entity> {
    return entitySchema.parse(await this.request(`/entity/${id}`, { signal }));
  }
  /** Every source stream in the vault and the database built from them. */
  async dataCenter(signal?: AbortSignal): Promise<DataCenter> {
    return dataCenterSchema.parse(await this.request('/data', { signal }));
  }
  /** Every training run on this PC, newest first. */
  async trainingRuns(signal?: AbortSignal): Promise<TrainingListed[]> {
    return trainingListSchema.parse(await this.request('/training', { signal }));
  }
  /** One training run and its measurements as columns. */
  async trainingRun(id: string, signal?: AbortSignal): Promise<TrainingSeries> {
    return trainingSeriesSchema.parse(await this.request(`/training/${encodeURIComponent(id)}`, { signal }));
  }
  /** The eye tracker's learning from clicks for the current calibration. */
  async gazeLearning(signal?: AbortSignal): Promise<GazeLearning> {
    return gazeLearningSchema.parse(await this.request('/gaze/learning', { signal }));
  }
  /** Conditional load: null while the server's copy still matches `etag` (HTTP 304, no body). */
  async gazeLearningIfChanged(etag?: string | null): Promise<{ etag: string | null; learning: GazeLearning } | null> {
    const headers = new Headers(etag ? { 'If-None-Match': etag } : undefined);
    const response = await this.transport(`${this.baseUrl}/gaze/learning`, { headers, cache: 'no-store' });
    if (response.status === 304) return null;
    if (!response.ok) throw await ApiError.from(response);
    return { etag: response.headers.get('ETag'), learning: gazeLearningSchema.parse(await response.json()) };
  }
  /** The day's knowledge base; its notes are written or refreshed on the server first. */
  async dayNotes(date: string, signal?: AbortSignal): Promise<DayNotes> {
    return dayNotesSchema.parse(await this.request(`/day/${encodeURIComponent(date)}/notes`, { signal }));
  }
  /** The vault's graph, or null while `etag` is still current (an empty 304). */
  async noteGraphIfChanged(etag?: string | null, signal?: AbortSignal): Promise<{ etag: string | null; graph: NoteGraph } | null> {
    const headers = new Headers(etag ? { 'If-None-Match': etag } : undefined);
    const response = await this.transport(`${this.baseUrl}/notes/graph`, { headers, cache: 'no-store', signal });
    if (response.status === 304) return null;
    if (!response.ok) throw await ApiError.from(response);
    return { etag: response.headers.get('ETag'), graph: noteGraphSchema.parse(await response.json()) };
  }
  async note(path: string, signal?: AbortSignal, date?: string | null): Promise<Note> {
    const query = new URLSearchParams({ path });
    if (date) query.set('date', date);
    return noteSchema.parse(await this.request(`/note?${query}`, { signal }));
  }
  /** Search as you type: no token needed; `date: null` searches every day. */
  async search(q: string, date: string | null, signal?: AbortSignal): Promise<SearchResult> {
    const query = new URLSearchParams({ q });
    if (date) query.set('date', date);
    return searchResultSchema.parse(await this.request(`/search?${query}`, { signal }));
  }
  /** The day's end-of-day review (null until written), its timeline and the categories to relabel with. */
  async dayReview(date: string, signal?: AbortSignal): Promise<DayReview> {
    return dayReviewSchema.parse(await this.request(`/day/${encodeURIComponent(date)}/review`, { signal }));
  }
  /** Write the day's review now (a draft while the day is under way); needs the vault token. */
  async summarizeDay(date: string): Promise<DayReview> {
    return dayReviewSchema.parse(await this.request(`/day/${encodeURIComponent(date)}/review`, { method: 'POST' }));
  }
  /** Correct a category or project; the day's timeline and review follow. Needs the vault token. */
  async relabel(correction: LabelCorrection): Promise<DayReview> {
    return dayReviewSchema.parse(await this.request('/labels', { method: 'POST', body: JSON.stringify(correction) }));
  }
  notes() { return this.request('/notes') as Promise<{ path: string; title: string; identity: string | null }[]>; }
  writeNotes(date: string) {
    return this.request(`/notes/${encodeURIComponent(date)}`, { method: 'POST' }) as Promise<{ notes: string[] }>;
  }
  async moment(date: string, id: string) {
    const data = await this.request(`/moment/${encodeURIComponent(id)}?date=${encodeURIComponent(date)}`) as Record<string, unknown>;
    return {
      meta: momentSchema.parse(data.meta), transcript: transcriptSchema.parse(data.transcript),
      scene: (data.scene ?? {}) as Record<string, unknown>,
      camera: (data.camera ?? null) as MomentCamera | null,
      splatCameras: (data.splat_cameras ?? null) as SplatCameras | null,
      /** Null unless the scene's mesh lists frames and their index is written. */
      meshFrames: (data.mesh_frames ?? null) as MeshFramesIndex | null,
      /** Null until a model has painted what the video never saw; its files are URLs, as ``assetUrl`` makes them. */
      imagined: this.imagined(date, id, data.imagined),
      /** Null until the video's frames have been made into a track; its ``frames`` is a URL, as ``assetUrl`` makes them. */
      track: this.track(date, id, data.track),
      /** Whether a track can be made for the scan (``track_possible``: a depth model's capture and its kept video), made or not. False from an API
       *  that does not say, so that an older one shows nothing of it. */
      trackPossible: data.track_possible === true,
      /** Whether the scan's photographic splat can be trained now (``splat_possible``: a depth model's world, not trained, the depth models on a GPU, the trainer installed), trained or not
       *  made. False from an API that does not say, so that an older one shows nothing of it. */
      splatPossible: data.splat_possible === true,
      speech: (data.speech ?? null) as MomentSpeech | null,
    };
  }
  /** A moment's ``track`` with ``frames`` as a URL, by the rule of ``imagined``; null when it is absent or has no ``frames`` name. */
  private track(date: string, id: string, data: unknown): MomentTrack | null {
    if (!data || typeof data !== 'object' || typeof (data as MomentTrack).frames !== 'string') return null;
    const made = data as MomentTrack;
    const url = (ref: string) => (/^(\/|https?:)/.test(ref) ? ref : this.assetUrl(date, `moments/${id}/${ref}`));
    const { video, ...rest } = made;
    return { ...rest, frames: url(made.frames), ...(typeof video === 'string' && video ? { video: url(video) } : {}) };
  }
  /** A moment's ``imagined`` with its files as URLs: a file named in the moment's own folder (``imagined/points.bin``) is
   *  served from the vault; a path that starts with a slash, or a full URL, is used as it is. */
  private imagined(date: string, id: string, data: unknown): MomentImagined | null {
    if (!data || typeof data !== 'object') return null;
    const made = data as MomentImagined;
    const url = (ref: string) => (/^(\/|https?:)/.test(ref) ? ref : this.assetUrl(date, `moments/${id}/${ref}`));
    return { ...made, points: url(made.points), chase: url(made.chase) };
  }
  /** `date: null` searches every day in the vault. */
  async ask(date: string | null, question: string, signal?: AbortSignal): Promise<AskResult> {
    return askResultSchema.parse(await this.request('/ask', { method: 'POST', body: JSON.stringify({ date, question }), signal }));
  }
  /** Location callbacks run on receipt; the final answer uses the canonical contract. */
  async askStream(
    date: string | null, question: string,
    onLocation?: (layerIndex: number, seconds: number) => void, signal?: AbortSignal
  ): Promise<AskResult> {
    const response = await this.response('/ask?stream=1', {
      method: 'POST', body: JSON.stringify({ date, question }), signal,
    });
    let answer: AskResult | undefined;
    await consumeSse(response, ({ event, data }) => {
      const value = JSON.parse(data);
      if (event === 'location' && value.layer_index !== null && value.t !== null) {
        if (!Number.isInteger(value.layer_index) || value.layer_index < 0 || !Number.isFinite(value.t)) {
          throw new Error('Invalid streamed location');
        }
        onLocation?.(value.layer_index, value.t);
      }
      if (event === 'answer') answer = askResultSchema.parse(value);
    });
    if (!answer) throw new Error('The event stream ended without an answer');
    return answer;
  }
  appendEvents(date: string, events: Event[]) {
    events.forEach(event => eventSchema.parse(event));
    return this.request('/events', { method: 'POST', body: JSON.stringify({ date, events }) });
  }
  reindex(date: string) {
    return this.request(`/ingest/${encodeURIComponent(date)}`, { method: 'POST', body: JSON.stringify({ steps: ['index'] }) }) as Promise<{ job_id: string }>;
  }
  job(id: string) { return this.request(`/jobs/${encodeURIComponent(id)}`); }
  /** The latest job of ``kind`` for a moment (``GET /jobs?kind=&moment=``): null when none was made. */
  async latestJob(kind: string, moment: string, signal?: AbortSignal): Promise<Job | null> {
    try {
      return (await this.request(`/jobs?${new URLSearchParams({ kind, moment })}`, { signal })) as Job | null;
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      throw error;
    }
  }
  /** Queue the track of a scan again (`POST /moment/{id}/track?date=`): the one that failed is never made again until it is asked.
   *  Answers the job, which `latestJob('track', id)` then finds. The moment is found by its `date`, as `moment` does. A 409 says the
   *  scan has no video to make it from, or that its track is made. Needs the vault token. */
  retryTrack(momentId: string, date: string) {
    return this.request(`/moment/${encodeURIComponent(momentId)}/track?${new URLSearchParams({ date })}`, { method: 'POST' }) as Promise<{ job_id: string }>;
  }
  /** Give a scan's track the replay it has not (`POST /moment/{id}/replay?date=`): made while the call waits, seconds; null where it cannot be made. */
  async makeReplay(momentId: string, date: string): Promise<SceneReplay | null> {
    const made = await this.request(`/moment/${encodeURIComponent(momentId)}/replay?${new URLSearchParams({ date })}`, { method: 'POST' });
    return (made as { replay: SceneReplay | null }).replay;
  }
  /** Give a video's scan the backdrop it has not (`POST /moment/{id}/backdrop?date=`): made while the call waits, seconds; null where the video saw
   *  neither sky nor ground. 409 for a scan that is not a video's world. Needs the vault token. */
  async makeBackdrop(momentId: string, date: string): Promise<SceneBackdrop | null> {
    const made = await this.request(`/moment/${encodeURIComponent(momentId)}/backdrop?${new URLSearchParams({ date })}`, { method: 'POST' });
    return (made as { backdrop: SceneBackdrop | null }).backdrop;
  }
  /** Queue the training of a scan's photographic splat (`POST /moment/{id}/splat?date=`), or answer the job already queued or running for it. A 409's `detail` says in words why it cannot be
   *  trained (already trained, no GPU, no trainer, not a video's world), a 429 that the API's registry is full. Needs the vault token. */
  retrySplat(momentId: string, date: string) {
    return this.request(`/moment/${encodeURIComponent(momentId)}/splat?${new URLSearchParams({ date })}`, { method: 'POST' }) as Promise<{ job_id: string }>;
  }
  /** Poll a job to its end: `onUpdate` gets each snapshot, and the last one (complete or failed) is returned. */
  async followJob(id: string, onUpdate: (job: Job) => void, signal?: AbortSignal): Promise<Job> {
    for (;;) {
      const job = await this.request(`/jobs/${encodeURIComponent(id)}`, { signal }) as Job;
      onUpdate(job);
      if (job.status === 'complete' || job.status === 'failed') return job;
      await new Promise((resolve) => setTimeout(resolve, JOB_POLL_MS));
      if (signal?.aborted) throw new DOMException('The job is no longer followed', 'AbortError');
    }
  }
  /** Scan a video into a world (`POST /videos`): the file is the body, so it streams from disk and is
   *  never held whole; the day is dated by the file's own `lastModified` when its container has no clock. */
  dropVideo(file: File, signal?: AbortSignal) {
    const query = new URLSearchParams({ name: file.name, modified: String(file.lastModified) });
    return this.request(`/videos?${query}`, {
      method: 'POST', body: file, headers: { 'Content-Type': file.type || 'application/octet-stream' }, signal,
    }) as Promise<{ job_id: string }>;
  }
  /** A GPU pack of the desktop app and how its install is going; reads send no token. */
  pack(name: string, signal?: AbortSignal) {
    return this.request(`/packs/${encodeURIComponent(name)}`, { signal }) as Promise<PackInfo>;
  }
  /** Ask the app to install a pack (needs the vault token): answers at once, and `pack` follows the install. A
   *  checkout, which has no app to ask, is a 409 whose message is the command to run. */
  installPack(name: string) {
    return this.request(`/packs/${encodeURIComponent(name)}/install`, { method: 'POST' }) as Promise<{ status: string }>;
  }
  /** End a dropped video's job that has not begun (waiting for its pack or for its turn): it fails as "Cancelled" and
   *  its upload is removed. A job that is running or has ended is a 409. Needs the vault token. */
  cancelJob(id: string) {
    return this.request(`/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }) as Promise<Job>;
  }
  /** The token as a header for a GET: reads send none, but the live routes are a job's, so they send it when there is one. */
  private bearer(): HeadersInit | undefined {
    const token = this.getToken();
    return token ? { Authorization: `Bearer ${token}` } : undefined;
  }
  /** What a video scan has drawn of its world so far; 404 once the job has ended (its live files are gone). */
  liveFrames(id: string, signal?: AbortSignal) {
    return this.request(`/jobs/${encodeURIComponent(id)}/live`, { signal, headers: this.bearer() }) as Promise<LiveAnswer>;
  }
  /** A live frame's file: its JPEG, or its depth as little-endian float16 (`.f16`). */
  async liveFile(id: string, name: string, signal?: AbortSignal): Promise<ArrayBuffer> {
    const response = await this.response(`/jobs/${encodeURIComponent(id)}/live/${encodeURIComponent(name)}`, { signal, headers: this.bearer() });
    return response.arrayBuffer();
  }
  /** Tell the server how long it took from the drop to the first 3D frame drawn (needs the vault token). */
  async liveSeen(id: string, firstMs: number): Promise<void> {
    await this.response(`/jobs/${encodeURIComponent(id)}/seen`, { method: 'POST', body: JSON.stringify({ first_3d_ms: firstMs }) });
  }
  renamePlace(place_id: string, name: string) {
    return this.request('/places/rename', { method: 'POST', body: JSON.stringify({ place_id, name }) });
  }
  confirmSpeaker(date: string, moment_id: string, diar_label: string, person_id: string) {
    return this.request('/speakers/confirm', { method: 'POST', body: JSON.stringify({ date, moment_id, diar_label, person_id }) });
  }
  /** Delete a span of the day (``DELETE /day/{date}/hours``); ``t0`` and ``t1`` carry their offset. */
  deleteHours(date: string, t0: string, t1: string, reason?: string) {
    return this.request(`/day/${encodeURIComponent(date)}/hours`, {
      method: 'DELETE', body: JSON.stringify({ t0, t1, reason: reason || null }),
    }) as Promise<Deletion>;
  }
  worlds() { return this.request('/worlds') as Promise<WorldSummary[]>; }
  world(date: string, id: string) {
    return this.request(`/worlds/${encodeURIComponent(date)}/${encodeURIComponent(id)}`) as Promise<World>;
  }
  /** The map settings, with the Google tiles key when one is set (needs the vault token). */
  mapsConfig() {
    const token = this.getToken();
    if (!token) return Promise.reject(new ApiError(401, 'Connect your vault token to use the map.'));
    return this.request('/maps/config', { headers: { Authorization: `Bearer ${token}` } }) as Promise<MapsConfig>;
  }
  /** A memory's caption (docs/memories.md); empty removes it. */
  editMemory(date: string, id: string, caption: string) {
    return this.request(`/memories/${encodeURIComponent(date)}/${encodeURIComponent(id)}`, {
      method: 'PATCH', body: JSON.stringify({ caption }),
    }) as Promise<{ caption: string | null }>;
  }
  /** Keep a memory's exported film (MP4) beside it in the vault. */
  saveFilm(date: string, id: string, name: 'film-portrait.mp4' | 'film-landscape.mp4', film: Blob) {
    return this.request(`/memories/${encodeURIComponent(date)}/${encodeURIComponent(id)}/${name}`, {
      method: 'PUT', body: film, headers: { 'Content-Type': 'video/mp4' },
    }) as Promise<{ film: string; bytes: number }>;
  }
  seen(date: string) { return this.request(`/day/${encodeURIComponent(date)}/seen`) as Promise<Seen>; }
  /** Every set of items in the vault, newest day first. */
  itemSets() { return this.request('/items') as Promise<ItemSetListed[]>; }
  itemSet(date: string, id: string) {
    return this.request(`/items/${encodeURIComponent(date)}/${encodeURIComponent(id)}`) as Promise<ItemSet>;
  }
  /** An item's picture; ``crop`` as its item gives it (``crops/i0001.jpg``). */
  itemCropUrl(date: string, id: string, crop: string) {
    return `${this.baseUrl}/items/${encodeURIComponent(date)}/${encodeURIComponent(id)}/${crop.split('/').map(encodeURIComponent).join('/')}`;
  }
  /** A review day's episodes, each with its strength now. */
  episodes(date: string) {
    return this.request(`/day/${encodeURIComponent(date)}/episodes`) as Promise<{ date: string; written: boolean; episodes: Episode[] }>;
  }
  recallToday() { return this.request('/recall/today') as Promise<RecallToday>; }
  /** Grade one of today's questions after trying to recall it; the first verdict counts. */
  answerRecall(question: string, outcome: RecallOutcome) {
    return this.request('/recall/answer', { method: 'POST', body: JSON.stringify({ question, outcome }) }) as Promise<RecallToday>;
  }
  /** An episode opened from a card: a recall that asked nothing. */
  openedEpisode(date: string, episode: string) {
    return this.request('/recall/opened', { method: 'POST', body: JSON.stringify({ date, episode }) }) as Promise<unknown>;
  }
  recallStatus() { return this.request('/recall') as Promise<RecallStatus>; }
  /** Keep how you feel now: energy and mood from 1 to 5, with an optional note. */
  reportFeeling(energy: number, mood: number, note?: string) {
    return this.request('/feeling', { method: 'POST', body: JSON.stringify({ energy, mood, note: note || undefined }) }) as Promise<FeelingReport>;
  }
  feeling(date: string) {
    return this.request(`/day/${encodeURIComponent(date)}/feeling`) as Promise<{ date: string; reports: FeelingReport[] }>;
  }
  feelingModel() { return this.request('/feeling/model') as Promise<FeelingModel>; }
  deletions(date: string) { return this.request(`/day/${encodeURIComponent(date)}/deletions`) as Promise<Deletion[]>; }
  assetUrl(date: string, ref: string) {
    return `${this.baseUrl}/vault/${encodeURIComponent(date)}/${ref.split('/').map(encodeURIComponent).join('/')}`;
  }
}
