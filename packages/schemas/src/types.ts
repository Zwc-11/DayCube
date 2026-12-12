// Generated from *.schema.json. Run npm run schemas.
export interface Day {
  schema: "daycube.day/1";
  date: string;
  tz: string;
  places: Place[];
  transits: {
    from: string;
    to: string;
    t0: string;
    t1: string;
    mode: "walk" | "vehicle" | "bike" | "unknown";
    conf: number;
  }[];
  /**
   * @maxItems 6
   */
  cube_faces:
    | []
    | [string]
    | [string, string]
    | [string, string, string]
    | [string, string, string, string]
    | [string, string, string, string, string]
    | [string, string, string, string, string, string];
  stats: {
    events: number;
    moments: number;
    places: number;
    floor_changes: number;
  };
  summary?: string;
}
export interface Place {
  id: string;
  name: string;
  kind: "house" | "cafe" | "venue" | "outdoor";
  t0: string;
  t1: string;
  lat: number | null;
  lon: number | null;
  osm_id?: string | null;
  venue?: string | null;
  /**
   * @minItems 1
   */
  floors_visited: [number, ...number[]];
  conf: number;
  layer_index: number;
}
export type Event = {
  id: string;
  t: string;
  t_end?: string | null;
  type:
    | "place.visit"
    | "place.floor"
    | "place.transit"
    | "screen.app"
    | "screen.page"
    | "screen.read"
    | "moment.video"
    | "moment.audio"
    | "said.quote"
    | "git.push"
    | "calendar.event";
  label: string;
  place?: string | null;
  floor?: number | null;
  x?: number | null;
  y?: number | null;
  position_fidelity?: "known" | "estimated" | "illustrative";
  source: {
    kind: string;
    ref: string;
    url?: string | null;
    title?: string | null;
  };
  confidence: number;
  fidelity: "known" | "estimated" | "illustrative";
  attention?: number | null;
  people?: string[];
  topics?: string[];
  text?: string;
  moment_id?: string;
  speaker?: string;
  app?: string;
  window_title?: string;
  url?: string;
  title?: string;
  scroll_depth?: number;
  blocks?: string[];
  conf?: number;
  from?: string;
  to?: string;
  mode?: string;
  repo?: string;
  commits?: string[];
  attendees?: string[];
};
export interface Graph {
  nodes: {
    id: string;
    kind: "person" | "place" | "topic" | "moment" | "event";
    label?: string;
  }[];
  edges: {
    from: string;
    to: string;
    rel: string;
    evidence: string[];
  }[];
}
export interface Moment {
  id: string;
  title?: string;
  t0: string;
  duration_s: number;
  lat?: number | null;
  lon?: number | null;
  place: string | null;
  floor?: number | null;
  camera: {
    fov_deg: number;
  };
  fidelity: "known" | "estimated" | "illustrative";
  media_available: boolean;
  consented_people?: string[];
}
export interface Ocr {
  shot: string;
  t: string;
  app: string;
  title: string;
  w: number;
  h: number;
  blocks: {
    id: string;
    /**
     * @minItems 4
     * @maxItems 4
     */
    bbox: [number, number, number, number];
    text: string;
    conf: number;
    attention: number | null;
    dwell_ms: number | null;
  }[];
}
/**
 * Road objects inferred in this RGB frame only, ordered by detector confidence.
 *
 * @maxItems 16
 */
export type PreviewDetections =
  | []
  | [StreetDetection]
  | [StreetDetection, StreetDetection]
  | [StreetDetection, StreetDetection, StreetDetection]
  | [StreetDetection, StreetDetection, StreetDetection, StreetDetection]
  | [StreetDetection, StreetDetection, StreetDetection, StreetDetection, StreetDetection]
  | [StreetDetection, StreetDetection, StreetDetection, StreetDetection, StreetDetection, StreetDetection]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ]
  | [
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection,
      StreetDetection
    ];

export interface StreetDetection {
  label: "person" | "bicycle" | "car" | "motorcycle" | "bus" | "truck" | "traffic light";
  confidence: number;
  /**
   * Left, top, right, bottom as fractions of source width and height.
   *
   * @minItems 4
   * @maxItems 4
   */
  box: [number, number, number, number];
  /**
   * Median inferred depth in the central part of the box, in metres. Null if unavailable.
   */
  depth_m: number | null;
}
/**
 * Versioned provenance, identity, and geometry metadata for live Wan2.1-VACE diffusion completion passes over the 4D world model.
 */
export interface PreviewDiffusionMeta {
  /**
   * Preview diffusion metadata contract version.
   */
  schema_version: number;
  /**
   * Whether this diffusion pass completed the world-space BEV road layer or a rendered novel view.
   */
  kind: "bev" | "view";
  /**
   * Server writer session identifier that owned the world state at capture time.
   */
  session_id: string;
  /**
   * Server map generation at capture time.
   */
  generation: number;
  /**
   * Map sequence at capture time (null if unavailable).
   */
  world_seq: number | null;
  /**
   * Source stream identifier at capture time.
   */
  source_id: string | null;
  /**
   * Camera identifier at capture time.
   */
  camera_id: string | null;
  /**
   * Client calibration revision at capture time.
   */
  calibration_rev: number | null;
  /**
   * Source media timestamp in seconds at capture time.
   */
  media_time_s: number | null;
  /**
   * Target display timeline timestamp in seconds at capture time.
   */
  target_time_s: number | null;
  /**
   * Client render-only camera/viewport revision at capture time (separate from map sequence).
   */
  view_rev: number | null;
  /**
   * Client canvas viewport [width, height] in CSS pixels at capture time.
   *
   * @minItems 2
   * @maxItems 2
   */
  viewport?: [number, number] | null;
  /**
   * Local diffusion model identifier used to synthesize unseen pixels.
   */
  model: string;
  /**
   * Number of denoising steps executed for this pass.
   */
  steps: number;
  /**
   * Fraction of covered output pixels synthesized by diffusion in [0, 1]; observed pixels remain unmodified.
   */
  imagined_share: number;
  /**
   * Count of unseen BEV texels populated by diffusion (for kind=bev).
   */
  imagined_cells?: number;
  /**
   * Measured diffusion wall-clock time in milliseconds.
   */
  inference_ms: number;
  /**
   * World X coordinate (metres) of BEV column 0 at the moment diffusion ran (for kind=bev).
   */
  origin_x?: number;
  /**
   * World Z coordinate (metres) of BEV row 0 at the moment diffusion ran (for kind=bev).
   */
  origin_z?: number;
  /**
   * Square BEV texture side in texels (for kind=bev).
   */
  size?: number;
  /**
   * Metres per BEV texel (for kind=bev).
   */
  cell_m?: number;
  /**
   * Output image width in pixels (for kind=view).
   */
  width?: number;
  /**
   * Output image height in pixels (for kind=view).
   */
  height?: number;
  /**
   * Forward rollout horizon in seconds at capture time (0 for present, >0 for imagined future).
   */
  rollout_s: number;
  /**
   * Always true: diffusion completion outputs are synthesized illustrations, never raw observations.
   */
  synthetic: boolean;
  /**
   * Explicit provenance disclosure distinguishing observed pixels from diffusion-synthesized fill.
   */
  provenance: string;
}
/**
 * Camera world position [x, y, z] in metres (Three.js right-handed Y-up, initial forward -Z).
 *
 * @minItems 3
 * @maxItems 3
 */
export type Vec3 = [number, number, number];
/**
 * Estimated camera velocity [vx, vy, vz] in world m/s.
 *
 * @minItems 3
 * @maxItems 3
 */
export type Vec31 = [number, number, number];
/**
 * Filtered 3D world position [x, y, z] in metres.
 *
 * @minItems 3
 * @maxItems 3
 */
export type Vec32 = [number, number, number];
/**
 * Filtered 3D world velocity [vx, vy, vz] in m/s.
 *
 * @minItems 3
 * @maxItems 3
 */
export type Vec33 = [number, number, number];
/**
 * Estimated [width, height, length] in metres.
 *
 * @minItems 3
 * @maxItems 3
 */
export type Vec34 = [number, number, number];

/**
 * Versioned incremental live 4D street world-model update with session/generation/sequence identity, intrinsics, paired depth mesh metadata, ego pose/yaw-rate, rolling BEV ground patch, tracked actors with future trajectory rollouts, and stage/eviction telemetry.
 */
export interface PreviewWorldFrame {
  /**
   * Preview world contract version.
   */
  schema_version: number;
  /**
   * Server-issued writer session identifier owning the active live world state.
   */
  session_id: string;
  /**
   * Server-owned map generation incremented on every reset, scene cut, or recalibration so seq=0 never aliases an earlier map.
   */
  generation: number;
  /**
   * Monotonic accepted frame counter within the current server generation.
   */
  seq: number;
  /**
   * Predecessor sequence in the same generation that this incremental delta builds on; null when reset is true.
   */
  base_seq: number | null;
  /**
   * Client-declared source video or camera stream identifier.
   */
  source_id: string;
  /**
   * Monotonic source frame counter assigned by the capture callback before input skipping.
   */
  source_frame_id: number;
  /**
   * Camera or recording source identifier.
   */
  camera_id: string;
  /**
   * Client calibration revision incremented whenever horizontal FOV or metric distance scale changes.
   */
  calibration_rev: number;
  /**
   * Source video or camera capture timestamp in seconds.
   */
  media_time_s: number;
  /**
   * Target timeline timestamp being illustrated in seconds (equals media_time_s in Live mode).
   */
  target_time_s: number;
  /**
   * Explicit timestamp unit for media_time_s and target_time_s.
   */
  time_unit: "s";
  /**
   * True when the viewer must clear prior static surfels, BEV map, and tracks before applying this frame.
   */
  reset: boolean;
  /**
   * Explicit cause of the current generation reset, or none for incremental updates.
   */
  reset_reason: "none" | "init" | "client" | "cut" | "calibration" | "shape" | "session";
  /**
   * True only for synthetic warm-up frames; false for real video or camera observations.
   */
  synthetic: boolean;
  intrinsics: WorldIntrinsics;
  mesh: WorldMeshMeta;
  ego: WorldEgo;
  bev: WorldBev;
  /**
   * Live tracked 3D road users and static landmarks in world coordinates, with predicted future trajectories.
   *
   * @maxItems 24
   */
  actors: WorldActor[];
  stats: WorldStats;
}
/**
 * Pinhole camera intrinsics at the engine input resolution.
 */
export interface WorldIntrinsics {
  width: number;
  height: number;
  hfov_deg: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  user_scale: number;
}
/**
 * Descriptor for the paired live static-masked depth grid carried in the same update.
 */
export interface WorldMeshMeta {
  width: number;
  height: number;
  encoding: "uint16-le";
  units: "cm";
  zero_means: "unknown";
  byte_length: number;
  hfov_deg: number;
  ground_y: number;
  /**
   * Row-major 3x4 camera-to-world transform in Three.js world axes (metres).
   *
   * @minItems 12
   * @maxItems 12
   */
  c2w: [number, number, number, number, number, number, number, number, number, number, number, number];
  /**
   * Mean static-region gradient sharpness score used to prioritize crisp keyframes.
   */
  sharpness?: number;
  /**
   * Causal scene classification separating outdoor street corridors from indoor/general spaces.
   */
  scene_type?: "street" | "indoor" | "general";
}
export interface WorldEgo {
  position: Vec3;
  /**
   * Row-major 3x3 camera-to-world rotation matrix in Three.js world axes.
   *
   * @minItems 9
   * @maxItems 9
   */
  rotation: [number, number, number, number, number, number, number, number, number];
  velocity: Vec31;
  /**
   * Estimated camera speed in m/s.
   */
  speed_mps: number;
  /**
   * Smoothed camera yaw rate around world +Y in radians/second for curved ego-path prediction.
   */
  yaw_rate_rps: number;
  motion_state: "init" | "stationary" | "moving" | "cut";
  /**
   * Geometric static-background PnP inlier count for this pose update.
   */
  inliers: number;
  /**
   * Running temporal depth scale factor applied to keep monocular depth consistent across frames.
   */
  depth_scale: number;
  /**
   * Estimated road-surface Y coordinate in world metres near the ego vehicle.
   */
  ground_y: number;
  /**
   * True when visual odometry held a reliable geometric lock; false when tracking degraded and persistent map writes paused.
   */
  tracking_ok?: boolean;
  /**
   * Normalized pose reliability score in [0, 1] combining PnP inlier count, inlier ratio, and reprojection error.
   */
  pose_quality?: number;
  /**
   * Median static PnP reprojection error in input pixels (0 when stationary or initializing).
   */
  reproj_error_px?: number;
  /**
   * Causal scene classification for environment rendering rules.
   */
  scene_type?: "street" | "indoor" | "general";
}
export interface WorldBev {
  /**
   * Square BEV road-texture grid side in cells.
   */
  size: number;
  /**
   * Ground-plane metres per BEV texel.
   */
  cell_m: number;
  /**
   * World X coordinate (metres) of cell column 0.
   */
  origin_x: number;
  /**
   * World Z coordinate (metres) of cell row 0.
   */
  origin_z: number;
  /**
   * Integer cell shift along +X since the previous frame (for incremental GPU texture scroll).
   */
  shift_x: number;
  /**
   * Integer cell shift along +Z since the previous frame (for incremental GPU texture scroll).
   */
  shift_z: number;
}
export interface WorldActor {
  id: number;
  label: "person" | "bicycle" | "car" | "motorcycle" | "bus" | "truck" | "traffic light";
  /**
   * True for movable road users excluded from static memory; false for static landmarks.
   */
  dynamic: boolean;
  confidence: number;
  /**
   * Latest normalized 2D bounding box [x0, y0, x1, y1] in the source frame.
   *
   * @minItems 4
   * @maxItems 4
   */
  box: [number, number, number, number];
  position: Vec32;
  velocity: Vec33;
  /**
   * Heading angle in radians around world +Y (0 faces -Z).
   */
  yaw: number;
  size: Vec34;
  /**
   * Sampled dominant foreground sRGB color [r, g, b] in 0..255.
   *
   * @minItems 3
   * @maxItems 3
   */
  color: [number, number, number];
  /**
   * Heuristic brake/signal glow intensity in [0, 1].
   */
  brake: number;
  /**
   * Predicted near-horizon ego-path conflict score in [0, 1] over the 2.5 s rollout.
   */
  risk: number;
  /**
   * Predicted world [x, z] waypoints at 0.5 s intervals up to 2.5 s ahead (empty for stationary/static actors).
   *
   * @maxItems 6
   */
  future:
    | []
    | [[number, number]]
    | [[number, number], [number, number]]
    | [[number, number], [number, number], [number, number]]
    | [[number, number], [number, number], [number, number], [number, number]]
    | [[number, number], [number, number], [number, number], [number, number], [number, number]]
    | [[number, number], [number, number], [number, number], [number, number], [number, number], [number, number]];
  age: number;
  missed: number;
}
export interface WorldStats {
  active_surfels: number;
  upserted_surfels: number;
  carved_surfels: number;
  window_evicted_surfels: number;
  total_carved: number;
  bev_cells: number;
  dynamic_pixels_gated: number;
  inference_ms: number;
  depth_ms: number;
  detect_ms: number;
  odometry_ms: number;
  integrate_ms: number;
  track_ms: number;
  mesh_ms: number;
  pack_ms: number;
  /**
   * Pixels flagged as moving by camera-motion-compensated photometric residual outside object detector masks.
   */
  residual_motion_pixels?: number;
  /**
   * True when persistent static map fusion was skipped to prevent bad-pose corruption.
   */
  map_frozen?: boolean;
}
export type Ids = string[];

/**
 * vault/<date>/review.json: the end-of-day summary of a review day (04:00 to 04:00 local). Every number comes from code; the words come from a template or a language model whose output passed the validator. Every cited id is a key of evidence.
 */
export interface Review {
  schema: "daycube.review/1";
  date: string;
  zone: string;
  /**
   * draft: written before the review day ended (23:00, or on request); final: after it.
   */
  kind: "draft" | "final";
  made: string;
  window: {
    t0: string;
    t1: string;
  };
  writer: {
    /**
     * template, or the model that wrote the words.
     */
    name: string;
    attempts: number;
    /**
     * Why the validator rejected a model's answer.
     */
    rejected: string[];
  };
  /**
   * Hash of the facts the review was written from: the same facts are never written twice.
   */
  facts: string;
  headline: string;
  /**
   * At most 8 (the writer and its validator hold to it).
   */
  sentences: Cited[];
  numbers: {
    key: string;
    label: string;
    display: string;
    value: number | null;
    evidence: Ids;
  }[];
  categories: {
    name: string;
    seconds: number;
    share: number;
    display: string;
    evidence: Ids;
  }[];
  /**
   * Phone apps by time, from iOS Shortcuts' opened and closed events (share: of the phone time).
   */
  apps?: {
    name: string;
    seconds: number;
    share: number;
    display: string;
    evidence: Ids;
  }[];
  /**
   * Blocks planned in the daily note's Plan section or the calendar files, against what the day was.
   */
  plan?: {
    text: string;
    status: "done" | "partly" | "elsewhere" | "missed";
    from: string;
    to: string;
    source: "note" | "calendar";
    evidence: Ids;
  }[];
  done: {
    text: string;
    kind: "project" | "commits" | "site" | "read";
    evidence: Ids;
  }[];
  /**
   * At most 3, each tied to a number or a category by its key.
   */
  improvements: {
    text: string;
    metric: string;
    evidence: Ids;
  }[];
  tomorrow: {
    text: string;
    kind: "deadline" | "resume" | "hours";
    /**
     * A deadline's date, or date and local time.
     */
    due: string | null;
    evidence: Ids;
  }[];
  evidence: {
    [k: string]: {
      t: string | null;
      until: string | null;
      day: string | null;
      /**
       * timeline (a segment of the day's timeline) or the type of the search unit.
       */
      kind: string;
      text: string;
      fidelity: "known" | "estimated" | "illustrative";
      /**
       * A segment's first records (capture:app:..., place:...), at most 5.
       */
      records?: string[];
    };
  };
  /**
   * What the review could not see: unrecorded sources, known limits of the day's records.
   */
  gaps: string[];
  /**
   * Some of the records behind it are synthetic or sample data.
   */
  illustrative: boolean;
}
export interface Cited {
  text: string;
  /**
   * @minItems 1
   */
  evidence: [string, ...string[]];
}
/**
 * @minItems 3
 * @maxItems 3
 */
export type ReplayVector = [number, number, number];

/**
 * Time-indexed reconstruction from posed RGB and depth. Tiles in grid.png follow frame order in eight columns. R:G is big-endian axial depth in millimetres (zero unavailable). B holds source confidence 0..2 in bits 0..1, full-window corroboration in bit 2 (+4), causal past-only corroboration in bit 3 (+8), and +1-neighbor corroboration in bit 4 (+16).
 */
export interface ScanReplay {
  moment: string;
  revision: string;
  depth_source: "model" | "provided";
  /**
   * Whether upstream camera poses and depth used the full clip (offline) or only causal past inputs.
   */
  reconstruction_scope?: "offline" | "causal";
  /**
   * Bit layout of corroboration flags packed into grid.png blue channel.
   */
  support_encoding?: "offline-bit2" | "prefix-bits234";
  width: number;
  height: number;
  /**
   * @minItems 2
   * @maxItems 80
   */
  frames: [ReplayFrame, ReplayFrame, ...ReplayFrame[]];
}
/**
 * Pose in metres, Y up. Intrinsics are normalized by image width or height. The matching JPEG is the zero-based tile index padded to five digits.
 */
export interface ReplayFrame {
  frame: number;
  /**
   * Suggested camera rise in metres (full-clip smoothed), constrained by corroborated coverage and foreground distance.
   */
  lift_m: number;
  /**
   * Causal camera rise in metres using only frames up to this timestamp (no backward smoothing or future votes).
   */
  causal_lift_m?: number;
  /**
   * Seconds from the first pose.
   */
  t: number;
  position: ReplayVector;
  forward: ReplayVector;
  up: ReplayVector;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}
export interface Skeleton {
  type: "FeatureCollection";
  features: {
    type: "Feature";
    geometry: {
      type: "Point";
      /**
       * @minItems 2
       * @maxItems 2
       */
      coordinates: [unknown, unknown];
    };
    properties: {
      t: string;
      alt_rel?: number | null;
      floor: number | null;
      floor_conf?: number;
      place: string | null;
      x: number | null;
      y: number | null;
      pos_conf: number;
      fidelity: "known" | "estimated" | "illustrative";
      source: string;
    };
  }[];
}
/**
 * One line of vault/<date>/timeline.jsonl: a stretch of the review day (04:00 to 04:00 local) spent in one place doing one kind of thing. Time the computer and phone did not record has no segment.
 */
export interface TimelineSegment {
  t: string;
  until: string;
  where: string;
  doing: string;
  /**
   * At the desk only: coding, studying, ... or other.
   */
  category: string | null;
  project: string | null;
  /**
   * Moment ids of conversations recorded during the segment.
   */
  talk: string[];
  /**
   * Times something else was in front for under 20 s and the segment went on.
   */
  switches: number;
  /**
   * Ids of the records the segment was made from: capture:app:<id>, capture:visit:<id>, capture:away:<id>, capture:media:<id>, place:<id>, event ids.
   *
   * @minItems 1
   */
  evidence: [string, ...string[]];
  source: "pc" | "phone" | "pc+phone";
  /**
   * illustrative: made from synthetic or sample records.
   */
  fidelity: "known" | "estimated" | "illustrative";
  /**
   * How the category was decided; null away from the desk.
   */
  labeled: ("correction" | "rule" | "cache" | "llm" | "none") | null;
  /**
   * At the desk: the window or page in front longest (page:<url> or app:<program>|<title>), the key a correction of just it uses.
   */
  key: string | null;
  /**
   * Its site or app (site:<domain> or app:<program>), the key a correction of all of it uses.
   */
  broad: string | null;
}
export interface Transcript {
  speaker_map: {
    [k: string]: string;
  };
  segments: {
    start: number;
    end: number;
    text: string;
    speaker: string | null;
    words: {
      word: string;
      start: number;
      end: number;
      score?: number;
    }[];
  }[];
}
/**
 * @minItems 2
 * @maxItems 2
 */
export type Segment = [Point, Point];
/**
 * @minItems 2
 * @maxItems 2
 */
export type Point = [number, number];

export interface Venue {
  schema: "daycube.venue/1";
  id: string;
  name: string;
  entrance: {
    lat: number;
    lon: number;
  };
  axis_deg: number;
  floor_height_m: number;
  floors: number;
  levels: {
    index: number;
    walls: Segment[];
    doors: Segment[];
    stairs: [number, number, number, number][];
    rooms: {
      id: string;
      /**
       * @minItems 3
       */
      poly: [Point, Point, Point, ...Point[]];
      kind: string;
    }[];
    graph: {
      nodes: Point[];
      edges: [number, number][];
    };
  }[];
  wifi?: {
    bssid: string;
    x: number;
    y: number;
    floor: number;
    rssi: number;
  }[];
}
export type Shares = {
  name: string;
  seconds: number;
  share: number;
}[];

/**
 * vault/weeks/<YYYY-Www>.json: a week (Monday to Sunday) in numbers, from the days' timelines and reviews. Written once Sunday's review day has ended, and again when a day of the week changes.
 */
export interface Week {
  schema: "daycube.week/1";
  week: string;
  from: string;
  to: string;
  zone: string;
  made: string;
  /**
   * @minItems 7
   * @maxItems 7
   */
  days: [
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    },
    {
      date: string;
      desk_s: number;
      focus: number;
      focus_s: number;
      longest_s: number;
      category: string | null;
      project: string | null;
      phone: number | null;
      pickups: number | null;
      commits: number | null;
      keys: number | null;
      /**
       * The day's review, if it has one.
       */
      review: "draft" | "final" | null;
    }
  ];
  totals: {
    desk_s: number;
    focus: number;
    focus_s: number;
    phone: number | null;
    pickups: number | null;
    commits: number | null;
    keys: number | null;
    days_recorded: number;
  };
  categories: Shares;
  projects: Shares;
  /**
   * The week before, for comparison; null when nothing was recorded then.
   */
  previous: {
    desk_s: number;
    focus: number;
    focus_s: number;
  } | null;
  best_hours: {
    from: string;
    to: string;
    stretches: number;
  } | null;
  next: {
    text: string;
    due: string;
  }[];
}
