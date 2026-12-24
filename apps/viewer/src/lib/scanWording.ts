import type { Job, SceneMesh, SceneSplat } from '@daycube/api-client';

/**
 * What a scan's depth is called. A LiDAR measures it; a plain video's scan (``depth_by: 'model'`` in
 * its ``splat`` and ``mesh`` entries) has a depth model's estimate, which the viewer never names a
 * measurement.
 */
type Depth = Pick<SceneSplat, 'depth_by'> | null | undefined;

/** The point preview's name: "LiDAR points", or "depth-model points" ("Depth-model points" at the
 * start of a line, ``first``). */
export function pointsName(entry: Depth, first = false): string {
  if (entry?.depth_by !== 'model') return 'LiDAR points';
  return first ? 'Depth-model points' : 'depth-model points';
}

/** The scene switch's name for the point preview. */
export function pointsTab(entry: Depth): string {
  return entry?.depth_by === 'model' ? 'Points' : 'LiDAR';
}

/** The day stage's caption of the point preview. */
export function pointsCaption(splat: Pick<SceneSplat, 'depth_by' | 'points'>): string {
  return `${pointsName(splat, true)}, ${splat.points.toLocaleString()}`;
}

/** ", coloured from 87 frames" for a mesh that is coloured from the video's frames; else nothing. */
function framesPhrase(mesh: Pick<SceneMesh, 'frames'>): string {
  const n = mesh.frames?.count;
  return n ? `, coloured from ${n.toLocaleString()} frame${n === 1 ? '' : 's'}` : '';
}

/** What a scan's 3D side says, in a line. */
export function meshSummary(mesh: SceneMesh): string {
  const off = mesh.check?.median_m;
  const from = mesh.depth_by === 'model' ? 'the depth-model points' : 'the LiDAR';
  return `${mesh.triangles.toLocaleString()} triangles` + (off != null ? `, ${(off * 100).toFixed(1)} cm from ${from}` : '') + framesPhrase(mesh);
}

/** The day stage's caption of the mesh. */
export function meshCaption(mesh: Pick<SceneMesh, 'frames' | 'triangles'>): string {
  return `mesh, ${mesh.triangles.toLocaleString()} triangles${framesPhrase(mesh)}`;
}

/** What a scan's 3D scene is, in a line: what is drawn (the trained splat, else the point preview), then a training that is going or failed. A
 *  splat trained once stays drawn while it is trained again (the API does that on its own for one trained with its people: docs/splat.md), so
 *  a training that fails then names the splat, not the points. */
export function splatSummary(splat: SceneSplat): string {
  const trained = splat.training && (splat.status === 'trained' || splat.trained) ? splat.training : null;
  const drawn = trained
    ? `${(splat.splats ?? 0).toLocaleString()} splats, trained in ${Math.round(trained.minutes)} min${trained.psnr_db ? `, ${trained.psnr_db.toFixed(1)} dB on frames it never saw` : ''}`
    : null;
  const reason = (splat.error ?? '').split('\n')[0].slice(0, 80);
  if (splat.status === 'training') return drawn ? `${drawn}; training it again on the GPU` : `${pointsName(splat, true)} now; training the splat on the GPU`;
  if (splat.status === 'failed') return drawn ? `${drawn}; training it again failed (${reason})` : `${pointsName(splat, true)}; training failed (${reason})`;
  return drawn ?? `${splat.points.toLocaleString()} ${pointsName(splat)}; not trained yet`;
}

/** The Imagined badge: "Imagined 66%", the share of the view that a model painted (``painted_share``, 0 to 1). */
export function imaginedBadge(paintedShare: number): string {
  return `Imagined ${Math.round(100 * paintedShare)}%`;
}

/** What the soft sky and ground behind a scan are (``BackdropLayer``): the tooltip of the view's name, which is all that is said of them. */
export const BACKDROP_HINT = "Where nothing was filmed: soft sky and ground in the video's own colours";

/** What a running imagine job is at: "Imagining… 12 of 30" from the count its message ends with, else "Imagining…". */
export function imagineStatus(message: string): string {
  const counted = /(\d+) of (\d+)\s*$/.exec(message);
  return counted ? `Imagining… ${counted[1]} of ${counted[2]}` : 'Imagining…';
}

/** How the message of a track job's last step begins (``api/videos.py``'s ``REPLAYING``): its percentage starts again at 0. */
const PHOTOGRAPHS = 'Making its photographs ready';

/**
 * What a track job says over the 3D (docs/live.md), where the Live / Memory toggle will be: "Live replay · making it · 41%", and in its last step "Live replay · its photographs · 12%"; without a
 * percentage until the job has one; "Live replay · waiting" while it is queued behind a scan; "Live replay failed: <why>" with the
 * job's own words, which the API words for a person; and, with no job (``null``) for a scan that can have a track, "Live replay not made".
 */
export function trackStatus(job: Pick<Job, 'status' | 'message' | 'pct'> | null): string {
  if (job === null) return 'Live replay not made';
  if (job.status === 'failed') return `Live replay failed: ${job.message}`;
  if (job.status === 'queued') return 'Live replay · waiting';
  const pct = Math.round(job.pct ?? 0);
  const doing = `Live replay · ${job.message.startsWith(PHOTOGRAPHS) ? 'its photographs' : 'making it'}`;
  return pct > 0 ? `${doing} · ${pct}%` : doing;
}
