# The Imagined layer: what a model painted where the video saw nothing

After a video's world is built, a diffusion model paints on the GPU, in the background and minutes
later, what the video never saw (the server side is in [splat.md](splat.md)). The owner's rule
(request 44): **a generated view never plays as the memory.** Whatever a model drew is in an Imagined
layer, with a badge, and a real frame wins wherever there is one. This page is what the viewer does
with it, in the Mesh view of a scan, on the day's stage and in the moment's dialog alike, and with the
imagined part of a trained splat in the Splat view ([The imagined world](#the-imagined-world-in-the-splat-view)).

**It is off until the person switches it on.** Measured on the simulated walk (request 82), what the painter draws is further
from the truth than the video's own sky and ground colours (9.6 dB against 14.2 on the part no frame saw), so those stand there
([live.md](live.md#the-backdrop)) and the painting is there to be asked for. The switch is one choice for every view
(`lib/imaginedSetting.ts`), kept in this browser's local storage (`daycube.imagined.v1`); where storage is blocked or empty it is
off, and a choice then holds for the visit. While it is off, nothing of the layer is drawn, no badge shows, and neither
`points.bin` nor `imagined.splat` is asked for.

## What the person sees

- **While it paints**, a small status in the Mesh view's top right corner: "Imagining… 12 of 30", the
  step the job is at. Nothing while the job is only queued behind other scans.
- **When it is done** two things come into that corner, without the view being rebuilt: a switch (a sparkle
  icon, "Show what the video never saw (imagined)"), off unless the person has it on, and a button (a clapperboard
  icon, "Play the imagined fly-through").
- **The switch** on, the points are fetched and drawn, with the badge "Imagined 66%" (the share of the fly-through's
  picture that is painted) beside it; off, both go. It is the same switch in every view, and is remembered.
- **The fly-through** opens `chase.mp4` in a dialog with the browser's own player: five seconds from behind
  the camera, with the badge burned into its picture, and under it "Painted by a model where the video saw
  nothing". Escape closes the clip and leaves the moment's dialog under it.
- **A moment with no layer** shows none of this: no switch, no badge, no button.

## The rule: real frames win, and the mesh is in front

Each point is a disc as wide as its voxel (`voxel_m`, in the world's metres: it grows as the viewer comes
near), in the colour the model painted, unlit. The points are drawn after the mesh and test their depth
against it. A point lies on a surface of the mesh, so it would fight that surface for the pixel; the vertex
shader (`lib/imaginedLayer.ts`) moves each one `PULL_BACK_VOXELS` = 1 voxel away from the viewer along the
viewer's own ray, which changes the depth it is tested at and not where it is drawn. Wherever the mesh is
drawn its pixels win. Where is the mesh drawn, then?

- **Where a frame covers it.** A mesh made with frames is coloured from the active ones
  (`lib/frameTexturing.ts`). A spot some active frame covers is drawn, in that frame's colour: it hides what is
  painted behind it. This is the real frames winning.
- **Where no frame covers it**, while the layer is shown, the mesh is not drawn: its fragment is discarded and
  the points behind it show. "No frame covers it" is the shader's own test: every active frame's weight at the
  spot is zero (the frame does not see it, or it is outside the picture, or behind the border's fade). The
  mesh's vertex colours are only its fallback there, and are what a spot has when the layer is off.
  - The switch off, and a moment with no layer, leave the mesh exactly as it was: the same pixels
    (`window.__mesh.imagined` is 0 and the shader's flag is 0).
  - The flag is held until every active frame's picture is in. A frame whose picture is still coming covers
    nothing yet, and the mesh would be holes where it is about to be drawn.
  - Where no point is painted behind a spot that no frame covers, it is the background: with the layer on, the
    mesh does not show its vertex-coloured fallback.
- **A mesh with no frames** (a scan whose frames were not kept) has no notion of cover; its vertex colours are
  all it has, it is always drawn, and the points behind it show only where it is not.

The pull-back keeps the mesh in front of its own points where it is drawn:

- One voxel because a point is within half a voxel of its surface and its disc is a voxel across: the
  surface under the disc's far rim is deeper than under its middle by half a voxel over the tangent of the
  angle between the ray and the surface. A voxel keeps the mesh in front over the whole disc for rays 27
  degrees or more off the surface. Half a voxel left slivers of every disc over the mesh in the end-to-end
  test's 37 degree view (1,746 pixels of a patch that had to show none; none with one voxel, 15,584 with no
  pull back at all).
- Shallower than 27 degrees a sliver of a disc can show over the mesh. The points carry no normals to tell
  the surface's tilt (16 bytes a point: position, colour, a pad byte).

## The contract

The moment endpoint's answer has `imagined`, a layer or null:

```json
{"points": "imagined/points.bin", "count": 18432, "voxel_m": 0.04,
 "chase": "imagined/chase.mp4", "painted_share": 0.662, "made": "2026-11-28T10:00:00+00:00"}
```

- `points` and `chase` are served as the vault's files. A name with no leading slash is in the moment's
  folder (`DaycubeClient.moment` makes it `/api/vault/{date}/moments/{id}/imagined/points.bin`); a path
  that starts with a slash, or a full URL, is used as it is.
- `painted_share` is the share of the fly-through's picture that is painted, from 0 to 1; the badge shows it
  as a whole percent.
- `points.bin` is `count` records of 16 bytes, little-endian: x, y, z as float32 in the mesh's frame (the
  frame of `scene.glb`), then r, g, b as uint8 (sRGB, as painted), then a pad byte. `parseImaginedPoints`
  (`lib/imaginedPoints.ts`, unit-tested) reads it, and refuses a file that is not exactly `count` records
  long: a short one was cut off, and is not drawn half.
- `GET /api/jobs?kind=imagine&moment=ID` is the latest imagine job of the moment (`status`, `message`, `pct`,
  `total`: the job the viewer knows), or none.

## Painting in progress

`useImagineJob` asks for the job when the Mesh view is ready and every 2 s while it is queued or running.
It stops at the first answer with no job, at a job that ended, and when the view is left. When a job that
was going completes, the moment is read again, once, and only its `imagined` is taken from the answer: the
rest of what the view holds keeps its identity, so the mesh is not rebuilt. A job that fails shows nothing.
The count in "k of N" is the one the job's message ends with (`step 12 of 30`).

## For the tests

In development builds `window.__mesh.imagined` is the number of points drawn now: all of them, or 0 while
the switch is off or no layer is in. `apps/viewer/e2e/imagined.spec.ts` serves the moment, the layer's files
and the job from mocks, and reads the canvas: off at first with no file asked for, on by the switch, remembered by a page
opened again, one choice for the Splat view, the Mesh view and the day's stage, and off where storage throws
(`apps/viewer/tests/imagined-setting.test.mjs` has the choice alone). With no frames: a patch past the mesh's edge is in its painted colour, a patch on
the ground has no pixel showing, a patch above the ground shows over it. With frames: the same patch on the
ground shows its painted colour where no frame covers it and the frame's colour where one does, and the
switch off draws the same pixels as a moment with no layer.

## The imagined world in the Splat view

A training that used painted views (not done by default since they were measured farther from the truth than no paint at all:
[splat.md](splat.md) and [imagined-server.md](imagined-server.md)) writes the splats that no real frame saw in a file of their own,
beside the place's: `splat/imagined.splat`, in the same format as `splat/scene.splat`. `scene.json` says so:

```json
"splat": {"trained": "splat/scene.splat", "...": "...",
          "imagined": {"file": "splat/imagined.splat", "splats": 1200, "share": 0.41, "views": 81,
                       "painter": {"sampler": "rcm", "steps": 4}},
          "training": {"...": "...", "imagined_views": 81}}
```

- **Drawn with the place, once switched on.** The Splat view of the trained splat then loads the file, after the place is
  drawn, as a second Spark mesh in the place's own pass: one Spark renderer sorts the two together and holds them to one
  splat budget (the budget counts the part while it is shown). A part whose file cannot be had is left out,
  and the place stays.
- **The badge** "Imagined 41%" (`share` as a whole percent, the same words as the Mesh view's) is in the view's
  top right corner while the part is drawn, with the line that says which GPU draws when there is one.
- **The switch** is the Mesh view's, and the same choice: the sparkle, "Show what the video never saw (imagined)". Off,
  the part is hidden and the badge goes. The scan's dialog has it; the day's stage has no switch, and draws the part,
  with its badge, only while the choice is on.
- **Live's present is drawn over both**, in the view's overlay pass, as it is over the place
  ([live.md](live.md#present-splats)).
- **An entry that cannot be shown is not drawn**: none; one of no splats (nothing to draw, and so no badge); one
  with no file, no count of splats or no `share` from 0 to 1 (`lib/splatImagined.ts`, `scripts/splat-imagined.test.mjs`).
  The entry's type is `SceneSplatImagined` in `packages/api-client`, with `training.imagined_views`, `masked` and
  `masked_share` beside it; `scene.json` reaches the viewer unparsed, so these checks stay. Nothing a model drew is
  drawn without its badge's number. A trained splat without the entry draws exactly what it drew before there was
  one: no file asked for, no switch, no badge, the same pixels.
- `window.__splat.imaginedDrawn` (development builds) is the number of imagined splats drawn now: all of them,
  or 0 while switched off or not in.

`apps/viewer/e2e/imagined.spec.ts` ("the imagined part of a trained splat") serves the scan of
`fixtures/present.ts` with a cyan patch as its imagined part and reads the canvas: the view opens without the patch and
asks for no file; the switch draws the patch with its badge, takes it away and brings it back; in Live the frame's wall is
drawn over it; with the switch off the picture is, pixel for pixel, that of the same splat with no entry; an entry with no
share, and one of no splats, show nothing and ask for no file; switched on in the dialog, the patch is on the day's stage
with its badge and no switch, and there after a reload.

## Not done

- A later real frame does not take points away from the file: where it covers a spot, the frame is drawn over
  the points there (as the server says, v1), and the points stay in `points.bin`.
- A mesh with no frames keeps its vertex colours over the points; only a mesh with frames lets them show.
- With the layer on and no frame covering the view at all, the mesh is not drawn: only the points and what is
  behind them are. The switch brings the mesh back.
- Points with no mesh hit, such as the sky, are only in the clip.
- The LiDAR points view has no Imagined layer. The Splat view draws a trained splat's imagined part, not the
  Mesh view's points or its fly-through button.
- Polling ends with the job. A job queued after the view opened (a drop preempted the painting and it was
  queued again) is not seen until the view is opened again.
