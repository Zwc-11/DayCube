# The live world: a dropped video, in 3D, as it is made

A video becomes a world in minutes. The viewer does not wait for them: it draws what the scan has so
far, from the first second, and the picture grows as the scan does. The owner's target: the first 3D
view in 3 s from the drop, then it grows. The server side is in [splat.md](splat.md) and
[api.md](api.md); this page is what the viewer does with it.

## What the person sees

- **A way in.** Dropping a video on the window, or the film icon in the notes page's top bar ("Make a world
  from a video", an icon and nothing else), which opens a file chooser for one video. Both go through
  `useScanVideos` in `components/shell/VideoDrop.tsx`: from there on they are the same scan. The overlay
  and the chip are as they were.
- **At once.** A view over the whole window, under the chips: the video's own first frame, decoded in
  the page from the file (a `<video>` at 0 s, no server), as a picture hanging in front of the camera.
  It is not 3D and does not count as the first 3D view. A video the browser cannot decode has no picture:
  the view is there, dark, until the first sheet.
- **The first depth sheet.** The server publishes the video's frame 0 with its depth right after the
  upload. It replaces the picture: the picture made into relief, seen from a little behind and above the
  camera that took it, with a slow turn that shows the depth.
- **It grows.** About every second the server publishes the keyframes so far, in one frame of reference.
  Each is a sheet; the first frame's sheet is replaced by them, and the view fills as the camera path does.
- **Looking around.** Dragging orbits, the wheel zooms. The slow turn stops at the first touch, and the
  camera is not moved again after it.
- **A badge**, "Live · depth estimate": the depth is a model's estimate, never called LiDAR.
- **The end.** When the job completes the view closes and the viewer opens the scan's moment, as before; when
  it fails the view closes and the chip says why. The cross hides the view and leaves the scan alone.

## The contract

All under `/api`. The viewer sends the vault token on every one (`seen` needs it), and fetches the files itself
rather than through `<img>`, which cannot carry it. Frames are a job's, and only a video scan's job has them.

| Method | Route | Answer |
| --- | --- | --- |
| GET | `/jobs/{id}/live` | `{version, stage, frames}`. Version 0 and stage `none`: nothing yet. 404: the job is unknown, or has ended and its live files are gone |
| GET | `/jobs/{id}/live/{name}` | A frame's file: `image/jpeg`, or `.f16` (below) |
| POST | `/jobs/{id}/seen` | Body `{"first_3d_ms": number}`: 204 |
| GET | `/jobs/{id}` | `timeline` (`received_ms`, `first_live_ms`, `first_window_ms`, `complete_ms`, `first_3d_ms`) and `device`. The viewer shows none of it |

`stage` is `first` (one frame: the video's frame 0, with an identity camera) or `windows` (every
keyframe so far, in one frame of reference: the first frame's entry is gone). A frame:

```json
{"key": "k003", "index": 3, "t": 4.5,
 "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
 "c2w": [[…4 x 4, rows…]],
 "image": {"name": "k003.jpg", "w": 640, "h": 360}, "depth": {"name": "k003.f16", "w": 256, "h": 144}}
```

- `K` is at the picture's size; `c2w` takes the camera to the live frame of reference, in OpenCV axes (x right,
  y down, z forward). Both are nested rows, as NumPy's `tolist` writes them.
- `.f16` is the depth along the camera's z: little-endian half-floats, row-major, `h` rows of `w`
  (at most 256 columns). It is in the live frame's unit, which is the depth model's and not metres. 0 is
  unknown.
- A `key` is stable: a frame already fetched is not fetched or built again, whatever later answers list.

## From a frame to a sheet (`lib/liveSheet.ts`, pure and tested)

- **A vertex for each depth sample**, on its pixel's ray: `x = (u - cx) / fx * d`, `y = (v - cy) / fy * d`,
  `z = d`, with `(u, v)` the pixel's centre and `K` scaled from the picture's size to the depth's. These
  are in the camera's own frame, so a plane at depth 2 has `z = 2`.
- **Placed by `c2w`**, with both the world and the camera flipped in y and z from OpenCV's to three.js's
  (y up, a camera looks along -z): a camera with an identity `c2w` is three.js's default camera.
- **Triangles** are two to a quad of four samples, and are dropped where the depth jumps: a step of log
  depth of `EDGE = 0.06` or more between any two of a triangle's samples. That is the server's rule for a
  silhouette (`EDGE` and `edges` in `videoscan/join.py`). A triangle with an unknown (0, NaN or infinite)
  sample is dropped too.
- **Textured** with the frame's JPEG, UVs at pixel centres, unlit, seen from both sides.

## The camera (`components/live/LiveScene.tsx`)

- It starts at the first frame's camera, pulled back by 0.4 and up by 0.2 of that frame's median depth,
  looking at the point of that depth on its axis (`startView`): the whole picture in view, and 8 degrees
  over its own ray, where one picture's relief already reads as depth.
- It is fitted again when the stage changes (the windows' frame and unit are not the first frame's), unless
  the person has already taken it. The clip planes follow the same depth, since the unit is not metres.
- The turn is one revolution a minute (OrbitControls' speed 1), and begins with the first sheet.

## The latency

The latency that counts is from the drop, or the choice of a file, to the first 3D frame drawn.

- **Start:** `performance.now()` in the drop's or the chooser's handler.
- **End:** the first animation frame after a frame was rendered with a depth sheet in the scene. The picture
  of the video is not a depth sheet.
- **Told once per job** to `POST /jobs/{id}/seen` as `first_3d_ms`, which puts it in the job's timeline and,
  at the end, in the vault's `logs/scans.jsonl`.
- **For tests:** `window.__live = {firstMs, frames, stage}`, in every build: when the first sheet was drawn
  (null until then), the sheets in the scene, and the server's stage. Nothing else is in it.
- **The viewer's part of the budget** is the poll (`LIVE_POLL_MS = 250`, so 125 ms on average), the fetch of
  the picture and depth, building the sheet, and a frame. `apps/viewer/e2e/live-world.spec.ts` measures it with
  the API mocked, on two CPU cores with software rendering and the live view's code not yet loaded: 700 to
  1330 ms in the runs recorded (it prints `first_3d_ms` and attaches it to the test). The server's part (the
  upload, the first model call) is in the job's timeline.
- The live view's code (three.js) is fetched when a file is first dragged over the window or the icon is reached,
  so that it is there when the video is.

## The track

The track is the video as it was, a frame at a time, in the scan's own 3D: every frame of the video at `LIVE_FPS` with
its picture, its depth in metres, its camera and a mask of what moves in it. The memory layer (points and mesh) has
what moved taken out of it; the track is where it is. Code: `ingest/videoscan/track.py` (the frames), `movers.py` (the
mask), `trackjob.py` (the job). The viewer's side is [S19's](#where-it-lives).

**What moves.** A pixel is a mover when views taken at least `MOVER_GAP_S` (1.0 s) away look straight through the place
it puts in the world (the free-space test): a view looks through when its own surface is behind the place by more than
`MOVER_BEHIND` (2.0) of the pair's spreads and by at least `MOVER_BEHIND_M` (1.0 m); the share of the views that see the place
that look through it is at least `MOVER_SHARE` (0.5), and at least `MOVER_MIN_VIEWS` (2) do; a view whose own nearer surface
hides the place says nothing. Only places nearer than `MOVER_REACH_M` (7 m) are asked, the nearest `MOVER_VIEWS` (32) views
are asked, the marks are opened by `MOVER_OPEN` (2 px at 256 columns: specks go) and grown by `MOVER_GROW` (2 px at 256
columns). A person who stands where they are for the whole clip is not a mover: every view agrees. Why the limits, and what
they cost: [the free-space test on a static scene](#the-free-space-test-on-a-static-scene). Measured on the synthetic hall of
`tests/moving_room.py` (a box that stays, a walker crossing in 3 s of 8, 12 keyframes, the stand-in's depth almost exact):
78% of the walker's pixels (97% before the limits), none of the others marked away from a silhouette (2.1% before); a person
who stays: none of their pixels. Cost: about 98 ms a view at 504 x 378; the 57 keyframes of the real walk take 8.8 s and the 93 of
TUM 16 s through `movers.movers`, on 2 cores. A person model's masks are joined to this test's, so that a person is a mover
whether they move or not: [People are movers](#people-are-movers).

**Frames.** A frame at a keyframe's time is the keyframe: the capture's pose, its settled depth and its stored mask (the
free-space test's with the people's joined). The
others are put through the pose model in windows of two keyframes and up to `CHUNK` (4) pictures between them (the first two
or last two keyframes for the pictures before and after them), and laid on the world through those two keyframes: the scale
from the median ratio of the depths they share, then the rotation and place from the two cameras (`track.lay`, as
`join.join` lays a window on the one before). The pose is in exactly the frame of `splat/cameras.json`. `t` is seconds into the
video; `cameras.json`'s `t` is from the first keyframe, so the two differ by that keyframe's time. Depth past the capture's
`reach_m` is 0. The mask of such a frame is the free-space test's joined to the people the person model finds in its picture
(below), where the capture was made with one.

| Constant | Value | Source |
| --- | --- | --- |
| `LIVE_FPS` | 10 | the reference's temporal fusion runs at 10 Hz; one depth call took 0.043 s on an RTX 5070 (request 74) |
| `LIVE_FPS_CPU` | 2 | a window of 6 takes about 25 s on a processor (request 65): 10 a second would add about 25 min to 23 s of video, 2 about 5 |
| `HISTORY_S` | 3.0 | the reference's slider, "now plus the last 3 s"; the viewer offers 0 to this |

**Files**, in `moments/<id>/track/` (the `Live` folder of `live.py` with a mask and a stage of its own):

- `fNNNNNN.jpg`: the picture, `keyframes.SIDE` px on the long side; `fNNNNNN.f16`: depth in metres along the camera's z,
  little-endian float16, row-major, thinned by `live.thin` to at most `LIVE_DEPTH_W` columns, 0 where unknown;
  `fNNNNNN.u8`: one byte a pixel at the depth's size, 1 = mover.
- `frames.json`: `{"version": 1, "stage": "track", "fps", "history_s", "frames": [{"key", "index", "t", "keyframe", "K", "c2w"
  (4 x 4, OpenCV axes), "image": {"file", "w", "h"}, "depth": {...}, "mask": {...}}]}`, every number finite, in time order,
  written after every window.
- `scene.json` has `"track": {"frames": "track/frames.json", "fps", "count", "movers_share", "seconds", "device", "video"}`;
  `video` is the dropped video, kept as `original.<ext>` (`ingest/videoscan/original.py`, copied as it was, not encoded
  again, because the copy in the inbox goes when the scan ends; `video.mp4` is the keyframes alone). `GET /moment/{id}`
  returns the same as `track` (null without one, or when the index does not parse or holds another count; `video` null if the
  file is gone), and `GET /vault/{date}/...` serves the index (the only `.json` it serves), `.f16` and `.u8` as
  `application/octet-stream` and the video with its media type and byte ranges. Deleting a span that holds the recording
  removes its folder whole, the video and the track with it (`forget.py`).

**The job.** After a video scan files its world, a `track` job is queued for the moment (`Jobs.admit_track`): behind every
scan waiting and before any painting (the painter takes the depth models off the card). It runs on a GPU at `LIVE_FPS` and on a
processor at `LIVE_FPS_CPU`. A dropped video wins: the job stops between two windows and is queued again behind it. Its frames
are kept; the next run goes on from them when it runs at the same rate and picture size, and otherwise starts over (its log says which: "track: going on from frame N" or "starting over"). Its message is "Making it play with the video k of N" (windows).
Its result and its line in `logs/scans.jsonl` (`kind: "track"`) hold `seconds`, `frames`, `device`, `movers_share`, `fps` and
`preempted`; the scan's own line has `movers_share` too. `GET /jobs?kind=track&moment=ID` finds it.

**A track that failed is made again when it is asked, and not before.** The job's failure is its `failed` status and a message
for a person ("The depth models stopped"); `warm.Depth` starts a dead worker again at its next call, so the API is fine, but
nothing queues the track again: not a start of the API (a failure that repeats, a model that cannot run on this machine, would
spend the card at every start) and not the failure itself. `POST /moment/{id}/track?date=` queues it (`videos.track_later`,
the function the scan itself calls, so there is one way to queue a track): the job already queued or running if there is one,
else a new one; 409 for a scan with no video kept and for one whose track is made. The viewer asks it of a person's click
(`Try again` after a failure, `Make it` where there is no job, below).

**The viewer follows the job, and offers to make the track.** `GET /moment/{id}` says `track_possible` (`trackjob.wanted`: a depth
model's capture and its kept video; a few `stat`s and one small JSON read). For a scan with `track_possible` true and no `track`, a
recorded moment's dialog (`RecordedMomentModal`) asks `GET /jobs?kind=track&moment=ID` at once and every `TRACK_POLL_MS` (2 s)
while the job is queued or running (`lib/useTrackJob.ts`, as `useImagineJob` does for a painting). Where the Live / Memory toggle will
be it says:

- queued or running: `Live replay · making it · 41%` (`waiting` while the job is queued behind a scan); Memory shows meanwhile;
- failed: `Live replay failed: <its message>` with `Try again`;
- no job at all (the API has restarted, since its jobs are in memory, or the scan was made before tracks were queued):
  `Live replay not made` with `Make it`. This is the same ask as `Try again` (`POST /moment/{id}/track?date=`), and its job is
  followed the same way. It is a person's click: a start of the API still queues nothing, so a failure that repeats cannot spend the
  card on its own;
- complete, a moment that has its `track`, `track_possible` false or absent (a LiDAR scan, a capture whose video was not kept, an older
  API), a jobs route that does not answer: nothing, and for the three that are known before asking, no request to the jobs route.

`Try again` and `Make it` show another error (no token, a 409 that the scan has no video) beside the button; a 409 "already made"
reads the moment again. When a job that was going completes, the moment's `track` is read again and the toggle, the history slider and
Live appear without reopening it (Live is the layer, as for a moment opened with a track).

## The free-space test on a static scene

S18e. The test as it was (16 views, a view looks through at `rel < -tol`, no reach, no opening) marked 11 to 15% of three
captures in which nothing moves, so every marked pixel was false, and CI's town scan lost 8.6% of its mesh triangles to it.
Cause, measured on the same captures over the pairs of views that `settle.sight` compares: the depth model's (Depth
Anything 3's) answers for a static place disagree between views. A pair's spread (1.4826 x the median absolute deviation of
`rel`) has a median of 0.019 (town), 0.022 (TUM), 0.054 (truck); only 77, 80 and 80% of the places both views see are within
the pair's `tol` (3 spreads; a Gaussian would be 99.7%); 5.1 to 5.8% are further behind than `tol` (the other side: 15 to
17%). The error is a scale of a window's own and patches of a picture that the model gets wrong, so the same wrong answer comes
from every view of a window: asking for a larger share (`MOVER_SHARE` 1.0) still left 5 to 8%.

**The sweep** (scripts outside the repo; a vote's evidence cached per view and the settings tried
on it, 14,580 and then 4,608 settings over `MOVER_GAP_S`, views, behind-margin, behind-metres, reach, share, minimum views and
opening, on the three captures; the hall; the real walk's keyframes). Share of all keyframes' pixels marked, nothing moves:

| Setting | Town | TUM | Truck |
| --- | --- | --- | --- |
| As it was | 15.0% | 11.6% | 13.8% |
| `MOVER_MIN_VIEWS` 8 alone | 2.7% | 1.3% | 2.2% |
| reach 5 m alone | 0.5% | 11.0% | 6.4% |
| opening 2 alone | 6.4% | 5.2% | 5.9% |
| `MOVER_SHARE` 1.0 alone | 8.1% | 5.3% | 6.2% |
| **Chosen** (below), the sweep's evidence | 0.2% | 1.0% | 0.8% |
| **Chosen**, through `movers.movers` as shipped | 0.17% | 1.0% | 0.8% |

No single knob gets all three under `STATIC_FALSE_MAX` (2%); many combinations do, and the region is broad. Chosen:
views 32, `MOVER_BEHIND` 2.0, `MOVER_BEHIND_M` 1.0, `MOVER_REACH_M` 7.0, `MOVER_OPEN` 2; `MOVER_GAP_S`, `MOVER_SHARE`,
`MOVER_MIN_VIEWS` as they were. Each addresses a source: reach the far field (the false share beyond 7 m was 4.6 to 27%,
at most 1.3% with the chosen setting; 97% of his people's pixels are nearer than 7 m), the behind-margin and metres the small
absolute disagreement at close range (TUM), the opening the specks, more views more evidence. One knob changed from the leading
setting of the sweep (opening 1 then): 16 views, truck 2.4%; behind 1.5, TUM 1.6%; behind-metres 0.5, TUM 2.3%; reach 15 m,
truck 2.6%; no opening, TUM 2.6% and truck 2.8%; 48 or 64 views, fewer of the man ahead found (0.32 and 0.30 against 0.43).

**Rule (a) of the spec holds**: a setting keeps all three under 2% with useful recall, so the geometric masks still cut the
memory, and `people` stays its own mask joined to them (`people.union`); the switch for rule (b) (the geometric test no
longer cuts the memory, only the people do) is leaving `movers.movers` out of the union in `run.convert`.

**What it costs in recall** (the person model's masks of his 57 keyframes as labels, away from silhouettes; the hall):

| | As it was | Chosen |
| --- | --- | --- |
| The real walk, pixels marked by the test alone | 10.75% | 7.93% |
| The real walk, with the people (`movers_share`) | 27.6% | 26.4% |
| The man ahead (28 frames): share of his pixels the test finds | 0.41 | 0.40 |
| Hall, the walker's pixels | 0.97 | 0.78 |
| Hall, false away from a silhouette | 2.1% | 0.0% |
| S19d's spots A to E (37 painting frames, share 0.3 or more): masked by the test alone | 9 | 6 |
| The same, with the people | 30 | 30 |

What the memory leaves out of the three static captures, through `movers.movers` (the people model was not run on them):

| | Town | TUM | Truck |
| --- | --- | --- | --- |
| As it was | 14.96% | 11.55% | 13.85% |
| Now | 0.17% | 1.00% | 0.80% |
| Keyframes over 2% | 0 of 16 | 15 of 93 | 10 of 87 |

**Not settled.** The held-out captures (the same scenes at other sampling or with another model) are not independent scenes:
the largest at the chosen setting was 1.3%, and one, truck at a coarser step, 2.0% with opening 1. There are three scenes
and one video with people; no real movers other than the real walk and the hall. The track's pictures between keyframes
(`movers.mover_mask`) take the same test but were not measured on the static captures. The stand-in of the test
(`moving_room.DA3`) is symmetric where the real tails are not; its seeds range from 0.7 to 2.7% marked, so the bound is met
with little margin there (the seed of the test, 7, gives 0.7%; the old settings 4.7%).

## People are movers

The free-space test marks a pixel only when views at least `MOVER_GAP_S` away look through it, so it misses a person where
the floor behind them is as near as its tolerance (lower legs and shoes), a person who is in the way of every view that could
look through them (the man who stays just ahead of the camera), and a person who stands still. On the 23.5 s concourse walk (57
keyframes, request 75) that left 9 keyframes with no mask at all, and those people were painted on the memory mesh's floor, two
of them fused into its geometry. A person is not part of a place, so a person model's masks are added: **movers = the free-space
test's pixels and the people's.** (`videoscan/people.py`; the model's side is `items/poses.py`.)

**The model.** RF-DETR-Seg Medium (Roboflow; `rfdetr` 1.12.1), instance segmentation, class `person` only, in the poses
environment. It runs in the same warm worker as the depth models (`warm.Depth.people`, a `people <name>` request of
`poses.py --serve`; one process, one card, and a request that fails answers with its error and leaves the depth models as they
were). It is loaded at the first request and not at the start, so the warm-up and the start of a scan without people are as
they were; it is about 0.75 GB resident on a processor (measured). A scan never downloads it: the weights are fetched by the
pack's install (`poses.py --fetch`, 136 MiB, `PEOPLE_BYTES`).

| Constant | Value | Source |
| --- | --- | --- |
| `PEOPLE_MODEL` | `rf-detr-seg-medium` | the size, below |
| `PEOPLE_SCORE` | 0.3 | the man ahead, 28 keyframes: at 0.3 Medium covers 0.972 or more of his pixels in every frame, at the package's default 0.5 as little as 0.745 in one (head and neck close to the lens); the 0.3 to 0.5 band adds 0.1 to 4.5% of a picture, far or edge-cut people |
| `PEOPLE_GROW` | 3 px at `LIVE_DEPTH_W` (256) columns, 5 at 378 (`movers.band`) | 79 people of the 57 keyframes: the depth map is blended at a person's edge, and the share of the pixels just outside the mask that the depth gave a depth nearer the person's than the background's was 60, 48, 42, 39, 36% at 1 to 5 px out of 378 columns and 34% (the floor's own slope) from 8 on |
| `FIT_SHARE` | 0.5 | a cell of a smaller map is set when a majority of the picture pixels it covers are |
| `BATCH` | 6 | `join.WINDOW`: one answer is 6 pictures of masks, a byte a pixel |

**Size, by measurement** on this walk (57 keyframes, 480 x 640 pictures, a processor with 2 threads, the three sizes taken in
turn on the same pictures while another job used the machine, so the seconds are the ones of that comparison):

| Size | Seconds a picture (fewest / median) | Man ahead, 28 frames, at score 0.3 | Weights | Mask AP, COCO (Roboflow) |
| --- | --- | --- | --- | --- |
| Nano | 0.23 / 0.25 | mean 0.943, 26 of 28 at 0.9 or more, one at 0 | 134,545,398 B | 40.3 |
| Small | 0.32 / 0.36 | mean 0.914, 26 of 28, two at 0 | 135,042,342 B | 43.1 |
| **Medium** | 0.43 / 0.47 | mean 0.986, **28 of 28**, fewest 0.972 | 143,024,058 B | 45.3 |

Nano finds none of the man in keyframe 41 and 0.83 of him in 42; Small finds none of him in 41 and in 44. Medium is the
largest size whose licence allows it here (the detection-only XL and 2XL sizes are under Roboflow's PML 1.0 and are not used,
nor is anything AGPL). It costs 0.2 s a picture more than Nano on a processor, which a scan of about a hundred pictures does
not feel, and it is the only one that finds all of the man. The seconds of the chosen size alone, on the 57 keyframes in
turn (`poses.PEOPLE_MODEL` through `warm`'s worker code): 0.42 s of wall time and 0.82 s of processor time a picture
(23.8 s for the 57), 0.38 s at the fewest; on one thread 0.69 s. A track on a processor (`LIVE_FPS_CPU`, 2 a second) adds
about 0.8 s for each second of video.

**The RTX 5070, estimated and not measured** (no GPU here): Medium takes 74.6 GFLOPs a picture (35.7 M parameters, 432 x 432 input;
`torch.utils.flop_counter` on one forward pass), and an RTX 5070 has 30.9 TFLOPS in FP32 (NVIDIA's specification). A transformer
detector at 10 to 25% of that does a picture in 10 to 25 ms. Roboflow's own figure for Medium is 5.9 ms on a T4 with TensorRT in
FP16 (its benchmarks page). So the 57 keyframes take about 1 s and a 235-frame track (23.5 s at `LIVE_FPS`, 10) 2.4 to 6 s,
before the masks are cut to the pictures' size.

**What a scan does with it.** In the MOVING step (`run.convert`) the pictures are asked of `people.find`, `BATCH` at a time, and
each mask is fitted to the depth map (`people.fit`), grown by `PEOPLE_GROW` and joined to the free-space test's
(`people.union`): the union is what `capture/movers/` holds, so the points, the mesh's fusion, the pose check and
`mesh/frames/*.mover.png` skip people with no change of their own. The bar does not move for it (no step count of its own).
`capture.json` has `movers_share` (the union's share of the keyframes' pixels), `people_share` (the model's alone) and `people`
(`{"model", "version", "score", "grow"}`). The track (`track.build`) joins the people it finds in the pictures between the
keyframes to each frame's free-space mask, and the keyframes' frames take the capture's masks, so the two agree.

**Where the model is missing or fails** (no weights, no package, an error, an answer of the wrong size): the scan goes on with
the free-space masks alone, writes one line ("people: not found, the free-space masks alone (reason)"), and `capture.json` has
`"people": null` and `"people_share": null`. None of the people found so far is kept, so that the masks of a scan are one thing
or the other. A track of a capture whose `people` is null does not use the model either (one line), so that its frames agree
with the keyframes and with the memory layer that had none; a model that fails in the middle of a track costs one line and the
free-space masks for the frames after it. A scan or a track never fails because of it.

**Measured on a real walk** (a 23.5 s phone video of a busy concourse, not in the repo: its 57 keyframes, through the
worker's own code, the masks then joined and unioned by `people.find` and `people.union`):

| | Before (free-space test) | Now (union) |
| --- | --- | --- |
| Share of the keyframes' pixels that are movers (`movers_share`) | 0.1075 | 0.2757 (the people's alone, `people_share`: 0.2472) |
| Keyframes with no mask | 9 of 57 (22, 24, 25, 26, 27, 39, 40, 51, 52) | 0, and each of the 9 has people in it (0.13 to 0.41 of the picture) |
| The man ahead (28 of the 57): share of his pixels masked | mean 0.41; 0.5 or more in 12 frames, 0.9 or more in 3; no mask at all in 4 | mean 0.999; 0.9 or more in 28; fewest 0.989 |
| The woman who stands (keyframes 49 to 53) | mean 0.05; 0 of 5 at 0.5 | 5 of 5 at 1.00 |

The man's and the woman's pixels are the largest connected part of the union of the three sizes' masks at 0.3 in each of those
frames (there is no hand-made truth for this video), so "masked" is the share of those pixels that the final mask covers.

S19d's five shapes: the frames that paint each spot on the memory mesh (its probe files, with a share of 0.3 or more), and of
those, the ones that show a person at the spot (by eye, in the strips) whose mask covers it:

| Shape (spot, video time) | Frames that show a person there | Masked before | Masked now | Others |
| --- | --- | --- | --- | --- |
| A, the walker's legs (D2, 15 s) | 6 | 1 | 6 | frame 33: the spot is on the leg's edge, 1 map pixel outside the mask |
| A, his torso (D1, 15 s) | 7 | 3 | 7 | |
| B, the streak (S2c, 21 s) | 7 | 2 | 7 | |
| C, the standing legs (S1, 21 s) | 2 | 0 | 2 | frame 43 paints it from bare floor |
| D, the ghost (D4, 15 s) | 4 | 3 | 4 | frame 37, which painted the ghost, had no mask at the spot; frames 31 and 32 paint it from bare floor, frame 34 from the floor's edge (1 pixel outside) |
| E, no mask (N2, 22 s) | 4 | 0 | 4 | frames 40 and 41 show bare floor |

That is 30 frames of the six that show a person at the spot, 9 masked before and all 30 now; two more sit on a person's edge, 1 map pixel
outside the grown mask, and the rest paint a spot from bare floor, which stays unmasked. Strips:
`shape_*.jpg` (the spot's crop in each painting frame, the free-space mask outlined in red, what the person model adds in cyan),
`man_ahead_28_frames.jpg`, `standing_woman_5_frames.jpg`, `frames_without_a_free_space_mask_9.jpg`.

**What it costs.** More of the picture is out of the memory: 27.6% of the keyframes' pixels here, against 10.8%, on a walk
through a busy concourse (79 people in 57 keyframes). The person model finds people only: a trolley or a door that moves is still
the free-space test's. Masks are found one picture at a time, with no tracking between them (a per-frame mask that flickers is
where SAM 2.1 would come in; it is not added).

**Licences.** `rfdetr` and the weights of every RF-DETR-Seg size are Apache-2.0 (the package's metadata; Roboflow's benchmarks
page); the backbone, DINOv2 with registers, is Apache-2.0 for code and weights (its README, "released under the Apache License
2.0"), and the checkpoints carry it themselves, so nothing of Meta's is fetched. `av` (supervision's video reader, never
imported here, bundles LGPL FFmpeg libraries) is overridden away, so the pack does not carry it. The licence text and the
attribution (Roboflow; LW-DETR, Conditional DETR, Deformable DETR, DETR; DINOv2) are in `NOTICE.txt`, written beside the weights
by the install, and the pack's entry is in [dependencies](dependencies.md). The terms of the data the checkpoints were trained
on (COCO) are not part of that licence and were not reviewed.

## Where it lives

| What | File |
| --- | --- |
| Drop, choice, the scan's chip, the view's life | `components/shell/VideoDrop.tsx`, `ChooseVideo.tsx` |
| The view, the scene | `components/live/LiveWorld.tsx`, `LiveScene.tsx` |
| Polling, fetching, building | `lib/useLiveSheets.ts` |
| Half-floats, sheets, axes, the start view | `lib/liveSheet.ts` (`scripts/live-sheet.test.mjs`) |
| The video's first frame | `lib/firstFrame.ts` |
| The routes | `packages/api-client/src/index.ts` (`liveFrames`, `liveFile`, `liveSeen`) |
| The track job followed, and made again | `lib/useMomentJob.ts` (the polling `useImagineJob` shares), `lib/useTrackJob.ts`, `components/modals/TrackJobLine.tsx`, `RecordedMomentModal.tsx`; `scanWording.ts` (`trackStatus`); route `retryTrack` in `packages/api-client/src/index.ts`; `apps/viewer/e2e/track.spec.ts` |
| The people masks | `ingest/videoscan/people.py` (`find`, `fit`, `union`), `run.py` (MOVING), `track.py` (the frames between), `warm.py` (`Depth.people`); the model: `ingest/items/poses.py` (`load_people`, `Persons`, `fetch_people`); `tests/test_people.py` |
