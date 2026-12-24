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
from the median ratio of the depths they share, laid on what stands still (`track.standing`: where the capture trusts its depth and nothing moves; what moves
only where all of the picture does), then the rotation and place from the two cameras (`track.lay`, as
`join.join` lays a window on the one before). Beside a man who kept pace the pixels that two views agreed on had been his, and the frames between 11 and 15 s of a real walk came out at about half their size. The pose is in exactly the frame of `splat/cameras.json`. `t` is seconds into the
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
  `fNNNNNN.u8`: one byte a pixel at the depth's size, 1 = mover; `fNNNNNN.id8`, where the frame shows a followed thing: one
  byte a pixel at the mask's size, the thing's `id` in `objects.json` ([Object ids](#object-ids)), written with the objects.
- `frames.json`: `{"version": 1, "stage": "track", "fps", "history_s", "frames": [{"key", "index", "t", "keyframe", "refined", "K", "c2w"
  (4 x 4, OpenCV axes), "image": {"file", "w", "h"}, "depth": {...}, "mask": {...}, "ids": {...}}]}` (`ids` only on a frame
  with its `.id8`), every number finite, in time order, written after every window. `refined` is true where the frame's camera was matched
  against the scan's refined keyframes, and on those keyframes ([splat](splat.md#a-plain-video-as-a-scan)); false on every frame of a scan whose
  cameras were not refined, and absent from a track made before. In a refined scan `K` is the scan's one refined lens in every frame.
- `scene.json` has `"track": {"frames": "track/frames.json", "fps", "count", "movers_share", "seconds", "device", "video"}`;
  `video` is the dropped video, kept as `original.<ext>` (`ingest/videoscan/original.py`, copied as it was, not encoded
  again, because the copy in the inbox goes when the scan ends; `video.mp4` is the keyframes alone). `GET /moment/{id}`
  returns the same as `track` (null without one, or when the index does not parse or holds another count; `video` null if the
  file is gone), and `GET /vault/{date}/...` serves the index (the only `.json` it serves), `.f16`, `.u8` and `.id8` as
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

**The model.** RF-DETR-Seg Medium (Roboflow; `rfdetr` 1.12.1), instance segmentation, in the poses
environment. The movers take its class `person` only; the worker lists the instances of the other classes as well
([Things as objects](#things-as-objects)). It runs in the same warm worker as the depth models (`warm.Depth.people`, a `people <name>` request of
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

## Things as objects

The track says where every pixel was; it does not say who stood there. A track of a walk through a square has people, parked
cars and the one who held the camera in it, and a viewer that is to put a figure where a person was, and keep it there as the
video plays, needs them as things: a place on the ground for each frame, a height, a heading, a colour. `track/objects.json` is
that. Code: `ingest/videoscan/objects.py` (where a thing stood, the camera holder, the file), `follow.py` (one thing through the
frames), `people.py` (`instances`), `trackjob.py` (`place_things`).

**What it is, and what it is not.** A thing here is a *mark of where something was*, read from a mask and a depth. A figure the
viewer draws on it is a stand-in: a box, a capsule, a person-shaped sprite at the right height and the right place. It is not a
reconstruction of the person (their clothes, their face and their gait are not in the file but for two colours), and the scan's
memory of the place is not changed by it.

### The file

`moments/<id>/track/objects.json`, listed in the track's `frames.json` as `"objects": "objects.json"` and served by the
vault route like `frames.json` (`/vault/{date}/moments/<id>/track/objects.json`; no other `.json` of the track is served).
`scene.json`'s `track` has `objects` (the things followed, the camera holder not counted) and `people` (how many of them are people)
when the file was made, and neither when it was not. The moment's `track` in the API carries both.

```json
{
  "version": 1, "stage": "objects", "fps": 10.0,
  "up": [0.0, 1.0, 0.0],
  "ground": {"point": [0.0, -1.5, 0.0], "normal": [0.0, 1.0, 0.0]},
  "objects": [
    {"id": 4, "kind": "person", "class": "person", "ego": false,
     "height_m": 1.786, "height_from": "measured", "width_m": 0.668, "length_m": null,
     "colours": {"upper": [26, 26, 28], "lower": [39, 40, 51]},
     "samples": [{"t": 0.0, "foot": [-0.068, -1.5, -2.673], "heading": [0.0435, 0.0, -0.9991], "speed": 1.16,
                  "seen": true, "score": 0.95, "foot_from": "ground", "cut": "", "range_sd": 0.21}]}
  ]
}
```

(Cut from the stand-in's file below: 10 objects, the holder among them, and up to 160 samples each, 128 KB. The object is the walker
who goes ahead of the camera; the world's origin is the first camera and the walker's first sample is 2.7 m in front of it.)

| Field | Meaning |
| --- | --- |
| frame | The frame of `track/frames.json`'s `c2w` and `splat/cameras.json`: the scan's world, in metres, **+y up**, the first camera over the origin (`settle.level`). Positions and headings are in it. |
| `up` | `[0, 1, 0]`: the direction away from the ground, in that frame, written so that a reader does not assume it (`objects.WORLD_UP`). (The camera's own axes are OpenCV's, y down; it is the world that is y up.) |
| `ground` | A point of the ground plane and its unit normal (equal to `up`). Every `foot` is on it. |
| `kind` | `person`, `car`, `bicycle`, `motorcycle`, `bus`, `truck`, `animal` (COCO's ten animals) or `other` (any other class the model finds at `OBJECT_SCORE`). A track's kind is the one the model's scores add up to most. `class` is the model's own class name (the commonest in the track). |
| `ego` | `true` for the one object that is the camera holder (below), the last in the list; else `false`. |
| `height_m`, `height_from`, `width_m`, `length_m` | `height_m` is the median over the thing's **whole** sightings (below), told only from `HEIGHT_MIN_WHOLE` (3) of them or more, and then `height_from` is `measured`; otherwise it is the kind's typical height (`STATURE_M`, 1.69 m, for a person) and `height_from` is `prior`. `width_m`: the median over the samples whose mask is not cut at the sides. A vehicle's width and length are its class's typical ones (`TYPICAL`), a bicycle's, motorcycle's too; a person's, an animal's and an other's width is measured, and its `length_m` is `null`. |
| `colours` | The median sRGB colour (0 to 255) of the mask's upper and lower half, read 2 px in from its edge, over the seen samples. A vehicle has `upper` only. The camera holder's are `null` (they are not in the picture). |
| `samples` | One for each frame of the track from the thing's first to its last sighting, gaps included, in `t`'s order. `t`: the frame's time (seconds). `foot`: where its nearest contact with the ground to the middle of its body is, on the plane (a vehicle's: the middle of the vehicle). `heading`: a unit vector in the plane. `speed`: m/s. `seen`: false where it was not found in that frame and the place is the filter's. `score`: the model's, 0 where not seen. `foot_from`: which range estimates the place was fused from (below), joined by `+` in the order `ground`, `depth`, `stature` (`ground` alone, `ground+depth`, `depth+stature`, ...), or `predicted` (not seen), or `camera` (the holder's). `cut`: how the mask was cut, `""` for a whole mask, else any of `bottom`, `top`, `side` joined by `+` (the holder's is `""`). `range_sd`: the standard deviation, in metres, of the fused range from the camera (`null` for the holder and for a predicted sample). |

`id`s are 1 and up (`objects.FIRST_ID`: a frame's ids file holds an id as its own byte, 0 being none, [Object ids](#object-ids)), in the
order the things first appeared, the camera holder last. A thing that goes out of view for longer than `TRACK_KEEP_S` and comes back has
a new id: the file does not say it is the same person. (A file made before request 78 counts from 0, and its track has no ids files.)

### How it is made

**In the job.** The track job makes the frames (`track.build`) and then the things (`objects.build`), `PLACING` ("Placing the people
and cars in it", then "k of N": frames done of all) being its second step. The video's frames are decoded again at the track's rate
and size (`keyframes.frames`, the same pictures the track was made of), `BATCH` (6) at a time put to the person model's worker
(`warm.Depth.people`), which answers each picture with its instances: `inst_class`, `inst_score`, a bit-packed `inst_masks` and
`inst_picture`, besides the `masks` it always had (`poses.instance_arrays`). **The movers do not change:** `masks` is the
union of the instances of class `person` and is what `people.find` reads; `people.instances` reads the others. A person is kept from
`PEOPLE_SCORE` (0.3), anything else from `OBJECT_SCORE` (0.5).

**Where it is not made.** No person model (`models.people` is None), no level ground to stand anything on (the scan's mesh recorded none
and the track's own depth shows none: one line in the log), any failure in the model or the video (a log line): the track is whole
without them, its `scene.json` entry has no `objects` or `people`, `frames.json` no `"objects"`, and there is no file. A track made again
loses the old file first (`objects.remove`). A dropped video stops the step as it stops the track (`track.Stopped`, nothing written).

**The ground.** The plane is the one the scan has: the height `scene.json`'s `mesh.ground.height` recorded (`splat.ground.level` run
on the memory mesh), with +y up. A scan with no mesh gets the same function's answer on the track's own depth
(`floor_height`: `FLOOR_FRAMES` frames spread through the track, every `FLOOR_STRIDE`-th depth sample as a mesh of the grid's quads,
bins of `FLOOR_BIN_M`). No plane is fitted anew where one was recorded.

**A place, in one frame** (`objects.place`). The mask is read as it is at the track's picture size (640 px on its long side). Its
bottom is the `BOTTOM_PERCENTILE` (90th) of the lowest row of each of the middle `MIDDLE_SHARE` (60%) of its columns (a swinging arm
or a bag does not make it), its top the `TOP_PERCENTILE` (5th) of the highest. The ray through the bottom, at the middle of the
lowest `BAND_SHARE` (5%) of the mask's rows, meets the plane at the nearest contact. Where the mask touches the picture's bottom
(`EDGE_PX`: 1), the feet are out of the picture: the median depth of the lowest `LOWER_SHARE` (25%) of its rows, at least
`MIN_DEPTH_PX` (20) pixels of them with a depth, is dropped onto the plane (`foot_from: depth`). The thing's middle is the contact
moved away from the camera along the ground by `Typical.near_to_centre` (a person's: half a foot, 0.13 m; a car's 0.9 m). Its height
is the top ray's, taken at the same distance along the ground from the camera as the middle (so a standing figure reads the same
height from near and from far); its width the mask's, in metres at the middle's distance. Discarded: a mask under `MIN_MASK_PX` (100: a
person 20 m away at 640 px is about 900), a ray that does not go down to the plane, a middle behind the camera or past `reach_m`
(`capture.json`'s: how far the scan trusts its depth), and a height outside the kind's range (`TYPICAL`: 0.5 to 2.5 m for a person,
1.0 to 2.3 m for a car).

**What the mask is cut by** (`Seen.cut`). A mask is *bottom-cut* when it touches the picture's bottom (`EDGE_PX`), or when another instance's
mask or a surface nearer than the floor lies directly under it (`covered_below`: within `OCC_BAND_FRAC` (1%) of the picture's long side below the
mask's bottom, over its middle, at `OCC_SHARE` (25%) of those pixels or more; a pixel is a nearer surface when its depth is under `1 - OCC_REL`
of the floor's there); *top-cut* in the same way above, or at the picture's top; *side-cut* at the picture's left or right edge. A *whole*
mask is none of them. What each allows: a bottom-cut mask has no foot, so no `ground` estimate, and no `stature` one (the top and the foot
are both needed); a top-cut mask has no height and no `stature`; a side-cut one has no width. Height is measured only on a whole mask. A
bottom-cut mask is used for its depth, which the cut does not spoil.

**Three range estimates, fused** (`fuse`). Each instance's range from the camera along its bearing is told up to three ways, each with its
own standard deviation: `ground`, where the foot is in view (the ray through the lowest pixels meets the plane; the standard deviation is the
mask's bottom error `FOOT_SD_FRAC` carried to the ground, which grows as the range squared over the camera's height and focal length);
`depth`, the median depth of the mask eroded by one depth cell (at least `MIN_DEPTH_CELLS` (3) cells and `MIN_DEPTH_PX` pixels of it; at most
`DEPTH_SAMPLE` pixels read), put right by the frame's depth scale, with `DEPTH_REL_SD` of the range (`DEPTH_RAW_SD` where the scale could not
be read); and `stature`, for a whole mask of a person with the foot below the horizon, the range at which a mean adult (`STATURE_M`, with the
spread `STATURE_SD_M`) would fill the mask's height. They are combined by the mean weighted by the reciprocal of each variance, the sum of
the weights giving the fused standard deviation (`range_sd`). Where they disagree by more than `CONSISTENCY_CHI2` allows (the 99.9th percentile of
a chi-square on the estimates less one degrees of freedom), the one furthest from the rest in its own deviations is left out, once.

**The depth's scale, per frame** (`depth_scale`). A depth model's metric scale is a guess for each picture: on a real walk the ratio of the floor's
depth the plane and the camera's height give to what the depth map holds at the floor pixels went from 0.94 to 1.42 between frames (standard
deviation 0.15). It is read from the floor pixels that no mask covers: the scale that the densest stretch of their ratios (`OCC_REL` wide) agrees
on, used when at least `FLOOR_SHARE` (20%) of the cells the plane says are floor agree on it. **No range of scales is assumed**: an earlier
version accepted only 0.5 to 2, and a stand-in scan whose last windows were laid on the world with the wrong depth scale (the ratio was 1.0,
1.5, 1.64 and 2.2 to 2.35 in turn) had its last second left uncorrected, and every person there was placed 1.2 to 1.8 m short, at a claimed
error of 0.2 to 0.4 m. Where it cannot be read the depth keeps `DEPTH_RAW_SD`.

**Births** (`as_place`, `follow.Tracker`). A place starts a track only when its mask is whole and its fused `range_sd` is at most
`BIRTH_SD_M` (a person's shoulder width, about 0.44 m). A cut instance may *continue* a track (it is matched like any other) but never starts one:
a head filling the frame, or a person at an arm's length whom the frame cuts, has no foot to place and made junk tracks before.

**One thing through the frames** (`follow.py`; numpy only, SciPy is not a dependency of the core). Each place is a point on the plane
with an error ellipse: the mask's edge error (`FOOT_SD_FRAC`, 0.3% of the long side, 1.9 px) carried to the ground along and across the
view, the depth's (`DEPTH_REL_SD`, 5% of the distance, where the place is read from depth), and the middle's own (`CENTRE_SD_M`, 0.40 m
for a body; for a vehicle `UNIFORM_SD`: length over the square root of 12, 1.3 m for a 4.5 m car, since the contact is anywhere along the
side that faces the camera and not at its middle). Per frame: every live track is predicted by a constant-velocity Kalman filter on the
plane (acceleration as white noise: `accel_sd` `ACCEL_SD_PERSON` 0.35 m/s^2 for a person, measured on a real walk's camera path; 1.5 for a vehicle: a car
from rest reaches 2.8 m/s^2, and 1.5 was chosen so that a parked car's place is not carried by every error of a mask); tracks
and places are matched one to one by the shortest-augmenting-path Hungarian method (Kuhn 1955, Munkres 1957, Jonker and Volgenant 1987),
at a cost of the squared Mahalanobis distance plus `OVERLAP_WEIGHT` (4.0) times what the mask lacks of lying in the track's projected
box (as big as the thing was last seen, `BOX_MARGIN` (0.25) more each way), plus the **colour term** (`looks_like`): the squared colour
distance between the track's last sighting and the instance (upper and lower halves where both are whole, else the whole mask's colour)
over `COLOUR_SD` squared, at most `APPEARANCE_CAP` (the gate), so that the look of a thing is a hint and not a veto. Height is not in the cost
(see `looks_like`); a pair is not a pair when its distance is past `CHI2_GATE`
(13.82: the 99.9th percentile of a chi-square on 2 degrees of freedom) or when the two are of different groups (a person and a car;
a car, a truck and a bus are one group, since the model takes one for another). Leaving a track or a place unmatched costs `UNMATCHED_COST`
(the gate): a pair is taken only if it costs less than leaving both unmatched. Without that the assignment takes the most pairs there are, and
a track whose own place is a hair past its gate was given another track's place instead of none (an id swap). A track that was not matched goes on as its
prediction, and ends after `TRACK_KEEP_S` (2.0 s) unseen; a place that was not matched starts one only if it may be born (above; speed deviation `INIT_SPEED_SD`,
1.5 m/s). At the end each track is smoothed backward (Rauch, Tung and Striebel), cut at its first and last sighting, and dropped if it was
seen in fewer than `TRACK_MIN_SEEN` (3) frames.

**Speed.** The smoothed filter also says how well each sample's velocity is known (`vel_sd`, the larger axis' standard deviation). Where
it is above `VELOCITY_SD_MAX` (`WALKING_MPS` over 2, 0.2 m/s) the track is too short to know its velocity at that sample: the speed is 0 and the
heading is the last one, or facing the camera. The process noise is measured, not chosen, so that the same track gives the same speeds at 2 and
at 10 frames a second.

**Heading.** The direction of the smoothed velocity where the speed is told and above `WALKING_MPS` (0.4 m/s: the lowest class of walking
speed, Perry et al. 1995, Stroke 26:982: under it is household ambulation, a pace of someone standing, shuffling or waiting); else the
last heading the thing had; else the way it faces the camera (from the thing to the camera). So a person who stands still keeps the
heading they arrived with, and one that has not moved since they were first seen faces the lens. A vehicle that does not move has the same
rule's heading, which is not a measure of where it points (below).

**The camera holder.** The camera's centre dropped along `-up` onto the plane at each frame is their foot; the camera's height
over the plane (median over the track) over `EYE_TO_STATURE` (0.936: eye height over stature, Drillis and Contini 1966; Winter 2009,
fig. 4.1) is their stature, and `SHOULDER_OVER_STATURE` (0.259) of it their width. Their heading is the path's, averaged over
`EGO_SMOOTH_S` (1.0 s: about one stride, two steps at the 100 to 120 steps a minute of ordinary walking, Tudor-Locke and Rowe 2012),
the same rule as above, with the way the camera looks as the last resort. A phone held at the chest or low in front of the body is
below the eyes (about 0.7 to 0.8 of stature): the stature is then **under**-stated, by up to a quarter. The constant is kept, and the
figure is the camera's height over what holding it at the eyes would mean.

### The constants

| Constant | Value | Source |
| --- | --- | --- |
| `PEOPLE_SCORE` / `OBJECT_SCORE` | 0.3 / 0.5 | S18d's measurement for people (above); the package's own default (`RFDETR.predict`'s threshold) for everything else: a person left out is painted into the floor, a thing listed that is not there is a model in the viewer that is not there. Not measured on video with cars in it |
| `TRACK_KEEP_S`, `TRACK_MIN_SEEN` | 2.0 s, 3 | chosen on the stand-in: long enough for a crossing (a walker at 1.4 m/s passes a person's width in a third of a second) and a missed frame or two; a single frame's false detection is not a thing. Not measured on real video |
| `CHI2_GATE` | 13.82 | the 99.9th percentile of a chi-square, 2 degrees of freedom |
| `OVERLAP_WEIGHT`, `BOX_MARGIN` | 4.0, 0.25 | chosen: 4 is a place two deviations from the prediction; settles which of two places near one prediction is the track's |
| `MIN_MASK_PX` | 100 | a person 20 m away at 640 px is about 900 px |
| `MIDDLE_SHARE`, `BOTTOM_PERCENTILE`, `TOP_PERCENTILE`, `BAND_SHARE` | 0.6, 90, 5, 0.05 | chosen; they decide which row is the foot and the head; not measured against hand-made masks |
| `FOOT_SD_FRAC` | 0.003 | the person model's masks are good to a couple of pixels at 640 (1.9 px); chosen |
| `DEPTH_REL_SD` | 0.05 | "a few percent: 0.3% indoors and 2.9% outdoors" (`splat.dataset.MODEL_DEPTH_BOUND`'s own check), rounded up |
| `CENTRE_SD_M` | 0.40 m | 45 consecutive triples of one person's sightings on a real walk: the second difference's rms (0.85 and 1.10 m per axis at 2 a second) less the walking acceleration, over the square root of 6. (The 0.08 m a foot's turn would give was believed before, and made speeds of 0.4 to 7.4 m/s) |
| `UNIFORM_SD` | 12^-0.5 | a uniform error over a length has a deviation of length over the square root of 12 |
| `ACCEL_SD_PERSON` | 0.35 m/s^2 | the second difference of the camera holder's path on a real walk: 0.37, 0.33, 0.25 per axis at smoothing widths of 1, 2 and 3 frames; the middle one, rounded |
| `VELOCITY_SD_MAX` | 0.2 m/s | `WALKING_MPS` over 2: a speed is then known to be above or below the walking threshold to two deviations |
| `HEIGHT_MIN_WHOLE` | 3 | on a real walk 8 of 23 tracks had one whole sighting and heights of 0.82 to 2.29 m; two sightings do not make a median |
| `STATURE_M`, `STATURE_SD_M` | 1.693 m, 0.092 m | Gordon et al. 1988 (ANSUR, NATICK/TR-89/044): men 1.756 m (sd 0.069), women 1.629 m (0.064), half each |
| `BIRTH_SD_M` | about 0.44 m | `SHOULDER_OVER_STATURE` of `STATURE_M`: at a deviation of a body's width a place cannot be told from the next person's. Chosen |
| `CONSISTENCY_CHI2` | 10.83, 13.82 | the 99.9th percentile of a chi-square on 1 and 2 degrees of freedom |
| `OCC_BAND_FRAC`, `OCC_SHARE`, `OCC_REL` | 0.01, 0.25, 3 x `DEPTH_REL_SD` (0.15) | chosen on a real walk's contact sheets and the simulated crowd; `OCC_REL` is three of the depth's relative deviations |
| `COLOUR_SD`, `APPEARANCE_CAP` | 20, `CHI2_GATE` | the longest track of a real walk (25 sightings of one man): 24.8 upper, 17.7 lower, 15.8 whole mask per channel, rounded to 20; on the simulated crowd at 2 a second this took the id switches from 7 to 1 |
| `FLOOR_SHARE`, `DEPTH_RAW_SD` | 0.2, 0.15 | the frame-to-frame depth scale of a real walk ran from 0.94 to 1.42 (sd 0.15): `DEPTH_RAW_SD`; the share is chosen |
| `MIN_DEPTH_CELLS`, `DEPTH_SAMPLE` | 3, 2000 | chosen: a mask's depth is read only where it has cells of its own (at a cell's edge the depth is a nearer thing's) |
| `WALKING_MPS` | 0.4 m/s | Perry et al. 1995 |
| `EYE_TO_STATURE`, `SHOULDER_OVER_STATURE` | 0.936, 0.259 | Drillis and Contini 1966, as Winter 2009 draws them |
| `EGO_SMOOTH_S` | 1.0 s | one stride (Tudor-Locke and Rowe 2012); the town's hand sways 2 cm at 0.95 Hz |
| `TYPICAL` (sizes) | a table | stature 0.5 to 2.5 m (a two-year-old is 0.85 m, CDC growth charts); vehicles: EU Directive 96/53/EC limits, a car as the VW Golf VIII and Toyota Camry are, 1.8 x 4.5 m; a bicycle 1.75 x 0.6 m (UCI Technical Regulation 1.3.020), a motorcycle 2.1 x 0.8 m (Honda CB500F), a straight truck 7.5 m |
| `FLOOR_FRAMES`, `FLOOR_STRIDE`, `FLOOR_BIN_M` | 24, 2, 0.05 m | the floor where the scan recorded none; chosen near `splat.ground.level`'s voxel (4 cm on a depth model's mesh) |

### Should vehicles be movers?

**No: not by class.** Measured on the stand-in (16 s, 160 frames, true masks; below): the people are 10.31% of all the pixels of the
track's frames and the two parked cars 6.79%. A mover is cut from the memory's points and mesh. A car that stays is part of the
place, and cutting every car from the model would take 6.79% of the picture out of it for scenery that does not move. The free-space test flags 0.2% of the cars' pixels (it is right: they stay) and 0.7% of the people's, before the
person model joins it. Nor is the speed of a vehicle's track safe to decide on: the middle of a vehicle is known to within 1.3 m
(above), and the parked cars of the stand-in read a median speed of 0.22 to 0.37 m/s and up to 1.10 m/s over their tracks (one car's
90th percentile 0.95), against `WALKING_MPS` 0.4, as the visible part of a car changes while the camera passes. A vehicle that is
driving should join the movers by its track's *travel* (how far its smoothed path goes over `MOVER_GAP_S`, against its own centre
error) and not by its class or its speed: that needs the cars of a real scan to set a number on, and is not done here. The movers
union is unchanged by this stage (`test_instances.py` and `test_objects_town.py` hold it to the person masks alone).

### The eval (`eval/videoscan/`)

`town.py` has five people and two parked cars in its simulated square (`walkers.py`, the answer key: `walkers.json` beside the
pictures): `ahead` walks 2.8 m in front of the phone along its path and 0.3 m to its left (`LEAD_M`: "just ahead", as the man does in the real video), `cross_a` and `cross_b` cross its
path, `curve` goes round in an arc, `still` stands, `parked_a` and `parked_b` are cars of 4.3 x 1.8 x 1.45 m (a VW Golf VIII; the file gives them the class's 4.5 m length and measures 1.47 and 1.48 m of height). They are boxes of an adult's
proportions that swing their legs and arms as they walk; the answer key has their true foot, height, heading and speed at each of the
phone's pictures and the holder's own. `--empty` renders the square without them (the one `docs/splat.md`'s numbers were measured on).
`eval/videoscan/objects.py MOMENT/track` scores a scan's `objects.json` against them:

- the scan's cameras are put onto the true phone path by one similarity (`tum.align`: a scale, a turn, a shift), with a point a metre above each
  camera to fix the roll about a nearly straight path;
- each seen sample is matched, one to one in each frame, to the nearest figure of its kind within `GATE_M`, and a pairing once made is kept while the two stay within `GATE_M` (`keep_frame`: identity is judged over a track's life, and a crowd all displaced the same way is a localisation error, which the foot error by range (`RANGE_BANDS_M`, 5 and 10 m) shows, and not an exchange of ids) (1.5 m for people, 3.0 m for
  vehicles); a track belongs to the figure most of its matched samples are matched to, and is **false** when fewer than `FALSE_SHARE` (0.5)
  of its seen samples are matched;
- **foot** (cm, median and 90th percentile, people and vehicles apart), **height** (% of the figure's, one for each track), **heading**
  (degrees, over the samples where the figure walks), **ID switches** (a figure's matched track changing from one frame it is matched in
  to the next), **missed** (a figure in view within `EXPECT_RANGE_M` (20 m) for at least `EXPECT_FRAMES` (10) frames and matched in none),
  **false** tracks, **recall** for each figure (the share of its frames in view that it is matched in), and the holder's own.

**On the stand-in first**, with no model (`tests/walker_town.py`, an analytic ray caster of the same town; true depth through the stand-in
depth models, true masks through a stand-in person model, 160 frames at 10 a second of a 16 s walk, a video through FFmpeg; reach 25 m,
because the stand-in's own `reach_m` of 5.77 m is a trust of its depth that the wide ground does not earn). **This is a harder stand-in
than the one the first version of this stage was measured on, so its numbers are not to be compared with that line as if it were the same
test:** the mask bottoms are shaken by 2 rows at 384 px (`Instances(jitter_px)`, `FOOT_SD_FRAC` rounded up to a whole row; assumed, not measured
on the person model), a person's mask is cut by the frame at an arm's length (`close_by`), and a crowd hides the legs of the people behind
(`crowd`, `test_objects_crowd.py`). The town's tests hold these (measured, and the bound they must stay within):

| | n | measured: median / 90th percentile | bound the test holds |
| --- | --- | --- | --- |
| People, foot (cm) | 354 samples | 5.2 / 19.7 | 10 / 30 |
| People, height (% of the true) | 6 tracks | 1.0 (90th percentile) | 5 |
| People, heading while walking (degrees) | 323 samples | 0.9 / 16.1 | 5 / 30 |
| Cars, foot (cm; the middle of the car) | 122 samples | 83 / 167 | 120 / 220 |
| Cars, height (%) | 3 tracks | 2.35 (90th percentile) | 5 |

The crowd (`test_objects_crowd.py`; people at `ahead(lead, aside)`, 12 s, at 10 and at 2 a second): the speed's absolute error is 0.03 m/s median
and 0.21 at the 90th percentile at 10 a second (428 samples; bound 0.1 and 0.4), 0.08 and 1.2 at 2 a second (83 samples, short tracks; the median is
held to 0.25), heights 0.8% at the 90th percentile at 10 a second with the first noise seed (bound 15: see below), id switches 0 at both rates (bound 2). The people's foot error at the 90th percentile and the vehicle's are worse than the first version's measured on the plainer stand-in (13.5 and 89 cm);
the stand-in is harder, and the cause was not isolated.

**What was fragile, and how it is held.** On another machine (another processor and FFmpeg: another noise from the stand-in depth model) the
two nearest people of the crowd swapped ids in one frame. Over 102 runs of the whole pipeline with the depth model's noise seeded differently, that
happened once (people's speed 90th percentile 0.34 m/s, against 0.06 to 0.21 in the other 101); the cause was the assignment taking the most pairs
there are (above), now fixed with `UNMATCHED_COST`. After: 53 such runs, no swap, no false or missed track, speed median 0.02 to 0.05 and 90th
percentile 0.06 to 0.22 m/s (bound 0.1 and 0.4). Heights are the other spread: the 90th percentile of the tracks' height error ran from 0.8% to
12.0% over all 155 runs (26 of the first 102 above 5%: a far figure's range is known to 0.1 to 0.4 m), so its bound is 15. The unit test
`test_a_track_whose_own_place_is_just_past_the_gate...` (`test_follow.py`) fails without the change; the crowd's own test with other mask-bottom seeds
(3 passes of `objects.build`, 13 s) holds the ids but did not itself reproduce the swap.

These are the numbers of **perfect masks and exact depth** (but for the shaken mask bottoms): what the geometry and the tracker give, and no
more. The camera holder's rows and the scan's ground against the true one were not re-measured for this version.

**On a simulated walk with the real depth models** (`eval/videoscan/place_true.py TRACK SIM`): the walk with the five people and two parked
cars (`town_walkers`) scanned with the real depth models, scored with **true masks** (below), 40 frames at 2 a second, scale 1.060, ground 8.7 cm
off. Measured on 2026-12-07 with this version's code:

| | n | median | 90th percentile |
| --- | --- | --- | --- |
| People, foot (cm) | 77 samples | 32.0 | 63.8 |
| People, height (% of the true) | 5 tracks | 4.1 | |
| People, heading while walking (degrees) | 71 samples | 2.4 | 66.9 |
| People, speed error (m/s) | | 0.13 | 1.15 |
| Cars, foot (cm; the middle of the car) | 15 samples | 50.3 | 131.9 |
| People, foot by the figure's range: under 5 m / 5 to 10 m / over 10 m (cm) | 51 / 18 / 8 | 30.2 / 32.0 / 57.8 | 52.5 / 58.4 / 91.4 |
| Camera holder, foot (cm) | | 21.6 | |

No identity switch, no false track and none missed over 6 tracks. Recall by figure (the share of its frames in view that it is matched in):
1.0, 0.94, 0.86, 0.33 and 0.55 for the five people, 0.60 and 0.26 for the two parked cars.

**`place_true.py`: what it measures and what it does not.** It takes the real depth and the real cameras of a scan of the simulated walk, puts
the figures' *true* masks (the ray caster's, at the true camera of each frame matched, kept only where the render's true depth says the figure is
in front: `VISIBLE_M` 0.15 m) through the same `objects.build`, writes `objects_truemask.json` beside the track and scores it with the scorer above.
So it measures the placement (the range estimates, the depth scale, the fusion, the tracker) under a real depth model's errors. It does not
measure the person model: no detection, no mask-edge noise, no missed or false instances. The track's frames are at 2 a second and the render's at
5, so each track frame is matched to the render frame whose picture is nearest it by the mean absolute difference, of those within a track interval
of its time (until request 78's second round, of the two around its time, which a track made before [A frame's time](#a-frames-time) did not always
hold: the numbers above are that version's).

**A real walk** (a 23.5 s walk through a concourse, 47 track frames at 2 a second; the person model's instances and the depth model's depth, the
person model run once and cached). Measured on 2026-12-07 with this version's code against the version before:

| | before | now |
| --- | --- | --- |
| People followed | 23 | 21 (230 samples) |
| Samples that are predicted | 39% | 24% |
| Tracks whose median speed is above 2 m/s | up to 7.37 m/s | none (the highest 1.51) |
| Heights outside 1.4 to 1.9 m | 0.96 to 2.33 m | none |
| Tracks born while a head fills the frame | 2 | none |

There is no truth for a real walk: these are counts of what is implausible, not errors.

**The runner's keyframes.** On a CI runner (FFmpeg 8.0.1 against this box's 6.1.1) the colour conversion differs a little and the scan picks
other keyframes for the same video (0.2, 0.9, 2.0, 3.4, 4.2, 5.0, 5.8, 6.6, 8.1, 9.1, 10.1, 10.9, 11.7 s against 0.2, 0.9, 2.0, 3.2, 3.8, 4.6,
5.8, 6.4, 8.0, 8.7, 9.8, 10.6, 11.7). Forced here (`test_objects_crowd.py`, both keyframe sets are run), the last windows' depth is 1.6 and 2.3
times too small, and the stand-in's `depth_scale` refused the 2.3; the people at 3 to 4 m lagged 1.2 to 1.8 m, the nearest two swapped ids by the
scorer's per-frame nearest match (not by the tracker, whose ids never changed), and speed p90 was 0.39 m/s and foot p90 31.7 cm. With the scale
read, 0 switches, speed p90 0.09 m/s, foot p90 15.8 cm. The scorer now keeps a pairing while it is valid.

### Known limits

- Where the floor cannot be read (a close-up, a wall) the depth keeps a scale error that a stand-in scan showed to be a factor of 1.6 to 2.3,
  and a depth-only place then claims an error (`DEPTH_RAW_SD`, 15%) a factor of several short of it. A real depth model's scale error between
  windows has not been measured on video with cars or crowds beyond the two real scans used.

- After a head filled the frame for about 2 s on the real walk, the person walking ahead had no figure for the next three frames and then continued
  under another track's id: one identity switch, and that track's figure glides between the two places.
- A person passing within about 2 m whose mask the frame cuts never starts a track, so the closest passers-by have no figure.
- The two parked cars of the simulated walk merged into one track (real depth, true masks).
- Heading and speed are unreliable on short tracks at 2 frames a second (the 90th percentiles of the table above).
- Vehicles have not been measured on a real video with cars. The person model's mask-bottom noise is assumed (2 rows at 384 px), not measured.
- The person model does not see the simulated walk's box figures, so no simulation scores detection.
- Far figures are born only once their range is known to 0.44 m, so recall at long range is lower (0.33 and 0.26 above).

**The cost of the render.** `town.py` has not been run whole. On 2 processor cores (the other jobs of the box using them too), three
phone pictures (frames 40 to 42) took 6.8 s each with the figures and 6.5 s each with `--empty`, two views (frames 20 and 21) 12.2 s each, at the
default 16 samples: the walk is 100 phone pictures and 76 views, about 100 x 6.8 s + 76 x 12.2 s = 1,607 s, 27 minutes (the file's earlier estimate
of about 30 minutes stands).

**What was not measured.** The person model on the simulated walk's box figures (it does not see them) and its mask-bottom noise; the depth models
beyond the two scans used; vehicles on a real video with cars; children's heights (a child's whole mask is measured, but no walk had one). A vehicle's
heading is its track's velocity or the last one, not the axis of its contour, so a parked car reads the heading the rule gives it, which is
not where it points, and the eval does not score it. A real car's length is its class's typical one, not read from the depth.

## A frame's time

A track frame at `t` holds the video's picture on screen at `t`, and so does a keyframe (`keyframes.at_rate`: FFmpeg's `fps` filter with
`round=up` and `start_time=0`, used by `keyframes.frames`, `grab` and the capture's `rgb.mp4`, `capture.keyframe_video`). Until request 78's
second round they took FFmpeg's default, which keeps the last frame that rounds to each time, half an interval *after* it
(`ingest/videoscan/keyframes.py`, the `-vf fps=` of `frames` and of `capture.keyframe_video`): from a 30 fps video the frame 0.233 s (7
frames) after `t` at 2 a second, 0.033 s (1 frame) after it at 10, and every picture shifted by the start of a video stream that starts after
the file's sound. `tests/test_videoscan.py::test_a_picture_taken_at_a_rate_is_the_frame_on_screen_at_its_time_and_the_keyframes_are_too`
decodes a video whose frames carry their own number: frames 0, 15, 30, 45 at 2 a second (FFmpeg's default gave 7, 22, 37, 52), every third
at 10 (it gave 1, 4, 7, ...), the keyframes at the scan's 10 a second and the capture's `rgb.mp4` the same frames, and a video that starts
0.3 s late shown from its first frame. Where the track's rate divides the video's (2 and 10 of 30 or 60) the picture is the frame at `t`;
otherwise it is the one shown at `t`, taken up to one of the video's frame intervals before it.

**Tracks and captures made before.** Each of their frames is one picture throughout (its picture, depth, camera, mask, things and ids were
all made from it), labelled up to half a track interval early: from a 30 fps video, 0.233 s at 2 a second (a track made on a processor) and
0.033 s at 10 (on a GPU). Played, the frame and the figures lead the inset video by that much (a walker at 1.4 m/s, 0.33 m at 2 a second),
and the frame at a keyframe's time joins its picture to the keyframe's depth and camera, which are from a picture 0.2 s earlier, so a moving
person's pixels sit on another depth there. A capture's keyframes were one frame of a 30 fps video late (0.033 s): too little to matter. **A
track made at 2 a second should be made again; one at 10 a second need not be.** A made track is not made again by asking (`POST
/moment/{id}/track` answers 409 while `scene.json` has its `track`): take the moment's `track` entry out of `scene.json` (or its `track/`
folder away) and ask, or the viewer's "Make it".

**What it changed on the simulated walk** (its video at 5 a second, the track at 2, the things placed from the true masks; no model run). The
saved track's pictures were 0.2 s after their `t` at whole seconds and 0.1 s after it at half seconds; `place_true.py` matched the 20 at half
seconds right and the 20 at whole seconds to the picture 0.2 s early, and cast their masks and read their truth there. People's feet:

| | n | median | 90th percentile |
| --- | --- | --- | --- |
| before: masks and truth at the old times | 77 | 32.0 cm | 63.8 cm |
| the same places, the truth at the pictures' times | 77 | 31.0 cm | 65.0 cm |
| after: masks and truth at the pictures' times | 83 | 33.2 cm | 74.0 cm |

By figure (median / p90, cm), before and after: the two who cross the view 42.7 / 88.4 and 36.0 / 49.5 against 36.7 / 54.8 and 23.3 / 46.1;
the one ahead 25.1 / 45.3 against 25.6 / 41.0; the far one who walks a curve and the one who stands are found in more frames (9 against 14, 6
against 8 samples) and add far samples (37 / 84 against 55 / 108, 45 / 82 against 52 / 115); 0 against 3 id switches (6 against 8 tracks), the
speed's error 0.13 / 1.15 against 0.11 / 1.16 m/s. **So on the simulated walk the foot error is not the timing:** the people who cross the view gain, the
far ones now found add error, and the median stays at 32 to 33 cm. The walk's frames were at most 0.2 s off, and half of them were already
matched right; a real 30 fps walk's track at 2 a second was off by 0.233 s in every frame, which nothing scored.

    ffmpeg -framerate 2 -i TRACK/f%06d.jpg -pix_fmt yuv420p -c:v libx264 -crf 12 PICTURES.mp4
    uv run python eval/videoscan/place_true.py TRACK SIM --video PICTURES.mp4

(The track's own pictures as the video, so that the things are placed from the pictures the track holds: a track made before decodes, with
the fixed filter, to other pictures than its own.)

## Object ids

Which followed thing each pixel of a track frame shows, for a viewer that moves a thing's pixels by its velocity between two frames
([Present splats](#present-splats)). Code: `ingest/videoscan/ids.py`, written by the placing step (`objects.build`).

- **The file.** `track/<key>.id8` beside `<key>.jpg`, `.f16` and `.u8`: one byte a pixel, row-major, the same width and height as the
  frame's mask. `0`: no object; `v` from 1 to 254: the object of `track/objects.json` whose `id` is `v`; `255`: a pixel of the frame's
  mask that belongs to no followed object (a mover the person model did not find, an instance that was never followed, or one whose id
  is past 254). `255` is never outside the mask.
- **The index.** A frame that has the file gains `"ids": {"file": "<key>.id8", "w": W, "h": H}` in `frames.json`, whose `version` stays 1.
  A frame in which no followed thing is seen has no file, and neither has any frame of a track made before request 78: the viewer then
  moves nothing. A thing's velocity is not stored again: the viewer reads it from `objects.json`.
- **A thing's pixels.** Its instance's mask (the person model's, at the picture's size) on the track's grid (`people.fit`: a cell is set
  where half the pixels it covers are), grown as the people of the frame's mask are (`people.PEOPLE_GROW` at 256 columns, `movers.band`)
  but only into that mask, so that the rim where the depth is a blend of the person and what is behind goes with them. Where two things
  overlap, the nearer one's (by the distance of its place from the camera). A followed thing that is no mover (a parked car) has its id
  outside the mask too.
- **When.** Ids are final only when every frame is followed (`follow.Tracker.finish`), so the step keeps a map a frame of the instances
  placed in it, numbered in that frame (`ids.paint`), and writes the files with the final ids at its end (`ids.final`), then
  `objects.json` and the index. An instance's mask at the picture's size is kept only until its frame is followed. Peak, for a 60 s
  clip at 10 frames a second: 600 maps of 252 x 140 (a 16:9 video's depth, 21 MB) or 189 x 252 (a 3:4 portrait one's, 29 MB), beside
  one batch's instance masks (6 pictures, a byte a pixel: 0.3 MB an instance at 640 x 480), which the step held before.
- **Removed with the objects.** A track made again, and an objects step that was stopped or failed, have no ids files and no `ids`
  lines (`objects.remove`).
- **Served** by `GET /vault/{date}/moments/<id>/track/<key>.id8` as `application/octet-stream`, as the depths and masks are.

**The motion it gives** (`eval/videoscan/present.py`, from files only, on the simulated walk with walkers: its track at 2 frames a
second, the things placed from the true masks, `objects_truemask.json`, as `place_true.py` writes it, each frame at the time of the
picture it holds: [A frame's time](#a-frames-time)). A followed thing's place at `t_k + dt` told as `p_k + v_k dt`, with the viewer's
velocity (the central difference of the track's samples, 0 where its speed is 0), for `dt` of a quarter and half an interval either side
of the frame (up to 0.25 s), against the truth's place then: 105 matched seen samples, each at the four `dt` (420):

| | Held at `p_k` | Moved by `v_k dt` |
| --- | --- | --- |
| The step alone (the truth's own step from the frame's time), median / p90 | 15.6 / 31.3 cm | 1.9 / 27.5 cm |
| ... of people walking then (304) | 21.2 / 31.7 cm | 3.1 / 27.5 cm |
| The place, median / p90 | 41.1 / 103.9 cm | 35.8 / 103.9 cm |

The velocity takes nine tenths of the motion between frames away. What the place was off by at the frame's own time stays (moved, the
place's median is 34.2 to 38.0 cm at every `dt`): moving a place does not make it more right, so the place's numbers move less, and for
`dt` after the frame's time, where the simulated walk's places happen to lie ahead of the truth, the held place is the nearer by a few cm
(31.3 against 35.8 cm at +0.125 s). That lead is not the frames' timing: it is the same with each frame at its picture's own time. Not
measured: a real walk (no truth), a track at 10 frames a second (half an interval is 0.05 s there, and the step to take away five times
smaller), and what the viewer draws. (Measured before the frames' times were right: 15.6 / 31.3 against 1.8 / 16.8 cm for the step, 42.6 /
92.0 against 36.0 / 88.6 cm for the place.)

    uv run python eval/videoscan/present.py MOMENT SIM --objects objects_truemask.json

## A people-free place

The place a replay draws behind the present is the scan's trained splat, and it is trained with the movers masked out of what Brush
learns from: each training picture's `capture/movers/` mask (the free-space test's joined with the person model's, [People are
movers](#people-are-movers)), grown by `dataset.MASK_GROW` (6 px at 256 columns, about a shoe at 3 m: the masks miss lower legs and
shoes), becomes `train/masks/<stem>.png`, which Brush 0.3.0 reads by its own rule (docs/splat.md, "Masks"). `scene.json`'s
`splat.training` says `masked` and `masked_share`. A splat trained before this whose capture has movers is trained again by the API
on its own, once, behind every other job, the old one shown until the new one is written; `GET /moment/{id}` says `splat_stale` meanwhile.

**What the masks leave** (`eval/videoscan/present.py`, the 16 keyframes of the simulated walk with walkers at 640 x 360, against the
figures cast at the render's true cameras):

| `MASK_GROW` | Walking people's pixels left in | The standing person's left in | Other pixels thrown out |
| --- | --- | --- | --- |
| 0 | 56.5% | 96.7% | 1.1% |
| 2 | 51.2% | 93.6% | 2.4% |
| 4 | 47.1% | 90.5% | 3.8% |
| **6** | **44.0%** | **88.5%** | **5.3%** |
| 8 | 41.2% | 86.2% | 6.8% |
| 12 | 35.8% | 78.9% | 10.1% |

These are the free-space test's masks alone: the person model does not see the walk's box figures, so its masks, which a real video's
capture has, are not in them. What leaks is mostly whole people that test cannot see: the walker the camera follows (every view that
could look through him has him in the way) and the one who stands, which on a real walk are what the person model finds (request 75:
the free-space test alone missed them there too). A pixel of the place thrown out of one picture is seen by the pictures before and
after it; a person's pixel left in is a ghost. Each pixel of growth up to 6 takes about 2 points off the leak for 0.7 of waste, and
less beyond.

    uv run python eval/videoscan/present.py MOMENT SIM --grow 0 2 4 6 8 12

## Present splats

At video time `t` the replay draws the place, and what moves where it is at `t`: nothing from another time (request 78). In a scan's
**Splat view** (the trained splat) Live draws the track frame alive at `t` as splats (`components/live/PresentLayer.tsx`); the Points and Mesh
views draw it as sheets (`TrackLayer`), and so does the Splat view when frames keep failing to build (below). `SplatView` decides, once
(`present && !sheetsOnly`), and `window.__present.mode` says `splats` or `sheet`. Either way the present is drawn **over the place**, in the
view's overlay pass after the place and the ground's picture with the depth cleared, as the figures are: the overlay has a Spark renderer of
its own, which sorts the present's splats among themselves, and the place keeps its splat tree and budget to itself.

A trained splat's imagined part ([imagined.md](imagined.md#the-imagined-world-in-the-splat-view)) is drawn in the place's pass, so the present
is drawn over it as over the place.

**Why over, and no carve.** Drawn in the place's own Spark pass, sorted with the place's splats, the present was hidden from the Live stand (8 m
behind and above the phone) by the place between the viewer and the frame (a real walk: seen at 3 s, hidden at 9, 15 and 21 s), and the
ground's picture, drawn after the place's splats (which write no depth), covered its people. A carve that hid the place's splats nearer the
frame's camera than the frame's depth only cleared what that camera saw through, not what stands between the stand and the frame. Drawn over
the place, the present is seen at all four times, and the carve became a test of what the present covers anyway: from the Live stand, with the
carve and without it, 0 of the picture's pixels differed at 9, 15 and 21 s and 0.5 % at 3 s (a strip where the place shows between the frame's
surfels seen at a slant), and from the frame's own camera none; while it made Spark make every splat of the place again at each new frame,
ten times a second over up to 2 M splats. It was taken out.

**Which frame is alive** (`lib/lifetime.ts`, `scripts/lifetime.test.mjs`). History is 0 until the person moves the slider
(`DEFAULT_HISTORY_S`); the slider still reaches the track's `history_s`. At history 0 the alive frame is the nearest to `t`, the later one from
the midpoint between two frames on, and a frame is never alive farther than `MAX_HOLD` (1) frame interval from its own time: one missing frame
is covered by its two neighbours, a longer gap shows the place alone, and before the first frame or after the last by more than an interval
nothing of the track is drawn. With a history `h > 0`, the frames of `(t − h, t]` as before (and the frame at `t` while it is within the hold);
the earlier ones draw their still pixels only, as the sheets do.

**A frame not built yet, or not to be had.** Only a built frame is drawn. While the frame alive is being built, the one on show stays, up to
`LATE_HOLD_S` (0.5 s) past its hold (`heldFrame`), so the place does not blink between two frames; a frame stays on show at most its hold and
that from the video's time, and none is held outside the track. A frame that fails is tried again `LOAD_TRIES` (3) times, `RETRY_AFTER_MS`
(500 ms) times the tries apart (`TrackFrames`, the sheets' loader too), and then skipped: the frame before it stays within the same limit. Only
when `FAILED_FRAMES_TO_SHEETS` (3) frames have failed every try does the Splat view draw the track as sheets. On the day's stage the first
frames are built while the playhead is before the scan (`warm`), so the scan's Live begins with a frame: on a real walk played through the
day, 75 of 75 samples inside the span had exactly one frame on show (3 of 96 had none before, all while the first frame was built).

**A frame as splats** (`lib/presentSplats.ts`, `scripts/present-splats.test.mjs`). One surfel a depth sample, up to `PRESENT_SPLATS` (65,536)
a frame, thinned by `presentStride` beyond it (the server's 256 x 192 maps are whole): its centre the sample's pixel unprojected at its depth
into the scan's world (the frame's `c2w` as it is), its width across the ray `SURFEL_SIGMA` (0.8, Spark's own `imageSplats` default) of the
pixel's footprint at that depth, its depth along the ray `SURFEL_THIN` (0.1) of its width, its z axis on the ray: a disc facing the camera that
took it. Its colour is the picture's, resampled to the depth's size by a box filter (`boxResample`: the mean of the pixels the sample covers; a
smoother kernel bleeds a moving thing's colour into the samples round its silhouette, which then stay behind when it moves). A sample with no
depth has no splat; nothing is made up. The splats are in runs by object id (`ids`, [Object ids](#object-ids)) and by mover (the mask).

**What moves.** A run of a followed object (id 1 to 254) is its own Spark `SplatMesh`, moved as a whole by its place: its velocity at the
frame on show times `t − t_k`, at most the time a frame is on show. The velocity is the central difference of the object's places in
`objects.json` around the frame's sample (one-sided at its first and last), 0 where it has no sample at that time or the tracker says its
speed is 0. At the midpoint the two frames' predictions of a thing at constant velocity are the same place (the unit test checks it at 2 and 10
frames a second). A mesh a run rather than a `dyno` modifier with a per-splat id: Spark 2.3.1 makes every splat of a renderer's meshes again
whenever any of them changes (`SplatAccumulator.prepareGenerate`), so the two cost the same pass, and a mesh needs no id on the GPU; in the
overlay's own renderer that pass is the present's splats alone. With Figures on, the movers' runs are not drawn: the figure stands in for them.

**Built, kept and fetched ahead.** Frames are built as the sheets are fetched (`TrackFrames` in `lib/trackSheets.ts`, `LOADS_AT_ONCE` at once),
kept in a cache of `MAX_SHEETS`, and the second after `t` is built before it is needed (`presentWanted`). A 256 x 192 frame is 49,152 splats,
16 bytes each on the GPU (0.8 MB): 38 MB at most for the cache. New frames compile no new shader: 2 programs after the first frame and after
the sixth. The cost on a GPU has not been measured (none here).

**Built off the page's thread.** A frame's files are fetched, its picture decoded and resampled, its surfels made and packed in a worker of
the layer's own (`lib/presentBuilder.ts` owns it, `lib/presentBuild.worker.ts` runs `buildPresent` of `lib/presentBuild.ts`); the page's thread
only makes Spark's meshes of the arrays it gets (`components/live/presentParts.ts`: a `PackedSplats` given `packedArray` and `numSplats`, a
`SplatMesh` of it, per run). The packing is Spark 2.3.1's `setPackedSplat` with its default encoding, written without three.js
(`lib/presentPack.ts`) so that the worker does not load Spark (2.6 MB) for it; `scripts/present-pack.test.mjs` checks it word for word against
Spark's on 20,000 splats and on a frame's runs, with Node's half-floats and with Float16Array (the browser's). Each run's array is 16 bytes a
splat, padded to whole rows of Spark's texture (`SPLAT_TEX_WIDTH`, 2,048 splats: a `PackedSplats` given a shorter array drops its last row),
and is transferred with the message, not copied: about 0.8 MB for a 256 x 192 frame, 96 KB for a frame of the end-to-end fixture. The page
asks the worker by job id with the track's whole URL (a worker resolves a path against its own script), and tells it to stop a job whose frame
is no longer wanted; the worker aborts its fetches. Where there is no worker (none in the browser, or its script fails to load), the same
`buildPresent` runs on the page, and `window.__present.builder` says `page` (`worker` otherwise).

The page's thread a frame, before (request 78's code, everything on the page, run from a copy of it) and after (the worker), on the 2-core
cloud box in Chromium with software rendering, while other work ran on it: each frame built and made Spark's meshes one after another on a
page that draws nothing, the time of the page's thread's top-level tasks between two marks around each frame in a Chrome trace; the three
ways in turn, three rounds of 12 frames each after untimed warm-up builds, medians of the 36:

| Frames | Before | After: the page's thread | After: the worker's thread | On the page, no worker |
| --- | --- | --- | --- | --- |
| The end-to-end fixture's (64 x 36 depth, 256 x 144 picture) | 11.0 ms | 0.7 ms | 14.1 ms | 11.3 ms |
| The server's size (256 x 192 depth, 640 x 480 picture) | 34.8 ms | 1.6 ms | 52.7 ms | 38.3 ms |

The times follow the box's load (runs one way at a time while it was quieter: the fixture 4.4 ms before, 0.7 after; the server's size 37.0
and 1.2); the page's thread's share does not. In the interleaved runs the three ways gave the same arrays, word for word. At 10 frames a second the
present took more than a third of this machine's page thread before, and takes 1 to 2 % of it now; the worker's thread does the rest, on the
other core. `apps/viewer/e2e/present.spec.ts` ("the worker builds the arrays the page builds, word for word") makes the fixture's
measurement of the worker and the page-only way (with `e2e/fixtures/presentBuilds.ts`), checks their arrays word for word for all 12 frames,
and prints the times; the copy of the old code and the server-size frames were the measurement's alone and are not kept.

**Freeing the view.** A Spark renderer sorts in a worker and reads the splats back from the GPU first; freed with that in flight it rejected
the work where nothing caught it (the page errors "Worker terminate" and "No target" on switching Splat to Mesh, seen before this change too:
1 in 18 switches on a real walk, from `SparkRenderer.dispose`). `SplatView` frees its two renderers, and then the WebGL renderer, once neither
has work in flight, waiting at most `SPARK_IDLE_MS` (3 s); the canvas goes at once. Since, no page error in 26 switches (a rare race: the
counts say little alone; the wait removes its cause).

**The day plays the scan.** On the day's stage (`components/diorama/ScanStage.tsx`), while the playhead is inside the scan's span and the scan
has a track, the stage is the scan's Live at the same seconds into the video, through the same views: the camera at the Live stand (the stand Phone for a scan with a replay), no history,
no figures, and no phone marker or path walked on the mesh. Outside the span it is the place, as before. The stage's `data-live` and the badge
"Live · depth estimate" say which. The point preview is never the stage while a mesh or a splat exists (`bestScene`).

`window.__present` (development and test builds): `{mode, t, alive, splats, offsets, builder}`, the frames on show (their keys), the present
splats drawn, each followed object's offset from where its frame saw it (metres, by id), and where the frames are built (`worker` or `page`).

## The replay

For a scan with a replay, Live is not one frame's sheet but the video's photographs around the playing time, each on its own depth, the nearest in time first and the others in its holes: what is past
the scan's reach is there too, and what the nearest photograph hid is taken from the ones 0.1 to 0.3 s beside it where they agree about it. What none of those saw of the place is filled
from photographs of any time, of what does not move. What moves comes from the nearest photograph
alone, so the present stays the present: nobody is drawn at two times, and each person is one piece. It opens at a stand of its own, **Phone**, on the phone's path; Behind is one click away, and the
stand picked last is remembered. **Walk**, beside the stands, puts a person in it who goes where they like. With **Photos** switched off, for a scan without a replay (one whose track was made before there were replays has none), and from Behind and Above over a trained splat, Live is what this page says above. How it is made, drawn and measured, and what it does over a trained
splat: [scan-replay.md](scan-replay.md).

## The backdrop

Behind and above the phone, most of the picture was never filmed (69% of the simulated walk's, from the Live stand). There the
viewer draws calm sky and ground in the video's own colours, made without a model, in place of a black hole or a painting
([imagined.md](imagined.md)). It is not the Imagined layer: nothing in it is invented, it has no switch and no badge, and all that is said
of it is a tooltip on the view's name ("Where nothing was filmed: soft sky and ground in the video's own colours"). It is soft and
coarse on purpose, so that it does not read as filmed.

**The file** (`ingest/splat/backdrop.py`, numpy and FFmpeg only), from at most `FRAMES` (40) keyframes, their cameras, depths and movers:

```json
"backdrop": {"file": "splat/backdrop.json", "room": null,
             "sky": [{"deg": 0, "rgb": [201, 214, 230]}, {"deg": 5, "rgb": [189, 206, 229]}, "..."],
             "ground": {"plane": -1.46, "file": "splat/backdrop.jpg", "bounds": {"min": [-31.2, -45.8], "max": [32.8, 18.2]}}}
```

- `sky`: the median colour of the keyframes' sky at each elevation of `STOPS_DEG` (0 to 90 degrees over the horizon), a stop that no
  picture looks at having the colour of the one beside it. A pixel is sky when it looks up, no mover covers it, the scan does not trust its
  depth to be within its reach, and it is as plain as a sky (no neighbour differs by over `PLAIN`, 8 levels: a far house is not trusted either,
  but it has windows); and from one stop to the next the sky changes by at most `SKY_STEP` (40 levels), or dark trees on a dusk's horizon would be
  its colour. Null in a room (`capture.json`'s `sky` is 0, the importer's own rule) and where no sky can be told: there `room` has one colour,
  `[{"deg": 0, "rgb": [...]}]`, the median of all that the pictures show over the horizon, a tone of the walls and ceiling, or of the street. One, not
  one an elevation: a room with coloured light high up would get a sky.
- `ground`: a 64 x 64 JPEG of the ground's colour over the level plane `y = plane` (the mesh's own plane where it has one), a metre or more a
  cell, `bounds` its corners' x and z, row 0 the least z: the mean of the pixels that saw each cell by the ground plane's own rules
  (`splat/ground.py`), spread outward from the nearest seen ground and faded over `MARGIN_M` (12 m) to the seen ground's mean at the edge.
- `null` where neither was seen, or no key at all for a scan that has not been given one.

**When.** A dropped video's scan gets it when its world is made (`api/videos.py`, `add_backdrop`); it never fails the scan. A video's scan from
before is given one when it is opened: the viewer asks `POST /moment/{id}/backdrop?date=` once (`lib/useBackdrop.ts`), which answers the entry in
the time it takes to make (409 for a scan that is not a video's), and draws it when it comes. The ask needs the vault's token, which the
desktop app's window has; a browser without it draws an old scan as before. A LiDAR scan has none.

**The drawing** (`components/live/BackdropLayer.tsx`): one triangle over the whole view, one draw call, first in the memory layer's scene with no
depth read or written, so everything the scan holds is over it, the ground's own picture (`GroundLayer`) too. Each pixel is where its ray goes: up, the
sky at that elevation; down, the ground's map where the ray meets the plane, the edge's colour past its edge; over the 2 degrees under the horizon
the one turns into the other. It is in the Splat, Points and Mesh views and on the day's stage, which has no map under a scan to cover; the world page, which
has the real map, draws none. `window.__backdrop.drawn` (development and test builds) says whether it is in.

**Measured** (2026-12-22), the viewer itself in headless Chrome at the benchmark's Live stand cameras (832 x 480, Memory, the Imagined layer off),
against the simulator's true pictures, people left out; "unseen" is the benchmark's own mask, 69% of the picture. PSNR, dB:

| Scan, view | Views | Unseen, black as before | Unseen, with the backdrop | Whole, before | Whole, with |
| --- | --- | --- | --- | --- | --- |
| The walk with people, Mesh | 21 | 4.10 | **15.32** | 5.47 | 15.51 |
| The walk with people, Points | 11 | 4.50 | 15.97 | 5.82 | 16.28 |
| The empty square, Mesh | 11 | 4.41 | 15.88 | 5.74 | 15.91 |

On the same mask flat grey is 11.8, the painter 9.6 and the same colours laid in the picture instead of the world 14.2 (request 82). LPIPS (AlexNet, lower is
nearer) on the unseen part of the first row falls from 0.843 to 0.620 (the painter 0.674, in the picture 0.657). The unseen part
holds some of what these scans do draw, since the mask is of another scan of the walk; where the view was empty the first row is 15.22. The simulator's
sky is one flat colour, which favours any flat sky. On two real videos, one outdoors and one indoors, the colours were looked at, not scored. The scripts that
made this table are not in the repository. It takes 1.1 to 2.8 s for 16 keyframes and 2.2 s for the walk's 58 (40 of them read), on two busy
processor cores. Drawing costs one call and one triangle; with software rendering
the frame rate with and without it is the same within its noise (0.7 to 0.8 a second for the mesh).

**Where a scan ends** its edge lies on the backdrop with no ramp: the ground under both is of one colour, so the seam is quiet. What stood out there was
a row of pale triangles, the mesh's own: Open3D writes the vertex colours it is given, the video's sRGB, where glTF has linear ones, so all of the mesh that
no frame covers was drawn too light (a pavement of 192 levels at 225). The Mesh view makes them linear as it loads a file that Open3D wrote (`MeshView.tsx`,
`madeLinear`).

`services/ingest/tests/test_backdrop.py`, `apps/viewer/tests/backdrop.test.mjs` and `apps/viewer/e2e/backdrop.spec.ts` hold it to this.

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
| The backdrop | `ingest/splat/backdrop.py`, `api/videos.py` (`add_backdrop`, the route); `lib/backdrop.ts`, `lib/useBackdrop.ts`, `components/live/BackdropLayer.tsx`; `tests/test_backdrop.py`, `apps/viewer/e2e/backdrop.spec.ts` |
| The people masks | `ingest/videoscan/people.py` (`find`, `fit`, `union`), `run.py` (MOVING), `track.py` (the frames between), `warm.py` (`Depth.people`); the model: `ingest/items/poses.py` (`load_people`, `Persons`, `fetch_people`); `tests/test_people.py` |
| The things as objects | `ingest/videoscan/objects.py` (the places, the camera holder, the file), `follow.py` (the tracks), `people.py` (`instances`), `trackjob.py` (`place_things`), `api/days.py` (the route); `eval/videoscan/walkers.py`, `town.py`, `objects.py`; `tests/test_objects.py`, `test_follow.py`, `test_instances.py`, `test_objects_town.py`, `test_eval_objects.py`, `walker_town.py` |
