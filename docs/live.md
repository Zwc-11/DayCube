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
it puts in the world (the free-space test): the share of the views that see the place that look through it is at least
`MOVER_SHARE` (0.5), and at least `MOVER_MIN_VIEWS` (2) do; a view whose own nearer surface hides the place says nothing.
The nearest `MOVER_VIEWS` (16) views are asked, the mask is grown by `MOVER_GROW` (2 px at 256 columns). A person who
stands where they are for the whole clip is not a mover: every view agrees. Measured on the synthetic hall of
`tests/moving_room.py` (a box that stays, a walker crossing in 3 s of 8, 12 keyframes): 97% of the walker's pixels, 2.1% of
the pixels away from a silhouette marked wrongly (mostly single pixels, 3 x 3 after the growing), and 5% of all pixels marked
against 1.4% that are the walker; a person who stays: none of their pixels. Cost: about 98 ms a view at 504 x 378, about 88 ms
a picture of the track.

**Frames.** A frame at a keyframe's time is the keyframe: the capture's pose, its settled depth and its stored mask. The
others are put through the pose model in windows of two keyframes and up to `CHUNK` (4) pictures between them (the first two
or last two keyframes for the pictures before and after them), and laid on the world through those two keyframes: the scale
from the median ratio of the depths they share, then the rotation and place from the two cameras (`track.lay`, as
`join.join` lays a window on the one before). The pose is in exactly the frame of `splat/cameras.json`. `t` is seconds into the
video; `cameras.json`'s `t` is from the first keyframe, so the two differ by that keyframe's time. Depth past the capture's
`reach_m` is 0.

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
