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

## Where it lives

| What | File |
| --- | --- |
| Drop, choice, the scan's chip, the view's life | `components/shell/VideoDrop.tsx`, `ChooseVideo.tsx` |
| The view, the scene | `components/live/LiveWorld.tsx`, `LiveScene.tsx` |
| Polling, fetching, building | `lib/useLiveSheets.ts` |
| Half-floats, sheets, axes, the start view | `lib/liveSheet.ts` (`scripts/live-sheet.test.mjs`) |
| The video's first frame | `lib/firstFrame.ts` |
| The routes | `packages/api-client/src/index.ts` (`liveFrames`, `liveFile`, `liveSeen`) |
