# Imagined views: the painter, the job and what is written (server)

A dropped video's scan is the world the camera saw. A diffusion model can paint what it did not: the walls beyond
the last frame, the ground behind the camera. That is slow (about 20 minutes on the owner's RTX 5070), so it runs
after the world is built, in the background, and what it makes never replaces a real frame: it is kept apart, with
the badge "Imagined N% of this view". What the person sees of it is in [imagined.md](imagined.md); the scan it
starts from is in [splat.md](splat.md#a-plain-video-as-a-scan).

```
scan done -> imagine job (queued behind every scan) -> request (the view, with a mask) -> Depth.close()
          -> services/painter/paint.py (Wan 2.1 VACE 1.3B) -> Depth.start() -> lift -> moments/<id>/imagined/
```

## What it costs (measured, request 67)

Wan 2.1 VACE 1.3B (Apache-2.0, 19.04 GB), diffusers 0.43.0, on the owner's RTX 5070 (12 GB), 81 frames at 832 x 480,
30 steps, guidance 5.0, UniPC `flow_shift` 3.0:

| | |
| --- | --- |
| reading the prompt (the text model, once per prompt) | 92.4 s |
| loading the painter | 72.4 s |
| painting | 914.5 s (29.1 s a step) |
| turning the latents into frames | 66.2 s |
| peak card memory | 9.35 GB |
| the Truck, seen from behind | 34% real, 66% painted; it reads as one place, the surroundings are invented |

The prompt is read once: its embeddings are kept (below), so a later painting skips the 92.4 s and the text model
(several times the painter's size) is not loaded again.

**Not measured here.** Nothing on this page was run on a GPU by the change that wrote it: no real model was
loaded (the 19 GB model is not downloaded in tests), so the hand-off of the card, the real cost of a drop that
stops a painting and the Linux or Windows CUDA environments are from the pieces' own sizes and the numbers
above. Every painting writes what it measured, so the first runs will give the numbers (`vault/logs/imagined.jsonl`,
below).

## When a scan is painted

`api/videos.py` (`paint_later`), after a video scan has made its moment, queues an `imagine` job for it only when
all of these hold (`imagined.job.wanted`):

- the painter pack is installed (`painter_python()`: `DAYCUBE_PAINTER_PYTHON`, which the desktop app always sets to
  where the pack's interpreter will be, else the checkout's `services/painter/.venv`);
- the depth worker's models run on a GPU (`Depth.status()["device"]` is not `None` or `cpu`: on a processor a painting
  would take days);
- the moment has `mesh/scene.glb`, `mesh/frames/index.json` and `splat/cameras.json`.

Otherwise nothing is queued, and the scan is as it was. Imagining is asked for nowhere else.

An imagine job is a job like any other (`GET /jobs/{id}`): `kind` and `stage` are `imagine`, `date` and `moment` are the
scan's, `preempted` counts how many times it gave way to a video, `message` is "Imagining what the video did not
see, step k of N" while the painter runs and `result` is `{day, moment, points, painted_share}`.
`GET /jobs?kind=imagine&moment=ID` is the newest job of that kind for the moment, or `null` (a moment has at most one
active at a time: a second request for it is the first's job).

## What is painted (`ingest/imagined/request.py`)

The camera is the recorded walk seen from the viewer's "Behind" stand (`apps/viewer/src/lib/meshStand.ts`). The
numbers are read from that file and a test reads it again to fail if they drift:

- **Unit.** The mesh's longest side over 8, kept between 0.6 m and 4 m.
- **Stand.** The camera is 1.5 units behind the phone along its heading and 0.75 units up, and looks at the point 2
  units ahead of the phone, level with it. The heading is the phone's level forward averaged over 1 s either side,
  and is the one before when that mean is shorter than 0.1 (a phone looking up, or turns that cancel); before any, it
  is (0, -1).
- **Frames.** 81 frames, 16 a second (5.06 s: the model takes 4k + 1), spread evenly in time over the whole walk,
  832 x 480, the model's own size. Vertical field of view 60 degrees, as the viewer's.
- **Pixels.** Each is the colour of the frame that saw that surface (`splat/anyview.py`: the frame's own depth of the
  mesh must agree within 0.08 m, the experiment's `--agree`), and grey 128 where none did.
- **Mask.** `mask.npy` is true where nothing real is: that is what the model paints.
- **Hits.** `hits.npy` (n, h, w, 3) float32 is the mesh point each pixel's ray meets, NaN where it meets none (the sky,
  what lies beyond the mesh).
- **Reference.** `reference.jpg` is the keyframe nearest the middle of the walk. The request says `reference: false`:
  the one painting measured did not use it, and `paint.py` shows the model a reference only when asked.
- **Prompt.** One sentence, `request.PROMPT`: "The same place, continuing naturally in the same light and style: a
  photographic, realistic phone video." It names nothing: the real pixels around a hole already say what is there, and
  a noun that is wrong would be painted into them. It is not measured against other wordings.
- **Settings.** 30 steps, guidance 5.0, shift 3.0, seed 0 (the model documentation's settings for 480p).

`request.json` holds all of these and `real_share`, the share of the clip's pixels that some frame saw (the badge
says the rest). The arrays are `.npy` files written frame by frame (the core has no video reader, and the
whole clip's hits are 388 MB).

## The painter (`services/painter`)

A pack, as `services/poses` is: its own `pyproject.toml` and `uv.lock`, installed by the desktop app into
`packs\painter` with `uv sync --locked`, so the GPU stack stays out of the receiver.

- **Environment.** torch 2.9.1 from the cu128 index on Windows and Linux, diffusers 0.43.0, transformers 5.24.1,
  accelerate, ftfy, sentencepiece, protobuf, imageio with imageio-ffmpeg, pillow, numpy; Python as the core's. The lock
  has 77 packages.
- **`paint.py REQUEST MODEL`.** The experiment's path as product code. The text model is read alone and let go; its
  embeddings are kept in `HF_HOME/daycube-prompts` by a hash of the prompt, the negative prompt and the model; the
  painter and the VAE run with model offload; the latents are saved (`latents.pt`) before decoding, so a failure in
  decoding keeps the minutes of painting; an out-of-memory decode is tried again in tiles; real pixels are put back
  exactly (the model's are used only where the mask is true). It writes `filled.mp4` (with the badge), `painted.npy`
  (unbadged, which the lift reads), `run.json` (settings, seconds, card memory) and `progress.txt` (`step k/N` as each
  step ends); on failure, `error.txt`. The settings come from `request.json`, none from constants in the file. It never
  downloads: `MODEL` is a folder, or an id already in `HF_HOME`.
- **`paint.py --fetch MODEL_ID`.** Downloads the model into `HF_HOME`: what the pack's install runs after `uv sync`
  (`Wan-AI/Wan2.1-VACE-1.3B-diffusers`, into the same `packs\painter.log`; a failure fails the install).
- **`paint.py --tiny OUT`.** A pipeline of the real classes with random weights (a few hundred kilobytes), for tests.

**Size of the environment**, computed from the wheels' own tables of contents (the Linux environment was not
installed here: the disk holds 6 GB):

| | Download | Installed |
| --- | --- | --- |
| Linux, torch 2.9.1+cu128 | 4.20 GB | 7.35 GB |
| Windows, torch 2.9.1+cu128 | 2.97 GB | 4.85 GB |
| the test environment here (torch on the CPU index) | | 1.2 GB |

With the model that is about 24 to 27 GB; the tools page says "about 30 GB" to leave room for the cache.

## One card, and a video that is dropped

The painter needs about 9.4 GB and the warm depth models about 3 GB of a 12 GB card, so they take turns
(`imagined.job.imagine`):

1. The request is made first, on the processor, with the depth models still loaded: a drop in those minutes is served
   at once, and the painting is asked about between views (`stopped`).
2. `Depth.close()`. How long it took is `depth_close_s` in the log.
3. `paint.py` runs as a child in the pack's environment. The job reads `progress.txt` once a second and tells each new
   step.
4. `Depth.start()`, whichever way the painter ended, and the job waits for the models (at most 300 s) so that what
   the hand-over cost is on record: `depth_restart` is their `load_s` and `warm_s`.
5. `lift.write`.

**A drop wins.** Scans are ahead of paintings in the queue, and a painting that is running asks once a second whether
a video waits (`Jobs.dropped`). If one does: the painter is terminated (killed after 10 s if it does not leave), the
depth models are started again, the job is queued again behind the scan with `preempted` one more, and the painting
**begins again from the start**: it is not resumed, because the saved latents are of a finished painting and a run
that is stopped has none. What it costs the drop is the painter's exit (seconds) and then the depth models' load
and warm-up: on the RTX 5070, 9.9 s and 19.8 s to load the two (docs/splat.md), and a warm-up that has not been
timed (its first call took 6.1 s for 6 pictures). So a dropped video waits about 30 s and more for its first frame
where it would have waited none, and the painting it stopped loses its minutes (up to about 20).

Every painting, whichever way it ends, appends a line to `vault/logs/imagined.jsonl`: `status` (`complete`, `failed` or
`preempted`), `moment`, `preempted`, the request's `real_share` and seconds, `depth_close_s`, `depth_restart`, the
painter's `run.json` (steps, the times above, peak card memory), and the points made. The working folder
`derived/imagined/<date>/<moment>/` is removed when the painting ends or is stopped; one that failed keeps `paint.log`,
`error.txt` and `request.json`, not the arrays.

## Written back (`ingest/imagined/lift.py`)

A painted pixel (mask true) whose ray met the mesh becomes a point: the mesh point of `hits.npy`, in the colour the
model gave the pixel. Points are merged per voxel of the mesh (`scene.json` `mesh.voxel_m`): one point a voxel, at the
mean of the places its pixels met the mesh, in the mean of their colours.

Into the moment, `imagined/`:

| File | What |
| --- | --- |
| `points.bin` | little-endian, 16 bytes a point: x, y, z as float32 (metres, the frame of `mesh/scene.glb`, y up), r, g, b as uint8, one pad byte |
| `chase.mp4` | `filled.mp4` of the painter: the view with the badge |
| `imagined.json` | `made`, `model`, `steps`, `seconds`, `real_share`, `painted_share`, `points`, `pixels` (how many painted pixels the points stand for), `voxel_m`, `layout` (the words above), `preempted` if it was stopped before |

and `scene.json` gets `imagined: {points, chase, painted_share}` (names in the moment's folder, as `mesh` has its `file`).
The moment endpoint (`GET /moment/{id}?date=`) carries `imagined: {points, count, voxel_m, chase, painted_share, made}`
with the same two names, or `null` for a moment with none or whose files do not parse; the viewer makes each the
URL of the vault's file (`/vault/{date}/moments/{id}/imagined/points.bin`, served as `application/octet-stream`, and
`.mp4` as `video/mp4`). A second painting replaces the first. Forgetting a span removes `derived/imagined/`
with the other derived files, and importing the same capture again keeps `imagined/`.

**Not done.**

- **No hit, no point.** A pixel whose ray met nothing (the sky, what lies beyond the mesh) stays in the clip alone: it
  makes no point, and the clip is the only place it is seen.
- **Real wins, now.** Points are made only from mask pixels, which by construction no frame saw. A real frame that
  sees such a place later does not take its points away (v1): a moment is made once, and the viewer draws the mesh over
  the points.
- A painting is not resumed after a drop; it begins again.
- Not measured: the hand-over of the card on a GPU (`depth_close_s`, `depth_restart`), a first painting on the
  Linux CUDA environment, other prompts.

## Tests

- `tests/test_painter.py` runs `paint.py` end to end on `--tiny` in the painter's own environment (skipped where it is
  not installed; it was run once here in a CPU environment of the same locked versions): the files left, real pixels
  exact where the mask is false, the badge, the steps told, the prompt kept and read once, an error left for a person,
  nothing downloaded.
- `tests/test_imagined_request.py` on a box room (`tests/imagined_room.py`): the stand's offsets, read from the viewer's
  source, the even spread, the mask exactly where no frame sees, hits NaN off the mesh.
- `tests/test_imagined_lift.py`: voxel merging, colours, the files, a second painting, no points, the moment
  endpoint's `imagined`.
- `tests/test_imagined_job.py`: queued only with the pack and a GPU, `Depth.close` and `start` around it, a drop ending a
  sleeping stand-in painter and the job queued again behind the scan, a failing painter, the step messages and
  `GET /jobs?kind=&moment=`.
- `cargo test` in `apps/desktop/src-tauri`: the pack, `DAYCUBE_PAINTER_PYTHON` always set, the model fetched after the
  sync into the same log, and a fetch that fails.
