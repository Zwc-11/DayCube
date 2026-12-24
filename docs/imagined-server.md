# Imagined views: the painter, the job and what is written (server)

A dropped video's scan is the world the camera saw. A diffusion model can paint what it did not: the walls beyond
the last frame, the ground behind the camera. That is slow: about 20 minutes on the owner's RTX 5070 with the settings
measured so far (30 guided steps, request 67); the default since request 79 (rCM, 4 network passes) painted a real walk
in 129 s on that card (2026-12-10), with loading and decoding on top ("What it costs", below). **No scan is painted by
itself now**: no painting has beaten filling the holes without a model ("When a scan is painted", below). Where one is
painted, it is after the world is built, in the background, before the world's training, and what it makes never replaces a
real frame: it is kept apart, with the badge "Imagined N% of this view". What the person sees of it is in [imagined.md](imagined.md); the scan it
starts from is in [splat.md](splat.md#a-plain-video-as-a-scan).

```
scan done -> imagine job (queued behind every scan and track) -> request (the view, with a mask) -> Depth.close()
          -> services/painter/paint.py (Wan 2.1 VACE 1.3B) -> Depth.start() -> lift -> moments/<id>/imagined/
          -> the training (splat job), which learns from the painted views only where it is told to (off: `TRAIN_ON_IMAGINED`)
```

## What it costs

**The old settings (LEGACY), measured in request 67.** Wan 2.1 VACE 1.3B (Apache-2.0, 19.04 GB), diffusers 0.43.0, on
the owner's RTX 5070 (12 GB), 81 frames at 832 x 480, UniPC with `flow_shift` 3.0, 30 steps with guidance 5.0 (two
network passes a step), the model on the card only while it works (model offload), the VAE in float32:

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

**The first run of the fast painter** (the benchmark below, on the owner's RTX 5070: 12,227 MiB, Windows, torch
2.9.1+cu128, attention `efficient_attention`; a real walk, 43% painted). It is the build before the memory fixes below:

| setting | painted at | paint | a step | decode | all | peak | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rcm4 | 832 x 480 | 129.3 s | 19.2 s | 218.2 s | 385.9 s | 12.50 GB | past the 11.51 GB free: spilled |
| rcm2 | 832 x 480 | 78.4 s | 17.9 s | 203.5 s | 295.8 s | 12.51 GB | spilled |
| rcm4-640 | 640 x 368 | 116.4 s | 22.2 s | 14.4 s | 144.1 s | 8.88 GB | |
| legacy | 832 x 480 | stopped after 5 of 30 steps (38 min) | 46, 70, 100, 482, 652 s | | | | spilled |

On Windows the driver's system-memory fallback lets an allocation past the card's physical memory spill into the
computer's memory instead of failing: nothing raised out-of-memory, the work slowed many times over (the decodes at
832 x 480 took 15 times the one at 640 x 368, the old settings' steps 14 times their first). Two causes: the plan
counted the network's pass and not the VAE's encoding and decoding of the clip, and the steps of the old settings
grew slower while nothing in their loop grows (UniPC keeps two latent-sized predictions, guidance one more, 8.4 MB
each): the memory over the card is what the driver pages. The quality of these paintings is not scored (a real walk
has no truth); the simulated walk is.

**Card memory, now** (`paint.needs`, `paint.Card`). PyTorch's allocator is held to the memory free when the painter
starts less `CARD_MARGIN_GB` = 0.5 GB (`torch.cuda.set_per_process_memory_fraction`; the margin, not measured, for what
the process takes outside the allocator after the start, the libraries' kernels and handles, and what the desktop may
add): past it an allocation raises out-of-memory in every phase instead of spilling. The plan, in bytes from the
model's sizes and shapes:

| | 832 x 480 (32,760 tokens) | 640 x 368 (19,320 tokens) |
| --- | --- | --- |
| the transformer, bfloat16: 2.154 billion weights (rCM's base 1.419, VACE's 0.735) | 4.31 GB | 4.31 GB |
| the VAE, bfloat16 (127 million weights) | 0.25 GB | 0.25 GB |
| a pass: 15 VACE hints with the hidden and control states, the feed-forward's two activations, plus a quarter; with guidance, the conditional prediction kept through the second pass (8.4 MB) | 3.61 GB | 2.13 GB |
| the VAE's encoding or decoding of the clip: `VAE_BYTES_PER_PIXEL` 19,880 bytes a pixel of the frame, calibrated on rcm4's 12.50 GB peak at 832 x 480 less the two models' weights (7.94 GB); it predicts 9.24 GB for rcm4-640, which peaked at 8.88 GB | 7.94 GB | 4.68 GB |
| whole: both models and the larger of a pass and the coding | 12.50 GB | 9.24 GB |
| offloaded: each model with its own work, one at a time | 8.19 GB | 6.43 GB |
| decode: the VAE and its coding, the network let go first | 8.19 GB | 4.94 GB |

With the 11.51 GB free of that run the budget is 11.01 GB. So every setting at 832 x 480 (legacy, rcm4, rcm2) is
offloaded and peaks at about 8.19 GB, decoding whole frames; every setting at 640 x 368 runs whole and peaks at about
9.24 GB. Model offload moves the network onto the card once, at its first pass, and it stays there through the steps:
a few seconds, not a cost per step. Before the decode the network is moved off the card for good (`let_go`: its
weights onto the meta device, the pipeline's hooks removed), whatever else still refers to the pipeline; the decode is
in tiles when the coding is over what is left of the budget, or when the VAE's own part is over it from the start.

**Out of card memory, in any phase** (`run.json` `retries`): during the encoding or the steps, the painting starts again
from the beginning with model offload (the same sampler, seed and noise: the same pixels); during the decode, it
decodes again in tiles. Offloaded or in tiles already, it fails. `run.json` has `card_total_gb`, `card_free_gb`,
`card_budget_gb`, `need_gb` (the plan above), `offload` and `offload_reason`, `decode` (`whole` or `tiles`) and
`decode_reason`, `card_allocated_gb_before_decode`, `peak_gb` and `peak_reserved_gb`.

**Not measured here.** The plan's coding rate rests on one run; the margin is not measured; nothing on this page after
that run was run on a GPU. The hand-off of the card, the real cost of a drop that stops a painting and the Linux CUDA
environment are from the pieces' own sizes and the numbers above. Every painting writes what it measured, so the next
runs give the numbers (`vault/logs/imagined.jsonl`, below).

## When a scan is painted

By itself, never, as shipped: `imagined.job.BY_ITSELF` is `False`. On the simulated walk (21 of its 81 views, the owner's PC,
2026-12-11) the pixels no frame saw were closer to the truth filled without a model, the video's sky colour above the
horizon and the nearest ground colour below it, than under any painting:

| the 69% no frame saw | PSNR | LPIPS (AlexNet, lower is better) |
| --- | --- | --- |
| no model: sky colour, nearest ground | 14.21 dB | 0.657 |
| rcm4, the default | 9.58 dB | 0.674 |
| rcm2 | 9.74 dB | 0.690 |
| legacy, 30 steps | 10.69 dB | 0.682 |
| left grey | 11.77 dB | 0.736 |

It is turned on again when a setting of the repair ("Repair", below) beats that fill on both. `imagined.job.imagine` paints a
scan whatever the constant says; no route of the API asks for it.

With `BY_ITSELF` on, `api/videos.py` (`paint_later`), after a video scan has made its moment, queues an `imagine` job for it only
when all of these hold (`imagined.job.wanted`):

- the painter pack is installed (`painter_python()`: `DAYCUBE_PAINTER_PYTHON`, which the desktop app always sets to
  where the pack's interpreter will be, else the checkout's `services/painter/.venv`);
- the depth worker's models run on a GPU (`Depth.status()["device"]` is not `None` or `cpu`: on a processor a painting
  would take days);
- the moment has `mesh/scene.glb`, `mesh/frames/index.json` and `splat/cameras.json`.

Otherwise nothing is queued, and the scan is as it was.

**Before the training.** The jobs of a scan run in this order (`api/jobs.py`, `RANK`): the video, its track, its painting,
its training (`VIDEO, TRACK, IMAGINE, SPLAT, AGAIN` = 0 to 4). The training does not learn from painted views as shipped
(`TRAIN_ON_IMAGINED` in `splat/run.py` is `False`, for the numbers above). With it on, the training takes the moment's painted views
when it starts if the painting completed, and trains without them if it failed, was never queued (no pack, no GPU) or kept no
views ([splat.md](splat.md#painted-views-in-the-training-set)). A painting that fails,
the painter's own failure or a stall (below), ends its job `failed` and the training runs next, without painted views
(`tests/test_imagined_job.py`). A painting that gives
way to a dropped video is queued again at its own rank, so it still runs before its moment's training; the painter's card
memory (9.35 GB measured at the peak with the old settings and model offload; about 8.2 GB derived for the default at
832 x 480, which now runs offloaded, `needs`) does not fit beside Brush's anyway.

An imagine job is a job like any other (`GET /jobs/{id}`): `kind` and `stage` are `imagine`, `date` and `moment` are the
scan's, `preempted` counts how many times it gave way to a video, `message` is "Imagining what the video did not
see, step k of N" while the painter runs and `result` is `{day, moment, points, painted_share, views, sampler, steps,
peak_gb, seconds}`: the points and views written (below), the painter's sampler, steps and peak card memory (its
`run.json`), and the job's own seconds from the request to the points.
`GET /jobs?kind=imagine&moment=ID` is the newest job of that kind for the moment, or `null` (a moment has at most one
active at a time: a second request for it is the first's job).

**The installed app's video test** (`apps/desktop/scripts/video-test.ps1`, step 6a, before the trained splat) asks
`GET /api/packs/painter`. With the pack installed it follows the moment's painting to its end, up to `IMAGINE_WAIT_S` =
1,800 s (an estimate: the legacy painting's 1,145 s in the painter with the request, the hand-over and the lift around it;
the rCM default is not measured), and records `imagine: {status, seconds, sampler, steps, painted_share, peak_gb}` from the
job's result (`none` where no job was queued, a failure fails the test); without it, `imagine: {status: "no pack"}`. The
splat's record gets its `imagined` entry and `imagined_views`. The app is held open the painting's wait longer. Not run here:
the box has no Windows and no PowerShell.

## What is painted (`ingest/imagined/request.py`)

The camera is the recorded walk seen from the viewer's Live stand: the stand the Splat view's Live and the day view
follow, the view the owner watches (`LIVE_STAND` in `apps/viewer/src/lib/trackPlayer.ts`, which is `behind`, with
that stand's offsets in `apps/viewer/src/lib/meshStand.ts`). The numbers are read from those files and a test reads
them again to fail if they drift:

- **Unit.** The mesh's longest side over 8, kept between 0.6 m and 4 m.
- **Stand.** The camera is 1.5 units behind the phone along its heading and 0.75 units up, and looks at the point 2
  units ahead of the phone, level with it. The heading is the phone's level forward averaged over 1 s either side,
  and is the one before when that mean is shorter than 0.1 (a phone looking up, or turns that cancel); before any, it
  is (0, -1). The phone's pose is `splat/cameras.json`'s, linear between its samples.
- **Frames.** One clip (`CLIPS` = 1: one painting a scan) of 81 frames, 16 a second (5.06 s: the model takes 4k + 1),
  spread evenly in time over the whole walk, 832 x 480, the model's own size.
- **Lens.** The viewer's for a scan with a camera path (`SplatView.tsx`, `MeshView.tsx`): a vertical field of view of the
  recording's long side (`cameras.json` `fov_long_deg`), at most 80 degrees; a test reads the 80 from both files.
  Before request 79 it was 60 degrees, the viewer's for a scan without a path, which no painted scan is: the simulated
  walk's lens is 66.05 degrees and a real phone video's 66.75, so the painting now covers what the Live view shows to
  its edges.
- **Pixels.** Each is the colour of the frame that saw that surface (`splat/anyview.py`: the frame's own depth of the
  mesh must agree within 0.08 m, the experiment's `--agree`), and grey 128 where none did.
- **Mask.** `mask.npy` is true where nothing real is: that is what the model paints.
- **Hits.** `hits.npy` (n, h, w, 3) float32 is the mesh point each pixel's ray meets, NaN where it meets none (the sky,
  what lies beyond the mesh).
- **Prompt.** One sentence, `request.PROMPT`: "The same place, continuing naturally in the same light and style: a
  photographic, realistic phone video." It names nothing: the real pixels around a hole already say what is there, and
  a noun that is wrong would be painted into them. The repair can name what the scan found ("Repair", below).
- **Settings.** `request.SETTINGS`: sampler `rcm`, 4 steps, guidance 1.0 (none), `sigma_max` 80, seed 0. The old
  settings stay as `request.LEGACY`: sampler `unipc`, 30 steps, guidance 5.0, shift 3.0 (the model documentation's for
  480p, what request 67 measured).
- **Cameras.** `cameras` is each view's camera, so that a painted frame can be a training view (`size` [w, h]; `K`, in
  pixels: square pixels, the centre of the picture on the axis, the centre of pixel (i, j) at (i + 0.5, j + 0.5); `c2w`,
  one 4 x 4 a frame, OpenCV axes (x right, y down, z forward, as a track's `frames.json`) to the world of
  `mesh/scene.glb` and the capture's poses, metres, +y up; `t`, the video's time of each frame; `convention`, the token
  `"opencv"`, which the training checks; `axes`, the same in words). Where views have a lens of their own (a repair's
  anchors), `focal` lists every view's focal length, in `K`'s place; the views kept for the training are the others alone, so
  their `cameras.json` never has it. A test puts every mesh point a pixel's ray met back on that pixel's centre through them,
  with anchors and without.

`request.json` holds all of these, the rate, `clips`, `stand`, `fov_deg`, the repair asked for and `real_share`, the share of
the clip's pixels that some frame saw. The arrays are `.npy` files written frame by frame (the core has
no video reader, and the whole clip's hits are 388 MB).

## The painter (`services/painter`)

A pack, as `services/poses` is: its own `pyproject.toml` and `uv.lock`, installed by the desktop app into
`packs\painter` with `uv sync --locked`, so the GPU stack stays out of the receiver.

- **Environment.** torch 2.9.1 from the cu128 index on Windows and Linux, diffusers 0.43.0, transformers 5.24.1,
  accelerate, ftfy, sentencepiece, protobuf, imageio with imageio-ffmpeg, pillow, numpy; Python as the core's. The lock
  has 77 packages.
- **`paint.py REQUEST MODEL`.** The text model is read alone and let go; its embeddings are kept in
  `HF_HOME/daycube-prompts` by a hash of the prompt, the negative prompt and the model. The painter (and, for `rcm`, rCM's
  base weights over VACE's) and the VAE are loaded in bfloat16; they go on the card whole when the free memory at that
  moment holds the plan's `whole` (above), else with model offload; a painting that runs out of card memory is
  recovered as "What it costs" says. The VACE context is built by diffusers' `WanVACEPipeline` as always (the sampler
  is handed to it in the shape of a scheduler). The latents are saved
  (`latents.pt`) before decoding, so a failure in decoding keeps the painting; the network is let go, and the VAE
  decodes in bfloat16, again in tiles on running out of card memory; the real pixels that are kept are put back exactly (the
  model's are used only where it was to paint, and the badge counts all of those). A `size` smaller than the arrays is painted at that size (the mask scaled so that
  no hole shrinks) and scaled up to the view before the real pixels go back. It writes `filled.mp4` (with the badge),
  `painted.npy` (unbadged, which the lift reads), `run.json` and `progress.txt`; on failure, `error.txt`.
  `progress.txt` gets a line as each phase starts, so that the job's stall limit sees life in the silent ones too:
  `prompt`, `load`, `encode N frames at WxH` (VACE's encoding of the view, then the first step), `step k/N` as each
  step ends, `decode`, `done` (and, before a second try, the reason for it). `run.json` has the settings (`sampler`,
  `steps`, `guidance`, `sigma_max` or `shift`, `size`, the view's size, `frames`, `seed`), the seconds of each phase
  (`prompt_s`, `load_s`, `paint_s`, `step_s`, `decode_s`), the card's plan and what happened ("What it costs"), `sdpa`
  (the kernel PyTorch's attention dispatcher picks for the painter's attention), `torch`,
  `diffusers` and `device` (the GPU's name). The settings come from `request.json`, none from constants in the file.
  It never downloads: `MODEL` is a folder, or an id already in `HF_HOME`.
- **`paint.py --fetch MODEL_ID`.** Downloads the model into `HF_HOME`, then the rCM weights beside it (below): what the
  pack's install runs after `uv sync` (`Wan-AI/Wan2.1-VACE-1.3B-diffusers`, into the same `packs\painter.log`; a failure
  fails the install). A second fetch finds both and downloads nothing.
- **`paint.py --tiny OUT`.** A pipeline of the real classes with random weights (a few hundred kilobytes), and rCM
  weights for it made the way `--fetch` makes them (a checkpoint in rCM's layout, `rcm_layout`, converted), for tests.
- **`paint.py --bench REQUEST OUT --settings NAME[,NAME...]`.** The benchmark's painter (below). A request's own
  `bench.json` (a name to the settings it changes) goes before the names in the file.

**Size of the environment**, computed from the wheels' own tables of contents (the Linux environment was not
installed here: the disk holds 6 GB):

| | Download | Installed |
| --- | --- | --- |
| Linux, torch 2.9.1+cu128 | 4.20 GB | 7.35 GB |
| Windows, torch 2.9.1+cu128 | 2.97 GB | 4.85 GB |
| the test environment here (torch on the CPU index) | | 1.2 GB |

With the model that is about 24 to 27 GB; the tools page says "about 30 GB" to leave room for the cache. The rCM
weights add 2.84 GB beside the model (their 2.84 GB download is deleted once they are converted).

**The rCM weights.** rCM (score-regularized continuous-time consistency) distils Wan 2.1 T2V 1.3B to 1 to 4 network
passes. The checkpoint is `rCM_Wan2.1_T2V_1.3B_480p.pt` of [worstcoder/rcm-Wan](https://huggingface.co/worstcoder/rcm-Wan)
(model card: licence apache-2.0, base model Wan-AI/Wan2.1-T2V-1.3B, "unofficial rCM models for Wan, reproduced by
Tsinghua University"), at revision `142d77a3`, 2,838,262,729 bytes, sha256 `3baa20e8...7370a`; the code it links,
[NVlabs/rcm](https://github.com/NVlabs/rcm), is Apache-2.0. `--fetch` downloads it, checks the size and the sha256,
reads it through a memory map and writes the base part of diffusers' `WanVACETransformer3DModel` in its key layout to
`<model>/transformer_rcm/` (2.84 GB, bfloat16, with `source.json`), then deletes the download. The conversion
(`rcm_to_diffusers`): the names lose the checkpoint's `net.` and are renamed by diffusers' own Wan table
(`scripts/convert_wan_to_diffusers.py` of 0.43.0, `TRANSFORMER_KEYS_RENAME_DICT`, the text-to-video entries: the time
and text embedders, the attention layers, the feed-forward, the head, and Wan's norm3 as diffusers' norm2); the patch
embedding, which rCM runs as a Linear over patches flattened channel first, goes back into the Conv3d it equals
(1536 x 64 to 1536 x 16 x 1 x 2 x 2); the training's four tallies (`accum_*`) are left out, as the official loader
leaves them. Every base name of the model must be there, no other, every shape the same, or it stops. Once, outside
the tests, the real file was mapped onto the real 1.3B configuration built on the meta device: 829 entries, the 4 tallies
left out, 825 tensors for 825 base names (1,418,996,800 weights), none missing, none unexpected, every shape equal;
the 439 VACE names stay the model's. A painting with `rcm` loads them over VACE's base; without them it stops and says
to run `--fetch`.

**The sampler** (`RcmSampler`) is the official loop's behaviour (NVlabs/rcm `rcm/inference/wan2pt1_t2v_rcm_infer.py`,
the sampling loop of its `__main__`; TurboDiffusion's `turbodiffusion/inference/wan2.1_t2v_infer.py`, Apache-2.0, has
the same): the times are TrigFlow's `atan(sigma_max)` (80, the script's default), then 1.5, 1.4, 1.0 for as many as the
steps need (1 to 4 steps), then 0, each turned into rectified flow's `sin t / (cos t + sin t)`: for 4 steps 0.9877,
0.9338, 0.8529, 0.6090, 0. The state starts as noise times the first time; each step gives the network `1000 t` in
bfloat16 (988, 932, 852 and 608: the official loop casts the time with the latents) and sets
`x = (1 - t_next) (x - t v) + t_next z`, the clean picture `x - t v` noised again to the next time with fresh noise.
No guidance: one pass a step.

**VACE on rCM's base** is not trained: VACE's blocks were trained beside the original base and now read rCM's
embedded picture, time and text. That they can drive a distilled base without retraining is evidence from
[arXiv 2602.14381](https://arxiv.org/abs/2602.14381) (pretrained VACE weights on five Wan 2.1 distilled pipelines,
inpainting and outpainting), not proof; the benchmark decides.

### The benchmark (`eval/imagined/`)

How good and how fast is each setting? `paint.py --bench REQUEST OUT --settings NAME,...` paints one request under the
named settings (`paint.BENCH`) one after another, each in `OUT/NAME/` with its `run.json`, `painted.npy` and an
unbadged `painted.mp4` (for scoring; the sheets below mark it as imagined); a setting that fails leaves `error.txt`
and the next runs. The settings: `legacy` (`request.LEGACY`), `rcm4` (the default), `rcm2`, and `rcm4-640`, rCM in 4
steps at 640 x 368: a pass is dominated by attention, which grows with the square of the tokens, and this size has 59%
of 832 x 480's (19,320 of 32,760), so about 35% of its attention, keeps the aspect within 0.4% and both sides
multiples of 16; it is painted small and scaled up, so the score shows what the speed costs in sharpness. A test
checks that `legacy` and `rcm4` are the request's.

- **`truth.py SIM MOMENT REQUEST [--frames A:B:STEP]`** (`uv run python eval/imagined/truth.py`): for a request made from the simulated
  walk's scan (`eval/videoscan/town.py`'s walk), what the simulator truly shows from each request camera. The scan is
  carried onto the simulator as `behind.py` carries it (its fit on what the cameras saw; the walk's time at the video's
  0 from the keyframes matched to its pictures), and Blender renders town.py's square from there, its people posed at
  that moment: `truth/NNNN.png`, and `NNNN.valid.png`, 0 where one of the people stands (a scan is made without them,
  so what is painted is the place alone). About 15 s a view on two processor cores at 16 samples.
- **`score.py REQUEST [RESULTS]`** (numpy and Pillow only, so it runs in the painter's environment): over the frames with
  a truth and where it is the place, PSNR (all pixels and channels at once), SSIM (Wang et al.'s 11-tap Gaussian
  window, sigma 1.5, each channel, averaged over the pixels) and, where the `lpips` package is installed (it is no dependency
  of the product), LPIPS (AlexNet's map, averaged over the pixels) of each setting's painting against the truth, over the
  pixels no frame saw and over the `whole` place; the same for the real pixels (`render`: the real-only render's own
  error), for the pixels no frame saw left grey (`grey`) and for the request's fill without a model (`fill`, where it has a
  `fill.npy`): **the fill is what a painting must beat** (`beats_fill`: more PSNR and, where there is LPIPS, less of it);
  `painted_share`; and a contact sheet a setting (truth | real-only render | fill | painting, the painting marked
  "Imagined"). `score.json` holds them with each run's settings, seconds, `peak_gb` and `offload`. `--frames` keeps the
  scored frames of each painting as JPEG, from which it can be scored again elsewhere.
- **The first launcher** for the owner's PC was delivered outside the repository (it holds a real walk): it unpacks
  `requests.zip` into `requests\` the first time (each request's `request.json`, `src.npy` and `mask.npy`, and the
  simulated walk's `truth\NNNN.png` and `NNNN.valid.png`: what `--bench` and `score.py` read; 77.5 MB packed, 302 MB
  unpacked), finds the installed app's painter pack and `paint.py`, runs `--fetch` (the rCM weights, once), `--bench` on
  each request folder under `rcm4,rcm2,rcm4-640,legacy` (the fast ones first) and `score.py` where a request has a
  truth, and writes `results\` with `log.txt` (UTF-8) and `bench.json`. Two requests: the simulated walk with its
  truth, and a real walk without.

**Reading the results.** Speed: `paint_s` and `step_s` of each setting against `legacy`'s (and against request 67's
914.5 s); `load_s` and `decode_s` beside them, `peak_gb` and `offload` for the card. Quality, on the simulated walk:
a setting's painted PSNR and SSIM against `grey`'s (above it: the painting is closer to the place than leaving it grey)
and against `legacy`'s (the old painter's); `render` is the ceiling the real pixels set; the sheets show what the
numbers mean. The real walk has no truth: its sheets and clips are looked at. The simulated walk's request made here
(81 views, the fit's scale 0.949, the walk 0.2 s ahead of the video), scored without a painting:

| simulated walk, 81 frames | PSNR | SSIM |
| --- | --- | --- |
| real pixels, the real-only render against the truth (`render`) | 13.28 dB | 0.182 |
| painted pixels left grey (`grey`) | 11.81 dB | 0.552 |
| painted share of the place (people left out) | 69.0% | |

The real pixels' own error is large. It is not their colour (the scan's frames are the walk's pictures to 2.6 grey
levels on average): it is the render from a place no frame stood, where each surface takes the colour of the frame
that saw it from the nearest direction, poles and edges smear, and the fit is good to centimetres, not to pixels.
`grey`'s SSIM is higher than `render`'s because flat grey against a flat sky has no structure to get wrong. So a
painting is read against both: above `grey`'s PSNR it is closer to the place than nothing; near `render`'s it is as
good as the real pixels around it; and SSIM is read on the sheets, not alone.

**Tests.** `tests/test_painter_rcm.py` (in the painter's environment, skipped without it; the reference numbers are
`tests/rcm_reference.json`, from a transcription in plain torch of the official network and loop, files and lines in
it, run once outside the repository; not from a run of the official code):
a checkpoint in rCM's layout converts into every base name and no other, and one short of a weight is refused by
name; the converted network gives the reference network's output within 1e-4 (VACE's hints scaled to 0), and not with
the patch embedding's axes swapped; the sampler's times, the network's times and every state equal the reference loop's
for 1, 2 and 4 steps. `tests/test_painter.py` paints with both samplers, at a smaller size, without the rCM weights and
through `--bench`; it reads every phase's line in `progress.txt`; and, with a pretend card (its free and allocated
memory) and the pipeline or the decode made to run out of card memory once: the allocator held under the free memory,
the network off the card at the decode, offload and tiles chosen for a small card, tiles for a crowded one, a painting
that ran out of memory before or after its first step painted again offloaded (the same pixels as one never stopped), a
decode that ran out done again in tiles, and a painting offloaded already failing. `tests/test_eval_imagined.py` scores fictional paintings whose errors are known.

## Repair (`request.Repair`)

A painting so far is asked to fill 60 to 70% of a view blind: every real pixel is kept, right or wrong, no photograph of the place
is shown, and the sentence names nothing. `request.make(..., repair=Repair(...))` changes that, each part alone, so that
the benchmark can tell what each is worth. The defaults (`request.PLAIN`) are the painter as it was: a request made with them
has the same `src.npy`, `mask.npy` and `hits.npy`, byte for byte, as before this section (checked on a scan of the simulated walk).

| Setting | Default | What it does |
| --- | --- | --- |
| `references` | 0 | up to `MOST_REFERENCES` (4) keyframes shown whole beside the clip, `reference_K.jpg` |
| `anchors` | off | the clip starts and ends on a real photograph |
| `keep` | `seen` | `trusted`: only the real pixels that something speaks for are kept (`trust.npy`) |
| `doubtful` | `hole` | what the model sees where a real pixel is not trusted: nothing, or `hint`: the pixel, painted again |
| `holes` | `grey` | what the model sees where it paints: grey, or `fill`: the fill without a model (`fill.npy`) |
| `facts` | off | the sentence says what the scan knows of the place |
| `back`, `rise` | 1.5, 0.75 | the stand, in units behind the phone and over it |

**How VACE takes them** (diffusers 0.43.0 `WanVACEPipeline.preprocess_conditions`, `prepare_video_latents` and `prepare_masks`; the
paper, [arXiv 2503.07598](https://arxiv.org/abs/2503.07598); ali-vilab/VACE, Apache-2.0).

- *References.* Each is scaled whole into the clip's frame, centred on white, encoded alone and put before the clip as one latent
  frame with a mask of zeros (keep); those frames are dropped before decoding. So a keyframe is handed over as it is, a
  portrait one too: scaling it to 832 x 480 here would stretch it. Each adds a latent frame to the clip's 21, so three make
  a pass 14% longer in tokens (counted in the card's plan, `paint.tokens`). VACE's guide takes at most three pictures for its
  "Reference Anything".
- *What is under the mask.* The clip is split in two, `video * (1 - mask)` ("inactive", kept) and `video * mask` ("reactive", to
  change), each encoded by the VAE, and the network reads both with the mask. So a pixel under the mask is not thrown away: it
  is read as something to change. Grey is nothing (0 in the network's range); a doubtful pixel or the fill there is a
  hint. For inpainting VACE itself puts grey there and for control (depth, pose) a picture; a rough picture in colour is
  between the two, so the benchmark has to say whether it helps.
- *The mask in time* is taken at one frame of four (nearest): for 81 frames the first latent frame, which holds frame 0 alone,
  takes frame 1's mask, and the last (frames 77 to 80) frame 79's. A photograph in one frame is therefore told by its pixels in the
  kept half and by the mask only as far as its neighbours are real too, as in VACE's own first-and-last-frame task.

**References** (`trust.references`). The keyframe that saw the most of what the clip looks at comes first, then the one that saw the
most of what is left, each count times the share of the picture that is not a mover.

**Anchors** (`imagined/anchors.py`). The first and last views are two keyframes themselves, one from the walk's first tenth and one from
its last: the outermost whose movers take no more than 5% of the picture above the fewest there (a walk can end on somebody close who
fills half of the picture). They have the phone's place, look and roll, and the widest crop of the photograph in the clip's shape, nothing of it painted. Over `EASE` = 16 views (1 s; chosen, not
measured) the camera eases to the stand and its lens, follows the walk, and returns. The clip's times run from the one
keyframe's to the other's. Such a view has a lens of its own, so `cameras` lists each view's `focal`; `c2w` and `focal` are exact
for every view, photographs too. The lift places a painted pixel through its own view's lens, and keeps for the training the
views through the stand's lens alone: `views/cameras.json` has one `K` as before (contract C1 as the training reads it). A
portrait recording gives a strip of its middle (its width fills 832).

**Trusted pixels** (`imagined/trust.py`). `trust.npy` has three levels:

- *kept* (2): at least `MIN_AGREE` (half) of the other frames that saw the surface show the colour shown, within `NEAR_COLOUR` (48 of
  255); a surface one frame alone saw has nobody to confirm it;
- *doubtful* (1): real, but not that;
- *gone* (0): no frame saw it, or the frame shown has a mover there. Never shown to the model: a walker smeared on a wall would be
  painted as one.

`mask.npy` stays what no frame saw. A real pixel painted again is the model's in the clip, and the badge counts it; it makes no
point and nothing is trained on it.

**The sweep** (`eval/imagined/keep.py`, 2026-12-22): the simulated walk with its people, today's stand, 21 of the 81 views, 2.6 million
real pixels where the truth is the place; two scans of it, with the depth model's cameras as they come and with refined ones.
What is kept, and its PSNR against the truth:

| Kept | Cameras as they come | Refined cameras |
| --- | --- | --- |
| every real pixel (today) | 100%, 13.31 dB | 100%, 14.20 dB |
| no mover there (the masks as they are) | 96.6%, 13.86 dB | 96.5%, 14.98 dB |
| no mover within 12 px (at 256 columns) | 87.7%, 14.11 dB | 88.2%, 15.38 dB |
| seen by 2 frames or more | 85.7%, 13.19 dB | 86.3%, 14.11 dB |
| seen by 4 or more | 53.5%, 13.29 dB | 57.7%, 14.25 dB |
| 4 px or more from a silhouette | 58.4%, 13.56 dB | 59.7%, 14.22 dB |
| half of the others agree within 48 | 59.5%, 15.19 dB | 68.8%, 16.30 dB |
| **no mover there, and half of the others agree within 48 (the code)** | **58.6%, 15.43 dB** | **67.7%, 16.62 dB** |
| the same, seen by 4 or more | 35.2%, 16.29 dB | 44.4%, 17.59 dB |

- How many frames saw a surface and how far a pixel is from a silhouette say nothing about how right it is; that the frames agree on its
  colour does, and the movers' masks do for almost nothing. So the code asks those two alone. Agreement needs a second frame, so a
  surface one frame saw is doubtful.
- The curve of the best settings bends twice: at the masks alone, and at masks with agreement. On the refined scan both are as far
  above the line between its ends (0.149 and 0.146 of its height), on the other the first is (0.10 and 0.03). The second is
  taken: what is kept wrong the painter cannot put right, what is given up it can still be shown.
- What is left is not in these rules: 16.6 dB is still a wrong pixel on average, by the cameras, the mesh and the light.
- The simulator's people are boxes, which the person model does not see: the masks here are the free-space test's alone, so more of
  a walker is left than on a real walk. The man ahead stands in both photographs of the clip with anchors for the same reason.

**The fill without a model** (`imagined/fill.py`): the sky's colour above the horizon, the median of what the keyframes see there past
the mesh (of its higher half: the mesh lacks far roofs too), and below it the nearest kept colour from below it (push-pull,
Gortler et al. 1996). In a room (`capture.json` `sky` 0), or where the keyframes saw no sky (under 2% of their pixels), the nearest
colour everywhere. It is what a painting must beat, and what `holes: fill` starts from. On
the pixels no frame saw of the first benchmark's request (above) it scores 15.66 dB and LPIPS 0.653, where the first version of
it, request 82's, had 14.21 and 0.657 and the best painting 10.69 dB (legacy) and 0.674 (rcm4): the sky is the same, the ground is
spread by the paper's weights. So the bar is higher than request 82's. Made from the trusted pixels alone it is closer than made from
every real one (refined scan, today's stand: 16.07 against 15.88 dB).

**The sentence** (`imagined/facts.py`): "The same place outdoors with a bench and a truck, continuing naturally ...": indoors or outdoors
from the scan's `sky` (none is a room, as the importer files it), and the things the person model listed in
`track/objects.json` that stand in a place (24 of COCO's classes: vehicles, street and house furniture), were seen three times
or more and did not move. Never a person, an animal or what a person carries, and nothing that was not found.

**The stand** (`eval/imagined/stand.py`, 2026-12-23, the same walk; 24 stands, 5 views of each at 416 x 240, the truth rendered from every
one): how much of the picture some frame saw, how right that is, and how right the trusted pixels are.

| back x rise (units) | cameras as they come: seen (first view) | dB of it | dB, trusted | refined cameras: seen (first view) | dB of it | dB, trusted |
| --- | --- | --- | --- | --- | --- | --- |
| 1.5 x 0.75, today | 30% (10%) | 13.53 | 15.37 | 31% (11%) | 14.32 | 16.42 |
| 1 x 0.75 | 34% (14%) | 13.80 | 15.74 | 34% (15%) | 14.72 | 17.17 |
| 1 x 0.5 | 35% (12%) | 13.62 | 15.88 | 35% (13%) | 14.54 | 17.30 |
| 0.75 x 0.5 | 36% (15%) | 14.04 | 16.26 | 36% (16%) | 14.79 | 17.52 |
| 0.5 x 0.75 | 37% (22%) | 14.20 | 16.20 | 38% (22%) | 15.24 | 17.65 |
| **0.5 x 0.5** | 38% (19%) | 14.35 | 16.59 | 39% (20%) | 15.28 | 17.80 |
| 0.5 x 0.25 | 38% (16%) | 14.33 | 16.89 | 40% (17%) | 14.96 | 17.79 |
| 0.25 x 0.5 | 40% (26%) | 14.45 | 16.55 | 41% (26%) | 15.51 | 17.85 |
| 0.25 x 0.25 | 40% (22%) | 14.57 | 17.03 | 42% (23%) | 15.38 | 18.06 |
| 0.25 x 0.1 | 41% (18%) | 14.53 | 17.36 | 42% (20%) | 15.21 | 18.26 |

There is no sharp bend: nearer is better on almost everything, all the way in. Half a unit behind and half over the phone (2 m and 2 m
on this square) has about 80% of what the nearest stands gain in PSNR, and twice today's share of the clip's first view; lower stands see
less of the first view, nearer ones stand in the back of whoever held the phone (1 m at 0.25). So `bench.py`'s nearer stand
(`NEAR`) is 0.5 x 0.5, and it is the recommendation for the viewer's Live stand, which this does not change (1.5 x 0.75,
`meshStand.ts`). The stand alone does not make a view real: from the nearest, about 60% of it is still what no frame saw.

### The repair benchmark

**The matrix** (`eval/imagined/bench.py`), one change at a time from `today`, each with rCM in 4 steps at 832 x 480:

| Setting | Clip | Changes |
| --- | --- | --- |
| `today` | the stand | nothing: the painter as it was |
| `references` | the stand | three keyframes shown whole |
| `keep-hint` | the stand | trusted pixels kept, doubtful ones shown and painted again |
| `keep-hole` | the stand | trusted pixels kept, doubtful ones not shown |
| `prompt` | the stand | the sentence from facts |
| `backdrop` | the stand | the holes start from the fill |
| `anchors` | leaves from and returns to a photograph | the anchors alone |
| `near` | a nearer stand (`NEAR`) | the stand alone |
| `all` | nearer, with anchors | all of them, doubtful pixels as hints |

```
uv run python eval/imagined/bench.py MOMENT OUT --sim SIM     # the simulated walk: requests, truth of every 4th view, OUT/requests.zip
uv run python eval/imagined/bench.py MOMENT OUT               # a real walk: requests alone
```

makes the four clips as requests with every layer in them, a `bench.json` in each (what each setting sets) and `plan.json` (the order).
A setting is scored on its own clip's truth, against its own clip's fill: clips look at different places, so numbers of
different clips are compared by what they gain over their fill.

**The launcher** (outside the repository; `REPAIR-BENCH.cmd`, PowerShell 5.1) is `repair.py` with copies of `services/painter/paint.py`
and `eval/imagined/score.py` beside `requests.zip`. It finds the installed app by its uninstall entry and the painter pack and the
models in the app's data folder, reads them, and writes only into its own folder (the prompts it reads are kept there, too;
nothing is downloaded). It paints in the order `today, all, references, keep-hint, anchors, near, backdrop, keep-hole,
prompt` and leaves out what would end past its time (`-Minutes`, 40 as delivered): a run took 162 s on the RTX 5070 on 2026-12-11, so the nine are
about 25 to 28 minutes with the scoring, estimated. Where a `real.zip` (the same clips of a real walk) lies beside it, the two
settings that gained the most PSNR are painted on that too, in the same time: six minutes are kept back for them, so with 30 one or two of the last
settings would be left out. `-Minutes 0` paints nothing and scores and packs what a stopped run left. A run that is there is not painted again.
`SEND-BACK.zip` has the scores, the sheets, the log and every scored frame, from which LPIPS is added:
`score.py REQUEST RESULTS` where `lpips` is installed.

**The bar** (the refined scan of the simulated walk, 21 views a clip, `score.py` without paintings):

| Clip | no frame saw | the fill: PSNR | LPIPS | left grey: PSNR | LPIPS | the real pixels: PSNR |
| --- | --- | --- | --- | --- | --- | --- |
| stand | 68% | **16.07** | **0.626** | 11.67 | 0.713 | 14.20 |
| anchored | 57% | **15.90** | **0.622** | 11.80 | 0.708 | 15.21 |
| near | 61% | **15.21** | **0.626** | 11.68 | 0.709 | 14.69 |
| all | 51% | **15.14** | **0.618** | 11.84 | 0.700 | 15.50 |

**The gate:** on what no frame saw, a setting has more PSNR and less LPIPS than its clip's fill without a model. Then
`job.BY_ITSELF` can be true with that setting. Not run: this needs the card. What ran here is the launcher's Python on the tiny
model (all nine settings, a stop and a second start, and a stand-in for the real walk); its PowerShell and `.cmd` have not run.

## One card, and a video that is dropped

The painter needs about 8.2 GB at the default 832 x 480, offloaded (derived, `needs`; it peaked at 12.5 GB whole on the
owner's card, which is why it is offloaded now; the old
settings peaked at 9.35 GB with offload, measured) and the warm depth models about 3 GB of a 12 GB card, too close to
share, so they take turns (`imagined.job.imagine`):

1. The request is made first, on the processor, with the depth models still loaded: a drop in those minutes is served
   at once, and the painting is asked about between views (`stopped`).
2. `Depth.close()`. How long it took is `depth_close_s` in the log.
3. `paint.py` runs as a child in the pack's environment. The job reads `progress.txt` once a second and tells each new
   step. A painter whose `progress.txt` has not changed for `STALL_S` (below) is stuck: it is ended as for a drop and the
   painting fails.
4. `Depth.start()`, whichever way the painter ended, and the job waits for the models (at most 300 s) so that what
   the hand-over cost is on record: `depth_restart` is their `load_s` and `warm_s`.
5. `lift.write`, which asks the depth models, now loaded again, for the painted pixels that met no mesh (below).

**A drop wins.** Scans are ahead of paintings in the queue, and a painting that is running asks once a second whether
a video waits (`Jobs.dropped`). If one does: the painter is terminated (killed after 10 s if it does not leave), the
depth models are started again, the job is queued again behind the scan with `preempted` one more, and the painting
**begins again from the start**: it is not resumed, because the saved latents are of a finished painting and a run
that is stopped has none. What it costs the drop is the painter's exit (seconds) and then the depth models' load
and warm-up: on the RTX 5070, 9.9 s and 19.8 s to load the two (docs/splat.md), and a warm-up that has not been
timed (its first call took 6.1 s for 6 pictures). So a dropped video waits about 30 s and more for its first frame
where it would have waited none, and the painting it stopped loses its minutes (up to about 20 with the old settings;
with the default, a few, not measured).

**A painter that stops making progress.** `paint.py` writes `progress.txt` as each phase starts (the prompt, the load, the
encoding, each step, the decoding, the end). Where it has not changed (its time and size, `job.heartbeat`) for `STALL_S` =
600 s, the painter is ended as on a drop (terminated, killed after 10 s), the depth models are started again, the job ends
`failed` with "The painter made no progress for 10 minutes and was stopped; the world is trained without what it would have
painted", the log's line says so (`error`), and the moment's training runs next. The limit is about six
and a half times the longest silent phase measured on the RTX 5070 (reading the prompt, 92.4 s; loading the painter 72.4 s,
decoding 66.2 s, a step of the old settings 29.1 s), for a slower card or disk, an interpreter that imports torch before its
first line, and a decode tried again in tiles after running out of memory. A painter that hangs holds the card, and every job
behind it, ten minutes at most. Not measured: how long the phases are on other cards; the test uses a stand-in painter that
writes one step and then nothing, with a limit of 1 s.

**A drop during the lift.** Once the painter has finished, its painting is not thrown away for a drop: the lift asks
`stopped` before each frame it sends to the depth models, and a video that waits ends the lift there. The frames lifted so
far are kept, the rest of the painted pixels that met no mesh stay in the clip alone, `lifted.stopped` says so, and the job
completes; the video waits at most one frame's call to the metric model (not timed on a GPU) and the writing of the files.

Every painting, whichever way it ends, appends a line to `vault/logs/imagined.jsonl`: `status` (`complete`, `failed` or
`preempted`), `moment`, `preempted`, the request's `real_share` and seconds, `depth_close_s`, `depth_restart`, the
painter's `run.json` (steps, the times above, peak card memory), the points made, the `views` kept and what was `lifted`
(below), and for a painting that failed its `error`. The working folder
`derived/imagined/<date>/<moment>/` is removed when the painting ends or is stopped; one that failed keeps `paint.log`,
`error.txt` and `request.json`, not the arrays.

## Written back (`ingest/imagined/lift.py`)

A painted pixel (mask true) becomes a point, in the colour the model gave it:

- **Its ray met the mesh:** the mesh point of `hits.npy`.
- **Its ray met nothing** (what lies beyond the mesh, above it, behind the walk): the depth models place it (`depth_lift`).
  - **The call.** Each painted frame (unbadged, at the request's size) goes to `Depth.metric`, one picture a call, as
    `videoscan.settle.metres` asks it: the API's warm worker, started again after the painter (step 4 above), so no model is
    loaded for it. The metric model also says where the sky is.
  - **The scale.** The model's depth is resampled to the frame and scaled to the mesh: the median, over the frame's pixels
    whose ray met the mesh (the real ones and the painted ones), of the mesh's depth along the camera's look over the
    model's. A frame where fewer than `MIN_HIT_SHARE` (2%) of the pixels meet the mesh with a depth of the model's is left
    out (`skipped`): at 832 x 480 that is 7,987 pixels, a patch about 90 px across, and neighbouring pixels err together, so
    a frame that sees less of the real place than that cannot set the scale of the rest. One scale a frame, because the
    metric model's own scale moves from frame to frame and the mesh is what the painted pixels must meet.
  - **Left out.** Pixels the model calls sky (above `SKY`, 0.3: `settle.metres`' threshold), silhouettes (depth changing
    faster than `join.EDGE`, 6%, from one of the model's own pixels to the next: the flying pixels between two surfaces),
    and pixels farther along the painted camera's look than the capture's `reach_m` (the 98th percentile of the depths the
    scan trusts, to which its mesh is fused; 13.5 m on a real 23.5 s walk). Past it the model's depth meets nothing the walk
    measured: the sky and far haze, which a depth model places worst and where the scale fitted on the mesh is not checked.
    A capture that names no reach (a LiDAR scan's) uses `dataset.FAR_DEPTH_M`, 15 m, the range to which `dataset.build`
    takes ARKit's estimates as starting points (`dataset.reach`, which the trained splat's split uses too).
  - **Its back-projection** is `videoscan.join.lift` with the request's own camera (C1's `K` and `c2w`, in OpenCV's axes).
  - **Not run** (`lifted.not` says why) for a request without `cameras`, cameras whose `convention` is not the token
    `"opencv"` (`dataset.imagined_cameras`: a pose read in the wrong axes would place a pixel, and train a view, looking the
    wrong way), a capture whose reach cannot be read, or depth models that are not ready.

Points are merged per voxel of the mesh (`scene.json` `mesh.voxel_m`): one point a voxel, at the mean of the places its
pixels stand for, in the mean of their colours. They are at most `MOST_POINTS` (650,000), the voxel growing until they fit,
because they join the training's starting cloud where it learns from painted views: a video scan's real starting cloud is at most 1.2 M depth points and
150,000 on the sky, and it trains at most 2 M splats (`VIDEO_MAX_SPLATS`).

Into the moment, `imagined/`:

| File | What |
| --- | --- |
| `points.bin` | little-endian, 16 bytes a point: x, y, z as float32 (metres, the frame of `mesh/scene.glb`, y up), r, g, b as uint8, one pad byte |
| `chase.mp4` | `filled.mp4` of the painter: the view with the badge |
| `views/NNNNN.jpg` | each painted frame, unbadged (`painted.npy`), JPEG at FFmpeg's `-q:v 2` (the training pictures' quality) |
| `views/NNNNN.png` | its mask, 8-bit grey: 255 where the model painted, 0 where the pixel is real (Brush's polarity: 255 is learned) |
| `views/cameras.json` | the request's `cameras` (C1: `size`, `K`, `c2w` per frame, `t`, `convention`), in the frame of `mesh/scene.glb` |
| `imagined.json` | `made`, `model`, `sampler`, `steps`, `seconds`, `real_share`, `painted_share`, `points`, `pixels` (how many painted pixels the points stand for), `voxel_m` (the one used), `layout` (the words above), `views` (how many were kept), `lifted` (`frames`, `skipped`, `pixels`, `reach_m`; `stopped` or `error` where it ended early; `not` and why where it did not run), `preempted` if it was stopped before |

A real pixel that a repair had painted again is in neither: it makes no point, its mask is 0, and nothing learns from it. The
views of a clip with anchors that have a lens of their own are not kept (`lift.stand_views`).

The views are what the training learns the painted pixels from where `TRAIN_ON_IMAGINED` is on (off as shipped;
[splat.md](splat.md#painted-views-in-the-training-set)).
One clip's views are about 4 to 8 MB, not measured on painted frames: 3.5 MB of pictures (44 KB each) for a real walk's 57
keyframes cropped to 16:9, scaled to 832 x 480 and written 81 times at `-q:v 2`, and 7.1 MB (88 KB each) for the real walk's
own request frames (the mesh drawn from the Live stand, grey where nothing real is), with 0.3 to 0.7 MB of masks (3.8 to
8.5 KB each) and 13 to 14 KB of cameras. A request without `cameras` (one made before they were written) keeps no views, and its pixels that met no mesh
are not lifted.

and `scene.json` gets `imagined: {points, chase, painted_share}` (names in the moment's folder, as `mesh` has its `file`).
The moment endpoint (`GET /moment/{id}?date=`) carries `imagined: {points, count, voxel_m, chase, painted_share, made}`
with the same two names, or `null` for a moment with none or whose files do not parse; the viewer makes each the
URL of the vault's file (`/vault/{date}/moments/{id}/imagined/points.bin`, served as `application/octet-stream`, and
`.mp4` as `video/mp4`). A second painting replaces the first. Forgetting a span removes `derived/imagined/`
with the other derived files, and importing the same capture again keeps `imagined/`.

**Not done.**

- **Not every pixel that met nothing becomes a point.** The sky, silhouettes, what lies past the reach, the frames that
  meet too little of the mesh and, after a drop or without the depth models, the frames not lifted stay in the clip alone.
- **Real wins, now.** Points are made only from mask pixels, which by construction no frame saw. A real frame that
  sees such a place later does not take its points away (v1): a moment is made once, and the viewer draws the mesh over
  the points. In the trained splat a real frame does win: [splat.md](splat.md#which-splats-are-imagined-ingestsplatexportpy).
- A painting is not resumed after a drop; it begins again.
- Not measured: the hand-over of the card on a GPU (`depth_close_s`, `depth_restart`), a first painting on the
  Linux CUDA environment, other prompts, the lift on real painted frames (no depth model ran for this change: its tests
  answer with a box room's true depth), and how far the metric model's depth of a painted picture is right.

## Tests

- `tests/test_painter.py` runs `paint.py` end to end on `--tiny` in the painter's own environment (skipped where it is
  not installed; it was run once here in a CPU environment of the same locked versions): the files left, real pixels
  exact where the mask is false, the badge, the steps told, the prompt kept and read once, an error left for a person,
  nothing downloaded.
- `tests/test_painter.py` too: what `compose` shows the model under the mask for each kind of repair, and a painting with two
  references of other shapes than the clip, doubtful pixels as hints and the fill in its holes: the trusted pixels exact, the
  doubtful ones the model's, the badge's share, the request's own `bench.json`.
- `tests/test_imagined_request.py` on a box room (`tests/imagined_room.py`): the stand's offsets, read from the viewer's
  source, the even spread, the mask exactly where no frame sees, hits NaN off the mesh; each part of a repair: the photographs at
  the clip's ends whole and at the phone's own place and lens, every mesh point on its own pixel through them, a nearer stand,
  what two frames agree on, no sky in a room, the references and a crowded keyframe left behind.
- `tests/test_imagined_repair.py`: the fill, the horizon and the sky, the levels of trust, the lens a photograph fills, the ends of a
  clip, the sentence, on numbers made by hand.
- `tests/test_imagined_score.py`: a painting against the fill on PSNR and on LPIPS (a stand-in for it), and scored again from
  the frames kept of it.
- `tests/test_imagined_lift.py`: voxel merging, colours, the files, a second painting, no points, the moment
  endpoint's `imagined`; the views kept (pictures, masks in Brush's polarity, cameras) and none without cameras; the
  lift with a stand-in metric model that answers the box room's true depth, with a ceiling, at an unknown scale and at a
  finer size: the lifted points on the ceiling, joined to the mesh's points, none for the sky, past the reach or from a
  frame that meets too little of the mesh, a drop or a model that stops ending it with the painting kept, and the
  points merged coarser past `MOST_POINTS`; the views near a photograph left out, a real pixel painted again making no point; cameras in another convention than `"opencv"` keep the views and lift nothing.
- `tests/test_imagined_job.py`: not queued as shipped; with `BY_ITSELF` on, queued only with the pack and a GPU, `Depth.close` and `start` around it, a drop ending a
  sleeping stand-in painter and the job queued again behind the scan, a failing painter, the step messages and
  `GET /jobs?kind=&moment=`, the job's result (sampler, steps, peak memory, seconds, views); a stand-in painter that stops
  writing `progress.txt` ended at the stall limit (the card back, the process gone, the line `failed` with its reason), and a
  painting that fails followed by its moment's training, which completes without painted views.
- `tests/test_imagined_training.py` and `tests/test_splat_job.py`: the painting before the training, also after it gave
  way to a video ([splat.md](splat.md#tests)).
- `cargo test` in `apps/desktop/src-tauri`: the pack, `DAYCUBE_PAINTER_PYTHON` always set, the model fetched after the
  sync into the same log, and a fetch that fails.
