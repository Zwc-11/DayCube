# Live street preview on Windows

See the [world model plan](world-model-plan.md) for the current latency measurements,
the half-second playback experiment and the proposed training sequence.

Run `live-preview.cmd` from the repository (or click **Live world** in the top bar of the viewer started from the repository; the installed app has no live world) and open the preview in Chrome or Edge. Choose **Open video** for a local recording, or **Play example** if the launcher found the prepared front-camera crop. **Live world** (default) maintains a rolling 4D street world model with local **Wan2.1-VACE-1.3B** diffusion completion: a continuous rolling BEV road-texture plane and free-space-carved 3D street structures persist while sculpted 3D road users move in real time with volumetric headlight cones, red brake-light pavement bloom, curved FSD trajectory ribbon + turn chevrons, 2.5 s predicted trajectories, conflict highlighting, and an interactive **Rollout (`+0.0s .. +3.0s`)** forward simulation scrubber. **Diffusion BEV** fills unseen road shoulders and blind spots in world space while keeping observed pixels exact; **Diffuse view** synthesizes a photorealistic Wan2.1-VACE novel view (including `+2.5s` predicted rollouts) with explicit `Imagined N%` provenance and an interactive blend slider. **Live world (observed)** hides all diffused layers and vehicle proxies to show observed pixels only. **Camera surface** and **Traffic model** remain available for single-frame inspection. [Open the local preview](http://127.0.0.1:7786/)

## Connect the iPhone

1. Open Camo Camera on the iPhone and Camo Studio on Windows. Connect them with a USB data cable, select the rear camera and check the picture in Camo Studio. Camo's free edition supports webcam use. The Windows compatibility add-on exposes the camera to other apps. [Camo setup](https://camo.com/support/camo/camo-getting-started)
2. On the **PC**, open the local preview, click **Choose camera**, allow camera access, select **Camo Camera** and click **Start camera**. For a saved source recording as well, press **Record** in Camo Studio. DAYCUBE processes transient frames in memory.
3. **Stop** releases the browser camera track. Closing the launcher console or running `live-preview.cmd --stop` stops the default-port server and releases the models. The server listens on PC loopback.

The launcher uses the repository's recon environment and installed Three.js build. A fresh checkout needs the usual npm dependencies, uv, and the recon environment. The first model load downloads the depth weights and the detector's (about 167 MiB). An explicit example file can be passed with `live-preview.cmd --sample "path\to\clip.mp4"`. An H.264 MP4 is the tested browser format.

## Models and licences

| Model | Used for | Licence |
| --- | --- | --- |
| [Depth Anything V2 Metric Outdoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf) | Depth, the default | Apache-2.0: the authors license their Small models so ([their page](https://github.com/DepthAnything/Depth-Anything-V2#license)); this model's own card names no licence |
| Depth Anything V2 Metric Outdoor **Large** | Depth, with `--depth-model large` | **Evaluation only.** CC BY-NC 4.0 by the authors' page, though the model's card says Apache-2.0. It is not loaded or downloaded unless asked for, and neither is the adapter trained on it (`--depth-adapter`), which carries the same terms |
| Mask R-CNN v2, Faster R-CNN v2 (torchvision) | Road users | Code BSD-3-Clause; torchvision's weights, trained on COCO, whose terms torchvision leaves to the user to check |
| ALIKED, LightGlue (kornia) | Camera motion | BSD-3-Clause, Apache-2.0 |
| Wan 2.1 VACE 1.3B | Painting unseen ground and views, optional | Apache-2.0. The street adapter was trained on dashcam clips whose rights were not checked: it is a local file, not part of the repository, and not to be shipped |

**Every number on this page was measured with the Large model** (and, where it says so, its adapter). The Small model is lighter; how exact the live world is with it has not been measured, nor its speed on a graphics card. It runs: on two processor cores, without one, 20 frames of the simulated walk (`fixtures/video-walk/walk.mp4`, 1 a second) took 2.3 s each (`eval/benchmark_live_world.py`). To repeat a measurement, start with `--depth-model large`.

Painting needs four packages that the recon environment does not have. They are not in its lock, since the app's 3D pack is installed from that. Install them beside it, and again whenever `uv sync` (or `update.cmd`) has run there:

```powershell
uv pip install --python services\recon\.venv -r services\recon\diffusion.txt
```

## What the two views mean

The PC estimates depth for one RGB frame using Depth Anything V2 Metric Outdoor. The browser freezes that frame's colors, sends a JPEG up to 384 pixels on its long side and receives depth in little-endian unsigned centimetres. Zero marks unavailable depth. It unprojects the pixels using the selected horizontal field of view (75° by default) and breaks the mesh at steep depth changes. Moving the virtual camera reveals disocclusion gaps and can stretch foreground edges. Wide or cropped lenses, different mounting angles and indoor scenes can give large depth or scale errors.

With traffic labels or the traffic model selected, Faster R-CNN detects seven road classes in the same source frame. Up to 16 detections scoring at least 0.65 are retained. The central third of each box supplies a median estimated depth. A detection with unavailable depth stays explicit in the response and has no 3D marker. Percentages are detector scores. The grid assumes a camera 1.55 m above level ground. Vehicle sizes and headings are illustrative. Objects can flicker or move between frames because the preview has no persistent object tracks or live camera poses. [Detector](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) · [Detection contract](../packages/schemas/preview_detections.schema.json)

The UI admits one frame at a time and samples the newest video frame when inference finishes. A busy server drops concurrent work. Pause or hide the view to suspend updates. Changes to the viewpoint redraw the last accepted scene. Source replacement releases the old camera or file URL and discards stale results.

## Calibrating distances on this PC

Start a camera or recording, then open **Distance calibration**. Enter the horizontal field of view of the actual video crop if known. The default is 75°. Freeze a reference frame, click the interior of a stationary flat surface, and enter the straight-line distance from the camera lens to that point in metres. A tape measure or laser rangefinder works. The same frame supplies both the click and the estimated depth while playback continues. A point on a depth edge or with too little valid depth is rejected.

One measurement sets the scale. Additional measurements on different surfaces make the median less sensitive to one bad reading. Up to nine are accepted. The scale applies to reconstructed surfaces and detected object locations. Object dimensions in Traffic model remain illustrative. Changing source or input dimensions clears calibration. Reset manually after changing lens or digital zoom at the same resolution.

### How much changed

Depth Anything V2 Metric Outdoor Large received the same JPEGs before and after calibration. We sampled 48 frames per recording, took at most one reference per frame from the first 12 and reserved the remaining 36 for scoring. The score is the median across frames of the median absolute relative axial-depth error. Both versions use the same target pixels. Source camera intrinsics supplied the field of view. Calibration distances came from reference depth, with a ray-length correction for off-centre points. A human measuring with a tape may obtain a different result.

| Held-out recording | References | Frames scored | Scored pixels | Original error | Calibrated error |
| --- | ---: | ---: | ---: | ---: | ---: |
| October 24 iPhone trail, high-confidence LiDAR at 0.2–5.5 m | 8 | 29 | 609,331 | 201.7% | 16.9% |
| Rendered town, known depths at 0.2–50 m | 9 | 36 | 2,854,435 | 88.9% | 6.7% |

Seven iPhone frames had fewer than 128 valid comparison pixels. On the 29 scored frames the median per-frame 90th-percentile error was still 33.3% after calibration. A single early reference gave a median error of 16.95% on this walk. The scale factors were 0.280 for the trail and 0.508 for the town. Each belongs to its own recording.

### What happens away from the phone viewpoint

The town has separate cameras behind and above the phone. For each of 30 later views per camera, a point renderer projects the newest eligible phone frame through the known camera poses. A second version keeps up to three seconds of earlier calibrated points. Both use a nearest-depth buffer at 208 × 120 with no hole filling. The table counts the percentage of **all valid target pixels** with depth within 10% of the independent target camera, then takes the median over views. Empty pixels count against the score.

| Independent camera | Raw single frame | Calibrated single frame | Calibrated three-second history |
| --- | ---: | ---: | ---: |
| Behind | 0.7% | 22.6% | 53.6% |
| Above | 0.0% | 18.0% | 45.1% |

These figures describe a static simulated scene with exact poses. The interactive RGB preview has no pose stream. Its browser triangle rasterizer, real moving traffic, colour fidelity and a physical phone's pose drift have separate error sources. The local iPhone LiDAR replay already demonstrates a rolling map with recorded phone poses. [Depth comparison at 12 s](../exports/street-view/calibrated-novel-views.png) · [Per-view scores, calibration points, frame IDs and hashes](../eval/results/preview-depth-accuracy-2026-11-27.json)

```powershell
services/recon/.venv/Scripts/python eval/preview_depth_accuracy.py --capture "<Stray Scanner folder>" --sim-zip test-results/claude-bundle/2026-11-27-scan-video/sim-benchmark.zip --out exports/street-view/depth-check.json --figure exports/street-view/calibrated-novel-views.png
```

### Where to improve the reconstruction

The current checkout has three separate entry points. The street preview processes one RGB frame. The capture importer and splat/mesh pipeline accept recorded ARKit intrinsics, poses, confidence and LiDAR depth. The normal viewer reads their published scene files through the local API. The bundled p20 experiment adds a different multi-view video scanner and a GPU frame projector on base `2a8ff07`. Its patch does not apply cleanly to this checkout at `e535c29`.

For live accuracy, the most promising next integration is timestamp-matched iPhone poses and depth feeding the rolling map. Keep moving road users on short-lived tracks so their previous positions can expire. For p20, the ground builder already checks source depth at the centre of each cell. The texture projector tests the fused mesh for occlusion. Add an original source-depth check at each projected colour sample, especially on fences, vehicle outlines and foreground edges. Re-run the independent-camera benchmark and inspect the Truck clip for colour bleeding. Any generative fill should carry its own provenance so it never becomes a depth reference. [Archived experiment and workload descriptions](../test-results/claude-bundle/2026-11-27-scan-video/README.md)

## Local throughput measurements, November 27, 2026

The reference MP4 is a 27.7-second three-panel comparison. The example uses only the front-camera pixels at `x=0, y=1128, width=1080, height=480` from the 1080×1686 original. The rendered upper panels and audio are excluded. Source SHA-256 is `12db0efe32351cc0d750c05f017fe362bf33e2cf997089af8ef8fcc43c936fd7`.

```powershell
ffmpeg -i "<reference.mp4>" -map 0:v:0 -an -vf "crop=1080:480:0:1128,scale=864:384" -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "<front-camera.mp4>"
.\live-preview.cmd --sample "<front-camera.mp4>"
# In another terminal, with the server running
node eval/profile_live_preview.mjs
uv run --project services/recon pytest services/recon/tests
```

Workload was the cropped 30 fps recording in Chrome 158, 1240×800, NVIDIA D3D11 renderer, RTX 5070 with 12,227 MiB VRAM, Ryzen 7 9800X3D, PyTorch 2.9.1+cu128. Each run replays the beginning, warms up for three accepted frames, then times 60 intervals between browser scene updates. The local report includes source and workload hashes. [Measured run](../exports/street-view/profile.json)

| Chase view | Updates/s | Median interval | p95 interval |
| --- | ---: | ---: | ---: |
| Camera surface | 15.03 | 67.0 ms | 70.6 ms |
| Camera surface with traffic labels | 10.00 | 99.9 ms | 103.5 ms |
| Traffic model with labels | 10.00 | 99.8 ms | 104.1 ms |

These intervals cover browser frame sampling, local requests, inference and applying a scene update. Physical camera transport and display scanout latency remain unmeasured. Playback of an existing iPhone recording passed through the file picker. Chromium's simulated camera passed start, pause, resume and track release. A physical iPhone was unavailable for the live cable test. [Street-view recording](../exports/street-view/street-view-demo.mp4)

## Live 4D World Model + Finetuned Wan2.1-VACE Diffusion (`Live world` and `Live world (observed)`)

In **Live world** mode, frames post to `POST /world/frame` (`POST /world/reset` clears state) and receive a validated `preview_world` header plus a compact `DCW2` little-endian binary delta ([World contract](../packages/schemas/preview_world.schema.json) · [Diffusion contract](../packages/schemas/preview_diffusion.schema.json) · [Watch the live v4 finetuned World + Diffusion demo](../exports/street-view/live-world-v4-finetuned-demo.mp4)):

- **BF16 GPU perception + mergeable LoRA adapters (`services/recon/lora.py`)**: Depth Anything V2 Metric Outdoor (Small, or for an evaluation Large with `.cache/finetuned/dav2-metric-lora.pt` merged) and **Mask R-CNN v2** (`maskrcnn_resnet50_fpn_v2`, with graceful `Faster R-CNN v2` fallback) run under CUDA `bfloat16` autocast alongside ALIKED + LightGlue (512 keypoints) visual odometry (~2.33 GiB VRAM on an RTX 5070). LoRA weights fold directly into base `nn.Linear` layers at load time (`W ← W + scale · B @ A`), adding **0 ms runtime latency** and **0 MB extra VRAM**. Pass `--no-depth-adapter`, `--no-vace-lora`, or `--no-mask-rcnn` (or `--depth-adapter PATH` / `--vace-lora PATH`) to compare base vs. finetuned weights.
- **Pixel-exact dynamic gating & 3D center offset (`services/recon/street_objects.py`)**: Mask R-CNN v2 silhouettes sample depth inside the true object contour (42nd percentile) and gate only object pixels before static fusion and odometry matching (`-8.7%` to `-21.9%` less box-corner road over-masking than 2D boxes). Horizontal vehicle XZ coordinates shift back along the viewing ray by class half-depth (`CLASS_CENTER_OFFSET_M`) while keeping Y anchored at the observed wheel/ground contact depth so vehicles stay centered in lanes without sinking.
- **Masked visual odometry, yaw-rate estimation & cut reset** (`services/recon/odometry.py`): Static background keypoints solve relative camera motion via LO-RANSAC PnP (`pycolmap`), hold ego exact below the stationary deadband, damp monocular pitch/height drift on level streets, smooth ego steering yaw rate (`yaw_rate_rps`), lock temporal depth scale across frames, estimate the local road plane (`ground_y`), and automatically detect hard scene cuts or seeks to clear stale history.
- **Continuous rolling BEV ground plane + carved 3D structural surfels** (`services/recon/rolling_world.py`):
  - Full-resolution lower-half static road pixels project into an egocentric `320×320` rolling BEV texture (`0.20 m/cell`, `64 m × 64 m`) that scrolls with ego, blends via EMA, closes interior 1-cell scanline gaps without expanding past observed curbs, and suppresses dark ego-hood strips.
  - Vertical roadside structures (facades, trees, bollards, curbs, poles up to 4.6 m above the road plane) live in a preallocated 36,000-slot oriented-surfel pool across three range tiers (`0.11 / 0.20 / 0.34 m` min radii) while smooth/achromatic overcast skies, overhead ceilings above `2.5 m`, and mid-lane corridor canopy above `2.3 m` are filtered out so Chase and Overhead views stay unobstructed.
  - Live static rays seeing past older surfels decrement occupancy and evict stale ghosts; agreeing pixels refresh RGB in place without spawning duplicate shells; surfels behind the car (`> 20 m`) or beyond `60 m` slide out cleanly.
- **Local Wan2.1-VACE-1.3B + finetuned Street LoRA (`services/recon/world_diffusion.py`)**:
  - Pre-encodes street BEV and chase prompts once into `.cache/vace-prompts/` (`python services/recon/world_diffusion.py`) so the 11.4 GB `UMT5-XXL` text encoder never loads at runtime. Only the `Wan2.1-VACE-1.3B` Transformer + VAE load in BF16 in a background thread after HTTP startup with `.cache/finetuned/vace-street-lora.pt` merged into `195` attention + VACE layers (~6.18 GB combined resident VRAM with the 4D world stack; ~7.60 GB peak during diffusion). Pass `--vace-model PATH` or `DAYCUBE_VACE_MODEL` to point at local weights, or `--no-diffusion` to disable. Missing weights or packages report explicit `available: false` via `GET /world/diffusion/status` and `503` on diffusion endpoints.
  - **World-space rolling BEV diffusion (`POST /world/diffusion/bev`, `GET /world/diffusion/bev`)**: `AsyncBevDiffusionWorker` completes unseen road shoulders and behind-car blind spots (`320×320`, 6 steps, `~2.26 s` on RTX 5070) into a separate world-locked `bevDiffMesh` texture underneath the observed BEV layer; real observed pixels stay unmodified on top and automatically overwrite diffused cells as the camera moves.
  - **Novel-view & future-rollout photoreal diffusion (`POST /world/diffusion/view`)**: captures a clean observed-only WebGL2 pass + exact binary observed mask + live camera reference frame (`512×320`, 8 steps, `~3.2–3.3 s` on RTX 5070) to synthesize the current orbited view or a `+2.5s` predicted rollout state with explicit `Wan2.1-VACE · Imagined N%` provenance and a live `Blend` slider.
- **World-space 3D Kalman tracking & Tesla-style 60 FPS WebGL2 visuals** (`services/recon/actor_tracker.py`, `apps/live-preview/world.js`, `actors.js`, `scene.js`): Hungarian 3D+IoU matching, velocity-aligned heading, 3-frame eviction, 2.5 s kinematic rollout + ego-corridor `risk` scoring, sculpted fastback/pickup/bus models, volumetric headlight cones, red brake-light asphalt bloom, glowing curved FSD ribbon with animated turn chevrons, atmospheric horizon fog, and zero idle draws when paused or hidden.

### Local LoRA finetuning results (strict temporal held-out splits, RTX 5070)

Both models were finetuned locally on the RTX 5070 (12 GiB VRAM) with strict non-overlapping temporal train/held-out splits aligned with `eval/preview_depth_accuracy.py`:

```powershell
# 1. Evaluation only (CC BY-NC 4.0): finetune Depth Anything V2 Metric Outdoor Large (96 ViT-L LoRA layers + DPT head, ~67 s, 7.44 GB peak VRAM)
services/recon/.venv/Scripts/python eval/finetune_depth_v2.py --capture "<Stray Scanner folder>"

# 2. Finetune Wan2.1-VACE-1.3B (180 attn1 + 15 VACE proj_out LoRA layers, ~138 s, 4.77 GB peak VRAM)
services/recon/.venv/Scripts/python eval/finetune_vace_lora.py
```

**1. `Depth-Anything-V2-Metric-Outdoor-Large` → `.cache/finetuned/dav2-metric-lora.pt` (`13.3 MiB`, `3.48M / 338.5M` params, [DAV2 report](../exports/street-view/finetune-dav2-report.json)):**

| Held-out unseen workload | Metric | Base DAV2 | Finetuned DAV2-LoRA | Change |
| --- | --- | ---: | ---: | ---: |
| Rendered town (`36` unseen frames) | Raw median AbsRel | 88.13% | **4.46%** | **19.8× lower** |
| Rendered town (`36` unseen frames) | Raw `δ < 1.25` | 0.36% | **95.59%** | +95.23 pp |
| Rendered town (`36` unseen frames) | Calibrated AbsRel / SiLog | 5.44% / 0.1217 | **3.65% / 0.0869** | -33% / -29% |
| iPhone LiDAR trail (`29` unseen frames) | Raw median AbsRel | 204.24% | **31.09%** | **6.6× lower** |
| iPhone LiDAR trail (`29` unseen frames) | Calibrated AbsRel / p90 | 9.39% / 20.38% | **2.55% / 6.29%** | **3.7× / 3.2× lower** |
| iPhone LiDAR trail (`29` unseen frames) | Calibrated `δ < 1.25` / SiLog | 90.64% / 0.1289 | **99.98% / 0.0429** | **3.0× lower SiLog** |
| Dashcam zero-shot (`8` unseen night frames) | Log-depth corr. w/ base | 1.000 | **0.9025** | Structure preserved |

**2. `Wan2.1-VACE-1.3B-diffusers` → `.cache/finetuned/vace-street-lora.pt` (`18.4 MiB`, `4.79M / 2.16B` params, watermark-cropped dashcam + behind/above street views, [VACE report](../exports/street-view/finetune-vace-report.json)):**

The loss uses all 26 validation examples. The image scores below cover only the four selected
masked stills in the comparison sheets. They do not measure temporal consistency or full-frame
quality. The main viewer has a separate [recorded scan replay](scan-replay.md) benchmark.

| Held-out workload | Metric | Base Wan2.1-VACE | Finetuned VACE-LoRA | Change |
| --- | --- | ---: | ---: | ---: |
| Combined (`26` chase + BEV samples) | Flow velocity MSE | 0.15561 | **0.11818** | **-24.1%** |
| Chase completion (3 stills, 8 steps) | Masked MAE / PSNR | 29.80 / 16.30 dB | **10.17 / 24.62 dB** | **2.9× / +8.32 dB** |
| Overhead BEV road completion (1 still, 8 steps) | Masked MAE / PSNR | 102.16 / 6.83 dB | **38.96 / 13.50 dB** | **2.6× / +6.67 dB** |

Visual before/after comparison sheets on unseen held-out samples: [Overhead BEV](../exports/street-view/diffusion-test/vace-lora-compare-town_bev_29.png) · [Town behind](../exports/street-view/diffusion-test/vace-lora-compare-town_behind_29.png) · [Dashcam day](../exports/street-view/diffusion-test/vace-lora-compare-dash_day_12.png) · [Dashcam night](../exports/street-view/diffusion-test/vace-lora-compare-dash_night_10.png).

### Measured throughput, diffusion latency & dual-video benchmarks (December 1, 2026)

Chrome E2E workload: cropped 30 fps `exports/street-view/front-camera.mp4` (`384×170` inference input), Chrome 158 (`1240×800`), NVIDIA GeForce RTX 5070 (12 GiB VRAM, D3D11 ANGLE), PyTorch 2.9.1+cu128, `Wan2.1-VACE-1.3B+LoRA` resident on GPU. Browser runs warm up for 3 updates then time 40 intervals ([v4 Browser profile](../exports/street-view/profile-live-world-v4.json) · [v4 Diffusion E2E report](../exports/street-view/v4-diffusion-report.json)):

| Mode (Chrome E2E) | Nov 27 baseline | v3 (Faster R-CNN + base) | v4 (Mask R-CNN + merged LoRAs) | Median (v4) | p95 (v4) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Live world (+ auto BEV diffusion) | — | 6.12 updates/s | 5.48 updates/s | 134.7 ms | 410.5 ms | Concurrent background BEV diffusion time-slices GPU during ~2.26 s burst |
| Live world (observed) | — | 8.96 updates/s | 7.92 updates/s | 130.6 ms | 140.6 ms | Pixel-exact Mask R-CNN + merged DAV2-LoRA; diffusion hidden |
| Camera surface | 15.03 updates/s | 20.01 updates/s | 19.69 updates/s | 60.2 ms | 68.8 ms | Zero-overhead merged DAV2-LoRA (`bfloat16`) |
| Camera surface + traffic | 10.00 updates/s | 14.83 updates/s | 13.22 updates/s | 68.1 ms | 103.0 ms | `bfloat16` DAV2-LoRA + Mask R-CNN v2 |
| Traffic model + labels | 10.00 updates/s | 14.85 updates/s | 12.37 updates/s | 76.3 ms | 108.2 ms | `bfloat16` DAV2-LoRA + Mask R-CNN v2 |

**Measured single-frame `Wan2.1-VACE-1.3B+LoRA` diffusion passes (RTX 5070 BF16, simultaneous with 4D World Engine, `6.18 GB` resident / `7.60 GB` peak VRAM):**
- World-space BEV completion (`320×320`, 6 steps, `cfg=4.0`): **2.26 s** (`67.7%` imagined fill strictly outside observed cells, `38,357` cells).
- Novel-view Chase completion (`512×320`, 8 steps, `cfg=4.5`, live camera reference): **3.30 s** day (`90.9%` imagined), **3.20 s** night moving turn (`71.3%` imagined).
- `+2.5s` Rollout future-state completion (`512×320`, 8 steps, `cfg=4.5`): **3.21 s** (`90.9%` imagined).

Repeatable backend 4D-world benchmarks (`eval/benchmark_live_world.py`, 10 fps input, RTX 5070) comparing v3 base vs. v4 (`DAV2-LoRA` + `Mask R-CNN v2` + sky/corridor filter; [Street v4 JSON](../exports/street-view/world-model-street-v4.json) · [Town v4 JSON](../exports/street-view/world-model-town-v4.json)):

| Video workload | Version | Updates/s | Median | p95 | Peak VRAM | Avg delta | Dynamic px gated | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `front-camera.mp4` (`384×170`) | v3 base | 12.76 | 77.4 ms | 85.6 ms | 2,318.6 MiB | 24.38 KiB | 995,442 | +0.97 m night-turn Y drift; 41–75 PnP inliers |
| `front-camera.mp4` (`384×170`) | **v4 finetuned** | **11.99** | **81.6 ms** | **95.3 ms** | **2,332.0 MiB** | **23.80 KiB** | **908,709 (-8.7%)** | 0.000 m stop drift; cuts @ 19.1 s & 27.5 s; **+0.64 m** night Y drift; **45–80 inliers**; 37,962 BEV cells |
| `accuracy-town-walk.mp4` (`384×216`) | v3 base | 11.55 | 85.9 ms | 98.8 ms | 2,388.9 MiB | 24.45 KiB | 362,056 | Inflated 44.4 m walk (~2.4 m/s); +0.29 m Y drift; 69–121 inliers |
| `accuracy-town-walk.mp4` (`384×216`) | **v4 finetuned** | **11.83** | **83.4 ms** | **95.7 ms** | **2,387.2 MiB** | **24.14 KiB** | **282,750 (-21.9%)** | True metric **23.2 m walk (1.28 m/s)**; **+0.16 m Y drift**; **116–166 inliers (+30–68%)** |

Separable dilation, single-pass observation rescaling, and index-only BEV gap filling cut `RollingStaticWorld.integrate()` from `9.29 ms` to `5.42 ms` median (`front-camera.mp4` backend median `83.5 ms → 77.4 ms`) with identical active BEV cell counts.

**Measured limits and remaining gaps:**
- Local finetuning scope & camera generalization: `dav2-metric-lora.pt` trained on two local ground-truth scenes (iPhone LiDAR trail + rendered town, plus a scale-invariant dashcam anchor) and `vace-street-lora.pt` trained on 80 masked frames from the local town + dashcam clips. While held-out accuracy improved dramatically (`19.8×` raw town AbsRel, `3.0×` trail SiLog, `+8.32 dB` chase / `+6.67 dB` BEV diffusion), unseen cameras with very different focal lengths, mounting heights, rain/fog, or extreme wide-angle distortion still benefit from **Distance calibration** or additional camera-specific training data.
- Reference-frame overlays in `Diffuse view`: because novel-view diffusion conditions directly on the live camera reference frame, any burned-in text or watermark on the source video (such as the top-left label on the night segment of `front-camera.mp4`) can faintly echo in the synthesized overlay even when the LoRA itself was trained on watermark-cropped frames.
- Single forward camera physics: regions beside or behind the ego vehicle are only observed after the camera sweeps past them; `Wan2.1-VACE+LoRA` fills unseen areas as an explicitly marked imagined layer and never replaces observed pixels.
- Single-GPU concurrency: running background `Wan2.1-VACE` BEV diffusion (~2.26 s) on the same RTX 5070 temporarily time-slices `/world/frame` (`7.92 → 5.48 updates/s` during active bursts); toggling **Diffusion BEV** off restores full live throughput immediately, and `--no-mask-rcnn` switches back to Faster R-CNN boxes (`~9 Hz`) if needed.
- Novel-view diffusion (`~3.2 s` per frame at 8 steps) is keyframe/on-demand rather than 30 FPS continuous neural video rendering; real-time 30 Hz continuous neural rendering would require a 1-step distilled or TensorRT-compiled video diffuser.
- Level-road pitch/height damping stabilizes flat streets (`+0.64 m` vertical drift on the dashcam turn; `+0.16 m` over 23 m on the town walk), but steep ramps/hills still introduce metric drift compared with wheel odometry + IMU.
- Articulated 3D vehicle models, headlights, brake cues, the curved ego corridor, `+0.0s .. +3.0s` rollouts, and diffusion fills in **Live world** are tracked/generative estimates; switch to **Live world (observed)** to inspect observed pixels only.

## A stronger version with memory

The second demo replays ten seconds of the vault's October 24 iPhone trail. For each output frame it selects the latest RGB frame at or before the target time, pairs its depth and confidence by frame number and uses its ARKit pose. It accumulates at most three seconds of past geometry (24 sampled frames), keeping medium/high-confidence measurements from 0.2 to 5.5 m. The green dot is the recorded phone position. Areas beyond the measured surfaces remain empty. The export runs at 8 fps of source time. [Watch the LiDAR replay](../exports/street-view/iphone-lidar-replay.mp4)

```powershell
uv run --project services/recon python eval/rolling_lidar_preview.py "<Stray Scanner folder>" "<new-output.mp4>" --start 44 --seconds 10
```

For a permanent scene, the same trail already has a 600,000-triangle mesh and a trained 2,994,422-splat scene in the vault. Brush trained that scene in 36.3 minutes. Open the October 24, 2026 day in the regular DAYCUBE 3D viewer to explore it. [Scan pipeline and checks](splat.md)

For the next live build, use a LiDAR-equipped iPhone to stream synchronized RGB, depth, intrinsics, confidence and pose over USB. Record3D exposes those inputs to a Windows receiver. Adapt them to the replay's coordinate convention, check projection on a stationary wall and repeat a short loop to measure drift. Keep a persistent map for static surfaces and use short-lived tracks for moving road users so that cars do not leave a trail of parked copies. A pre-scan can supply the far side of a street or a room that the live camera cannot currently see. Generative completion could fill visual gaps in a separately marked layer. The physical RGB-D receiver, moving-object tracking and this completion layer are future work. [Record3D stream example](https://github.com/marek-simonik/record3d/blob/master/demo-main.py) · [ARKit scene depth](https://developer.apple.com/documentation/arkit/arframe/scenedepth)
