# A low-latency world model for DAYCUBE

**15 December 2026 update.** Read the [results of cycles A–E](world-model-audit.md) and the [revised architecture and Gemini Neon handoff](gemini-neon-world-architecture.md) before using this earlier plan.

Engineering plan · December 12, 2026 · one RTX 5070 with 12 GB · single camera first

**Start with a half-second buffer and a renderer that can leave a hole.** Draw from the
best available observation immediately. For the higher-quality view, let the next 500 ms of
video reveal surfaces that were hidden. Keep the people and the virtual camera at the time
being displayed. Train a small network to decide when an observation is trustworthy.
Spend generative compute on the remaining gaps, and keep those pixels identifiable.

The first deliverable is a stable virtual camera that follows a walk or a street clip.
A second deliverable is a simulation that can predict what happens after the recording.
They need different tests. A convincing overhead picture can still put a person in the
wrong place.

### Decision in brief

- **Keep the fast path.** The warm browser applied new street observations about seven
  times per second. Frame age when applied was about 0.12 s at the median. The first
  update took 2.35 s on the first play. Address initialization separately.
- **Test the buffered path next.** On one recorded walk, limiting the next half-second
  of images to uncovered pixels raised median coverage from 82.9% to 92.2%. It left
  visible motion errors. The proposed buffered target is below one second of delay.
- **Postpone large-model training.** First show that the right information reaches the
  renderer. A single saved chase completion took about 3.3 s with 91% of the image
  marked for generation. Build the selector and the motion tests before buying compute.

[Tesla's approach](#what-explains-teslas-result) · [Profile](#where-daycube-spends-its-time) ·
[Experiment](#what-half-a-second-buys-on-the-november-walk) · [Budgets](#the-design-to-build) ·
[Implementation](#implementation-order) · [First release](#first-implementation-cycle-and-release-checks)

## What explains Tesla's result

[Tesla's V15 demonstration](https://www.youtube.com/watch?v=eNBqkc7V1nU) describes continuous
video from a virtual camera above the vehicle. [Tesla's FSD overview](https://www.tesla.com/fsd)
describes cameras covering the surroundings. The [downtown clip](https://x.com/niccruzpatane/status/2124354639399370872)
sets the visual goal. Its [public description](https://blog.remixt.app/en/p/6679/) gives no measured latency.

In [Musk's engineering reply](https://x.com/elonmusk/status/2124458557525397780),
[reproduced here](https://ai.satyajit.si/articles/tools-and-papers-roundup-nov-24), he describes
a larger model used offline for synthetic data and a smaller model in the car.

1. A shared vision encoder turns recent camera streams into features. Both the driving network
   and a separate visualization branch use them. The visualization can reuse perception work.
2. He describes a roughly one-billion-parameter generator conditioned on those features. It
   adds noise to its previous rendering and updates it using new evidence. Prior output gives
   the model a starting point for appearance and motion. New observations can correct it.
3. He reports eight images per output chunk at 36 fps, with work distributed across four
   18 Hz encoder cycles on part of an onboard accelerator. Eight frames span about 222 ms.
   Four encoder periods also span about 222 ms. The display can advance every 27.8 ms while
   the next group is produced. This explains a possible sustained rate. It does **not**
   measure the delay between an event and its first appearance on the display.
4. He uses both “conditional mean-flow” and “diffusion” for this branch. [MeanFlow](https://arxiv.org/abs/2505.13447)
   studies learning the average change over an interval to reduce sampling work. Tesla's
   precise sampling schedule, losses, training data, pose representation, image size, buffering
   and end-to-end latency are unverified. Four hardware cycles do not establish four denoising steps.

The plausible quality advantages are simultaneous views, repeated observations of the same
surfaces, shared features, temporal conditioning and training on the actual viewing task.
How much each contributes is unknown. A single walking phone can gather multiple views of a
stationary railing over time. It cannot observe both sides of a moving person at the same instant.

## Where DAYCUBE spends its time

### Street video on the current checkout

The local [stage profiler](../exports/world-plan/profile_stages.py) wraps the existing
[engine benchmark](../eval/benchmark_live_world.py) without changing its outputs. Input was
`front-camera.mp4` (SHA-256 prefix `bc8d5f091be7`), 277 RGB frames sampled at 10 Hz, 384 × 170,
75° horizontal field of view, scale 1. Three warm-up frames were excluded, leaving 274 per run.
Windows, Python 3.11.9, PyTorch 2.9.1+cu128, DAV2 Outdoor Large with the local metric adapter,
Mask R-CNN v2, ALIKED and LightGlue. No diffusion, HTTP or browser in this measurement.

| Synchronous wall time per accepted frame | Run 1 median | Run 2 median |
| --- | ---: | ---: |
| Metric depth | 26.3 ms | 26.2 ms |
| Object detection and masks | 30.6 ms | 30.9 ms |
| Camera motion and scale | 26.3 ms | 25.9 ms |
| Extract observations | 2.3 ms | 2.3 ms |
| Integrate map | 6.3 ms | 6.2 ms |
| Track actors | 0.7 ms | 0.7 ms |
| Prepare live depth mesh | 0.9 ms | 0.9 ms |
| **Whole engine median / p95** | **95.9 / 125.5 ms** | **94.4 / 134.8 ms** |
| **Sustained engine throughput** | **9.39 updates/s** | **9.99 updates/s** |

Depth, detection and motion estimation together consumed about 89% of mean processing
time in each run. The map is a smaller cost. These are wall times, including existing
device transfers, with no extra synchronization around each GPU operation. Peak PyTorch
allocation was 2,332 MiB and excludes the browser and diffusion. Independent medians need
not add to the median total.

**Tail latency matters.** In [run 1](../exports/world-plan/stages-first.json), frame 192
immediately after a cut took 2,188 ms, including 2,112 ms in odometry. The same frame took
154 ms in [run 2](../exports/world-plan/stages.json). Other work was active during the first
run. The cause is unconfirmed. Both runs identified the same two cuts and motion counts.
Reproduce this stall under isolation before attributing it to a kernel, loading or contention.

### The slow image path

The [saved VACE run](../exports/street-view/v4-diffusion-report.json) measured **3,304.5 ms**
for the daytime chase image and **3,196.3 ms** for the nighttime one. Their masks marked
90.9% and 71.3% of the view for generation. The bird's-eye job took 2,256 ms. These are
historical single calls with a warm model. They are not the latency of the entire viewer.

At the daytime rate a serial worker finishes about 0.30 stills per second. At 24 fps
about 79 display intervals elapse while one still is computed. A two-second buffer can
hide start-up delay only if the renderer then produces at least one second of usable video
per second. A single 3.3-second image cannot sustain that stream. Reducing the step count
alone leaves the same missing information and temporal consistency problems.

### What the existing algorithms optimize

| Component | Useful work to keep | Why quality breaks |
| --- | --- | --- |
| [Scan replay](scan-replay.md#the-experiment-before-it) and Brush | Calibrated source images, depth and the option to inspect a static reconstruction | The November 27 scan has 58 views over 23.5 s. A static fit blends people across time. The current replay can borrow future images and still stretch near edges. |
| [Live perception](../services/recon/world_engine.py) | Depth, masked visual odometry, scale stabilization and tracking | Depth, detection and keypoints each process the image. An inferred depth error moves every projected surface. A street camera prior is especially fragile indoors. |
| [Static map](../services/recon/rolling_world.py) and [browser](../apps/live-preview/world.js) | Bounded surface samples, a rolling road grid and stale-surface removal | The photographic history is constructed with **one slot**. Its old multi-slot path was disabled to avoid persistent walls. The live mesh filters road, sky, moving objects, high surfaces and much of the central corridor. Re-enabling five slots blindly would restore stale surfaces. |
| [Actor tracker](../services/recon/actor_tracker.py) | Short-lived identity, motion and a transparent prediction baseline | The rollouts use kinematics. A generated photograph of a forecast does not validate the forecast. |
| [VACE training](../eval/finetune_vace_lora.py) and [inference](../services/recon/world_diffusion.py) | Offline teacher candidate for hard gaps | Training used 80 masked stills with artificial masks. Validation loss used 26 examples. Decoded image metrics used 3 chase stills and 1 overhead still. Both inference calls request one frame. No sequence loss measures moving-object consistency. |
| [Browser capture](../apps/live-preview/scene.js) and [transport](../apps/live-preview/preview.js) | One outstanding frame, generation checks and actor interpolation | The client posts a JPEG, applies the world delta, then separately requests the latest mesh. Scene and mask capture use separate asynchronous passes. Their identities must be checked before temporal fusion. |

The [depth adapter](../exports/street-view/finetune-dav2-report.json) used a LiDAR trail,
a rendered town and a dashcam anchor. Its depth metrics do not test overhead video.
The [VACE adapter](../exports/street-view/finetune-vace-report.json) updates 4.79 million
parameters. The much larger base transformer still runs at inference.

## How old is the picture in the browser?

The [browser trace](../exports/world-plan/frame-age.json) replays the same 27.7 s file at
normal speed twice on one local server. Live world, Chase, no diffusion, Chromium 156,
1240 × 800 viewport, ANGLE D3D11 on the RTX 5070. The test starts at the video frame
callback, checks matching mesh and world sequence numbers, and samples the video clock
when the browser updates the time label after applying the data. It also checks the next
animation callback. This excludes sensor exposure, camera transport, display scanout
and any physical camera-to-screen measurement.

| Measurement | First play | Repeat |
| --- | ---: | ---: |
| First callback until data applied | 2,351 ms | 96 ms |
| Applied updates after 3 warm-ups | 177 | 193 |
| Applied world updates per second | 7.13 | 7.07 |
| Update interval, median / p95 | 136 / 168 ms | 136 / 170 ms |
| Source age when applied, median / p95 | 129 / 151 ms | 115 / 151 ms |
| Source age at next animation callback, median / p95 | 131 / 152 ms | 117 / 152 ms |
| Previous source age by the next update, median / p95 | 263 / 315 ms | 250 / 316 ms |

One service start took 7.67 s before the status endpoint answered. It was separate from the
first play. The first callback also spent about 679 ms between receiving the frame headers and
issuing the mesh request. That interval includes client processing and rendering. Profile it
before blaming a particular shader. During steady playback the second request itself took
about 1.3 ms to headers at the median. Pairing the payloads first buys correctness.

A camera can respond to a mouse movement on every draw even when its latest geometry is
older. Smooth screen motion, fresh measurements and new generated frames are three separate
rates. Report each separately, including missed deadlines.

## What half a second buys on the November walk

The [availability test](../exports/world-plan/lookahead.json) starts from the
[recorded replay benchmark](scan-replay.md#the-experiment-before-it). Hold out every fifth image starting at index 1.
Keep those same 12 withheld throughout. Evaluate the 11 queries with two or more earlier
source views. The first query only had one. For each target time `t`, rebuild depth support
using only source frames through `t + L`, for a range of budgets `L`. Render the same estimated
test pose with the WebGL shaders. All unrestricted scores reproduced the prior benchmark
for these 11 views.

| Available later video | Median coverage | Median coverage at +50 cm | Median full-frame PSNR |
| --- | ---: | ---: | ---: |
| None | 82.94% | 62.72% | 13.16 dB |
| 250 ms | 82.94% | 62.72% | 13.16 dB |
| 500 ms | 87.38% | 71.66% | 12.72 dB |
| 1,000 ms | 87.44% | 73.34% | 12.72 dB |
| 2,000 ms | 87.44% | 72.86% | 12.72 dB |
| All later views | 87.44% | 72.86% | 12.72 dB |
| **500 ms, fill empty pixels only** | **92.18%** | Untested | **13.50 dB** |

With the standard compositor, the half-second budget improved PSNR on 7 views, hurt 3,
and tied 1. The median across views fell. At 14.9 s, choosing a different primary view
dropped coverage from 95.6% to 69.0%. More available images can make a bad choice worse.

**The strongest cheap baseline was to keep the first projection and fill its holes.**
In the evaluation harness this improved PSNR over the past-only projection on 10 of 11
views and tied the other. The median of the paired changes was +1.30 dB. That differs from
subtracting the two column medians, which can represent different scenes.

Missing pixels count as black, so almost any plausible colour can improve a full-frame score.
On just the 245,605 newly filled pixels, projected RGB had a mean absolute channel error of
25.30 on a 0–255 scale versus 36.96 for copying the closest available photograph into the
same mask. The projection won 8 of 10 changed views. At 10.1 s it was much worse, 89.7
versus 17.0. At 8.8 s it also lost on the repaired region, even though the full image scored
higher. These failures motivate a per-pixel decision and an explicit unknown state.

This is one development sequence. Source poses and depth were originally estimated with
the full clip. The test limits the images and votes the renderer sees and supplies the
estimated query calibration from the capture. It cannot establish live prediction quality, person
identity, performance at an unobserved viewpoint or the runtime of a buffered implementation.
The +50 cm test has no reference photo. The two projection passes were combined offline.
A live implementation still needs timing, quality and motion tests.

## The design to build

Give each displayed image a target time, target camera and deadline. Keep two paths.

- **Live** uses data through the latest accepted time. Update the view immediately from
  the latest reliable camera and geometry. Use this during interaction, warm-up or recovery.
- **Buffered** follows the same timeline about 0.7–1.0 s behind the incoming video.
  Allow up to 500 ms of recorded context after the target time. Spend the remaining budget
  on processing, scheduling and presentation. Stop waiting at the deadline. Delay audio
  and the playhead consistently. Show the delay and provide an immediate way back to Live.

At a target time of 8.8 s, a frame captured at 9.1 s can contribute a newly visible wall.
It cannot automatically replace the person who was standing in front of it at 8.8 s.
The age of a source and the time being illustrated are separate metadata.

| Proposed first release budget on the 5070 | Target to test |
| --- | --- |
| After the source starts | Show the original immediately when available. Aim for the first warm 3D update within 2 s. Measure cold startup separately. |
| Live, 1× file replay | p95 source age at application ≤200 ms and p95 previous-source age at the next update ≤350 ms. Keep at least 7 accepted updates/s. |
| Buffered | p95 target age at application ≤1 s. Drop optional work before the displayed timeline reaches 2 s behind. |
| Interaction at 960 × 540 | Aim for 30 draws/s in motion and p95 draw interval ≤42 ms. Count reprojected draws separately. No settled idle or hidden draws. |
| Resource limits | Start with 8 RGB-D keyframes, a 2 s metadata window, one active update and one replaceable pending input. Enforce byte limits and a 10-minute memory plateau test. |

These are proposed acceptance targets. To test scheduling, reserve 500 ms for lookahead,
200 ms for the last required world update, 100 ms for selection and rendering, and 200 ms
for jitter in the buffered path. A budget allocation is not a measured latency distribution.
A 30 fps display still has only 33.3 ms per draw. The slow work must finish asynchronously.

## Implementation order

### 1. Give every update a consistent time and identity

Change [preview.js](../apps/live-preview/preview.js), [live_preview.py](../services/recon/live_preview.py)
and [world-protocol.js](../apps/live-preview/world-protocol.js) first.

- Version the [world contract](../packages/schemas/preview_world.schema.json) and
  [diffusion contract](../packages/schemas/preview_diffusion.schema.json) in JSON Schema.
  Include a session or reset generation, source frame ID, capture time and units,
  pose, intrinsics, camera ID, geometry revision, viewport and target time. Validate binary
  bounds and declared units. Live depth currently uses centimetres and replay uses millimetres.
- Bind the image, pose, masks, map delta and mesh to the same generation and sequence.
  Use one packet or an exact sequence lookup. Keep the higher-resolution browser colour
  until its matching result arrives. Freeze the scene and mask from one render state before
  asynchronous encoding. Restore state in a finally block. Invalidate late overlay results on
  camera change, seek, pause, cut, calibration change or new source.
- Drop superseded **inputs** before processing. A map update is incremental. Dropping an
  intermediate delta after integration requires a resync or a coalesced delta with a valid
  base. Never apply a patch to another generation or an incomplete predecessor.
- Present raw video during initialization. Preload once per session, warm with a clearly
  synthetic frame, clear the temporary map, then admit real frames. Trace model loading,
  first shader compilation, the first two updates after every cut and dropped frames.
  Do not start the generative worker until the live path is stable.

**Gate** · Force stale replies, two tabs, a rewind, a dropped delta and a scene cut.
No mismatched textures, stale generated pixels or silent failure. Measure cold and warm runs
independently. Keep the existing viewer design and scene choices.

### 2. Build a short photographic memory that knows what can move

Work in [world_engine.py](../services/recon/world_engine.py),
[odometry.py](../services/recon/odometry.py), [rolling_world.py](../services/recon/rolling_world.py)
and [world.js](../apps/live-preview/world.js). Share the projection math and test fixtures
with [recorded replay](../apps/viewer/src/lib/replay.ts). Keep their input adapters separate.

1. Prefer synchronized device poses, calibrated intrinsics and actual depth when available.
   Preserve missing values and confidence. On ordinary video, estimate pose and depth,
   track inliers and reprojection error, and reduce camera displacement when tracking fails.
   Stop writing to persistent geometry on a bad pose. Reacquire before fusing again.
2. Keep a small set of frames chosen for sharpness, viewpoint change, added coverage and
   pose quality. Start with eight and project the best two or three for each query. Retain
   source IDs, timestamp, depth, colour, segmentation and confidence. Expire dynamic evidence
   quickly. Evict stale or redundant views first. Bound decoded textures and transient buffers
   by bytes as well as count.
3. Keep the rolling surface map for static structure. Keep people and vehicles on separate
   tracked layers with image masks, local depth, velocity, age and uncertainty. Use image
   motion after subtracting camera motion to catch objects missed by the street detector.
   Use the road grid only in street scenes. Preserve indoor walls, ceilings and floors.
4. In Buffered mode, continuously re-estimate the last 500 ms of poses and actor tracks with
   new measurements. Keep the original measurements immutable. Rebuild affected local
   projections if a pose changes. Publish only the finalized target time. No future sample
   may enter Live mode.
5. Across visits, store a separate versioned static submap only after reliable alignment and
   repeated geometric agreement. Retrieve it only after successful relocalization. Show age,
   retire contradicted surfaces and keep people, transient clutter and generated pixels out
   of persistent place evidence. If alignment fails, start a separate local map.

**Gate** · Sweep one, three, five and eight frames at equal input resolution. Score coverage,
colour error, double edges, persistent ghosts, memory and update time. Roll back any setting
that restores stale walls. Test the same motion indoors, on the road and during a sharp turn.

### 3. Render what was visible at the chosen time

In [scene.js](../apps/live-preview/scene.js) and the shared projection code, build the target
view in depth order. Keep source identification and a separate status for each output region.

```text
At target time t, draw supported past samples and the actors estimated at t.
If buffered, collect permitted samples with timestamps up to t + 500 ms.
For each uncovered pixel, reject mismatched depth, moving edges and stale poses.
    Accept a later static sample only if the geometry is consistent.
    For a moving sample, require a track and warp it back to t, or abstain.
Composite a separate optional inferred layer under the remaining unknown area.
Late camera changes reproject the same scene and invalidate incompatible completion.
```

Use a depth buffer for occlusion and split triangles at strong depth jumps. Reject stretched
triangles using projected area. A closer surface can occlude a stored point. A reliable
farther return along the same ray can contradict it. Distinguish both from missing depth.

The measured fill-only rule is the first control. The proposed motion and geometry filters
are additional experiments. An old projection may already be wrong. Permit replacement only
when a new candidate has **calibrated** lower expected error and passes an occlusion check.
Measure the errors on replaced pixels separately.

**Choose the camera from evidence.** For each requested pose, test a few lower-resolution
candidate offsets between the recorded path and the request. Score reliable coverage,
stretch, moving-edge disagreement and change from the last pose. Select the largest supported
offset and ease toward it. If the user pins a specific camera, keep it fixed and reveal gaps.
Always report the actual offset in testing. Evaluate fixed rises of 0, 0.25, 0.50 and 1 m,
plus a fixed backward offset and yaw sweep. An adaptive camera must never be scored as a
successful high view merely because it retreated to the source.

**Gate** · Reproduce the pixel control on the source walk, then repeat on unseen visits.
The first pass must leave already covered output unchanged when filling gaps. Require a
measurable advantage on repaired pixels over unwarped copying and no worse moving-edge trails
at matched coverage. Include the failures at 8.8, 10.1 and 14.9 seconds in every review.

### 4. Make updates predictable on one GPU

Start with the measured stages. Preserve the current models as the quality baseline.

- Track inexpensive feature motion between keyframes. Run the heavier matcher on low
  inlier counts, rapid motion, scene cuts and regular refreshes. Test a bounded fallback
  when a match misses its deadline. Drop the pending frame before allowing prolonged backlog.
- Test segmentation every second or third accepted frame with short-lived mask propagation.
  Force immediate redetection at occlusion, rapid turns, new motion or poor confidence.
  Retain full detection if moving objects leak into the static map.
- Test a smaller depth backbone and a temporally warped residual update. Refresh full depth
  at large parallax, disocclusion or scale drift. Check calibrated metre error and edge
  accuracy. Good-looking depth alone is insufficient.
- Cache features by session, frame, scale, intrinsics, preprocessing revision and model hash.
  Share an encoder only after training compatible heads and measuring the result. The
  current detector, depth network and matcher cannot simply exchange features.
- Keep high-frequency camera motion and display interpolation in WebGL. Reuse render targets,
  textures, grids and masks. Stop drawing after settling, pause or hide. Cancel stale work
  on seek and release owned objects on close. Measure queue age, peak memory and p99 stalls.

**Gate** · Compare one change at a time against the same ordered frames, same camera and
same quality metrics. For pure scheduling changes compare deterministic outputs, identity
and units. For approximate updates check drift, missed actors and new ghosts. Disable a
change if tail latency, memory or accuracy regresses beyond the agreed budget.

### 5. Train the selector before the generator

The first learned output is a source choice, a reliability estimate and an option to leave a
pixel unknown. This task has inexpensive supervision. When the camera moves, a previously
hidden surface often becomes visible. A later observation can tell us which earlier
projection was right.

**Pilot data.** As a starting experiment collect or identify 20–30 locally authorized short
sequences covering static rooms, crowds, reflections, turns, night streets, stops and
revisits. Inventory available clips first. Split by place or route and recording session
before extracting frames. Reserve completely unseen places for the final test. Keep synthetic
town views labeled, score them separately and vary lighting, motion and camera height.
A small synchronized second camera on a subset is the highest-value optional hardware test.
Mount it at a known offset, calibrate both cameras, and hold its images out of all input paths.
That gives actual reference pictures for a raised view and a moving actor at the same time.

**Construct each training example.**

1. Hide a target photograph. For Live, run pose, depth and tracking using only past inputs.
   For Buffered, permit exactly the selected delay. Exclude the target from geometry, support
   votes and features. Use calibration or an external pose for the requested view. Exclude
   future information from normalization and persistent map initialization.
2. Render candidate source colours, relative depth, visibility, time difference, viewing
   direction, camera baseline, support count, flow residual, mask age and pose uncertainty.
   Use actual missing regions from the renderer. Add controlled errors such as dropped
   frames, moving occluders and noisy depth.
3. Use the hidden photograph and valid reference depth or tracks to score candidates.
   Mask ambiguous correspondences. Train a distribution over sources plus “unknown” using
   source-selection loss, robust visible-pixel colour loss and confidence calibration.
   Penalize inconsistency only where the same surface is visible at both times.
4. Start with a small convolutional head on low-resolution features and apply its weights
   to full-resolution source pixels. Freeze the expensive encoders. Train on cached clips
   in mixed precision with small batches. Validate across entire videos. Compare against
   the deterministic fill-only rule at the same coverage and frame-age budget.

**Gate** · As an initial decision threshold, require at least 10% lower mean absolute
error in newly filled regions on held-out visits versus the stronger of the fill-only
and copied-image controls, at matched coverage. Require no regression in moving-edge
ghosts or confidence calibration and target ≤10 ms extra p95 time per accepted update.
Report uncertainty by resampling whole visits. Keep the deterministic rule if gains vanish
outside the training locations.

### 6. Add generation only where evidence runs out

Retain [VACE](../services/recon/world_diffusion.py) for optional paused previews and as a
candidate offline teacher. Start by testing on real renderer holes, using sequences with
ground truth where possible. Synthetic teacher outputs are suggestions, never observations.
Keep the observed colour and status buffers separate, including seam pixels. The current
diffuser can feather its boundary and the HTTP path JPEG-encodes the result. Compare exact
source preservation **before** lossy encoding.

- Train a small recurrent image completion model first. Condition on the target camera,
  depth, occupancy, motion, confidence, a recent image feature cache and the previous
  completion warped to the new view. Reset history on cuts and disocclusions. Generate
  only unsupported tiles with a margin. A full-frame transformer run with a black mask
  still costs a full-frame inference.
- If the small model fails on new appearance, compare it to a one- or few-step generative
  student distilled from a stronger offline model. Train on short sequences and include
  the student's own prior outputs to expose feedback errors. Test against the simpler
  model for identity changes, repeated textures, flicker, compute and time to the first
  valid frame. [Self Forcing](https://arxiv.org/abs/2506.08009) and
  [NVIDIA's streaming distillation experiments](https://research.nvidia.com/labs/cosmos-lab/blog/cosmos-simulation-distillation/)
  provide relevant examples. Their performance does not predict performance here.
- Benchmark one small batch of changed regions per update. For example, a 5 Hz repair
  stream has 200 ms between results. Start with a **20 ms GPU work target per batch**
  to preserve room for perception and drawing. A 200 ms blocking GPU job could still miss
  the display budget. Use a single bounded worker, reject stale jobs and turn it off when
  contention harms the live path. Reproject valid cached appearance between repairs.
- For an experimental true video branch, test 4 frames at 24 fps. Its sustained completion
  interval must be at most 167 ms per chunk **including contention**. Compare chunking,
  single-step residual prediction and no generation with the same inputs. If it misses the
  budget, keep it offline. Avoid training a billion-parameter model from scratch on this PC.

**Gate** · Independent masks must identify recorded, reprojected, generated, predicted and
unavailable content. Generated pixels cannot become measurements, training truth, retrieval
evidence, identity records or persistent surfaces. Newly visible real evidence wins immediately.
Avoid generating identities, text or object counts for factual playback. Offer a plainly
labeled illustrative view and a reconstruction-only view. When most of a requested pose is
unobserved, reduce the automatic offset or show the gap.

### 7. Learn motion and support counterfactual simulation

The existing [actor and camera rollout](../services/recon/actor_tracker.py) is the baseline.
Keep simulation separate from playback and the factual vault.

- Predict where tracked objects and occupied space may be 0.5, 1 and 2.5 seconds later,
  conditioned on past motion and a proposed camera path. Use multiple plausible trajectories
  with probabilities. Train on later observations as labels. Do not give the prediction
  branch those observations as inputs.
- Compare against persistence and constant-velocity or constant-turn motion. Measure
  displacement in metres where reliable references exist, occupancy accuracy, missed moving
  objects and uncertainty calibration at each horizon. With image-only evidence, report
  image-space errors and leave unsupported metric claims out.
- Render each hypothesized state using the same camera and provenance rules. Let the user
  move the virtual camera independently of changing what an actor might do. A single
  recording cannot verify how a person would react to an action that never happened.
  Validate alternatives first in explicitly synthetic scenes with known outcomes.

**Gate** · Release learned prediction only when it beats the motion baselines on held-out
sequences and clearly indicates uncertainty. A generated video of a plausible alternative
is an illustration. It provides no evidence that the event happened.

## First implementation cycle and release checks

| Order | Change to review | Evidence needed before moving on |
| --- | --- | --- |
| A | Instrument frame age, warm-up, sequence ownership, dropped inputs and reset. Keep existing rendering. | Repeat the two browser traces. Confirm source IDs and timestamps survive a dropped packet. Explain or bound the cut stall. |
| B | Add buffered replay behind a switch. Compare past-only, normal 500 ms and gap-only 500 ms using identical poses. | Reproduce the development scores with the WebGL implementation, preserve existing projected pixels and measure runtime and memory. |
| C | Transfer the projection kernel to Live World. Enable a short validated static history, dynamic masks and camera limits. | Two-minute sequences with cuts, quick turns and stopped motion. Inspect the same target times across all variants. Check the live budgets. |
| D | Run the selector pilot against unseen locations and the independent raised camera. | Beat the strongest simple control at matched coverage and report the worst failures. |
| E | Try selective completion, then a separate forecasting experiment. | Meet the relevant acceptance criteria without slowing the factual view or changing its evidence. |

A through C can start with the current local hardware and models. Defer additional GPU
spending until the synchronized-camera test shows whether observation coverage or model
capacity limits the result. If an extra viewpoint removes more error than the learned
selector, improve capture first. [LiveStre4m](https://arxiv.org/abs/2604.06740) is a useful
multi-camera reference for separating keyframe reconstruction from display interpolation.

For every candidate retain source and model hashes, software versions, identical camera
matrices, warm-up policy, raw timings, valid-pixel masks and per-sequence results. Report
full-frame scores, error on common support and newly filled pixels, the fraction generated
and unavailable, flicker on the same tracked surfaces, moving-edge trails and actor identity
switches. Evaluate cold start, normal operation, p50/p95/p99 age, missed deadlines, memory
growth and recovery from cuts separately. Include full videos at normal speed. Never select
solely by the sharpest frame.

### Reproduce this planning study locally

The scripts and raw data below are local study outputs under the ignored
[`exports/world-plan`](../exports/world-plan/) directory. They require the matching private
inputs, the repo's Playwright Chromium, FFmpeg, the recon environment and cached models.
Run the GPU workloads separately. The browser script starts its own local server on port 17931
with diffusion disabled and closes it after the two plays. The stage script writes one run
at a time. Preserve the first report before repeating. The availability test expects
[the replay reference scores](scan-replay.md#the-experiment-before-it).

```powershell
services/recon/.venv/Scripts/python.exe exports/world-plan/profile_stages.py
node exports/world-plan/frame-age.mjs
uv run python exports/world-plan/lookahead.py
```

[Stage timing](../exports/world-plan/stages.json) ·
[Browser samples](../exports/world-plan/frame-age.json) ·
[Per-view scores](../exports/world-plan/lookahead.json) ·
[Local comparison images](../exports/world-plan/examples/)

**Status** · This study profiled the existing engine and tested frame selection offline.
The 500 ms policy, shared feature encoder, additional camera, generative student and learned
prediction are proposed work. The live service and training weights have not been changed
by this study.
