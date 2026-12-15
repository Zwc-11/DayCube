# DAYCUBE world architecture and Gemini Neon handoff

**15 December 2026 · Proposed engineering plan for a single 12 GB RTX 5070**

**For the new training experiment, [start with Gemini's local training brief](../GEMINI-WORLD-TRAINING.md).** It includes a measured CPU control and a proposal to learn source selection and alignment jointly. The visibility benchmark below remains a prerequisite for evaluating a viewer change.

Read [the branch diagnosis and measurements](world-model-audit.md) first. Only the frame-pairing corrections, camera telemetry and error audit described there have landed. The system below is a design to test.

## What Google has published

There are two relevant products. The name **Gemini 4 Neon** is real. It makes sense as the engineering assistant for this work. The comparator for interactive generated video is **Genie 4**.

| Question | Public answer | Implication for DAYCUBE |
| --- | --- | --- |
| What is inside Neon? | [Neon's model card](https://deepmind.google/models/model-cards/gemini-4-neon/) describes an adaptation of [Carbon](https://deepmind.google/models/model-cards/gemini-4-carbon/), which points to [Argon](https://deepmind.google/models/model-cards/gemini-4-argon/). Argon uses a multimodal sparse mixture-of-experts Transformer. | The family routes tokens to a subset of specialist networks. That is the documented lineage. Exact Neon layer counts, expert routing, active parameter counts and adaptation details are unspecified in those cards. |
| Can Neon render the stream? | [Google's API specification](https://ai.google.dev/gemini-api/docs/models/gemini-4-neon) lists text, images, video, audio and documents as inputs and text as output. | Use it to inspect code, review aggregate failures, write experiments and interpret results. No model call is needed in the viewer loop. |
| What produces Google's interactive worlds? | The [Genie 4 model card](https://deepmind.google/models/model-cards/genie-4/) describes a Transformer system built on [Gemini Omni Flash](https://deepmind.google/models/model-cards/gemini-omni-flash/) with Gemini reasoning and steering. It accepts images, text and ongoing actions and generates up to 24 fps at 720p with synchronized audio. | Study the separation of visual synthesis, evolving context and user control. Google acknowledges spatial drift and object permanence limits. The card does not identify Neon as the controller or publish a complete training or serving recipe. |

A world can look convincing while a shop sign changes when you turn back. A personal recording needs stronger evidence guarantees. A generated sign, person or event must stay distinguishable from what the camera saw.

### Why the Tesla reference looks continuous

The [linked clip](https://x.com/niccruzpatane/status/2124354639399370872) sets the target look. [Musk's technical description](https://x.com/elonmusk/status/2124458557525397780), available in [this transcription](https://ai.satyajit.si/articles/tools-and-papers-roundup-nov-24), describes a separate roughly 1B-parameter conditional mean-flow visualization model. It shares recent vision features with perception, starts from a noisy prior visualization and produces groups of eight frames at a 36 fps playback cadence. The encoder runs at 18 Hz, with work spread over four cycles. This is a public account of the visualization path. The original X video was inaccessible during this review.

Eight frames occupy about 222 ms at 36 fps. Four 18 Hz periods also occupy about 222 ms. That arithmetic explains how a pipeline can keep a display moving while it computes a later group. It cannot tell us the first-frame delay, sensor-to-screen delay or which samples were observed. Google’s 24 fps is also an output rate. At 24 fps, a viewer presents an image roughly every 42 ms. It can reuse a prior state while the next perception update takes longer. A 500 ms presentation buffer spends half a second of latency before additional scheduling overhead.

DAYCUBE currently asks an optional image generator to solve single stills. Eight calls taking 1.7 seconds each would take 13.6 seconds in series. The first experiment for a smaller compute budget is to reuse geometry, previous aligned features and measured motion across the entire sequence.

## Proposed local architecture

Use three explicit modes. **Live** uses evidence through time t. **Buffered** displays t while allowing selected, time-stamped static support through t + 500 ms. **Simulate** advances a separate predicted state from a closed prefix and labels its output synthetic. The on-disk recording is immutable in all modes.

```mermaid
flowchart TD
  A[RGB, timestamp, intrinsics] --> B[Depth, pose, masks and uncertainty]
  B --> C[Static geometry and source photographs]
  B --> D[Dynamic tracks with visibility and uncertainty]
  C --> E[Project candidates into the requested camera]
  D --> E
  Q[View pose and display time] --> E
  E --> F[Depth test and source selection]
  F --> G[Supported colors, source IDs, confidence and gaps]
  G --> H[Evidence view]
  G --> I[Optional temporal completion]
  J[Previous aligned features and validity] --> I
  I --> K[Illustrative composite with provenance]
  C --> L[Snapshot at the observation cutoff]
  D --> L
  L --> M[Forecast scene state under a selected action]
  M --> N[Simulated view with separate state and provenance]
```

### 1. Estimate what is visible before choosing the camera

Back-project a source pixel with depth z using its actual camera calibration. Move that 3D point into the requested camera and project it. The closest supported point wins each depth test. For example, at a 500 px focal length, 0.5 m sideways motion moves a point at 2 m by 125 px. If the depth estimate says 3 m, it moves by only 83 px. That 42 px mismatch can create a second edge even with perfect color.

Start with the [existing mesh and history policy](../apps/live-preview/world-history.js). Build a low-resolution target depth and support map for several camera offsets. Count pixels supported by front-facing, depth-consistent triangles after occlusion. Exclude sky decoration, asphalt, avatars, generated colors and UI. Report the whole viewport and the foreground region separately. Use the effective camera matrix, including orbit, pitch and clamps. Fixed mode must keep its pose. Initially run candidate scoring only in the offline benchmark. Later allow adaptive mode to gently retreat if the requested framing is unsupported.

Select history by the **additional target pixels** a frame can support after the depth test. Five adjacent photos of the same doorway can add less than one older photo looking round the corner. Keep the byte and age limits, reset on cuts and discard stale entries on source, generation or calibration changes.

### 2. Fix visible errors before declaring pixels final

Keep the captured pixels and their metadata unchanged. Distinguish direct measurements, reprojected estimates, generated content and unknown areas. A valid projection only establishes a candidate. Compare its depth, forward and reverse pose consistency, viewing angle, image sharpness, dynamic overlap and agreement with other photos.

Start with nearest valid, closest depth and a robust multi-view vote. Compare against a small per-candidate network with an explicit reject option. Train on cases where the old compositor **already filled** the wrong pixel, including thin railings and moving silhouettes. Once a source is accepted for the evidence view, completion must preserve it exactly. Rejected samples remain inspectable as source evidence. A more aggressive illustrative renderer must carry an alteration mask.

Keep people and vehicles in a time-indexed moving layer. Associate each track once, compensate camera motion, depth-test it against the static scene, stop reusing its texture when occluded and expose uncertainty rather than freezing an old silhouette into a wall.

### 3. Train on sequences with measurable outcomes

**Proposed pilot.** Freeze the existing depth and detection backbones. Cache compact features once per accepted source. Train a lightweight recurrent convolutional decoder on consecutive clips of 8–16 frames, starting at 256 × 144 or the equivalent portrait aspect. Use a small hidden map at one-eighth resolution and batch sizes that fit measured memory. Sample both slow and fast turns. Treat these sizes as starting choices.

| Input or loss | Implementation and reason |
| --- | --- |
| Geometry and memory | Warp the previous latent state into the new camera with the two poses and depth. Warp moving regions by their own tracked motion. Invalidate history on depth disagreement, occlusion, excessive uncertainty, cuts and resets. |
| Per-frame input | Supply projected colors and features, inverse depth, visibility, source age, camera transform, track masks, warped state and a validity mask. Predict source weights, rejection probability, small alignment corrections and a separate residual for unsupported regions. |
| Supervision | Use held-out same-camera RGB for small changes. Use synchronized independent views for real offsets if available and the existing simulated rear and overhead cameras for controlled depth and pose studies. Label synthetic inputs and targets. A single walk supplies no independent truth for a camera that floated above it. |
| Losses | Compute robust color and edge errors on visible targets, depth consistency where measured, confidence calibration, masked completion error, and temporal error after motion compensation on mutually visible pixels. Penalize a second occurrence of the same moving instance. Measure each term separately before tuning weights. |
| Rollout | Feed the model its own previous state over progressively longer clips. Evaluate hidden runs of consecutive frames. Reset at discontinuities. A generated pixel never becomes a new observation or a source of metric depth. |

Split by visit and location before preparing examples. Keep overlapping clips and alternate encodes of the same walk together. Freeze a new test set before tuning, since the December clips have now informed several designs. For a causal score, estimate motion and depth from the available prefix or explicitly publish a separate known-pose score. A hidden target may supervise training or evaluation, never serve as a candidate or an inference-time mask.

### 4. Give prediction its own test

The recorded view is `image = render(state_t, camera_t)`. A simulator additionally needs `state_next = transition(state_t, action_t, elapsed_time, uncertainty)`. Moving the display camera changes only the first equation. The second can change the positions and interactions in the scene.

Begin with a static map, ego trajectory and probabilistic actor states. Forecast at 0.5, 1 and 2.5 s from an identical prefix. Compare to persistence, constant velocity and damped velocity in stabilized coordinates. Measure displacement, missed actors, calibration and rollout drift. Change the observer camera while holding the action fixed, then change the action while holding the camera fixed. Only the second intervention may change physical state. Recorded clips provide only the realized outcome. Evaluate alternate actions in controlled simulations and label them as hypothetical.

### 5. Schedule for one GPU

1. Ingest and track each accepted frame once. Bound queued bytes and avoid stacking full generators beside perception until peak VRAM is profiled.
2. Render from the latest complete state. Reproject for display refresh. Make late optional work disposable by session, generation, sequence, view and calibration revision.
3. Run small completion batches only on unsupported areas. Leave them unknown when the deadline expires. Keep heavier generation offline until it wins on both fidelity and time.
4. Report input rate, accepted world updates, distinct generated frames, redraws, startup time, p50/p95 displayed age, input-to-first-visible-change, peak VRAM, missed deadlines and recovery time independently. Pause and hidden views must settle to zero draws.

A proposed first budget is p95 displayed age under 1 second in Buffered on the named street and walk clips, with a 2 second recovery limit. Verify on the same RTX 5070, viewport and source hashes, using identical warmup and sample selection before and after a change. This is a target. There is no new measured end-to-end performance claim here.

## First implementation task for Gemini Neon

The following is a ready-to-use engineering brief. It needs code and aggregate results only. Keep raw personal video local.

> Work on DAYCUBE's `world-model` branch. Read `AGENTS.md`, `docs/engineering.md`, `docs/world-model-audit.md` and `eval/results/world-error-2026-12-15.json`. Implement one offline target-camera visibility benchmark before changing the renderer or training another model.
>
> Start with `eval/benchmark_cycle_c_live.mjs`, `apps/live-preview/scene.js`, `apps/live-preview/world-history.js` and `eval/pilot_source_selector.py`. For the same accepted frames compare the actual source pose, 0.25 m and 0.5 m rises, 2 m behind, and the existing street preset at zero orbit. Record full intrinsics, effective transforms, static support, unknown area, moving-edge error where labels exist, and incremental support per history slot. Compare 1, 3, 5 and 8 slots on identical data. Separate the real same-camera tests from independent simulated cameras. Unsupported ground truth must be marked unavailable.
>
> Add fixtures for a textured plane, an occluder revealing a hidden surface, a thin railing, a moving person, a cut and a lost packet. Verify that a perfect plane projects correctly, the unseen side stays unknown, and a camera change does not move a tracked person. Check the existing Buffered → Live transition and idle rendering. Keep the viewer design and evidence intact.
>
> Write a short report with hashes and per-visit paired results. Recommend a source policy only if it beats the strongest deterministic baseline at the same coverage and viewport, without worsening moving edges or presentation timing. Propose a 10% MAE reduction as a screening threshold, then show uncertainty across visits. If that fails, identify whether the limiting error comes from poses, depth, visibility or coverage. Do not promote the current learned pilots by default.

**Decision after that experiment.** If most error survives perfect hole filling at the requested pose, prioritize alignment and source acceptance. If independent targets show mostly unseen regions, spend the next experiment on viewpoint selection, additional observations and temporal synthesis. If the goal is interactive futures, evaluate the transition model independently of visual polish.
