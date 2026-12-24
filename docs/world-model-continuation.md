# DAYCUBE Live World — where to resume

**24 December 2026.** The world branch is merged into the trunk. The scan replay it describes (parts A to C name `splat/replay.py` and `replay.ts` "on the world branch") was replaced by the [replay of a scan's track](scan-replay.md); the older one is in the history at `c7ac624`. The live world runs on the Small depth model by default ([models and licences](live-preview.md#models-and-licences)).

**15 December 2026 update.** Start with the [branch audit and measured failure modes](world-model-audit.md) and the [architecture and Gemini Neon handoff](gemini-neon-world-architecture.md). The branch references and milestones below describe the earlier December 12 starting point.

**First priority · finish the single-camera world view on the RTX 5070.** A person should be able to replay a walk from a camera just behind and above them. When the camera turns, a railing should remain attached to the street and a pedestrian should appear once, where they were at the displayed time. When there is no reliable view of a surface, the viewer should be able to show that gap. TakeOne, virtual camera crews and director preferences come later.

This is a continuation of DAYCUBE's December 12 work. “FSD V15” refers to the visual goal and the name in the project's commit history. The milestones below apply to DAYCUBE. They make no claim about Tesla's implementation or performance.

## Find the existing work

At review time the PC's checkout was on `main` at `afb3d9d`. The world project is on `capture-browser-gaze` at `443fdad`, also present at the local tracking ref `origin/capture-browser-gaze`. The absence of its files on `main` is a branch difference.

| Revision | What to reuse |
| --- | --- |
| `8061d70` | Live World engine, visual odometry, rolling surfaces and bird's-eye grid, actor tracking, camera and actor rollouts, Three.js preview, depth and VACE adapters, training and profiling scripts |
| `443fdad` | All of the above plus calibrated scan replay, renderer integration, evaluation tools and the original 502-line [world model engineering plan](../exports/world-plan/world-model-plan.md) |
| `afb3d9d` on `main` | The newer [video scan preview](live.md), [video world](world.md), [scan and splat pipeline](splat.md) and [Imagined layer](imagined.md). Preserve these paths when integrating the other branch. |

Local reading copies are in [exports/world-plan](../exports/world-plan/). Start with [the plan](../exports/world-plan/world-model-plan.md), then [Live World](../exports/world-plan/live-preview.md) and [scan replay](../exports/world-plan/scan-replay.md). The copies and reports live outside Git. The canonical Markdown files and executable code are together at `443fdad`. To read that exact revision from either checkout, these commands only display existing content.

```powershell
git show 443fdad:docs/world-model-plan.md
git show 443fdad:docs/live-preview.md
git show 443fdad:docs/scan-replay.md
git show 443fdad:services/recon/world_engine.py
git show 443fdad:apps/viewer/src/lib/replay.ts
```

**Development base.** Start the next implementation from the existing world branch in an isolated checkout. Keep the current `main` working directory, local research files and caches intact. Both lines descend from `8ccefdf`. At the reviewed revisions `main` had 61 unique commits and the world branch had two. They touched 34 paths in common, including the viewer, API, CLI, generated contracts, splat code and dependencies. Some of those changes may merge cleanly.

For the first change, stay inside the existing preview path. When integrating into `main`, carry over the standalone engine and renderer first. Adapt the replay API to the current route modules instead of replacing them with the older `api.py`. Merge source JSON Schemas, regenerate both bindings, and wire replay into the current viewer without replacing its existing scenes or changing its design. Keep the newer ingest and storage behavior on `main`. Review lockfile changes against each environment separately.

**Do not retrain just because the checkout changed.** The reviewed workspace contains `.cache/finetuned/dav2-metric-lora.pt` and `.cache/finetuned/vace-street-lora.pt`. File presence was checked. Weight loading and compatibility were not exercised. A separate checkout will resolve repository-relative model and report paths against its own root. The existing launcher code supports `--depth-adapter`, `--vace-lora` and `--vace-model`. Record the resolved files and hashes. Explicitly report an unavailable adapter or a base-model fallback. Start with `--no-diffusion` for the original live baseline. Do not move the personal vault or assume the other checkout shares an editable Python installation.

When implementation starts, the following launch example belongs in a checkout containing `443fdad` and its installed viewer dependencies. The launcher only discovers the sample automatically when invoked without options. Reuse the original recording and depth adapter by passing both paths explicitly.

```powershell
.\live-preview.cmd --no-diffusion --sample "exports\street-view\front-camera.mp4" --depth-model large --depth-adapter ".cache\finetuned\dav2-metric-lora.pt"
```

## What already works in the saved study

These are previous measurements read from local files. No new training, benchmarks or tests were run for this review.

| Question | Saved evidence | Consequence |
| --- | --- | --- |
| Can the live branch update a moving street scene? | The [two browser plays](../exports/world-plan/frame-age.json) applied 7.13 and 7.07 world updates/s after warm-up. The p95 source ages at application were 151.0 and 150.6 ms. The first callback took 2,351 ms to apply on the first play. | Keep this as the immediate path. Measure startup separately. These ages exclude physical capture and display scanout. They are not generated video frame rates. |
| What is expensive? | [Run 2](../exports/world-plan/stages.json) recorded medians of 26.2 ms for depth, 30.9 ms for detection and 25.9 ms for odometry. [Run 1](../exports/world-plan/stages-first.json) included a long stall following a cut. | Profile the first two frames after cuts before changing models. Keep the same inputs and preserve the existing outputs for scheduling changes. |
| Does waiting help? | On 11 query views of one walk, [the saved offline comparison](../exports/world-plan/lookahead.json) shows 82.94% median coverage using the prior images, 87.38% with ordinary 500 ms lookahead and 92.18% when filling only uncovered pixels. | Preserve the past projection and fill gaps selectively. Full-clip pose and depth were available upstream. This does not establish causal quality, motion accuracy, elevated-view accuracy or live latency. |
| Can diffusion already give us a continuous moving view? | The [saved VACE report](../exports/street-view/v4-diffusion-report.json) gives 3,304.5 ms for one daytime chase completion with 90.9% marked for generation. Both inference sites in `world_diffusion.py` use `num_frames=1`. | Retain the weights for optional offline work. Depend on measured geometry for the live view. |
| Can the current model predict future movement? | `actor_tracker.py::predict_actor_rollout` extrapolates filtered velocities with damping through 2.5 s. The browser can display a rollout. | Keep this as a baseline. Learned future prediction requires a separate held-out evaluation. |

For a visual check of the existing renderer, the [saved comparison](../exports/scan-replay/comparison.mp4) and [forced 50 cm rise](../exports/scan-replay/fixed-rise/comparison.mp4) are offline exports. The second makes stretched edges easier to see. A smoother result obtained by lowering the camera needs to report the actual height.

## A. Make one accepted update belong to one source frame

This is the first unfinished change in the original plan. The browser already limits concurrent input and checks its local generation. Keep both. The saved timing script checked sequence equality during the recorded plays. The product path still has a gap in how it binds the two responses.

| Source at `443fdad` | Current behavior | Change |
| --- | --- | --- |
| `services/recon/world_engine.py` | `process_frame` updates a rolling map, increments `_seq` and stores a latest mesh. Reset and cut paths can start numbering at zero again. | Assign a server-owned generation to each new map. Identify every accepted update by session, generation and sequence. Carry the original input ID and media time separately. |
| `services/recon/live_preview.py` | `POST /world/frame` returns metadata and a delta. `GET /world/live-mesh` reads whichever mesh is latest. The engine is shared by requests. | Bind the mesh to the same result. Keep one active owner for the first version and explicitly reject a competing writer. A second tab must not reset or advance another source. |
| `apps/live-preview/preview.js` | The client applies the world delta, then fetches the mesh. The call to `scene.updateLiveMesh` uses the saved color but does not compare that mesh's sequence to the world response. | Validate all identities and payload bounds before publishing. Keep exactly the matching high-resolution color alive until publication or cancellation. |
| `apps/live-preview/scene.js` | `captureObservedPair` awaits PNG encoding between its scene and mask renders. `runDiffuseView` in `preview.js` reads a separate reference and later publishes an overlay. | Freeze camera, viewport, time, scene revision, rollout, mask and reference together. Capture both passes before asynchronous encoding. Restore render state in `finally`. Discard obsolete results when the view changes. |

### Smallest implementation that addresses the problem

1. Define the shared fields in `packages/schemas/preview_world.schema.json` and the relevant diffusion contract. Keep source media seconds, monotonic processing durations and displayed target time distinct. Add camera ID, calibration revision, source ID, session, reset generation, sequence, base sequence, and explicit mesh shape, encoding and units. Keep render-only camera and viewport revisions separate from the map sequence.
2. Prefer one versioned frame response containing the existing delta and its matching mesh. The current binary magic is **DCW2** in `rolling_world.py` and `world-protocol.js`, despite an older DCW1 docstring. Keep the inner DCW2 decoder. Specify byte counts, lengths and a distinct outer version. Reject malformed or mismatched packets before mutating scene state. The current live mesh is little-endian unsigned centimetres. Replay packs millimetres. A zero depth denotes unknown.
3. Keep a distinction between an input skipped before processing and a missing incremental update after integration. A skipped input needs no patch. A missing map predecessor requires a snapshot or reset before applying another dependent delta. A delayed reply from an older generation cannot reset the current one.
4. Clock the source callback, accepted input, inference completion, packet receipt, publication and next animation callback. Trace the first update separately, including a rewind or cut. On pause or hide, stop scheduling, invalidate pending overlays and release temporary buffers. Failure must leave an explicit unavailable or recovering state.

**Completion evidence for A.** Reuse the branch's `services/recon/tests/test_live_preview.py`, `scripts/preview-world.test.mjs` and saved browser trace design when implementation begins. Include a stale reply, repeated sequence zero after reset, missing predecessor, two clients, seek and cut. A frame from one source must never texture another source's geometry. The old runs did not demonstrate that such a mismatch happened. The risk comes from the code paths above.

## B. Turn the existing 500 ms study into switchable replay

Work in `services/ingest/ingest/splat/replay.py` and `apps/viewer/src/lib/replay.ts` on the world branch. The offline harness [lookahead.py](../exports/world-plan/lookahead.py) already constructs restricted sets of source frames and compares the two projections. For playback, implement the same policy using a bounded incremental cache to avoid rebuilding whole manifests at each frame.

1. Preserve today's full replay as a reference. At target time **t**, produce a past view using available evidence through **t** and another candidate using evidence through **t + 500 ms**. Use the exact same target pose, lens, viewport and actor time in both. The immediate path never reads later frames.
2. Limit **all** dependencies of each pass. The builder's `corroborated` votes use neighboring depth and color, the lift is smoothed backward, and the viewer can bracket t using the next photo. Filtering the final list of textures alone still leaks later observations. Make support votes, pose refinement and camera limits respect the cutoff. Mark reconstructions derived from a full clip as offline even after restricting which photos are displayed.
3. Use the earlier projection whenever it has support. On empty pixels only, consider later static observations with consistent depth and an unobstructed view. Reject moving silhouettes unless they can be put back at t with reliable track support. Leave ambiguous pixels unknown. Keep observed, reprojected, generated and predicted layers independently inspectable.
4. Use the original cases at **8.8, 10.1 and 14.9 seconds** as first review points. At 10.1 s, the study found worse color error in the repaired region than copying the nearest photo. Compare errors on that mask and check moving edges. Keep the old covered pixels identical before lossy encoding. Report the raised-camera result separately.

**Completion evidence for B.** At matched camera poses, compare past-only, ordinary delayed and fill-only rendering. Show the fraction of real holes repaired, the error there, trails around moving people, and the target age actually achieved. Include previously unseen recordings. The offline improvement on one walk justifies a prototype. Release quality remains open.

## C. Apply it to Live World and finish the viewer

Reuse the rolling map in `services/recon/rolling_world.py`. The current `apps/live-preview/world.js` instantiates `createPhotographicFrustumRing(1, horizonHex)` even though its helper defaults to five. Keep the single-slot fallback. Introduce a timestamped static history with motion masks, pose checks, depth contradictions, expiry and byte limits. Compare one, three, five and eight frames. Avoid restoring the old persistent walls by simply increasing the slot count.

Start with the original plan's targets on the same recorded workload. Keep at least 7 accepted updates/s and p95 source age at application at or below 200 ms in Live. Target p95 displayed age at or below 1 s in Buffered, including the 500 ms context. Keep audio and playhead on the displayed time. On a missed deadline, use the best supported result and show the actual delay. Report draw cadence, accepted updates and generated completions separately. Test that a fixed-height request remains fixed and that an adaptive view reports its achieved offset.

## D and E. Learn what to trust, then learn what may happen

The first new training task is the **source selector** in section 5 of the existing plan. Hide a real target frame, exclude it from support and features, cache the remaining candidate projections, and predict which source to use or whether to abstain. Freeze the expensive encoders. Split by visit before extracting examples. Compare against the stronger deterministic control at matched coverage and latency. The original proposal asks for at least 10% lower error on repaired pixels and at most 10 ms additional p95 time, with no increase in motion trails. Treat both as targets.

If trustworthy evidence still leaves large holes, try optional completion on unsupported regions only. Keep VACE output separate from observations. Then evaluate learned motion at 0.5, 1 and 2.5 seconds against persistence and the existing damped rollout. For that experiment, later frames are labels only. A view reconstructed with future evidence can help playback, but cannot serve as a causal forecast.

**When to return to TakeOne.** Finish the immediate and buffered viewer first. Establish which predictions improve on the current motion baseline before depending on them for filming decisions. The [filming guide](takeone-sim2real.md) remains a downstream application. Its camera experiments are not prerequisites for this work.
