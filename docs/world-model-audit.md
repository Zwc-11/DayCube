# Why the world breaks when the camera moves

**DAYCUBE · 15 December 2026 · branch `world-model`**

Review of [the seven cycles and fixes through 0625738](https://github.com/Zwc-11/DayCube/compare/443fdad...0625738) and a new offline test. Read the [proposed architecture and Gemini Neon handoff](gemini-neon-world-architecture.md) next.

**Two different failures look like bad rendering.** Near the original camera, a real photo can land in the wrong place. Far behind or above the camera, there may be no photo of that surface at all. They need different fixes. A third problem, predicting what happens next, requires a different training target.

## First identify which image you are looking at

| What you open | How it makes pixels | What it can learn or recover |
| --- | --- | --- |
| Place → 3D scan, the attached screenshot | [ScanStage.bestScene](../apps/viewer/src/components/diorama/ScanStage.tsx) selects a trained Gaussian splat when the file is present, ahead of the mesh and initial splat. | One static scene optimized to reproduce a set of camera views. The displayed score does not decide which asset wins. |
| Follow the walk | The branch's recorded scan replay (`replay.ts`, `replayPolicy.ts` at `c7ac624`) reprojects source images with estimated geometry. Main's [Live view](scan-replay.md) has since taken its place. | Playback along or near the path, with past-only, bounded lookahead or offline support. A future **recording** in the buffer supplies evidence. |
| Live world → Chase | [World engine](../services/recon/world_engine.py) → [rolling map](../services/recon/rolling_world.py) → [photographic meshes, points and graphics](../apps/live-preview/world.js) → [camera](../apps/live-preview/scene.js). | A continuously updated reconstruction. Detected movers get tracks and rendered proxies. Motion extrapolation animates the display between observations. |
| Diffuse view and generated road | [VACE](../services/recon/world_diffusion.py) requests `num_frames=1` for both view and bird's-eye generation. | Optional still completion conditioned on a render. It does not produce the next video segment from actions. |

The November 27 scan metadata records 58 model-depth images, 30,000 Brush steps, 2,164,341 Gaussians and 12.905 dB PSNR. Its training summary reports two held-out frames. At a pedestrian crossing, the same ray can see a coat at one time and the wall later. One static fit must explain both. Camera or depth misregistration can also spread an edge across several positions. The screenshot alone cannot apportion the damage between motion, poses and depth. Increasing the Gaussian count cannot supply a missing viewpoint or a time variable.

**Consequence for testing.** The latest street mesh filter permits depths out to 145 m when classified as street. This changes which estimates survive. It says nothing about their metric accuracy. It also leaves the older saved splat untouched. Use Follow the walk to inspect the recording and Live World to inspect this branch's streaming changes.

## A new test that separates the two failures

Imagine a perfect painter. It sees the withheld photograph and restores **every missing pixel exactly**. It must leave every projected pixel untouched. How much error remains?

I ran [the CPU audit](../eval/audit_world_error.py) on the six cached Cycle D conditions. The [full results with input hashes](../eval/results/world-error-2026-12-15.json) include both past-only and buffered scores. These are the buffered scores with up to 500 ms of extra evidence.

| Hidden target | Frames | Covered | MAE on covered pixels | Whole image with simple fill | Whole image with perfect fill | Error left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real concourse, same camera | 42 | 94.59% | 24.57 | 25.08 | 23.24 | **92.66%** |
| Real mixed vlog, same camera | 87 | 97.69% | 23.59 | 23.93 | 23.05 | **96.30%** |
| Simulated rear camera, true depth | 38 | 40.24% | 10.61 | 24.36 | 4.27 | 17.53% |
| Simulated rear camera, DAV2 | 38 | 42.62% | 13.26 | 25.00 | 5.65 | 22.60% |
| Simulated overhead camera, true depth | 38 | 25.53% | 6.10 | 23.55 | 1.56 | 6.61% |
| Simulated overhead camera, DAV2 | 38 | 25.61% | 9.11 | 24.36 | 2.33 | 9.58% |

MAE is mean absolute RGB error in 0–255 units. Lower is better. “Covered” means a candidate projected there. It can be wrong. The simple fill propagates nearby colors using [normalized multiscale filtering](../services/recon/selective_completion.py). For each visit, sum the absolute errors over all channels and frames separately on covered pixels and holes. The fraction left is the covered sum divided by the combined sum. The perfect-fill score divides the covered sum by **all** channel samples. It is an optimistic bound for a fixed mask. A 92.66% error share does not mean 92.66% of pixels are wrong.

- **On the concourse**, 94.59% × 24.57 ≈ 23.24. Even a perfect painter buys only 1.84 MAE points from 25.08. Work on visibility, calibration, which source to trust and handling people before freezing projected colors. Geometry already helps. The nearest unwarped copy on those exact covered pixels scored 42.54.
- **In the simulated rear view**, true depth still leaves 59.76% unsupported by these candidates. In the overhead view that rises to 74.47%. Test more informative history, a closer camera, additional real views, or explicitly synthetic completion. More accurate depth alone cannot reveal the back of an occluder. Some gaps also come from the candidate limit, invalid depth, filtering and rasterization.
- **Coverage can rise while quality falls.** Switching the simulated rear camera from true depth to DAV2 raised coverage by 2.38 points and made covered MAE worse by 2.65. A wrong projection still fills a pixel.

The [builder](../eval/pilot_source_selector.py) excludes target RGB as a candidate. Real queries use known or estimated target poses, including offline scan geometry for the concourse. The synthetic tests have independent cameras, shared source scenes, known poses and a DAV2 scale fit using early truth depth. Those four rows reuse the same simulated walk. The pilot projects a limited set of views at reduced resolution. These numbers do not measure the full browser renderer, new post-fix latency, long-term forecasting or real raised-camera accuracy.

## What the training actually achieved

The following are saved December 12 pilot measurements on the local RTX 5070. They predate the latest street filter and this review. The raw reports and videos stay local. Only the new audit aggregates above are checked in.

| Component and training signal | What the evidence says | Decision |
| --- | --- | --- |
| [Depth adapter](../services/recon/world_engine.py) on Depth Anything V2 Metric Outdoor Large | In the saved depth report, calibrated median relative error improved from 9.39% to 2.55% on the trail and 5.44% to 3.65% in the synthetic town. | Keep it as a depth prior. Check per-region errors and temporal consistency in indoor and crowded clips separately. |
| [Source selector](../eval/pilot_source_selector.py), 82,020 parameters, four training visits | At matched fill coverage, the two real test visits averaged **5.06% worse** MAE than deterministic fill. Moving-edge MAE rose from 35.30 to 36.39. At guarded coverage the mean improved 12.31%, with an interval spanning zero. | Keep deterministic selection as the control. A selector restricted to holes cannot correct already accepted bad projections. |
| [Tiled completion](../eval/pilot_cycle_e_completion.py), 690,676 parameters on the same four visits | On the two real past-only masks the mean change was **4.71% worse** than simple fill. The 5.057 ms p95 measures a batch of eight 96-pixel tiles only. | During training the previous image is simulated by shifting a first prediction of the same sample. Evaluation passes the previous RGB at identical screen coordinates with an all-valid mask when available. Turning the camera moves a railing across pixels. Train on actual adjacent poses and occlusion masks. |
| [Wan VACE adapter](../eval/finetune_vace_lora.py), 80 masked training samples and 26 validation samples | On three selected real past-only examples, mean hole MAE was 92.29 vs 36.78 for simple fill. Mean VACE inference across three real and two synthetic examples was 1,702 ms. | Read this as a warning about this setup. Check masks, reference conditioning and preprocessing before using any output as a training label. |
| [Actor forecaster](../eval/pilot_cycle_e_forecast.py), track trajectories | Synthetic tests passed. With real tracker-derived image positions, training on street and testing on vlog gave 103.40 px mean displacement error vs 38.78 for holding still. Reversing them gave 27.42 vs 11.30. | Learn motion after removing camera motion. Track-derived targets have errors too. Keep the predictor experimental. |

The selector, tiled network and learned forecaster are called by pilots. The ordinary Live World path does not load those checkpoints. The active learned perception, optional VACE, procedural vehicle models, map and kinematic extrapolation together can look very different from a video generator. A high browser draw rate can redraw nearly identical evidence many times.

## Two issues corrected in the branch

[The presentation fix](https://github.com/Zwc-11/DayCube/commit/26af046) preserves the viewer framing and separates the transport sequence from the rendered sequence.

1. **Buffered time.** Previously [the old caller](https://github.com/Zwc-11/DayCube/blob/0625738/apps/live-preview/preview.js#L1011-L1040) could render image and metadata 12 with the newly arrived map delta 15. The delta contains incremental upserts, evictions, moving points and road cells. Repeating an old reset could also clear the map again. Now every packet keeps its own delta, skipped predecessors are applied once in order through the chosen primary, and a missing chain triggers resync. Switching back to Live drains pending changes. The HUD, view completion reference and source stamp follow the displayed primary. Later selected meshes supply bounded static fill. The generated road overlay follows the newest map, so it is available only in Live. Display interpolation between updates still exists.
2. **Camera reporting.** The street preset offsets the camera 16.8 m back from a pivot 5.6 m ahead. At zero orbit and default zoom, the camera is **11.2 m behind the rendered ego**. Its height is ground + 1.05 + 5.2 m. The rise relative to the source depends on source height. New trace fields report signed ego-relative back, right and rise after orbit and clamps. Fixed mode reports an unmeasured support score as null. The adaptive heuristic still uses source mesh validity, pose quality and triangle stretch. It has no target-camera visibility test yet.

A local Chromium smoke test used the example street video, constant synthetic 20 m depth, no detections and software WebGL. Across Buffered → Live → Buffered → Live, displayed mesh and primary sequences agreed, Live caught up, and the camera reported 11.2 m back and 4.7 m rise for that fixture. The previous Cycle C street trace with learned perception averaged 7.09 and 6.93 accepted updates per second across two runs with 189 warm samples each. Their p95 source ages at apply were 162.7 and 156.2 ms. A separate buffered run had 629.3 ms p95 displayed age at apply. Those archived numbers concern timing only. A fresh trained GPU comparison remains open.

## Reproduce or review

From the repository root on Windows, with the recon environment installed and the Cycle D input cache available, run the following commands.

```powershell
services/recon/.venv/Scripts/python.exe eval/audit_world_error.py
services/recon/.venv/Scripts/python.exe -m pytest eval/test_audit_world_error.py
npm run test:viewer:unit
```

The audit reads `.cache/selector-pilot/v1/manifest.json` and the six listed tensor files. It needs no checkpoint or GPU. Missing cache files fail explicitly. [Cycle D preparation](../eval/pilot_source_selector.py) requires the original local recordings, model assets and simulation archives. The small tests work without those inputs. The saved reports are under `exports/world-plan/cycle-*.json` and `exports/street-view/finetune-*-report.json`. Keep clips, caches and per-person data out of Git.

### Verification on this branch

- The viewer unit suite passed 31 tests. The focused recon suite passed 39, the audit passed 3 and scan replay passed 4. Ruff passed for the added Python files.
- The filming pilot depended on a missing `ingest.videoscan.follow` module. [The NumPy tracker and tests](https://github.com/Zwc-11/DayCube/commit/f509b1a) were restored from `afb3d9d`. The filming and tracker run passed 30 tests with one skip.
- The full `npm run check` stopped at the ingest suite with 497 passes, 14 skips and 10 failures. I reproduced all 10 on an isolated archive of `0625738`. They involve the daily review fixture reading the actual project repository, Windows timestamp conversion in simulated input tests, and Git initialization in temporary test repositories. Those fixtures remain unchanged.

The [next experiment](gemini-neon-world-architecture.md#first-implementation-task-for-gemini-neon) measures whether the requested camera actually has support before evaluating short sequences.
