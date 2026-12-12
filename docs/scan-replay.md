# 3D replay for a recorded walk

The goal is a sharp view that can move away from the recording while keeping people at the
right time. [Tesla's V15 demonstration](https://www.youtube.com/watch?v=eNBqkc7V1nU) describes
a virtual camera above a vehicle. A single phone records much less of the surroundings. This
experiment lets the scene determine how far the virtual camera rises.

## What was trained

The November 27 **Video scan** opens a scene from the main viewer. Its capture has 58 posed
720 × 960 images over 23.5 seconds, with gaps up to 1.1 seconds. DA3-BASE and DA3METRIC-LARGE
estimated the depth. Brush 0.3.0 fit one static set of 2,164,341 Gaussians to images of a
crowd in motion. That forces conflicting observations of people into the same scene.

The saved Brush log reports 55 training views and 3 evaluation views. At step 3,000 it measured
13.97 dB PSNR and 0.613 SSIM. At step 30,000 those were 12.91 dB and 0.585. Extra steps
didn't help this split. The old scene metadata estimated two evaluation views by integer division.
Future runs read the count from the log and leave it unknown if Brush omits it.

[Live World](live-preview.md) runs separately. Its depth fine-tune estimates distances. Its
tracking and map code updates geometry over time. The VACE adapter trained on 80 masked stills
and the diffusion worker requests one frame. That objective tests image completion. Predicting
where people move, what becomes visible after a turn and what persists across time requires
different training signals. This experiment leaves both models and Live World unchanged.

## Use it

Use the repo's development environment with Pillow, FFmpeg and ffprobe. The moment needs
`video.mp4`, matching `capture/odometry.csv` rows, 16-bit axial depth PNGs in millimetres and
confidence maps (0–2) indexed by source frame. From the repository root run

```powershell
uv run daycube replay --date 2026-11-27 --moment mo_scan_20261128_033438
```

Open the updated API and viewer, choose the November 27 scan and play it. **Raised** follows
the walk with a variable rise. **Eye level** removes the rise. Drag to inspect the geometry.
**Splat** returns to the old rendering. **Video and scenes** includes the source video.
Only explicitly prepared moments default to replay. No model training or cloud service is involved.

The builder samples at most 80 poses by index (`--frames` accepts 2–80). It preserves seconds
from the first pose, frame IDs and calibration. The [manifest](../packages/schemas/scan_replay.schema.json)
references a content-addressed folder containing the photos and packed depth, confidence and support.
Rerun the command after replacing inputs. A successful build atomically switches the manifest.
A failed build leaves the previous revision in place. Old revisions can be removed when no
viewer is using them. Original recordings, timestamps, scene metadata and splats remain unchanged.

## How it works

1. Reproject each depth sample into up to two neighbours on either side within two seconds.
   Matching depth and colour add a vote. A nearer occluder abstains. A farther surface
   contradicts the proposed depth. A positive balance with nonzero confidence marks support.
2. Project the two frames bracketing playback into a common virtual camera. Blend supported
   colours where they agree. At disagreements favour the nearer time. Older or later frames
   can fill gaps with supported samples. Between close timestamps the other bracketing frame
   can also fill a hole with medium or high confidence. Gaps over two seconds hold the
   nearest pose. Uncovered pixels stay transparent. Wrong depths can still stretch an edge.
3. Estimate how far adjacent depths would separate when viewed from above. Limit rise using
   those jumps, foreground distance and agreement. Smooth the limit in both time directions.
   This is offline replay and uses future frames. On this walk 41% of depth samples had support.
   Median rise was just 1.4 cm and the maximum was 24 cm. At a forced 50 cm rise the railings
   tear and the people near the nine-second turn stretch substantially.
4. Keep one shared grid, two render targets and at most ten photos. Seeking evicts and cancels
   old requests. Closing or changing scenes releases resources. Drawing stops when hidden
   or idle. A broken replay leaves the recording available.

Related work includes [FWD](https://arxiv.org/abs/2206.08355) on depth-based view synthesis
and [DynIBaR](https://arxiv.org/abs/2211.11082) on dynamic scenes from video. The specific
hypothesis here is that selecting a well-supported camera path can save more detail on sparse
phone footage than spending the same effort on generating missing pixels.

## Reproduce the measurements

With local Playwright Chromium installed, run these separately from correctness tests.
Outputs include private imagery and belong in the ignored exports folder.

```powershell
$scan = "vault/2026-11-27/moments/mo_scan_20261128_033438"
uv run python eval/benchmark_scan_replay.py $scan exports/scan-replay/validation
node eval/compare_scan_replay.mjs $scan exports/scan-replay
node eval/compare_scan_replay.mjs $scan exports/scan-replay/fixed-rise 10 0.50
```

The two videos match camera matrices and pixel dimensions for the saved splat and the full
replay at 24 output frames per second. The second overrides the rise for the first ten seconds.
Both are offline renders. Neither measures interactive frame rate.

For the metric test, remove indices 1, 6, …, 56 before generating the grid and support votes.
Render the 12 missing camera poses from the remaining 46 images. Compare against their held
JPEGs at 432 × 576 using the entire frame, with missing pixels scored as black. Medians on
Windows, Chromium 156 and an RTX 5070 were identical across two runs.

| Method | Pixels covered | Mean absolute RGB error on 0–255 | PSNR |
| --- | ---: | ---: | ---: |
| Copy the closest photo in time | 100% | 40.37 | 12.63 dB |
| Reproject the closest photo | 73.40% | 43.80 | 11.49 dB |
| Multi-view replay | 89.27% | 32.54 | 13.27 dB |

Replay beats copying on PSNR in 7 of 12 views. Moving each query straight up by 50 cm while
keeping its orientation and intrinsics reduces median coverage to 75.10%. No reference images
exist at that height. Coverage measures drawn pixels, including mistakes. The upstream pose and
depth estimates used the full recording, and the method was developed on this split. This is a
rendering check on one walk. The Brush scores use a different split and cannot be compared directly.

Building all 58 views from existing poses and depth took 0.764, 0.935 and 0.733 seconds in three
local calls to `build_replay` with fresh output directories and warm inputs. All produced revision
`bceb9515e6278593f8433621f64782a7`. The new assets total 5,958,640 bytes before the manifest.
The existing viewer splat is 69,258,912 bytes. These measurements exclude initial depth and pose
estimation, publication and playback. The benchmark records hashes and per-view scores in
`validation/scores.json`.

## Next training experiment

The [world model plan](world-model-plan.md) tests how much waiting for later images helps
and explains how to transfer this approach to Live World.

Use later frames as labels for what an earlier camera could safely reveal. On training visits,
hide a real future view, project only earlier frames and measure each candidate pixel against
the hidden observation. Train a small selector on depth disagreements, motion, elapsed time and
view direction to choose a source or abstain. Reserve whole visits for testing, including turns
and crowds. Score error at equal coverage, uncovered area, motion trails and flicker against
both copying and the projection baseline. Keep any generated completion visibly separate from
recorded evidence. This tests a causal path to Live World without assuming a single camera can
reconstruct everything behind it.
