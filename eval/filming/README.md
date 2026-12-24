# Can a moving camera preserve both sides of a conversation?

Someone wearing a camera can record a friend's reaction. Their own reaction is often missing.
What should a second camera do if the goal is to later see **both** reactions at the same time?

This offline experiment combines DAYCUBE's forward motion filter with TakeOne's simulated optical
poses. It models how an action changes which people the system can observe next. A small learned
model predicts head motion. The visibility model and robot kinematics are geometric.
The experiment uses recorded 3D annotations. All camera views, wearer assignments and actions are
simulated. It does not record or generate video, access the vault, or send motor commands.

## What happened

We developed the test and a recovery rule on two sequences. We then ran the unchanged policies
on two more sequences. One separate sequence supplied the motion training data. Each number
below is the percentage of 100 ms samples where both target heads pass the geometric test,
potentially in different views. Higher is better.

| Camera setup and policy | Development, 44 clips | Held out, 61 clips | All 105 clips |
| --- | ---: | ---: | ---: |
| Fixed external camera, best initial pair framing | 62.15% | 65.05% | 63.84% |
| Same placement, also count the wearable view | 72.96% | 74.57% | 73.89% |
| Fixed external camera placed with the wearable in mind | 80.71% | 77.25% | 78.70% |
| Same start, move using latest observed poses | 81.53% | 78.03% | 79.49% |
| Same start, extrapolate planar velocity | 81.28% | 77.54% | 79.11% |
| Same start, learned 1.5 s motion forecast | 81.83% | 78.31% | 79.79% |
| Learned forecast with one exploratory move per loss | 81.95% | 78.20% | 79.77% |
| Retrospective upper bound at the same start | 84.77% | 81.72% | 83.00% |

On the held-out split the coordinated fixed camera got 33,927 of 43,920 samples. The learned
controller got 34,393 and the latest-pose controller got 34,269. Across the six assignments
summed per clip, learning improved on the latter in 11 clips, lost in 8 and tied in 42.
The learned controller advanced 60 times against 38 for the latest-pose controller. The exploratory
variant advanced 175 times and captured 46 fewer samples than learning alone. Camera travel,
cost and distraction were unpenalized. The sample is too narrow to claim a reliable benefit.

The fixed pair setup gets to choose among 36 starting angles at the first observation. Adding
the wearable view can only improve its score by construction. The size of that increment
depends on the assumptions about lenses, head direction and occlusion. The strongest fixed
setup also considers the wearable when choosing its angle. It provides a control for how much
movement adds after thoughtful placement.

### A failure worth replaying

In development sequence `170228_haggling_b3`, find the trial with `first_frame=5959`,
`univTime_ms=241860.272` and actor IDs `[6,7,8]` in wearer, partner, bystander order.
At 3.0 s the learned controller predicted three usable samples out of fifteen for **each** action.
It stayed. The recorded poses give one usable sample for staying and nine for moving. The partner
then remained unseen through the final five decisions. The controller predicted zero usable samples
for either action at each of those decisions and stayed still.

| Policy | Eight actions, 0 holds and 1 advances | Joint coverage | Partner invisible |
| --- | --- | ---: | ---: |
| Latest observed poses | 00100000 | 10.6 s | 1.1 s |
| Learned forecast | 00000000 | 2.3 s | 9.4 s |
| Learned with a probe | 00010000 | 8.8 s | 2.9 s |

These durations sum valid ticks across the clip. They can contain gaps. A one-off recovery is
possible, but the probe rule hurt on both fresh sequences. A useful next experiment would
predict the chance of seeing a lost person again under each action, measure calibration on
unseen sessions, and compare at equal movement budgets. The product test needs synchronized
footage from consenting participants who mark the moments they actually want to replay.
Measure uninterrupted coverage around those moments and their blind preference over a fixed rig.

## Protocol

- **Data.** [CMU Panoptic Studio](http://domedb.perception.cs.cmu.edu/) provides the
  [haggling sequences](http://domedb.perception.cs.cmu.edu/develop/haggling.html).
  Use the COCO19 body archives for noncommercial research. Keep the archives and derived
  per-trial data local. CMU requires permission for redistribution. No RGB files are needed.
- **Sampling.** Use the latest available pose by source `univTime` in milliseconds at 10 Hz.
  Honor each record's `fpsType` (25 or 30000/1001 Hz). Break runs on gaps, clock or cast changes,
  invalid head landmarks or confidence below 0.1. Convert centimetres to metres in TakeOne's
  Z-up frame. Each 12 s window has one starting observation and 120 scored ticks. Adjacent
  windows can share a boundary measurement. Each window yields six ordered wearer/partner
  assignments, with a third person able to occlude them. These are correlated replays.
  The 75,600 samples across 630 assignments do not represent independent events.
- **Observation.** A camera must fit the full 11.5 cm radius head sphere inside a 16:9 frustum.
  The horizontal direction from ear midpoint to nose must be within 70 degrees of facing
  the camera. The ray to the head centre must clear the other heads. The wearable is a
  hypothetical level camera with 90 degree horizontal field of view. The external camera
  must see A. Either camera can see B in dual-view conditions. Head visibility does not
  measure eye contact, expression, hand occlusion, dialogue, image quality or emotional value.
- **State.** All controllers start with exact head poses and stable identities. In `partial`,
  A's own pose stays available. Only visible B and C poses enter the filter thereafter.
  Unseen positions and headings hold their last observed values. DAYCUBE's Kalman velocity
  filter skips measurements while a person is hidden. Each controller gets the observations
  produced by its own path. Real pose estimation, tracking errors and drift remain untested.
- **Dynamics.** A direct ridge regression with unit L2 penalty uses velocities, group-relative
  position and 0.2, 0.5 and 1.0 s histories in each person's local frame. It learns 15 future
  head displacements and heading changes from 12,402 overlapping person histories in 39 clips.
  People follow the recorded sequence regardless of camera actions. The camera action changes
  the observation, and its result changes the controller's next input.
- **Actions.** TakeOne's offline `compile_orbit` supplies the simulated horizon-adjusted
  `camera_view` optical transforms. Nominal settings are 2.8 m radius, 1.50 m height,
  35 mm equivalent lens and 0.10 rad per 1.5 s smooth forward arc. Test a hold or one arc
  per decision and pick the one with more predicted joint coverage. Ties hold. When B is
  missing and both scores are zero, the probe variant allows one extra advance until B
  reappears. The retrospective bound uses dynamic programming with future poses over the
  same eight binary decisions. No setup travel, obstacles, motor dynamics or hardware readiness
  are evaluated.
- **Output keys.** The three full-observation diagnostics are `external` (pair framing),
  `combined` (same start plus wearable) and `coordinated` (wearable-aware placement).
  Their moving policies receive exact poses at every tick. The table uses their `tripod`
  baselines and the `coordinated` bound. Its moving policies come from `partial` only.
  Pool `counts` across each split and divide by summed `ticks`. The JSON retains archive
  and model hashes, simulation settings, timing, actor IDs, action traces and hidden ticks.

## Reproduction

Run from the DAYCUBE root. Use a TakeOne environment with its package installed and a local
checkout containing the same rig assets. This run used DAYCUBE base `afb3d9d`, TakeOne
`dffc505`, Python 3.13.7, NumPy 2.3.5, SciPy 1.17.0 and MuJoCo 3.13.0.
The TakeOne preview model SHA-256 was `535819f55613376d2f14c814ab122bef2dda8d2eea885380255f93d2e36078db`.

Save each sequence's `hdPose3d_stage1_coco19.tar` under the sequence name plus `.tar`
in the ignored local folder `exports/takeone-study`. The official
[toolbox](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox) documents the source.

| Sequence | Split | Clips | Archive SHA-256 |
| --- | --- | ---: | --- |
| 170228_haggling_a1 | Train | 39 | `e070e7424f94cced4decbe8b309be14ccb89830047886fc15c697332432a7ebf` |
| 170228_haggling_b3 | Development | 24 | `a03ef4751e65e00f1c68a483a99eacb666f3f0681208459d2954770a51411fde` |
| 170224_haggling_a3 | Development | 20 | `d7d9b6f972c3574d23f2741affb2939fb16b66921cc9dccd24206d389c3d3d23` |
| 170404_haggling_b1 | Held out | 34 | `20fa04b2e281ba0ef929e03406e7606ca87449ec8bd175ecf1e598e16f1e7bfa` |
| 170221_haggling_b1 | Held out | 27 | `4ecb547da6b1fe7eb1fd918bc7fa5b92aa960782ba5ce06acc6b181bd5b02ef1` |

Fast synthetic correctness checks run independently of the dataset and simulator.

```powershell
uv run --no-sync ruff format --check eval/filming
uv run --no-sync ruff check eval/filming
uv run --no-sync python -m pytest eval/filming services/ingest/tests/test_follow.py
```

Run the offline experiment separately.

```powershell
$python = "$env:TAKEONE\.venv\Scripts\python.exe"  # the TakeOne checkout's environment
$dir = 'exports/takeone-study'
foreach ($name in '170228_haggling_b3','170224_haggling_a3','170404_haggling_b1','170221_haggling_b1') {
    & $python -B eval/filming/two_shot.py --train "$dir/170228_haggling_a1.tar" "$dir/$name.tar" > "$dir/$name-results.json"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $name" }
    $report = Get-Content -LiteralPath "$dir/$name-results.json" -Raw | ConvertFrom-Json
    $report.source
    $report.ticks
    $report.counts | ConvertTo-Json
}
```
