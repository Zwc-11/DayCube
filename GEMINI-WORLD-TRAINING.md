# Gemini Neon · Train the next DAYCUBE world model locally

**Start here.** Work on the `world-model` branch. The owner wants a coherent third-person replay and eventually an interactive simulation on one desktop. This task is the first training experiment. Keep raw recordings, caches and checkpoints local.

| Read next | What it gives you |
| --- | --- |
| [Training equations](docs/world-training-math.md) | The proposed source-and-shift model, training labels, loss, architecture, low-rank interaction and a later motion experiment |
| [CPU lab](docs/world-training-cpu-lab.md) | Runnable reference, actual training split, dataset fingerprints, controls and measured limits |
| [System architecture](docs/gemini-neon-world-architecture.md) | Live, Buffered and Simulate modes, visibility benchmark, evidence and latency requirements |
| [Branch audit](docs/world-model-audit.md) | Why static scans, replay, Live World and diffusion look different |

## The assignment

Implement and test an **offline model that predicts the benefit of using another projected photograph and shifting it slightly, together**. A sharp image from another camera position might be valuable only after correcting its offset. Score the change against leaving the image alone. Preserve the option to do nothing.

Train without a paid API, a new foundation model or new hand labels. Use the existing cached source projections and a withheld real frame as a teaching signal. The deployed predictor may see only the candidate maps, their metadata and the existing reconstruction. A generated or corrected pixel must never become a measured observation.

### What is already known

- In the last audit a perfect hole filler would have left 92.66% and 96.30% of the measured buffered RGB error on two real development visits. Most error under that metric is in pixels that already have a color.
- A CPU source-only control fitted on 599,124 sampled pixels improved one visit by 0.32% and regressed on the other by 3.39%. Keep it as a control.
- In a separate answer-key experiment, changing both the source and the alignment per 8 × 8 tile had **12.34% and 24.76% potential** to reduce covered-pixel error relative to the cached composite. These are optimistic bounds for this specific action set and mask.
- With the true main effects supplied, two factors per source and per shift recovered over 92% of the incremental advantage of modeling their interaction. The open question is whether the camera inputs contain enough information to predict those factors.
- This experiment cannot repair an unseen region, predict an unobserved pedestrian or change a saved Gaussian splat. Real rear-camera reconstruction and action-conditioned prediction each need separate evidence.

## Work in this order

### A. Reproduce before training

Read [AGENTS.md](AGENTS.md) and [engineering guidance](docs/engineering.md). Check the working tree and preserve unrelated edits. Run the [PowerShell block in the CPU lab](docs/world-training-cpu-lab.md#reproduce-locally) and compare the five hashes and covered-pixel counts. Record changed inputs as a new experiment. On a fresh machine without the private cache, implement the synthetic fixtures first and report exactly which real-data checks remain unavailable.

Use these existing interfaces.

| File | Role |
| --- | --- |
| [Cycle D preparation](eval/pilot_source_selector.py) | Visit splits, candidate order, camera projection and frame exclusions |
| [Projection and selection](services/recon/source_selector.py) | Candidate tensors, validity, deterministic past and buffered composites |
| [Error audit](eval/audit_world_error.py) | Fixed-denominator error accounting |
| [Historical camera benchmark](eval/benchmark_cycle_c_live.mjs) | Effective camera offset, playback timing and visibility controls |

The v1 cache supports this buffered, known-query-pose pilot. It cannot establish causal Live performance. Do not use its precomputed cross-view features in a past-only evaluation because they can include future sources. The real candidate ordering places closest past first, followed by closest permitted future. Use masks to exclude padding. Do not confuse tensor position with source identity.

### B. Build a teacher that can grade choices

Proposed files are `services/recon/source_alignment.py` for pure tensor operations, `eval/pilot_source_alignment.py` for the experiment, and `services/recon/tests/test_source_alignment.py` for deterministic CPU fixtures. These are files for Gemini to create.

1. Use `cand_rgb`, `cand_valid`, `cand_dyn`, `cand_is_future`, `n_past`, `fill_rgb` and `fill_covered` as the initial model inputs. Read `target_rgb` in a separate label or scoring function. Keep `target_dyn` for evaluation only.
2. For every tile, compute the cost of up to 9 sources × 13 shifts. Use exact fallback, a constant mask, and no wraparound. Skip empty tiles. Stream over shifts and accumulate tile sums. Avoid materializing a full-resolution 117-action RGB tensor.
3. Subtract the source-only and shift-only effects. Train on the difference that is left. The [math guide](docs/world-training-math.md) defines the sign, units, normalization and masks. Save aggregate costs or detached half-precision tile labels in an ignored, byte-bounded cache. Key them by input digest, visit, query identity, tile size, shift order, motion threshold, geometry revision and code version.
4. Verify that 8 × 8 full-oracle MAE is approximately **21.5391** on the concourse and **17.7507** on the vlog with the listed data. A matching oracle checks the teacher. It is never a student feature.

### C. Train the student on one machine

Keep the existing perception models frozen and unloaded during student training. Use the camera cache. Log actual free GPU memory before allocating.

| Setting | Proposed first run |
| --- | --- |
| Split | Train on `truck_walk`, `oct24_trail` and `front_street`. Hold one whole training visit out per fold. Use `nov27_concourse` and `vlog_mixed` only for the locked development comparison. Exclude sparse-future visits. |
| Input | One query per step at native cached resolution, aligned 8 × 8 tiles. For tight memory, sample 128 tile centers in a query and process crops with a halo. |
| Model | Shared small convolutional encoder, two width-48 heads, rank 2. Keep trainable parameters below 250,000 in the first trial and print the actual count. |
| Optimization | AdamW, learning rate 0.0003, weight decay 0.0001, gradient norm cap 1, accumulate four microbatches. Start with 100 updates as a smoke test, cap at 2,000 optimizer updates per fold, validate every 100 and stop after four checks without improvement. |
| Precision | CPU float32 reference. CUDA BF16 autocast if supported. FP32 for cost reduction, masks, loss and metrics. Run folds sequentially. |
| Resource plan | Start with two CPU threads and zero data-loader workers. Map one visit at a time. Profile peak allocated and reserved GPU memory after warmup. If memory is tight, reduce crop count, then batch size, then use CPU. Do not terminate other applications. |
| Model selection | Pick each checkpoint on its excluded training visit. Freeze thresholds and weights before opening development results. Record seed 5070 for the first pass. Repeat promising configurations with two further seeds. |
| Deployment | Offline only. Run the fixed target-camera visibility benchmark from the earlier architecture brief before any viewer integration. Keep the existing renderer and controls intact. |

First implement `--stage fixtures`, `--stage labels`, `--stage train` and `--stage evaluate` plus `--device cpu|cuda` and `--seed`. The following commands describe the intended interface **after implementation**.

```powershell
$py = ".\services\recon\.venv\Scripts\python.exe"
& $py -m pytest services/recon/tests/test_source_alignment.py
& $py eval/pilot_source_alignment.py --stage fixtures --device cpu --seed 5070
& $py eval/pilot_source_alignment.py --stage labels --device cpu --seed 5070
& $py eval/pilot_source_alignment.py --stage train --device cuda --seed 5070
& $py eval/pilot_source_alignment.py --stage evaluate --device cpu --seed 5070
uv run ruff format services/recon/source_alignment.py eval/pilot_source_alignment.py services/recon/tests/test_source_alignment.py
uv run ruff check services/recon/source_alignment.py eval/pilot_source_alignment.py services/recon/tests/test_source_alignment.py
npm run test:viewer:unit
```

### D. Prove that the student has learned something

**Required falsification tests**

- Give the student the same inputs twice with the target deleted and with the target randomized. Inference choices must be identical. Run this check through the entire feature builder. A cached ground-truth mask also counts as a leak.
- Exercise a zero-coverage tile, one valid candidate, a sharp edge displaced by two pixels, a border without wraparound, identical candidates, a flagged mover and a cut. Verify exact identity, valid source indices and zero edits to protected pixels. Reordering valid candidates with their metadata should preserve rendered RGB apart from documented ties.
- Verify the four-term identity on the worked example, the zero row and column, and equivalence of the centered CPU loss to explicit pair enumeration on small random tensors. The oracle must be at least as good as identity for every tile.
- Compare identity, medoid, CPU control, independently trained source-only and shift-only heads, additive joint head, rank 1, rank 2, rank 4 and a dense cost head. Use identical splits, masks and frame budgets. Compare a model without correlations to the full model. Include a shuffled-label control.
- Report per-visit covered MAE, changed fraction, harm on changed pixels, edge distance and temporal flicker after motion compensation where correspondence exists. Include a turn, a railing and a moving person. Report unavailable labels explicitly. Keep unseen area separate. RGB error alone rewards some blurry or incorrect matches.

**Suggested research gate.** Continue to a sequence experiment only if the student reduces covered MAE by at least 2% against the strongest usable deterministic control on **each** real development visit with equal coverage, no material moving-edge or temporal regression and zero protected-pixel corruption. Report the result against the earlier 10% ambition as well. The 2% screen is proposed to decide whether further training is worth trying. It does not authorize a release. A release decision needs untouched visits, real offset targets, paired timing and evidence checks.

### E. Return a decision

Write `docs/world-training-results.md` with the commit, source hashes, hardware, seeds, sample counts, actual commands, timings, memory and failures. Include per-visit comparisons and two counterexamples. Keep identifying frames local. Explain which component failed if a score deteriorated. Report metrics for the learned predictor separately from every target-assisted bound.

If the rank-2 student cannot beat the additive head, test whether the student lacks alignment cues before increasing model size. If the oracle itself is weak, improve calibration, timing or camera support. If the model improves single frames while causing flicker, train on true consecutive poses using the delayed visibility experiment in the math guide. Leave the viewer defaults alone until the evidence supports integration.

**Longer-term objective.** Use a separate, action-conditioned state transition for forecasting. A displayed camera orbit cannot change the physical trajectory. Validate simulated futures independently of replay quality. A prettier reconstructed frame is only one step toward a world model.
