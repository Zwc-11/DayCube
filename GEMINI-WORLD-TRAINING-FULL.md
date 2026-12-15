# Gemini Neon · Train the next DAYCUBE world model locally

**Start here.** Work on the `world-model` branch. The owner wants a coherent third-person replay and eventually an interactive simulation on one desktop. This task is the first training experiment. Keep raw recordings, caches and checkpoints local.

| Read next | What it gives you |
| --- | --- |
| [Training equations](#training-a-local-model-to-choose-a-source-and-correct-its-alignment) | The proposed source-and-shift model, training labels, loss, architecture, low-rank interaction and a later motion experiment |
| [CPU lab](#local-experiment--what-can-a-better-training-objective-fix) | Runnable reference, actual training split, dataset fingerprints, controls and measured limits |
| [System architecture](https://github.com/Zwc-11/DayCube/blob/af4ea18/docs/gemini-neon-world-architecture.md) | Live, Buffered and Simulate modes, visibility benchmark, evidence and latency requirements |
| [Branch audit](https://github.com/Zwc-11/DayCube/blob/af4ea18/docs/world-model-audit.md) | Why static scans, replay, Live World and diffusion look different |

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

Read [AGENTS.md](https://github.com/Zwc-11/DayCube/blob/af4ea18/AGENTS.md) and [engineering guidance](https://github.com/Zwc-11/DayCube/blob/af4ea18/docs/engineering.md). Check the working tree and preserve unrelated edits. Run the [PowerShell block in the CPU lab](#reproduce-locally) and compare the five hashes and covered-pixel counts. Record changed inputs as a new experiment. On a fresh machine without the private cache, implement the synthetic fixtures first and report exactly which real-data checks remain unavailable.

Use these existing interfaces.

| File | Role |
| --- | --- |
| [Cycle D preparation](https://github.com/Zwc-11/DayCube/blob/af4ea18/eval/pilot_source_selector.py) | Visit splits, candidate order, camera projection and frame exclusions |
| [Projection and selection](https://github.com/Zwc-11/DayCube/blob/af4ea18/services/recon/source_selector.py) | Candidate tensors, validity, deterministic past and buffered composites |
| [Error audit](https://github.com/Zwc-11/DayCube/blob/af4ea18/eval/audit_world_error.py) | Fixed-denominator error accounting |
| [Historical camera benchmark](https://github.com/Zwc-11/DayCube/blob/af4ea18/eval/benchmark_cycle_c_live.mjs) | Effective camera offset, playback timing and visibility controls |

The v1 cache supports this buffered, known-query-pose pilot. It cannot establish causal Live performance. Do not use its precomputed cross-view features in a past-only evaluation because they can include future sources. The real candidate ordering places closest past first, followed by closest permitted future. Use masks to exclude padding. Do not confuse tensor position with source identity.

### B. Build a teacher that can grade choices

Proposed files are `services/recon/source_alignment.py` for pure tensor operations, `eval/pilot_source_alignment.py` for the experiment, and `services/recon/tests/test_source_alignment.py` for deterministic CPU fixtures. These are files for Gemini to create.

1. Use `cand_rgb`, `cand_valid`, `cand_dyn`, `cand_is_future`, `n_past`, `fill_rgb` and `fill_covered` as the initial model inputs. Read `target_rgb` in a separate label or scoring function. Keep `target_dyn` for evaluation only.
2. For every tile, compute the cost of up to 9 sources × 13 shifts. Use exact fallback, a constant mask, and no wraparound. Skip empty tiles. Stream over shifts and accumulate tile sums. Avoid materializing a full-resolution 117-action RGB tensor.
3. Subtract the source-only and shift-only effects. Train on the difference that is left. The [math guide](#training-a-local-model-to-choose-a-source-and-correct-its-alignment) defines the sign, units, normalization and masks. Save aggregate costs or detached half-precision tile labels in an ignored, byte-bounded cache. Key them by input digest, visit, query identity, tile size, shift order, motion threshold, geometry revision and code version.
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

---

# Training a local model to choose a source and correct its alignment

[Gemini starting brief](#gemini-neon--train-the-next-daycube-world-model-locally) · [Executable experiment and results](#local-experiment--what-can-a-better-training-objective-fix)

**Research question.** Can a small model learn when a photograph becomes useful *only after* a small shift? The proposal is specific to DAYCUBE's cached camera projections. The CPU baseline and target-assisted calculations have run. The student, motion extension and live deployment remain experiments.

## Why the two decisions belong together

Consider a railing. Frame A has a nearly correct but blurry railing. Frame B has a sharp railing two pixels too far right. A network that evaluates B in its current position will reject it. A network that tests shifting A alone might also reject the shift.

Suppose an 8 × 8 tile gives these errors. This example is illustrative.

| Mean absolute error | No shift | Shift left 2 px |
| --- | ---: | ---: |
| Current composite | 20 | 23 |
| Frame B | 24 | **7** |

Changing the source costs 4. Shifting alone costs 3. Adding the effects predicts 27, yet doing both costs 7. The missing term is **−20**. Train the network to predict that interaction from projected views. Each withheld photograph supplies supervision for many choices without manually labeling a single railing.

## 1. Define a decision with an exact fallback

Let $B$ be the buffered baseline and $C_0=B$. Let $C_1,\dots,C_K$ be the projected RGB maps, where $K\le8$. Let $Y$ be a withheld target used only to construct labels and evaluate predictions. All RGB values here are in $[0,255]$. The cache stores normalized floats, so convert exactly once. Use 8 × 8 non-overlapping tiles at cached resolution. A displacement $d$ moves content by $d$ pixels, so a sample at $x$ reads from $x-d$.

```math
\mathcal D=\{(0,0),(\pm1,0),(0,\pm1),(\pm2,0),(0,\pm2),(\pm1,\pm1)\}.
```

The last term includes all four diagonal combinations. Let $M$ be baseline coverage, $V_k$ candidate validity and $V_0=M$. Let $S$ be $M$ minus pixels where any valid source has a motion score at least 0.2. For an out-of-bounds sample set the guard to zero. In the proposed deployment also lock directly measured samples, failed poses and depth discontinuities. These extra locks need a fresh headroom measurement.

```math
g_{k,d}(x)=S(x)S(x-d)V_k(x-d)
```

```math
R_{k,d}(x)=B(x)+g_{k,d}(x)\,[C_k(x-d)-B(x)].
```

Every action retains the same coverage. A masked-out candidate falls back to the original color at that pixel. $R_{0,0}=B$ exactly. Evaluate only covered destination pixels. Leave zero-coverage tiles unknown. The current gate relies on imperfect detector estimates. A shift is an illustrative alignment estimate and cannot be called an observed measurement.

For tile $P$, write $n_P=\sum_{x\in P}M(x)$. Define its mean cost and change from doing nothing.

```math
L_{kd}=\frac{1}{3n_P}\sum_{x\in P}M(x)\lVert R_{k,d}(x)-Y(x)\rVert_1,
\qquad
D_{kd}=L_{kd}-L_{00}.
```

Pool metrics by $n_P$. The CPU code uses tile sums for action choices and SVD. Multiplying a tile's whole matrix by $n_P>0$ gives the same choices in exact arithmetic. Use means for training to keep thresholds in RGB levels.

## 2. Measure the interaction directly

```math
a_k=D_{k0},\qquad b_d=D_{0d},\qquad
H_{kd}=L_{kd}-L_{k0}-L_{0d}+L_{00}.
```

```math
D_{kd}=a_k+b_d+H_{kd}.
```

The four-term difference cancels effects explainable by either decision alone. The first row and column of $H$ are zero. Source zero is the composite, and shift zero is identity. They anchor the decomposition. This is a finite difference of computed losses. No real-world causal interpretation is required.

For a diagnostic, compress $H$ with $H_r=U_r\Sigma_r V_r^\top$ and select the minimum of $a_k+b_d+(H_r)_{kd}$. Evaluate the selected action with the original $L$. SVD optimizes matrix approximation in squared error. Its usefulness for choosing an action is an empirical question.

**Observed on the two development visits.** Given the true single-decision costs, a rank-2 approximation retained 94.72% and 92.70% of the extra gain over the independent-effects approximation. See [the full sweep](#local-experiment--what-can-a-better-training-objective-fix). An oracle has the answer key. The next experiment measures how much can be predicted without it.

## 3. Train a student from projected inputs alone

The student predicts the relative cost table, with $r=2$ as the first trial.

```math
\widehat D_{kd}=\widehat a_k+\widehat b_d+
\langle u_k,v_d\rangle,\qquad
u_k,v_d\in\mathbb R^r.
```

Hard-set $\widehat a_0=\widehat b_0=0$ and $u_0=v_0=0$. This gives the no-change action zero cost under every parameter setting. With eight real slots and twelve nonzero shifts, the student emits $(8+12)(1+2)=60$ scalars per tile. A dense alternative emits 116 free costs. At 256 × 144 with 576 tiles the 60 outputs occupy 67.5 KiB in FP16. That count excludes features, activations, optimizer and weights. Include a dense control to test whether the factorization actually helps.

### Minimal network to implement

1. Assemble each projected source and the composite at full cached resolution. Feed RGB, source validity, the signed RGB difference to the composite, source motion probability, a future flag and a within-side temporal rank. These are ten channels. Preserve the missing mask when zeroing unavailable samples. Rank is a position within past or future candidates, never a time in seconds.
2. A shared 3 × 3 encoder maps 10 → 16 → 24 channels with stride two at each convolution. Add a 3 × 3 layer taking 24 → 32 at stride two. Use one cell per tile. Pass the composite through the same encoder. Include a halo for boundary context when using crops. Pool valid source cells by mean and maximum. Supply a separate availability bit for an empty set.
3. To retain sub-tile alignment cues, compute masked mean absolute differences between the composite and each shifted candidate over the 13 displacements, using only valid overlap. Also expose the overlap fraction. Supply zero difference and zero availability when overlap is empty. **The reference is the input composite.** Ground-truth RGB cannot enter this feature. Compare to an encoder without these correlations.
4. A shared two-layer MLP with hidden width 48 consumes each source descriptor, its 26 correlation/overlap numbers, the composite descriptor and pooled context. Emit one scalar and two factors per non-composite source. A second MLP of width 48 reads the pooled context, composite descriptor and per-shift summaries across valid slots, plus the shift vector. Emit one scalar and two factors per nonzero shift. Use no source-index embedding. Preserve rank metadata when permuting storage.
5. Assemble costs by batched matrix multiplication. Mask nonexistent slots and choices with zero eligible edits in the decision step. Keep identity available. Initialize at least one factor head with small nonzero random weights. Two zero heads give the interaction zero gradient. Compare with independent effects, a dense head, and the existing selection policy.

### Loss and why each term is present

Let $A$ be the feasible choices including identity, $A_+$ the feasible nonidentity choices, and $\rho$ the Huber loss with transition at one normalized unit. Use $s=10$ RGB levels for normalization. Treat the dense teaching matrix as detached. Entries that use fallback everywhere have exactly zero change. Do not pad the loss with them. A tile with no feasible edit contributes no learning signal.

```math
p_j=\frac{\exp(-\widehat D_j/\tau)}
{\sum_{i\in A}\exp(-\widehat D_i/\tau)},\qquad
D_*=\min_{i\in A}D_i,\qquad \tau=2.
```

```math
\mathcal L_P=
\frac{1}{|A_+|}\sum_{j\in A_+}\rho\!\left(\frac{\widehat D_j-D_j}{s}\right)
+\lambda_H\operatorname{mean}_{(k,d)\in I}
\rho\!\left(\frac{\langle u_k,v_d\rangle-H_{kd}}{s}\right)
+\lambda_R\sum_{j\in A}p_j\frac{D_j-D_*}{s}
+\lambda_B\sum_{j\in A}p_j\frac{[D_j]_+}{s}.
```

Here $I$ contains feasible pairs with both indices nonzero and with the two corresponding single-factor costs defined. All costs are computable with fallback, including zero edits on an axis. An empty interaction mean contributes zero. Try $(\lambda_H,\lambda_R,\lambda_B)=(0.5,0.5,1.0)$ initially. The terms fit cost changes, recover interaction, penalize choosing a suboptimal action, and penalize making the baseline worse. Supervise the dot product. Individual SVD vectors have arbitrary sign and can rotate within equal singular values.

Average per visit with covered-pixel weighting inside visits. Sample visits uniformly so long clips cannot dominate. During evaluation compute the true pixel-weighted scores per visit, including identity tiles. Do not train on the algebraic interaction alone. An excellent interaction and bad main effects can still choose the wrong view.

### When to act

Train three students omitting one training visit at a time, sequentially if memory requires. For a first decision rule, take the least favorable gain among fits and charge a penalty for action changes on the same tracked surface.

```math
G_j=\min_m(-\widehat D^{(m)}_j),\qquad
j^*=\arg\max_{j\in A_+}\left[G_j-\gamma c_j\right].
```

Keep identity if $A_+$ is empty or the winning score is at most 1 RGB level. Start with $\gamma=0$. Only activate a temporal penalty when the same static patch can be reprojected confidently. Compare source-frame identities and projected displacements in a common coordinate system. Slot indices can change every frame. The minimum over fits is a conservative heuristic, with no statistical coverage guarantee. Report actual loss on changed pixels, the rate of harmful switches and calibration by predicted benefit.

Three models are an evaluation tool. Benchmark one student and a distilled student separately before considering live use. The [CPU control](#the-cpu-control) already demonstrates how correlated errors survive agreement.

## 4. Make the hard parts generate their own training examples

The proposed second stage uses **delayed visibility**. Store an offline prediction made from a prefix and wait until the same static surface is revealed by later evidence. Retrace the original projection with its original cutoff. The later observation can grade an old prediction. It may never be an input to that prediction.

For a static surface point $X$, define a reveal set $\mathcal R(X)$ of later frames satisfying positive depth, mutual visibility, independent depth consistency, good pose, non-moving masks and no cut. Keep them strictly beyond the legal input horizon. Work with 3D correspondences and camera calibration. The existing v1 cache lacks the information to do this faithfully. Prepare a separate cache with source IDs, intrinsics, poses, depth uncertainty and exact times.

```math
w_j(X)=q_j\,[\max(0,\cos\theta_j)]^2
\exp\!\left(-\frac{(z_j(X)-Z_j(\pi_jX))^2}{2\sigma_j^2}\right),
\qquad
Y^+(X)=\arg\min_{c\in\{c_j:j\in\mathcal R(X)\}}\sum_{j\in\mathcal R(X)} w_j(X)\lVert c-c_j\rVert_1 .
```

Here $q_j$ is pose confidence, $z_j(X)$ projected depth, $Z_j$ measured or estimated depth, $\sigma_j>0$ depth uncertainty in the same units, and $c_j$ the projected color after exposure normalization. Reject low total weight, high color dispersion and near-duplicate views. A surface invisible from the target camera is not target truth. When target visibility cannot be established, use the reveal for a separate surface-consistency loss only. Require at least two corroborating views for this pilot. Mark these labels estimated. Compare to real simultaneous withheld views before trusting them.

This teaches corrections on data the device can collect naturally. It cannot recover specific details of a surface that no camera ever saw. An illustrative gap generator needs a separate objective and a provenance mask. Do not feed generated colors back into the evidence store.

## 5. Extend the same idea to a genuine world transition

Source selection improves appearance. A world simulator must also evolve state after the observation stream stops. A cheap first test learns the residual to a motion model in world coordinates.

Take scene state $z_t$ to contain the static map reference, ego pose, velocities, track positions and uncertainties. Let $a_t$ be a physical or simulated action and $q_t$ the observer camera. For actor $i$, build a neighborhood feature vector $\psi_i$ of relative positions, velocities, track confidence, ground geometry, elapsed time and documented action inputs. A proposed rank-4 correction predicts acceleration, then integrates it.

```math
r_i=U\tanh(V\psi_i),\qquad
p_i'=p_i+h v_i+\tfrac12 h^2r_i,\qquad
v_i'=v_i+h r_i,\qquad
\widehat I_{t+h}=\operatorname{render}(z_{t+h},q_{t+h}).
```

Use seconds, meters and meters per second only where supported. A sample with no measured action is an observational forecast. A missing action cannot be treated as a measured zero. The camera $q$ is excluded from the state transition. With planar motion, $U$ has shape $2\times4$ and $V$ has shape $4\times\dim\psi$. Four is the bottleneck width. The output itself has at most two independent dimensions.

Train on multiple horizons using rollouts that feed predictions back into the transition. Score position error only on valid labeled tracks and separately report association failures, missed movers and uncertainty. Compare at 0.5, 1 and 2.5 s against holding still, constant velocity, damped velocity and constant turn. Test two cameras observing the same action, then two different actions from the same initial state in a simulator. Camera changes must leave the physical state unchanged. Real footage supplies only the action that occurred.

## The CPU control

The [executable pilot](#local-experiment--what-can-a-better-training-objective-fix) fits relative source errors without a neural network. Let $\phi_i\in\mathbb R^{12}$ be source features and $e_i$ be true per-pixel RGB error. For a pixel with $n\ge2$ valid candidates and residual $r_i=\phi_i^\top w-e_i$, the following identity eliminates an explicit list of training pairs.

```math
\frac{1}{\binom n2}\sum_{i<j}(r_i-r_j)^2
=\frac{2}{n-1}\sum_i(r_i-\bar r)^2.
```

Concatenate features and error, $z_i=[\phi_i,e_i]$. Accumulate a centered Gram matrix per training visit $v$, averaging over its $N_v$ eligible sampled pixels.

```math
G_v=\frac{1}{N_v}\sum_{p\in v}\frac{2}{n_p-1}
\sum_{i\in p}(z_i-\bar z_p)(z_i-\bar z_p)^\top,
\qquad
w=(G_{\phi\phi}+10^{-4}I)^{-1}G_{\phi e}.
```

Use the mean $G$ over included visits and solve the linear system directly. Each 13 × 13 double-precision matrix needs 1,352 bytes. Image tensors and pairwise color features cost more. The method removes explicit pairs from the training objective, while the reference still computes pairwise appearance distances for its inputs. It learned a small positive change on one visit and regressed on the other. That makes it a useful control.

## Related work and originality

[Deep Blending](https://www-sop.inria.fr/reves/publis/2018/HPPFDB18/DeepBlendingforImageBasedRendering.pdf) and [IBRNet](https://arxiv.org/abs/2102.13090) provide prior work on using multiple source photographs. [Pairwise regularized least squares](https://staff.cs.utu.fi/~aatapa/software/RLScore/tutorial_ranking.html) and [factorized interactions](https://doi.org/10.1109/ICDM.2010.127) are established ideas. The DAYCUBE research proposal combines a guarded source/shift intervention, its anchored four-term error label, a low-rank student and delayed reveal supervision. This is a testable design. The review does not establish worldwide novelty.

---

# Local experiment · What can a better training objective fix?

[Gemini starting brief](#gemini-neon--train-the-next-daycube-world-model-locally) · [Training equations](#training-a-local-model-to-choose-a-source-and-correct-its-alignment) · [Prior audit](https://github.com/Zwc-11/DayCube/blob/af4ea18/docs/world-model-audit.md)

**Measured on 15 December 2026, base revision `f35b08c`.** This page is both the experiment log and the complete CPU reference. It never updates a recording, a checkpoint or the viewer. All tests below concern covered pixels in the buffered Cycle D cache. The original scan in the screenshot used a separate static splat.

## 1. A small model learned to switch sources, with mixed results

I ran this on a Ryzen 7 9800X3D with two PyTorch CPU threads, using the recon environment's PyTorch 2.9.1+cu128. The script never places a tensor on the GPU. It uses cached projections whose earlier creation required separate compute. I sampled up to 2,048 covered pixels per training frame, then required at least two valid candidates and excluded pixels where any valid candidate carried a motion score of 0.2 or higher.

| Training visit | Cached frames | Eligible sampled pixels |
| --- | ---: | ---: |
| truck_walk | 84 | 49,237 |
| oct24_trail | 132 | 257,902 |
| front_street | 160 | 291,985 |
| Total | 376 | 599,124 |

A set of three 12-coefficient linear models learned differences in RGB error between candidate sources. Each fit omitted one visit. A source switch required all three predictions to favor it by more than 1 RGB level. The [derivation](#the-cpu-control) explains how this fits from one small matrix per visit. The medoid control picks the valid source with the lowest average RGB distance to the others. All policies freeze the same flagged moving pixels.

| Evaluation visit | Covered pixels | Baseline MAE | Medoid | Learned | Perfect per-pixel source choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| nov27_concourse, 42 queries | 1,952,634 | 24.5725 | 24.8769 | 24.4930 | 22.1358 |
| vlog_mixed, 87 queries | 3,133,183 | 23.5910 | 25.4058 | 24.3914 | 17.6341 |

Lower is better. The model helped on 59,132 concourse pixels and hurt 45,428 of the 104,686 switched pixels. On the vlog it helped 213,863 and hurt 239,037 of 453,527 switches. The balance had equal absolute error. **Keep this as a negative control.** The measured changes were a 0.32% improvement and a 3.39% regression. Requiring agreement among fits does not remove shared bias.

The first run spent 28.03 s fitting and 43.96 s through the two source-choice evaluations. A repeat after reading the files took 4.14 s and 14.10 s respectively. Both returned the same scores. The timings include file hashing and loading, exclude interpreter startup, cache preparation and the tile diagnostic, and have no controlled warmup. These two observations illustrate sensitivity to the local machine state. They are unsuitable as latency targets.

## 2. What if the model could correct small registration errors?

Here the scoring program **sees the withheld answer**. It computes the best action for every tile after the fact. That is an oracle bound. No network has yet achieved the results below from its inputs.

Divide the cached projection into aligned square tiles. Permit one choice for each complete tile, with the original color as fallback at invalid, moving or out-of-bounds pixels. Each action chooses one of up to eight source maps or the existing composite and one of 13 integer shifts. Shift zero and the composite together exactly reproduce the baseline. Unknown target pixels stay unknown. Both the destination and the sampled location must pass the cached motion and coverage guards for an edit. All scores use the original covered denominator.

| Visit | Tile width | Source choice only | Shift composite only | Joint source and shift |
| --- | ---: | ---: | ---: | ---: |
| Concourse | 4 | 22.5301 | 22.6572 | **21.0621** |
| Concourse | 8 | 22.7362 | 23.0561 | **21.5391** |
| Concourse | 16 | 22.9507 | 23.3749 | **21.9575** |
| Vlog | 4 | 19.0506 | 19.9429 | **16.6615** |
| Vlog | 8 | 19.8551 | 20.6725 | **17.7507** |
| Vlog | 16 | 20.6212 | 21.2159 | **18.7189** |

On the concourse the best unshifted per-pixel source decision can reduce baseline error by 9.92% under this guard. The joint 8 × 8 action has 12.34% headroom there and 24.76% on the vlog. This is why the next test couples source and alignment. The apparent advantage can include exposure differences, blur or chance color matches. It cannot establish that geometry improved. Small tiles have more freedom to exploit those effects.

## 3. Can we compress the decision?

For each 8 × 8 tile, keep the **exact** costs of changing only the source or only the shift. Compute the interaction left after subtracting both main effects. Compress just that interaction with a truncated singular value decomposition (SVD). Pick the action with the smallest estimated cost, then score it using the original cost table. The columns report actual selected-action error, averaged over covered pixels.

| Visit | Independent effects | Rank 1 | Rank 2 | Rank 4 | Full oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concourse | 22.2819 | 21.7460 | 21.5783 | 21.5403 | 21.5391 |
| Vlog | 19.8887 | 18.3597 | 17.9068 | 17.7630 | 17.7507 |

Rank 2 captured 94.72% and 92.70% of the **incremental** improvement from independent effects to the full oracle, calculated as (independent − rank 2) / (independent − full). This measures compressibility with access to the target. The student still has to infer the main effects and the interaction without that access. Low rank is a hypothesis about useful structure. It does not guarantee fast inference or generalization.

**Limits.** The two evaluation recordings were already inspected in earlier work. Use them as development diagnostics. The evaluation is at cached resolution with known or estimated query poses and up to 500 ms of lookahead. It does not score uncovered areas, true future motion, temporal stability, full-resolution playback or a real rear camera. The cache lacks per-candidate source identity for production provenance. Freeze new visits before tuning a release candidate.

## Reproduce locally

From the repository root, use PowerShell to extract the single Python block below into an ignored scratch file and run it. This requires the prepared `.cache/selector-pilot/v1` cache and the existing recon Python. The command will stop on missing inputs. The [preparation code](https://github.com/Zwc-11/DayCube/blob/af4ea18/eval/pilot_source_selector.py) describes the originals needed to rebuild them. Keep those inputs on your machine.

```powershell
$doc = Get-Content -Raw -LiteralPath docs/world-training-cpu-lab.md
$match = [regex]::Match($doc, '(?ms)^~~~python\r?\n(.*?)^~~~\s*$')
if (-not $match.Success) { throw "CPU reference block missing" }
$folder = New-Item -ItemType Directory -Force -Path exports/world-plan
$scriptPath = Join-Path $folder.FullName "gemini_local_pilot.py"
Set-Content -LiteralPath $scriptPath -Value $match.Groups[1].Value -NoNewline -Encoding utf8
& .\services\recon\.venv\Scripts\python.exe $scriptPath
if ($LASTEXITCODE -ne 0) { throw "Pilot failed. Check input files and assertions." }
```

The code prints each cache SHA-256. The five files used here had these hashes.

```text
truck_walk       7de26d095e79bf521d2ad4b810a8f75f56e9bbcba5eecb45cd75a16bf1a8065b
oct24_trail      a88164027daf37128dab155c821c228dc67bdf2e5ac80aa78153857f25b4ac9a
front_street     ae1bda3fa303d4aa25e013256a88ee8425a45228531236ec4f8b6d781dfc8b3b
nov27_concourse  abed07b61682730c89fc36c7b86db2a17d38ae81316f114e3a96e361195c428c
vlog_mixed       dda127cd587bf153f5c41fe87bb49b286db869d19caa6341bcaed359d6f442ef
```

### Executable reference

~~~python
"""Offline, buffered source selection on DAYCUBE's existing Cycle D tensor cache."""

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import torch as t

ROOT = Path(".cache/selector-pilot/v1")
TRAIN = ("truck_walk", "oct24_trail", "front_street")
TEST = ("nov27_concourse", "vlog_mixed")
N = 2048
RIDGE = 1e-4
MARGIN = 1.0
Record = dict[str, Any]


def batches(name: str, train: bool) -> Any:
    src = ROOT / f"{name}.pt"
    info = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    v = info["visits"][name]
    assert info["version"] == "cycle-d-v1" and not v["synthetic"]
    assert v["split"] == ("train" if train else "test_real")
    assert v["lookahead_policy"] == "strict_500ms"
    with src.open("rb") as stream:
        print(name, hashlib.file_digest(stream, "sha256").hexdigest())
    frames = t.load(src, map_location="cpu", weights_only=True, mmap=True)
    assert len(frames) == v["sanity"]["count"]
    gen = t.Generator().manual_seed(5070)
    for f in frames:
        assert f["visit"] == name and 0 < f["max_fut_dt"] <= 0.500001
        valid = f["cand_valid"][:, 0].bool()
        mask = f["fill_covered"][0].bool()
        assert t.equal(valid.any(0), mask)
        idx = t.nonzero(mask, as_tuple=False)
        if train:
            idx = idx[t.randperm(len(idx), generator=gen)[:N]]
        for part in idx.split(8192):
            if len(part):
                yield f, part[:, 0], part[:, 1]


def features(f: Record, y: t.Tensor, x: t.Tensor) -> tuple[t.Tensor, ...]:
    valid = f["cand_valid"][:, 0, y, x].bool().T
    rgb = f["cand_rgb"][:, :, y, x].permute(2, 0, 1).float()
    baseline = valid.int().argmax(1)
    row = t.arange(len(x))
    assert t.equal(rgb[row, baseline], f["fill_rgb"][:, y, x].T.float())
    count = valid.sum(1, keepdim=True)
    dist = (rgb[:, :, None] - rgb[:, None, :]).abs().mean(-1)
    d = (dist * valid[:, None, :]).sum(-1) / count
    medoid = d.masked_fill(~valid, t.inf).argmin(1)
    future = f["cand_is_future"].float()[None].expand_as(d)
    k = t.arange(valid.shape[1])[None]
    rank = t.where(future.bool(), k - int(f["n_past"]), k).float() / 4
    close = (dist < 12 / 255).float()
    votes = (close * valid[:, None, :]).sum(-1) / count
    phi = t.stack(
        [
            rank,
            rank**2,
            future,
            d,
            d**2,
            votes,
            rank * d,
            future * d,
            rank * votes,
            future * votes,
            d * votes,
            rank * future,
        ],
        -1,
    )
    moving = ((f["cand_dyn"][:, 0, y, x].T.float() >= 0.2) & valid).any(1)
    return rgb, valid, phi, baseline, medoid, moving


def errors(f: Record, y: t.Tensor, x: t.Tensor, rgb: t.Tensor) -> t.Tensor:
    return 255 * (rgb - f["target_rgb"][:, y, x].T.float()[:, None]).abs().mean(-1)


def stats(name: str) -> t.Tensor:
    gram = t.zeros(13, 13, dtype=t.double)
    seen = 0
    for f, y, x in batches(name, True):
        rgb, valid, phi, _, _, moving = features(f, y, x)
        n = valid.sum(1)
        use = (n >= 2) & ~moving
        if not use.any():
            continue
        z = t.cat([phi, errors(f, y, x, rgb)[..., None]], -1)[use].double()
        mask = valid[use, :, None]
        count = n[use, None, None]
        centered = (z - (z * mask).sum(1, keepdim=True) / count) * mask
        weighted = (centered * (2.0 / (count.double() - 1)).sqrt()).flatten(0, 1)
        gram += weighted.T @ weighted
        seen += len(count)
    assert seen > 0 and t.isfinite(gram).all()
    print("training pixels", seen)
    return gram / seen


def fit(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    g = (a + b) / 2
    return t.linalg.solve(g[:-1, :-1] + RIDGE * t.eye(12, dtype=t.double), g[:-1, -1])


def evaluate(name: str, w: t.Tensor) -> None:
    totals = t.zeros(4, dtype=t.double)
    changed = helped = hurt = pixels = 0
    for f, y, x in batches(name, False):
        rgb, valid, phi, base, medoid, moving = features(f, y, x)
        row = t.arange(len(x))
        s = phi.double() @ w
        benefit = (s[row, base][:, None] - s).amin(2).masked_fill(~valid, -t.inf)
        gain, proposal = benefit.max(1)
        chosen = t.where((gain > MARGIN) & ~moving, proposal, base)
        assert valid[row, chosen].all()
        assert t.equal(chosen[moving], base[moving])
        err = errors(f, y, x, rgb)
        original = err[row, base]
        selected = err[row, chosen]
        vote = t.where(moving, original, err[row, medoid])
        oracle = t.where(moving, original, err.masked_fill(~valid, t.inf).amin(1))
        assert (oracle <= selected).all()
        totals += t.stack([original, vote, selected, oracle], 1).sum(0, dtype=t.double)
        pixels += len(x)
        changed += int((base != chosen).sum())
        helped += int((selected < original).sum())
        hurt += int((selected > original).sum())
    assert pixels and t.isfinite(totals).all()
    print("pixels, changes, helped, hurt", pixels, changed, helped, hurt)
    print("base, vote, learned, oracle MAE", (totals / pixels).tolist())


def joint_bound(name: str) -> None:
    """Scoring with target access. No inference code may use these choices."""
    sizes = (4, 8, 16)
    moves = [
        (0, 0),
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (0, 2),
        (0, -2),
        (2, 0),
        (-2, 0),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ]
    sums = {s: t.zeros(3, dtype=t.double) for s in sizes}
    ablated = t.zeros(4, dtype=t.double)
    base = 0.0
    pixels = 0
    frames = t.load(ROOT / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)
    for f in frames:
        assert f["visit"] == name and 0 < f["max_fut_dt"] <= 0.500001
        target = f["target_rgb"].float()
        b = f["fill_rgb"].float()
        cover = f["fill_covered"][0].bool()
        valid = f["cand_valid"][:, 0].bool()
        dyn = ((f["cand_dyn"][:, 0] >= 0.2) & valid).any(0)
        safe = cover & ~dyn
        views = t.cat([b[None], f["cand_rgb"].float()])
        allowed = t.cat([cover[None], valid]) & safe
        h, w = cover.shape
        assert h % 16 == w % 16 == 0
        raw = (b - target).abs().mean(0) * 255 * cover
        pixels += int(cover.sum())
        base += float(raw.double().sum())
        costs: dict[int, list[t.Tensor]] = {s: [] for s in sizes}
        for dy, dx in moves:
            active = safe & t.roll(allowed, (dy, dx), (-2, -1))
            if dy > 0:
                active[:, :dy] = False
            elif dy < 0:
                active[:, dy:] = False
            if dx > 0:
                active[:, :, :dx] = False
            elif dx < 0:
                active[:, :, dx:] = False
            shifted = t.roll(views, (dy, dx), (-2, -1))
            err = t.where(active, (shifted - target).abs().mean(1) * 255, raw).double()
            if not (dy or dx):
                assert t.equal(err[0], raw.double())
            for s in sizes:
                costs[s].append(err.reshape(len(views), h // s, s, w // s, s).sum((2, 4)))
        for s in sizes:
            cube = t.stack(costs[s])
            source = cube[0].amin(0)
            shift = cube[:, 0].amin(0)
            joint = cube.amin((0, 1))
            assert (joint <= t.minimum(source, shift)).all()
            sums[s] += t.stack([source, shift, joint]).sum((1, 2))
            if s == 8:
                # Exact single-factor costs plus target-derived rank r interaction.
                c = cube.flatten(2).permute(2, 0, 1)
                additive = c[:, :1, :] + c[:, :, :1] - c[:, :1, :1]
                u, sigma, vh = t.linalg.svd(c - additive, full_matrices=False)
                for j, r in enumerate((0, 1, 2, 4)):
                    estimate = additive + (u[:, :, :r] * sigma[:, None, :r]) @ vh[:, :r, :]
                    pick = estimate.flatten(1).argmin(1)
                    actual = c.flatten(1)[t.arange(len(c)), pick]
                    assert (actual >= c.amin((1, 2))).all()
                    ablated[j] += actual.sum()
    assert (sums[4] <= sums[8] + 1e-5).all() and (sums[8] <= sums[16] + 1e-5).all()
    print("8px privileged ranks 0 1 2 4", (ablated / pixels).tolist())
    print(
        name,
        "tile oracle [source, shift, joint]",
        pixels,
        base / pixels,
        {s: (sums[s] / pixels).tolist() for s in sizes},
    )


@t.inference_mode()
def main() -> None:
    t.set_num_threads(2)
    start = time.perf_counter()
    grams = [stats(name) for name in TRAIN]
    weights = t.stack([fit(a, b) for a, b in itertools.combinations(grams, 2)], 1)
    print("fit incl. training reads (s)", time.perf_counter() - start)
    for name in TEST:
        evaluate(name, weights)
    print("fit and source test incl. reads (s)", time.perf_counter() - start)
    for name in TEST:
        joint_bound(name)


if __name__ == "__main__":
    main()
~~~
