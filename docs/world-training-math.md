# Training a local model to choose a source and correct its alignment

[Gemini starting brief](../GEMINI-WORLD-TRAINING.md) · [Executable experiment and results](world-training-cpu-lab.md)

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

**Observed on the two development visits.** Given the true single-decision costs, a rank-2 approximation retained 94.72% and 92.70% of the extra gain over the independent-effects approximation. See [the full sweep](world-training-cpu-lab.md). An oracle has the answer key. The next experiment measures how much can be predicted without it.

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

The [executable pilot](world-training-cpu-lab.md) fits relative source errors without a neural network. Let $\phi_i\in\mathbb R^{12}$ be source features and $e_i$ be true per-pixel RGB error. For a pixel with $n\ge2$ valid candidates and residual $r_i=\phi_i^\top w-e_i$, the following identity eliminates an explicit list of training pairs.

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
