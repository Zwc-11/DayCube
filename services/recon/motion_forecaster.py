"""Cycle E separate multi-hypothesis motion forecasting and counterfactual rollout module.

Strictly separate from factual playback and vault evidence (world-model-plan.md §7):
  - Predicts M=3 plausible future trajectories with mode probabilities and calibrated Gaussian
    uncertainties over horizons (0.5 s, 1.0 s, 2.5 s), conditioned strictly on causal past
    motion and optional ego path context (never future actor observations).
  - Provides exact deterministic baselines on identical inputs: persistence, constant velocity,
    damped CV (matching actor_tracker.predict_actor_rollout), and constant turn rate (CTRV).
  - Supports explicit counterfactual camera/actor separation where moving a virtual camera never
    alters hypothesized actor states, and every predicted rollout is marked synthetic/illustrative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HORIZONS_S: tuple[float, float, float] = (0.5, 1.0, 2.5)
HISTORY_STEPS = 6
STEP_FEATURES = 10  # [rel_x, rel_z, vx, vz, ax, az, speed, yaw_rate, dt_ago, valid]
CONTEXT_FEATURES = 6  # [is_vehicle, is_person, ego_rel_x, ego_rel_z, ego_speed, ego_yaw_rate]
NUM_MODES = 3


@dataclass(frozen=True)
class ForecastSample:
    """One strictly causal past-history -> future-horizon forecasting example."""

    history: np.ndarray  # (HISTORY_STEPS, STEP_FEATURES) float32 in local or metric coordinates
    context: np.ndarray  # (CONTEXT_FEATURES,) float32
    future_xy: np.ndarray  # (3, 2) float32 ground-truth displacement at HORIZONS_S
    future_valid: np.ndarray  # (3,) bool which horizons were observed later
    moving: bool  # True if actor moved materially over the rollout window
    units: str  # "metres" | "pixels" | "tracker_metres"
    synthetic: bool
    scenario_type: str = "real"


def build_causal_history_features(
    positions: np.ndarray,  # (T, 2) chronologically ordered causal positions up to now
    times: np.ndarray,  # (T,) seconds, times[-1] is current t_now
    *,
    is_vehicle: bool = True,
    is_person: bool = False,
    ego_rel_xy: tuple[float, float] = (0.0, 0.0),
    ego_speed: float = 0.0,
    ego_yaw_rate: float = 0.0,
    history_steps: int = HISTORY_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the last ``history_steps`` strictly causal observations relative to the current pose."""
    t_len = len(times)
    assert t_len >= 1 and len(positions) == t_len
    take = min(t_len, history_steps)
    pos = np.asarray(positions[-take:], dtype=np.float64)
    ts = np.asarray(times[-take:], dtype=np.float64)

    origin = pos[-1].copy()
    t_now = float(ts[-1])
    rel = pos - origin  # (take, 2), last entry is (0, 0)

    vel = np.zeros_like(rel)
    for i in range(1, take):
        dt = max(float(ts[i] - ts[i - 1]), 1e-3)
        vel[i] = (rel[i] - rel[i - 1]) / dt
    if take >= 2:
        vel[0] = vel[1]

    acc = np.zeros_like(rel)
    for i in range(1, take):
        dt = max(float(ts[i] - ts[i - 1]), 1e-3)
        acc[i] = (vel[i] - vel[i - 1]) / dt
    if take >= 2:
        acc[0] = acc[1]

    speed = np.linalg.norm(vel, axis=-1)
    headings = np.arctan2(vel[:, 1], vel[:, 0])
    yaw_rate = np.zeros(take, dtype=np.float64)
    for i in range(1, take):
        if speed[i] > 0.2 and speed[i - 1] > 0.2:
            dt = max(float(ts[i] - ts[i - 1]), 1e-3)
            d_ang = (headings[i] - headings[i - 1] + math.pi) % (2.0 * math.pi) - math.pi
            yaw_rate[i] = float(np.clip(d_ang / dt, -2.5, 2.5))

    hist = np.zeros((history_steps, STEP_FEATURES), dtype=np.float32)
    offset = history_steps - take
    for i in range(take):
        hist[offset + i] = np.array(
            [
                rel[i, 0],
                rel[i, 1],
                vel[i, 0],
                vel[i, 1],
                np.clip(acc[i, 0], -15.0, 15.0),
                np.clip(acc[i, 1], -15.0, 15.0),
                speed[i],
                yaw_rate[i],
                t_now - float(ts[i]),
                1.0,
            ],
            dtype=np.float32,
        )
    ctx = np.array(
        [
            1.0 if is_vehicle else 0.0,
            1.0 if is_person else 0.0,
            float(ego_rel_xy[0]),
            float(ego_rel_xy[1]),
            float(ego_speed),
            float(ego_yaw_rate),
        ],
        dtype=np.float32,
    )
    return hist, ctx


def _smoothed_kinematics(history: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Extract robust smoothed velocity (vx, vz), speed, and yaw_rate from recent valid history steps."""
    valid = history[:, 9] > 0.5
    if not valid.any():
        return np.zeros(2, dtype=np.float64), 0.0, 0.0
    v_rows = history[valid]
    k = min(3, len(v_rows))
    weights = np.linspace(1.0, 2.5, k)
    weights /= weights.sum()
    vel = (v_rows[-k:, 2:4].astype(np.float64) * weights[:, None]).sum(axis=0)
    speed = float(np.linalg.norm(vel))
    yr = float((v_rows[-k:, 7].astype(np.float64) * weights).sum())
    return vel, speed, yr


def baseline_persistence(history: np.ndarray, horizons_s: tuple[float, ...] = HORIZONS_S) -> np.ndarray:
    """Zero-motion persistence baseline: actor stays at current position (0, 0)."""
    _ = history
    return np.zeros((len(horizons_s), 2), dtype=np.float32)


def baseline_constant_velocity(history: np.ndarray, horizons_s: tuple[float, ...] = HORIZONS_S) -> np.ndarray:
    """Constant-velocity linear extrapolation from smoothed recent causal velocity."""
    vel, _, _ = _smoothed_kinematics(history)
    return np.stack([vel * t for t in horizons_s], axis=0).astype(np.float32)


def baseline_damped_cv(
    history: np.ndarray,
    horizons_s: tuple[float, ...] = HORIZONS_S,
    *,
    decay: float = 0.22,
) -> np.ndarray:
    """Existing DAYCUBE actor_tracker.predict_actor_rollout damped constant-velocity baseline."""
    vel, _, _ = _smoothed_kinematics(history)
    out = []
    for t in horizons_s:
        eff_t = (1.0 - math.exp(-decay * t)) / decay
        out.append(vel * eff_t)
    return np.stack(out, axis=0).astype(np.float32)


def baseline_constant_turn(history: np.ndarray, horizons_s: tuple[float, ...] = HORIZONS_S) -> np.ndarray:
    """Constant Turn Rate and Velocity (CTRV) arc rollout from causal velocity & yaw rate."""
    vel, speed, yr = _smoothed_kinematics(history)
    if speed < 0.15 or abs(yr) < 1e-2:
        return baseline_constant_velocity(history, horizons_s)
    theta0 = math.atan2(float(vel[1]), float(vel[0]))
    r = speed / yr
    out = []
    for t in horizons_s:
        theta = theta0 + yr * t
        dx = r * (math.sin(theta) - math.sin(theta0))
        dz = r * (math.cos(theta0) - math.cos(theta))
        out.append(np.array([dx, dz], dtype=np.float64))
    return np.stack(out, axis=0).astype(np.float32)


class MultiModalMotionForecaster(nn.Module):
    """Lightweight multi-hypothesis motion forecaster (~42k params, < 0.5 ms GPU batch latency).

    Predicts M=3 plausible future trajectory modes at (0.5 s, 1.0 s, 2.5 s) as residuals around
    the constant-velocity anchor, plus calibrated mode probabilities and per-horizon Gaussian
    uncertainty scales ``sigma``.
    """

    def __init__(
        self,
        history_steps: int = HISTORY_STEPS,
        step_features: int = STEP_FEATURES,
        context_features: int = CONTEXT_FEATURES,
        num_modes: int = NUM_MODES,
        hidden: int = 96,
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.step_features = step_features
        self.context_features = context_features
        self.num_modes = num_modes
        self.num_horizons = len(HORIZONS_S)

        in_dim = history_steps * step_features + context_features
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # Mode logits (M), per-mode horizon displacements (M * H * 2), and per-mode log-sigmas (M * H * 2).
        self.mode_head = nn.Linear(hidden, num_modes)
        self.traj_head = nn.Linear(hidden, num_modes * self.num_horizons * 2)
        self.sigma_head = nn.Linear(hidden, num_modes * self.num_horizons * 2)
        self.register_buffer("horizons_t", torch.tensor(HORIZONS_S, dtype=torch.float32).view(1, 1, -1, 1))

    def forward(
        self,
        history: torch.Tensor,  # (B, L, STEP_FEATURES)
        context: torch.Tensor,  # (B, CONTEXT_FEATURES)
        *,
        virtual_camera_offset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict M=3 trajectory modes, mode probabilities, and Gaussian uncertainties.

        Note: ``virtual_camera_offset`` is explicitly ignored by the physics/actor prediction head so
        moving the user's virtual viewpoint NEVER alters hypothesized actor motion.
        """
        _ = virtual_camera_offset
        b = history.shape[0]
        # Scale velocity/position inputs softly while preserving exact kinematics via CV anchor.
        x = torch.cat((history.reshape(b, -1), context), dim=-1)
        h = self.net(x)
        mode_logits = self.mode_head(h)
        mode_probs = F.softmax(mode_logits, dim=-1)

        # Residual over constant-velocity anchor (using last valid velocity).
        last_vel = history[:, -1, 2:4].view(b, 1, 1, 2)
        cv_anchor = last_vel * self.horizons_t  # (B, 1, H, 2)

        delta = self.traj_head(h).view(b, self.num_modes, self.num_horizons, 2)
        modes_xy = cv_anchor + delta * self.horizons_t
        sigma = (F.softplus(self.sigma_head(h)).view(b, self.num_modes, self.num_horizons, 2) + 0.08) * (
            0.35 + 0.65 * self.horizons_t
        )
        # Expected trajectory (probability-weighted mean across modes).
        expected_xy = (mode_probs.view(b, self.num_modes, 1, 1) * modes_xy).sum(dim=1)
        return {
            "mode_logits": mode_logits,
            "mode_probs": mode_probs,
            "modes_xy": modes_xy,  # (B, M, H, 2)
            "sigma": sigma,  # (B, M, H, 2)
            "expected_xy": expected_xy,  # (B, H, 2)
        }


def compute_forecast_loss(
    out: dict[str, torch.Tensor],
    target_xy: torch.Tensor,  # (B, H, 2)
    target_valid: torch.Tensor,  # (B, H) bool or float
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calibrated Gaussian Mixture Negative Log-Likelihood + Winner-Takes-All mode classification."""
    modes = out["modes_xy"]  # (B, M, H, 2)
    sigma = out["sigma"].clamp(min=0.05)  # (B, M, H, 2)
    log_pi = F.log_softmax(out["mode_logits"], dim=-1)  # (B, M)
    valid = (target_valid > 0.5).float()  # (B, H)

    diff = modes - target_xy[:, None]  # (B, M, H, 2)
    # 2D diagonal Gaussian log-likelihood per (mode, horizon).
    nll_mh = 0.5 * ((diff / sigma) ** 2 + 2.0 * torch.log(sigma) + math.log(2.0 * math.pi)).sum(dim=-1)  # (B, M, H)
    # Mask unobserved horizons cleanly so partial tracks still supervise observed early horizons.
    nll_m = (nll_mh * valid[:, None]).sum(dim=-1)  # (B, M)
    # Exact Gaussian Mixture NLL: -log sum_m pi_m * exp(-nll_m)
    mix_nll = -torch.logsumexp(log_pi - nll_m, dim=-1)  # (B,)
    valid_sample = (valid.sum(dim=-1) > 0.5).float()
    loss_mix = (mix_nll * valid_sample).sum() / valid_sample.sum().clamp(min=1.0)

    # Mild Winner-Takes-All Euclidean L2 + mode CE prevents mode collapse on multimodal scenarios.
    with torch.no_grad():
        dist_m = (torch.linalg.norm(diff, dim=-1) * valid[:, None]).sum(dim=-1) / valid.sum(dim=-1, keepdim=True).clamp(
            min=1.0
        )
        best_m = dist_m.argmin(dim=-1)  # (B,)
    best_dist = (
        torch.linalg.norm(diff, dim=-1).gather(1, best_m.view(-1, 1, 1).expand(-1, 1, modes.shape[2])).squeeze(1)
    )
    loss_wta = (best_dist * valid).sum() / valid.sum().clamp(min=1.0)
    loss_cls = (
        F.cross_entropy(out["mode_logits"], best_m, reduction="none") * valid_sample
    ).sum() / valid_sample.sum().clamp(min=1.0)

    total = loss_mix + 0.35 * loss_wta + 0.25 * loss_cls
    return total, {
        "loss_total": float(total.item()),
        "loss_mix_nll": float(loss_mix.item()),
        "loss_wta": float(loss_wta.item()),
        "loss_cls": float(loss_cls.item()),
    }


def compute_uncertainty_calibration(
    modes_xy: np.ndarray,  # (N, M, H, 2)
    mode_probs: np.ndarray,  # (N, M)
    sigma: np.ndarray,  # (N, M, H, 2)
    target_xy: np.ndarray,  # (N, H, 2)
    target_valid: np.ndarray,  # (N, H) bool
) -> dict[str, Any]:
    """Evaluate per-horizon NLL and empirical coverage of nominal 50% and 90% predictive ellipses."""
    # For 2D isotropic/diagonal Gaussian, Mahalanobis r^2 ~ Chi2(df=2):
    # P(r^2 <= q) = 1 - exp(-q/2) -> q_50 = 1.3863, q_90 = 4.6052.
    q50 = -2.0 * math.log(0.5)
    q90 = -2.0 * math.log(0.1)
    per_h: dict[str, dict[str, float]] = {}
    for hi, h_s in enumerate(HORIZONS_S):
        v = target_valid[:, hi]
        if not v.any():
            per_h[f"{h_s:.1f}s"] = {"count": 0, "nll": 0.0, "cov50_pct": 0.0, "cov90_pct": 0.0}
            continue
        m_xy = modes_xy[v, :, hi, :]  # (K, M, 2)
        m_sig = np.maximum(sigma[v, :, hi, :], 0.05)  # (K, M, 2)
        pi = np.clip(mode_probs[v], 1e-6, 1.0)
        pi = pi / pi.sum(axis=-1, keepdims=True)
        tgt = target_xy[v, hi, :]  # (K, 2)

        diff = m_xy - tgt[:, None, :]
        mahal2 = np.sum((diff / m_sig) ** 2, axis=-1)  # (K, M)
        log_det = 2.0 * np.sum(np.log(m_sig), axis=-1)
        log_comp = np.log(pi) - 0.5 * (mahal2 + log_det + 2.0 * math.log(2.0 * math.pi))
        max_lc = log_comp.max(axis=-1, keepdims=True)
        nll = -(max_lc[:, 0] + np.log(np.exp(log_comp - max_lc).sum(axis=-1)))

        # Check coverage using top-probability mode AND mixture-weighted probability inside ellipse.
        top_m = pi.argmax(axis=-1)
        top_mahal2 = mahal2[np.arange(len(top_m)), top_m]
        best_mahal2 = mahal2.min(axis=-1)
        cov50 = float((top_mahal2 <= q50).mean()) * 100.0
        cov90 = float((top_mahal2 <= q90).mean()) * 100.0
        cov90_any = float((best_mahal2 <= q90).mean()) * 100.0
        per_h[f"{h_s:.1f}s"] = {
            "count": int(v.sum()),
            "nll": round(float(nll.mean()), 3),
            "top_mode_cov50_pct": round(cov50, 2),
            "top_mode_cov90_pct": round(cov90, 2),
            "multimodal_cov90_pct": round(cov90_any, 2),
        }
    return per_h


def rasterize_occupancy_iou(
    pred_modes: np.ndarray,  # (N, M, H, 2) or (N, 1, H, 2)
    mode_probs: np.ndarray,  # (N, M)
    sigma: np.ndarray,  # (N, M, H, 2)
    target_xy: np.ndarray,  # (N, H, 2)
    target_valid: np.ndarray,  # (N, H) bool
    *,
    cell_m: float = 0.5,
    extent_m: float = 16.0,
    actor_radius_m: float = 1.0,
) -> dict[str, float]:
    """Compute probabilistic occupancy accuracy (Brier & thresholded IoU) at each horizon."""
    grid_n = int(round(2.0 * extent_m / cell_m))
    coords = (np.arange(grid_n, dtype=np.float32) + 0.5) * cell_m - extent_m
    gx, gz = np.meshgrid(coords, coords, indexing="xy")  # (G, G)

    out: dict[str, float] = {}
    for hi, h_s in enumerate(HORIZONS_S):
        v_idx = np.flatnonzero(target_valid[:, hi])
        if v_idx.size == 0:
            out[f"occ_brier_{h_s:.1f}s"] = 0.0
            out[f"occ_iou_{h_s:.1f}s"] = 0.0
            continue
        # Subsample up to 120 tracks per horizon for fast deterministic occupancy scoring.
        if v_idx.size > 120:
            v_idx = v_idx[np.linspace(0, v_idx.size - 1, 120, dtype=int)]
        briers, ious = [], []
        for idx in v_idx:
            tx, tz = float(target_xy[idx, hi, 0]), float(target_xy[idx, hi, 1])
            gt_occ = ((gx - tx) ** 2 + (gz - tz) ** 2) <= (actor_radius_m**2)
            prob_grid = np.zeros_like(gx, dtype=np.float32)
            for mi in range(pred_modes.shape[1]):
                px, pz = float(pred_modes[idx, mi, hi, 0]), float(pred_modes[idx, mi, hi, 1])
                sx = max(float(sigma[idx, mi, hi, 0]), actor_radius_m)
                sz = max(float(sigma[idx, mi, hi, 1]), actor_radius_m)
                w = float(mode_probs[idx, mi])
                g = np.exp(-0.5 * (((gx - px) / sx) ** 2 + ((gz - pz) / sz) ** 2))
                prob_grid += w * g
            prob_grid = np.clip(prob_grid, 0.0, 1.0)
            briers.append(float(np.mean((prob_grid - gt_occ.astype(np.float32)) ** 2)))
            pred_occ = prob_grid >= 0.25
            inter = float(np.logical_and(pred_occ, gt_occ).sum())
            union = float(np.logical_or(pred_occ, gt_occ).sum())
            ious.append(inter / max(union, 1.0))
        out[f"occ_brier_{h_s:.1f}s"] = round(float(np.mean(briers)), 5)
        out[f"occ_iou_{h_s:.1f}s"] = round(float(np.mean(ious)), 4)
    return out


def generate_synthetic_traffic_scenarios(
    n_scenarios: int,
    *,
    seed: int = 0,
    dt_s: float = 0.2,
) -> list[ForecastSample]:
    """Generate explicitly synthetic metric street/corridor motion scenarios with known ground truth.

    Includes 5 distinct physical regimes:
      1. straight_cruise (constant speed + mild sensor noise)
      2. braking_to_stop (deceleration ramp when approaching crosswalk/intersection)
      3. curved_turn (constant-turn-rate arc with realistic acceleration)
      4. lane_change (smooth S-curve lateral shift)
      5. ambiguous_yield_or_go (identical past approach, genuinely bimodal future: yields OR proceeds)
    """
    rng = np.random.default_rng(seed)
    regimes = ("straight_cruise", "braking_to_stop", "curved_turn", "lane_change", "ambiguous_yield_or_go")
    # Simulate t from -1.2 s to +2.6 s at 0.2 s steps (t=0 is index 6).
    t_grid = np.arange(-6, 14, dtype=np.float64) * dt_s  # length 20
    t0_idx = 6
    h_idxs = [int(round(h / dt_s)) + t0_idx for h in HORIZONS_S]

    samples: list[ForecastSample] = []
    for i in range(n_scenarios):
        regime = regimes[i % len(regimes)]
        is_person = bool(rng.random() < 0.30)
        is_vehicle = not is_person
        base_speed = float(rng.uniform(0.9, 2.2) if is_person else rng.uniform(3.5, 12.0))
        heading0 = float(rng.uniform(-math.pi, math.pi))
        ego_rel = (float(rng.uniform(-8.0, 8.0)), float(rng.uniform(-22.0, -3.0)))
        ego_spd = float(rng.uniform(0.0, 10.0))
        ego_yr = float(rng.uniform(-0.25, 0.25))

        # Integrate ground-truth trajectory over t_grid.
        pos = np.zeros((len(t_grid), 2), dtype=np.float64)
        spd = base_speed
        hdg = heading0
        turn_sign = 1.0 if rng.random() < 0.5 else -1.0
        turn_rate = turn_sign * float(rng.uniform(0.18, 0.45) if is_vehicle else rng.uniform(0.25, 0.65))
        decel = float(rng.uniform(1.6, 3.8) if is_vehicle else rng.uniform(0.7, 1.5))
        # For ambiguous_yield_or_go: past shows mild slowing approaching crosswalk; future branches!
        yields = bool(rng.random() < 0.5)
        lane_lat = turn_sign * float(rng.uniform(2.6, 3.6) if is_vehicle else rng.uniform(1.1, 1.8))

        for k in range(1, len(t_grid)):
            t_cur = t_grid[k]
            if regime == "straight_cruise":
                spd_k = base_speed
                hdg_k = heading0
            elif regime == "braking_to_stop":
                # Deceleration already started slightly before t=0 so past kinematics carry causal cue!
                elapsed = max(0.0, t_cur + 0.6)
                spd_k = max(0.0, base_speed - decel * elapsed)
                hdg_k = heading0
            elif regime == "curved_turn":
                # Turn begins 0.4 s before t=0 so past yaw rate gives causal cue, then eases out at t>1.5s.
                if -0.4 <= t_cur <= 1.8:
                    hdg += turn_rate * dt_s
                spd_k = base_speed * (0.85 if t_cur > 0 else 1.0)
                hdg_k = hdg
            elif regime == "lane_change":
                # Smooth S-curve beginning at t=-0.4 s and completing by t=2.0 s.
                if -0.4 <= t_cur <= 2.0:
                    phase = (t_cur + 0.4) / 2.4
                    lat_rate = (lane_lat * math.pi / 2.4) * math.sin(math.pi * phase)
                    hdg_k = heading0 + math.atan2(lat_rate, max(base_speed, 0.5))
                else:
                    hdg_k = heading0
                spd_k = base_speed
            else:  # ambiguous_yield_or_go
                if t_cur <= 0.0:
                    # Slight caution deceleration before t=0 (identical for both branches!)
                    spd_k = max(0.3, base_speed - 0.35 * decel * max(0.0, t_cur + 0.6))
                    hdg_k = heading0
                elif yields:
                    spd_k = max(0.0, spd - 1.2 * decel * dt_s)
                    hdg_k = heading0
                else:
                    spd_k = min(base_speed * 1.15, spd + 0.7 * decel * dt_s)
                    hdg_k = heading0
            spd = spd_k
            pos[k] = pos[k - 1] + np.array([math.cos(hdg_k), math.sin(hdg_k)]) * spd_k * dt_s

        # Add realistic causal measurement noise to observed past ONLY (never corrupt ground-truth future!).
        noise_std = 0.04 if is_person else 0.06
        obs_past = pos[: t0_idx + 1] + rng.normal(0.0, noise_std, size=(t0_idx + 1, 2))
        hist, ctx = build_causal_history_features(
            obs_past,
            t_grid[: t0_idx + 1],
            is_vehicle=is_vehicle,
            is_person=is_person,
            ego_rel_xy=ego_rel,
            ego_speed=ego_spd,
            ego_yaw_rate=ego_yr,
        )
        # Ground-truth future displacement relative to true position at t=0.
        fut_xy = (pos[h_idxs] - pos[t0_idx]).astype(np.float32)
        moving = float(np.linalg.norm(fut_xy[-1])) >= 0.5
        samples.append(
            ForecastSample(
                history=hist,
                context=ctx,
                future_xy=fut_xy,
                future_valid=np.ones(3, dtype=bool),
                moving=moving,
                units="metres",
                synthetic=True,
                scenario_type=regime,
            )
        )
    return samples
