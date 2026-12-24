"""Cycle E Track 2: Separate multi-hypothesis motion forecasting & counterfactual rollout benchmark.

Protocol (exports/world-plan/world-model-plan.md §7):
  1. Keep forecasting strictly separate from factual playback and vault evidence. Every predicted
     hypothesis carries synthetic=True and provenance='predicted_hypothesis'.
  2. Validate first on explicitly synthetic metric traffic/corridor scenarios with known outcomes
     (straight, braking, curved turn, lane change, bimodal yield-or-go) and verify counterfactual
     camera invariance (moving the virtual camera never alters hypothesized actor trajectories).
  3. Evaluate separately on causal tracks extracted from real videos (front_street, real_concourse,
     vlog_mixed) reporting image-space pixel errors (px) without unsupported metric claims, plus
     monocular tracker-coordinate errors labeled explicitly as non-LiDAR tracker coordinates.
  4. Compare MultiModalMotionForecaster (M=3 hypotheses with probabilities + calibrated Gaussian
     uncertainty at 0.5 s, 1.0 s, 2.5 s) against persistence, constant-velocity, damped-CV
     (existing actor_tracker baseline), and constant-turn (CTRV) baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "recon"))
sys.path.insert(0, str(ROOT / "services" / "ingest"))

from actor_tracker import ActorTracker  # noqa: E402
from ingest.splat import dataset as splat_dataset  # noqa: E402
from motion_forecaster import (  # noqa: E402
    HORIZONS_S,
    ForecastSample,
    MultiModalMotionForecaster,
    baseline_constant_turn,
    baseline_constant_velocity,
    baseline_damped_cv,
    baseline_persistence,
    build_causal_history_features,
    compute_forecast_loss,
    compute_uncertainty_calibration,
    generate_synthetic_traffic_scenarios,
    rasterize_occupancy_iou,
)
from odometry import LearnedFeatureBackend, VisualOdometry, warm_pnp  # noqa: E402
from recordings import recording  # noqa: E402
from street_objects import extract_observations, load_raw_detector, rescale_observations  # noqa: E402
from world_engine import load_fast_depth_model  # noqa: E402

CKPT_SYNTH = ROOT / ".cache" / "finetuned" / "motion-forecaster-synth-v1.pt"
CKPT_REAL_PX = ROOT / ".cache" / "finetuned" / "motion-forecaster-real-px-v1.pt"
REPORT_PATH = ROOT / "exports" / "world-plan" / "cycle-e-forecast.json"
SHOTS_DIR = ROOT / "exports" / "world-plan" / "cycle-e-shots"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _collate(
    samples: list[ForecastSample], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h = torch.from_numpy(np.stack([s.history for s in samples])).to(device=device, dtype=torch.float32)
    c = torch.from_numpy(np.stack([s.context for s in samples])).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(np.stack([s.future_xy for s in samples])).to(device=device, dtype=torch.float32)
    v = torch.from_numpy(np.stack([s.future_valid for s in samples]).astype(np.float32)).to(device=device)
    return h, c, y, v


def train_forecaster(
    train_samples: list[ForecastSample],
    val_samples: list[ForecastSample],
    device: torch.device,
    *,
    ckpt_out: Path | None = None,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    hidden: int = 96,
    seed: int = 42,
) -> tuple[MultiModalMotionForecaster, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = MultiModalMotionForecaster(hidden=hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_h, tr_c, tr_y, tr_v = _collate(train_samples, device)
    va_h, va_c, va_y, va_v = _collate(val_samples, device)
    n_tr = len(train_samples)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for _ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_tr)).to(device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(tr_h[idx], tr_c[idx])
            loss, _ = compute_forecast_loss(out, tr_y[idx], tr_v[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            v_out = model(va_h, va_c)
            v_loss, _ = compute_forecast_loss(v_out, va_y, va_v)
            vl = float(v_loss.item())
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    ckpt_sha = None
    if ckpt_out is not None:
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "hidden": hidden, "epochs": epochs, "seed": seed}, ckpt_out)
        ckpt_sha = sha256_file(ckpt_out)

    return model, {
        "checkpoint": str(ckpt_out.relative_to(ROOT)).replace("\\", "/") if ckpt_out else None,
        "checkpoint_sha256": ckpt_sha,
        "params": n_params,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "epochs": epochs,
        "best_val_loss": round(best_val, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def evaluate_forecaster(
    model: MultiModalMotionForecaster,
    samples: list[ForecastSample],
    device: torch.device,
    *,
    units: str,
    moving_thresh: float = 0.5,
    occ_cell_m: float = 0.5,
    occ_extent_m: float = 16.0,
    occ_radius_m: float = 1.0,
) -> dict[str, Any]:
    """Compare deterministic baselines and MultiModalMotionForecaster on identical causal samples."""
    model.eval()
    h_t, c_t, y_t, v_t = _collate(samples, device)
    out = model(h_t, c_t)

    # Verify exact counterfactual virtual-camera invariance (camera motion never moves actors!).
    out_shifted = model(h_t, c_t, virtual_camera_offset=torch.tensor([[5.0, 6.0, -4.0]], device=device))
    camera_invariant = bool(
        torch.equal(out["modes_xy"], out_shifted["modes_xy"])
        and torch.equal(out["mode_probs"], out_shifted["mode_probs"])
    )

    modes_xy = out["modes_xy"].cpu().numpy()  # (N, M, 3, 2)
    mode_probs = out["mode_probs"].cpu().numpy()  # (N, M)
    sigma = out["sigma"].cpu().numpy()  # (N, M, 3, 2)
    exp_xy = out["expected_xy"].cpu().numpy()  # (N, 3, 2)
    top_idx = mode_probs.argmax(axis=-1)
    top1_xy = modes_xy[np.arange(len(samples)), top_idx]  # (N, 3, 2)

    tgt_xy = y_t.cpu().numpy()
    tgt_v = v_t.cpu().numpy() > 0.5

    b_pers = np.stack([baseline_persistence(s.history) for s in samples])
    b_cv = np.stack([baseline_constant_velocity(s.history) for s in samples])
    b_dcv = np.stack([baseline_damped_cv(s.history) for s in samples])
    b_ctrv = np.stack([baseline_constant_turn(s.history) for s in samples])

    def _score_single(pred: np.ndarray) -> dict[str, Any]:
        err = np.linalg.norm(pred - tgt_xy, axis=-1)  # (N, 3)
        per_h = {}
        all_e = []
        for hi, hs in enumerate(HORIZONS_S):
            m = tgt_v[:, hi]
            per_h[f"{hs:.1f}s"] = round(float(err[m, hi].mean()), 3) if m.any() else 0.0
            if m.any():
                all_e.append(err[m, hi])
        ade = round(float(np.concatenate(all_e).mean()), 3) if all_e else 0.0
        # Missed moving actor rate: actor actually moved >= moving_thresh at last valid horizon,
        # but prediction predicted < 0.35 * moving_thresh displacement.
        moving_mask = np.array([s.moving for s in samples], dtype=bool)
        if moving_mask.any():
            pred_disp = np.linalg.norm(pred[moving_mask], axis=-1).max(axis=-1)
            missed_pct = round(float((pred_disp < 0.35 * moving_thresh).mean()) * 100.0, 2)
        else:
            missed_pct = 0.0
        return {"ade": ade, "per_horizon": per_h, "missed_moving_pct": missed_pct}

    # minADE@3 across M=3 modes
    err_m = np.linalg.norm(modes_xy - tgt_xy[:, None], axis=-1)  # (N, M, 3)
    # Pick best mode per sample (standard multi-modal trajectory metric minADE_K)
    valid_f = tgt_v.astype(np.float32)
    mean_err_m = (err_m * valid_f[:, None]).sum(axis=-1) / np.maximum(valid_f.sum(axis=-1, keepdims=True), 1.0)
    best_m = mean_err_m.argmin(axis=-1)
    best_traj = modes_xy[np.arange(len(samples)), best_m]

    scores = {
        "persistence": _score_single(b_pers),
        "constant_velocity": _score_single(b_cv),
        "damped_cv_actor_tracker": _score_single(b_dcv),
        "constant_turn_ctrv": _score_single(b_ctrv),
        "learned_expected_mean": _score_single(exp_xy),
        "learned_top1_mode": _score_single(top1_xy),
        "learned_minADE_3modes": _score_single(best_traj),
    }

    # Per-regime breakdown (for synthetic scenarios or real visit types).
    regimes = sorted({s.scenario_type for s in samples})
    per_regime: dict[str, dict[str, float]] = {}
    for reg in regimes:
        rm = np.array([s.scenario_type == reg for s in samples], dtype=bool)
        if not rm.any():
            continue

        def _ade_on(pred: np.ndarray, mask: np.ndarray = rm) -> float:
            e = np.linalg.norm(pred[mask] - tgt_xy[mask], axis=-1)
            vm = tgt_v[mask]
            return round(float(e[vm].mean()), 3) if vm.any() else 0.0

        per_regime[reg] = {
            "count": int(rm.sum()),
            "persistence_ade": _ade_on(b_pers),
            "cv_ade": _ade_on(b_cv),
            "damped_cv_ade": _ade_on(b_dcv),
            "ctrv_ade": _ade_on(b_ctrv),
            "learned_expected_ade": _ade_on(exp_xy),
            "learned_minADE3": _ade_on(best_traj),
        }

    cal = compute_uncertainty_calibration(modes_xy, mode_probs, sigma, tgt_xy, tgt_v)
    # Deterministic CV Gaussian baseline calibration (isotropic fixed 1.0*t sigma for honest NLL/occupancy comparison).
    cv_sig = np.stack([np.full((len(samples), 1, 2), max(0.35, 0.8 * h), dtype=np.float32) for h in HORIZONS_S], axis=2)
    cal_cv = compute_uncertainty_calibration(
        b_cv[:, None], np.ones((len(samples), 1), dtype=np.float32), cv_sig, tgt_xy, tgt_v
    )

    occ_learned = rasterize_occupancy_iou(
        modes_xy,
        mode_probs,
        sigma,
        tgt_xy,
        tgt_v,
        cell_m=occ_cell_m,
        extent_m=occ_extent_m,
        actor_radius_m=occ_radius_m,
    )
    occ_cv = rasterize_occupancy_iou(
        b_cv[:, None],
        np.ones((len(samples), 1), dtype=np.float32),
        cv_sig,
        tgt_xy,
        tgt_v,
        cell_m=occ_cell_m,
        extent_m=occ_extent_m,
        actor_radius_m=occ_radius_m,
    )

    best_det_ade = min(
        scores["persistence"]["ade"],
        scores["constant_velocity"]["ade"],
        scores["damped_cv_actor_tracker"]["ade"],
        scores["constant_turn_ctrv"]["ade"],
    )
    return {
        "count": len(samples),
        "units": units,
        "counterfactual_camera_invariant_bit_exact": camera_invariant,
        "baselines_and_learned": scores,
        "strongest_deterministic_ade": best_det_ade,
        "learned_expected_reduction_pct": round(
            (best_det_ade - scores["learned_expected_mean"]["ade"]) / max(best_det_ade, 1e-6) * 100.0, 2
        ),
        "learned_minADE3_reduction_pct": round(
            (best_det_ade - scores["learned_minADE_3modes"]["ade"]) / max(best_det_ade, 1e-6) * 100.0, 2
        ),
        "per_regime": per_regime,
        "uncertainty_calibration_learned": cal,
        "uncertainty_calibration_cv_baseline": cal_cv,
        "occupancy_learned": occ_learned,
        "occupancy_cv_baseline": occ_cv,
        "_viz_arrays": (modes_xy, mode_probs, sigma, exp_xy, b_cv, b_ctrv, tgt_xy),
    }


def _plot_synthetic_regimes_panel(
    samples: list[ForecastSample],
    viz: tuple[np.ndarray, ...],
    out_path: Path,
) -> None:
    """Render 1x5 top-down trajectory & uncertainty fan comparison across all 5 synthetic regimes."""
    modes_xy, mode_probs, sigma, exp_xy, b_cv, b_ctrv, tgt_xy = viz
    regimes = ("straight_cruise", "braking_to_stop", "curved_turn", "lane_change", "ambiguous_yield_or_go")
    tile_w, tile_h = 300, 300
    pad = 10
    header_h = 46
    canvas = Image.new("RGB", (pad * 6 + tile_w * 5, header_h + tile_h + pad * 2 + 24), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 6),
        "Cycle E Synthetic Metric Forecasting (0.5s, 1.0s, 2.5s) — Explicitly Synthetic / Illustrative",
        fill=(240, 244, 250),
    )
    draw.text(
        (pad, 24),
        "White=Past | Green=GT Future | Red=CV baseline | Yellow=CTRV | Cyan/Blue/Orange=M=3 Learned Modes (90% ellipses)",
        fill=(175, 190, 210),
    )

    mode_cols = [(64, 212, 255), (120, 150, 255), (255, 170, 64)]

    for ri, reg in enumerate(regimes):
        idxs = [i for i, s in enumerate(samples) if s.scenario_type == reg]
        if not idxs:
            continue
        # Pick a clear moving showcase example from this regime.
        pick = idxs[min(3, len(idxs) - 1)]
        s = samples[pick]
        x0 = pad + ri * (tile_w + pad)
        y0 = header_h + pad
        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(24, 28, 36), outline=(54, 62, 78))

        # Fit view extent cleanly around past + ground truth + predictions.
        past_pts = s.history[s.history[:, 9] > 0.5, :2]
        all_pts = np.vstack([past_pts, np.zeros((1, 2)), tgt_xy[pick], b_cv[pick], modes_xy[pick].reshape(-1, 2)])
        span = max(3.5, float(np.abs(all_pts).max()) * 1.25)
        cx, cy = x0 + tile_w * 0.5, y0 + tile_h * 0.5
        sc = (tile_w * 0.44) / span

        def to_px(pt: np.ndarray, ox: float = cx, oy: float = cy, scale: float = sc) -> tuple[float, float]:
            return (ox + float(pt[0]) * scale, oy - float(pt[1]) * scale)

        # Grid crosshair at current actor pose (0, 0)
        draw.line([(x0, cy), (x0 + tile_w, cy)], fill=(38, 44, 56), width=1)
        draw.line([(cx, y0), (cx, y0 + tile_h)], fill=(38, 44, 56), width=1)

        # Past causal history (white)
        p_px = [to_px(p) for p in past_pts]
        if len(p_px) >= 2:
            draw.line(p_px, fill=(225, 230, 240), width=2)

        # Baselines: CV (red) and CTRV (yellow)
        draw.line([to_px(np.zeros(2))] + [to_px(p) for p in b_cv[pick]], fill=(235, 85, 85), width=2)
        draw.line([to_px(np.zeros(2))] + [to_px(p) for p in b_ctrv[pick]], fill=(230, 200, 65), width=2)

        # M=3 learned modes + 90% uncertainty ellipses at 2.5 s
        for mi in range(3):
            col = mode_cols[mi]
            prob = float(mode_probs[pick, mi])
            w_line = 3 if prob >= 0.35 else 1
            pts_m = [to_px(np.zeros(2))] + [to_px(p) for p in modes_xy[pick, mi]]
            draw.line(pts_m, fill=col, width=w_line)
            # 90% uncertainty ellipse at t=2.5s (sqrt(4.605) ~= 2.15 sigma)
            ex_c, ey_c = pts_m[-1]
            rx = max(2.0, float(sigma[pick, mi, -1, 0]) * 2.15 * sc)
            ry = max(2.0, float(sigma[pick, mi, -1, 1]) * 2.15 * sc)
            draw.ellipse([ex_c - rx, ey_c - ry, ex_c + rx, ey_c + ry], outline=col, width=1)

        # Ground-truth future (bright green dots + line)
        gt_pts = [to_px(np.zeros(2))] + [to_px(p) for p in tgt_xy[pick]]
        draw.line(gt_pts, fill=(65, 240, 120), width=3)
        for px_g, py_g in gt_pts[1:]:
            draw.ellipse([px_g - 4, py_g - 4, px_g + 4, py_g + 4], fill=(65, 240, 120))

        probs_txt = "/".join(f"{p:.2f}" for p in sorted(mode_probs[pick], reverse=True))
        cv_e = float(np.linalg.norm(b_cv[pick] - tgt_xy[pick], axis=-1).mean())
        min_e = float(np.linalg.norm(modes_xy[pick] - tgt_xy[pick][None], axis=-1).mean(axis=-1).min())
        draw.text((x0 + 6, y0 + 6), f"{reg}", fill=(240, 244, 250))
        draw.text((x0 + 6, y0 + tile_h - 32), f"CV={cv_e:.2f}m | min3={min_e:.2f}m", fill=(210, 222, 240))
        draw.text((x0 + 6, y0 + tile_h - 16), f"p={probs_txt} (scale +/-{span:.1f}m)", fill=(165, 180, 200))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def extract_real_video_tracks(
    video_path: Path,
    visit_name: str,
    *,
    predict_depth: Any,
    detect_raw: Any,
    feature_backend: Any,
    sample_hz: float = 5.0,
    max_duration_s: float = 28.0,
    hfov_deg: float = 75.0,
) -> tuple[list[ForecastSample], list[ForecastSample]]:
    """Run causal ActorTracker on a real video and collect (image_px_samples, tracker_world_samples)."""
    import subprocess

    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    vw, vh = int(st["width"]), int(st["height"])
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / max(den, 1)
    nb = int(st["nb_frames"]) if st.get("nb_frames", "").isdigit() else int(round(float(st["duration"]) * fps))
    dur = min(max_duration_s, nb / max(fps, 1.0))
    n_steps = max(10, int(math.floor(dur * sample_hz)))
    fidxs = sorted({min(nb - 1, int(round((i / sample_hz) * fps))) for i in range(n_steps)})
    if len(fidxs) < 20 or fps < 10.0:
        fidxs = list(range(nb))

    if vw >= vh:
        w, h = 384, max(64, int(round(384 * vh / vw / 8.0)) * 8)
    else:
        h, w = 384, max(64, int(round(384 * vw / vh / 8.0)) * 8)
    rgbs, found = splat_dataset.frames_at(video_path, np.asarray(fidxs, dtype=int), (w, h))
    assert found.all()

    vo = VisualOdometry(backend=feature_backend)
    tracker = ActorTracker()

    # Track histories keyed by (segment_id, track_id): list of (t, px_x, px_y, wx, wz, is_veh, is_per, ego_spd, ego_yr)
    seg_id = 0
    tracks: dict[tuple[int, int], list[tuple[float, float, float, float, float, bool, bool, float, float]]] = {}
    prev_t: float | None = None

    for fid, rgb in zip(fidxs, rgbs, strict=True):
        t_s = float(fid) / max(fps, 1.0)
        raw_d = predict_depth(rgb).astype(np.float32)
        raw_det = detect_raw(rgb)
        prelim, dyn = extract_observations(raw_det, rgb, raw_d, hfov_deg)
        odom = vo.step(rgb, raw_d, dyn, hfov_deg, t_s)
        if odom.reset:
            tracker.reset()
            seg_id += 1
            prev_t = None
        obs = rescale_observations(prelim, float(odom.depth_scale), w, h, hfov_deg)
        dt = max(0.05, t_s - prev_t) if prev_t is not None else (1.0 / sample_hz)
        prev_t = t_s
        actors = tracker.update(
            obs, odom.c2w_gl, odom.ground_y, dt, ego_speed_mps=odom.speed_mps, ego_yaw_rate_rps=odom.yaw_rate_rps
        )
        for a in actors:
            if not a.get("dynamic", False):
                continue
            bx = a["box"]
            cx_px = 0.5 * (bx[0] + bx[2]) * w
            cy_px = 0.5 * (bx[1] + bx[3]) * h
            pos_w = a["position"]
            lbl = a["label"]
            is_per = lbl == "person"
            is_veh = lbl in ("car", "truck", "bus", "motorcycle", "bicycle")
            tracks.setdefault((seg_id, int(a["id"])), []).append(
                (
                    t_s,
                    cx_px,
                    cy_px,
                    float(pos_w[0]),
                    float(pos_w[2]),
                    is_veh,
                    is_per,
                    float(odom.speed_mps),
                    float(odom.yaw_rate_rps),
                )
            )

    px_samples: list[ForecastSample] = []
    world_samples: list[ForecastSample] = []
    for (_seg, _tid), seq in tracks.items():
        if len(seq) < 6:
            continue
        ts_arr = np.array([r[0] for r in seq], dtype=np.float64)
        px_arr = np.array([[r[1], r[2]] for r in seq], dtype=np.float64)
        w_arr = np.array([[r[3], r[4]] for r in seq], dtype=np.float64)
        for idx in range(3, len(seq) - 2):
            t_now = ts_arr[idx]
            fut_px = np.zeros((3, 2), dtype=np.float32)
            fut_w = np.zeros((3, 2), dtype=np.float32)
            fut_ok = np.zeros(3, dtype=bool)
            for hi, h_s in enumerate(HORIZONS_S):
                # Match nearest later observation within +/- 0.16 s of target horizon (strictly future > t_now).
                cands = [j for j in range(idx + 1, len(seq)) if abs((ts_arr[j] - t_now) - h_s) <= 0.18]
                if cands:
                    j_best = min(cands, key=lambda j: abs((ts_arr[j] - t_now) - h_s))
                    fut_px[hi] = (px_arr[j_best] - px_arr[idx]).astype(np.float32)
                    fut_w[hi] = (w_arr[j_best] - w_arr[idx]).astype(np.float32)
                    fut_ok[hi] = True
            if not fut_ok.any():
                continue
            r = seq[idx]
            # Scale image pixels to normalized [0..10] scale (1 unit = 38.4 px) so model scales match metric range cleanly,
            # while reporting final errors back in exact pixels!
            scale_px = 1.0 / 20.0
            h_px, c_px = build_causal_history_features(
                px_arr[: idx + 1] * scale_px,
                ts_arr[: idx + 1],
                is_vehicle=r[5],
                is_person=r[6],
                ego_speed=r[7],
                ego_yaw_rate=r[8],
            )
            px_samples.append(
                ForecastSample(
                    history=h_px,
                    context=c_px,
                    future_xy=fut_px * scale_px,
                    future_valid=fut_ok,
                    moving=float(np.linalg.norm(fut_px[fut_ok], axis=-1).max()) >= 8.0,
                    units="scaled_px_x20",
                    synthetic=False,
                    scenario_type=visit_name,
                )
            )
            h_w, c_w = build_causal_history_features(
                w_arr[: idx + 1],
                ts_arr[: idx + 1],
                is_vehicle=r[5],
                is_person=r[6],
                ego_speed=r[7],
                ego_yaw_rate=r[8],
            )
            world_samples.append(
                ForecastSample(
                    history=h_w,
                    context=c_w,
                    future_xy=fut_w,
                    future_valid=fut_ok,
                    moving=float(np.linalg.norm(fut_w[fut_ok], axis=-1).max()) >= 0.5,
                    units="monocular_tracker_metres",
                    synthetic=False,
                    scenario_type=visit_name,
                )
            )
    return px_samples, world_samples


@torch.no_grad()
def benchmark_forecaster_latency(
    model: MultiModalMotionForecaster,
    device: torch.device,
    *,
    batch_actors: int = 24,
    warmup: int = 40,
    iters: int = 300,
) -> dict[str, Any]:
    model.eval()
    h = torch.randn((batch_actors, 6, 10), device=device)
    c = torch.randn((batch_actors, 6), device=device)
    times = []
    for i in range(warmup + iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(h, c)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            times.append(dt)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_actors": batch_actors,
        "p50_ms": round(float(np.quantile(arr, 0.50)), 3),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle E motion forecasting & counterfactual benchmark.")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cycle E motion forecasting pilot on {device}", flush=True)

    # --- 1. EXPLICITLY SYNTHETIC METRIC BENCHMARK (KNOWN GROUND TRUTH IN METRES) ---
    s_train = generate_synthetic_traffic_scenarios(1800, seed=101)
    s_val = generate_synthetic_traffic_scenarios(300, seed=202)
    s_test = generate_synthetic_traffic_scenarios(600, seed=303)

    synth_model, synth_train_info = train_forecaster(
        s_train, s_val, device, ckpt_out=CKPT_SYNTH, epochs=args.epochs, hidden=96, seed=42
    )
    synth_eval = evaluate_forecaster(synth_model, s_test, device, units="metres")
    synth_viz = synth_eval.pop("_viz_arrays")
    synth_shot = SHOTS_DIR / "forecast_synthetic_regimes.png"
    _plot_synthetic_regimes_panel(s_test, synth_viz, synth_shot)
    print(
        f"[synth-forecast] strongest_det={synth_eval['strongest_deterministic_ade']:.3f}m | "
        f"expected={synth_eval['baselines_and_learned']['learned_expected_mean']['ade']:.3f}m ({synth_eval['learned_expected_reduction_pct']:+.1f}%) | "
        f"minADE3={synth_eval['baselines_and_learned']['learned_minADE_3modes']['ade']:.3f}m ({synth_eval['learned_minADE3_reduction_pct']:+.1f}%) | "
        f"cam_invariant={synth_eval['counterfactual_camera_invariant_bit_exact']}",
        flush=True,
    )

    # --- 2. REAL-VIDEO CAUSAL TRACK FORECASTING (IMAGE-SPACE PX + EXPLICITLY LABELED MONOCULAR TRACKER COORDS) ---
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    warm_pnp()
    predict_depth = load_fast_depth_model(device, depth_model="large", use_adapter=True)  # CC BY-NC 4.0: evaluation
    detect_raw = load_raw_detector(device)
    feat_backend = LearnedFeatureBackend(device=device)

    front_px, front_w = extract_real_video_tracks(
        ROOT / "exports" / "street-view" / "front-camera.mp4",
        "front_street",
        predict_depth=predict_depth,
        detect_raw=detect_raw,
        feature_backend=feat_backend,
        sample_hz=5.0,
        max_duration_s=27.5,
        hfov_deg=78.0,
    )
    concourse_px, concourse_w = extract_real_video_tracks(
        recording("DAYCUBE_EVAL_WALK") / "video.mp4",
        "real_concourse",
        predict_depth=predict_depth,
        detect_raw=detect_raw,
        feature_backend=feat_backend,
        sample_hz=5.0,
        max_duration_s=23.4,
        hfov_deg=65.0,
    )
    vlog_px, vlog_w = extract_real_video_tracks(
        recording("DAYCUBE_EVAL_VLOG"),
        "vlog_mixed",
        predict_depth=predict_depth,
        detect_raw=detect_raw,
        feature_backend=feat_backend,
        sample_hz=5.0,
        max_duration_s=40.0,
        hfov_deg=70.0,
    )
    print(
        f"[real-tracks] extracted causal samples: front_street={len(front_px)}, "
        f"real_concourse={len(concourse_px)}, vlog_mixed={len(vlog_px)}",
        flush=True,
    )

    # Strict visit-level split across the two real 30 fps videos (front_street, vlog_mixed):
    # train strictly on one real video and test unseen on the other, in both directions!
    real_px_report: dict[str, Any] = {
        "counts": {"front_street": len(front_px), "vlog_mixed": len(vlog_px), "real_concourse": len(concourse_px)},
        "folds": {},
    }
    px_scale = 20.0
    fold_gains_exp: list[float] = []
    fold_gains_min3: list[float] = []
    for fold_name, tr_list, te_list, ckpt_f in [
        ("train_front_test_vlog", front_px, vlog_px, CKPT_REAL_PX),
        ("train_vlog_test_front", vlog_px, front_px, None),
    ]:
        if len(tr_list) < 20 or len(te_list) < 20:
            continue
        split = max(8, int(round(len(tr_list) * 0.8)))
        m_px, t_px = train_forecaster(
            tr_list[:split],
            tr_list[split:],
            device,
            ckpt_out=ckpt_f,
            epochs=50,
            batch_size=32,
            hidden=64,
            seed=7,
        )
        ev_px = evaluate_forecaster(
            m_px,
            te_list,
            device,
            units="pixels_div_20",
            moving_thresh=0.4,
            occ_cell_m=0.5,
            occ_extent_m=12.0,
            occ_radius_m=0.75,
        )
        ev_px.pop("_viz_arrays")
        px_summary = {
            k_name: {
                "ade_px": round(vals["ade"] * px_scale, 2),
                "per_horizon_px": {hk: round(hv * px_scale, 2) for hk, hv in vals["per_horizon"].items()},
                "missed_moving_pct": vals["missed_moving_pct"],
            }
            for k_name, vals in ev_px["baselines_and_learned"].items()
        }
        fold_gains_exp.append(ev_px["learned_expected_reduction_pct"])
        fold_gains_min3.append(ev_px["learned_minADE3_reduction_pct"])
        real_px_report["folds"][fold_name] = {
            "train_count": len(tr_list),
            "test_count": len(te_list),
            "training": t_px,
            "image_space_px_scores": px_summary,
            "strongest_deterministic_ade_px": round(ev_px["strongest_deterministic_ade"] * px_scale, 2),
            "learned_expected_reduction_pct": ev_px["learned_expected_reduction_pct"],
            "learned_minADE3_reduction_pct": ev_px["learned_minADE3_reduction_pct"],
            "uncertainty_calibration": ev_px["uncertainty_calibration_learned"],
            "uncertainty_calibration_cv_baseline": ev_px["uncertainty_calibration_cv_baseline"],
        }
        print(
            f"[real-px-forecast] {fold_name:24s} strongest_det={round(ev_px['strongest_deterministic_ade'] * px_scale, 1):5.1f}px | "
            f"expected={px_summary['learned_expected_mean']['ade_px']:5.1f}px ({ev_px['learned_expected_reduction_pct']:+5.1f}%) | "
            f"minADE3={px_summary['learned_minADE_3modes']['ade_px']:5.1f}px ({ev_px['learned_minADE3_reduction_pct']:+5.1f}%)",
            flush=True,
        )
    real_px_report["mean_expected_reduction_pct"] = round(float(np.mean(fold_gains_exp)), 2) if fold_gains_exp else 0.0
    real_px_report["mean_minADE3_reduction_pct"] = round(float(np.mean(fold_gains_min3)), 2) if fold_gains_min3 else 0.0

    # Zero-shot evaluation of the synthetic metric model on real monocular tracker coordinates (explicitly non-LiDAR!).
    all_real_w = front_w + concourse_w + vlog_w
    real_w_eval = None
    if len(all_real_w) >= 8:
        real_w_eval = evaluate_forecaster(synth_model, all_real_w, device, units="monocular_tracker_metres_non_lidar")
        real_w_eval.pop("_viz_arrays")
        print(
            f"[real-world-zeroshot] n={len(all_real_w)} strongest_det={real_w_eval['strongest_deterministic_ade']:.2f}m | "
            f"expected={real_w_eval['baselines_and_learned']['learned_expected_mean']['ade']:.2f}m ({real_w_eval['learned_expected_reduction_pct']:+.1f}%) | "
            f"minADE3={real_w_eval['baselines_and_learned']['learned_minADE_3modes']['ade']:.2f}m ({real_w_eval['learned_minADE3_reduction_pct']:+.1f}%)",
            flush=True,
        )

    latency = benchmark_forecaster_latency(synth_model, device)
    synth_passed = (
        synth_eval["learned_expected_reduction_pct"] > 0.0
        and synth_eval["learned_minADE3_reduction_pct"] > 0.0
        and synth_eval["counterfactual_camera_invariant_bit_exact"]
    )
    real_px_passed = bool(
        real_px_report.get("mean_expected_reduction_pct", -1.0) > 0.0
        and real_px_report.get("mean_minADE3_reduction_pct", -1.0) > 0.0
    )

    report = {
        "cycle": "E-forecast",
        "provenance_contract": {
            "synthetic": True,
            "factual_evidence": False,
            "note": "All predicted rollouts and counterfactuals are illustrative hypotheses, separate from factual playback.",
        },
        "latency_rtx5070": latency,
        "synthetic_metric_benchmark": {
            "synthetic": True,
            "scored_separately": True,
            "training": synth_train_info,
            "evaluation": synth_eval,
            "shot": str(synth_shot.relative_to(ROOT)).replace("\\", "/"),
        },
        "real_video_image_space_benchmark": real_px_report,
        "real_video_monocular_tracker_zeroshot": {
            "note": "Monocular DAV2-LoRA tracker coordinates (NOT LiDAR metric ground truth); zero-shot transfer of synthetic model.",
            "evaluation": real_w_eval,
        },
        "gate_summary": {
            "synthetic_beats_all_motion_baselines": synth_passed,
            "real_image_space_beats_all_motion_baselines": real_px_passed,
            "counterfactual_camera_invariant": synth_eval["counterfactual_camera_invariant_bit_exact"],
            "latency_p95_ms_24_actors": latency["p95_ms"],
            "recommendation": (
                "promote_learned_forecaster_behind_illustrative_hypothesis_overlay"
                if (synth_passed and real_px_passed)
                else "keep_separate_experimental_forecaster_until_more_real_tracks_collected"
            ),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote Cycle E forecast report -> {REPORT_PATH}", flush=True)
    print(json.dumps(report["gate_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
