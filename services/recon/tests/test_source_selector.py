from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_selector import (  # noqa: E402
    SELECTOR_IN_CHANNELS,
    SourceSelectorNet,
    augment_selector_batch,
    bootstrap_visit_ci,
    build_candidate_tensors,
    compute_calibration_metrics,
    compute_causal_support,
    compute_selector_loss,
    match_coverage_abstain_bias,
    project_candidate_to_target,
)


def _pinhole_k(w: int, h: int, hfov_deg: float = 70.0) -> torch.Tensor:
    f = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return torch.tensor([f, f, (w - 1) * 0.5, (h - 1) * 0.5], dtype=torch.float32)


def test_project_candidate_respects_zbuffer_occlusion_and_depth_jump_tearing() -> None:
    h, w = 48, 64
    k = _pinhole_k(w, h)
    c2w_src = torch.eye(4, dtype=torch.float32)
    c2w_tgt = torch.eye(4, dtype=torch.float32)
    c2w_tgt[0, 3] = 0.25  # small lateral shift right

    # Background blue wall at 8 m, foreground red pillar at 3 m in center.
    rgb = torch.zeros((3, h, w), dtype=torch.float32)
    rgb[2] = 0.9  # blue wall
    depth = torch.full((h, w), 8.0, dtype=torch.float32)
    rgb[:, 14:34, 24:40] = torch.tensor([0.95, 0.1, 0.1]).view(3, 1, 1)
    depth[14:34, 24:40] = 3.0

    proj = project_candidate_to_target(rgb, depth, c2w_src, k, c2w_tgt, k, (h, w), time_delta_s=-0.2)
    assert float(proj.valid.mean()) > 0.7
    red_pixels = (proj.rgb[0] > 0.7) & (proj.rgb[2] < 0.3) & (proj.valid[0] > 0.5)
    blue_pixels = (proj.rgb[2] > 0.7) & (proj.rgb[0] < 0.3) & (proj.valid[0] > 0.5)
    assert int(red_pixels.sum()) > 120
    assert int(blue_pixels.sum()) > 600
    assert float(proj.depth[0][red_pixels].median()) < 3.5
    assert float(proj.depth[0][blue_pixels].median()) > 7.5
    # Disoccluded shadow strip right beside the shifted pillar must remain uncovered (depth jump torn).
    assert int((proj.valid[0, 18:30, 36:44] < 0.5).sum()) >= 5


def test_causal_support_distinguishes_static_wall_from_transient_ghost() -> None:
    h, w = 48, 64
    k = _pinhole_k(w, h)
    c2w_0 = torch.eye(4, dtype=torch.float32)
    c2w_1 = torch.eye(4, dtype=torch.float32)
    c2w_1[0, 3] = 0.20

    # Source frame has static wall at 8 m + transient moving foreground ghost at 3 m in center.
    d_src = torch.full((h, w), 8.0, dtype=torch.float32)
    d_src[16:32, 24:40] = 3.0
    # Causal peer sees ONLY the static wall at 8 m (ghost moved away -> free-space contradiction!).
    d_peer = torch.full((h, w), 8.0, dtype=torch.float32)

    sup, con = compute_causal_support(d_src, c2w_0, k, [d_peer], [c2w_1], [k])
    assert float(sup[4:12, 10:50].mean()) >= 0.45
    assert float(con[4:12, 10:50].mean()) < 0.05
    assert float(con[18:30, 26:38].mean()) > 0.85
    assert float(sup[18:30, 26:38].mean()) < 0.1


def test_selector_net_preserves_past_pixels_bit_exact_in_gap_fill_mode_and_trains() -> None:
    h, w = 48, 64
    k = _pinhole_k(w, h)
    eye = torch.eye(4, dtype=torch.float32)
    tgt_rgb = torch.full((3, h, w), 0.5, dtype=torch.float32)

    d_left = torch.zeros((h, w), dtype=torch.float32)
    d_left[:, :32] = 6.0
    rgb_left = torch.full((3, h, w), 0.5, dtype=torch.float32)
    c_past = project_candidate_to_target(rgb_left, d_left, eye, k, eye, k, (h, w), time_delta_s=-0.2)

    d_full = torch.full((h, w), 6.0, dtype=torch.float32)
    c_good_fut = project_candidate_to_target(tgt_rgb, d_full, eye, k, eye, k, (h, w), time_delta_s=0.3)
    rgb_bad = torch.zeros((3, h, w), dtype=torch.float32)
    rgb_bad[0] = 1.0
    c_bad_fut = project_candidate_to_target(
        rgb_bad, d_full, eye, k, eye, k, (h, w), dynamic_src=torch.ones((h, w)), time_delta_s=0.4
    )

    packed = build_candidate_tensors([c_past, c_good_fut, c_bad_fut], max_candidates=8, low_res=(24, 32))
    assert packed["features"].shape == (8, SELECTOR_IN_CHANNELS, 24, 32)
    # Channel 9 is non-negative |dt|/1.5 (symmetric for past & future), channel 10 is is_future flag.
    assert float(packed["features"][0, 9].max()) > 0.0
    assert float(packed["features"][0, 10].max()) == 0.0
    assert float(packed["features"][1, 9].max()) > 0.0
    assert float(packed["features"][1, 10].max()) == 1.0

    model = SourceSelectorNet(in_channels=SELECTOR_IN_CHANNELS, hidden=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    feat = packed["features"][None]
    c_rgb = packed["cand_rgb"][None]
    c_val = packed["cand_valid"][None]
    p_rgb = packed["past_rgb"][None]
    p_cov = packed["past_covered"][None]
    v_low = feat[:, :, 0:1]

    losses = []
    for _ in range(8):
        opt.zero_grad()
        lk, lu, lr_l, rk = model(feat, v_low)
        out = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, p_rgb, p_cov)
        loss, _ = compute_selector_loss(out, tgt_rgb[None], c_rgb, c_val, p_cov)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    with torch.no_grad():
        lk, lu, lr_l, rk = model(feat, v_low)
        out = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, p_rgb, p_cov)
    past_m = p_cov[0, 0] > 0.5
    assert torch.equal(out["gap_fill_rgb"][0][:, past_m], p_rgb[0][:, past_m])

    af, ar, av = augment_selector_batch(feat, c_rgb, c_val, drop_prob=1.0, corrupt_prob=1.0, depth_noise_prob=1.0)
    assert af.shape == feat.shape and ar.shape == c_rgb.shape and av.shape == c_val.shape


def test_calibration_bootstrap_and_matched_coverage_helpers() -> None:
    rel = np.array([0.1, 0.2, 0.8, 0.9])
    cor = np.array([0.0, 0.0, 1.0, 1.0])
    cal = compute_calibration_metrics(rel, cor)
    assert cal["ece"] < 0.2 and cal["brier"] < 0.05

    ci = bootstrap_visit_ci([10.0, 12.0, 14.0], n_boot=500, seed=42)
    assert ci["ci95_lo"] <= ci["mean"] <= ci["ci95_hi"]

    u = np.array([[0.9, 0.1, 0.4], [0.2, 0.8, 0.3]])
    valid = np.array([[True, True, True], [True, False, True]])
    _, keep = match_coverage_abstain_bias(u, valid, target_accept_count=3)
    assert int(keep.sum()) == 3
    assert keep[0, 1] and keep[1, 0] and keep[1, 2]
