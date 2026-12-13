from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_forecaster import (  # noqa: E402
    HORIZONS_S,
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


def test_deterministic_baselines_and_counterfactual_camera_invariance() -> None:
    times = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    # Straight motion at 4 m/s along +X
    pos = np.column_stack([times * 4.0, np.zeros_like(times)])
    hist, ctx = build_causal_history_features(pos, times, is_vehicle=True)

    p = baseline_persistence(hist)
    cv = baseline_constant_velocity(hist)
    dcv = baseline_damped_cv(hist)
    ctrv = baseline_constant_turn(hist)

    assert np.allclose(p, 0.0)
    assert np.allclose(cv[:, 0], [4.0 * h for h in HORIZONS_S], atol=0.05)
    assert float(dcv[-1, 0]) < float(cv[-1, 0])  # damped CV stays strictly below linear CV
    assert np.allclose(ctrv, cv, atol=0.05)

    # Counterfactual camera separation: changing the virtual camera offset must produce bit-identical
    # actor trajectory predictions (the user's camera viewpoint never moves actors!).
    model = MultiModalMotionForecaster(hidden=32).eval()
    ht = torch.from_numpy(hist)[None]
    ct = torch.from_numpy(ctx)[None]
    with torch.no_grad():
        out_a = model(ht, ct, virtual_camera_offset=torch.tensor([[0.0, 0.0, 0.0]]))
        out_b = model(ht, ct, virtual_camera_offset=torch.tensor([[5.0, 6.0, -4.0]]))
    assert torch.equal(out_a["modes_xy"], out_b["modes_xy"])
    assert torch.equal(out_a["mode_probs"], out_b["mode_probs"])
    assert torch.equal(out_a["sigma"], out_b["sigma"])


def test_multimodal_forecaster_trains_on_synthetic_scenarios_and_calibrates() -> None:
    torch.manual_seed(0)
    samples = generate_synthetic_traffic_scenarios(120, seed=1)
    assert all(s.synthetic and s.units == "metres" for s in samples)

    hist = torch.from_numpy(np.stack([s.history for s in samples]))
    ctx = torch.from_numpy(np.stack([s.context for s in samples]))
    fut = torch.from_numpy(np.stack([s.future_xy for s in samples]))
    val = torch.from_numpy(np.stack([s.future_valid for s in samples]).astype(np.float32))

    model = MultiModalMotionForecaster(hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        out = model(hist, ctx)
        loss, _ = compute_forecast_loss(out, fut, val)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]

    with torch.no_grad():
        out = model(hist, ctx)
    cal = compute_uncertainty_calibration(
        out["modes_xy"].numpy(),
        out["mode_probs"].numpy(),
        out["sigma"].numpy(),
        fut.numpy(),
        val.numpy() > 0.5,
    )
    assert "0.5s" in cal and "1.0s" in cal and "2.5s" in cal
    occ = rasterize_occupancy_iou(
        out["modes_xy"].numpy(),
        out["mode_probs"].numpy(),
        out["sigma"].numpy(),
        fut.numpy(),
        val.numpy() > 0.5,
    )
    assert occ["occ_brier_0.5s"] >= 0.0 and occ["occ_iou_0.5s"] >= 0.0
