"""Tiny CPU fixtures for the offline replay error audit."""

import pytest
import torch
from audit_world_error import measure


def example() -> dict[str, torch.Tensor | float]:
    rgb = torch.ones((3, 8, 8))
    mask = torch.ones((1, 8, 8), dtype=torch.bool)
    mask[:, :, 4:] = False
    return {
        "target_rgb": torch.zeros_like(rgb),
        "nearest_copy_rgb": torch.zeros_like(rgb),
        "past_rgb": rgb,
        "past_covered": mask,
        "fill_rgb": rgb.clone(),
        "fill_covered": mask.clone(),
        "max_fut_dt": 0.5,
    }


def test_perfect_holes_preserve_the_other_half_of_the_error() -> None:
    stats = measure([example()], "fill")
    assert stats["perfect_holes_full_mae"] == 127.5
    assert stats["covered_error_share_pct"] == 50
    assert stats["full_anchor_mae"] == 255
    assert stats["nearest_copy_on_covered_mae"] == 0


def test_no_holes_or_error_does_not_invent_an_error_share() -> None:
    ex = example()
    ex["target_rgb"] = ex["past_rgb"]
    ex["past_covered"] = torch.ones((1, 8, 8), dtype=torch.bool)
    stats = measure([ex], "past")
    assert stats["hole_anchor_mae"] is None
    assert stats["covered_error_share_pct"] is None
    assert stats["perfect_holes_full_mae"] == 0


def test_reject_drift_and_late_frames() -> None:
    ex = example()
    ex["max_fut_dt"] = 0.501
    with pytest.raises(ValueError, match="500 ms"):
        measure([ex], "fill")
    ex = example()
    ex["fill_rgb"] = torch.zeros((3, 8, 8))
    with pytest.raises(ValueError, match="changed"):
        measure([ex], "fill")
