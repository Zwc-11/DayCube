from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lora import inject_lora, load_and_merge_adapter, save_adapter  # noqa: E402
from street_objects import (  # noqa: E402
    CLASS_CENTER_OFFSET_M,
    RawDetection,
    extract_observations,
)


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(16, 16)
        self.attn.v_proj = nn.Linear(16, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.attn.q_proj(x) + self.attn.v_proj(x))


def test_lora_save_and_merge_is_mathematically_lossless(tmp_path: Path) -> None:
    """Merged LoRA weights must reproduce the exact adapter-wrapped forward pass with zero extra layers."""
    torch.manual_seed(0)
    base_model = _TinyNet()
    # Clone exact initial weights for a clean load-and-merge target.
    merged_model = _TinyNet()
    merged_model.load_state_dict(base_model.state_dict())

    injected = inject_lora(base_model, target_suffixes=("q_proj", "v_proj"), rank=4, alpha=8.0)
    assert injected == ["attn.q_proj", "attn.v_proj"]

    # Give non-zero B weights & updated head so both LoRA merge and extra head restoration are exercised.
    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if ".lora_b" in name:
                param.fill_(0.15)
            elif name.startswith("head."):
                param.add_(0.25)

    adapter_path = tmp_path / "tiny-lora.pt"
    save_adapter(
        adapter_path,
        base_model,
        config={"rank": 4, "alpha": 8.0},
        extra_prefixes=("head.",),
        metrics={"test_loss": 0.01},
    )

    info = load_and_merge_adapter(merged_model, adapter_path)
    assert info["merged_lora_layers"] == 2
    assert info["loaded_extra_params"] == 2
    assert isinstance(merged_model.attn.q_proj, nn.Linear)

    x = torch.randn(5, 16)
    with torch.no_grad():
        y_wrapped = base_model(x)
        y_merged = merged_model(x)
    assert torch.allclose(y_wrapped, y_merged, atol=1e-5)


def test_mask_rcnn_silhouettes_exclude_box_corners_and_offset_car_center() -> None:
    """Pixel-exact masks keep road corners out of dynamic_mask and shift car XZ from bumper to 3D center."""
    h, w = 100, 160
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 25.0, dtype=np.float32)  # deeper background road/wall
    # Car silhouette sits in a tight diamond/inner region inside a larger 2D box.
    inst = np.zeros((1, h, w), dtype=bool)
    inst[0, 42:68, 66:94] = True
    depth[inst[0]] = 10.0  # rear bumper at 10 m
    rgb[inst[0]] = (200, 40, 40)

    raw = RawDetection(
        boxes=np.array([[56.0, 34.0, 104.0, 74.0]], dtype=np.float32),
        scores=np.array([0.92], dtype=np.float32),
        labels=["car"],
        masks=inst,
    )
    obs, dyn = extract_observations(raw, rgb, depth, hfov_deg=75.0, mask_dilate_px=0)
    assert len(obs) == 1
    # Top-left corner of the 2D box (58, 36) is background and must NOT be gated as dynamic.
    assert not dyn[36, 58]
    assert dyn[55, 80]
    # Center depth is shifted back from 10.0 m bumper by CLASS_CENTER_OFFSET_M["car"] while Y uses surface depth.
    expected_center = 10.0 + CLASS_CENTER_OFFSET_M["car"]
    assert obs[0].depth_m is not None
    assert abs(obs[0].depth_m - expected_center) < 1e-3
    assert obs[0].cam_xyz is not None
    assert abs(-obs[0].cam_xyz[2] - expected_center) < 1e-3
