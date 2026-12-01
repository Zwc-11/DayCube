"""Lightweight, pure-PyTorch LoRA adapter utilities with lossless weight merging for zero-overhead inference.

Supports injecting low-rank adapters into any ``torch.nn.Linear`` layers (used for both
Depth Anything V2 ViT-Large and Wan2.1-VACE-1.3B Diffusion Transformer), saving compact adapter
checkpoints (plus optional extra unfrozen modules such as the DPT depth head), and merging adapters
into base weights at load time so live inference incurs zero latency or VRAM overhead.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Drop-in low-rank wrapper around a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Freeze base weights; keep LoRA matrices in float32 for stable optimizer updates under BF16 autocast.
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_a = nn.Parameter(
            torch.empty((self.rank, base.in_features), dtype=torch.float32, device=base.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, self.rank), dtype=torch.float32, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = self.dropout(x)
        delta = nn.functional.linear(nn.functional.linear(h.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return out + (delta * self.scale).to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Return the base ``nn.Linear`` with ``scale * (B @ A)`` folded directly into ``base.weight``."""
        delta = (self.lora_b @ self.lora_a) * self.scale
        self.base.weight.data.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        return self.base


def _set_submodule(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def inject_lora(
    model: nn.Module,
    *,
    target_suffixes: tuple[str, ...],
    name_filter: str | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    """Replace matching ``nn.Linear`` modules in-place with ``LoRALinear`` and return their dotted names."""
    matches: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name_filter and name_filter not in name:
            continue
        if any(name.endswith(sfx) for sfx in target_suffixes):
            matches.append((name, mod))
    injected: list[str] = []
    for name, mod in matches:
        _set_submodule(model, name, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
        injected.append(name)
    return injected


def lora_state_dict(model: nn.Module, extra_prefixes: tuple[str, ...] = ()) -> dict[str, torch.Tensor]:
    """Extract only LoRA A/B weights plus any explicitly unfrozen extra module prefixes (in BF16/FP32 CPU)."""
    out: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if ".lora_a" in name or ".lora_b" in name or any(name.startswith(p) for p in extra_prefixes):
            out[name] = param.detach().to(device="cpu", dtype=torch.float32)
    return out


def save_adapter(
    path: Path,
    model: nn.Module,
    *,
    config: dict[str, Any],
    extra_prefixes: tuple[str, ...] = (),
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Persist a compact adapter checkpoint with architecture metadata and validation metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "daycube-lora-v1",
        "config": config,
        "metrics": metrics or {},
        "state_dict": lora_state_dict(model, extra_prefixes=extra_prefixes),
    }
    torch.save(payload, path)
    return path


@torch.no_grad()
def load_and_merge_adapter(model: nn.Module, path: Path) -> dict[str, Any]:
    """Load a saved ``daycube-lora-v1`` checkpoint, fold all LoRA deltas into base weights, and restore extra heads."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "daycube-lora-v1":
        raise ValueError(f"Unsupported adapter format in {path}: {ckpt.get('format')!r}")
    cfg = ckpt["config"]
    state: dict[str, torch.Tensor] = ckpt["state_dict"]
    scale = float(cfg["alpha"]) / float(cfg["rank"])

    # Group LoRA A/B pairs by target module dotted path.
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    extra_params: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.endswith(".lora_a"):
            lora_pairs.setdefault(key[:-7], {})["a"] = tensor
        elif key.endswith(".lora_b"):
            lora_pairs.setdefault(key[:-7], {})["b"] = tensor
        else:
            extra_params[key] = tensor

    modules = dict(model.named_modules())
    merged_count = 0
    for mod_name, pair in lora_pairs.items():
        if "a" not in pair or "b" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {mod_name} in {path}")
        mod = modules.get(mod_name)
        if not isinstance(mod, nn.Linear):
            raise ValueError(f"Expected nn.Linear at {mod_name}, found {type(mod).__name__}")
        delta = (pair["b"].float() @ pair["a"].float()) * scale
        mod.weight.data.add_(delta.to(dtype=mod.weight.dtype, device=mod.weight.device))
        merged_count += 1

    if extra_params:
        params = dict(model.named_parameters())
        for key, tensor in extra_params.items():
            if key not in params:
                raise ValueError(f"Unexpected extra parameter {key} in {path}")
            params[key].data.copy_(tensor.to(dtype=params[key].dtype, device=params[key].device))

    return {
        "path": str(path),
        "config": cfg,
        "metrics": ckpt.get("metrics", {}),
        "merged_lora_layers": merged_count,
        "loaded_extra_params": len(extra_params),
    }
