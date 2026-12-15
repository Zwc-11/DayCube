"""Measure how much replay error a perfect hole filler could remove on the Cycle D cache.

Offline CPU diagnostic. The target is used only for scoring. This is not an inference path.
Run with services/recon's Python from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "recon"))
from selective_completion import multiscale_normalized_fill  # noqa: E402

VISITS = (
    "nov27_concourse",
    "vlog_mixed",
    "sim_town_behind_gt",
    "sim_town_behind_dav2",
    "sim_town_above_gt",
    "sim_town_above_dav2",
)


def ratio(value: float, total: float) -> float | None:
    return round(value / total, 4) if total else None


@torch.inference_mode()
def measure(examples: Iterable[dict[str, Any]], policy: str) -> dict[str, Any]:
    """Pool absolute RGB errors by pixel, counting a missing region only when unsupported."""
    if policy not in ("past", "fill"):
        raise ValueError("Expected past or fill policy")
    frames = pixels = kept = 0
    covered_err = hole_err = copy_err = 0.0
    for ex in examples:
        rgb = ex[f"{policy}_rgb"].float()
        covered = ex[f"{policy}_covered"].bool()
        target = ex["target_rgb"].float()
        if rgb.shape != target.shape or rgb.shape[0] != 3 or covered.shape != rgb[:1].shape:
            raise ValueError("Expected aligned CHW RGB and single-channel coverage")
        if policy == "fill" and not 0 <= ex["max_fut_dt"] <= 0.500001:
            raise ValueError("Outside the 500 ms buffered protocol")
        if policy == "fill":
            past = ex["past_covered"].bool()
            if (past & ~covered).any() or not torch.equal(rgb[:, past[0]], ex["past_rgb"].float()[:, past[0]]):
                raise ValueError("Buffered input changed a past pixel")
        anchor = multiscale_normalized_fill(rgb[None], covered.float()[None])[0]
        error = (anchor - target).abs().mean(0) * 255
        copy = (ex["nearest_copy_rgb"].float() - target).abs().mean(0) * 255
        if not torch.isfinite(error).all() or not torch.isfinite(copy).all():
            raise ValueError("Non-finite image error")
        frames += 1
        pixels += covered.numel()
        kept += int(covered.sum())
        covered_err += error[covered[0]].sum(dtype=torch.float64).item()
        hole_err += error[~covered[0]].sum(dtype=torch.float64).item()
        copy_err += copy[covered[0]].sum(dtype=torch.float64).item()
    if not frames:
        raise ValueError("No examples to score")
    return {
        "frames": frames,
        "pixels": pixels,
        "covered_pct": ratio(100 * kept, pixels),
        "covered_mae": ratio(covered_err, kept),
        "hole_anchor_mae": ratio(hole_err, pixels - kept),
        "full_anchor_mae": ratio(covered_err + hole_err, pixels),
        "perfect_holes_full_mae": ratio(covered_err, pixels),
        "covered_error_share_pct": ratio(100 * covered_err, covered_err + hole_err),
        # The cached nearest copy can use lookahead. Only report it for the buffered policy.
        "nearest_copy_on_covered_mae": ratio(copy_err, kept) if policy == "fill" else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "selector-pilot" / "v1")
    parser.add_argument("--visits", nargs="+", choices=VISITS, default=VISITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for name in args.visits:
        info = manifest["visits"][name]
        path = args.cache / f"{name}.pt"
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        records = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if any(ex["visit"] != name for ex in records):
            raise ValueError(f"Mismatched visit in {path}")
        results[name] = {
            "synthetic": info["synthetic"],
            "split": info["split"],
            "cache_sha256": digest,
            "past": measure(records, "past"),
            "fill": measure(records, "fill"),
        }
        del records
    print(json.dumps({"torch": str(torch.__version__), "cache": manifest["version"], "visits": results}, indent=2))


if __name__ == "__main__":
    main()
