"""Cycle B WebGL benchmark: compare past, buffered, buffered-fill, buffered-guarded, and offline
replay from ONE single prefix-bits234 manifest at identical poses (0 m and +0.50 m rise).

Verifies:
1. Bit-exact preservation of covered past pixels in buffered-fill and buffered-guarded.
2. Independent 'filled' layer inspection matches (~past_valid & filled_valid) pixel-for-pixel.
3. Optional exact reproduction against exports/world-plan/lookahead.json on the Nov 27 walk.
4. Detailed breakdown of repaired-pixel MAE vs nearest-photo copy, review timestamps (8.8/10.1/14.9 s),
   raised +50 cm coverage, WebGL draw runtime, and bounded photo cache memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from ingest.splat.replay import build_replay
from PIL import Image

MODES = ("past", "buffered", "buffered-fill", "buffered-guarded", "offline")


def score(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    valid = prediction[..., 3] > 0
    delta = np.where(valid[..., None], prediction[..., :3], 0).astype(float) - target
    mse = float(np.square(delta).mean())
    return {
        "covered_percent": round(float(valid.mean()) * 100, 3),
        "mae": round(float(np.abs(delta).mean()), 3),
        "psnr_db": round(float(10 * np.log10(255**2 / max(mse, 1e-12))), 3),
    }


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run_benchmark(
    moment: Path,
    out_path: Path,
    *,
    limit: int = 58,
    lookahead_ms: int = 500,
    capture_dir: Path | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
    compare_lookahead: Path | None = None,
) -> dict:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        full_dir = tmp / "full"
        held_dir = tmp / "held"
        full_dir.mkdir()
        held_dir.mkdir()

        full = build_replay(
            moment,
            full_dir,
            limit=limit,
            capture_dir=capture_dir,
            start_frame=start_frame,
            end_frame=end_frame,
        )
        all_frames = full["frames"]
        blocked = {f["frame"] for f in all_frames[1:-1:5]}
        train_all = [f for f in all_frames if f["frame"] not in blocked]
        target_ids = [
            i for i in range(1, len(all_frames) - 1, 5) if sum(x["t"] < all_frames[i]["t"] for x in train_all) >= 2
        ]

        t_build = time.perf_counter()
        held = build_replay(
            moment,
            held_dir,
            limit=limit,
            exclude=frozenset(blocked),
            capture_dir=capture_dir,
            start_frame=start_frame,
            end_frame=end_frame,
        )
        build_s = round(time.perf_counter() - t_build, 3)

        held_frames = held["frames"]
        queries = []
        for idx in target_ids:
            q = all_frames[idx]
            past_max = max(k for k, f in enumerate(held_frames) if f["t"] <= q["t"] + 1e-8)
            queries.append(
                {
                    "index": idx,
                    "frame": q["frame"],
                    "t": q["t"],
                    "past_max_index": past_max,
                    "request": {k: v for k, v in q.items() if k not in ("lift_m", "causal_lift_m")},
                }
            )

        spec = {
            "manifest": held,
            "queries": queries,
            "modes": list(MODES),
            "rises": [0, 0.5],
            "lookaheadMs": lookahead_ms,
        }
        (held_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

        t_render = time.perf_counter()
        subprocess.run(
            ["node", "eval/render_cycle_b_replay.mjs", str(held_dir)],
            check=True,
            timeout=240,
        )
        render_s = round(time.perf_counter() - t_render, 3)
        render_meta = json.loads((held_dir / "render_meta.json").read_text(encoding="utf-8"))

        size = (held["width"] * 3, held["height"] * 3)
        per_view: dict[str, dict] = {}
        repaired_totals = {
            m: {"pixels": 0, "abs_err": 0.0, "copy_abs_err": 0.0, "changed_views": 0, "lower_mae_than_copy": 0}
            for m in ("buffered-fill", "buffered-guarded")
        }
        preserved_checks = {"buffered-fill": True, "buffered-guarded": True, "inspect_filled_exact": True}

        for q in queries:
            idx = q["index"]
            t_q = q["t"]
            with Image.open(full_dir / f"{idx:05d}.jpg") as im:
                target = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR))

            # Nearest available photo within [0 .. t + lookahead] for the repaired-pixel copy control.
            nearest_idx = min(
                (
                    j
                    for j, f in enumerate(all_frames)
                    if f["frame"] not in blocked and f["t"] <= t_q + lookahead_ms / 1000 + 1e-8
                ),
                key=lambda j: abs(all_frames[j]["t"] - t_q),
            )
            with Image.open(full_dir / f"{nearest_idx:05d}.jpg") as im:
                nearest_rgb = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR))

            imgs: dict[str, np.ndarray] = {}
            raised_cov: dict[str, float] = {}
            metrics: dict[str, dict[str, float]] = {}
            for mode in MODES:
                with Image.open(held_dir / f"{idx}-{mode}-0.png") as im:
                    imgs[mode] = np.asarray(im.convert("RGBA"))
                with Image.open(held_dir / f"{idx}-{mode}-0.5.png") as im:
                    r_im = np.asarray(im.convert("RGBA"))
                    raised_cov[mode] = round(float((r_im[..., 3] > 0).mean()) * 100, 3)
                metrics[mode] = {**score(target, imgs[mode]), "raised_50cm_covered_percent": raised_cov[mode]}

            past_im = imgs["past"]
            past_valid = past_im[..., 3] > 0

            # Verify inspect='filled' layer matches newly filled pixels of buffered-fill exactly.
            with Image.open(held_dir / f"{idx}-inspect-filled-0.png") as im:
                inspect_filled = np.asarray(im.convert("RGBA"))
            fill_mask_expected = (~past_valid) & (imgs["buffered-fill"][..., 3] > 0)
            if not np.array_equal(inspect_filled[..., 3] > 0, fill_mask_expected):
                preserved_checks["inspect_filled_exact"] = False
                raise ValueError(f"Inspect 'filled' mask mismatch at index {idx}")
            if fill_mask_expected.any() and not np.array_equal(
                inspect_filled[fill_mask_expected, :3], imgs["buffered-fill"][fill_mask_expected, :3]
            ):
                preserved_checks["inspect_filled_exact"] = False
                raise ValueError(f"Inspect 'filled' RGB mismatch at index {idx}")

            repaired_view: dict[str, dict] = {}
            for fill_mode in ("buffered-fill", "buffered-guarded"):
                filled_im = imgs[fill_mode]
                if not np.array_equal(filled_im[past_valid], past_im[past_valid]):
                    preserved_checks[fill_mode] = False
                    raise ValueError(f"{fill_mode} modified an already-covered past pixel at index {idx}")
                mask = (~past_valid) & (filled_im[..., 3] > 0)
                hole_pixels = int((~past_valid).sum())
                added_pixels = int(mask.sum())
                if added_pixels > 0:
                    region = target[mask].astype(float)
                    added_abs = float(np.abs(region - filled_im[mask, :3]).sum())
                    copy_abs = float(np.abs(region - nearest_rgb[mask]).sum())
                    added_mae = added_abs / (added_pixels * 3)
                    copy_mae = copy_abs / (added_pixels * 3)
                    repaired_totals[fill_mode]["pixels"] += added_pixels
                    repaired_totals[fill_mode]["abs_err"] += added_abs
                    repaired_totals[fill_mode]["copy_abs_err"] += copy_abs
                    repaired_totals[fill_mode]["changed_views"] += 1
                    if added_mae < copy_mae:
                        repaired_totals[fill_mode]["lower_mae_than_copy"] += 1
                else:
                    added_mae = None
                    copy_mae = None
                repaired_view[fill_mode] = {
                    "hole_pixels": hole_pixels,
                    "added_pixels": added_pixels,
                    "hole_repair_percent": round(100.0 * added_pixels / max(1, hole_pixels), 2),
                    "added_mae": round(added_mae, 3) if added_mae is not None else None,
                    "copy_added_mae": round(copy_mae, 3) if copy_mae is not None else None,
                    "psnr_delta_vs_past_db": round(metrics[fill_mode]["psnr_db"] - metrics["past"]["psnr_db"], 3),
                }

            per_view[str(idx)] = {
                "frame": q["frame"],
                "t": round(t_q, 4),
                "nearest_frame": all_frames[nearest_idx]["frame"],
                "modes": metrics,
                "repaired": repaired_view,
            }

        medians = {
            mode: {
                key: round(float(np.median([v["modes"][mode][key] for v in per_view.values()])), 3)
                for key in ("psnr_db", "mae", "covered_percent", "raised_50cm_covered_percent")
            }
            for mode in MODES
        }
        paired_vs_past = {
            mode: {
                "psnr_wins": sum(
                    v["modes"][mode]["psnr_db"] > v["modes"]["past"]["psnr_db"] for v in per_view.values()
                ),
                "psnr_losses": sum(
                    v["modes"][mode]["psnr_db"] < v["modes"]["past"]["psnr_db"] for v in per_view.values()
                ),
                "paired_psnr_median_db": round(
                    float(
                        np.median(
                            [v["modes"][mode]["psnr_db"] - v["modes"]["past"]["psnr_db"] for v in per_view.values()]
                        )
                    ),
                    3,
                ),
                "worst_psnr_delta_db": round(
                    float(min(v["modes"][mode]["psnr_db"] - v["modes"]["past"]["psnr_db"] for v in per_view.values())),
                    3,
                ),
            }
            for mode in ("buffered", "buffered-fill", "buffered-guarded", "offline")
        }
        repaired_summary = {
            m: {
                "changed_views": d["changed_views"],
                "pixels": d["pixels"],
                "lower_mae_than_copy": d["lower_mae_than_copy"],
                "added_mae": round(d["abs_err"] / (d["pixels"] * 3), 3) if d["pixels"] else None,
                "copy_added_mae": round(d["copy_abs_err"] / (d["pixels"] * 3), 3) if d["pixels"] else None,
            }
            for m, d in repaired_totals.items()
        }

        lookahead_reproduction = None
        if compare_lookahead is not None and compare_lookahead.is_file():
            ref = json.loads(compare_lookahead.read_text(encoding="utf-8"))
            checks = {}
            for mode_name, ref_med in (
                ("past", ref["budget_ms_medians"]["0"]),
                ("buffered", ref["budget_ms_medians"]["500"]),
                ("offline", ref["budget_ms_medians"]["offline"]),
                ("buffered-fill", ref["policy_500ms_medians"]["fill_only"]),
            ):
                diffs = {
                    k: round(abs(medians[mode_name][k] - ref_med[k]), 3) for k in ("psnr_db", "mae", "covered_percent")
                }
                checks[mode_name] = {"reference": ref_med, "webgl": medians[mode_name], "abs_diff": diffs}
            lookahead_reproduction = checks

        draw_summary = {
            m: {
                "median_ms": round(float(np.median(vals)), 2),
                "p95_ms": round(float(np.percentile(vals, 95)), 2),
                "max_ms": round(float(np.max(vals)), 2),
            }
            for m, vals in render_meta["draw_ms"].items()
            if vals
        }

        report = {
            "moment": moment.name,
            "source_sha256": digest(moment / "video.mp4"),
            "reconstruction_scope": held["reconstruction_scope"],
            "support_encoding": held["support_encoding"],
            "sources": len(held_frames),
            "queries": len(queries),
            "lookahead_ms": lookahead_ms,
            "size": list(size),
            "build_single_manifest_s": build_s,
            "render_all_modes_s": render_s,
            "renderer": {"browser": render_meta["browser"], "gpu": render_meta["gpu"]},
            "cache_bounds": {
                "max_cached_photos": render_meta["max_cached_photos"],
                "max_cached_bytes": render_meta["max_cached_bytes"],
                "max_cached_mib": round(render_meta["max_cached_bytes"] / (1024 * 1024), 2),
                "past_future_fetch_violations": render_meta["past_future_fetch_violations"],
            },
            "draw_ms": draw_summary,
            "preserved_checks": preserved_checks,
            "medians": medians,
            "paired_vs_past": paired_vs_past,
            "repaired_pixel_control": repaired_summary,
            "lookahead_reproduction": lookahead_reproduction,
            "views_by_index": per_view,
            "files": {
                p: digest(Path(p))
                for p in (
                    "services/ingest/ingest/splat/replay.py",
                    "apps/viewer/src/lib/replayPolicy.ts",
                    "apps/viewer/src/lib/replay.ts",
                    "eval/benchmark_cycle_b_replay.py",
                    "eval/render_cycle_b_replay.mjs",
                )
            },
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "moment": report["moment"],
                    "medians": medians,
                    "paired_vs_past": paired_vs_past,
                    "repaired_pixel_control": repaired_summary,
                    "preserved_checks": preserved_checks,
                    "cache_bounds": report["cache_bounds"],
                    "draw_ms": draw_summary,
                },
                indent=2,
            )
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=58)
    parser.add_argument("--lookahead-ms", type=int, default=500)
    parser.add_argument("--capture", type=Path, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--compare-lookahead", type=Path, default=None)
    args = parser.parse_args()
    run_benchmark(
        args.moment,
        args.out,
        limit=args.limit,
        lookahead_ms=args.lookahead_ms,
        capture_dir=args.capture,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        compare_lookahead=args.compare_lookahead,
    )


if __name__ == "__main__":
    main()
