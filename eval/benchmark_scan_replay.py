"""Leave out every fifth camera before building the replay. Score actual WebGL output.

Run from the repository root with the dev environment and Playwright Chromium installed.
The upstream pose and depth estimator saw the original video. This only tests rendering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from ingest.splat.replay import build_replay, replay_index
from PIL import Image


def score(target: np.ndarray, prediction: np.ndarray) -> dict:
    # Black penalties for unsupported pixels, including the outside of the frustum.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moment", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    moment, out = args.moment, args.out
    full = replay_index(moment)
    if not full or len(full["frames"]) < 8:
        parser.error("Run daycube replay first with at least eight views.")
    out.mkdir(parents=True, exist_ok=True)
    targets = full["frames"][1:-1:5]
    excluded = frozenset(f["frame"] for f in targets)
    full_path = moment / "replay" / full["revision"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        start = time.perf_counter()
        held = build_replay(moment, folder, limit=len(full["frames"]), exclude=excluded)
        seconds = time.perf_counter() - start
        if [f["frame"] for f in held["frames"]] != [f["frame"] for f in full["frames"] if f["frame"] not in excluded]:
            raise ValueError("Rebuild the replay before testing a changed capture")
        # Same geometry, no historical support or cross-fades. Only the nearest time draws.
        with Image.open(folder / "grid.png") as image:
            single = np.array(image)
        single[..., 2] = 0
        Image.fromarray(single).save(folder / "single.png")
        queries = [{k: v for k, v in f.items() if k != "lift_m"} for f in targets]
        (folder / "input.json").write_text(json.dumps({"manifest": held, "targets": queries}))
        subprocess.run(["node", "eval/render_scan_replay.mjs", str(folder), str(out)], check=True, timeout=180)
        results = []
        for f in targets:
            idx = full["frames"].index(f)
            nearest = min(held["frames"], key=lambda other: abs(other["t"] - f["t"]))
            j = held["frames"].index(nearest)
            with Image.open(out / f"{f['frame']}-multi.png") as im:
                multi = np.array(im.convert("RGBA"))
                size = im.size
            with Image.open(out / f"{f['frame']}-single.png") as im:
                one = np.array(im.convert("RGBA"))
            with Image.open(out / f"{f['frame']}-raised.png") as im:
                # No photograph exists at the shifted pose. Only coverage is measurable.
                shifted_coverage = float((np.asarray(im.convert("RGBA"))[..., 3] > 0).mean())
            with Image.open(full_path / f"{idx:05d}.jpg") as im:
                target = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR))
            with Image.open(folder / f"{j:05d}.jpg") as im:
                copy = np.asarray(im.convert("RGBA").resize(size, Image.Resampling.BILINEAR))
            results.append(
                {
                    "frame": f["frame"],
                    "t": f["t"],
                    "nearest": nearest["frame"],
                    "nearest_distance_m": round(
                        float(np.linalg.norm(np.subtract(f["position"], nearest["position"]))), 4
                    ),
                    "raised_50cm_covered_percent": round(100 * shifted_coverage, 3),
                    "nearest_rgb": score(target, copy),
                    "projected": score(target, one),
                    "multi": score(target, multi),
                }
            )
    summary = {
        mode: {key: round(float(np.median([row[mode][key] for row in results])), 3) for key in results[0][mode]}
        for mode in ("nearest_rgb", "projected", "multi")
    }
    report = {
        "moment": moment.name,
        "source_sha256": digest(moment / "video.mp4"),
        "full_revision": full["revision"],
        "held_revision": held["revision"],
        "sources": len(held["frames"]),
        "targets": len(targets),
        "size": size,
        "build_s_one_run": round(seconds, 3),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "renderer": json.loads((out / "renderer.json").read_text()),
        "files": {
            p: digest(Path(p))
            for p in (
                "services/ingest/ingest/splat/replay.py",
                "apps/viewer/src/lib/replay.ts",
                "eval/benchmark_scan_replay.py",
                "eval/render_scan_replay.mjs",
            )
        },
        "median": summary,
        "median_raised_50cm_covered_percent": float(np.median([r["raised_50cm_covered_percent"] for r in results])),
        "higher_psnr_than_nearest_rgb": sum(r["multi"]["psnr_db"] > r["nearest_rgb"]["psnr_db"] for r in results),
        "views": results,
    }
    (out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
