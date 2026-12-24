"""Repeatable RTX 5070 benchmark of the live 4D rolling world engine on a street video.

Usage:
    services/recon/.venv/Scripts/python eval/benchmark_live_world.py --video exports/street-view/front-camera.mp4 --out exports/street-view/live-world-bench.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/recon"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_benchmark(video: Path, fps: float, long_side: int, out_path: Path | None, depth_model: str) -> dict:
    import torch
    from ingest.contracts import validate
    from ingest.moments.media import executable, probe
    from ingest.recon.single import device
    from odometry import LearnedFeatureBackend
    from street_objects import load_raw_detector
    from world_engine import LiveWorldEngine, load_fast_depth_model

    stream = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    vw, vh = int(stream["width"]), int(stream["height"])
    factor = min(1.0, long_side / max(vw, vh))
    w, h = round(vw * factor / 2) * 2, round(vh * factor / 2) * 2

    raw = subprocess.check_output(
        [
            executable("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"fps={fps},scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)

    dev = device()
    predict_depth = load_fast_depth_model(dev, depth_model=depth_model)
    detect_raw = load_raw_detector(dev)
    feature_backend = LearnedFeatureBackend(max_keypoints=512, device=dev)
    engine = LiveWorldEngine(predict_depth, detect_raw, feature_backend)

    times_ms: list[float] = []
    motion_counts: dict[str, int] = {}
    cuts: list[dict[str, float | int]] = []
    snapshots: list[dict] = []
    max_surfels = 0
    max_actors = 0
    total_carved = 0
    total_window_evicted = 0
    total_gated = 0
    total_bytes = 0
    unique_tracks: set[int] = set()

    for i, frame in enumerate(frames):
        t_s = i / fps
        t0 = time.perf_counter()
        meta, payload = engine.process_frame(frame, media_time_s=t_s, hfov_deg=75.0, user_scale=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        validate("preview_world", meta)
        if i >= 3:
            times_ms.append(elapsed_ms)
        state = meta["ego"]["motion_state"]
        motion_counts[state] = motion_counts.get(state, 0) + 1
        if state == "cut":
            cuts.append({"frame": i, "t_s": round(t_s, 2)})
        max_surfels = max(max_surfels, meta["stats"]["active_surfels"])
        max_actors = max(max_actors, len(meta["actors"]))
        total_carved += meta["stats"]["carved_surfels"]
        total_window_evicted += meta["stats"]["window_evicted_surfels"]
        total_gated += meta["stats"]["dynamic_pixels_gated"]
        total_bytes += len(payload)
        for actor in meta["actors"]:
            unique_tracks.add(actor["id"])
        if i in (0, 20, 60, 120, 185, 195, 220, 250):
            snapshots.append(
                {
                    "frame": i,
                    "t_s": round(t_s, 2),
                    "state": state,
                    "ego_pos": meta["ego"]["position"],
                    "speed_mps": meta["ego"]["speed_mps"],
                    "inliers": meta["ego"]["inliers"],
                    "ground_y": meta["ego"]["ground_y"],
                    "active_surfels": meta["stats"]["active_surfels"],
                    "bev_cells": meta["stats"]["bev_cells"],
                    "carved_surfels": meta["stats"]["carved_surfels"],
                    "actors": len(meta["actors"]),
                    "delta_kb": round(len(payload) / 1024.0, 1),
                    "ms": round(elapsed_ms, 1),
                }
            )

    times_sorted = sorted(times_ms)
    mean_ms = float(np.mean(times_sorted))
    result = {
        "video": str(video),
        "video_sha256": _sha256(video),
        "frames": int(len(frames)),
        "size": [w, h],
        "fps": fps,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0,
        "warmup_frames": 3,
        "measured_frames": len(times_sorted),
        "updates_per_s": round(1000.0 / mean_ms, 2),
        "mean_ms": round(mean_ms, 1),
        "median_ms": round(times_sorted[len(times_sorted) // 2], 1),
        "p95_ms": round(times_sorted[min(len(times_sorted) - 1, int(len(times_sorted) * 0.95))], 1),
        "motion_counts": motion_counts,
        "scene_cuts": cuts,
        "max_active_surfels": max_surfels,
        "max_concurrent_actors": max_actors,
        "unique_track_ids": len(unique_tracks),
        "total_carved_surfels": total_carved,
        "total_window_evicted_surfels": total_window_evicted,
        "total_dynamic_pixels_gated": total_gated,
        "avg_delta_kb": round(total_bytes / max(1, len(frames)) / 1024.0, 2),
        "snapshots": snapshots,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "exports/street-view/front-camera.mp4")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument(
        "--depth-model", default="small", help="small, or large (CC BY-NC 4.0, evaluation only: docs/live-preview.md)"
    )
    parser.add_argument("--long-side", type=int, default=384)
    parser.add_argument("--out", type=Path, default=ROOT / "exports/street-view/live-world-bench.json")
    args = parser.parse_args()
    run_benchmark(args.video, args.fps, args.long_side, args.out, args.depth_model)


if __name__ == "__main__":
    main()
