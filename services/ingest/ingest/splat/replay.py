"""Build a small, time-indexed RGB-D replay. No trainer or GPU is required.

The two cameras bracketing playback supply transient detail. Contributions
from outside that pair require independent support.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from ..contracts import validate
from ..vault import Vault, read_json, stored
from . import dataset
from .run import exclusive

MAX_VIEWS = 80
COLUMNS = 8


def corroborated_prefixes(
    depth: np.ndarray,
    confidence: np.ndarray,
    rgb: np.ndarray,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare axial metres and RGB in neighboring cameras and return exact prefix support masks.

    Returns ``(support_full, support_0, support_1)``:
    - ``support_full`` (bit 2, +4): voters ``{i-2, i-1, i+1, i+2}`` within 2.0 s (offline / ``i <= cutoff - 2``).
    - ``support_0`` (bit 3, +8): strictly causal voters ``{i-2, i-1}`` within 2.0 s (exact when ``i == cutoff``).
    - ``support_1`` (bit 4, +16): voters ``{i-2, i-1, i+1}`` within 2.0 s (exact when ``i == cutoff - 1``).

    A nearer occluder abstains; a farther return is evidence of empty space and vetoes one agreeing view.
    """
    n, h, w = depth.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    u, v = (x + 0.5) / w, (y + 0.5) / h
    support_full = np.zeros_like(depth, dtype=bool)
    support_0 = np.zeros_like(depth, dtype=bool)
    support_1 = np.zeros_like(depth, dtype=bool)
    for i, z in enumerate(depth):
        fx, fy, cx, cy = intrinsics[i]
        camera = np.stack(((u - cx) * z / fx, (cy - v) * z / fy, -z), axis=-1)
        world = camera @ poses[i, :3, :3].T + poses[i, :3, 3]
        votes_past = np.zeros((h, w), np.int8)
        vote_p1 = np.zeros((h, w), np.int8)
        vote_p2 = np.zeros((h, w), np.int8)
        for j in range(max(0, i - 2), min(n, i + 3)):
            if j == i or abs(times[i] - times[j]) > 2.0:
                continue
            local = (world - poses[j, :3, 3]) @ poses[j, :3, :3]
            predicted = -local[..., 2]
            fx, fy, cx, cy = intrinsics[j]
            a = (cx + fx * local[..., 0] / predicted.clip(0.1)) * w
            b = (cy - fy * local[..., 1] / predicted.clip(0.1)) * h
            valid = (predicted > 0.2) & (a >= 0) & (b >= 0) & (a < w) & (b < h)
            ij = (b.clip(0, h - 1).astype(int), a.clip(0, w - 1).astype(int))
            measured = depth[j][ij]
            valid &= (measured > 0.2) & (confidence[j][ij] > 0)
            tolerance = 0.05 + 0.055 * predicted
            similar = np.abs(rgb[j][ij].astype(np.int16) - rgb[i]).sum(axis=-1) <= 96
            delta = (valid & (np.abs(measured - predicted) <= tolerance) & similar).astype(np.int8) - (
                valid & (measured > predicted + tolerance)
            ).astype(np.int8)
            if j < i:
                votes_past += delta
            elif j == i + 1:
                vote_p1 = delta
            else:
                vote_p2 = delta
        base_ok = (z > 0.2) & (confidence[i] > 0)
        support_0[i] = (votes_past > 0) & base_ok
        support_1[i] = ((votes_past + vote_p1) > 0) & base_ok
        support_full[i] = ((votes_past + vote_p1 + vote_p2) > 0) & base_ok
    return support_full, support_0, support_1


def corroborated(
    depth: np.ndarray,
    confidence: np.ndarray,
    rgb: np.ndarray,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Compare axial metres and RGB in other cameras. A nearer occluder abstains.

    A farther return is evidence of empty space at the proposed surface. Let it
    veto one agreeing view, so a moving foreground rarely enters the background.
    """
    support_full, _, _ = corroborated_prefixes(depth, confidence, rgb, poses, intrinsics, times)
    return support_full


def replay_index(moment: Path) -> dict | None:
    """Read only the small manifest. A broken optional replay must not hide the video."""
    path = moment / "replay" / "index.json"
    source = stored(path)
    if not source.is_file():
        return None
    if not source.resolve().is_relative_to(moment.resolve()):
        raise ValueError("Replay metadata outside the moment")
    index = read_json(path)
    validate("scan_replay", index)
    if index["moment"] != moment.name:
        raise ValueError("Replay belongs to a different moment")
    frames = index["frames"]
    if any(a["t"] >= b["t"] or a["frame"] >= b["frame"] for a, b in zip(frames, frames[1:], strict=False)):
        raise ValueError("Replay frames are out of order")
    return index


def _maps(capture: Path, frame: int, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    def read(name: str) -> np.ndarray:
        with Image.open(capture / name / f"{frame:06d}.png") as im:
            if im.width * im.height > 4_194_304 or im.mode not in ("I;16", "I", "L"):
                raise ValueError(f"Invalid {name} image in frame {frame}")
            if name == "depth" and im.mode == "L":
                raise ValueError(f"Expected 16-bit depth in frame {frame}")
            if abs(im.width * size[1] - im.height * size[0]) > max(im.width, im.height):
                raise ValueError(f"Unaligned {name} in frame {frame}")
            return np.asarray(im.resize(size, Image.Resampling.NEAREST))

    z, c = read("depth"), read("confidence")
    if c.max() > 2:
        raise ValueError(f"Invalid confidence in frame {frame}")
    return z, c


def build_replay(
    moment: Path,
    output: Path,
    *,
    limit: int = MAX_VIEWS,
    exclude: frozenset[int] = frozenset(),
    capture_dir: Path | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> dict:
    """Write to a private staging folder. Excluded frame IDs never vote or provide colour."""
    from PIL import Image

    if not 2 <= limit <= MAX_VIEWS:
        raise ValueError(f"Choose 2 to {MAX_VIEWS} frames")
    scene = read_json(moment / "scene.json")
    if scene.get("kind") != "camera-path" or scene.get("video") != "video.mp4":
        raise ValueError("Expected a scan with a video.mp4")
    video = moment / "video.mp4"
    capture = capture_dir if capture_dir is not None else moment / "capture"
    width, height, count = dataset._video_size(video)
    odo = dataset.read_odometry(capture, width, height)
    if count != len(odo.t):
        raise ValueError(f"Cannot align {count} video frames with {len(odo.t)} poses")
    n = count
    if n < 2 or not np.isfinite(odo.t).all() or (np.diff(odo.t) <= 0).any() or (np.diff(odo.frame) != 1).any():
        raise ValueError("Expected increasing timestamps and consecutive frame numbers")
    # Selection uses only pose indices. A withheld photograph cannot influence the selected set.
    lo = max(0, int(start_frame))
    hi = (n - 1) if end_frame is None else min(n - 1, int(end_frame))
    if hi - lo + 1 < 2:
        raise ValueError("At least two source frames are required in range")
    picks = np.linspace(lo, hi, min(limit, hi - lo + 1), dtype=int)
    picks = np.array([i for i in picks if int(odo.frame[i]) not in exclude], dtype=int)
    if len(picks) < 2:
        raise ValueError("At least two source frames are required")
    poses, times = odo.c2w[picks], odo.t[picks]
    intrinsics = (odo.K[picks] + [0, 0, 0.5, 0.5]) / [width, height, width, height]
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all() or (intrinsics[:, :2] <= 0).any():
        raise ValueError("Invalid camera calibration")
    # Preserve the input aspect and the pixel-centre convention for both orientations.
    grid_scale = min(1.0, 192 / max(width, height))
    w, h = round(width * grid_scale), round(height * grid_scale)
    scale = min(1.0, 960 / max(width, height))
    size = round(width * scale), round(height * scale)
    frame_ids = odo.frame[picks]
    maps = [_maps(capture, int(i), (w, h)) for i in frame_ids]
    depth = np.stack([z for z, _ in maps])
    confidence = np.stack([c for _, c in maps])
    if (np.count_nonzero(depth > 200, axis=(1, 2)) < 4).any():
        raise ValueError("One or more frames lack usable depth")
    small = dataset.extract(video, picks, output, size)
    rgb = np.stack([np.asarray(Image.fromarray(im).resize((w, h), Image.Resampling.BILINEAR)) for im in small])
    support, support_0, support_1 = corroborated_prefixes(
        depth.astype(np.float32) / 1000, confidence, rgb, poses, intrinsics, times
    )
    # Vertical disocclusion is roughly fy * rise * |1/z_front - 1/z_back|.
    # Bound its 99.9th percentile to 0.8% of the source image height, then
    # restrict motion further if foreground is close or few rays are supported.
    near_m = np.percentile(depth, 15, axis=(1, 2)) * 0.001
    disparity = np.abs(np.diff(1000.0 / depth.clip(200), axis=1))
    risk = intrinsics[:, 1] * np.percentile(disparity, 99.9, axis=(1, 2))
    base_lift = np.minimum(np.minimum(0.85, 0.18 * near_m), 0.008 / risk.clip(0.001))

    # Full-clip smoothed lift for the offline reference view.
    lift = base_lift * np.minimum(1, support.mean(axis=(1, 2)) / 0.60)
    # Anticipate difficult geometry and avoid pumping the camera at each keyframe.
    for k in range(1, len(lift)):
        lift[k] = min(lift[k], lift[k - 1] + 0.4 * (times[k] - times[k - 1]))
    for k in range(len(lift) - 2, -1, -1):
        lift[k] = min(lift[k], lift[k + 1] + 0.4 * (times[k + 1] - times[k]))

    # Strictly causal lift: depends only on frame k and earlier frames (no future votes or backward smoothing).
    causal_lift = base_lift * np.minimum(1, support_0.mean(axis=(1, 2)) / 0.60)
    for k in range(1, len(causal_lift)):
        causal_lift[k] = min(causal_lift[k], causal_lift[k - 1] + 0.4 * (times[k] - times[k - 1]))

    atlas = np.zeros((((len(picks) + COLUMNS - 1) // COLUMNS) * h, COLUMNS * w, 3), np.uint8)
    frames = []
    for k, pose in enumerate(poses):
        row, col = divmod(k, COLUMNS)
        tile = atlas[row * h : (row + 1) * h, col * w : (col + 1) * w]
        tile[..., 0], tile[..., 1] = depth[k] >> 8, depth[k] & 255
        tile[..., 2] = (
            confidence[k]
            + 4 * support[k].astype(np.uint8)
            + 8 * support_0[k].astype(np.uint8)
            + 16 * support_1[k].astype(np.uint8)
        )
        fx, fy, cx, cy = intrinsics[k]
        frames.append(
            {
                "frame": int(frame_ids[k]),
                "lift_m": round(float(lift[k]), 4),
                "causal_lift_m": round(float(causal_lift[k]), 4),
                "t": float(times[k]),
                "position": pose[:3, 3].tolist(),
                "forward": (-pose[:3, 2]).tolist(),
                "up": pose[:3, 1].tolist(),
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
            }
        )
    Image.fromarray(atlas).save(output / "grid.png", compress_level=2)
    metadata = capture / "capture.json"
    model = (
        str(scene.get("depth")).startswith("estimated")
        or any((scene.get(k) or {}).get("depth_by") == "model" for k in ("splat", "mesh"))
        or (stored(metadata).is_file() and read_json(metadata).get("by") == "depth model")
    )
    index = {
        "moment": moment.name,
        "width": w,
        "height": h,
        "frames": frames,
        "depth_source": "model" if model else "provided",
        "reconstruction_scope": "offline",
        "support_encoding": "prefix-bits234",
    }
    digest = hashlib.sha256(json.dumps(index, sort_keys=True, allow_nan=False).encode())
    for path in sorted(output.iterdir()):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    index["revision"] = digest.hexdigest()[:32]
    validate("scan_replay", index)
    return index


def prepare_replay(vault: Vault, date: str, moment_id: str, limit: int = MAX_VIEWS) -> dict:
    """Publish a completed immutable set first, then atomically switch the manifest."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", moment_id):
        raise ValueError("Invalid moment id")
    day = vault.day_path(date)
    moment = (day / "moments" / moment_id).resolve()
    root = (moment / "replay").resolve()
    if moment != day / "moments" / moment_id or root != moment / "replay" or not moment.is_dir():
        raise ValueError("Invalid replay location")
    with exclusive(root), tempfile.TemporaryDirectory(dir=root) as tmp:
        index = build_replay(moment, Path(tmp), limit=limit)
        target = root / index["revision"]
        if target.resolve() != target:
            raise ValueError("Invalid replay revision location")
        target.mkdir(exist_ok=True)
        for path in Path(tmp).iterdir():
            path.replace(target / path.name)
        vault.write_json(root / "index.json", index, compact=True)
    return {
        "moment": moment_id,
        "revision": index["revision"],
        "frames": len(index["frames"]),
        "bytes": sum(p.stat().st_size for p in target.iterdir()),
    }
