"""The capture's files, in the layout a LiDAR phone's Stray Scanner app writes (``ingest.splat``,
docs/splat.md):

- ``rgb.mp4``: the keyframes alone, each shown at its own time, at the source's size, without sound;
- ``odometry.csv``: per keyframe the time, the camera's position (metres, y up), its orientation as a
  quaternion (OpenCV camera axes: x right, y down, z forward) and its intrinsics at the video's size;
- ``camera_matrix.csv``: the median intrinsics;
- ``depth/NNNNNN.png`` (16-bit, millimetres) and ``confidence/NNNNNN.png`` (0, 1, 2), at the size the
  model worked at, which has the video's aspect;
- ``movers/NNNNNN.png`` (8-bit, 255 where the pixel is something that moved, ``movers``), the same size: a
  capture without the folder has no movers (a LiDAR phone's, and the captures made before it was written);
- ``capture.json``: how it was made (``by`` and ``reach_m`` are what ``splat.dataset.read_source``
  reads; ``sky``, the share of the picture that is sky, is what the importer files the scan by;
  ``movers_share``, the share of the keyframes' pixels that are movers, whatever found them; ``people_share``, the share
  that the person model found (``people``), and ``people``: ``{model, version, score, grow}`` of that model, or null where
  the scan was made without it, or it failed. A capture made before the person model has neither key; ``refined``, whether the cameras
  were put right by what the pictures share (``bundle``): its ``status`` is ``refined``, ``kept`` (its own checks said no: ``why``) or
  ``failed`` (it could not be run), with what it found and the median distance of a point from its keypoint before and after,
  in pixels of a keyframe picture. A capture made without it, or before it was written, has no such key).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from ..moments.media import executable
from ..splat.dataset import ASPECT_TOL
from . import movers
from . import people as people_masks
from .join import Look
from .keyframes import Info, at_rate

LONG_SIDE = 1920  # the keyframe video is no larger than this, on its long side


def at_aspect(look: Look) -> Look:
    """``look`` with its maps at the shape of the pictures it is given. The models round a picture's sides to steps of 14 px, which
    makes a wide or a tall one another shape: 864 x 304 becomes 504 x 182, and maps over ``ASPECT_TOL`` off the video's shape are
    refused by the scan pipeline. Such maps get the number of rows that the shape has (each the nearest of the model's), and the
    intrinsics with them; others are left as they are."""

    def seen(pictures: np.ndarray) -> dict[str, np.ndarray]:
        answer = look(pictures)
        (h, w), (rows, cols) = pictures.shape[1:3], answer["depth"].shape[1:]
        if abs(cols * h / (rows * w) - 1) <= ASPECT_TOL:
            return answer
        wanted = round(cols * h / w)
        nearest = ((np.arange(wanted) + 0.5) * rows / wanted).astype(int)
        out = {k: v[:, nearest] if k in ("depth", "conf", "sky") else v for k, v in answer.items()}
        if "K" in out:
            out["K"] = np.array(out["K"], np.float64)
            out["K"][:, 1] *= wanted / rows
        return out

    return seen


def quaternion(R: np.ndarray) -> np.ndarray:
    """x, y, z, w of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x, y, z = np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def intrinsics(K: np.ndarray, video: tuple[int, int], maps: tuple[int, int]) -> tuple[float, float, float, float]:
    """fx, fy, cx, cy at the video's size (w, h) of a model's intrinsics ``K`` at its maps' size. The
    model's principal point counts from a pixel's corner, Stray Scanner's from a pixel's centre."""
    sx, sy = video[0] / maps[0], video[1] / maps[1]
    return K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx - 0.5, K[1, 2] * sy - 0.5


def keyframe_video(
    video: Path, target: Path, fps: float, idx: np.ndarray, info: Info, long_side: int
) -> tuple[int, int]:
    """The keyframes alone as a video, each shown at its own time (variable frame rate), the same pictures ``keyframes.grab``
    takes (``keyframes.at_rate``), at the source's size (capped at ``long_side``), stamped with the source's creation time (the importer
    files a capture by it). It has no sound: a phone's audio would run on past the last keyframe, and a
    Stray Scanner capture has none. Returns its width and height."""
    k = min(1.0, long_side / max(info.w, info.h))
    w, h = round(info.w * k / 2) * 2, round(info.h * k / 2) * 2
    select = "+".join(f"eq(n\\,{i})" for i in idx)
    subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(video),
         "-vf", f"{at_rate(fps)},select='{select}',scale={w}:{h}", "-fps_mode", "vfr", "-an",
         "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-metadata", f"creation_time={info.made}", str(target)],
        check=True,
    )  # fmt: skip
    return w, h


def write_maps(folder: Path, maps: np.ndarray, pix_fmt: str) -> None:
    """``maps`` (n, h, w) as ``folder/000000.png``, ``000001.png``...: ffmpeg writes them, as it reads
    them (``splat.dataset.read_maps``); the core has no image library."""
    folder.mkdir(parents=True, exist_ok=True)
    height, width = maps.shape[1:]
    subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}",
         "-i", "pipe:0", "-start_number", "0", str(folder / "%06d.png")],
        input=maps.tobytes(), check=True,
    )  # fmt: skip


def write(out: Path, video: Path, info: Info, fps: float, idx: np.ndarray, scene: dict, depth: np.ndarray,
          trust: np.ndarray, *, scale: float, sky: float, model: str, metric_model: str, started: float,
          moving: list[np.ndarray] | None = None, people: people_masks.Found | None = None,
          refined: dict | None = None) -> dict:  # fmt: skip
    """Write the capture of ``video``'s keyframes ``idx`` (scanned at ``fps``) into ``out``. ``scene``
    holds the cameras (``c2w`` (n, 4, 4), OpenCV axes) and intrinsics ``K`` at the model's size;
    ``depth`` is in metres and ``trust`` 0, 1 or 2 per pixel (``settle``); ``scale`` is metres per
    model unit, ``sky`` the share of the picture that is sky (``settle.metres``) and ``started`` when
    the conversion began (``time.monotonic``). ``moving``: each keyframe's mover mask (``movers.movers``), written
    as ``movers/`` and counted in ``movers_share``; none, and the capture has neither. ``people``: what the person model
    found (``people.find``), already in ``moving``: counted in ``people_share`` and named in ``people``, which are null
    where it is None. ``refined``: ``bundle.put_right``'s record. Returns ``capture.json``."""
    out.mkdir(parents=True, exist_ok=True)
    w, h = keyframe_video(video, out / "rgb.mp4", fps, idx, info, LONG_SIDE)
    mh, mw = depth.shape[1:]
    write_maps(out / "depth", np.clip(np.round(depth * 1000), 0, 65535).astype("<u2"), "gray16le")
    write_maps(out / "confidence", trust, "gray")
    if moving is not None:
        write_maps(out / "movers", np.stack(moving).astype(np.uint8) * 255, "gray")
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy"]
    for k, i in enumerate(idx):
        c = scene["c2w"][k]
        vals = (*c[:3, 3], *quaternion(c[:3, :3]), *intrinsics(scene["K"][k], (w, h), (mw, mh)))
        rows.append(", ".join([f"{i / fps:.6f}", str(k)] + [f"{float(v):.6f}" for v in vals]))
    (out / "odometry.csv").write_text("\n".join(rows) + "\n")
    fx, fy, cx, cy = intrinsics(np.median(scene["K"], 0), (w, h), (mw, mh))
    (out / "camera_matrix.csv").write_text(f"{fx:.4f},0,{cx:.4f}\n0,{fy:.4f},{cy:.4f}\n0,0,1\n")
    meta = {"by": "depth model", "made_from": video.name, "model": model, "metric_model": metric_model,
            "keyframes": len(idx), "duration_s": info.duration, "video": [w, h], "depth": [mw, mh],
            "metres_per_unit": round(scale, 4), "reach_m": round(float(np.quantile(depth[trust > 0], 0.98)), 2),
            "sky": round(sky, 4)}  # fmt: skip
    if refined is not None:
        meta["refined"] = refined
    if moving is not None:
        meta["movers_share"] = round(movers.share(moving), 4)
        meta["people_share"] = None if people is None else round(movers.share(people.masks), 4)
        meta["people"] = None if people is None else people.record()
    meta["seconds"] = round(time.monotonic() - started, 1)
    (out / "capture.json").write_text(json.dumps(meta, indent=1))
    return meta
