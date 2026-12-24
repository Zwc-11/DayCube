"""Splats for the viewer: a trained 3D Gaussian splat PLY (Brush's export, the standard layout) or a
LiDAR point cloud written as the 32-byte ``.splat`` records web splat renderers load.

A ``.splat`` record is position (3 floats), scale (3 floats, linear), colour and opacity (4 bytes)
and rotation (4 bytes, w x y z mapped from [-1, 1] to [0, 255]); records are ordered most visible
first (opacity times volume), so a renderer that loads progressively shows the scene's bulk at
once. View-dependent colour (the higher spherical harmonics) is dropped: the trained PLY keeps it.

**Which splats are imagined.** A training with painted views (``dataset.add_imagined``) learns places no real frame saw. Its
splats are written as two files (``splat_from_gaussians``' ``imagined``): a splat is real when its centre lies inside some real
frame of the set (held out or trained on), outside what that frame's masks left out, and at that frame's trusted depth within
the capture's own depth bound; beyond the capture's reach, where its depth is not trusted (the sky, far haze), when it is not
nearer than that depth (``real``). Every other splat is imagined.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

# How long a finished splat waits to take the old one's place while Windows refuses (``swap``): a file another handle has open
# without leave to delete it, as the API's response holds a ``.splat`` while a viewer downloads it, cannot be replaced, and
# ``os.replace`` raises PermissionError. A ``.splat`` is at most 96 MB (3 M records of 32 bytes, ``splat_from_gaussians``' cap),
# which a viewer on the same PC takes in a second or two; 60 s leaves room for a slow disk or a viewer that reads as it parses.
# Chosen, not measured (no Windows here).
SWAP_WAIT_S = 60.0
SWAP_POLL_S = 0.25  # how often it is tried again meanwhile

SH_C0 = 0.28209479177387814
RECORD = np.dtype([("position", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rotation", "u1", 4)])
PLY_TYPES = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "int": "<i4",
    "uint": "<u4",
    "short": "<i2",
    "ushort": "<u2",
}


def read_ply(path: Path) -> np.ndarray:
    """The vertex element of a binary little-endian PLY as a structured array."""
    with path.open("rb") as stream:
        header = []
        while (line := stream.readline()) and line.strip() != b"end_header":
            header.append(line.decode("ascii").strip())
        if not header or header[0] != "ply" or "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path.name}: not a binary little-endian PLY")
        fields: list[tuple[str, str]] = []
        count = 0
        inside = False
        for line in header:
            parts = line.split()
            if parts[0] == "element":
                inside = parts[1] == "vertex"
                if inside:
                    count = int(parts[2])
            elif parts[0] == "property" and inside:
                if parts[1] == "list":
                    raise ValueError(f"{path.name}: list properties in the vertex element")
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        return np.frombuffer(stream.read(count * np.dtype(fields).itemsize), dtype=fields, count=count)


def _records(
    position: np.ndarray, scale: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, quat_wxyz: np.ndarray, cap: int | None
) -> np.ndarray:
    importance = alpha * np.prod(scale, axis=1)
    order = np.argsort(-importance, kind="stable")
    if cap is not None:
        order = order[:cap]
    out = np.zeros(len(order), RECORD)
    out["position"] = position[order]
    out["scale"] = scale[order]
    out["rgba"][:, :3] = np.clip(np.round(rgb[order] * 255), 0, 255)
    out["rgba"][:, 3] = np.clip(np.round(alpha[order] * 255), 0, 255)
    q = quat_wxyz[order]
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    out["rotation"] = np.clip(np.round(q * 128 + 128), 0, 255)
    return out


def covering(position: np.ndarray, scale: np.ndarray, path: np.ndarray, *, step_m: float = 0.25,
             sigmas: float = 2.0) -> np.ndarray:  # fmt: skip
    """Which splats reach the walked path (``sigmas`` times their largest scale): the phone passed
    through that space, so nothing was there. A renderer draws a splat around the camera across the
    whole view (2026-10-24: a 5 m dark splat around the 95 s pose)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, along[-1] + step_m, step_m)
    points = np.stack([np.interp(grid, along, path[:, k]) for k in range(3)], 1).astype(np.float32)
    reach = sigmas * scale.max(1) + step_m / 2
    nearest = np.full(len(position), np.inf, np.float32)
    for i in range(0, len(position), 250_000):
        chunk = position[i : i + 250_000]
        for j in range(0, len(points), 32):
            d = np.linalg.norm(chunk[:, None, :] - points[None, j : j + 32, :], axis=2).min(1)
            np.minimum(nearest[i : i + 250_000], d, out=nearest[i : i + 250_000])
    return nearest < reach


def splat_from_gaussians(ply: Path, target: Path, *, cap: int | None = 3_000_000, min_alpha: float = 1 / 255,
                         near: tuple[np.ndarray, float] | None = None, free: np.ndarray | None = None,
                         imagined: Path | None = None,
                         real: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:  # fmt: skip
    """A trained splat PLY as ``.splat``; returns counts and the bounds of the bulk, of the splats
    within ``near`` (centre, radius) when given: the sky shell is not the scene. ``free``: the
    walked path; splats reaching it are left out (``covering``). With ``imagined`` and ``real`` (which of the centres it is given
    a real frame saw: the module's ``real``), the splats whose centre no real frame saw go to ``imagined`` instead (written
    first, each file capped at ``cap``), and the answer has ``imagined``: their ``splats`` and ``bytes``; where there are none,
    neither the file nor ``imagined``."""
    v = read_ply(ply)
    position = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)).astype(np.float32)
    rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    alpha = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    quat = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
    keep = (alpha >= min_alpha) & np.isfinite(position).all(1) & np.isfinite(scale).all(1)
    on_path = 0
    if free is not None and len(free) > 1:
        hit = covering(position, scale, free.astype(np.float32)) & keep
        on_path = int(hit.sum())
        keep &= ~hit
    made: dict = {}
    if imagined is not None and real is not None:
        kept = np.flatnonzero(keep)
        painted = np.zeros_like(keep)
        painted[kept[~real(position[kept])]] = True
        keep &= ~painted
        if painted.any():  # none imagined: no file and no entry
            records = _records(position[painted], scale[painted], rgb[painted], alpha[painted], quat[painted], cap)
            swap(imagined, records.tobytes())
            made["imagined"] = {"splats": int(len(records)), "bytes": imagined.stat().st_size}
    records = _records(position[keep], scale[keep], rgb[keep], alpha[keep], quat[keep], cap)
    swap(target, records.tobytes())  # a splat trained again replaces the old one whole, or not at all
    inside = records["position"]
    if near is not None:
        inside = inside[np.linalg.norm(inside - near[0], axis=1) < near[1]]
    return {"splats": int(len(records)), "trained": int(len(v)), "on_path": on_path, "bytes": target.stat().st_size,
            **bounds(inside), **made}  # fmt: skip


# Which splats are imagined (the module's docstring).
NEAR_M = 0.05  # a centre nearer than this to a frame's camera is not in that frame: ``dataset.project``'s near limit


class Frame(NamedTuple):
    """A real frame as ``real`` tests a centre against it, at the size of the capture's depth map."""

    w2c: np.ndarray  # (4, 4) world to camera, OpenGL's convention: the camera looks along -z, y up
    K: np.ndarray  # fx, fy, cx, cy in the depth map's pixels (a pixel's centre at its index)
    depth_mm: np.ndarray  # (h, w) uint16: the capture's depth, millimetres along the camera's look, 0 where none
    trusted: np.ndarray  # (h, w) bool: the capture trusts that depth (confidence above 0)
    left_out: np.ndarray | None  # (h, w) bool: the movers the training's mask left out of this frame, None for none
    reach_m: float  # the capture's reach (``dataset.reach``): within it only a trusted depth says what the frame saw


def real(position: np.ndarray, frames: Sequence[Frame], tolerance: float) -> np.ndarray:
    """Which centres ``position`` (n, 3; world metres) some real frame of ``frames`` saw: in front of it and inside its picture,
    not on a pixel it ``left_out``, and either

    - at its depth there within ``tolerance`` (relative, the capture's ``Source.depth_bound``: the depth error its own pose
      check allows between two real frames), where the capture trusts that depth; or
    - beyond the frame's ``reach_m``, where its depth there is not trusted and lies beyond the reach too, or is none (the sky
      and far haze, which a depth model places worst: a frame saw the ray but not how far), and not nearer than that depth by
      more than ``tolerance``: what a frame looks through is not a surface it saw. The painted points stop at the same reach
      (``imagined.lift``), so no painted start point lies there.

    Within the reach an untrusted depth says nothing: a centre behind a silhouette, or behind a frame's least sure pixels, was
    not seen by it. A centre is tested against the frames in turn until one saw it."""
    found = np.zeros(len(position), bool)
    for frame in frames:
        todo = np.flatnonzero(~found)
        if not len(todo):
            break
        cam = position[todo] @ frame.w2c[:3, :3].T + frame.w2c[:3, 3]
        z = -cam[:, 2]
        ahead = z > NEAR_M
        fx, fy, cx, cy = frame.K
        u = np.rint(cam[:, 0] / np.where(ahead, z, 1.0) * fx + cx)
        v = np.rint(-cam[:, 1] / np.where(ahead, z, 1.0) * fy + cy)
        h, w = frame.depth_mm.shape
        inside = ahead & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ui, vi, z = u[inside].astype(np.intp), v[inside].astype(np.intp), z[inside]
        d = frame.depth_mm[vi, ui].astype(np.float32) / 1000
        sure = frame.trusted[vi, ui] & (d > 0)
        far = ~sure & ((d == 0) | (d > frame.reach_m)) & (z >= np.maximum(frame.reach_m, (1 - tolerance) * d))
        saw = (sure & (np.abs(z - d) <= tolerance * d)) | far
        if frame.left_out is not None:
            saw &= ~frame.left_out[vi, ui]
        found[todo[inside][saw]] = True
    return found


def measured(train: Path, capture: Path) -> list[dict]:
    """The real frames of the training set ``train`` (``dataset.real_frames``: those held out as well, real frames all) that have
    a depth map in the capture: the frames ``real`` can test a centre against. A frame without one cannot say how far it saw. The
    track's frames have theirs in the track (``dense.seen_by``)."""
    from . import dataset  # the training set's reader; ``dataset`` imports this module

    return [
        f for f in dataset.real_frames(train)
        if "frame" in f and (capture / "depth" / f"{f['frame']:06d}.png").is_file()
    ]  # fmt: skip


def real_frames(train: Path, capture: Path, *, masked: bool) -> list[Frame]:
    """The ``measured`` real frames of the training set ``train``, each with its capture's depth, confidence, reach
    (``dataset.reach``) and, where the training was ``masked``, its movers grown as the training's masks were
    (``dataset.training_mask``), at the depth maps' size."""
    from . import dataset

    frames = measured(train, capture)
    if not frames:
        return []
    reach = dataset.reach(capture)
    numbers = [int(f["frame"]) for f in frames]
    depth = dataset.read_maps([capture / "depth" / f"{n:06d}.png" for n in numbers], "gray16le", "<u2")
    sure = [capture / "confidence" / f"{n:06d}.png" for n in numbers]
    trusted = dataset.read_maps(sure, "gray", "u1") > 0 if all(p.is_file() for p in sure) else depth > 0
    h, w = depth.shape[1:]
    moving = dataset.read_movers(capture, numbers, (h, w)) if masked else None
    out = []
    for k, frame in enumerate(frames):
        s = w / frame["w"]  # the depth map's pixels over the training picture's, which has the capture's aspect
        K = np.array([frame["fl_x"] * s, frame["fl_y"] * s, (frame["cx"] + 0.5) * s - 0.5, (frame["cy"] + 0.5) * s - 0.5])  # fmt: skip
        left = None if moving is None or not moving[k].any() else dataset.training_mask(moving[k], (w, h))
        out.append(Frame(np.linalg.inv(np.array(frame["transform_matrix"])), K, depth[k], trusted[k], left, reach))
    return out


def splat_from_points(clouds: list[tuple[Path, float]], target: Path, *, alpha: float = 0.9) -> dict:
    """Coloured point clouds, each as round ``.splat`` dots of its size across (metres): what the
    scan looks like in 3D before any training (the LiDAR's returns, and the larger estimates past
    its range)."""
    parts = [(read_ply(ply), size) for ply, size in clouds if ply.is_file()]
    position = np.concatenate([np.stack([v["x"], v["y"], v["z"]], 1) for v, _ in parts]).astype(np.float32)
    rgb = np.concatenate([np.stack([v["red"], v["green"], v["blue"]], 1) for v, _ in parts]).astype(np.float64) / 255
    scale = np.concatenate([np.full((len(v), 3), size / 2, np.float32) for v, size in parts])
    n = len(position)
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    records = _records(position, scale, rgb, np.full(n, alpha), quat, None)
    swap(target, records.tobytes())
    return {"splats": int(n), "bytes": target.stat().st_size, **bounds(position)}


def swap(target: Path, data: bytes, *, wait_s: float | None = None) -> None:
    """``data`` as the file ``target``, whole or not at all: written beside it, flushed to the disk, then renamed over it, so a
    reader sees the old file or the new one. Where the rename is refused (PermissionError: on Windows, a reader has the old file
    open) it is tried again every ``SWAP_POLL_S`` for up to ``wait_s`` seconds (``SWAP_WAIT_S``), and the last refusal is raised;
    the old file is then as it was and the new one is not left beside it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".daycube-", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        deadline = time.monotonic() + (SWAP_WAIT_S if wait_s is None else wait_s)
        while True:
            try:
                os.replace(temporary, target)
                return
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(SWAP_POLL_S)
    finally:
        Path(temporary).unlink(missing_ok=True)


def bounds(position: np.ndarray) -> dict:
    """Where the bulk of the scene is (2nd to 98th percentile), for framing the first view."""
    if not len(position):
        return {"bounds": None}
    lo, hi = np.percentile(position, 2, axis=0), np.percentile(position, 98, axis=0)
    return {"bounds": {"min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi]}}
