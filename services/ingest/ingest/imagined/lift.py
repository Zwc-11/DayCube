"""What the model painted, written back into the scan's moment (``moments/<id>/imagined/``).

The painted pixels of a request (``ingest.imagined.request``) whose ray met the mesh become points: where the ray met
it (``hits.npy``) in the colour the model gave the pixel (``painted.npy``). Points are merged per voxel of the mesh
(``scene.json`` ``mesh.voxel_m``): one point a voxel, at the mean of the places its pixels met the mesh, in the mean
of their colours.

- A pixel whose ray met no mesh (the sky, what lies beyond the mesh) makes no point: it stays in the clip alone.
- Real wins. Only pixels of the mask become points, and by construction no frame saw those. A frame that sees such a
  place later does not take its points away: a moment is made once, and the viewer draws the mesh over them (v1).

Files, in ``imagined/``: ``points.bin`` (``RECORD``, packed), ``chase.mp4`` (the painted view with its badge, the
painter's ``filled.mp4``) and ``imagined.json``. The moment's ``scene.json`` gets an ``imagined`` entry.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..splat.run import write_scene
from ..vault import Vault, read_json

# 16 bytes a point, little-endian: the viewer reads ``points.bin`` as that, and ``imagined.json`` says so.
RECORD = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("pad", "u1")])
LAYOUT = (
    "little-endian, 16 bytes a point: x, y, z as float32 (metres, the frame of mesh/scene.glb, y up), "
    "r, g, b as uint8, one pad byte"
)
FOLDER = "imagined"


def merge(points: np.ndarray, colours: np.ndarray, voxel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """``points`` (n, 3) with their ``colours`` (n, 3) uint8, one ``RECORD`` per voxel of side ``voxel_m`` that holds
    some (mean position, mean colour), and how many points each holds."""
    cells = np.floor(points / voxel_m).astype(np.int64)
    cells -= cells.min(0)
    extent = cells.max(0) + 1
    _, voxel, counts = np.unique(
        (cells[:, 0] * extent[1] + cells[:, 1]) * extent[2] + cells[:, 2], return_inverse=True, return_counts=True
    )
    records = np.zeros(len(counts), RECORD)
    for k in range(3):
        records["xyz"][:, k] = np.bincount(voxel, weights=points[:, k], minlength=len(counts)) / counts
        records["rgb"][:, k] = np.rint(np.bincount(voxel, weights=colours[:, k], minlength=len(counts)) / counts)
    return records, counts


def painted_points(request: Path) -> tuple[np.ndarray, np.ndarray]:
    """The points (n, 3) and colours (n, 3) of the request's painted pixels whose ray met the mesh."""
    painted, mask, hits = (np.load(request / f"{name}.npy", mmap_mode="r") for name in ("painted", "mask", "hits"))
    points, colours = [], []
    for frame in range(len(mask)):  # a frame at a time: the whole clip's hits are 388 MB
        met = mask[frame] & np.isfinite(hits[frame][..., 0])
        points.append(hits[frame][met])
        colours.append(painted[frame][met])
    return np.concatenate(points), np.concatenate(colours)


def write(vault: Vault, moment: Path, request: Path, *, voxel_m: float, preempted: int = 0) -> dict[str, Any]:
    """Write ``imagined/`` of the moment's folder from the painter's finished ``request`` folder, replacing what it
    held, and the ``imagined`` entry of its ``scene.json``; returns ``imagined.json``. ``preempted``: how many times
    this painting was stopped for a dropped video before it finished."""
    run, asked = read_json(request / "run.json"), read_json(request / "request.json")
    points, colours = painted_points(request)
    records, counts = merge(points, colours, voxel_m) if len(points) else (np.zeros(0, RECORD), np.zeros(0, np.int64))
    staged = moment / f".{FOLDER}.new"
    shutil.rmtree(staged, ignore_errors=True)  # one left by a run that was killed
    staged.mkdir()
    (staged / "points.bin").write_bytes(records.tobytes())
    shutil.copyfile(request / "filled.mp4", staged / "chase.mp4")
    info = {
        "made": datetime.now(UTC).isoformat(), "model": run["model"], "steps": run["steps"], "seconds": run["seconds"],
        "real_share": asked["real_share"], "painted_share": run["painted_share"], "points": len(records),
        "pixels": int(counts.sum()), "voxel_m": voxel_m, "layout": LAYOUT,
        **({"preempted": preempted} if preempted else {}),
    }  # fmt: skip
    vault.write_json(staged / "imagined.json", info)
    shutil.rmtree(moment / FOLDER, ignore_errors=True)
    staged.rename(moment / FOLDER)
    write_scene(
        vault,
        moment,
        {"points": f"{FOLDER}/points.bin", "chase": f"{FOLDER}/chase.mp4", "painted_share": info["painted_share"]},
        FOLDER,
    )
    return info
