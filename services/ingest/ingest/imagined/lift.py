"""What the model painted, written back into the scan's moment (``moments/<id>/imagined/``).

The painted pixels of a request (``ingest.imagined.request``) become points, merged per voxel of the mesh (``scene.json``
``mesh.voxel_m``): one point a voxel, at the mean of the places its pixels stand for, in the mean of their colours.

- A painted pixel whose ray met the mesh is where the ray met it (``hits.npy``), in the colour the model gave it
  (``painted.npy``).
- A painted pixel whose ray met no mesh is placed by the depth models (``depth_lift``), started again after the painting: each
  painted frame through ``Depth.metric`` (one picture a call, as ``videoscan.settle.metres`` asks), its depth scaled to the mesh
  where the frame's rays meet it (the median ratio, over at least ``MIN_HIT_SHARE`` of its pixels, else the frame is left out),
  and the pixel set at that depth along its ray. The model's sky, its silhouettes (``join.EDGE``) and what lies farther than the
  capture's own reach are left out (``splat.dataset.reach``).
- Real wins. Only pixels of the mask become points, and by construction no frame saw those. A frame that sees such a place later
  does not take its points away: a moment is made once, and the viewer draws the mesh over them (v1). Real pixels the painter was
  told to paint again (``request.Repair.keep``) are not in the mask either: they are in the clip, and nothing learns from them.

Files, in ``imagined/``: ``points.bin`` (``RECORD``, packed), ``chase.mp4`` (the painted view with its badge, the painter's
``filled.mp4``), ``imagined.json``, and ``views/``: each painted frame unbadged as ``NNNNN.jpg``, its mask as ``NNNNN.png``
(255 painted, 0 real) and the request's cameras as ``cameras.json``, what a training learns the painted pixels from
(``splat.dataset.add_imagined``). The views near a photograph (``request.Repair.anchors``) have a lens of their own and are
left out, so that ``cameras.json``'s one ``K`` is every view's (``stand_views``). The moment's ``scene.json`` gets an ``imagined`` entry.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..moments.media import executable
from ..splat import dataset
from ..splat.run import write_scene
from ..vault import Vault, read_json
from ..videoscan.join import EDGE, edges
from ..videoscan.join import lift as rays_at
from ..videoscan.warm import Depth

# 16 bytes a point, little-endian: the viewer reads ``points.bin`` as that, and ``imagined.json`` says so.
RECORD = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("pad", "u1")])
LAYOUT = (
    "little-endian, 16 bytes a point: x, y, z as float32 (metres, the frame of mesh/scene.glb, y up), "
    "r, g, b as uint8, one pad byte"
)
FOLDER = "imagined"
# The painted points are at most this many: they join the real starting cloud of the training (``splat.dataset.add_imagined``),
# which for a video scan is at most 1.2 M depth points and 150,000 on the sky (``dataset.build``'s ``max_points`` and
# ``sky_points``), and a video scan trains at most 2 M splats (``splat.run.VIDEO_MAX_SPLATS``): 2 M - 1.35 M. Past it the
# voxel grows until they fit, as ``dataset.voxel_merge`` grows its own.
MOST_POINTS = 650_000
# A frame's depth is scaled to the mesh only where at least this share of its pixels meet it with a depth of the model's: 2% of
# 832 x 480 is 7,987 pixels, a patch about 90 px across. The scale is the median of their ratios; neighbouring pixels err
# together, so their count overstates what they agree on, and a frame that sees less of the real place than that is left out.
MIN_HIT_SHARE = 0.02
# A pixel the metric model calls sky (its ``sky`` above this) is not lifted: ``videoscan.settle.metres``' own threshold.
SKY = 0.3
JPEG_QUALITY = "2"  # ffmpeg's ``-q:v`` for a view's picture: what ``dataset.extract`` writes the training pictures at
VIEWS = dataset.VIEWS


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


def lenses(cameras: dict) -> np.ndarray:
    """Each view's intrinsics (n, 3, 3) of a request's ``cameras``: its ``K``, with the view's own ``focal`` where it has them."""
    K = np.repeat(np.asarray(cameras["K"], np.float64)[None], len(cameras["c2w"]), 0)
    if "focal" in cameras:
        K[:, 0, 0] = K[:, 1, 1] = cameras["focal"]
    return K


def stand_views(cameras: dict) -> tuple[list[int], dict]:
    """The numbers of the views of a request's ``cameras`` that look through its ``K``, all of them where no view has a lens of its
    own (``focal``), and those views' cameras in the same words without ``focal``."""
    if "focal" not in cameras:
        return list(range(len(cameras["c2w"]))), cameras
    kept = [k for k, focal in enumerate(cameras["focal"]) if focal == cameras["K"][0][0]]
    chosen = {key: value for key, value in cameras.items() if key != "focal"}
    return kept, {**chosen, "c2w": [cameras["c2w"][k] for k in kept], "t": [cameras["t"][k] for k in kept]}


def at_size(picture: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """``picture`` (h0, w0) at ``shape`` (h, w), the same picture: each pixel takes the one whose area holds its centre."""
    rows = ((np.arange(shape[0]) + 0.5) * picture.shape[0] / shape[0]).astype(int)
    cols = ((np.arange(shape[1]) + 0.5) * picture.shape[1] / shape[1]).astype(int)
    return picture[rows[:, None], cols[None, :]]


def depth_lift(request: Path, depth: Depth, far_m: float, stopped: Callable[[], bool]) -> tuple[np.ndarray, np.ndarray, dict]:  # fmt: skip
    """The painted pixels of the request whose ray met no mesh, placed by the depth models (the module's docstring): their
    points (n, 3), colours (n, 3) and what was done: ``frames`` lifted, ``skipped`` (too little of the mesh in them), ``pixels``,
    ``reach_m`` (``far_m``) and, where it ended early, ``stopped`` (a video was dropped: the frames before it are kept, the
    painting is not lost) or ``error`` (the models failed). The request's ``cameras`` are its views' (``request.json``)."""
    cameras = read_json(request / "request.json")["cameras"]
    c2w = dataset.imagined_cameras(cameras) @ dataset.MIRROR  # OpenCV's: x right, y down, looking along +z
    K = lenses(cameras)
    painted, mask, hits = (np.load(request / f"{name}.npy", mmap_mode="r") for name in ("painted", "mask", "hits"))
    shape = mask.shape[1:]
    points, colours = [np.zeros((0, 3), np.float32)], [np.zeros((0, 3), np.uint8)]
    done: dict[str, Any] = {"frames": 0, "skipped": 0, "pixels": 0, "reach_m": round(far_m, 2)}
    for k in range(len(mask)):
        met = np.isfinite(hits[k][..., 0])
        unmet = mask[k] & ~met
        if not unmet.any():
            continue
        if stopped():
            done["stopped"] = True
            break
        try:
            answer = depth.metric(np.ascontiguousarray(painted[k][None]))
        except RuntimeError as error:  # the models stopped: what is lifted so far is kept
            done["error"] = str(error)[:300]
            break
        raw = np.asarray(answer["depth"][0], np.float32)  # at the size the model worked at
        model, flat = at_size(raw, shape), at_size(edges(raw) < EDGE, shape)  # silhouettes, at the model's own pixels
        sky = at_size(np.asarray(answer["sky"][0]), shape) > SKY if "sky" in answer else np.zeros(shape, bool)
        w2c = np.linalg.inv(c2w[k])
        mesh = (hits[k][met] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]  # the mesh's depth along the camera's look
        ok = (mesh > 0) & (model[met] > 0) & ~sky[met]
        if ok.sum() < MIN_HIT_SHARE * mask[k].size:
            done["skipped"] += 1
            continue
        z = model * math.exp(float(np.median(np.log(mesh[ok] / model[met][ok]))))
        keep = unmet & flat & ~sky & (z > 0) & (z <= far_m)
        points.append(rays_at(z, K[k], c2w[k])[keep].astype(np.float32))
        colours.append(painted[k][keep])
        done["frames"] += 1
        done["pixels"] += int(keep.sum())
    return np.concatenate(points), np.concatenate(colours), done


def unliftable(moment: Path, cameras: dict | None, depth: Depth | None) -> str | None:
    """Why the painted pixels of the scan in the folder ``moment`` that met no mesh cannot be placed by the depth models, or
    None: a request without ``cameras``, cameras in another convention than the training reads (``dataset.imagined_cameras``),
    a capture whose reach cannot be read (``dataset.reach``), or models that are not ready."""
    if cameras is None:
        return "the request has no cameras"
    try:
        dataset.imagined_cameras(cameras)
        dataset.reach(moment / "capture")
    except (OSError, ValueError) as error:
        return str(error)[:300]
    return "the depth models are not ready" if depth is None or depth.status()["state"] != "ready" else None


def write_views(folder: Path, request: Path, cameras: dict) -> int:
    """The request's painted frames as training views in ``folder``: ``NNNNN.jpg`` (unbadged, ffmpeg's ``JPEG_QUALITY``),
    ``NNNNN.png`` (``dataset.write_mask``: 255 painted, 0 real) and ``cameras.json`` (``cameras``), of the views through the
    stand's lens (``stand_views``); returns how many."""
    painted, mask = (np.load(request / f"{name}.npy", mmap_mode="r") for name in ("painted", "mask"))
    kept, cameras = stand_views(cameras)
    _, h, w, _ = painted.shape
    folder.mkdir()
    with subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "1",
         "-i", "pipe:0", "-q:v", JPEG_QUALITY, "-start_number", "0", str(folder / "%05d.jpg")],
        stdin=subprocess.PIPE,
    ) as encode:  # fmt: skip
        assert encode.stdin is not None
        for k in kept:  # a frame at a time: the clip is 97 MB at 832 x 480
            encode.stdin.write(np.ascontiguousarray(painted[k]).tobytes())
        encode.stdin.close()
        if encode.wait() != 0:
            raise RuntimeError("ffmpeg could not write the painted views")
    for number, k in enumerate(kept):
        dataset.write_mask(folder / f"{number:05d}.png", ~mask[k])
    (folder / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
    return len(kept)


def write(vault: Vault, moment: Path, request: Path, *, voxel_m: float, preempted: int = 0, depth: Depth | None = None,
          stopped: Callable[[], bool] = lambda: False) -> dict[str, Any]:  # fmt: skip
    """Write ``imagined/`` of the moment's folder from the painter's finished ``request`` folder, replacing what it
    held, and the ``imagined`` entry of its ``scene.json``; returns ``imagined.json``. ``preempted``: how many times
    this painting was stopped for a dropped video before it finished. ``depth``, the API's models (ready again after the
    painting), places the painted pixels that met no mesh (``depth_lift``), asking ``stopped`` before each frame; without
    them, or a request without ``cameras`` (C1), those pixels stay in the clip alone, and without ``cameras`` no views are kept."""
    run, asked = read_json(request / "run.json"), read_json(request / "request.json")
    points, colours = painted_points(request)
    cameras = asked.get("cameras")
    lifted: dict[str, Any] = {"frames": 0, "pixels": 0, "not": unliftable(moment, cameras, depth)}
    if lifted["not"] is None and depth is not None:
        more, tints, lifted = depth_lift(request, depth, dataset.reach(moment / "capture"), stopped)
        points, colours = np.concatenate([points, more]), np.concatenate([colours, tints])
    size = voxel_m
    records, counts = merge(points, colours, size) if len(points) else (np.zeros(0, RECORD), np.zeros(0, np.int64))
    while len(records) > MOST_POINTS:  # a coarser voxel, as ``dataset.voxel_merge`` grows its own
        size *= math.sqrt(len(records) / MOST_POINTS) * 1.05
        records, counts = merge(points, colours, size)
    staged = moment / f".{FOLDER}.new"
    shutil.rmtree(staged, ignore_errors=True)  # one left by a run that was killed
    staged.mkdir()
    (staged / "points.bin").write_bytes(records.tobytes())
    shutil.copyfile(request / "filled.mp4", staged / "chase.mp4")
    views = write_views(staged / VIEWS, request, cameras) if cameras is not None else 0
    info = {
        "made": datetime.now(UTC).isoformat(), "model": run["model"], "sampler": run.get("sampler"), "steps": run["steps"],
        "seconds": run["seconds"], "real_share": asked["real_share"], "painted_share": run["painted_share"],
        "points": len(records), "pixels": int(counts.sum()), "voxel_m": round(size, 4), "layout": LAYOUT, "views": views,
        "lifted": lifted, **({"preempted": preempted} if preempted else {}),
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
