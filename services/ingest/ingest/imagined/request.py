"""The view a model paints the rest of: a scan seen from the viewer's Live stand, with what no frame saw left blank.

``make`` turns a finished scan moment (``mesh/scene.glb``, ``mesh/frames/``, ``splat/cameras.json``) into the request
folder that ``services/painter/paint.py`` reads, and the lift (``ingest.imagined.lift``) reads back:

- ``src.npy`` (frames, h, w, 3) uint8: each pixel is the colour of the frame that saw that surface
  (``anyview.Scan.colour``: the frame's own depth of the mesh must agree within ``AGREE_M``), grey 128 where none did;
- ``mask.npy`` (frames, h, w) bool: True where nothing real is, the part the model paints;
- ``hits.npy`` (frames, h, w, 3) float32: the mesh point each pixel's ray meets, NaN where it meets none;
- ``reference.jpg``: the keyframe nearest the middle of the walk;
- ``request.json``: the painter's settings (``SETTINGS``), the rate, the prompt, ``real_share`` (the share of the
  clip's pixels that some frame saw), what the camera did, and ``cameras``: each view's camera, so that a painted
  frame can be a training view (docs/imagined-server.md, "What is painted").
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..splat.anyview import Scan
from ..vault import read_json
from . import Preempted

# What Wan 2.1 VACE 1.3B is run at: 480p, 4k+1 frames at 16 a second (about 5 s).
SIZE = (832, 480)  # px, width and height
FRAMES, FPS = 81, 16
CLIPS = 1  # one clip of FRAMES views spread over the whole walk: one painting a scan (more clips, as many paintings)
SEED = 0  # any fixed number: the same request paints the same way
# The sampler's settings (``paint.py``): rCM's distillation of the model's base, 4 network passes without guidance,
# from noise level 80 (the official rCM inference script's default steps and ``--sigma_max``). LEGACY is what request
# 67 measured on the RTX 5070 (docs/imagined-server.md): UniPC, 30 steps with guidance 5.0 (two passes a step) and
# flow shift 3.0, the model documentation's settings for 480p. Both paint ``SIZE`` and ``FRAMES`` from ``SEED``.
SETTINGS: dict[str, Any] = {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": 80.0}
LEGACY: dict[str, Any] = {"sampler": "unipc", "steps": 30, "guidance": 5.0, "shift": 3.0}
# Names nothing: the scan's own pixels already say what is there, and a noun that is wrong would be painted into them.
# It asks only that what is missing continue them, in the same light and as a photograph. Not measured against other
# wordings: the one clip painted so far (the Truck, 66% painted) used a sentence written by hand for that place.
PROMPT = "The same place, continuing naturally in the same light and style: a photographic, realistic phone video."

# Where the camera stands: the viewer's Live stand, the one the Splat view's Live and the day view follow, which is
# the view the owner watches (``LIVE_STAND`` in ``apps/viewer/src/lib/trackPlayer.ts``), with that stand's offsets in
# ``apps/viewer/src/lib/meshStand.ts``; both read from those files and checked against them by a test. Distances are
# in units, the scan's longest side over ``SIDE_PER_UNIT_M`` kept between ``UNIT_MIN_M`` and ``UNIT_MAX_M`` metres
# (``standUnit``); the camera stands ``BACK`` units behind the phone's heading and ``RISE`` over it, and looks at the
# point ``AHEAD`` units ahead of the phone at its own height (``OFFSETS``). The heading is the phone's level forward
# averaged over ``HEADING_SMOOTH_S`` seconds either side (``smoothedHeading``), and the heading before any is known is
# ``FIRST_HEADING`` (x, z).
LIVE_STAND = "behind"
BACK, RISE, AHEAD = 1.5, 0.75, 2.0
SIDE_PER_UNIT_M, UNIT_MIN_M, UNIT_MAX_M = 8.0, 0.6, 4.0
HEADING_SMOOTH_S, MIN_HEADING_RUN = 1.0, 0.1
FIRST_HEADING = (0.0, -1.0)
UP = np.array([0.0, 1.0, 0.0])
# The lens: the viewer's for a scan with a camera path (``SplatView.tsx``, ``MeshView.tsx``): a vertical field of view
# of the recording's long side (``cameras.json`` ``fov_long_deg``), at most ``FOV_MAX_DEG``.
FOV_MAX_DEG = 80.0
# The cameras' convention (``cameras.convention``, a token the training reads and checks): OpenCV's, as a track's
# ``frames.json`` (``ingest.videoscan.live``) has it; ``cameras.axes`` says it in words.
CONVENTION = "opencv"
AXES = (
    "c2w: camera axes x right, y down, z forward, to the world of mesh/scene.glb and the capture's poses "
    "(metres, +y up); K: pixels, the centre of pixel (i, j) at (i + 0.5, j + 0.5)"
)


def stand_unit(bounds: dict[str, list[float]]) -> float:
    """The scale of the stands in metres, from the mesh's ``bounds`` (``min`` and ``max``): ``standUnit``."""
    side = max(hi - lo for lo, hi in zip(bounds["min"], bounds["max"], strict=True))
    return min(max(side / SIDE_PER_UNIT_M, UNIT_MIN_M), UNIT_MAX_M)


def headings(t: np.ndarray, forward: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The unit heading (x, z) the stand takes at each time of ``at``, taken in order (``smoothedHeading``): the mean
    of the phone's level forward (``forward[k]`` at ``t[k]``, ascending) over the samples within ``HEADING_SMOOTH_S`` of
    the time, made unit. The time is held to the path's own span. When the mean is shorter than ``MIN_HEADING_RUN`` (no
    sample looks level, or they cancel) it is the heading before."""
    out, last = np.empty((len(at), 2)), np.array(FIRST_HEADING)
    run = np.hypot(forward[:, 0], forward[:, 2])
    level = np.where(run[:, None] > MIN_HEADING_RUN, forward[:, [0, 2]] / np.maximum(run, 1e-12)[:, None], 0.0)
    for i, time_s in enumerate(at):
        centre = min(max(time_s, t[0]), t[-1])
        near = (np.abs(t - centre) <= HEADING_SMOOTH_S) & (run > MIN_HEADING_RUN)
        total = level[near].sum(0)
        length = math.hypot(*total)
        if near.any() and length / near.sum() >= MIN_HEADING_RUN:
            last = total / length
        out[i] = last
    return out


def clip_times(cameras: dict[str, Any]) -> np.ndarray:
    """The video times (s) of the clip's ``FRAMES`` views: spread evenly over the whole walk."""
    return np.linspace(cameras["t"][0], cameras["t"][-1], FRAMES)


def stands(cameras: dict[str, Any], unit_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The camera's position and the point it looks at (each (``FRAMES``, 3)) at ``clip_times``, from the phone's pose
    then (linear between ``cameras``' samples, as ``poseAt``)."""
    t, position = np.array(cameras["t"]), np.array(cameras["position"])
    at = clip_times(cameras)
    phone = np.stack([np.interp(at, t, position[:, k]) for k in range(3)], 1)
    ahead = headings(t, np.array(cameras["forward"]), at)
    flat = np.stack([ahead[:, 0], np.zeros(len(at)), ahead[:, 1]], 1)
    return phone - flat * BACK * unit_m + UP * RISE * unit_m, phone + flat * AHEAD * unit_m


def view_cameras(
    eyes: np.ndarray, targets: np.ndarray, at: np.ndarray, vfov: float, size: tuple[int, int]
) -> dict[str, Any]:
    """``request.json``'s ``cameras``: the views as ``anyview.Scan.render`` draws them (square pixels, the centre of
    the picture on the axis, right = forward x world up, up = right x forward), in ``CONVENTION`` (``AXES``)."""
    width, height = size
    focal = 0.5 * height / math.tan(vfov / 2)
    c2w = []
    for eye, target in zip(eyes, targets, strict=True):
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, UP)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :4] = np.stack([right, -np.cross(right, forward), forward, eye], 1)
        c2w.append(np.round(pose, 6).tolist())
    K = [[round(focal, 4), 0.0, width / 2], [0.0, round(focal, 4), height / 2], [0.0, 0.0, 1.0]]
    times = [round(float(s), 4) for s in at]
    return {"size": [width, height], "K": K, "c2w": c2w, "t": times, "convention": CONVENTION, "axes": AXES}


def make(moment: Path, out: Path, *, stopped: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    """The request folder ``out`` of the scan moment's folder ``moment``; returns its ``request.json``. ``stopped`` is
    asked before each view, and raises ``Preempted`` when it says so. The moment must have its mesh, the mesh's frames and
    its camera path (``ingest.imagined.job.wanted`` asks)."""
    began = time.monotonic()
    scene, cameras = read_json(moment / "scene.json"), read_json(moment / "splat" / "cameras.json")
    frames = read_json(moment / "mesh" / "frames" / "index.json")["frames"]
    unit_m = stand_unit(scene["mesh"]["bounds"])
    eyes, targets = stands(cameras, unit_m)
    vfov = math.radians(min(FOV_MAX_DEG, cameras["fov_long_deg"]))
    scan = Scan.load(moment)
    width, height = SIZE
    out.mkdir(parents=True, exist_ok=True)
    src = np.lib.format.open_memmap(out / "src.npy", "w+", np.uint8, (FRAMES, height, width, 3))
    mask = np.lib.format.open_memmap(out / "mask.npy", "w+", np.bool_, (FRAMES, height, width))
    hits = np.lib.format.open_memmap(out / "hits.npy", "w+", np.float32, (FRAMES, height, width, 3))
    seen = 0.0
    for i, (eye, target) in enumerate(zip(eyes, targets, strict=True)):
        if stopped():
            raise Preempted
        view = scan.render(eye, target - eye, UP, vfov, width, height)
        src[i], mask[i], hits[i] = view.picture, ~view.drawn, view.points
        seen += float(view.drawn.mean())
    for array in (src, mask, hits):
        array.flush()
    middle = (cameras["t"][0] + cameras["t"][-1]) / 2
    nearest = min(frames, key=lambda f: abs(f["t"] - middle))
    shutil.copyfile(moment / "mesh" / "frames" / nearest["file"], out / "reference.jpg")
    request = {
        **SETTINGS, "size": list(SIZE), "frames": FRAMES, "seed": SEED, "fps": FPS, "clips": CLIPS, "prompt": PROMPT,
        "reference": False, "real_share": round(seen / FRAMES, 3), "stand": LIVE_STAND, "unit_m": round(unit_m, 3),
        "fov_deg": round(math.degrees(vfov), 2), "agree_m": scan.agree,
        "video_time_s": [cameras["t"][0], cameras["t"][-1]],
        "cameras": view_cameras(eyes, targets, clip_times(cameras), vfov, SIZE),
        "seconds": round(time.monotonic() - began, 1),
    }  # fmt: skip
    (out / "request.json").write_text(json.dumps(request, indent=1), encoding="utf-8")
    return request
