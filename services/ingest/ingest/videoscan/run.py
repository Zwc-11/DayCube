"""``daycube scan-video``: a plain video into the vault as a scan, with its 3D.

``convert`` writes the capture (``capture``) from the models' answers; ``scan_video`` runs the two
real models for it, imports the capture as a scan moment like any LiDAR scan's, and makes the point
preview and, with Open3D installed, the mesh (``ingest.splat``). The moment says its depth is a
model's estimate, not a measurement.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..items.models import Poses, poses_python
from ..items.poses import METRIC_MODEL, VIDEO_MODEL
from ..phone.importer import import_phone
from ..splat import mesh
from ..splat.run import mesh_moment, splat_moment
from ..vault import Vault
from . import capture, join, keyframes, settle

MODEL = VIDEO_MODEL  # the models and why these are in ``ingest.items.poses``, the one list of them
SIDE = 640  # pixels on the long side of the pictures handed to the models
SCAN_FPS = 10  # at most this many frames a second are scanned for motion
STEP = 0.12  # motion between keyframes, as a fraction of the picture's diagonal
MOST = 120  # at most this many keyframes
WINDOW, SHARED = 6, 2  # keyframes the model sees at once, and those two neighbouring windows share
METRIC_FRAMES = 8  # keyframes the metric model looks at
FEWEST = 6  # fewer keyframes are no world: the pose check in ``splat.dataset.build`` needs 5 pairs of neighbours

# The steps a scan goes through, in plain words for whoever follows it (the viewer's chip), as ``step`` is told them.
READING, STARTING, MEASURING = "Reading the video", "Starting the depth models", "Measuring depth"
SCALING, FILING, PREVIEW, MESH = "Setting the scale", "Filing it", "Making the preview", "Building the world"
# What a scan that cannot start says. The desktop app sets ``DAYCUBE_DESKTOP`` for every Python child
# (``layout.rs::python_env``), and there the environment is the "3D from video" pack: its name is the one
# on the tools page (``apps/desktop/ui/tools.html``) and the tray's item is ``tray.rs``'s.
NO_POSES_APP = 'Install the "3D from video" pack first: the tray icon › Doctor and GPU packs…'
NO_POSES_CHECKOUT = "The pose models' environment is not installed: uv sync --project services/poses"
Step = Callable[[str, int, int], None]  # ``step(name, done, total)``: ``total`` is 0 for a step with no count


def no_step(name: str, done: int, total: int) -> None:
    """For a caller that does not follow the steps."""


def convert(video: Path, out: Path, *, see: join.Look, metric: join.Look, model: str = MODEL,
            metric_model: str = METRIC_MODEL, frames: int = MOST, say: Callable[[str], None] = print,
            step: Step | None = None) -> dict:  # fmt: skip
    """Write the capture of ``video`` into ``out``; returns its ``capture.json``. ``see(pictures)``
    answers a window of keyframes (n, h, w, 3) with ``w2c`` (n, 3, 4), ``K``, ``depth`` and ``conf``
    in its own frame and unit; ``metric(pictures)``, one keyframe, with ``depth`` in metres (for a
    focal length of 300 px) and ``sky`` where the model has one. ``model`` and ``metric_model`` are
    their names, kept in ``capture.json``. ``step`` is told which step it is at (``READING``, ``STARTING`` while
    the first window loads the models, ``MEASURING`` with the windows done and to do, ``SCALING``); ``say``
    has the same in lines for a terminal. Raises
    ValueError, before a model runs, for a video whose camera does not move enough for ``FEWEST`` keyframes."""
    started = time.monotonic()
    step = step or no_step
    step(READING, 0, 0)
    info = keyframes.describe(video)
    fps = min(SCAN_FPS, info.fps)
    motion, sharp = keyframes.scan(video, fps, info)
    idx = keyframes.pick(motion, sharp, STEP, frames)
    say(f"{video.name}: {info.duration:.1f} s, {len(motion)} scanned, {len(idx)} keyframes")
    if len(idx) < FEWEST:
        raise ValueError(
            f"{video.name}: {len(idx)} keyframes, and a world needs {FEWEST}: the camera has to move "
            f"(a walk, a pan) for the video to show the scene from different places"
        )
    pictures = keyframes.grab(video, fps, info, idx, SIDE)

    def measured(finished: int, windows: int) -> None:
        if finished:
            step(MEASURING, finished, windows)
        else:  # the first window loads the models, and a load is not "0 of N" for however long it takes
            step(STARTING, 0, 0)

    scene = join.join(see, pictures, WINDOW, SHARED, say, measured)
    step(SCALING, 0, 0)
    scale, sky, sky_share = settle.metres(metric, pictures, scene, METRIC_FRAMES)
    scene = settle.level(scene, settle.surface_up(scene, settle.up_axis(scene["c2w"])), scale)
    depth, trust = settle.settle(scene, sky)
    say(f"metres per model unit {scale:.3f}; trusted pixels: {100 * (trust == 2).mean():.0f}% backed, "
        f"{100 * (trust == 1).mean():.0f}% alone")  # fmt: skip
    made = capture.write(out, video, info, fps, idx, scene, depth, trust, scale=scale, sky=sky_share,
                         model=model, metric_model=metric_model, started=started)  # fmt: skip
    say(
        f"capture: {len(idx)} frames at {made['video'][0]}x{made['video'][1]}, depth {made['depth'][0]}x{made['depth'][1]}"
    )
    return made


class Child:
    """A pose model in a process of its own, started at its first call and ended by ``close``: the
    two models are used one after the other, never together (12 GB of GPU memory)."""

    def __init__(self, model: str) -> None:
        self.model, self.stack, self.poses = model, ExitStack(), None

    def __call__(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        if self.poses is None:
            self.poses = self.stack.enter_context(Poses(self.model))
        return self.poses(pictures)

    def close(self) -> None:
        self.stack.close()
        self.poses = None


def scan_video(vault: Vault, video: Path, *, frames: int = MOST, model: str = MODEL, train: bool = False,
               say: Callable[[str], None] = print, step: Step | None = None) -> dict:  # fmt: skip
    """Make ``video`` a scan moment of the vault: its capture (``convert``, with Depth Anything 3
    ``model`` and ``METRIC_MODEL`` in the ``services/poses`` environment), imported as a LiDAR scan
    is, then its point preview (with ``train``, its trained splat too) and, with Open3D, its mesh.
    Returns the ``day`` and ``moment``, the capture's ``capture.json`` and the ``splat`` and ``mesh``
    entries of its scene (``mesh`` is None without Open3D). ``step`` is told the step it is at (the step
    names above, and the depth windows done); ``say`` has the lines for a terminal."""
    if poses_python() is None:
        raise RuntimeError(NO_POSES_APP if os.environ.get("DAYCUBE_DESKTOP") == "1" else NO_POSES_CHECKOUT)
    step = step or no_step
    see, metric = Child(model), Child(METRIC_MODEL)

    def measure(pictures: np.ndarray) -> dict[str, np.ndarray]:
        see.close()  # the first model leaves the GPU before the second is loaded
        return metric(pictures)

    with tempfile.TemporaryDirectory() as folder:
        try:
            made = convert(video, Path(folder), see=see, metric=measure, model=model, frames=frames, say=say, step=step)
        finally:
            see.close()
            metric.close()
        step(FILING, 0, 0)
        days = import_phone(vault, [Path(folder)], transcribe=False, say=say)["days"]
    day, written = next(iter(days.items()))
    moment = written["moments"][0]
    step(PREVIEW, 0, 0)
    splat = splat_moment(vault, day, moment, train=train, say=say)
    meshed = None
    if mesh.available():
        step(MESH, 0, 0)
        meshed = mesh_moment(vault, day, moment, say=say)
    return {"day": day, "moment": moment, "capture": made, "splat": splat, "mesh": meshed}
