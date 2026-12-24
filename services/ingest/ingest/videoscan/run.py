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
from pathlib import Path

import numpy as np

from ..items.models import poses_python
from ..items.poses import METRIC_MODEL, VIDEO_MODEL
from ..phone.importer import import_phone
from ..splat import mesh
from ..splat.run import mesh_moment, splat_moment
from ..vault import Vault
from . import bundle, capture, join, keyframes, movers, original, people, settle
from .join import SHARED, WINDOW
from .keyframes import SIDE
from .live import Live
from .warm import Depth

MODEL = VIDEO_MODEL  # the models and why these are in ``ingest.items.poses``, the one list of them
SCAN_FPS = 10  # at most this many frames a second are scanned for motion
STEP = 0.12  # motion between keyframes, as a fraction of the picture's diagonal
MOST = 120  # at most this many keyframes
BETWEEN_MOST = 120  # and this many frames between those that share too little (``bundle.Between``): as many pictures again to match
METRIC_FRAMES = 8  # keyframes the metric model looks at
FEWEST = 6  # fewer keyframes are no world: the pose check in ``splat.dataset.build`` needs 5 pairs of neighbours

# The steps a scan goes through, in plain words for whoever follows it (the viewer's chip), as ``step`` is told them.
READING, STARTING, MEASURING = "Reading the video", "Starting the depth models", "Measuring depth"
ALIGNING = "Lining up the cameras"
SCALING, MOVING, FILING = "Setting the scale", "Finding what moves", "Filing it"
PREVIEW, MESH = "Making the preview", "Building the world"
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
            step: Step | None = None, live: Live | None = None, loaded: bool = False,
            find_people: people.Find | None = None, refine: bundle.Refine | None = None) -> dict:  # fmt: skip
    """Write the capture of ``video`` into ``out``; returns its ``capture.json``. ``see(pictures)``
    answers a window of keyframes (n, h, w, 3) with ``w2c`` (n, 3, 4), ``K``, ``depth`` and ``conf``
    in its own frame and unit; ``metric(pictures)``, one keyframe, with ``depth`` in metres (for a
    focal length of 300 px) and ``sky`` where the model has one. ``model`` and ``metric_model`` are
    their names, kept in ``capture.json``. ``step`` is told which step it is at (``READING``, ``STARTING`` while
    the first window loads the models, ``MEASURING`` with the windows done and to do, ``SCALING``); with
    ``loaded``, the models are in memory already and the first window is ``MEASURING`` 0 of N like the rest,
    not ``STARTING``. ``say`` has the same in lines for a terminal. With ``live``, the video's first picture goes through ``see`` alone
    before the video is scanned for motion, and is published at once; each window's keyframes are published as
    it is joined (``Live``). Nothing else changes with it. ``find_people(pictures)`` is the person model
    (``people.Find``): what it finds is added to the free-space test's masks, so that ``movers/`` and ``movers_share`` are
    the union; where it is None, or fails (it is said in one line), the capture has the free-space masks alone and
    ``people: null``. ``refine`` puts the joined cameras and depth right by what the pictures share (``bundle.put_right``, told as
    ``ALIGNING``), before anything is made of them; where it is None, or its own checks fail, or it does, they stay as they were joined, and
    ``capture.json``'s ``refined`` says which. ``live`` has shown the keyframes as they were joined by then. Raises ValueError, before a model runs on the keyframes, for a video whose camera does not move
    enough for ``FEWEST`` keyframes."""
    started = time.monotonic()
    step = step or no_step
    see, metric = capture.at_aspect(see), capture.at_aspect(metric)
    step(READING, 0, 0)
    info = keyframes.describe(video)
    fps = min(SCAN_FPS, info.fps)
    if live is not None:
        first = keyframes.grab(video, fps, info, np.array([0]), SIDE)
        live.first(first[0], see(first))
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
        if finished or loaded:
            step(MEASURING, finished, windows)
        else:  # the first window loads the models, and a load is not "0 of N" for however long it takes
            step(STARTING, 0, 0)

    grown = None if live is None else lambda done: live.grown(pictures, idx / fps, done)
    scene = join.join(see, pictures, WINDOW, SHARED, say, measured, grown)

    def people_in(pictures: np.ndarray) -> people.Found | None:
        """The people in the ``pictures``, or None: a scan never fails because of the person model."""
        if find_people is None:
            return None
        try:
            return people.find(find_people, pictures, scene["depth"].shape[1:])
        except Exception as error:
            say(f"people: not found, the free-space masks alone ({type(error).__name__}: {error})")
            return None

    def between(gaps: list[int]) -> bundle.Between | None:
        """The frames read between the keyframes ``gaps`` and the next ones, ``BETWEEN_MOST`` at the most, evenly taken; None where there are none."""
        there = np.array([(i, k) for k in gaps for i in range(idx[k] + 1, idx[k + 1])], int).reshape(-1, 2)
        if not len(there):
            return None
        number, after = there[
            np.unique(np.linspace(0, len(there) - 1, min(BETWEEN_MOST, len(there))).round().astype(int))
        ].T
        more = keyframes.grab(video, fps, info, number, SIDE)
        who = people_in(more)
        share = (number - idx[after]) / (idx[after + 1] - idx[after])
        return bundle.Between(more, after, share, None if who is None else np.stack(who.masks))

    found, refined, looked = None, None, None
    if refine is not None:
        step(ALIGNING, 0, 0)
        found = people_in(pictures)  # their matches would tell where they went, not where the camera did
        who = None if found is None else np.stack(found.masks)
        looked = settle.looks(metric, pictures, METRIC_FRAMES)
        size = settle.sizes(looked, scene, who)  # matches say nothing of how large what they tie together is
        right, refined = bundle.put_right(refine, pictures, settle.sized(scene, size), who, say, between)
        refined["size"] = np.exp(size[list(looked)]).round(3).tolist()
        scene = right if refined["status"] == "refined" else scene
    step(SCALING, 0, 0)
    looked = looked or settle.looks(metric, pictures, METRIC_FRAMES)
    scale, sky, sky_share = settle.metres(looked, scene)
    scene = settle.level(scene, settle.surface_up(scene, settle.up_axis(scene["c2w"])), scale)
    depth, trust = settle.settle(scene, sky)
    say(f"metres per model unit {scale:.3f}; trusted pixels: {100 * (trust == 2).mean():.0f}% backed, "
        f"{100 * (trust == 1).mean():.0f}% alone")  # fmt: skip
    step(MOVING, 0, 0)
    moving = movers.movers({**scene, "depth": depth}, idx / fps)
    say(f"movers: {100 * movers.share(moving):.1f}% of the keyframes' pixels (free space)")
    if refine is None:
        found = people_in(pictures)
    if found is not None:
        moving = people.union(moving, found)
        say(f"movers: {100 * movers.share(moving):.1f}% with the people ({100 * movers.share(found.masks):.1f}%, "
            f"{found.model} {found.version})")  # fmt: skip
    made = capture.write(out, video, info, fps, idx, scene, depth, trust, scale=scale, sky=sky_share,
                         model=model, metric_model=metric_model, started=started, moving=moving, people=found,
                         refined=refined)  # fmt: skip
    say(
        f"capture: {len(idx)} frames at {made['video'][0]}x{made['video'][1]}, depth {made['depth'][0]}x{made['depth'][1]}"
    )
    return made


def scan_video(vault: Vault, video: Path, *, frames: int = MOST, model: str = MODEL, train: bool = False,
               say: Callable[[str], None] = print, step: Step | None = None, depth: Depth | None = None,
               live: Live | None = None) -> dict:  # fmt: skip
    """Make ``video`` a scan moment of the vault: its capture (``convert``, with Depth Anything 3
    ``model`` and ``METRIC_MODEL`` in the ``services/poses`` environment), imported as a LiDAR scan
    is, then its point preview (with ``train``, its trained splat too) and, with Open3D, its mesh.
    Returns the ``day`` and ``moment``, the capture's ``capture.json``, the name of the kept ``original`` video
    and the ``splat`` and ``mesh`` entries of its scene (``mesh`` is None without Open3D). The video is copied into the
    moment as it is (``original``), before anything else is made from the world: the track is made from it.
    ``step`` is told the step it is at (the step names above, and the depth windows done); ``say`` has the lines
    for a terminal. ``depth`` is models already loaded
    (the API's, ``warm.Depth``, whose ``model`` is the one used); without it the scan loads its own, while the video is read, and lets them go at its end. ``live`` is told what is seen as it is. The first
    window is told as ``STARTING`` unless the models were ready when the scan began (``depth.status()``)."""
    if poses_python() is None:
        raise RuntimeError(NO_POSES_APP if os.environ.get("DAYCUBE_DESKTOP") == "1" else NO_POSES_CHECKOUT)
    step = step or no_step
    own = depth is None
    depth = depth or Depth(model)
    loaded = depth.status()["state"] == "ready"  # asked before ``start``: a scan that starts them waits for the load
    depth.start()  # a no-op for models already loaded; else they load while the video is decoded

    with tempfile.TemporaryDirectory() as folder:
        try:
            made = convert(video, Path(folder), see=depth.video, metric=depth.metric, model=depth.model, frames=frames,
                           say=say, step=step, live=live, loaded=loaded, find_people=depth.people,
                           refine=getattr(depth, "refine", None))  # fmt: skip
        finally:
            if own:
                depth.close()
        step(FILING, 0, 0)
        days = import_phone(vault, [Path(folder)], transcribe=False, say=say)["days"]
    day, written = next(iter(days.items()))
    moment = written["moments"][0]
    kept = original.keep(vault.day_path(day) / "moments" / moment, video)
    step(PREVIEW, 0, 0)
    splat = splat_moment(vault, day, moment, train=train, say=say)
    meshed = None
    if mesh.available():
        step(MESH, 0, 0)
        meshed = mesh_moment(vault, day, moment, say=say)
    return {"day": day, "moment": moment, "capture": made, "original": kept, "splat": splat, "mesh": meshed}
