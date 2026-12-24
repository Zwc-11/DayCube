"""The two depth models, kept loaded: ``ingest/items/poses.py --serve`` in the poses environment, as a child
process that answers one request at a time. The same child runs the person model (``people``,
``ingest.videoscan.people``), loaded by its first request: one process, one torch and one card, not a second child, and a
person model that cannot be loaded (no weights, no package) answers that one request with an error and does not touch the
depth models. So do the matching models and the bundle adjustment that put a scan's cameras right (``refine``,
``ingest.videoscan.bundle``).

A scan used to start a process, load DA3-BASE, then load DA3METRIC-LARGE: 9.9 s and 19.8 s cold on an
RTX 5070 (docs/splat.md). ``Depth`` loads both once, when the API starts, and every scan after it asks the
models that are already in memory. ``video`` and ``metric`` are what ``join.Look`` and ``settle.metres`` call.
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..items import poses
from ..items.models import poses_python
from .join import WINDOW
from .keyframes import SIDE

log = logging.getLogger("daycube.depth")
OFF: dict[str, Any] = {"state": "off", "device": None, "load_s": None, "warm_s": None, "error": None}  # no child
# What the child runs once on blank pictures before it says ready (``poses.py --serve --warm``): each shape a scan
# asks for, as (model, pictures): the first picture alone through the video model (the live view's first frame), a
# window of keyframes through it, and one keyframe through the metric model. A first call costs more than the
# calls after it (6.1 s for 6 pictures on an RTX 5070, docs/splat.md); this is where it is paid, not by a drop.
# The pictures are 16:9, ``SIDE`` px on the long side (640 x 360): what ``keyframes.grab`` hands the models for
# a 1080p or 4K video, a screen recording or a phone held across, the most common shape. A 4:3 or an upright video
# may meet a shape that is not warmed here; how much of a first call's cost depends on the shape is not measured.
WARM_SHAPES = (("video", 1), ("video", WINDOW), ("metric", 1))
WARM_SIZE = (SIDE, SIDE * 9 // 16)  # width, height
EXIT_S = 10  # a child asked to leave that is still there after this long is killed (it may be mid-load)


class Depth:
    """Depth Anything 3 in a child process: ``video(pictures)`` and ``metric(pictures)`` take a shot's pictures
    (N, H, W, 3) and return what ``poses.answer`` gives. The child is started by ``start`` (which does not wait
    for the load) or by the first call, and again by the next call after it died. ``video_model`` names another
    Depth Anything 3 model than ``poses.VIDEO_MODEL`` for ``video``. The child runs ``WARM_SHAPES`` before it
    is ready: ``status()["warm_s"]`` is the seconds that took."""

    def __init__(self, video_model: str = poses.VIDEO_MODEL) -> None:
        self.model = video_model
        # Seconds of the last call, from its request to its answer; a load it waited for is not in them.
        self.last_call_s: float | None = None
        self._busy = threading.Lock()  # one request at a time: the child has one input
        self._guard = threading.Lock()  # the child and what is known of it
        self._child: subprocess.Popen[str] | None = None
        self._folder: tempfile.TemporaryDirectory[str] | None = None  # where pictures and answers pass
        self._ready = threading.Event()  # set when the child has said it is ready, or has ended
        self._status: dict[str, Any] = dict(OFF)

    def start(self) -> None:
        """Begin loading the models without waiting for them; nothing to do while a child is alive."""
        with self._guard:
            if self._child is not None and self._child.poll() is None:
                return
            python = poses_python()
            if python is None:
                raise RuntimeError("The pose models' environment is not installed")
            self._drop_folder()
            warm = ",".join(f"{kind}:{count}:{WARM_SIZE[0]}x{WARM_SIZE[1]}" for kind, count in WARM_SHAPES)
            self._folder = tempfile.TemporaryDirectory()
            self._ready = threading.Event()
            self._status = {**OFF, "state": "loading"}
            self._child = subprocess.Popen(
                [str(python), str(Path(poses.__file__)), "--serve", self._folder.name, self.model, "--warm", warm],
                text=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
            args = (self._child, self._ready)
            threading.Thread(target=self._await, args=args, name="depth-ready", daemon=True).start()

    def _await(self, child: subprocess.Popen[str], ready: threading.Event) -> None:
        """Wait for the child's first line: ``ready <device name> <seconds to load> <seconds to warm>``, or the end
        of its output."""
        assert child.stdout is not None
        words = child.stdout.readline().split()
        if words[:1] == ["ready"] and len(words) > 3:
            status = {"state": "ready", "device": " ".join(words[1:-2]), "load_s": float(words[-2]),
                      "warm_s": float(words[-1]), "error": None}  # fmt: skip
        else:
            status = {**OFF, "state": "failed", "error": f"The depth models stopped while loading (exit {child.wait()}); "
                      "their own messages are in the API's log"}  # fmt: skip
            log.warning(status["error"])
        with self._guard:
            if self._child is child:  # not an earlier child's, ended after a newer one began
                self._status = status
        ready.set()

    def status(self) -> dict[str, Any]:
        """``state`` (``loading``, ``ready``, ``failed`` or ``off``), the ``device`` the models are on, the seconds
        they took to load (``load_s``) and to run once on each shape a scan asks for (``warm_s``) and, when
        ``failed``, the ``error``."""
        with self._guard:
            if self._status["state"] == "ready" and self._child is not None and self._child.poll() is not None:
                self._status = {**self._status, "state": "failed", "error": "The depth models stopped"}
            return dict(self._status)

    def video(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        """A window of keyframes through ``poses.VIDEO_MODEL``: cameras, intrinsics, depth and confidence."""
        return self._ask("video", pictures)

    def metric(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        """Keyframes through ``poses.METRIC_MODEL``: depth in metres (for a 300 px focal length) and sky."""
        return self._ask("metric", pictures)

    def people(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        """Pictures (N, H, W, 3) through the person model (``poses.PEOPLE_MODEL``): ``masks`` (N, H, W; 1 where a person is, at
        the pictures' size) and the ``model``, ``version`` and ``score`` that made them. The first call loads the model. A
        model that cannot be run (no weights, no package) raises RuntimeError, and the depth models go on."""
        return self._ask("people", pictures)

    def refine(self, pictures: np.ndarray, scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The keyframes ``pictures`` (N, H, W, 3) and the ``scene`` made of them (``c2w``, ``K``, ``depth`` and, where known,
        ``people`` and which are to stay ``still``) through the matching models and the bundle adjustment: ``bundle.refine``'s answer, its ``record`` as JSON. The
        first call loads the models. RuntimeError where they cannot be run (an older pack), and the depth models go on."""
        return self._ask("refine", pictures, scene)

    def _ask(
        self, kind: str, pictures: np.ndarray, scene: dict[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        with self._busy:
            self.start()
            self._ready.wait()
            status, child, folder = self.status(), self._child, self._folder
            if status["state"] != "ready" or child is None or folder is None:
                raise RuntimeError(status["error"] or "The depth models are not running")
            assert child.stdin is not None and child.stdout is not None
            shot = Path(folder.name) / "shot.npy"
            began = time.perf_counter()
            np.save(shot, pictures)
            if scene is not None:
                np.savez(shot.with_suffix(".scene.npz"), **scene)
            with contextlib.suppress(OSError):  # it ended since the status was read: the reply is the end of its output
                child.stdin.write(f"{kind} shot\n")
                child.stdin.flush()
            reply = child.stdout.readline().strip()
            if reply != "shot":
                why = reply.removeprefix("error shot ")
                what = {"people": "The person model", "refine": "The matching models"}.get(kind, "The depth models")
                raise RuntimeError(f"{what} failed: {why}" if reply else "The depth models stopped")
            with np.load(shot.with_suffix(".npz")) as answer:
                found = dict(answer)
            self.last_call_s = time.perf_counter() - began
            return found

    def close(self) -> None:
        """End the child (it leaves at the end of its input) and forget it."""
        with self._guard:
            child, self._child = self._child, None
            self._status = dict(OFF)
            self._ready.set()  # a call waiting for the load finds the child gone
            self._drop_folder()
        if child is not None:
            assert child.stdin is not None and child.stdout is not None
            with contextlib.suppress(OSError):
                child.stdin.close()  # the end of its input: it leaves after the request it is at
            try:
                child.wait(timeout=EXIT_S)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdout.close()  # after it left: a call blocked on its output has been given the end of it

    def _drop_folder(self) -> None:
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None
