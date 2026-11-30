"""What the viewer draws of a scan while it is still at work: pictures, cameras and depth, in a folder.

``Live`` writes into the folder the API serves at ``/jobs/{id}/live`` (docs/api.md, docs/live.md). Its
files are written once each and never change; ``frames.json`` lists them and is the only file replaced:

- ``<key>.jpg``: the picture the models were shown (``run.SIDE`` px on the long side), JPEG at quality 85
  (``items.store.jpeg`` writes it with FFmpeg, whose ``-q:v 4`` quantises as libjpeg's quality 85 does: a mean
  luma step of 16.4 against 17.3, measured);
- ``<key>.f16``: its depth, along the camera's z, as little-endian float16, row-major, ``w`` x ``h`` as
  ``frames.json`` says, 0 where it is unknown;
- ``frames.json``: ``{version, stage, frames}``. ``version`` grows by one on each write. ``stage`` is
  ``first`` (one frame, the video's first picture, in a frame of its own: the camera at the identity), then
  ``windows`` (every keyframe so far, in the one frame the windows are joined in). A frame has its ``key``,
  keyframe ``index``, ``t`` seconds into the video, ``K`` (3 x 3, at the picture's size), ``c2w`` (4 x 4,
  camera to world, OpenCV axes: x right, y down, z forward), and the ``image`` and ``depth`` files with sizes.

Units are the models': the first window's, not metres, until the scan is settled and filed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..items.store import jpeg
from ..vault import atomic_text

# The viewer draws a grid of at most this many columns from a depth map (docs/live.md): wider depth is halved.
LIVE_DEPTH_W = 256
F16_MAX = float(np.finfo(np.float16).max)  # a depth past this is not a float16's: it is clipped, not infinite
FILE = "frames.json"


def no_publish(stage: str) -> None:
    """For a caller that does not follow what is published."""


def thin_step(width: int) -> int:
    """Every how many pixels ``thin`` takes of a map ``width`` columns wide: 1, 2, 4... the first that leaves at most
    ``LIVE_DEPTH_W`` columns."""
    step = 1
    while -(-width // step) > LIVE_DEPTH_W:
        step *= 2
    return step


def thin(depth: np.ndarray) -> np.ndarray:
    """A depth map (h, w) as float16, halved while wider than ``LIVE_DEPTH_W`` by taking every other pixel (a mean
    would put depth between the two sides of a silhouette, where there is none). What is not a depth is 0."""
    step = thin_step(depth.shape[1])
    depth = depth[::step, ::step]
    return np.clip(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), 0.0, F16_MAX).astype("<f2")


class Live:
    """The frames of one scan, published into ``folder``. ``published(stage)`` is told after each write of
    ``frames.json``; ``say`` has what could not be written (the scan goes on: the next write carries it)."""

    def __init__(
        self, folder: Path, published: Callable[[str], None] = no_publish, say: Callable[[str], None] = print
    ) -> None:
        self.folder, self.published, self.say = folder, published, say
        self.version, self.stage, self.frames = 0, "none", []

    def first(self, picture: np.ndarray, answer: dict[str, np.ndarray]) -> None:
        """Publish the video's first ``picture`` (h, w, 3) as the ``first`` stage, with the video model's
        ``answer`` for it alone: its depth and intrinsics, and the identity for a camera."""
        self.frames = [self._frame("first", 0, 0.0, picture, np.eye(4), answer["K"][0], answer["depth"][0])]
        self._write("first")

    def grown(self, pictures: np.ndarray, times: np.ndarray, scene: dict[str, np.ndarray]) -> None:
        """Publish, as the ``windows`` stage, every keyframe ``scene`` has so far (``join.join``'s), in place of the
        first frame. ``pictures`` and ``times`` (seconds) are all the scan's keyframes'; a keyframe already
        published is not written again, since the windows laid after it do not move it."""
        have = len(self.frames) if self.stage == "windows" else 0
        self.frames = self.frames[:have] + [
            self._frame(f"k{k:03d}", k, float(times[k]), pictures[k], scene["c2w"][k], scene["K"][k], scene["depth"][k])
            for k in range(have, len(scene["c2w"]))
        ]  # fmt: skip
        self._write("windows")

    def _frame(self, key: str, index: int, t: float, picture: np.ndarray, c2w: np.ndarray, K: np.ndarray,
               depth: np.ndarray) -> dict[str, Any]:  # fmt: skip
        """Write the frame's files; its entry for ``frames.json``. ``K`` is at the depth map's size."""
        h, w = picture.shape[:2]
        jpeg(picture, self.folder / f"{key}.jpg", max(h, w))
        small = thin(depth)
        (self.folder / f"{key}.f16").write_bytes(small.tobytes())
        K = np.array(K, np.float64)
        K[0] *= w / depth.shape[1]  # the picture's size, not the map's: the model's centre counts from a pixel's corner
        K[1] *= h / depth.shape[0]
        return {"key": key, "index": index, "t": t, "K": K.tolist(), "c2w": np.asarray(c2w, np.float64).tolist(),
                "image": {"name": f"{key}.jpg", "w": w, "h": h},
                "depth": {"name": f"{key}.f16", "w": small.shape[1], "h": small.shape[0]}}  # fmt: skip

    def _write(self, stage: str) -> None:
        text = json.dumps({"version": self.version + 1, "stage": stage, "frames": self.frames})
        try:
            atomic_text(self.folder / FILE, text)
        except OSError as error:  # on Windows a reader that has the file open stops its replacement
            self.say(f"live view: {error}")
            return
        self.version, self.stage = self.version + 1, stage
        self.published(stage)
