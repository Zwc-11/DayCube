"""The frames that saw a scan's mesh, for the viewer to colour it from.

The mesh is coloured per vertex at 4 cm, a blur beside the video, which saw every surface sharply.
Beside the mesh the viewer gets those frames as pictures and where each was taken from, and colours
every pixel of the mesh from the frames that looked at that spot (projective texturing). Nothing
is baked into a texture: on two real captures with frames held out, projecting reached 15.9 and
13.8 dB against 12.2 and 11.6 for the point preview, where Open3D's baked atlas
(``project_images_to_albedo``) reached 12.5 dB and took 338 s.

**Which frames.** A depth model's capture holds keyframes only, and every usable one is written. A
scanner films 30 a second: about one a second is written, the sharpest of each stretch
(``dataset.sharpness`` and ``dataset.choose``, as for the training set). At most ``most`` either
way. A frame is usable by the training set's rule (``dataset.usable_frames``): a pose, and past the
capture's settling period.

**What is written.** ``folder/000000.jpg``... in time order, at most ``long_side`` px on the long
side and never larger than the video, and ``folder/index.json``: the pictures' size and, per
picture, its file, time, position, forward and up (``run.camera_poses``: world metres, y up, an
OpenGL camera looking along its -z) and intrinsics as fractions of the picture. A point at camera
coordinates (X right, Y up, Z back; in front means Z < 0) lands at ``u = cx + fx * X / -Z`` and
``v = cy - fy * Y / -Z``, ``v`` measured down from the top.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import dataset
from .run import camera_poses

MOST = 120  # pictures at most: a depth model's capture has no more keyframes (``videoscan.run.MOST``)
LONG_SIDE = 960  # px on a picture's long side at most
INTRINSICS = ("fx", "fy", "cx", "cy")


def picture_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    """The video's size scaled down to ``long_side`` on its long side, never up, each side rounded
    down to an even number (a JPEG's chroma is half the size of its luma)."""
    long = max(width, height)
    scaled = min(long_side, long)
    return width * scaled // long // 2 * 2, height * scaled // long // 2 * 2


def pick(
    video: Path,
    video_size: tuple[int, int],
    count: int,
    odo: dataset.Odometry,
    source: dataset.Source,
    most: int,
    say: Callable[[str], None],
) -> np.ndarray:
    """The numbers of the video frames to write, in time order, at most ``most``. ``video_size``:
    its width and height; ``count``: its packets."""
    n = min(count, len(odo.frame))
    if source.reach_m is not None:
        # Keyframes alone: there is no blur to choose by, so equal scores keep the first frame of
        # each stretch, which is every frame while there are no more than ``most``.
        return dataset.choose(np.zeros(n), most, dataset.usable_frames(odo, n, source))
    say(f"Scoring {n} frames for sharpness")
    scores = dataset.sharpness(video, *video_size)[:n]  # a video can decode a frame short of its packet count
    usable = dataset.usable_frames(odo, len(scores), source)
    t = odo.t[: len(scores)][usable]
    seconds = float(t[-1] - t[0]) if len(t) else 0.0
    return dataset.choose(scores, min(most, max(1, math.ceil(seconds))), usable)  # a part of a second counts


def entries(odo: dataset.Odometry, picks: np.ndarray, width: int, height: int) -> list[dict]:
    """``index.json``'s frames, one per pick. ``odo``'s intrinsics are in the video's pixels
    (``width`` x ``height``), its principal point counted from the first pixel's centre; the
    picture's fractions are measured from its edge, half a pixel outside that."""
    pose = camera_poses(odo.c2w[picks])
    fx, fy, cx, cy = odo.K[picks].T
    fractions = np.stack([fx / width, fy / height, (cx + 0.5) / width, (cy + 0.5) / height], 1)
    return [
        {
            "file": f"{k:06d}.jpg",
            "t": round(float(odo.t[i]), 3),
            "position": pose["position"][k],
            "forward": pose["forward"][k],
            "up": pose["up"][k],
        }
        | {name: round(float(v), 6) for name, v in zip(INTRINSICS, fractions[k], strict=True)}
        for k, i in enumerate(picks)
    ]


def write(
    capture: Path,
    video: Path,
    folder: Path,
    *,
    most: int = MOST,
    long_side: int = LONG_SIDE,
    say: Callable[[str], None] = print,
) -> dict:
    """Write the capture's frames and their ``index.json`` to ``folder``, replacing what it held, and
    return ``{"index": "<folder name>/index.json", "count", "size", "bytes"}`` (``bytes``: the
    folder's). The folder is made beside it and moved into place, so a failure leaves the old one."""
    width, height, count = dataset._video_size(video)
    odo = dataset.read_odometry(capture, width, height)
    picks = pick(video, (width, height), count, odo, dataset.read_source(capture), most, say)
    if not len(picks):
        raise ValueError(f"no frame of {video.name} has a pose past the capture's settling period")
    size = picture_size(width, height, long_side)
    say(f"Writing {len(picks)} frames at {size[0]}x{size[1]} for the mesh's colour")
    staged = folder.with_name(f".{folder.name}.new")
    shutil.rmtree(staged, ignore_errors=True)  # one left by a run that was killed
    try:
        dataset.extract(video, picks, staged, size)  # its second output, a small copy, is not used
        for k in range(len(picks)):  # extract numbers its pictures with 5 digits
            (staged / f"{k:05d}.jpg").rename(staged / f"{k:06d}.jpg")
        index = {"size": list(size), "frames": entries(odo, picks, width, height)}
        (staged / "index.json").write_text(json.dumps(index), encoding="utf-8")
        if folder.exists():
            shutil.rmtree(folder)
        staged.rename(folder)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return {
        "index": f"{folder.name}/index.json",
        "count": len(picks),
        "size": list(size),
        "bytes": sum(p.stat().st_size for p in folder.iterdir()),
    }
