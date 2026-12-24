"""A clip that starts and ends on a real photograph: the camera leaves from where the phone stood at a keyframe near the walk's
start, eases back to the stand it follows the walk from, and returns to a keyframe near its end (``ends``).

The clip's first and last views are those keyframes themselves, nothing of them painted, so the lens there is the
phone's: the widest crop of the photograph in the clip's shape (``lens``). It eases to the stand's lens with the camera
(``leave_and_return``), so a view's focal length is its own; every camera stays exact. FixAnything (arXiv 2608.23549), which
repairs bad renderings with a video model, draws clips that pass through at least two of the true pictures and puts those in
their place; first and last frames are conditions VACE was trained on (arXiv 2503.07598, "Data construction").
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from PIL import Image

# How many views the camera takes from the photograph to the stand, and back: 1 s at 16 a second, four of the model's latent
# frames. Chosen, not measured.
EASE = 16
# The photographs are looked for in this share of the walk at either end, among those whose movers take no more than ``CROWD`` of the
# picture above the fewest there: a walk can end on somebody close who fills half of the picture. Chosen, not measured.
REACH, CROWD = 0.1, 0.05


class Lens(NamedTuple):
    focal: float  # px of the clip's picture
    box: tuple[float, float, float, float]  # the photograph's part it shows: left, top, right, bottom as shares of it


def ends(t: np.ndarray, crowd: np.ndarray) -> tuple[int, int]:
    """The keyframes (at the times ``t``, ascending; ``crowd``: the share of each one's picture that is movers) a clip leaves from
    and returns to: the outermost at either end that is not crowded (``REACH``, ``CROWD``)."""
    reach = REACH * (t[-1] - t[0])
    first, last = np.flatnonzero(t <= t[0] + reach), np.flatnonzero(t >= t[-1] - reach)
    calm = [side[crowd[side] <= crowd[side].min() + CROWD] for side in (first, last)]
    return int(calm[0][0]), int(calm[1][-1])


def lens(frame: dict[str, Any], size: tuple[int, int]) -> Lens:
    """The widest lens whose view of ``size`` (width, height) the photograph ``frame`` (``mesh/frames/index.json``'s entry) fills."""
    width, height = size
    # The slopes the photograph holds on both sides of its axis, and above and below it.
    across = min(frame["cx"], 1 - frame["cx"]) / frame["fx"]
    down = min(frame["cy"], 1 - frame["cy"]) / frame["fy"]
    focal = max(width / 2 / across, height / 2 / down)
    u, v = width / 2 / focal * frame["fx"], height / 2 / focal * frame["fy"]
    return Lens(focal, (frame["cx"] - u, frame["cy"] - v, frame["cx"] + u, frame["cy"] + v))


def photograph(picture: np.ndarray, box: tuple[float, float, float, float], size: tuple[int, int]) -> np.ndarray:
    """The part ``box`` (``Lens``) of ``picture`` (h, w, 3) uint8 at ``size`` (width, height)."""
    h, w = picture.shape[:2]
    left, top, right, bottom = box
    crop = (max(left * w, 0.0), max(top * h, 0.0), min(right * w, float(w)), min(bottom * h, float(h)))
    return np.asarray(Image.fromarray(picture).resize(size, Image.Resampling.BICUBIC, box=crop))


def pose(position: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The camera at ``position`` looking along ``forward`` with ``up`` upwards in its picture, as a 4 x 4 camera-to-world
    matrix in OpenCV's axes (x right, y down, z forward)."""
    ahead = np.asarray(forward, float) / np.linalg.norm(forward)
    right = np.cross(ahead, up)
    right /= np.linalg.norm(right)
    out = np.eye(4)
    out[:3, :4] = np.stack([right, -np.cross(right, ahead), ahead, np.asarray(position, float)], 1)
    return out


def between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The camera ``share`` of the way from ``a`` to ``b`` (4 x 4): its place, look and up each on the line between theirs."""
    mix = a * (1 - share) + b * share
    return pose(mix[:3, 3], mix[:3, 2], -mix[:3, 1])


def leave_and_return(
    stand: np.ndarray, focal: float, first: tuple[np.ndarray, float], last: tuple[np.ndarray, float]
) -> tuple[np.ndarray, np.ndarray]:
    """The clip's cameras (n, 4, 4) and focal lengths (n,): the ``stand``'s (n, 4, 4; ``focal``), but the first is ``first`` and the
    last is ``last`` (a camera and its focal length), with ``EASE`` views of easing (smoothstep) after and before them, the focal
    length on a line of its logarithm."""
    n = len(stand)
    c2w, lenses = stand.copy(), np.full(n, float(focal))
    for step in range(min(EASE, (n + 1) // 2)):
        x = step / EASE
        share = x * x * (3 - 2 * x)
        for k, (camera, length) in ((step, first), (n - 1 - step, last)):
            c2w[k] = between(camera, stand[k], share)
            lenses[k] = length ** (1 - share) * focal**share
    return c2w, lenses
