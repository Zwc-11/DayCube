"""What stands where no frame saw anything when no model paints it: the video's own sky colour above the horizon and the
nearest ground colour below it; in a room, which has no sky, the nearest colour everywhere. It is what a painting must beat (``eval/imagined/score.py``), and what the painter may start
from in place of grey (``request.Repair.holes``).

Numpy only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..splat.anyview import Scan

# The sky's colour is told from the keyframes' pixels that look up and meet no mesh, where they are at least this share of all the
# keyframes' pixels: under it the holes in a room's ceiling would be a sky. Chosen, not measured.
SKY_LEAST = 0.02
# Of those pixels the half that looks highest: the mesh also lacks far roofs and tree tops near the horizon. On the simulated walk
# the half gives 17.2 dB over the sky's part of what no frame saw, all of them 16.6, the highest tenth 17.1.
SKY_HIGHEST = 0.5
# Colour channels are compared and kept in float32 while they are spread.
TINY = 1e-6


def halved(x: np.ndarray) -> np.ndarray:
    """``x`` (h, w, c) summed over 2 x 2 pixels, an odd side's last row or column on its own."""
    h, w = x.shape[:2]
    x = np.pad(x, ((0, h % 2), (0, w % 2), (0, 0)))
    return x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2]


def doubled(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """``x`` (h, w, c) at twice its size, cut to ``shape``, linear between the pixels' centres."""
    for axis, size in enumerate(shape):
        at = (np.arange(size) + 0.5) / 2 - 0.5
        low = np.clip(np.floor(at).astype(int), 0, x.shape[axis] - 1)
        high = np.minimum(low + 1, x.shape[axis] - 1)
        part = np.clip(at - low, 0, 1).astype(np.float32).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        x = np.take(x, low, axis) * (1 - part) + np.take(x, high, axis) * part
    return x


def spread(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """``picture`` (h, w, 3) uint8 with every pixel outside ``known`` (h, w) filled from the nearest known colours, coarse to
    fine: the push-pull of Gortler et al., "The Lumigraph" (1996). As it was where nothing is known."""
    if not known.any():
        return picture
    weight = known[..., None].astype(np.float32)
    levels = [np.concatenate([picture * weight, weight], -1)]
    while max(levels[-1].shape[:2]) > 1:
        levels.append(halved(levels[-1]))
    out = levels[-1][..., :3] / np.maximum(levels[-1][..., 3:], TINY)
    for level in levels[-2::-1]:
        colour, weight = level[..., :3], level[..., 3:]
        share = np.minimum(weight, 1)
        out = colour / np.maximum(weight, TINY) * share + doubled(out, level.shape[:2]) * (1 - share)
    return np.where(known[..., None], picture, np.clip(np.rint(out), 0, 255).astype(np.uint8))


def sky_colour(scan: Scan) -> np.ndarray | None:
    """The sky's colour (3,) uint8: the median of the ``SKY_HIGHEST`` share of the keyframes' pixels that look above the horizon and
    meet no mesh. None where those are under ``SKY_LEAST`` of all pixels: a room, or a walk that never saw the sky."""
    from ..splat.anyview import directions, grid, unit

    found, heights, pixels = [], [], 0
    for j, picture in enumerate(scan.pictures):
        h, w = scan.seen[j].shape
        height = unit(directions(*grid(w, h), *scan.camera(j)))[..., 1]
        rows, columns = np.nonzero((height > 0) & np.isinf(scan.seen[j]))
        scale = picture.shape[0] // h
        found.append(picture[rows * scale, columns * scale])
        heights.append(height[rows, columns])
        pixels += h * w
    sky, height = np.concatenate(found), np.concatenate(heights)
    if len(sky) < max(1, SKY_LEAST * pixels):
        return None
    return np.median(sky[height >= np.quantile(height, 1 - SKY_HIGHEST)], 0).astype(np.uint8)


def fill(picture: np.ndarray, known: np.ndarray, rises: np.ndarray, sky: np.ndarray | None) -> np.ndarray:
    """``picture`` (h, w, 3) uint8 with every pixel outside ``known`` filled without a model: ``sky`` where its ray ``rises``
    above the horizon, and below it the nearest known colour from below it. Without a ``sky`` (None) every pixel takes the
    nearest known colour."""
    if sky is None:
        return spread(picture, known)
    out = spread(picture, known & ~rises)
    return np.where(known[..., None], picture, np.where(rises[..., None], sky, out)).astype(np.uint8)


def rises(c2w: np.ndarray, focal: float, size: tuple[int, int]) -> np.ndarray:
    """Which pixels (h, w) of the camera ``c2w`` (4 x 4, OpenCV's axes, the world's y up) with the focal length ``focal`` (px),
    the centre of its picture of ``size`` (width, height) on the axis, look above the horizon."""
    width, height = size
    right = (np.arange(width) + 0.5 - width / 2) / focal * c2w[1, 0]
    down = (np.arange(height) + 0.5 - height / 2) / focal * c2w[1, 1]
    return right[None, :] + down[:, None] + c2w[1, 2] > 0
