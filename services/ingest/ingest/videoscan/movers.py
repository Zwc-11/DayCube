"""What moved, by geometry alone: the pixels that other views, taken at other times, look straight through.

A surface that stays where it is is seen at the same depth from every view that sees it. A walker is where they
are for a moment: a view taken a second later looks through the place they stood, to what is behind. That is the
free-space test, and it needs no model of what a person is. ``settle.consensus`` already counts, for each pixel,
the views that agree with it (``hit``) and those that look through it (``ahead``), but over the ``NEIGHBOURS``
nearest views, which are near in time too: a slow walker is still where they were for those, so they agree, and the
walker is kept, at every place they stood. Here the views are those at least ``MOVER_GAP_S`` away in time.

A person who stands where they are for the whole clip is not a mover: they were there, and every view agrees.

- ``movers``: the masks of a capture's keyframes (``capture.write`` keeps them, ``splat`` leaves them out);
- ``mover_mask``: the same test for a picture that is not a keyframe, against the keyframes (``track``).

The test is made on every ``live.thin_step``-th pixel of a view (the grid the track keeps, at most ``LIVE_DEPTH_W``
columns), and the keyframes' masks are repeated back to the map's size: it costs what a track's frame costs.
"""

from __future__ import annotations

import numpy as np

from . import settle
from .join import lift
from .live import LIVE_DEPTH_W, thin_step

# A walker moves about 1.4 m a second (a typical walking speed) and is about 0.45 m across the shoulders: after a
# second they have moved more than their own width, so a view that far in time looks through where they were.
MOVER_GAP_S = 1.0
# A pixel is a mover when this share of the views that see its place (those that agree with it or look through it;
# a view whose own nearer surface hides the place says nothing) look through it: a majority.
MOVER_SHARE = 0.5
# ... and at least this many do. Two, so that one view with a wrong depth (a flying pixel at its silhouette, a pane of
# glass) cannot make a pixel a mover.
MOVER_MIN_VIEWS = 2
# The mask is grown by this many pixels at ``LIVE_DEPTH_W`` columns, the width of ``join.edges``' silhouette band (a
# pixel on each side of a depth step): the depth at a mover's edge is a blend of it and what is behind, which no view
# looks through. At the map's own width it is this much wider in proportion (``band``).
MOVER_GROW = 2
# At most this many views are asked about a pixel: the nearest to the camera, among those that look the way it does
# and are far enough in time. A view far from it sees little of its picture, and each costs a projection of the
# whole picture. 16 is 2.7 times ``settle.NEIGHBOURS``; measured on
# 2 cores: 98 ms a view at 504 x 378, so under 2 s a keyframe at the map's own size.
MOVER_VIEWS = 16


def band(width: int) -> int:
    """How many pixels ``MOVER_GROW`` is on a map ``width`` columns wide (at least one)."""
    return max(1, -(-MOVER_GROW * width // LIVE_DEPTH_W))


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    """``mask`` (h, w) with every pixel within ``pixels`` (a square's reach) of one that is set also set."""
    out = mask.copy()
    for axis, size in ((0, mask.shape[0]), (1, mask.shape[1])):
        reach = out.copy()
        for k in range(1, min(pixels, size - 1) + 1):
            low, high = [slice(None)] * 2, [slice(None)] * 2
            low[axis], high[axis] = slice(k, None), slice(None, -k)
            reach[tuple(low)] |= out[tuple(high)]
            reach[tuple(high)] |= out[tuple(low)]
        out = reach
    return out


def vote(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, t: float, scene: dict, times: np.ndarray,
         smooth: list[np.ndarray], step: int) -> np.ndarray:  # fmt: skip
    """Which of every ``step``-th pixel of ``depth`` (h, w; metres, along the camera's z; ``K`` at its size; camera to
    world ``c2w``, OpenCV axes) are movers at time ``t`` (s): the mask (ceil(h / step), ceil(w / step)), not grown.
    ``scene`` holds the keyframes' ``depth``, ``K`` and ``c2w`` and ``times`` their seconds."""
    d = depth[::step, ::step]
    P = lift(d, K, c2w, step).reshape(-1, 3)
    use = np.flatnonzero(np.abs(times - t) >= MOVER_GAP_S)
    ahead, hit = np.zeros(len(P), np.int16), np.zeros(len(P), np.int16)
    if len(use):
        for j in settle.nearest(scene, c2w[:3, 3], c2w[:3, 2], use, MOVER_VIEWS):
            s = settle.sight(P, scene, j, smooth)
            if s is not None:
                ahead += s.seen & (s.rel < -s.tol)
                hit += s.seen & (np.abs(s.rel) <= s.tol)
    mover = (ahead >= MOVER_MIN_VIEWS) & (ahead >= MOVER_SHARE * (ahead + hit))
    return mover.reshape(d.shape) & (d > 0)  # a pixel with no depth is nothing to look through


def mover_mask(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, t: float, scene: dict, times: np.ndarray, *,
               smooth: list[np.ndarray] | None = None) -> np.ndarray:  # fmt: skip
    """The movers in a picture that is not a keyframe, against the keyframes: ``depth`` (h, w) is the picture's depth
    in metres, ``K`` its intrinsics at that size (``scene``'s own convention), ``c2w`` its camera in the keyframes'
    world (OpenCV axes) and ``t`` its second; ``scene`` (``depth`` (n, h, w) in metres, ``K``, ``c2w``) and ``times``
    (n,) are the keyframes'. Returns bool at the track's grid (``live.thin_step`` of the picture's width: at most
    ``LIVE_DEPTH_W`` columns), grown by ``MOVER_GROW``. ``smooth`` is ``settle.smooth_maps(scene)``, which a caller
    that asks about many pictures makes once."""
    smooth = settle.smooth_maps(scene) if smooth is None else smooth
    mask = vote(depth, K, c2w, t, scene, np.asarray(times, np.float64), smooth, thin_step(depth.shape[1]))
    return grow(mask, band(mask.shape[1]))


def movers(scene: dict, times: np.ndarray) -> list[np.ndarray]:
    """The mover mask (bool, at the map's size) of each keyframe of ``scene`` (``depth`` (n, h, w) in metres, ``K`` at
    the map's size, ``c2w`` in OpenCV axes), taken at ``times`` (n,) seconds. The mask is made on the track's grid,
    repeated to the map's size and grown there by ``MOVER_GROW`` as ``band`` says."""
    smooth = settle.smooth_maps(scene)
    times = np.asarray(times, np.float64)
    out = []
    for i in range(len(times)):
        h, w = scene["depth"][i].shape
        step = thin_step(w)
        coarse = vote(scene["depth"][i], scene["K"][i], scene["c2w"][i], float(times[i]), scene, times, smooth, step)
        out.append(grow(np.repeat(np.repeat(coarse, step, 0), step, 1)[:h, :w], band(w)))
    return out


def share(masks: list[np.ndarray] | np.ndarray) -> float:
    """The share of all the pixels of ``masks`` that are movers."""
    total = sum(m.size for m in masks)
    return float(sum(int(np.count_nonzero(m)) for m in masks)) / total if total else 0.0
