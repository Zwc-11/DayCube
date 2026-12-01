"""What moved, by geometry alone: the pixels that other views, taken at other times, look straight through.

A surface that stays where it is is seen at the same depth from every view that sees it. A walker is where they
are for a moment: a view taken a second later looks through the place they stood, to what is behind. That is the
free-space test, and it needs no model of what a person is. ``settle.consensus`` already counts, for each pixel,
the views that agree with it (``hit``) and those that look through it (``ahead``), but over the ``NEIGHBOURS``
nearest views, which are near in time too: a slow walker is still where they were for those, so they agree, and the
walker is kept, at every place they stood. Here the views are those at least ``MOVER_GAP_S`` away in time.

A person who stands where they are for the whole clip is not a mover: they were there, and every view agrees.

The test is not exact: the depth model's answer for a static place differs between views (a scale of its own for
each window, patches of the picture that it gets wrong), and a view that disagrees by more than the pair's own spread
looks through it. On three static captures the first version of this test marked 11.6 to 14.9 % of the pixels, every
one false (``docs/live.md``, "The free-space test on a static scene"). Four limits bring that under
``STATIC_FALSE_MAX``: a view looks through a place only by a clear margin (``MOVER_BEHIND``, ``MOVER_BEHIND_M``),
only places nearer than ``MOVER_REACH_M`` are tested, more views are asked (``MOVER_VIEWS``) and a speck smaller than
``MOVER_OPEN`` is not a mover (the test's marks are opened before they are grown).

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
# whole picture. 32, from the sweep of ``docs/live.md`` ("The free-space test on a static scene"; one knob changed from
# the leading setting): 16 left 2.4 % of the truck capture marked, 48 and 64 found fewer of the man ahead (0.32 and 0.30
# of his pixels against 0.43 at 32). It is
# twice what it was, and each view costs about 98 ms at 504 x 378 (measured on 2 cores) so a keyframe's picture costs
# up to about twice what it did.
MOVER_VIEWS = 32
# A view looks through a place when its own surface lies behind the place by more than this many of the pair's
# spreads (``settle.sight``'s ``tol``, 3 median absolute deviations of the pair's ``rel`` over the places both see).
# A view that is nearer than that but further than ``tol`` says neither that it agrees nor that it looks through.
# From the same sweep, one knob changed from the leading setting: 1.5 left 1.6 % of TUM's pixels marked.
MOVER_BEHIND = 2.0
# ... and by at least this many metres (the depth model's own answers on a static place differ by more than a pair's
# ``tol`` where ``tol`` is small, at close range: 0.5 m left 2.3 % of TUM's pixels marked). A walker
# is seen through from a view that sees the wall behind them, a metre or more away.
MOVER_BEHIND_M = 1.0
# Only the places nearer than this many metres (along the camera's z) are asked about: the depth model's answer for
# the far field disagrees between views by metres (false beyond it: 4.6 to 27 % of the pixels, at most 1.3 % within),
# and the people the person model finds in the real walk (a phone video of a busy concourse) are 97 % within it (82 % within 3 m).
MOVER_REACH_M = 7.0
# A mark is kept when it is wider than this many pixels at ``LIVE_DEPTH_W`` columns of the grid, on both sides (the
# mask is opened: eroded, then grown by as much): the false marks that are left are specks of a pixel or two, the
# mark of a person is not. 2 is from the sweep (none left 2.6 % of TUM's pixels marked, 2.8 % of the truck's).
MOVER_OPEN = 2
# The most of a static scene that the test may mark, which is the most it may cost the memory: 2 % of its pixels (the
# spec of this change, S18e). ``tests/test_movers.py`` holds the test to it on a static hall whose depth disagrees
# between views as the depth model's does, and ``docs/live.md`` has what it marks of three real ones.
STATIC_FALSE_MAX = 0.02


def band(width: int, pixels: int = MOVER_GROW) -> int:
    """How many pixels ``pixels`` (a rim given at ``LIVE_DEPTH_W`` columns: ``MOVER_GROW``, or ``people.PEOPLE_GROW``) are
    on a map ``width`` columns wide (at least one)."""
    return max(1, -(-pixels * width // LIVE_DEPTH_W))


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


def erode(mask: np.ndarray, pixels: int) -> np.ndarray:
    """``mask`` (h, w) with every pixel within ``pixels`` of an unset one also unset (the opposite of ``grow``; the
    picture's edge is not unset)."""
    return ~grow(~mask, pixels)


def opened(mask: np.ndarray) -> np.ndarray:
    """``mask`` (h, w; the track's grid) without its specks: eroded and grown back by ``MOVER_OPEN`` as ``band``
    says at its width."""
    reach = band(mask.shape[1], MOVER_OPEN)
    return grow(erode(mask, reach), reach)


def vote(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, t: float, scene: dict, times: np.ndarray,
         smooth: list[np.ndarray], step: int) -> np.ndarray:  # fmt: skip
    """Which of every ``step``-th pixel of ``depth`` (h, w; metres, along the camera's z; ``K`` at its size; camera to
    world ``c2w``, OpenCV axes) are movers at time ``t`` (s): the mask (ceil(h / step), ceil(w / step)), opened (``MOVER_OPEN``) and not
    grown. ``scene`` holds the keyframes' ``depth``, ``K`` and ``c2w`` and ``times`` their seconds."""
    d = depth[::step, ::step]
    P = lift(d, K, c2w, step).reshape(-1, 3)
    use = np.flatnonzero(np.abs(times - t) >= MOVER_GAP_S)
    ahead, hit = np.zeros(len(P), np.int16), np.zeros(len(P), np.int16)
    if len(use):
        for j in settle.nearest(scene, c2w[:3, 3], c2w[:3, 2], use, MOVER_VIEWS):
            s = settle.sight(P, scene, j, smooth)
            if s is not None:
                # it looks through when its surface is behind the place by a margin and by metres, and agrees within the spread
                ahead += s.seen & (s.rel < -MOVER_BEHIND * s.tol) & (-s.rel * s.ds >= MOVER_BEHIND_M)
                hit += s.seen & (np.abs(s.rel) <= s.tol)
    mover = (ahead >= MOVER_MIN_VIEWS) & (ahead >= MOVER_SHARE * (ahead + hit))
    near = (d > 0) & (d < MOVER_REACH_M)  # no depth is nothing to look through; the far field is not asked
    return opened(mover.reshape(d.shape) & near)


def mover_mask(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, t: float, scene: dict, times: np.ndarray, *,
               smooth: list[np.ndarray] | None = None) -> np.ndarray:  # fmt: skip
    """The movers in a picture that is not a keyframe, against the keyframes: ``depth`` (h, w) is the picture's depth
    in metres, ``K`` its intrinsics at that size (``scene``'s own convention), ``c2w`` its camera in the keyframes'
    world (OpenCV axes) and ``t`` its second; ``scene`` (``depth`` (n, h, w) in metres, ``K``, ``c2w``) and ``times``
    (n,) are the keyframes'. Returns bool at the track's grid (``live.thin_step`` of the picture's width: at most
    ``LIVE_DEPTH_W`` columns), opened and grown by ``MOVER_GROW``. ``smooth`` is ``settle.smooth_maps(scene)``, which a
    caller that asks about many pictures makes once."""
    smooth = settle.smooth_maps(scene) if smooth is None else smooth
    mask = vote(depth, K, c2w, t, scene, np.asarray(times, np.float64), smooth, thin_step(depth.shape[1]))
    return grow(mask, band(mask.shape[1]))


def movers(scene: dict, times: np.ndarray) -> list[np.ndarray]:
    """The mover mask (bool, at the map's size) of each keyframe of ``scene`` (``depth`` (n, h, w) in metres, ``K`` at
    the map's size, ``c2w`` in OpenCV axes), taken at ``times`` (n,) seconds. The mask is made on the track's grid and
    opened there, repeated to the map's size and grown there by ``MOVER_GROW`` as ``band`` says."""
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
