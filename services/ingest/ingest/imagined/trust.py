"""Which real pixels of a view are worth keeping, and which keyframes show best what a clip looks at.

A view drawn from a place no frame stood (``anyview.Scan``) has wrong pixels among the real ones: a surface one frame saw and no
other confirms, a colour out of place because a camera or the mesh is, a walker smeared over the ground behind them. The
painter must keep what it is told is real, so it is told of the trusted ones alone (``levels``):

- ``KEPT``: at least ``MIN_AGREE`` of the other frames that saw the surface show the colour shown, within ``NEAR_COLOUR``; a
  surface that one frame alone saw has nobody to confirm it;
- ``DOUBTFUL``: real, but not that: the painter paints it again, and may be shown it as a hint;
- ``GONE``: no frame saw it, or the frame shown has a mover there: never shown to the painter.

The two thresholds are the second bend of a sweep against the simulated walk's truth (``eval/imagined/keep.py``; docs/imagined-server.md,
"Repair"): 68% of the real pixels at 16.6 dB, where all of them are at 14.2. More pixels were not worth more for being farther
from a silhouette, nor for a wider rim round the movers, so neither is asked.

``references`` picks the keyframes the painter is shown whole: together they saw the most of what the clip looks at, those with
fewer people first.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from ..splat.anyview import EDGE, NEAR_M, Scan, View, unit

GONE, DOUBTFUL, KEPT = 0, 1, 2
MIN_AGREE = 0.5
NEAR_COLOUR = 48  # of 255, on the channel that differs most
# ``references`` looks at every STRIDE-th view of the clip and every STRIDE-th row and column of it: 11 x 60 x 104 points of a
# clip of 81 views at 832 x 480, enough to tell which frame saw most of them.
STRIDE = 8


class Sight(NamedTuple):
    """What each frame (a row) makes of some surface points (a column each): whether it ``saw`` the point; the ``colour`` it
    shows there (uint8, 0 where it did not see it); the ``turn``, 1 - cosine between its direction and the view's (infinite
    where it did not see it); and whether it has a ``mover`` at that pixel."""

    saw: np.ndarray
    colour: np.ndarray
    turn: np.ndarray
    mover: np.ndarray


class Evidence(NamedTuple):
    """What speaks for each pixel (h, w) of a view: how many frames saw the surface (``seers``, 0 where nothing is drawn); the
    share of the others among them whose colour is within ``NEAR_COLOUR`` of the one shown (``agree``, 0 where there is no other);
    and whether the frame shown has a ``mover`` at that pixel."""

    seers: np.ndarray
    agree: np.ndarray
    mover: np.ndarray


def mover_masks(moment: Path) -> list[np.ndarray | None]:
    """Where each of the mesh's frames shows something that moved (``splat.frames``: ``NNNNNN.mover.png``, bool, at the mover map's
    own size); None for a frame that has none."""
    folder = moment / "mesh" / "frames"
    listed = json.loads((folder / "index.json").read_text(encoding="utf-8"))["frames"]
    return [np.asarray(Image.open(folder / f["mover"])) > 0 if "mover" in f else None for f in listed]


def crowds(movers: Sequence[np.ndarray | None]) -> np.ndarray:
    """The share (n,) of each frame's picture that is movers, from ``mover_masks``."""
    return np.array([0.0 if m is None else m.mean() for m in movers])


def look(scan: Scan, movers: Sequence[np.ndarray | None], points: np.ndarray, eye: np.ndarray) -> Sight:
    """What each frame of ``scan`` makes of the (n, 3) surface ``points`` looked at from ``eye``: ``Scan.colour``'s own rule of
    which frame saw what (the mesh in front of the frame is at the point's distance), kept for every frame and not only the best."""
    count, n = len(scan), len(points)
    sight = Sight(np.zeros((count, n), bool), np.zeros((count, n, 3), np.uint8), np.full((count, n), np.inf, np.float32),
                  np.zeros((count, n), bool))  # fmt: skip
    mine = unit(points - eye)
    for j in range(count):
        forward, right, up, (fx, fy, cx, cy) = scan.camera(j)
        q = points - scan.eyes[j]
        z = q @ forward
        ahead = np.maximum(z, 1e-6)
        u, v = cx + fx * (q @ right) / ahead, cy - fy * (q @ up) / ahead
        inside = np.flatnonzero((z > NEAR_M) & (u > EDGE) & (u < 1 - EDGE) & (v > EDGE) & (v < 1 - EDGE))

        def at(picture: np.ndarray, where: np.ndarray, u: np.ndarray = u, v: np.ndarray = v) -> np.ndarray:
            return picture[(v[where] * picture.shape[0]).astype(int), (u[where] * picture.shape[1]).astype(int)]

        saw = inside[np.abs(at(scan.seen[j], inside) - z[inside]) < scan.agree]
        sight.saw[j, saw] = True
        sight.colour[j, saw] = at(scan.pictures[j], saw)
        sight.turn[j, saw] = 1 - (mine[saw] * unit(q[saw])).sum(1)
        mask = movers[j]
        if mask is not None:
            sight.mover[j, saw] = at(mask, saw)
    return sight


def evidence(
    scan: Scan, movers: Sequence[np.ndarray | None], view: View, eye: np.ndarray, near_colour: int = NEAR_COLOUR
) -> Evidence:
    """What speaks for the real pixels of ``view``, drawn from ``eye``; ``movers`` are the frames' masks."""
    sight = look(scan, movers, view.points[view.drawn], eye)
    seers = sight.saw.sum(0)
    shown = np.argmin(sight.turn, 0)  # the frame whose colour ``Scan.render`` drew
    column = np.arange(len(shown))
    gap = np.abs(sight.colour.astype(np.int16) - sight.colour[shown, column].astype(np.int16)).max(-1)
    like = ((gap <= near_colour) & sight.saw).sum(0) - 1  # the frame shown is like itself
    out = Evidence(*(np.zeros(view.drawn.shape, kind) for kind in (np.uint8, np.float32, np.bool_)))
    out.seers[view.drawn] = np.minimum(seers, 255)
    out.agree[view.drawn] = like / np.maximum(seers - 1, 1)
    out.mover[view.drawn] = sight.mover[shown, column]
    return out


def levels(found: Evidence) -> np.ndarray:
    """``GONE``, ``DOUBTFUL`` or ``KEPT`` for each pixel (h, w; uint8) of the view ``found`` speaks of."""
    real = (found.seers > 0) & ~found.mover
    return np.where(real, np.where(found.agree >= MIN_AGREE, KEPT, DOUBTFUL), GONE).astype(np.uint8)


def references(
    scan: Scan, movers: Sequence[np.ndarray | None], hits: np.ndarray, eyes: np.ndarray, most: int
) -> list[int]:
    """The keyframes, at most ``most``, that together saw the most of what a clip looks at (``hits``: (n, h, w, 3), the mesh
    points of its pixels; ``eyes``: (n, 3)), best first: each is the one that saw the most points none before it did, times the
    share of its picture that is not a mover. Fewer where no other frame adds a point."""
    points = np.asarray(hits[::STRIDE, ::STRIDE, ::STRIDE])
    met = np.isfinite(points[..., 0])
    if not met.any():
        return []
    saw = np.concatenate([look(scan, movers, points[k][met[k]], eyes[::STRIDE][k]).saw for k in range(len(points))], 1)
    calm = 1 - crowds(movers)
    picked: list[int] = []
    while len(picked) < most:
        gain = saw.sum(1) * calm
        best = int(np.argmax(gain))
        if gain[best] <= 0:
            break
        picked.append(best)
        saw = saw & ~saw[best]
    return picked
