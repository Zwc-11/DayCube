"""What moves in a track's photographs, as pieces: each person (or other thing that moves) of a picture on one plane of its own, and cut out at the picture's own size.

A depth model's depth of a person near the lens is not one surface: an arm, a coat's edge and what is between them are steps, and a camera a little to the side sees them torn apart.
Nobody is seen torn, and a flat person seen from a step aside looks right. So ``planes`` gives each piece the plane that fits its depth, and ``matte`` says how much of each of
the photograph's pixels is the piece's: the scan's mask is coarse and grown past the person (``people.PEOPLE_GROW``), so what lies behind the plane is taken off its rim and its edge is laid
on the photograph's own (a guided filter, He, Sun and Tang 2010, with the picture's grey as the guide). A depth model's distance of somebody near the lens jumps from picture to picture, and
from the side they would jump with it: ``steadied`` follows each piece through the pictures and takes the jumps out. ``splat.replay`` writes the planes and the mattes.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..videoscan import movers
from ..videoscan.bundle import components

UNNAMED = 255  # the ids file's byte for what moves and is no known thing (``videoscan.ids``)
LEAST = 30  # samples a piece has at least, of the track's 252 on the long side: fewer have no plane, and are the still world's. Chosen, not measured
SPLIT = 1.35  # two parts of one blob whose depths leave a gap this wide between them (a ratio) are two pieces. Chosen on a real walk
NEAR_PLANE = 0.2  # log depth: the samples a plane is fitted on lie this near the piece's middle depth
BEHIND = 0.1  # log depth: a sample of the mask's rim this far behind the plane is what the piece hides
RIM = 5  # samples from the mask's edge that may be the background's, of 256 on the long side: the mask was grown by 3, and is a sample or two off
PAST = 3  # samples that a plane goes on past its piece: more than the matte's reach
LEAN = 1.25  # a plane's depth stays within this ratio of the piece's middle depth; a plane that leans more than it can know is flattened
SAME_PIECE = 0.4  # two pieces of neighbouring frames are one when they share this much of what they cover together. Chosen on a real walk
STEADY_S = 1.0  # a piece's distance is read off the line through its distances this long before and after. Chosen on a real walk
FEATHER_PX = 6  # the guided filter's reach at a picture 640 px long: two of the track's samples and a little. Chosen on a real walk
SMOOTH = 1e-3  # ... and its smoothing (the paper's epsilon, for a guide of 0 to 1)


def blobs(mask: np.ndarray) -> np.ndarray:
    """The connected parts of ``mask`` (h, w), numbered from 1; 0 outside it."""
    h, w = mask.shape
    at = np.arange(h * w).reshape(h, w)
    right, down = mask[:, :-1] & mask[:, 1:], mask[:-1] & mask[1:]
    label = components(
        h * w, np.concatenate([at[:, :-1][right], at[:-1][down]]), np.concatenate([at[:, 1:][right], at[1:][down]])
    ).reshape(h, w)
    _, number = np.unique(label[mask], return_inverse=True)
    out = np.zeros((h, w), np.int32)
    out[mask] = number + 1
    return out


def pieces(depth: np.ndarray, moving: np.ndarray, rim: np.ndarray, ids: np.ndarray | None) -> list[np.ndarray]:
    """The masks of the pieces of a frame (each (h, w) bool), the farthest first: a known thing is one; of the rest, each connected part, cut in two
    where the depth inside its ``rim`` has a gap (a tenth of it on either side is not asked: a depth model's holes are not somebody else)."""
    named = np.zeros(moving.shape, np.uint8) if ids is None else np.where(moving, ids, 0)
    found = [named == k for k in np.unique(named) if 0 < k < UNNAMED]
    label = blobs(moving & ((named == 0) | (named == UNNAMED)))
    for k in range(1, label.max() + 1):
        blob = label == k
        logs = np.sort(np.log(depth[blob & ~rim & (depth > 0)]))
        logs = logs[len(logs) // 10 : len(logs) - len(logs) // 10]
        steps = np.diff(logs)
        if len(steps) and steps.max() > np.log(SPLIT):
            cut = np.exp(logs[int(steps.argmax())] + steps.max() / 2)
            found += [blob & (depth <= cut), blob & (depth > cut)]
        else:
            found.append(blob)
    found = [f for f in found if (f & (depth > 0)).sum() >= LEAST]
    return sorted(found, key=lambda f: -float(np.median(depth[f & (depth > 0)])))


def straight(a: np.ndarray, b: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """The x of the least sum of distances |a x - b| (least squares again and again, each row weighted by its distance, never under ``floor``)."""
    weight = np.ones(len(b), np.float32)
    x = np.zeros(a.shape[1])
    for _ in range(8):
        x = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)[0]
        weight = np.sqrt(1 / np.maximum(np.abs(a @ x - b), floor))
    return x


def plane(depth: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """The depth (h, w) of the plane that fits ``piece``: 1 / depth is linear in the picture on any plane."""
    h, w = depth.shape
    v, u = np.mgrid[:h, :w].astype(np.float32)
    known = piece & (depth > 0)
    z = depth[known]
    middle = float(np.percentile(z, 40))  # nearer than the median: the mask's grown rim is the background's
    use = np.abs(np.log(z / middle)) < NEAR_PLANE
    flat = np.full((h, w), middle, np.float32)
    if use.sum() < LEAST:
        return flat
    a = np.stack([np.ones(int(use.sum()), np.float32), u[known][use] / w, v[known][use] / h], 1)
    x = straight(a, middle / z[use])  # a sleeve out of the plane does not turn it
    inverse = np.clip(x[0] + x[1] * u / w + x[2] * v / h, 1 / LEAN, LEAN)
    return (middle / inverse).astype(np.float32)


def box(a: np.ndarray, r: int) -> np.ndarray:
    """The mean of ``a`` (h, w) over the square of ``r`` pixels round each, inside the picture."""
    for axis in (0, 1):
        n = a.shape[axis]
        total = np.concatenate([np.zeros_like(np.take(a, [0], axis)), np.cumsum(a, axis, dtype=np.float64)], axis)
        low, high = np.maximum(np.arange(n) - r, 0), np.minimum(np.arange(n) + r + 1, n)
        count = (high - low).reshape([-1 if i == axis else 1 for i in (0, 1)])
        a = (np.take(total, high, axis) - np.take(total, low, axis)) / count
    return a


def enlarged(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``a`` (h, w) at ``size`` (width, height), linear between its samples' centres."""
    for axis, many in ((0, size[1]), (1, size[0])):
        few = a.shape[axis]
        at = np.clip((np.arange(many) + 0.5) * few / many - 0.5, 0, few - 1).astype(np.float32)
        low = np.minimum(at.astype(int), few - 2)
        share = (at - low).reshape([-1 if i == axis else 1 for i in (0, 1)])
        a = np.take(a, low, axis) * (1 - share) + np.take(a, low + 1, axis) * share
    return a


def matte(grey: np.ndarray, own: np.ndarray) -> np.ndarray:
    """How much of each pixel of the picture ``grey`` (h, w; 0 to 1) is a piece's (0 to 1), from the coarse mask ``own`` of the samples that are."""
    size = grey.shape[1], grey.shape[0]
    r = max(1, round(FEATHER_PX * max(size) / 640))
    coarse = enlarged(own.astype(np.float32), size)
    mean, both = box(grey, r), box(coarse, r)
    slope = (box(grey * coarse, r) - mean * both) / (box(grey * grey, r) - mean * mean + SMOOTH)
    soft = box(slope, r) * grey + box(both - slope * mean, r)
    return np.clip((soft - 0.2) / 0.6, 0, 1).astype(np.float32)  # the filter's skirts are not the piece


class Cut(NamedTuple):
    """A frame's pieces."""

    surface: np.ndarray  # (h, w) the depth of the plane of the piece there; 0 where there is none, as where what moves is too small or too far to have one
    label: np.ndarray  # (h, w) which piece's plane that is, from 1
    own: np.ndarray  # (h, w) the samples that are the pieces' own
    middle: list[float]  # each piece's middle depth


def cut(depth: np.ndarray, moving: np.ndarray, ids: np.ndarray | None) -> Cut:
    """The pieces of a frame of ``depth`` (h, w) of which ``moving`` moves, with the known things' ``ids``."""
    surface, own = np.zeros(depth.shape, np.float32), np.zeros(depth.shape, bool)
    label = np.zeros(depth.shape, np.uint8)
    rim = movers.grow(~moving, max(1, round(RIM * max(depth.shape) / 256)))
    found = [(piece, plane(depth, piece)) for piece in pieces(depth, moving, rim, ids)][-255:]
    for k, (piece, flat) in enumerate(
        found, 1
    ):  # each plane goes on a little past its piece, under the matte's soft edge
        around = movers.grow(piece, PAST)
        surface[around], label[around] = flat[around], k
    for k, (piece, flat) in enumerate(found, 1):  # a nearer piece is written over a farther one
        step = np.log(np.where(depth > 0, depth, np.inf) / flat)
        mine = piece & ~(rim & (step > BEHIND))  # unknown depth is far
        surface[piece], label[piece], own[piece] = flat[piece], k, mine[piece]
    return Cut(surface, label, own, [float(np.median(flat[piece])) for piece, flat in found])


def followed(cuts: list[Cut]) -> list[list[tuple[int, int]]]:
    """The pieces of a track's frames as chains of (frame, piece): a piece goes on the chain of the one it covers best, one frame or two before."""
    chains: list[list[tuple[int, int]]] = []
    at: list[dict[int, int]] = []  # each frame's pieces' chains
    for n, now in enumerate(cuts):
        mine: dict[int, int] = {}
        size = np.bincount(now.label.ravel(), minlength=len(now.middle) + 1)
        for back in (1, 2):
            if n < back:
                break
            # The best pairs first, each chain taken once.
            before = cuts[n - back]
            many = len(before.middle) + 1
            both = np.bincount(now.label.ravel().astype(int) * many + before.label.ravel(), minlength=len(size) * many)
            both = both.reshape(len(size), many)[1:, 1:]
            share = both / np.maximum(size[1:, None] + np.bincount(before.label.ravel(), minlength=many)[1:] - both, 1)
            for k, j in zip(*np.unravel_index(np.argsort(-share, None), share.shape), strict=True):
                chain = at[n - back][int(j) + 1]
                if share[k, j] >= SAME_PIECE and int(k) + 1 not in mine and chain not in mine.values():
                    mine[int(k) + 1] = chain
        for k in range(1, len(size)):
            if k not in mine:
                mine[k] = len(chains)
                chains.append([])
            chains[mine[k]].append((n, k))
        at.append(mine)
    return chains


def steadied(cuts: list[Cut], t: np.ndarray) -> list[np.ndarray]:
    """Each frame's ``surface`` with every piece at its steady distance: what the line that fits its distances within ``STEADY_S`` (their logarithm over the time,
    the least sum of distances: a jump of a few frames does not bend it) says at the frame's time ``t``."""
    factor = [np.ones(len(c.middle) + 1, np.float32) for c in cuts]
    for chain in followed(cuts):
        times = np.array([t[n] for n, _ in chain])
        logs = np.log([cuts[n].middle[k - 1] for n, k in chain])
        for (n, k), when, seen in zip(chain, times, logs, strict=True):
            near = np.abs(times - when) <= STEADY_S
            if near.sum() < 3:
                continue
            a = np.stack([np.ones(int(near.sum())), times[near] - when], 1)
            factor[n][k] = np.exp(straight(a, logs[near])[0] - seen)
    return [c.surface * f[c.label] for c, f in zip(cuts, factor, strict=True)]
