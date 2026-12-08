"""People are movers: a person model's masks, joined to the free-space test's (``movers``).

The free-space test marks a pixel only when views taken at least ``movers.MOVER_GAP_S`` away look through the place it
puts in the world. On a walk through a busy concourse (23.5 s, 57 keyframes, request 75) it missed a person where the
floor behind them is as near as its tolerance (lower legs and shoes), the man who stays just ahead of the camera (every
view that could look through him has him in the way, or is too near in time), and a woman who stood still; 9 of the 57
keyframes had no mask at all. Those people were painted on the memory mesh's floor, and two were fused into its
geometry. So what a person model finds is added: a person is not part of a place, standing still or not.

``find`` runs the model (``warm.Depth.people``, RF-DETR-Seg in the poses environment: ``items.poses``) on pictures and
gives each one's mask at the size of the map it is joined to, grown by ``PEOPLE_GROW``. The union with the free-space
masks is what the capture's ``movers/`` holds for a keyframe (``run.convert``) and what a track frame's mask is
(``track.build``), so everything that skips movers skips people too (points, mesh fusion, the mesh's frame colours).

Where the model cannot run (no weights, no package, an error) the caller goes on with the free-space masks alone and says
so in one line; a scan never fails because of it.

The same answer lists the model's *instances* of every class (``items.poses.instance_arrays``): ``instances`` reads them, for
``objects`` to place in the world. The union above is made of the instances whose class is ``person`` and is not changed by them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import movers
from .join import WINDOW

# What the person model is asked: pictures (n, h, w, 3) -> ``masks`` (n, h, w; non-zero where a person is, at the pictures'
# own size) and ``model``, ``version`` and ``score`` (what made them; ``warm.Depth.people``).
Find = Callable[[np.ndarray], dict[str, np.ndarray]]

# The mask of a person is grown by this many pixels at ``live.LIVE_DEPTH_W`` columns (in proportion to a wider map, as
# ``movers.band`` says). The model's outline is tight (cut out at the picture's own size: 480 columns on the portrait walk it
# was measured on, where the maps are 378 and the track's grid 256), but the depth model's map is not: at a person's edge
# its depth is a blend of theirs and what is behind. Measured on 79 people
# of the 57 keyframes of a concourse walk, on the pixels just outside a person's mask that the depth model gave a depth
# nearer the person's than the background's: 60, 48, 42, 39 and 36% at 1, 2, 3, 4 and 5 pixels out (a map 378 columns
# wide), and 34% from 8 pixels out on, which is the floor's own slope; the excess is gone at 5 pixels of 378 columns:
# 3 pixels at 256 columns (``movers.band`` gives 5 at 378).
PEOPLE_GROW = 3
# A cell of a smaller map is set when at least this share of the picture pixels it covers are: a majority. (The growth
# above is applied after, in the map's own pixels.)
FIT_SHARE = 0.5
# Pictures a request holds: a window of the depth model's size, so that one answer's masks (a byte a pixel) are 6 pictures'.
BATCH = WINDOW


@dataclass
class Found:
    """What the person model found in a set of pictures."""

    masks: list[np.ndarray]  # bool (h, w), one per picture, at the size asked for and grown by ``PEOPLE_GROW``
    model: str  # its name (``items.poses.PEOPLE_MODEL``)
    version: str  # the package's version
    score: float  # the score a person had to have

    def record(self) -> dict:
        """What ``capture.json`` keeps of it (``people``)."""
        return {"model": self.model, "version": self.version, "score": self.score, "grow": PEOPLE_GROW}


def fit(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """``mask`` (h0, w0) as a mask of ``shape`` (h, w), the same picture at another size: where it is smaller, a cell is
    set when ``FIT_SHARE`` of the pixels it covers are (so that a thin limb is not lost to a point sample); where it is
    larger, each cell takes the pixel at its middle."""
    out = mask.astype(np.float32)
    for axis, size in enumerate(shape):
        old = out.shape[axis]
        if size == old:
            continue
        if size > old:
            out = np.take(out, np.minimum(np.arange(size) * old // size, old - 1), axis=axis)
            continue
        cuts = np.rint(np.arange(size + 1) * old / size).astype(int)  # the first source pixel of each cell, and the end
        counts = np.diff(cuts).astype(np.float32)
        out = np.add.reduceat(out, cuts[:-1], axis=axis) / (counts[:, None] if axis == 0 else counts[None, :])
    return out >= FIT_SHARE


def find(look: Find, pictures: np.ndarray, shape: tuple[int, int]) -> Found:
    """The people in ``pictures`` (n, h, w, 3), asked of ``look`` ``BATCH`` at a time: each one's mask at ``shape`` (h, w),
    the map they are joined to, grown by ``PEOPLE_GROW``. Raises what ``look`` raises, and RuntimeError for an answer that
    is not one mask a picture."""
    reach = movers.band(shape[1], PEOPLE_GROW)
    masks: list[np.ndarray] = []
    first: dict[str, np.ndarray] | None = None
    for a in range(0, len(pictures), BATCH):
        chunk = pictures[a : a + BATCH]
        answer = look(chunk)
        got = np.asarray(answer["masks"])
        if got.ndim != 3 or len(got) != len(chunk):
            raise RuntimeError(f"the person model answered {got.shape} for {len(chunk)} pictures")
        first = first or answer
        masks += [movers.grow(fit(m != 0, shape), reach) for m in got]
    if first is None:
        raise RuntimeError("no pictures to find people in")
    return Found(masks, str(first["model"]), str(first["version"]), float(first["score"]))


@dataclass
class Instance:
    """One thing the person model found in one picture."""

    name: str  # the model's own class name (COCO's: ``person``, ``car``...)
    score: float
    mask: np.ndarray  # bool (h, w), at the size asked for, not grown


def unpack(answer: dict[str, np.ndarray], count: int) -> list[list[Instance]]:
    """The instances of an answer to a request for ``count`` pictures (``items.poses.instance_arrays``): a list for each picture,
    masks unpacked at the pictures' own size. Raises RuntimeError for an answer without them (a model that lists none), or one that
    names a picture it was not asked about."""
    try:
        picture, name, score = answer["inst_picture"], answer["inst_class"], answer["inst_score"]
        packed, width = answer["inst_masks"], int(np.asarray(answer["inst_size"])[1])
    except KeyError as error:
        raise RuntimeError(f"the person model's answer lists no instances ({error})") from error
    if not len(picture) == len(name) == len(score) == len(packed) or (
        len(picture) and not 0 <= picture.min() <= picture.max() < count
    ):
        raise RuntimeError(f"the person model's instances do not fit {count} pictures")
    out: list[list[Instance]] = [[] for _ in range(count)]
    for k, n, c, mask in zip(picture, name, score, packed, strict=True):
        out[int(k)].append(Instance(str(n), float(c), np.unpackbits(mask, axis=-1)[:, :width].astype(bool)))
    return out


def instances(look: Find, pictures: np.ndarray, shape: tuple[int, int] | None = None) -> list[list[Instance]]:
    """The instances of every class the person model finds in ``pictures`` (n, h, w, 3), asked of ``look`` ``BATCH`` at a time: a
    list for each picture, their masks at ``shape`` (h, w) (the pictures' own size by default; ``fit``), not grown. Raises what
    ``look`` raises, and RuntimeError for an answer that lists no instances."""
    out: list[list[Instance]] = []
    for a in range(0, len(pictures), BATCH):
        chunk = pictures[a : a + BATCH]
        found = unpack(look(chunk), len(chunk))
        if shape is not None:
            for each in found:
                for item in each:
                    item.mask = fit(item.mask, shape)
        out += found
    return out


def union(free: list[np.ndarray], found: Found) -> list[np.ndarray]:
    """The movers of each picture: what the free-space test found (``movers.movers``) and what the person model did."""
    return [a | b for a, b in zip(free, found.masks, strict=True)]
