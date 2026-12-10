"""Which followed thing each pixel of a track frame shows: ``track/<key>.id8`` (docs/live.md, "Object ids"), for a viewer that
moves the pixels of a thing that walks by the thing's own velocity between two frames.

A file is a byte a pixel, row-major, at the size of the frame's mask (``fNNNNNN.u8``, the track's grid): ``NONE`` (0) where no
object is, ``v`` in 1 to ``MOST`` (254) where the thing of ``objects.json`` whose ``id`` is ``v`` is, and ``OTHER`` (255) where the
frame's mask is set and no followed thing is (a mover the person model did not find, one it found that was never followed, one
whose id is past ``MOST``). A thing's pixels are its instance's mask (the person model's, at the picture's size, ``people.fit`` to
the grid) grown as the people of the frame's mask are (``people.PEOPLE_GROW``, ``movers.band``) within that mask, so that the
rim of a person, where the depth is a blend of theirs and what is behind, goes with them; where two things overlap, the nearer
one's. ``frames.json`` lists a frame's file as ``"ids": {"file", "w", "h"}``; a frame with no followed thing in it has none.

The ids are known only when every frame is followed (``follow.Tracker.finish``), so the placing step (``objects.build``) keeps a
map a frame with each instance numbered in its frame (``paint``: a byte a pixel at the grid, never a picture-sized mask past its
frame), and writes the files with the final ids at its end (``final``, ``write``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import movers, people

NONE, OTHER = 0, 255  # no object; a masked pixel of no followed object
MOST = 254  # the largest id a byte holds beside those two
SUFFIX = ".id8"


def paint(masks: list[np.ndarray], ranges: list[float], moving: np.ndarray) -> np.ndarray:
    """A frame's map (the shape of its mask ``moving``, bool) with ``OTHER`` where ``moving`` is set and the instances of
    ``masks`` (bool, at the picture's size) numbered 1, 2, ... in the order given (past ``MOST``: ``OTHER``): each one's mask at the
    grid, grown by ``people.PEOPLE_GROW`` into ``moving``, the farthest by ``ranges`` (metres from the camera) painted first."""
    out = np.where(moving, OTHER, NONE).astype(np.uint8)
    reach = movers.band(moving.shape[1], people.PEOPLE_GROW)
    for k in sorted(range(len(masks)), key=lambda k: -ranges[k]):
        core = people.fit(masks[k], moving.shape)
        out[movers.grow(core, reach) & (moving | core)] = k + 1 if k < MOST else OTHER
    return out


def final(painted: np.ndarray, ids: dict[int, int], moving: np.ndarray) -> np.ndarray:
    """``painted`` (``paint``) with each instance's number replaced by its thing's id (``ids``: number -> id): ``OTHER`` for an id
    past ``MOST``, and an instance that is no followed thing is ``OTHER`` where the frame's mask ``moving`` is set, else ``NONE``."""
    table = np.full(256, OTHER, np.uint8)
    table[NONE] = NONE
    for number, thing in ids.items():
        table[number] = thing if 1 <= thing <= MOST else OTHER
    out = table[painted]
    out[(out == OTHER) & ~moving] = NONE
    return out


def write(folder: Path, key: str, ids: np.ndarray) -> dict[str, object]:
    """``folder/<key>.id8`` and its line in ``frames.json``."""
    name = f"{key}{SUFFIX}"
    (folder / name).write_bytes(np.ascontiguousarray(ids, np.uint8).tobytes())
    return {"file": name, "w": int(ids.shape[1]), "h": int(ids.shape[0])}


def remove(folder: Path, listed: dict) -> None:
    """Every ``.id8`` in the track's ``folder`` and the lines of ``listed`` (``frames.json``) that name them."""
    for path in folder.glob(f"*{SUFFIX}"):
        path.unlink(missing_ok=True)
    for frame in listed.get("frames", []):
        frame.pop("ids", None)
