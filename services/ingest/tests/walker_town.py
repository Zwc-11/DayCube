"""The simulated square's walk without Blender, for the tests of ``videoscan.objects``: the ground, the sky and the figures of
``eval/videoscan/walkers.py`` (five people who walk, cross, curve and stand, two parked cars) seen from the phone's own camera
path (``walkers.phone``), by ray casting. Every frame has its picture, its true depth and which figure each pixel is.

``Town`` has the attributes of ``moving_room.Room`` that the depth models' stand-in (``moving_room.Models``) reads (``c2w``,
``depth``, ``K``), so the same stand-in answers as the two depth models would if they knew the world; and ``Instances`` is the
person model's: it knows each figure's true mask in each picture, and lists them in the worker's own arrays
(``items.poses.instance_arrays``). Nothing here is a reconstruction of anything. The world is the simulation's (metres, +z up);
the scan makes its own (y up, the first camera over the origin), and ``align`` carries one onto the other.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import moving_room as hall
import numpy as np
from ingest.config import PROJECT_ROOT
from ingest.items import poses

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import walkers  # noqa: E402

FPS = hall.FPS  # the stand-in's video is at the hall's 10 a second: ``moving_room.encode`` writes it
SIZE = (384, 216)  # the video, px, 16:9 as a phone filming across
MAP_SCALE = 4  # the depth maps are this much smaller than the video
HFOV = math.radians(walkers.PHONE_HFOV_DEG)  # the town's phone lens (``town.PHONE``)
MAX_DEPTH_M = 40.0  # the stand-in's depth model sees no further: beyond it a pixel has no depth, as sky has none
WALKER_ID, CAR_ID = 1, 11  # the label of the first walker and of the first car in ``Town.labels``
CORNERS = np.array(
    [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float
)  # a box's corners, in half sizes
BODY_TOP_M = 0.94  # the top of a parked car's body: the cabin stands on it
CABIN = (60, 80, 100)  # the cabin's colour: glass
NEAR_M = 0.05  # a box with a corner nearer the camera than this is looked for over the whole picture
SEEN_PX = (
    150  # a figure with fewer pixels than this in a picture is not found in it by the stand-in of the person model
)

Box = tuple[
    np.ndarray, np.ndarray, tuple[int, int, int], int
]  # centre, the three axes as columns, half sizes, colour, label


def focal(width: int) -> float:
    """The lens's focal length in pixels at a picture ``width`` wide."""
    return width / 2 / math.tan(HFOV / 2)


def camera(t: float) -> np.ndarray:
    """The phone's camera at second ``t``: camera to world (4 x 4), OpenCV axes, in the simulation's world (+z up)."""
    eye, forward = walkers.phone(t)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, -up, forward], 1)  # x right, y down, z forward
    c2w[:3, 3] = eye
    return c2w


def oriented(
    centre: np.ndarray, heading: np.ndarray, size: np.ndarray, colour: tuple[int, int, int], label: int
) -> Box:
    """A box of ``size`` (along ``heading``, to its left, up) around ``centre``."""
    h = heading / np.linalg.norm(heading)
    axes = np.stack([h, np.array([-h[1], h[0], 0.0]), [0.0, 0.0, 1.0]], 1)
    return np.asarray(centre, float), axes, np.asarray(size, float) / 2, colour, label  # type: ignore[return-value]


def car_boxes(car: walkers.Car, label: int) -> list[Box]:
    """A car: a body on four wheels, and a cabin."""
    x, y = car.centre
    h = np.array([*car.heading, 0.0])
    left = np.array([-h[1], h[0], 0.0])
    base = np.array([x, y, 0.0])
    ln, wd = car.length, car.width
    roof = (
        car.height - BODY_TOP_M
    )  # the cabin stands on a body whose top is 0.94 m up (``town.py``'s ``parked`` draws the same)
    boxes = [
        oriented(base + [0, 0, 0.62], h, np.array([ln, wd, 0.64]), car.colour, label),
        oriented(
            base - h * 0.05 * ln + [0, 0, BODY_TOP_M + roof / 2], h, np.array([ln * 0.5, wd * 0.85, roof]), CABIN, label
        ),
    ]
    for a in (-1, 1):
        for b in (-1, 1):
            centre = base + h * a * ln * 0.3 + left * b * (wd / 2 - 0.125) + [0, 0, 0.3]
            boxes.append(oriented(centre, h, np.array([0.62, 0.25, 0.6]), (20, 20, 20), label))
    return boxes


def figures(t: float) -> list[Box]:
    """Every figure's boxes at second ``t``."""
    boxes: list[Box] = []
    for k, walker in enumerate(walkers.WALKERS):
        heading = np.array(walker.at(t)["heading"])
        for centre, size, colour in walkers.parts(walker, t):
            boxes.append(oriented(centre, heading, size, colour, WALKER_ID + k))
    for k, car in enumerate(walkers.CARS):
        boxes += car_boxes(car, CAR_ID + k)
    return boxes


def hit(origin: np.ndarray, rays: np.ndarray, box: Box) -> np.ndarray:
    """Where along each ray (per unit of the camera's z) it enters ``box``; inf where it does not."""
    centre, axes, half, _, _ = box
    o = (origin - centre) @ axes
    r = (rays @ axes).astype(np.float32)
    enter, leave = np.full(r.shape[:-1], -np.inf, np.float32), np.full(r.shape[:-1], np.inf, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(3):
            near, far = (-half[i] - o[i]) / r[..., i], (half[i] - o[i]) / r[..., i]
            enter, leave = np.maximum(enter, np.minimum(near, far)), np.minimum(leave, np.maximum(near, far))
    return np.where((enter <= leave) & (enter > 0), enter, np.inf)


def window(c2w: np.ndarray, box: Box, w: int, h: int) -> tuple[slice, slice] | None:
    """The part of a picture w x h (rows, columns) that ``box`` can be in: its corners' bounds, the whole picture if any corner is
    at or behind the camera; ``None`` if it is off the picture."""
    centre, axes, half, _, _ = box
    corners = centre + (CORNERS * half) @ axes.T
    cam = (corners - c2w[:3, 3]) @ c2w[:3, :3]
    if (cam[:, 2] <= NEAR_M).any():
        return slice(0, h), slice(0, w)
    f = focal(w)
    u, v = cam[:, 0] / cam[:, 2] * f + w / 2, cam[:, 1] / cam[:, 2] * f + h / 2
    c0, c1, r0, r1 = (
        max(int(u.min()) - 1, 0),
        min(int(u.max()) + 2, w),
        max(int(v.min()) - 1, 0),
        min(int(v.max()) + 2, h),
    )
    return (slice(r0, r1), slice(c0, c1)) if c0 < c1 and r0 < r1 else None


def sky(rays: np.ndarray) -> np.ndarray:
    """A pattern fixed to directions (a far skyline): what the picture shows where there is nothing nearer, so that the motion
    scan finds the camera turning."""
    az, el = np.arctan2(rays[..., 1], rays[..., 0]), np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1]))
    p = 0.5 + 0.5 * np.sin(23 * az) * np.sin(31 * el + 5 * az)
    return np.stack([110 + 90 * p, 150 + 70 * p, 215 - 30 * p], -1)


def cast(c2w: np.ndarray, w: int, h: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-depth (h, w; 0 where there is none), the label of what each pixel shows (0 the ground or the sky, else a figure's:
    ``WALKER_ID`` + its number, ``CAR_ID`` + its) and the picture (h, w, 3), from the camera ``c2w`` at second ``t``, for a
    picture w x h of the town's lens."""
    f = focal(w)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ c2w[:3, :3].T
    eye = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)
    z, label = ground.copy(), np.zeros((h, w), np.int16)
    colour = np.zeros((h, w, 3))
    for box in figures(t):
        if (win := window(c2w, box, w, h)) is None:
            continue
        d = hit(eye, rays[win], box)
        nearer = d < z[win]
        z[win] = np.where(nearer, d, z[win])
        label[win] = np.where(nearer, box[4], label[win])
        colour[win] = np.where(nearer[..., None], np.array(box[3], float), colour[win])
    on_ground = (label == 0) & np.isfinite(z)
    colour = np.where(
        on_ground[..., None],
        hall.colour(eye + rays * np.where(on_ground, z, 0)[..., None], np.zeros((h, w), int)),
        colour,
    )
    colour = np.where(((label == 0) & ~on_ground)[..., None], sky(rays), colour)
    z = np.where(np.isfinite(z) & (z <= MAX_DEPTH_M), z, 0.0)
    colour = np.where(
        ((label == 0) & (z == 0) & on_ground)[..., None], sky(rays), colour
    )  # past the depth model's sight
    return z, label, np.clip(colour, 0, 255).astype(np.uint8)


@dataclass
class Town:
    """The walk: the video's frames and, per frame, the true camera (OpenCV axes, camera to world, simulation world), the true depth
    and what each pixel is, at the maps' size, and the labels at the pictures' own."""

    frames: np.ndarray  # (n, h, w, 3) uint8
    c2w: np.ndarray  # (n, 4, 4)
    depth: np.ndarray  # (n, h / MAP_SCALE, w / MAP_SCALE)
    what: np.ndarray  # (n, h / MAP_SCALE, w / MAP_SCALE): the label of what each pixel shows
    labels: np.ndarray  # (n, h, w): the same at the video's size
    K: np.ndarray  # (3, 3) at the maps' size, the principal point counted from a pixel's corner (a model's)

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.frames)) / FPS

    def visible(self, label: int, k: int) -> bool:
        return int((self.labels[k] == label).sum()) >= SEEN_PX


def make_town(seconds: float = 16.0, size: tuple[int, int] = SIZE) -> Town:
    """``seconds`` of the walk as the stand-in sees it, at ``FPS`` a second."""
    w, h = size
    n = round(seconds * FPS)
    c2w = np.stack([camera(k / FPS) for k in range(n)])
    pictures, depth, what, labels = [], [], [], []
    for k in range(n):
        _, label, picture = cast(c2w[k], w, h, k / FPS)
        pictures.append(hall.number(picture, k))
        labels.append(label)
        z, which, _ = cast(c2w[k], w // MAP_SCALE, h // MAP_SCALE, k / FPS)
        depth.append(z)
        what.append(which)
    f = focal(w) / MAP_SCALE
    K = np.array([[f, 0, w / MAP_SCALE / 2], [0, f, h / MAP_SCALE / 2], [0, 0, 1.0]])
    return Town(np.stack(pictures), c2w, np.stack(depth), np.stack(what), np.stack(labels), K)


class Instances:
    """The person model as it would answer if it knew the world: every figure's true mask in the pictures of the town, each as an
    instance of class ``person`` or ``car``, in the arrays the worker answers with (``poses.instance_arrays``) and the union of
    the people as ``masks`` (what ``people.find`` reads). It reads which frame a picture is from the blocks ``moving_room.number``
    wrote into it. ``drop(label, frames)`` makes it miss a figure in those frames; ``extra`` names labels that a test painted into
    ``town.labels`` (a thing the model sees that is not there) and the class it takes them for; ``asked`` holds the frame numbers of
    each request; ``score`` is what it says it is sure of."""

    def __init__(
        self,
        town: Town,
        score: float = 0.95,
        extra: dict[int, str] | None = None,
        jitter_px: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.town, self.score, self.extra = town, score, extra or {}
        self.jitter_px, self.random = jitter_px, np.random.default_rng(seed)
        self.missing: dict[int, set[int]] = {}  # label -> frames it is not found in
        self.asked: list[np.ndarray] = []

    def drop(self, label: int, frames: Collection[int]) -> None:
        self.missing.setdefault(label, set()).update(frames)

    def shaken(self, mask: np.ndarray) -> np.ndarray:
        """``mask`` with its bottom edge moved by a random number of rows (a normal with standard deviation ``jitter_px``, rounded):
        the lowest row copied downward, or the lowest rows taken away. The error of a real model's mask at the feet."""
        rows = np.flatnonzero(mask.any(1))
        if not len(rows):
            return mask
        shift = int(round(float(self.random.normal(0.0, self.jitter_px))))
        out, last = mask.copy(), int(rows[-1])
        if shift > 0:
            for j in range(1, shift + 1):
                if last + j < len(out):
                    out[last + j] |= mask[last]
        elif shift < 0:
            out[max(0, last + shift + 1) : last + 1] = False
        return out

    def labels(self, k: int, size: tuple[int, int]) -> np.ndarray:
        """Frame ``k``'s labels at ``size`` (h, w): each pixel takes the label at its middle (nearest pixel)."""
        h, w = self.town.labels.shape[1:]
        rows = np.minimum((np.arange(size[0]) + 0.5) * h / size[0], h - 1).astype(int)
        cols = np.minimum((np.arange(size[1]) + 0.5) * w / size[1], w - 1).astype(int)
        return self.town.labels[k][rows][:, cols]

    def __call__(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        ks = hall.read_number(pictures)
        self.asked.append(ks)
        size = pictures.shape[1:3]
        names = {WALKER_ID + i: "person" for i in range(len(walkers.WALKERS))}
        names |= {CAR_ID + i: "car" for i in range(len(walkers.CARS))} | self.extra
        listed, union = [], []
        for k in ks:
            seen = self.labels(int(k), size)
            found = [
                lab for lab in names if self.town.visible(lab, int(k)) and int(k) not in self.missing.get(lab, set())
            ]
            masks = seen[None] == np.array(found, int)[:, None, None]
            if self.jitter_px:
                masks = np.stack([self.shaken(m) for m in masks]) if len(masks) else masks
            listed.append(([names[lab] for lab in found], [self.score] * len(found), masks))
            union.append(
                np.any([m for lab, m in zip(found, masks, strict=True) if names[lab] == "person"], axis=0)
                if found
                else np.zeros(size, bool)
            )
        arrays = poses.instance_arrays(listed, size)
        return {"masks": np.stack(union).astype(np.uint8), "model": np.array("stand-in-seg"), "version": np.array("9.9"),
                "score": np.array(0.3), **arrays}  # fmt: skip


@contextmanager
def scene(people: Sequence[walkers.Walker] | None = None, cars: Sequence[walkers.Car] | None = None) -> Iterator[None]:
    """Inside the block the square has these people and these cars instead of ``walkers``' (the town, the answer key
    ``walkers.snapshot`` and the person model's stand-in all read the module's lists): a crowd, or a person at arm's length."""
    saved = walkers.WALKERS, walkers.CARS
    walkers.WALKERS = list(saved[0] if people is None else people)
    walkers.CARS = list(saved[1] if cars is None else cars)
    try:
        yield
    finally:
        walkers.WALKERS, walkers.CARS = saved


CLOSE_S = 7.0  # when the person at arm's length is nearest the lens
CLOSE_M = 0.5  # how far in front of the lens (along its path) at that moment: an arm's length is 0.6 to 0.7 m


def close_by(speed: float = 1.2) -> walkers.Path:
    """A path that crosses the phone's from left to right, ``CLOSE_M`` in front of the lens at second ``CLOSE_S``."""

    def path(t: float) -> tuple[np.ndarray, np.ndarray]:
        eye, forward = walkers.phone(CLOSE_S)
        f = forward[:2] / np.linalg.norm(forward[:2])
        left = np.array([-f[1], f[0]])
        return eye[:2] + f * CLOSE_M + left * speed * (CLOSE_S - t), -left

    return path


def crowd(
    behind: Sequence[tuple[float, float]] = ((2.8, 0.3), (3.9, -0.1), (5.2, 0.45), (6.6, -0.35)),
) -> list[walkers.Walker]:
    """A few people who walk in the phone's own direction at its pace, each ``(lead, aside)`` metres in front of it and to the left,
    so that the near ones hide the legs and bodies of the far ones: the first is the man just ahead."""
    colours = [
        ((28, 28, 30), (40, 40, 52)),
        ((200, 60, 60), (30, 50, 120)),
        ((60, 140, 70), (110, 80, 50)),
        ((220, 200, 60), (70, 70, 70)),
    ]
    heights = (1.78, 1.66, 1.82, 1.58)
    return [
        walkers.Walker(f"crowd_{k}", heights[k % 4], walkers.ahead(lead, aside), *colours[k % 4])
        for k, (lead, aside) in enumerate(behind)
    ]


def label_of(name: str) -> int:
    """The label of the figure called ``name`` (``walkers``)."""
    for k, w in enumerate(walkers.WALKERS):
        if w.name == name:
            return WALKER_ID + k
    for k, c in enumerate(walkers.CARS):
        if c.name == name:
            return CAR_ID + k
    raise KeyError(name)
