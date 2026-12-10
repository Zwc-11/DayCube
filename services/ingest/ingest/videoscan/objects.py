"""The things in a scanned video as objects: where each stood on the ground, how big it was, which way it faced, frame by frame.

One camera's depth map is the surface facing it: a person seen from behind is a sheet seen edge-on. A display that draws things
instead (a car model scaled to its measured size, a pedestrian that walks when it walks) needs what a depth map does not give:
the thing, its place, its size and its heading. This module finds them from what the track already has (``track``: each frame's
picture, camera and depth in the scan's world) and what the person model finds in the pictures (``people.instances``: a mask and a
class for every person, vehicle, animal or other thing it knows).

- **Ground** (``ground_plane``): the scan's own level ground, which the mesh recorded (``scene.json``: ``mesh.ground.height``), else
  the floor ``splat.ground.level`` finds in the track's depth. Up is the world's +y (``WORLD_UP``).
- **Place** (``place``): the instance's range from the camera is told up to three ways, each with its own error: the ray through its
  lowest mask pixels meets the ground plane (``ground``), the median depth of the mask, with the frame's depth scale read from the
  floor no mask covers (``depth``), and the range at which a mean adult would fill the mask's height (``stature``); they are fused by
  inverse variance, and one that disagrees is dropped (``fuse``). Which are valid depends on how the mask is cut (by the picture's
  edge, or by another instance or a nearer surface: ``Seen.cut``); height and width are measured only on a whole mask, and a person's
  height is told from at least ``HEIGHT_MIN_WHOLE`` whole sightings, else it is the typical stature (``height_from: prior``). The
  sample says which estimates were used (``foot_from``) and how well the range is known (``range_sd``).
- **Tracks** (``follow``): the places of one frame are matched to those of the frames before, a constant-velocity filter gives each
  thing's place, speed and heading, and a thing that was not found for a moment keeps its id. Only a whole mask whose range is known
  to ``BIRTH_SD_M`` starts a track; how a thing looks (``looks_like``) takes part in the matching; a track whose velocity is not
  yet known reports speed 0 and the last heading, or facing the camera.
- **The camera holder** (``ego``): whoever held the camera is in no picture: the camera's own track, dropped to the ground, with the
  stature its height implies.

``build`` writes ``objects.json`` beside the track's ``frames.json`` and lists it there (``"objects": "objects.json"``), and each
frame's ids file, which thing each pixel shows (``ids``); docs/live.md, "Things as objects" and "Object ids", has the files. What is
drawn from it is a model placed where a person or a car was, not a reconstruction of them.
Numpy only.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..items.poses import OBJECT_SCORE, PEOPLE_SCORE
from ..splat import ground
from ..vault import atomic_text
from . import follow, ids, keyframes, movers, people
from .follow import Place
from .live import FILE
from .people import BATCH, Instance
from .run import Step, no_step

VERSION, STAGE = 1, "objects"
FILE_OBJECTS = "objects.json"
# The first thing's id. Not 0: a frame's ids file (``ids``) holds a thing's id in a byte where 0 is no thing, so the ids start at 1
# and each one is its own value there.
FIRST_ID = 1

# The world's up: ``settle.level`` builds every depth model's scan with +y up and the first camera over the origin
# (``splat/cameras.json``: "world metres, y up"), and a LiDAR phone's scan is gravity-aligned the same way. The file says it
# (``up``), so a reader does not assume it.
WORLD_UP = (0.0, 1.0, 0.0)

# ---- people: what is known of a person's body (Drillis and Contini 1966, "Body Segment Parameters", New York University School
# of Engineering and Science; the fractions of stature H are as Winter, Biomechanics and Motor Control of Human Movement, 4th
# ed. 2009, fig. 4.1 draws them).
EYE_TO_STATURE = (
    0.936  # eye height over stature: the camera holder is taken to hold the camera at their eyes. A phone held at
)
# the chest, or low in front of the body, is lower (about 0.7 to 0.8 of stature), so the holder's stature is under-estimated by
# up to a quarter. The constant is kept: the height is the camera's, divided by what holding it at the eyes would mean.
SHOULDER_OVER_STATURE = 0.259  # the width between a person's shoulders over their stature: the camera holder's width
FOOT_OVER_STATURE = 0.152  # an adult's foot length over their stature
ADULT_STATURE_M = 1.70  # a rounded mean adult stature: used for the length of a foot below, nothing else
# The mask's lowest pixels are the toe or heel nearest the camera; the body's own axis is about half a foot behind it.
PERSON_NEAR_TO_CENTRE_M = 0.5 * FOOT_OVER_STATURE * ADULT_STATURE_M  # 0.13 m
# A person is walking when they move faster than this: the lowest of the three classes of walking speed of Perry et al. 1995
# ("Classification of walking handicap in the stroke population", Stroke 26:982-989): under 0.4 m/s is household ambulation, a
# pace of someone standing, shuffling or waiting; community walking starts at 0.8 m/s (healthy adults walk at about 1.4 m/s, the
# typical walking speed ``movers.MOVER_GAP_S`` takes).
WALKING_MPS = 0.4
# The camera holder's heading and speed are those of their camera's path smoothed over this many seconds: about one stride, two
# steps at the 100 to 120 steps a minute of ordinary walking (Tudor-Locke and Rowe 2012, Sports Medicine 42:871-887), which takes the
# sway of the hand and the bounce of the step out of the path (the town simulation's hand sways 2 cm at 0.95 Hz and bounces 2 cm
# at 1.9 Hz, ``eval/videoscan/town.py``).
EGO_SMOOTH_S = 1.0


@dataclass(frozen=True)
class Typical:
    """What a kind of thing is, in general."""

    height: tuple[float, float]  # a measured height outside this is not that kind of thing standing on this ground
    width: (
        float | None
    )  # metres across: a vehicle's is its class's (the mask's width depends on how it is seen); None: measured
    length: float | None  # metres along the heading, for vehicles; None: no length
    near_to_centre: (
        float  # how far behind the nearest ground contact the thing's own middle is: half its width, seen side-on
    )
    accel_sd: float  # m/s^2: how much its speed may change in a second (a standard deviation)
    group: str  # kinds of one group may be taken for one another by the model (car, truck, bus) and keep one id

    @property
    def centre_sd(self) -> float:
        """The error of the middle read from the contact with the ground: a body's (``CENTRE_SD_M``), or for a thing with a
        length, a uniform one over it (``UNIFORM_SD``)."""
        return CENTRE_SD_M if self.length is None else self.length * UNIFORM_SD


# How much a walking person's velocity changes in a second (a standard deviation per axis, m/s^2): the second difference of the
# camera holder's own path on a real walk (23.5 s, a phone held by a person walking through a concourse, 47 frames at 2 a second,
# the path averaged over 1 to 3 frames): 0.37, 0.33 and 0.25 m/s^2 per axis. That includes the scan's own pose error and the sway of
# the hand, so it is an upper bound on how a body accelerates; the middle value, rounded, is used. (The earlier 1.0 was a start or a
# stop; it made the velocity of a track at 2 a second move by 0.7 m/s between frames.)
ACCEL_SD_PERSON = 0.35
# A person's height is the median of their whole sightings, and told only from at least this many: two cannot make a median that one
# stray mask does not move (on the real walk 8 of 23 tracks had one whole sighting and heights from 0.82 to 2.29 m). Fewer: the
# mean adult stature (``STATURE_M``), and ``height_from`` says ``prior``.
HEIGHT_MIN_WHOLE = 3
# A track's velocity is told only where its own error (the smoothed filter's standard deviation, the larger axis) is under half the
# walking threshold: a speed is then known to be above or below ``WALKING_MPS`` to two deviations. Elsewhere the speed is 0 and the
# heading is the last one, or facing the camera.
VELOCITY_SD_MAX = WALKING_MPS / 2
# Adult stature (Gordon et al. 1988, "1988 Anthropometric Survey of U.S. Army Personnel", NATICK/TR-89/044: men 1.756 m, standard
# deviation 0.069; women 1.629 m, 0.064). A crowd of half each has this mean and spread; children are not in it (a child is a
# whole mask whose height is far below, and the file says the height was measured).
STATURE_MALE_M, STATURE_FEMALE_M = (1.756, 0.069), (1.629, 0.064)
STATURE_M = (STATURE_MALE_M[0] + STATURE_FEMALE_M[0]) / 2
STATURE_SD_M = float(
    np.sqrt(
        (STATURE_MALE_M[1] ** 2 + STATURE_FEMALE_M[1] ** 2) / 2 + ((STATURE_MALE_M[0] - STATURE_FEMALE_M[0]) / 2) ** 2
    )
)  # 0.092 m: within each sex, and between them
# The range estimates of one instance disagree when they are further apart than their errors allow: the chi-square 99.9th
# percentile on the degrees of freedom (the estimates less one; any table: 10.83 and 13.82). The estimate furthest from the others
# in standard deviations is dropped, once.
CONSISTENCY_CHI2 = {1: 10.83, 2: 13.82}
# A track may be born only from an instance whose place is known to within a person's width (the shoulders, ``SHOULDER_OVER_STATURE``
# of the mean stature): its range's standard deviation, as the estimates leave it. Chosen: at a standard deviation of a body's width a
# place cannot be told from the next person's.
BIRTH_SD_M = SHOULDER_OVER_STATURE * STATURE_M
# What a mask is cut by besides the picture's edge: another instance's mask, or a surface nearer than the floor there, within
# ``OCC_BAND_FRAC`` of the picture's long side (1%, 6 px at 640) directly below the bottom (or above the top) over the middle of the
# mask, at ``OCC_SHARE`` of those pixels or more. Chosen on the real walk's contact sheets and the
# crowd of the town simulation; a pixel's depth is nearer than the floor when it is less than ``1 - OCC_REL`` of the floor's
# there, ``OCC_REL`` = three of the depth's own relative deviations (``DEPTH_REL_SD``).
OCC_BAND_FRAC = 0.01
OCC_SHARE = 0.25
# How a thing's colour differs from one sighting of it to the next (``looks_like``): the standard deviation per channel of a track's
# colours on the real walk's longest track (25 sightings of one man: 24.8 upper, 17.7 lower, 15.8 whole mask), rounded to 20. On the
# simulated crowd at 2 a second with the model's bottom edge shaken by 2 rows, this weight takes the figures' id switches from 7 to 1
# (the median speed error from 0.08 to 0.07 m/s, its 90th percentile from 1.16 to 0.37); at 10 a second it changes none.
COLOUR_SD = 20.0
APPEARANCE_CAP = (
    follow.CHI2_GATE
)  # one term never costs more than a pair's own gate: how a thing looks is a hint, not a veto
# A frame's depth has a scale of its own (a depth model's metric scale is a guess for each picture): on the real walk the ratio of
# the floor's depth, as the ground plane and the camera's height say it must be, to what the depth map holds at the floor pixels runs
# from 0.94 to 1.42 from frame to frame (median of each frame; their standard deviation 0.15). ``depth_scale`` reads it from the
# floor pixels the masks do not cover and puts the depth right by it, where at least ``FLOOR_SHARE`` of the picture's depth cells
# that the plane says are floor agree on one scale (to within ``OCC_REL``); the residual is then ``DEPTH_REL_SD``. On a stand-in scan
# whose last windows were laid on the world with the wrong depth scale the ratio was 1.0, 1.5, 1.64 and 2.2 to 2.35 in turn, so no
# range of scales is assumed. Where the floor cannot be read (a close-up, a wall) the depth keeps its frame-to-frame error:
# ``DEPTH_RAW_SD``.
FLOOR_SHARE = 0.2
DEPTH_RAW_SD = 0.15
DEPTH_SAMPLE = 2000  # at most this many of a mask's pixels are read for their depth


# Sizes. Stature, from toddlers (a two-year-old is about 0.85 m, CDC growth charts) to the tallest adults (2.2 m and over is
# rare; the tallest man on record, 2.72 m, is outside). Vehicles: the EU's Directive 96/53/EC (a vehicle's most width 2.55 m, height
# 4.0 m, a rigid truck's or bus's length 12 m; the United States' federal limit is 4.11 m high), a passenger car as the VW Golf VIII
# (1.79 x 4.28 m) and the Toyota Camry (1.84 x 4.88 m) are: 1.8 x 4.5 m; a bicycle's longest length under UCI rules is 1.85 m
# (UCI Technical Regulation 1.3.020; 1.75 m typical) with handlebars 0.6 m wide; a motorcycle as the Honda CB500F (2.1 x 0.8 m);
# a straight truck 7.5 m. Acceleration: a car in town reaches 100 km/h from rest in about 10 s, 2.8 m/s^2 (the figure car makers
# give); chosen 1.5 so that a parked car's place is not carried by every error of a mask, which the smoother then removes;
# a person's: ``ACCEL_SD_PERSON``, measured. The vehicle's was chosen on the town simulation (eval/videoscan), not measured.
TYPICAL = {
    "person": Typical((0.5, 2.5), None, None, PERSON_NEAR_TO_CENTRE_M, ACCEL_SD_PERSON, "person"),
    "car": Typical((1.0, 2.3), 1.8, 4.5, 0.9, 1.5, "vehicle"),
    "truck": Typical((1.5, 4.2), 2.5, 7.5, 1.25, 1.5, "vehicle"),
    "bus": Typical((2.0, 4.2), 2.55, 12.0, 1.3, 1.5, "vehicle"),
    "bicycle": Typical((0.4, 1.8), 0.6, 1.75, 0.3, 1.0, "bicycle"),
    "motorcycle": Typical((0.6, 1.9), 0.8, 2.1, 0.4, 1.5, "motorcycle"),
    "animal": Typical((0.1, 3.0), None, None, 0.2, 1.5, "animal"),
    "other": Typical((0.1, 3.0), None, None, 0.15, 0.5, "other"),
}
KINDS = {
    "person": "person",
    "car": "car",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}
# COCO's animal classes (the "animal" supercategory of its 80 classes: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
# giraffe; Lin et al. 2014, "Microsoft COCO: Common Objects in Context").
ANIMALS = frozenset(("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"))

# ---- how a mask is read
MIN_MASK_PX = (
    100  # a mask smaller than this (at the picture's size) is a speck: a person 20 m away at 640 px is about 900
)
MIDDLE_SHARE = (
    0.6  # the share of a mask's columns, from its middle, that its bottom and top are read over: a swinging arm or
)
# a trailing bag does not make the bottom
BOTTOM_PERCENTILE = (
    90  # the bottom is this percentile of the lowest mask row of each of those columns: the feet, not the gap
)
# between the legs (a column's lowest row is the larger row number); the top, below, the same from the other side
TOP_PERCENTILE = 5  # the top is this percentile of each column's highest mask row: the head's, not one stray pixel
BAND_SHARE = 0.05  # the share of the mask's height at its bottom and top whose columns say where it is sideways
LOWER_SHARE = 0.25  # where the feet are out of the picture, the depth is read on the lowest share of the mask's rows
MIN_DEPTH_CELLS = 3  # a mask's own depth is read only where this many cells of the depth grid lie inside it (``place``)
MIN_DEPTH_PX = 20  # ... and on at least this many pixels that have a depth, else the instance is not placed
EDGE_PX = 1  # a mask whose lowest (or highest, leftmost, rightmost) row or column is within this of the picture's edge touches it
# The error of a mask's edge, as a share of the picture's long side: the person model's masks are upsampled from its own grid,
# and their edges are good to a couple of pixels at 640 (0.3% is 1.9 px). Chosen; not measured against hand-made masks.
FOOT_SD_FRAC = 0.003
# Where a body's place is read to, per axis, from its mask: the standard deviation of the second difference of consecutive sightings
# of one person on the real walk (45 triples of consecutive frames of 13 tracks: rms 0.85 and 1.10 m at 2 a second, less the
# 0.35 m/s^2 of walking's acceleration, over the square root of 6 for three independent places): 0.40 m. It is the foot that swings,
# the mask's rim and the depth's scale together, and what the places say of themselves is what the filter believes; the 0.08 m a foot's
# turn would give was believed before, and the speeds it made were 0.4 to 7.4 m/s.
CENTRE_SD_M = 0.40
# A vehicle's middle is not told from where its tyres touch the ground: the contact is anywhere along the side that faces the
# camera, so the middle is off by anything up to half the length along it. A uniform offset over a length L has a standard deviation
# of L over the square root of 12 (4.5 m: 1.3 m); ``Typical.centre_sd`` says it.
UNIFORM_SD = 12**-0.5
LATERAL_FLOOR_M = 0.05  # a place is never sure to better than this sideways
DEPTH_REL_SD = (
    0.05  # a depth model's error as a share of the distance, where a place is read from depth: "a few percent: 0.3%
)
# indoors and 2.9% outdoors" (``splat.dataset.MODEL_DEPTH_BOUND``'s own check), rounded up
OCC_REL = (
    3 * DEPTH_REL_SD
)  # a pixel nearer than the floor there by more than this share of the floor's depth is a surface above it
COLOUR_ERODE_PX = 2  # a mask's rim is blended with what is behind it: its colour is read this far in
MIN_COLOUR_PX = 30  # fewer pixels than this and the mask is used whole
COLOUR_SAMPLE = 4000  # at most this many of a mask's pixels are read for a colour

# ---- the floor, where the scan did not record one
FLOOR_FRAMES = 24  # the track's frames (spread through it) the floor is found in
FLOOR_STRIDE = 2  # of the track's depth samples, every this many on each axis
FLOOR_BIN_M = 0.05  # the floor's height is read in bins this high (``splat.ground.level``'s voxel: a depth model's mesh uses 4 cm)

Picture = np.ndarray
Mask = np.ndarray


@dataclass
class Plane:
    """The ground: ``point`` on it and its unit ``up``; ``e1``, ``e2`` are the axes of its own coordinates."""

    point: np.ndarray
    up: np.ndarray
    e1: np.ndarray = field(init=False)
    e2: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.point, self.up = np.asarray(self.point, np.float64), np.asarray(self.up, np.float64)
        self.up = self.up / np.linalg.norm(self.up)
        first = np.eye(3)[int(np.argmin(np.abs(self.up)))]
        self.e1 = first - (first @ self.up) * self.up
        self.e1 /= np.linalg.norm(self.e1)
        self.e2 = np.cross(self.up, self.e1)

    def height(self, p: np.ndarray) -> float:
        """How far ``p`` is above the plane (metres, along up)."""
        return float((np.asarray(p) - self.point) @ self.up)

    def coords(self, p: np.ndarray) -> np.ndarray:
        """``p``'s place on the plane in its own axes (2,)."""
        d = np.asarray(p) - self.point
        return np.array([d @ self.e1, d @ self.e2])

    def at(self, xy: np.ndarray, height: float = 0.0) -> np.ndarray:
        """The world point at plane coordinates ``xy`` and ``height`` above the plane."""
        return self.point + xy[0] * self.e1 + xy[1] * self.e2 + height * self.up

    def drop(self, p: np.ndarray) -> np.ndarray:
        """``p`` carried straight down onto the plane."""
        return np.asarray(p) - self.height(p) * self.up

    def level(self, v: np.ndarray) -> np.ndarray:
        """The part of the vector ``v`` that lies along the plane."""
        v = np.asarray(v)
        return v - (v @ self.up)[..., None] * self.up if v.ndim > 1 else v - (v @ self.up) * self.up


@dataclass
class View:
    """One frame of the track as this stage reads it."""

    n: int
    t: float
    K: np.ndarray  # (3, 3) at the picture's size, the principal point counted from a pixel's corner
    c2w: np.ndarray  # (4, 4) OpenCV axes, the scan's world
    size: tuple[int, int]  # the picture's (h, w)
    depth_file: Path | None = None
    depth_size: tuple[int, int] = (0, 0)  # (h, w) of the depth file's grid

    @property
    def eye(self) -> np.ndarray:
        return self.c2w[:3, 3]

    def ray(self, u: float, v: float) -> np.ndarray:
        """The direction, in the world, of the ray through picture coordinates (u, v) (a pixel's corner is an integer): its
        component along the camera's forward is 1, so a point ``eye + z * ray`` is ``z`` deep."""
        return self.c2w[:3, :3] @ np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])

    def project(self, p: np.ndarray) -> tuple[float, float, float] | None:
        """(u, v, depth) of the world point ``p`` in this picture, or None behind the camera."""
        cam = self.c2w[:3, :3].T @ (np.asarray(p) - self.eye)
        if cam[2] <= 1e-6:
            return None
        return (
            float(self.K[0, 0] * cam[0] / cam[2] + self.K[0, 2]),
            float(self.K[1, 1] * cam[1] / cam[2] + self.K[1, 2]),
            float(cam[2]),
        )

    def depth(self) -> np.ndarray | None:
        """The frame's depth grid (h, w) in metres, 0 where unknown; None where its file is missing."""
        if self.depth_file is None:
            return None
        try:
            h, w = self.depth_size
            return np.frombuffer(self.depth_file.read_bytes(), "<f2").astype(np.float32).reshape(h, w)
        except (OSError, ValueError):
            return None


@dataclass
class Seen:
    """What one instance gave in one frame: the payload of a ``follow.Place``."""

    n: int
    name: str
    kind: str
    score: float
    centre: np.ndarray  # (3,) the thing's own middle on the ground, world
    pos: np.ndarray  # (2,) the same on the plane
    height: float  # nan where the mask is not whole (``cut``): a cut mask says nothing of how tall the thing is
    extent_m: float  # the mask's width in metres at the centre's distance
    top_cut: bool  # the mask touches the top of the picture, or is hidden there
    side_cut: bool  # ... or a side: the width is a lower bound
    bottom_cut: (
        bool  # ... or the bottom is the picture's edge or something in front: the lowest pixel is not on the ground
    )
    how: str  # the range estimates the place is made of, joined by ``+``: ``ground``, ``depth``, ``stature`` (``fuse``)
    upper: np.ndarray | None
    lower: np.ndarray | None
    overall: np.ndarray | None  # the colour of the whole mask: what a cut mask can be known by
    box: tuple[int, int, int, int]  # first and last row, first and last column of the mask
    mask: Mask | None  # until the frame is followed: ``follow`` reads it for the overlap
    area: int
    cov: np.ndarray  # (2, 2) the error of ``pos``
    sd_r: float = 0.0  # the standard deviation of the range alone (along the view), as the estimates fused leave it
    height_sd: float = 0.0  # the error of ``height`` (m)
    estimates: tuple[Estimate, ...] = ()  # every range estimate the cut left valid, before they were fused
    axis: np.ndarray | None = None  # (3,) the unit direction along the ground the ranges are measured in
    number: int = 0  # its number in its frame's ids map (``ids.paint``) until the ids are final

    @property
    def whole(self) -> bool:
        """Whether the mask is the thing from top to bottom and from side to side: nothing cut it."""
        return not (self.top_cut or self.side_cut or self.bottom_cut)

    @property
    def cut(self) -> str:
        return "+".join(
            w for w, c in (("bottom", self.bottom_cut), ("top", self.top_cut), ("side", self.side_cut)) if c
        )


# ---- the ground ----------------------------------------------------------------------------------------------------------


def floor_height(views: Sequence[View]) -> float | None:
    """The height of the floor of the scan, from the depth of the track's frames: ``splat.ground.level`` (the level ground of a
    depth model's mesh) run on the points of ``FLOOR_FRAMES`` of them, spread through the track, as a mesh of the depth grid's quads.
    None where no level ground is seen below every camera."""
    pick = np.unique(np.linspace(0, len(views) - 1, min(FLOOR_FRAMES, len(views))).round().astype(int))
    points, triangles, first = [], [], 0
    for k in pick:
        view, depth = views[int(k)], views[int(k)].depth()
        if depth is None:
            continue
        d = depth[::FLOOR_STRIDE, ::FLOOR_STRIDE]
        h, w = d.shape
        u, v = (  # the picture's coordinates of the depth samples we kept: the centres of their pixels of the full grid
            (np.arange(w) * FLOOR_STRIDE + 0.5) / depth.shape[1] * view.size[1],
            (np.arange(h) * FLOOR_STRIDE + 0.5) / depth.shape[0] * view.size[0],
        )
        uu, vv = np.meshgrid(u, v)
        cam = np.stack([(uu - view.K[0, 2]) / view.K[0, 0] * d, (vv - view.K[1, 2]) / view.K[1, 1] * d, d], -1)
        points.append((cam @ view.c2w[:3, :3].T + view.eye).reshape(-1, 3))
        index = first + np.arange(h * w).reshape(h, w)
        ok = d > 0  # a step in depth is a steep triangle, which ``ground.level`` does not count
        quad = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
        a, b, c, e = index[:-1, :-1][quad], index[1:, :-1][quad], index[:-1, 1:][quad], index[1:, 1:][quad]
        triangles += [np.stack([a, b, c], 1), np.stack([b, e, c], 1)]
        first += h * w
    if not triangles:
        return None
    eyes_y = np.array([v.eye[1] for v in views])
    return ground.level(np.concatenate(points), np.concatenate(triangles), eyes_y, FLOOR_BIN_M)


def recorded_ground(scene: dict[str, Any]) -> float | None:
    """The height of the ground the scan's mesh recorded in the moment's ``scene.json`` (``mesh.ground.height``: the level ground
    ``splat.ground.level`` found in it), None where the mesh has none or there is no mesh yet."""
    mesh = scene.get("mesh") if isinstance(scene, dict) else None
    plane = mesh.get("ground") if isinstance(mesh, dict) else None
    height = plane.get("height") if isinstance(plane, dict) else None
    return float(height) if isinstance(height, int | float) and not isinstance(height, bool) else None


def ground_plane(views: Sequence[View], recorded: float | None = None) -> Plane | None:
    """The scan's ground as a plane with +y up. ``recorded`` is the height the scan's mesh recorded (``scene.json``:
    ``mesh.ground.height``): where there is one, there is no new fit. Otherwise the floor of the track's own depth
    (``floor_height``). None where neither finds one."""
    height = recorded if recorded is not None and np.isfinite(recorded) else floor_height(views)
    if height is None:
        return None
    return Plane(np.array([0.0, height, 0.0]), np.array(WORLD_UP))


# ---- one instance in one frame -------------------------------------------------------------------------------------------


def kind_of(name: str) -> str:
    """The kind (``TYPICAL``'s keys) of a class the model names."""
    return KINDS.get(name) or ("animal" if name in ANIMALS else "other")


def score_ok(name: str, score: float) -> bool:
    """Whether the model's score for an instance of class ``name`` is enough to place it (the worker keeps these already;
    ``poses``): a person's ``PEOPLE_SCORE``, any other class's ``OBJECT_SCORE``."""
    return score >= (PEOPLE_SCORE if name == "person" else OBJECT_SCORE)


def colours(
    picture: Picture, mask: Mask, box: tuple[int, int, int, int], halves: bool
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """The median colour (sRGB, 0 to 255) of the mask's pixels in its upper half and, for ``halves``, its lower half, and of the
    whole mask: read ``COLOUR_ERODE_PX`` inside the mask's rim, and from at most ``COLOUR_SAMPLE`` pixels."""
    r0, r1, c0, c1 = box
    window = mask[r0 : r1 + 1, c0 : c1 + 1]
    inner = movers.erode(window, COLOUR_ERODE_PX)
    if inner.sum() < MIN_COLOUR_PX:
        inner = window
    ys, xs = np.nonzero(inner)
    if len(ys) > COLOUR_SAMPLE:
        keep = np.linspace(0, len(ys) - 1, COLOUR_SAMPLE).astype(int)
        ys, xs = ys[keep], xs[keep]
    pixels = picture[ys + r0, xs + c0].astype(np.float64)
    overall = np.median(pixels, 0) if len(pixels) else None
    split = (r1 - r0 + 1) / 2
    top, bottom = pixels[ys < split], pixels[ys >= split]
    if not halves or not len(top) or not len(bottom):
        return overall, None, overall
    return np.median(top, 0), np.median(bottom, 0), overall


@dataclass
class Estimate:
    """One estimate of how far a thing's own axis is from the camera along the ground, and its standard deviation (metres)."""

    name: str
    r: float
    sd: float


def fuse(estimates: list[Estimate]) -> tuple[float, float, list[Estimate]] | None:
    """The range the estimates say together, its standard deviation, and the estimates used: their mean weighted by the
    reciprocals of their variances. Where they disagree by more than their errors allow (``CONSISTENCY_CHI2``), the one furthest from
    the rest, in its own deviations, is left out, once. None for none."""
    if not estimates:
        return None
    use = list(estimates)
    if len(use) >= 2:
        w = np.array([1 / e.sd**2 for e in use])
        mean = float(sum(wi * e.r for wi, e in zip(w, use, strict=True)) / w.sum())
        if sum(((e.r - mean) / e.sd) ** 2 for e in use) > CONSISTENCY_CHI2[len(use) - 1]:
            use.remove(max(use, key=lambda e: abs(e.r - mean) / e.sd))
    w = np.array([1 / e.sd**2 for e in use])
    return float(sum(wi * e.r for wi, e in zip(w, use, strict=True)) / w.sum()), float(w.sum() ** -0.5), use


def rays_at(view: View, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """``View.ray`` for arrays of picture coordinates: (n, 3)."""
    cam = np.stack([(us - view.K[0, 2]) / view.K[0, 0], (vs - view.K[1, 2]) / view.K[1, 1], np.ones_like(us)], -1)
    return cam @ view.c2w[:3, :3].T


def depth_at(depth: np.ndarray, ys: np.ndarray, xs: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The depth grid's value for picture pixels (rows ``ys``, columns ``xs``) of a picture of ``shape`` (h, w)."""
    dh, dw = depth.shape
    return depth[
        np.minimum(((ys + 0.5) * dh / shape[0]).astype(int), dh - 1),
        np.minimum(((xs + 0.5) * dw / shape[1]).astype(int), dw - 1),
    ]


def covered_below(
    others: Mask | None,
    depth: np.ndarray | None,
    view: View,
    plane: Plane,
    rows: tuple[int, int],
    cols: tuple[int, int],
) -> bool:
    """Whether the band of picture rows ``rows`` (first, last + 1), over columns ``cols``, is mostly something other than the
    floor: another instance's mask (``others``), or a surface nearer than the floor would be there (``depth`` against the ground
    plane's), at ``OCC_SHARE`` of the pixels or more (``OCC_BAND_FRAC``)."""
    (r0, r1), (c0, c1) = rows, cols
    if r1 <= r0 or c1 <= c0:
        return False
    if others is not None and float(others[r0:r1, c0:c1].mean()) >= OCC_SHARE:
        return True
    if depth is None:
        return False
    ys, xs = np.mgrid[r0:r1, c0:c1]
    z = depth_at(depth, ys.ravel(), xs.ravel(), others.shape if others is not None else (view.size[0], view.size[1]))
    d = rays_at(view, xs.ravel() + 0.5, ys.ravel() + 0.5)
    down = d @ plane.up
    above = plane.height(view.eye)
    floor = np.where(down < -1e-6, -above / np.where(down < -1e-6, down, -1.0), 0.0)
    ok = (z > 0) & (floor > 0)
    return bool(ok.any() and float(((z < (1 - OCC_REL) * floor) & ok).sum() / ok.sum()) >= OCC_SHARE)


def row_shift_m(view: View, plane: Plane, u: float, v: float, dir_: np.ndarray, rows: float) -> float:
    """How far along ``dir_`` the ground ray through picture (u, v) moves for a mask edge ``rows`` pixels off, or 0 where either
    ray does not go down to the plane."""
    spots = []
    for dv in (-rows, rows):
        d = view.ray(u, v + dv)
        down = d @ plane.up
        if down >= -1e-6:
            return 0.0
        spots.append(plane.level((-plane.height(view.eye) / down) * d) @ dir_)
    return float(abs(spots[1] - spots[0]) / 2)


def depth_scale(view: View, plane: Plane, depth: np.ndarray | None, covered: Mask | None) -> float | None:
    """What the frame's depth must be multiplied by to put it in the plane's metres: the median, over the depth cells that the
    plane says are floor and that no instance's mask (``covered``, the union at the picture's size) covers, of the floor's depth
    (from the camera's height above the plane and the cell's ray) over the cell's depth: the scale most of those cells agree on (the
    densest stretch of their ratios, ``OCC_REL`` wide each way), where at least ``FLOOR_SHARE`` of the floor cells of that kind do.
    None where they do not. No range of scales is assumed: a model's scale for a picture of a window laid on the world can be
    anything (a scan's last keyframes were 2.3 times too small on a stand-in), and a wall or a crowd does not agree on one."""
    if depth is None:
        return None
    dh, dw = depth.shape
    ys, xs = np.mgrid[0:dh, 0:dw]
    h, w = view.size
    rays = rays_at(view, (xs.ravel() + 0.5) * w / dw, (ys.ravel() + 0.5) * h / dh)
    down = rays @ plane.up
    above = plane.height(view.eye)
    on = (down < -1e-3) & (above > 0)
    floor = np.where(on, -above / np.where(on, down, -1.0), 0.0)
    z = depth.ravel()
    clear = np.ones(dh * dw, bool)
    if covered is not None:
        clear = ~covered[
            np.minimum(((ys.ravel() + 0.5) * h / dh).astype(int), h - 1),
            np.minimum(((xs.ravel() + 0.5) * w / dw).astype(int), w - 1),
        ]
    cells = on & clear & (z > 0)
    if cells.sum() < MIN_DEPTH_PX:
        return None
    logs = np.sort(np.log(floor[cells] / z[cells]))
    width = np.log1p(OCC_REL)  # cells within three relative deviations of the depth (``OCC_REL``) agree on one scale
    held = np.searchsorted(logs, logs + width, side="right") - np.arange(len(logs))
    best = int(np.argmax(held))
    if held[best] < FLOOR_SHARE * (on & clear).sum() or held[best] < MIN_DEPTH_PX:
        return None
    return float(np.exp(np.median(logs[best : best + int(held[best])])))


def place(
    inst: Instance, picture: Picture, n: int, view: View, plane: Plane, reach_m: float,
    others: Mask | None = None, depth: np.ndarray | None = None, scale: float | None = None,
) -> Seen | None:  # fmt: skip
    """Where one instance, found in the frame ``n``'s ``picture`` (h, w, 3), stood, how tall and wide it was, and its colours;
    None where it cannot be told: a speck, a class below its score, a middle behind the camera or past the scan's ``reach_m``, a
    whole mask whose height is not a kind of thing's (``TYPICAL``). ``others`` is the union of the other instances' masks in the
    picture and ``depth`` its depth grid (the frame's own where not given), ``scale`` what it is multiplied by to be in the plane's
    metres (``depth_scale``; None: it could not be read, and the depth's error is ``DEPTH_RAW_SD``).

    The mask is **cut** at the bottom where it touches the picture's edge or where something else is directly below it
    (``covered_below``: another instance, a nearer surface), at the top the same, at a side where it touches one. The range of the
    thing's axis from the camera is then up to three estimates (``Estimate``), each with its own standard deviation, and a cut
    leaves out those it spoils:

    - ``ground``: the ray through the lowest pixels meets the plane (needs the feet: not cut at the bottom). The error of one pixel
      row grows with the square of the range (``row_shift_m``);
    - ``depth``: the median distance along the ground of the mask's own pixels (needs nothing of the feet), with the depth's relative
      error (``DEPTH_REL_SD``);
    - ``stature``: the angle between the head and the feet and an adult's stature (``STATURE_M``, ``STATURE_SD_M``): a person
      whose mask is whole.

    The place is their fusion (``fuse``); the height is measured only from a whole mask."""
    mask = inst.mask
    h, w = mask.shape
    area = int(mask.sum())
    if area < MIN_MASK_PX or not score_ok(inst.name, inst.score):
        return None
    kind = kind_of(inst.name)
    typical = TYPICAL[kind]
    if depth is None:
        depth = view.depth()
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    span = r1 - r0 + 1
    a = c0 + int((c1 - c0 + 1) * (1 - MIDDLE_SHARE) / 2)
    b = max(a + 1, c1 + 1 - int((c1 - c0 + 1) * (1 - MIDDLE_SHARE) / 2))
    middle = mask[:, a:b]
    has = middle.any(0)
    lowest = (h - 1 - np.argmax(middle[::-1], axis=0))[has]
    highest = np.argmax(middle, axis=0)[has]
    bottom = int(np.percentile(lowest, BOTTOM_PERCENTILE, method="nearest"))  # a column's own row, not between two
    top = int(np.percentile(highest, TOP_PERCENTILE, method="nearest"))
    band = max(2, int(BAND_SHARE * span))
    feet = np.flatnonzero(mask[max(r0, bottom - band) : bottom + 1].any(0))
    head = np.flatnonzero(mask[top : top + band + 1].any(0))
    u_foot, u_head = (feet[0] + feet[-1] + 1) / 2, (head[0] + head[-1] + 1) / 2
    wide = max(2, round(OCC_BAND_FRAC * max(h, w)))
    bottom_cut = r1 >= h - EDGE_PX or covered_below(
        others, depth, view, plane, (bottom + 1, min(h, bottom + 1 + wide)), (a, b)
    )
    top_cut = r0 <= EDGE_PX - 1 or (
        others is not None and float(others[max(0, top - wide) : top, a:b].mean() if top > 0 else 0.0) >= OCC_SHARE
    )
    side_cut = c0 <= EDGE_PX - 1 or c1 >= w - EDGE_PX
    eye_h = plane.height(view.eye)
    if eye_h <= 0:
        return None
    # The bearing of the thing's axis: the ray through its feet, or, with no feet, through the middle of the mask.
    u_axis, v_axis = (float(u_foot), float(bottom + 1)) if not bottom_cut else ((c0 + c1 + 1) / 2, (r0 + r1 + 1) / 2)
    axis = plane.level(view.ray(u_axis, v_axis))
    if np.linalg.norm(axis) < 1e-6:
        return None
    dir_ = axis / np.linalg.norm(axis)
    sd_px = FOOT_SD_FRAC * max(h, w)
    found: list[Estimate] = []
    if not bottom_cut:
        ray = view.ray(float(u_foot), float(bottom + 1))
        down = ray @ plane.up
        if down < -1e-6:
            contact = view.eye + (-eye_h / down) * ray
            found.append(Estimate("ground", float(plane.level(contact - view.eye) @ dir_) + typical.near_to_centre,
                                  row_shift_m(view, plane, float(u_foot), float(bottom + 1), dir_, sd_px)))  # fmt: skip
    if depth is not None:
        # The depth is blended at a thing's edge with what is behind it (a depth model's map is smooth), so it is read from the mask
        # eroded by one cell of the depth grid; a mask with fewer than ``MIN_DEPTH_CELLS`` cells of its own left has none.
        cell = int(np.ceil(max(h / depth.shape[0], w / depth.shape[1])))
        inner = movers.erode(mask[r0 : r1 + 1, c0 : c1 + 1], max(COLOUR_ERODE_PX, cell))
        ys, xs = np.nonzero(inner)
        if len(ys) > DEPTH_SAMPLE:
            keep = np.linspace(0, len(ys) - 1, DEPTH_SAMPLE).astype(int)
            ys, xs = ys[keep], xs[keep]
        ys, xs = ys + r0, xs + c0
        cells = len(
            {
                (int((y + 0.5) * depth.shape[0] / h), int((x + 0.5) * depth.shape[1] / w))
                for y, x in zip(ys, xs, strict=True)
            }
        )
        z = depth_at(depth, ys, xs, (h, w)) if cells >= MIN_DEPTH_CELLS else np.zeros(len(ys))
        use = (z > 0) & (z <= reach_m)
        if use.sum() >= MIN_DEPTH_PX:
            points = z[use, None] * rays_at(view, xs[use] + 0.5, ys[use] + 0.5)
            r_d = float(np.median(plane.level(points) @ dir_)) * (scale or 1.0) + typical.near_to_centre
            found.append(
                Estimate(
                    "depth", r_d, max((DEPTH_REL_SD if scale is not None else DEPTH_RAW_SD) * r_d, LATERAL_FLOOR_M)
                )
            )
    if kind == "person" and not (bottom_cut or top_cut):

        def spread(vt: float, vb: float) -> float:
            t, f_ = view.ray(float(u_axis), vt), view.ray(float(u_axis), vb)
            below = (f_ @ plane.up) / np.linalg.norm(
                plane.level(f_)
            )  # the feet's slope: a foot at or over the horizon is no foot
            gap = (t @ plane.up) / np.linalg.norm(plane.level(t)) - below
            return STATURE_M / gap if gap > 1e-6 and below < 0 else 0.0

        r_s = spread(float(top), float(bottom + 1))
        if r_s > 0:
            pixel = float(
                np.hypot(spread(top - sd_px, bottom + 1.0) - r_s, spread(float(top), bottom + 1 + sd_px) - r_s)
            )
            found.append(Estimate("stature", r_s, float(np.hypot(pixel, r_s * STATURE_SD_M / STATURE_M))))
    fused = fuse(found)
    if fused is None:
        return None
    r, sd_r, used = fused
    if r <= 1e-3:
        return None
    centre = plane.drop(view.eye) + r * dir_
    z_centre = float((centre - view.eye) @ view.c2w[:3, 2])
    if z_centre <= 0 or z_centre > reach_m:
        return None
    height, height_sd = float("nan"), 0.0
    if not (bottom_cut or top_cut):
        up_ray = view.ray(float(u_head), float(top))
        sideways = np.linalg.norm(plane.level(up_ray))
        if sideways < 1e-6:
            return None
        height = eye_h + r / sideways * float(up_ray @ plane.up)
        if not np.isfinite(height) or not typical.height[0] <= height <= typical.height[1]:
            return None
        height_sd = float(np.hypot(abs(height - eye_h) * sd_r / r, r * sd_px / view.K[1, 1]))
    extent = (c1 - c0 + 1) * z_centre / view.K[0, 0]
    sd_l = max(LATERAL_FLOOR_M, sd_px * r / view.K[0, 0])
    along = plane.coords(view.eye + dir_) - plane.coords(view.eye)
    along /= np.linalg.norm(along)
    across = np.array([-along[1], along[0]])
    cov = sd_r**2 * np.outer(along, along) + sd_l**2 * np.outer(across, across) + typical.centre_sd**2 * np.eye(2)
    upper, lower_colour, overall = colours(picture, mask, (r0, r1, c0, c1), kind == "person")
    return Seen(
        n, inst.name, kind, float(inst.score), centre, plane.coords(centre), float(height), float(extent), top_cut, side_cut,
        bottom_cut, "+".join(e.name for e in used), upper, lower_colour, overall, (r0, r1, c0, c1), mask, area, cov, sd_r, height_sd,
        tuple(found), dir_,
    )  # fmt: skip


# ---- following them ------------------------------------------------------------------------------------------------------

# The track's projected box is this much larger than the thing was seen to be, each way: a swinging arm, a mask's own error.
BOX_MARGIN = 0.25


def box_overlap(view: View, plane: Plane, track: follow.Track, pos: np.ndarray, found: Place) -> float:
    """How much of ``found``'s mask lies where ``track`` says its thing is in this frame: the share of the mask's pixels inside the
    picture's box of the thing, as big as it was last seen (``BOX_MARGIN`` more each way), standing at ``pos`` on the plane. The
    camera moves between frames, so the box is the thing's place in the world, projected into this frame, and not its old mask."""
    seen: Seen = found.payload
    last: Seen = next(s.place.payload for s in reversed(track.steps) if s.place is not None)  # type: ignore[union-attr]
    if seen.mask is None or not seen.area:
        return 0.0
    foot = plane.at(pos)
    away = plane.level(foot - view.eye)
    reach = np.linalg.norm(away)
    if reach < 1e-6:
        return 0.0
    half = (1 + BOX_MARGIN) * last.extent_m / 2 * np.cross(plane.up, away / reach)
    corners = [
        foot + sign * half + up * (1 + BOX_MARGIN) * (last.height if np.isfinite(last.height) else STATURE_M) * plane.up
        for sign in (-1, 1)
        for up in (0.0, 1.0)
    ]
    seen_at = [view.project(c) for c in corners]
    if any(c is None for c in seen_at):
        return 0.0
    us, vs = [c[0] for c in seen_at], [c[1] for c in seen_at]  # type: ignore[index]
    h, w = seen.mask.shape
    r0, r1 = max(0, int(np.floor(min(vs)))), min(h, int(np.ceil(max(vs))))
    c0, c1 = max(0, int(np.floor(min(us)))), min(w, int(np.ceil(max(us))))
    return float(seen.mask[r0:r1, c0:c1].sum() / seen.area) if r1 > r0 and c1 > c0 else 0.0


def as_place(seen: Seen) -> Place:
    """The place a track hears: a track may be born from an instance whose mask is whole and whose range is known to within
    ``BIRTH_SD_M``, and from no other."""
    typical = TYPICAL[seen.kind]
    group = f"other:{seen.name}" if seen.kind == "other" else typical.group
    return Place(group, seen.pos, seen.cov, typical.accel_sd, seen, start=seen.whole and seen.sd_r <= BIRTH_SD_M)


def looks_like(track: follow.Track, found: Place) -> float:
    """What the difference in looks between a track's last sighting and the instance ``found`` adds to the pair's cost: the
    squared colour distance over ``COLOUR_SD`` (the upper and lower halves where both masks are whole, else the whole mask's colour,
    which a cut mask still has), at most ``APPEARANCE_CAP``. Height is not used: on the real walk a person's measured height varies
    by more from sighting to sighting (standard deviation 0.08 to 0.18 m over three tracks) than people differ (0.092 m), and in the
    simulated crowd it changed no id."""
    other: Seen = found.payload
    last: Seen = next(s.place.payload for s in reversed(track.steps) if s.place is not None)  # type: ignore[union-attr]
    cost = 0.0
    if (
        last.whole
        and other.whole
        and last.upper is not None
        and last.lower is not None
        and other.upper is not None
        and other.lower is not None
    ):
        cost += float(((last.upper - other.upper) ** 2).sum() + ((last.lower - other.lower) ** 2).sum()) / COLOUR_SD**2
    elif last.overall is not None and other.overall is not None:
        cost += float(((last.overall - other.overall) ** 2).sum()) / COLOUR_SD**2
    return min(cost, APPEARANCE_CAP)


# ---- the objects ---------------------------------------------------------------------------------------------------------


def unit(v: np.ndarray, otherwise: np.ndarray) -> np.ndarray:
    """``v`` as a unit vector, or ``otherwise`` where it is no direction at all."""
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-9 else otherwise


def heading_in_plane(velocity: np.ndarray, speed: float, last: np.ndarray | None, facing: np.ndarray) -> np.ndarray:
    """A thing's heading (2,) in the plane's axes: the direction it moves in when it moves faster than ``WALKING_MPS``, else the
    last heading it had, else the way it faces the camera (``facing``)."""
    if speed > WALKING_MPS:
        return velocity / speed
    return last if last is not None else facing


def rounded(values: Sequence[float] | np.ndarray, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def median_colour(parts: list[np.ndarray | None]) -> list[int] | None:
    found = [p for p in parts if p is not None]
    return [int(round(c)) for c in np.median(np.stack(found), 0)] if found else None


def typical_height(kind: str) -> float | None:
    """The height of a kind when no sighting of the thing was whole: a person's the mean adult stature (``STATURE_M``); a kind
    with no height of its own to guess (a vehicle's is the middle of its range) the middle of its range."""
    return round(STATURE_M if kind == "person" else sum(TYPICAL[kind].height) / 2, 3)


def thing(followed: follow.Followed, plane: Plane, views: dict[int, View], fps: float) -> dict[str, Any]:
    """One followed track as an entry of the file's ``objects`` (without its ``id``)."""
    seens: list[Seen] = [p.payload for p in followed.places if p is not None]
    votes = Counter()
    for s in seens:
        votes[s.kind] += s.score
    kind = votes.most_common(1)[0][0]
    mine = [s for s in seens if s.kind == kind]
    name = Counter(s.name for s in mine).most_common(1)[0][0]
    typical = TYPICAL[kind]
    whole = [s.height for s in mine if s.whole]
    whole = whole if len(whole) >= HEIGHT_MIN_WHOLE else []
    broad = [s.extent_m for s in mine if not s.side_cut] or [s.extent_m for s in mine]
    samples, last = [], None
    for k, n in enumerate(followed.frames):
        n = int(n)
        x, y, vx, vy = followed.state[k]
        known = followed.vel_sd is None or followed.vel_sd[k] <= VELOCITY_SD_MAX
        speed = float(np.hypot(vx, vy)) if known else 0.0
        view = views[n]
        facing = unit(plane.coords(view.eye) - np.array([x, y]), np.array([1.0, 0.0]))
        last = heading_in_plane(np.array([vx, vy]), speed, last, facing)
        place_here = followed.places[k]
        samples.append({
            "t": round(n / fps, 6), "foot": rounded(plane.at(np.array([x, y])), 3),
            "heading": rounded(last[0] * plane.e1 + last[1] * plane.e2, 4), "speed": round(speed, 3),
            "seen": place_here is not None, "score": round(place_here.payload.score, 3) if place_here else 0.0,
            "foot_from": place_here.payload.how if place_here else "predicted",
            "cut": place_here.payload.cut if place_here else "", "range_sd": round(place_here.payload.sd_r, 3) if place_here else None,
        })  # fmt: skip
    return {
        "kind": kind, "class": name, "ego": False,
        "height_m": round(float(np.median(whole)), 3) if whole else typical_height(kind), "height_from": "measured" if whole else "prior",
        "width_m": typical.width if typical.width is not None else round(float(np.median(broad)), 3),
        "length_m": typical.length,
        "colours": {"upper": median_colour([s.upper for s in mine]),
                    "lower": median_colour([s.lower for s in mine]) if kind == "person" else None},
        "samples": samples,
    }  # fmt: skip


def smoothed(xy: np.ndarray, width: int) -> np.ndarray:
    """``xy`` (n, 2) averaged over ``width`` samples around each (the ends repeated)."""
    if width <= 1 or len(xy) < 2:
        return xy
    pad = np.pad(xy, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
    kernel = np.ones(width) / width
    return np.stack([np.convolve(pad[:, a], kernel, "valid") for a in (0, 1)], 1)


def ego(views: Sequence[View], plane: Plane, fps: float) -> dict[str, Any]:
    """The camera holder as an entry of the file's ``objects``: the camera's centre dropped along ``-up`` onto the plane at every
    frame, a stature from its height there over ``EYE_TO_STATURE``, a heading from the path smoothed over ``EGO_SMOOTH_S``."""
    heights = np.array([plane.height(v.eye) for v in views])
    feet = np.stack([plane.coords(v.eye) for v in views])
    path = smoothed(feet, max(1, round(EGO_SMOOTH_S * fps)))
    velocity = np.gradient(path, 1.0 / fps, axis=0) if len(path) > 1 else np.zeros_like(path)
    samples, last = [], None
    for k, view in enumerate(views):
        speed = float(np.hypot(*velocity[k]))
        looking = plane.level(view.c2w[:3, 2])
        facing = unit(np.array([looking @ plane.e1, looking @ plane.e2]), np.array([1.0, 0.0]))
        last = heading_in_plane(velocity[k], speed, last, facing)
        samples.append({
            "t": round(view.n / fps, 6), "foot": rounded(plane.at(feet[k]), 3),
            "heading": rounded(last[0] * plane.e1 + last[1] * plane.e2, 4), "speed": round(speed, 3),
            "seen": True, "score": 1.0, "foot_from": "camera", "cut": "", "range_sd": None,
        })  # fmt: skip
    stature = float(np.median(heights)) / EYE_TO_STATURE
    return {
        "kind": "person", "class": "person", "ego": True, "height_m": round(stature, 3),
        "width_m": round(SHOULDER_OVER_STATURE * stature, 3), "length_m": None, "height_from": "camera",
        "colours": {"upper": None, "lower": None}, "samples": samples,
    }  # fmt: skip


def document(fps: float, plane: Plane, things: list[dict[str, Any]], holder: dict[str, Any]) -> dict[str, Any]:
    """The file: the followed things by when they first appeared, then the camera holder, each with its ``id`` (``FIRST_ID`` and
    up, in that order)."""
    things = sorted(things, key=lambda t: t["samples"][0]["t"])
    listed = [{"id": k, **t} for k, t in enumerate([*things, holder], start=FIRST_ID)]
    return {
        "version": VERSION, "stage": STAGE, "fps": float(fps), "up": rounded(plane.up, 6),
        "ground": {"point": rounded(plane.point, 4), "normal": rounded(plane.up, 6)}, "objects": listed,
    }  # fmt: skip


def write(folder: Path, doc: dict[str, Any], ids_of: dict[str, dict[str, Any]] | None = None) -> None:
    """``objects.json`` into the track's ``folder``, and a line for it in the ``frames.json`` there (``"objects"``), with each
    frame's ids file (``ids_of``: a frame's key -> its ``ids`` line, ``ids.write``) on the frame's own line."""
    atomic_text(folder / FILE_OBJECTS, json.dumps(doc, allow_nan=False))
    listed = json.loads((folder / FILE).read_text(encoding="utf-8"))
    listed["objects"] = FILE_OBJECTS
    known = ids_of or {}
    for frame in listed["frames"]:
        if frame.get("key") in known:
            frame["ids"] = known[frame["key"]]
    atomic_text(folder / FILE, json.dumps(listed))


def remove(folder: Path) -> None:
    """The track's ``objects.json``, its frames' ids files (``ids``) and their lines in ``frames.json``, where there are any (a
    track that is made again has none until its objects are)."""
    (folder / FILE_OBJECTS).unlink(missing_ok=True)
    try:
        listed = json.loads((folder / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ids.remove(folder, {})
        return
    before = json.dumps(listed)
    listed.pop("objects", None)
    ids.remove(folder, listed)
    if json.dumps(listed) != before:
        atomic_text(folder / FILE, json.dumps(listed))


def read_views(folder: Path, listed: dict[str, Any]) -> list[View]:
    """The frames of the track's index ``listed`` (``frames.json`` as ``track.build`` writes it) as views."""
    return [
        View(
            int(f["index"]), float(f["t"]), np.array(f["K"], np.float64), np.array(f["c2w"], np.float64),
            (int(f["image"]["h"]), int(f["image"]["w"])), folder / f["depth"]["file"],
            (int(f["depth"]["h"]), int(f["depth"]["w"])),
        )
        for f in listed["frames"]
    ]  # fmt: skip


def build(folder: Path, video: Path, *, look: people.Find, reach_m: float, recorded_ground: float | None = None,
          say: Callable[[str], None] = print, step: Step = no_step,
          stopped: Callable[[], bool] = lambda: False) -> dict[str, Any] | None:  # fmt: skip
    """Write ``objects.json`` for the track in ``folder`` (``frames.json`` and its files: ``track.build``), made from ``video``
    (the file the scan was made from), with the person model ``look`` (``people.Find``) asked for every frame's instances.
    ``reach_m`` is how far the scan's depth is trusted (``capture.json``'s); ``recorded_ground`` the height the scan's mesh
    recorded for the ground (``scene.json``), if it did. ``step("frames", done, total)`` is told as the frames go by and
    ``stopped()`` is asked before each batch of them: when it says so, ``track.Stopped`` is raised and nothing is written.
    Returns ``{objects, people, seconds}`` (the camera holder not counted), or None where there is no ground to put anything on
    (it says so, and no file is left). Raises what ``look`` raises, and ValueError for a video that has fewer frames than the
    track.

    It also writes each frame's ids file (``ids``) once the ids are final. Until then it keeps, for each frame, the map of the
    instances placed in it (``ids.paint``: a byte a pixel of the track's grid, at most ``live.LIVE_DEPTH_W`` columns), and an
    instance's mask at the picture's size only until its frame is followed. For a 60 s clip at 10 frames a second that is 600 maps,
    252 x 140 for a 16:9 video's depth (21 MB) and 189 x 252 for a 3:4 portrait one's (29 MB), beside one batch's instance masks
    (``people.BATCH`` pictures, a byte a pixel: 0.3 MB an instance at 640 x 480), which the step held before."""
    from .track import Stopped

    started = time.monotonic()
    remove(folder)
    listed = json.loads((folder / FILE).read_text(encoding="utf-8"))
    views = read_views(folder, listed)
    if not views:
        raise ValueError(f"{folder}: a track with no frames has no objects")
    plane = ground_plane(views, recorded_ground)
    if plane is None:
        say("objects: no level ground in the scan to stand anything on: none placed")
        return None
    fps = float(listed["fps"])
    by_frame = {v.n: v for v in views}
    height, width = views[0].size
    tracker = follow.Tracker(fps, like=looks_like)
    pending: list[tuple[View, Picture]] = []
    done = 0
    painted: dict[int, np.ndarray] = {}  # a frame's instances, numbered in it (``ids.paint``), until the ids are final

    def moving(n: int) -> np.ndarray:
        """The frame ``n``'s mask (bool, the track's grid)."""
        part = listed["frames"][n]["mask"]
        return np.frombuffer((folder / part["file"]).read_bytes(), np.uint8).reshape(part["h"], part["w"]) > 0

    def flush() -> None:
        nonlocal done
        if not pending:
            return
        if stopped():
            raise Stopped
        found = people.instances(look, np.stack([p for _, p in pending]))
        for (view, picture), each in zip(pending, found, strict=True):
            depth = view.depth()
            union = np.zeros(view.size, bool)
            for inst in each:
                union |= inst.mask
            seens = []
            scale = depth_scale(view, plane, depth, union)
            for inst in each:
                rest = (
                    union & ~inst.mask
                )  # what the others cover (their masks may overlap this one's: only the rest counts)
                if (s := place(inst, picture, view.n, view, plane, reach_m, rest, depth, scale)) is not None:
                    seens.append(s)
            tracker.overlap = lambda track, pos, other, view=view: box_overlap(view, plane, track, pos, other)  # type: ignore[misc]
            tracker.step(view.n, [as_place(s) for s in seens])
            ranges = [float(np.linalg.norm(s.centre - view.eye)) for s in seens]
            painted[view.n] = ids.paint([s.mask for s in seens], ranges, moving(view.n))
            for number, s in enumerate(seens, start=1):
                s.mask, s.number = None, number
        done += len(pending)
        pending.clear()
        step("frames", done, len(views))

    count = 0
    for n, picture in enumerate(keyframes.frames(video, fps, width, height)):
        if n >= len(views):
            break
        count = n + 1
        pending.append((views[n], picture))
        if len(pending) == BATCH:
            flush()
    flush()
    if count < len(views):
        raise ValueError(f"{video.name}: {count} pictures at {fps:g} a second for a track of {len(views)} frames")
    followed = tracker.finish()  # by first sighting: the order ``document`` numbers them in
    things = [thing(f, plane, by_frame, fps) for f in followed]
    # a frame -> an instance's number in it -> its thing's id
    numbers: dict[int, dict[int, int]] = {n: {} for n in painted}
    for k, f in enumerate(followed, start=FIRST_ID):
        for p in f.places:
            if p is not None:
                numbers[p.payload.n][p.payload.number] = k
    ids_of = {}
    for n, numbered in numbers.items():
        if numbered:  # a frame with no followed thing in it has no file
            key = listed["frames"][n]["key"]
            ids_of[key] = ids.write(folder, key, ids.final(painted.pop(n), numbered, moving(n)))
    write(folder, document(fps, plane, things, ego(views, plane, fps)), ids_of)
    step("frames", len(views), len(views))
    kinds = Counter(t["kind"] for t in things)
    return {"objects": len(things), "people": kinds["person"], "seconds": round(time.monotonic() - started, 1)}
