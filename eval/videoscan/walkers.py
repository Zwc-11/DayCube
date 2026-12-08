"""The people and cars of the simulated square (``town.py``) and the truth about them: where each one's feet are, how tall
it is and which way it faces, at any moment of the walk. It is the answer key for ``objects.py``, which scores the things a
video scan finds in the video (``daycube scan-video``, docs/live.md "Things as objects").

Nothing here needs Blender: ``town.py`` draws what this module says (humanoids, parked cars) and the scorer reads it, and the
stand-in of the test suite (``tests/walker_town.py``) casts rays at the same figures.

The phone's walk is here too (``walk``, ``phone``): the figures' paths are laid against it.

- ``WALKERS``: five people. ``ahead`` walks the phone's own path, ``LEAD_M`` in front of it, as the man does in the real
  video; ``cross_a`` and ``cross_b`` cross the phone's path from opposite sides and pass each other 0.6 m apart, 4 to 5 m in front of
  it; ``curve`` walks an arc and goes round it; ``still`` stands. None of them walks through anything the square has
  (``tests/test_eval_objects.py`` checks).
- ``CARS``: two parked ones.
- A figure's place is ``at(t)``: ``foot`` (x, y, 0 metres, +z up), ``heading`` (a unit vector in the ground plane), ``speed``
  (metres a second) and ``height``. A person walks when ``speed`` is over ``WALKING_MPS``.

The humanoids are built from the proportions of an adult (Drillis and Contini 1966, "Body Segment Parameters"; as drawn in
Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed., 2009, fig. 4.1): head to the top of the head, shoulders at
0.818 of the height, hips at 0.530, knees at 0.285, shoulder width 0.259, foot length 0.152 (``Proportions``). They walk by swinging
legs and arms with the distance walked (``gait``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np

SECONDS, RATE = 20.0, 5  # a 20 s walk filmed at 5 frames a second
SPEED, EYE = 1.2, 1.5  # metres a second, and how high the phone is held

Path = Callable[[float], tuple[np.ndarray, np.ndarray]]  # time -> foot (x, y), unit heading (x, y)


def walk(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the walker is and is heading at time ``t``, without the hand's shake: +x across the square, a slow
    S-curve, a turn at the end. The point is the phone's height above the ground; the heading is a unit vector."""
    x = -4 + SPEED * t
    y = -0.6 + 1.1 * math.sin(2 * math.pi * t / 17.0) + 0.04 * max(0.0, t - 14) ** 2
    dy = 1.1 * 2 * math.pi / 17.0 * math.cos(2 * math.pi * t / 17.0) + 0.08 * max(0.0, t - 14)
    heading = np.array([SPEED, dy, 0.0])
    return np.array([x, y, EYE]), heading / np.linalg.norm(heading)


def phone(t: float) -> tuple[np.ndarray, np.ndarray]:
    """The phone itself: the walk with step bounce, sway and the hand's tremor, looking a little down and toward
    things."""
    p, h = walk(t)
    side = np.array([-h[1], h[0], 0.0])
    p = p + np.array([0, 0, 0.02 * math.sin(2 * math.pi * 1.9 * t)]) + side * 0.02 * math.sin(2 * math.pi * 0.95 * t)
    yaw = math.radians(
        10 * math.sin(2 * math.pi * t / 9.0)
        + 0.6 * math.sin(2 * math.pi * 3.1 * t)
        + 0.3 * math.sin(2 * math.pi * 7.3 * t + 1)
    )
    pitch = math.radians(-7 + 0.4 * math.sin(2 * math.pi * 2.7 * t + 2))
    f = math.cos(yaw) * h + math.sin(yaw) * side
    f = math.cos(pitch) * f + math.sin(pitch) * np.array([0, 0, 1.0])
    return p, f / np.linalg.norm(f)


PHONE_SIZE = (640, 360)  # the phone's picture, px (``town.py``'s PHONE lens)
PHONE_HFOV_DEG = 69.4  # its horizontal field of view: a phone's main camera, filming landscape
NEAR_M = 0.3  # nearer than this to the phone is no distance to be told: out of view


def in_view(eye: np.ndarray, forward: np.ndarray, point: np.ndarray, range_m: float, margin_m: float = 0.0) -> bool:
    """Whether ``point`` is in the phone's picture sideways (its horizontal field of view and ``margin_m`` more each side: a figure's
    own half width; whatever its height) and between ``NEAR_M`` and ``range_m`` metres in front of it, along the camera's
    forward. Nothing in the way is looked for."""
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    d = np.asarray(point, float) - eye
    z = float(d @ forward)
    return NEAR_M < z <= range_m and abs(float(d @ right)) <= z * math.tan(math.radians(PHONE_HFOV_DEG) / 2) + margin_m


WALKING_MPS = (
    0.4  # a person walks above this speed (Perry et al. 1995: under 0.4 m/s is household ambulation; as ``objects.py``)
)
LEAD_M = 2.8  # the man ahead walks this far in front of the phone, along its path: "just ahead", as in the real walk he was seen on. At this
# distance his feet are out of the bottom of the picture in most frames (155 of the 160 frames of the stand-in's 16 s track, ``tests/walker_town.py``: the
# phone looks 7 degrees down with a 21 degree half height, and a foot 2.8 m ahead of a phone held at 1.5 m is 28 degrees down), so
# his place is read from the depth: the case the real walk has
STRIDE_M = 1.4  # a stride (two steps) at the 1.2 to 1.4 m/s of a walk (about 110 steps a minute)
DIFF_S = 0.05  # the step of the central difference a speed is read with


@dataclass(frozen=True)
class Proportions:
    """An adult's proportions as fractions of their height (the module's docstring)."""

    shoulder_height: float = 0.818
    hip_height: float = 0.530
    knee_height: float = 0.285
    shoulder_width: float = 0.259
    hip_width: float = 0.191
    foot_length: float = 0.152
    foot_width: float = 0.055
    ankle_height: float = 0.039
    head_height: float = 0.130
    head_width: float = 0.090  # a head's breadth, about 0.15 m on an adult of 1.7 m
    chest_depth: float = 0.130  # a body's depth from front to back, about 0.22 m on an adult of 1.7 m
    arm_width: float = 0.040
    leg_width: float = 0.075


BODY = Proportions()


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def line(a: tuple[float, float], b: tuple[float, float], speed: float, start: float = 0.0) -> Path:
    """From ``a`` at ``start`` seconds to ``b`` at ``speed``: before it, standing at ``a``, after it standing at ``b``; facing
    along the line."""
    a, b = np.array(a, float), np.array(b, float)
    d = unit(b - a)
    length = float(np.linalg.norm(b - a))

    def path(t: float) -> tuple[np.ndarray, np.ndarray]:
        return a + d * min(max(speed * (t - start), 0.0), length), d

    return path


def arc(
    centre: tuple[float, float], radius: float, angle: float, speed: float, turn: float, start: float = 0.0
) -> Path:
    """Around ``centre`` at ``radius`` from ``angle`` (radians) at ``start`` seconds, at ``speed``, counter-clockwise for
    ``turn`` +1, clockwise for -1, for ever."""
    c = np.array(centre, float)

    def path(t: float) -> tuple[np.ndarray, np.ndarray]:
        a = angle + turn * speed * (t - start) / radius
        p = c + radius * np.array([math.cos(a), math.sin(a)])
        return p, turn * np.array([-math.sin(a), math.cos(a)])

    return path


def ahead(lead_m: float, aside_m: float) -> Path:
    """The phone's own path, ``lead_m`` metres of it in front and ``aside_m`` to the left of it."""

    def path(t: float) -> tuple[np.ndarray, np.ndarray]:
        p, h = walk(t + lead_m / SPEED)
        left = np.array([-h[1], h[0]])
        return p[:2] + aside_m * left, h[:2]

    return path


def stand(at: tuple[float, float], facing: tuple[float, float]) -> Path:
    d = unit(np.array(facing, float))

    def path(_: float) -> tuple[np.ndarray, np.ndarray]:
        return np.array(at, float), d

    return path


@dataclass(frozen=True)
class Walker:
    name: str
    height: float  # metres
    path: Path
    shirt: tuple[int, int, int]  # sRGB, 0 to 255
    trousers: tuple[int, int, int]

    def at(self, t: float) -> dict[str, object]:
        """The walker at time ``t``: ``foot``, ``heading`` (unit, in the ground plane), ``speed`` and ``height``."""
        (p, h), (a, _), (b, _) = self.path(t), self.path(t - DIFF_S), self.path(t + DIFF_S)
        return {
            "name": self.name, "kind": "person", "foot": [float(p[0]), float(p[1]), 0.0],
            "heading": [float(h[0]), float(h[1]), 0.0], "speed": float(np.linalg.norm(b - a) / (2 * DIFF_S)),
            "height": self.height,
        }  # fmt: skip


@dataclass(frozen=True)
class Car:
    name: str
    centre: tuple[float, float]
    heading: tuple[float, float]  # the way its nose points
    length: float = 4.3  # a compact car: the VW Golf VIII is 4.28 x 1.79 x 1.46 m
    width: float = 1.8
    height: float = 1.45
    colour: tuple[int, int, int] = (200, 30, 30)

    def at(self, t: float) -> dict[str, object]:
        h = unit(np.array(self.heading, float))
        return {
            "name": self.name, "kind": "car", "foot": [self.centre[0], self.centre[1], 0.0],
            "heading": [float(h[0]), float(h[1]), 0.0], "speed": 0.0, "height": self.height,
            "length": self.length, "width": self.width,
        }  # fmt: skip


WALKERS = [
    Walker("ahead", 1.78, ahead(LEAD_M, 0.3), (28, 28, 30), (40, 40, 52)),
    Walker("cross_a", 1.70, line((7.4, 7.2), (7.4, -20.0), 1.25), (205, 40, 40), (30, 50, 130)),
    Walker("cross_b", 1.62, line((8.0, -6.8), (8.0, 20.0), 1.15), (230, 200, 40), (70, 70, 70)),
    Walker("curve", 1.84, arc((17.5, 0.5), 3.0, math.radians(225), 1.1, -1), (60, 110, 200), (200, 190, 170)),
    Walker("still", 1.66, stand((5.6, 1.9), (-0.8, -0.6)), (40, 150, 70), (110, 80, 50)),
]
CARS = [
    Car("parked_a", (11.2, -3.9), (1.0, 0.0), colour=(190, 40, 40)),
    Car("parked_b", (22.2, -3.6), (-1.0, 0.0), colour=(40, 60, 170)),
]


# ---- what the square has that nobody walks through ---------------------------------------------------------------------------

# Footprints of the square's fixed things as ``town.py`` builds them (its ``TRUCK``, ``CAR``, ``TREES``, benches, bins, lamps,
# planters, kiosk, fountain), as ``(x, y, half size along x, half size along y, turn)`` and ``(x, y, radius)``: ``tests/test_eval_objects.py``
# reads ``town.py`` and checks the three it names as constants, and that no figure's path goes through any of them.
_TRUCK, _CAR = (11.0, 5.4), (27.0, -5.6)
RECTS = [
    (_TRUCK[0], _TRUCK[1], 2.3, 1.1, 0.0), (_TRUCK[0] + 3.2, _TRUCK[1], 0.9, 1.05, 0.0), (_TRUCK[0] + 4.5, _TRUCK[1], 0.5, 1.0, 0.0),
    (_TRUCK[0] + 5.05, _TRUCK[1], 0.075, 1.05, 0.0), (_CAR[0], _CAR[1], 2.1, 0.9, 0.0), (22.0, 8.8, 1.3, 1.3, 0.0),
    (3.0, -3.4, 0.9, 0.25, 0.0), (15.5, -3.3, 0.9, 0.25, 0.0), (24.5, 3.6, 0.9, 0.25, 0.5), (33.0, -2.5, 0.9, 0.25, 1.2),
    (0.5, 8.5, 0.8, 0.35, 0.0), (14.0, 10.5, 0.8, 0.35, 0.0), (40.0, -3.0, 0.8, 0.35, 0.0),
]  # fmt: skip
CIRCLES = [
    *[(x, -6.6, 0.07) for x in (-2.0, 10.0, 22.0, 34.0)], (6.2, -3.3, 0.28), (18.3, -3.2, 0.28), (25.5, 6.6, 0.28), (33.0, 2.2, 1.7),
    (17.5, 9.5, 0.1),
]  # fmt: skip
TREE_TRUNKS = [
    (5, 9.5),
    (-3, 6.5),
    (29, 9.5),
    (36, 5.5),
    (8, -7.6),
    (19, -7.8),
    (38, -7.4),
]  # town.py's TREES, a trunk's radius 0.2 m
TRUNK_M = 0.2
BODY_M = 0.3  # a person's room: half the width of the shoulders and then some (shoulders 0.44 m on a 1.7 m adult)


def clearance(point: np.ndarray, cars: bool = True) -> float:
    """How far ``point`` (x, y) is from the nearest thing of the square (and the parked ``CARS``), metres: 0 inside one."""
    best = math.inf
    rects = [
        *RECTS,
        *[(*c.centre, c.length / 2, c.width / 2, math.atan2(c.heading[1], c.heading[0])) for c in CARS if cars],
    ]
    for cx, cy, hx, hy, turn in rects:
        d = np.asarray(point, float) - (cx, cy)
        c, s = math.cos(-turn), math.sin(-turn)
        q = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        best = min(best, float(np.hypot(*np.maximum(np.abs(q) - (hx, hy), 0.0))))
    for x, y, r in [*CIRCLES, *[(x, y, TRUNK_M) for x, y in TREE_TRUNKS]]:
        best = min(best, max(0.0, float(np.hypot(point[0] - x, point[1] - y)) - r))
    return best


def truth(t: float) -> list[dict[str, object]]:
    """Everything the scorer knows at time ``t``: each walker's and each car's ``at``."""
    return [f.at(t) for f in [*WALKERS, *CARS]]


def snapshot(t: float) -> dict[str, object]:
    """The answer key at time ``t`` as ``town.py`` writes it (``walkers.json``): the phone's camera (``eye``, ``forward``, metres,
    +z up), its holder (``foot`` on the ground under the phone, ``heading``, ``speed``, ``eye_m``: how high the phone is) and every
    figure's ``at``."""
    eye, forward = phone(t)
    p, h = walk(t)
    return {
        "t": t, "phone": {"eye": [float(x) for x in eye], "forward": [float(x) for x in forward]},
        "holder": {"foot": [float(p[0]), float(p[1]), 0.0], "heading": [float(h[0]), float(h[1]), 0.0], "speed": SPEED,
                   "eye_m": float(eye[2])},
        "things": truth(t),
    }  # fmt: skip


# ---- the body of a walker: boxes, for the renderers --------------------------------------------------------------------------

Box = tuple[
    np.ndarray, np.ndarray, tuple[int, int, int]
]  # centre (x, y, z), size along the heading, to its left and up, colour
SKIN, SHOES = (205, 160, 130), (25, 25, 25)
LEG_SWING = (
    0.17  # how far a leg's foot goes forward and back of the hip, as a share of the walker's height (a stride of 1.4 m
)
# for a 1.7 m walker is a swing of 0.29 m: 0.17 of the height)
ARM_SWING = 0.12  # the same for a hand


@cache
def distances(walker: Walker, until: float) -> np.ndarray:
    """The length of the path ``walker`` has walked at every ``DIFF_S`` from 0 to ``until``."""
    pts = np.array([walker.path(float(s))[0] for s in np.arange(0.0, until + DIFF_S, DIFF_S)])
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def travelled(walker: Walker, t: float) -> float:
    """The length of the path the walker has walked by time ``t`` (from 0), as the path's samples every ``DIFF_S`` add up (read
    from a table of the first ``SECONDS`` + 1 s, a walk longer than that is cut)."""
    table = distances(walker, SECONDS + 1.0)
    return float(np.interp(max(t, 0.0) / DIFF_S, np.arange(len(table)), table))


def gait(speed: float, distance: float) -> float:
    """The phase of the walker's step, -1 to 1: a stride's cycle of ``STRIDE_M`` of the distance walked, as large as the speed
    is of a walk's (a standing person's is 0)."""
    return min(1.0, speed / SPEED) * math.sin(2 * math.pi * distance / STRIDE_M)


def parts(walker: Walker, t: float) -> list[Box]:
    """The boxes a walker is made of at time ``t``, as ``(centre, size, colour)``: the size is along the heading, to its left and
    up, in metres, and the box turns with the heading. Two legs and two feet that swing, two arms, a torso, a head."""
    state = walker.at(t)
    height, b = walker.height, BODY
    foot, h = np.array(state["foot"]), np.array(state["heading"])
    left = np.array([-h[1], h[0], 0.0])
    swing = gait(float(state["speed"]), travelled(walker, t))

    def at(forward: float, side: float, z: float) -> np.ndarray:
        return foot + h * forward + left * side + np.array([0.0, 0.0, z])

    out: list[Box] = []
    for sign in (-1, 1):  # the right leg and left arm go forward as the left leg and right arm go back
        hip = sign * b.hip_width * height / 2
        reach = sign * swing * LEG_SWING * height
        legs = (b.hip_height - b.ankle_height) * height
        out.append(
            (
                at(reach, hip, b.ankle_height * height + legs / 2),
                np.array([b.leg_width * height, b.leg_width * height, legs]),
                walker.trousers,
            )
        )
        out.append((at(reach + 0.2 * b.foot_length * height, hip, b.ankle_height * height / 2),
                    np.array([b.foot_length, b.foot_width, b.ankle_height]) * height, SHOES))  # fmt: skip
        arm = 0.33 * height
        out.append((at(-sign * swing * ARM_SWING * height, sign * (b.shoulder_width + b.arm_width) * height / 2, b.shoulder_height * height - arm / 2),
                    np.array([b.arm_width * height, b.arm_width * height, arm]), walker.shirt))  # fmt: skip
    chin = 1 - b.head_height
    out.append((at(0.0, 0.0, (b.hip_height + chin) / 2 * height),
                np.array([b.chest_depth, b.shoulder_width, chin - b.hip_height]) * height, walker.shirt))  # fmt: skip
    out.append((at(0.0, 0.0, (1 - b.head_height / 2) * height),
                np.array([b.head_width, b.head_width, b.head_height]) * height, SKIN))  # fmt: skip
    return out
