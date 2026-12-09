"""Tracks of things standing on the ground, from one frame's places to the next's (``objects``).

Each frame gives the places of the things it shows, as points on the ground plane with an error ellipse. A track is one thing
followed through the frames. Per frame:

1. every live track is **predicted** to the frame by a constant-velocity filter (a Kalman filter on the plane: position and
   velocity, acceleration as white noise);
2. tracks and places are **matched**, one to one, by the assignment that costs least (``assign``): the cost of a pair is the
   squared Mahalanobis distance of the place from the prediction (the filter's own error and the place's added), plus
   ``OVERLAP_WEIGHT`` times what the place's mask lacks of lying where the track says it should be (the caller's ``overlap``),
   plus what the difference in how the two look adds (the caller's ``like``); a pair whose distance is past ``CHI2_GATE`` is not
   a pair, and neither is one of two different groups (a person and a car). Leaving a track or a place unmatched costs
   ``UNMATCHED_COST``, so a pair that costs more than leaving both is not taken;
3. a matched track is **updated**; one that was not matched goes on as its prediction (an unseen frame) and ends when it has
   been unseen for more than ``TRACK_KEEP_S``; a place that was not matched starts a track only if the caller says it may
   (``Place.start``: a place whose mask is cut, or whose range is poorly known, may continue a track but not begin one).

At the end each track is smoothed backward through its frames (Rauch-Tung-Striebel), so that its place and velocity at a frame
use the frames after it as well (a walker's heading at the first frame they are seen at is known from where they went), cut at
its first and last sighting, and dropped when it was seen in fewer than ``TRACK_MIN_SEEN`` frames. The smoothed covariance gives each
sample's velocity error (``Followed.vel_sd``, the larger axis), which the caller uses to say where a speed is not known.

Numpy only. The assignment is the shortest-augmenting-path form of the Hungarian method (Kuhn 1955, Munkres 1957; the
potentials of Jonker and Volgenant 1987), written out here because SciPy is not a dependency of the core.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# A thing that is not found for this long (seconds) is a thing that has gone: a person hidden behind another for the second or
# two a crossing takes (a walker at 1.4 m/s passes a person's 0.45 m in a third of a second, and the one they cross is hidden
# for as long as they are in front), or the model missing a frame or two. Chosen on the town simulation (``eval/videoscan``);
# not measured on real video. At 2 frames a second (``track.LIVE_FPS_CPU``) it is 4 frames, at 10 it is 20.
TRACK_KEEP_S = 2.0
# A track seen in fewer frames than this is dropped: a single frame's false detection (a bag taken for a person) is not a thing.
# Three, so that one frame of noise cannot make a track and a thing seen at 2 frames a second is kept after 1.5 s.
TRACK_MIN_SEEN = 3
# A place is a candidate for a track when its squared Mahalanobis distance from the track's prediction is at most this: the 99.9th
# percentile of a chi-square with 2 degrees of freedom (the distribution of that distance for a place that is the track's,
# if the errors are Gaussian), 13.82 (any chi-square table).
CHI2_GATE = 13.82
# What the lack of overlap with the track's projected box adds to a pair's cost, at most: 4, the squared distance of a place
# two standard deviations from the prediction. Chosen: it settles which of two places near one prediction is the track's, and it
# cannot hold a pair that the gate refuses.
OVERLAP_WEIGHT = 4.0
# The standard deviation of a new track's speed (m/s), the same on each axis: a walker's, about 1.4 m/s (typical walking speed,
# as ``movers.MOVER_GAP_S`` takes it), is within one deviation of rest at 1.5.
INIT_SPEED_SD = 1.5
BIG = 1e9  # a pair that is not one (``assign`` wants numbers)
# What leaving a track or a place unmatched costs in the assignment: the gate. A pair whose whole cost (position, overlap and
# appearance) is more than two of these is a worse explanation than "the track was not seen and the place is another thing"; and
# without it the assignment takes the most pairs there are, so that when one track's own place is just past the gate, two bad pairs
# (each track the other's place) are preferred to one good pair and one gated-out. Found on a simulated crowd where two walkers
# a stride apart swapped ids in one frame on one machine and not on another.
UNMATCHED_COST = CHI2_GATE

Overlap = Callable[["Track", np.ndarray, "Place"], float]  # a track, where it is predicted, a place -> 0 to 1
Like = Callable[
    ["Track", "Place"], float
]  # a track and a place -> what the difference in how they look adds to a pair's cost (>= 0)


@dataclass
class Place:
    """One thing as one frame shows it, on the ground plane."""

    group: str  # things of different groups are not matched
    pos: np.ndarray  # (2,) metres in the plane's own axes
    cov: np.ndarray  # (2, 2) the error of ``pos``
    accel_sd: float  # m/s^2, how much its velocity may change (a standard deviation, per second)
    payload: Any = None  # what the caller keeps with it; the tracker does not look
    start: bool = True  # whether a track may be born from this place: a place that is not well known may continue one, never start one


@dataclass
class Step:
    """A track at one frame: the filter before and after the frame's place, and the place (None: unseen)."""

    n: int
    dt: float  # seconds since the track's step before (0 for its first)
    prior: tuple[np.ndarray, np.ndarray]  # (4,), (4, 4): predicted from the step before
    post: tuple[np.ndarray, np.ndarray]  # after the place was heard
    place: Place | None


@dataclass
class Track:
    group: str
    accel_sd: float
    steps: list[Step] = field(default_factory=list)
    seen: int = 0

    @property
    def last_n(self) -> int:
        """The frame this track was last seen in."""
        return next(s.n for s in reversed(self.steps) if s.place is not None)


@dataclass
class Followed:
    """A finished track: from its first sighting to its last, smoothed."""

    frames: np.ndarray  # (k,) frame numbers
    state: np.ndarray  # (k, 4) x, y, vx, vy in the plane's axes
    seen: np.ndarray  # (k,) bool: a place was heard at this frame
    places: list[Place | None]  # (k,)
    vel_sd: np.ndarray | None = (
        None  # (k,) the standard deviation of the velocity, m/s (the larger axis), once smoothed
    )


def transition(dt: float) -> np.ndarray:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def noise(dt: float, sd: float) -> np.ndarray:
    """The covariance of what acceleration of standard deviation ``sd`` (m/s^2, white) does to a position and velocity in ``dt``
    seconds (the discrete white-noise acceleration model: Bar-Shalom, Li and Kirubarajan, *Estimation with Applications to
    Tracking and Navigation*, 2001, 6.2.3), on each of two axes."""
    q = np.zeros((4, 4))
    for a in (0, 1):
        q[a, a], q[a, a + 2], q[a + 2, a], q[a + 2, a + 2] = dt**4 / 4, dt**3 / 2, dt**3 / 2, dt**2
    return sd**2 * q


def predict(x: np.ndarray, P: np.ndarray, dt: float, sd: float) -> tuple[np.ndarray, np.ndarray]:
    F = transition(dt)
    return F @ x, F @ P @ F.T + noise(dt, sd)


def update(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The filter after hearing the place ``z`` (2,) of error ``R`` (2, 2)."""
    S = P[:2, :2] + R
    gain = P[:, :2] @ np.linalg.inv(S)
    return x + gain @ (z - x[:2]), P - gain @ P[:2, :]


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """The pairs (row, column) that match each row to a different column (or each column to a different row, whichever are
    fewer) at the least total cost, for a cost matrix (n, m) of finite numbers."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    if n > m:
        return [(i, j) for j, i in assign(cost.T)]
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    owner, way = (
        np.zeros(m + 1, np.int64),
        np.zeros(m + 1, np.int64),
    )  # the row that holds a column (1-based; 0 is none)
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        low, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            r = owner[j0]
            reduced = cost[r - 1] - u[r] - v[1:]
            free = ~used[1:]
            better = free & (reduced < low[1:])
            low[1:][better], way[1:][better] = reduced[better], j0
            masked = np.where(free, low[1:], np.inf)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            u[owner[used]] += delta
            v[used] -= delta
            low[1:][free] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            owner[j0] = owner[way[j0]]
            j0 = int(way[j0])
    return [(int(owner[j]) - 1, j - 1) for j in range(1, m + 1) if owner[j]]


class Tracker:
    """The tracks of a run of frames, ``fps`` of them a second: ``step`` each frame in turn with its places, then ``finish``."""

    def __init__(self, fps: float, overlap: Overlap | None = None, like: Like | None = None) -> None:
        self.fps, self.overlap, self.like = fps, overlap, like
        self.live: list[Track] = []
        self.ended: list[Track] = []

    def pairs(self, n: int, priors: list[tuple[np.ndarray, np.ndarray]], places: list[Place]) -> list[tuple[int, int]]:
        """The (track, place) pairs of this frame: the cheapest one-to-one assignment among those that pass the gate."""
        cost = np.full((len(self.live), len(places)), BIG)
        for i, (track, (x, P)) in enumerate(zip(self.live, priors, strict=True)):
            for j, place in enumerate(places):
                if place.group != track.group:
                    continue
                r = place.pos - x[:2]
                m2 = float(r @ np.linalg.solve(P[:2, :2] + place.cov, r))
                if m2 <= CHI2_GATE:
                    lack = 0.0 if self.overlap is None else 1.0 - self.overlap(track, x[:2], place)
                    cost[i, j] = m2 + OVERLAP_WEIGHT * lack + (0.0 if self.like is None else self.like(track, place))
        n, m = cost.shape
        if not n or not m:
            return []
        # the matrix with a way out for every track and every place: the cheapest total of pairs and of things left unmatched
        wide = np.full((n + m, m + n), BIG)
        wide[:n, :m] = cost
        wide[np.arange(n), m + np.arange(n)] = UNMATCHED_COST
        wide[n + np.arange(m), np.arange(m)] = UNMATCHED_COST
        wide[n:, m:] = 0.0
        return [(i, j) for i, j in assign(wide) if i < n and j < m and cost[i, j] < BIG]

    def step(self, n: int, places: list[Place]) -> None:
        """Frame ``n`` (they come in order, none skipped) shows ``places``."""
        keep = TRACK_KEEP_S * self.fps
        self.ended += [t for t in self.live if n - t.last_n > keep]
        self.live = [t for t in self.live if n - t.last_n <= keep]
        priors = []
        for t in self.live:
            last = t.steps[-1]
            priors.append(predict(*last.post, (n - last.n) / self.fps, t.accel_sd))
        matched = dict(self.pairs(n, priors, places))
        taken = set(matched.values())
        for i, t in enumerate(self.live):
            dt = (n - t.steps[-1].n) / self.fps
            x, P = priors[i]
            place = places[matched[i]] if i in matched else None
            post = update(x, P, place.pos, place.cov) if place is not None else (x, P)
            t.steps.append(Step(n, dt, (x, P), post, place))
            t.seen += place is not None
        for j, place in enumerate(places):
            if j not in taken and place.start:
                x = np.array([*place.pos, 0.0, 0.0])
                P = np.zeros((4, 4))
                P[:2, :2], P[2, 2], P[3, 3] = place.cov, INIT_SPEED_SD**2, INIT_SPEED_SD**2
                self.live.append(Track(place.group, place.accel_sd, [Step(n, 0.0, (x, P), (x, P), place)], 1))

    def finish(self) -> list[Followed]:
        """Every track with at least ``TRACK_MIN_SEEN`` sightings, smoothed and cut to its sightings, by first sighting."""
        done = [smooth(t) for t in self.ended + self.live if t.seen >= TRACK_MIN_SEEN]
        return sorted(done, key=lambda f: int(f.frames[0]))


def smooth(track: Track) -> Followed:
    """``track`` from its first sighting to its last, each step's state heard by the steps after it (Rauch-Tung-Striebel)."""
    last = next(k for k in range(len(track.steps) - 1, -1, -1) if track.steps[k].place is not None)
    steps = track.steps[: last + 1]
    x = [s.post[0] for s in steps]
    P = [s.post[1] for s in steps]
    for k in range(len(steps) - 2, -1, -1):
        F = transition(steps[k + 1].dt)
        gain = P[k] @ F.T @ np.linalg.inv(steps[k + 1].prior[1])
        x[k] = x[k] + gain @ (x[k + 1] - steps[k + 1].prior[0])
        P[k] = P[k] + gain @ (P[k + 1] - steps[k + 1].prior[1]) @ gain.T
    return Followed(
        np.array([s.n for s in steps]), np.stack(x), np.array([s.place is not None for s in steps]),
        [s.place for s in steps], np.array([float(np.sqrt(np.linalg.eigvalsh(p[2:, 2:])[-1])) for p in P]),
    )  # fmt: skip
