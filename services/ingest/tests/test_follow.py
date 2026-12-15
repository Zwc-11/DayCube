"""``videoscan.follow``: the tracks of things standing on a plane, from places that are given (no pictures, no models)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from ingest.videoscan import follow
from ingest.videoscan.follow import Place, Tracker

FPS = 10.0
SD = 0.1  # metres: the error the made-up places are given and carry
COV = SD**2 * np.eye(2)
WALK_MPS = 1.3  # a walking pace (``movers.MOVER_GAP_S``'s 1.4, a little slower)


def place(x: float, y: float, group: str = "person", sd: float = SD) -> Place:
    return Place(group, np.array([x, y]), sd**2 * np.eye(2), 1.0)


def run(frames: list[list[Place]], fps: float = FPS) -> list[follow.Followed]:
    tracker = Tracker(fps)
    for n, places in enumerate(frames):
        tracker.step(n, places)
    return tracker.finish()


def walker(start: tuple[float, float], velocity: tuple[float, float], seconds: float, rng: np.random.Generator) -> list:
    """A walker's noisy places, one a frame."""
    t = np.arange(round(seconds * FPS)) / FPS
    xy = np.array(start) + np.outer(t, velocity)
    return [(xy[k], xy[k] + rng.normal(0, SD, 2)) for k in range(len(t))]


def test_the_assignment_is_the_cheapest_whatever_the_shape() -> None:
    rng = np.random.default_rng(11)
    for _ in range(200):
        n, m = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        cost = rng.random((n, m)) * 10
        found = follow.assign(cost)
        k = min(n, m)
        best = min(
            sum(cost[r, c] for r, c in zip(rows, cols, strict=True))
            for rows in itertools.combinations(range(n), k)
            for cols in itertools.permutations(range(m), k)
        )
        assert len(found) == k and len({r for r, _ in found}) == k and len({c for _, c in found}) == k
        assert sum(cost[r, c] for r, c in found) == pytest.approx(best)
    assert follow.assign(np.zeros((0, 3))) == [] and follow.assign(np.zeros((3, 0))) == []


def test_a_walker_is_one_track_whose_place_and_velocity_are_theirs() -> None:
    rng = np.random.default_rng(1)
    truth = walker((0.0, 0.0), (WALK_MPS, 0.0), 5.0, rng)
    (one,) = run([[place(*noisy)] for _, noisy in truth])
    assert len(one.frames) == len(truth) and one.seen.all()
    error = np.linalg.norm(one.state[:, :2] - np.array([t for t, _ in truth]), axis=1)
    assert error.max() < 3 * SD  # smoothed: better than a place's own error
    assert one.state[0, 2] == pytest.approx(
        WALK_MPS, abs=0.2
    )  # the first frame's velocity is known from the ones after it
    assert one.state[-1, 2:] == pytest.approx([WALK_MPS, 0.0], abs=0.2)


def test_an_id_is_kept_through_a_miss_of_three_frames() -> None:
    rng = np.random.default_rng(2)
    truth = walker((0.0, 0.0), (WALK_MPS, 0.0), 4.0, rng)
    missing = {20, 21, 22}
    (one,) = run([[] if k in missing else [place(*noisy)] for k, (_, noisy) in enumerate(truth)])
    assert len(one.frames) == len(truth)  # from the first frame to the last, the gap in it
    assert [int(n) for n in one.frames[~one.seen]] == sorted(missing)  # its places there are the filter's
    assert all(p is None for p, s in zip(one.places, one.seen, strict=True) if not s)
    error = np.linalg.norm(one.state[:, :2] - np.array([t for t, _ in truth]), axis=1)
    assert error[list(missing)].max() < 0.2  # a walker at a steady pace is where the filter says


def test_a_thing_that_is_gone_longer_than_the_keep_time_comes_back_as_another() -> None:
    rng = np.random.default_rng(3)
    truth = walker((0.0, 0.0), (0.0, 0.0), 8.0, rng)  # stands
    gone = range(20, 20 + round((follow.TRACK_KEEP_S + 0.5) * FPS))
    both = run([[] if k in gone else [place(*noisy)] for k, (_, noisy) in enumerate(truth)])
    assert len(both) == 2
    short = run(
        [
            [] if k in range(20, 20 + round((follow.TRACK_KEEP_S - 0.5) * FPS)) else [place(*n)]
            for k, (_, n) in enumerate(truth)
        ]
    )
    assert len(short) == 1  # a little under the keep time is the same one


def test_two_walkers_who_cross_keep_their_ids() -> None:
    rng = np.random.default_rng(4)
    # one along x, one along y, through the same point at the same moment (0.6 m apart at their closest, as the town's)
    a = walker((-3.0, 0.3), (WALK_MPS, 0.0), 5.0, rng)
    b = walker((0.0, -3.0), (0.0, WALK_MPS), 5.0, rng)
    tracks = run([[place(*a[k][1]), place(*b[k][1])] for k in range(len(a))])
    assert len(tracks) == 2
    for track in tracks:
        mine = np.array([t for t, _ in (a if track.state[0, 0] < -1 else b)])
        assert (
            np.linalg.norm(track.state[:, :2] - mine, axis=1).max() < 3 * SD
        )  # each follows its own walker, not the other


def test_two_walkers_who_pass_in_opposite_directions_60_cm_apart_keep_their_ids() -> None:
    rng = np.random.default_rng(5)
    a = walker((-4.0, 0.0), (WALK_MPS, 0.0), 6.0, rng)
    b = walker((4.0, 0.6), (-WALK_MPS, 0.0), 6.0, rng)
    tracks = run([[place(*a[k][1]), place(*b[k][1])] for k in range(len(a))])
    assert len(tracks) == 2
    for track in tracks:
        mine = np.array([t for t, _ in (a if track.state[0, 0] < 0 else b)])
        assert np.linalg.norm(track.state[:, :2] - mine, axis=1).max() < 3 * SD


def test_a_track_seen_in_fewer_than_the_least_frames_is_dropped() -> None:
    frames = [[place(0.0, 0.0)] for _ in range(follow.TRACK_MIN_SEEN - 1)] + [[] for _ in range(5)]
    assert run(frames) == []
    assert len(run([[place(0.0, 0.0)] for _ in range(follow.TRACK_MIN_SEEN)])) == 1


def test_a_car_is_not_a_person_who_stood_there() -> None:
    frames = [[place(0.0, 0.0)] for _ in range(10)] + [[place(0.0, 0.0, "vehicle")] for _ in range(10)]
    tracks = run(frames)
    assert len(tracks) == 2 and sorted(t.places[0].group for t in tracks) == ["person", "vehicle"]  # type: ignore[union-attr]


def test_a_far_place_is_a_new_thing_not_a_jump() -> None:
    frames = [[place(0.0, 0.0)] for _ in range(10)] + [[place(6.0, 0.0)] for _ in range(10)]
    assert len(run(frames)) == 2  # 6 m in a tenth of a second is no walker's step


def test_the_overlap_settles_which_of_two_near_places_a_track_takes() -> None:
    tracker = Tracker(FPS, overlap=lambda _t, _p, found: 1.0 if found.payload == "in the box" else 0.0)
    for n in range(5):
        tracker.step(n, [place(0.0, 0.0)])
    nearer, in_the_box = place(0.0, 0.0), place(0.1, 0.0)  # the first is where the track is; the second lies in its box
    nearer.payload, in_the_box.payload = "nearer", "in the box"
    tracker.step(5, [nearer, in_the_box])
    taken = [t.steps[-1].place for t in tracker.live if t.steps[-1].place is not None and t.steps[-1].n == 5]
    assert (
        in_the_box in taken and len(tracker.live) == 2
    )  # the track takes the one in its box; the other starts a track
    assert [t for t in tracker.live if t.steps[-1].place is in_the_box][
        0
    ].seen == 6  # the old track: five frames and this


def test_the_noise_of_a_longer_wait_is_larger() -> None:
    assert np.trace(follow.noise(1.0, 1.0)) > np.trace(follow.noise(0.1, 1.0)) > 0
    x, P = follow.predict(np.array([0.0, 0.0, 1.0, 0.0]), np.eye(4), 2.0, 1.0)
    assert x.tolist() == [2.0, 0.0, 1.0, 0.0] and np.trace(P) > 4


def test_a_place_that_may_not_start_a_track_continues_one_and_starts_none() -> None:
    cut = Place("person", np.array([0.0, 0.0]), np.eye(2) * 0.01, 0.35, None, start=False)
    assert run([[cut], [cut], [cut]]) == []  # never born
    good = Place("person", np.array([0.0, 0.0]), np.eye(2) * 0.01, 0.35, None)
    moved = Place("person", np.array([0.1, 0.0]), np.eye(2) * 0.01, 0.35, None, start=False)
    (track_,) = run([[good], [moved], [moved], [moved]])
    assert track_.seen.sum() == 4  # it continues the track that was started


def test_the_smoothed_velocity_has_its_own_standard_deviation_that_shrinks_with_sightings() -> None:
    rng = np.random.default_rng(1)
    short = run([[Place("person", p, np.eye(2) * SD**2, 0.35)] for _, p in walker((0, 0), (1, 0), 0.3, rng)])
    long = run([[Place("person", p, np.eye(2) * SD**2, 0.35)] for _, p in walker((0, 0), (1, 0), 2.0, rng)])
    assert short and long and short[0].vel_sd[len(short[0].vel_sd) // 2] > long[0].vel_sd[len(long[0].vel_sd) // 2]


def test_a_track_whose_own_place_is_just_past_the_gate_is_left_unmatched_and_not_given_the_other_ones() -> None:
    """Two walkers 0.4 m apart, told apart by how they look. In one frame the second's place is a little past its gate (the
    gate is a hard edge, and a place a hair on either side of it is the same thing). Matching the most pairs there are takes
    each track the other's place (a swap); a pair that costs more than leaving both unmatched must not be taken."""
    apart = 0.4

    def look(track: follow.Track, found: Place) -> float:
        return 0.0 if track.steps[-1].place.payload == found.payload else follow.CHI2_GATE  # type: ignore[union-attr]

    def pair(second_at: float) -> list[Place]:
        return [
            Place("person", np.array([0.0, 0.0]), COV, 1.0, "a"),
            Place("person", np.array([second_at, 0.0]), COV, 1.0, "b"),
        ]

    for shift in (0.5, 0.55, 0.6):  # how far inwards of its prediction the second's own place lands
        tracker = Tracker(FPS, like=look)
        for n in range(30):
            tracker.step(n, pair(apart))
        a, b = tracker.live
        tracker.step(30, pair(apart - shift))
        assert a.steps[-1].place is not None and a.steps[-1].place.payload == "a", shift
        assert b.steps[-1].place is None, shift
