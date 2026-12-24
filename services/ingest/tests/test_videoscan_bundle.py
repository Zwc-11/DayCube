"""``videoscan.bundle``: the cameras and depth of a scan's keyframes put right, in a hall whose truth is known
(``moving_room``), with a stand-in for the keypoint and matching models that knows which places it sees (no model, no
network), and the request that asks for it in the poses child (``items.poses``)."""

from __future__ import annotations

import json
import shutil
import sys
import types
from collections.abc import Callable
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
from conftest import DAY
from ingest.config import PROJECT_ROOT
from ingest.items import poses
from ingest.splat import dataset
from ingest.vault import Vault
from ingest.videoscan import bundle, capture, join, original, run, track, trackjob

SHOWN = list(range(0, 80, 5))  # the walk's frames that are keyframes here
TURN_SD, PLACE_SD = (
    0.8,
    0.03,
)  # degrees and metres: how far each window of the pose model is laid wrong on the one before
MAP_SD = 0.08  # and the scale of each view's depth
NOISE_PX = 0.2  # how far a keypoint is from the place it shows
PLACES, ON_WALKER = 2500, 250


def turned(axis: int, degrees: float) -> np.ndarray:
    a, (i, j) = np.radians(degrees), [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    return R


def picture_of(k: int) -> np.ndarray:
    """A picture that says which frame of the walk it is and nothing else (``hall.read_number``)."""
    w, h = hall.SIZE
    return hall.number(np.full((h, w, 3), 90, np.uint8), k)


class Places:
    """The matching models as they would answer if they knew the hall: ``PLACES`` places on its floor, walls and box, and
    ``ON_WALKER`` on the walker (who carries theirs along), each a keypoint where the camera sees it."""

    names = ("stand-in keypoints", "stand-in matches")

    def __init__(self, seed: int = 3, wrong: float = 0.05) -> None:
        self.rng, self.wrong, self.kept = np.random.default_rng(seed), wrong, []
        rng, n = self.rng, PLACES // 5
        across, along, up = (
            rng.uniform(hall.LEFT, hall.RIGHT, n),
            rng.uniform(hall.END, 0, (3, n)),
            rng.uniform(0, 5, (3, n)),
        )
        box = hall.STILL_BOX[0] + rng.random((n, 3)) * (hall.STILL_BOX[1] - hall.STILL_BOX[0])
        box[:, 2] = hall.STILL_BOX[1, 2]  # its near side
        self.still = np.concatenate([
            np.column_stack([across, np.zeros(n), along[0]]), np.column_stack([np.full(n, hall.LEFT), up[0], along[1]]),
            np.column_stack([np.full(n, hall.RIGHT), up[1], along[2]]), np.column_stack([across, up[2], np.full(n, hall.END)]),
            box])  # fmt: skip
        self.walker = rng.random((ON_WALKER, 3)) * hall.WALKER_SIZE

    def detect(self, picture: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        k = int(hall.read_number(picture[None])[0])
        (h, w), c2w, t = picture.shape[:2], hall.camera(k / hall.FPS), k / hall.FPS
        places, names = self.still, np.arange(len(self.still))
        if (box := hall.walker_at(t)) is not None:
            places = np.concatenate([places, box[0] + self.walker])
            names = np.arange(len(places))
        cam = (places - c2w[:3, 3]) @ c2w[:3, :3]
        xy = cam[:, :2] / np.maximum(cam[:, 2:], 1e-9) * hall.FOCAL * w / hall.SIZE[0] + [w / 2, h / 2]
        inside = (cam[:, 2] > 0.3) & (xy > 1).all(1) & (xy < [w - 1, h - 1]).all(1)
        xy, names, z = xy[inside], names[inside], cam[inside, 2]
        near = hall.cast(c2w, w, h, t)[0][xy[:, 1].astype(int), xy[:, 0].astype(int)]
        seen = z < near * 1.03 + hall.WALKER_SIZE[2]
        xy, names = xy[seen] + self.rng.normal(0, NOISE_PX, (seen.sum(), 2)), names[seen]
        self.kept.append(keep)
        if keep is not None:
            ok = keep[xy[:, 1].astype(int).clip(0, h - 1), xy[:, 0].astype(int).clip(0, w - 1)]
            xy, names = xy[ok], names[ok]
        return xy, names

    def match(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        _, i, j = np.intersect1d(a, b, return_indices=True)
        bad = self.rng.random(len(j)) < self.wrong  # some are the wrong place
        j[bad] = self.rng.permutation(j[bad])
        return np.column_stack([i, j])


def drifted(seed: int = 1, turn_sd: float = TURN_SD) -> tuple[dict, np.ndarray]:
    """The keyframes as ``join.join`` leaves them: the cameras of each window of 4 laid a little wrong on those before, the
    depth of each view at a scale of its own, and a focal length 3% long. And the true cameras."""
    rng, true = np.random.default_rng(seed), np.stack([hall.camera(k / hall.FPS) for k in SHOWN])
    (w, h), wrong, c2w, depth = hall.SIZE, np.eye(4), [], []
    for n, k in enumerate(SHOWN):
        if n and n % 4 == 0:
            slip = np.eye(4)
            slip[:3, :3] = (
                turned(0, rng.normal(0, turn_sd))
                @ turned(1, rng.normal(0, turn_sd))
                @ turned(2, rng.normal(0, turn_sd))
            )
            slip[:3, 3] = rng.normal(0, PLACE_SD, 3)
            wrong = wrong @ true[n] @ slip @ np.linalg.inv(true[n])
        c2w.append(wrong @ true[n])
        z = hall.cast(true[n], w // hall.MAP_SCALE, h // hall.MAP_SCALE, k / hall.FPS)[0]
        depth.append(z * np.exp(rng.normal(0, MAP_SD)))
    f = hall.FOCAL / hall.MAP_SCALE * 1.03
    K = np.array([[f, 0, w / hall.MAP_SCALE / 2], [0, f, h / hall.MAP_SCALE / 2], [0, 0, 1.0]])
    return {"c2w": np.stack(c2w), "K": np.tile(K, (len(SHOWN), 1, 1)), "depth": np.stack(depth).astype(np.float32),
            "conf": np.ones((len(SHOWN), *depth[0].shape), np.float32)}, true  # fmt: skip


def errors(c2w: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """The largest turn (degrees) and distance (m) between two walks laid on each other by their first camera and their length."""
    a, b = (np.linalg.inv(c[0]) @ c for c in (c2w, true))
    s = np.linalg.norm(b[:, :3, 3], axis=1).sum() / np.linalg.norm(a[:, :3, 3], axis=1).sum()
    cosine = (np.einsum("nij,nij->n", a[:, :3, :3], b[:, :3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max()), float(
        np.linalg.norm(s * a[:, :3, 3] - b[:, :3, 3], axis=1).max()
    )


def ratios(answer: dict, size: tuple[int, int]) -> np.ndarray:
    """What each view's depth map of ``size`` (h, w) is multiplied by."""
    return np.stack([bundle.spread(field, size) for field in answer["scale"]])


PICTURES = np.stack([picture_of(k) for k in SHOWN])


@pytest.fixture(scope="module")
def refined() -> tuple[dict, np.ndarray, dict]:
    scene, true = drifted()
    return scene, true, bundle.refine(PICTURES, scene, None, Places())


def test_the_cameras_and_the_lens_come_right(refined: tuple[dict, np.ndarray, dict]) -> None:
    scene, true, answer = refined
    before, after = errors(scene["c2w"], true), errors(answer["c2w"], true)
    record = answer["record"]
    assert record["status"] == "refined", record
    assert before[0] > 1 and before[1] > 0.05  # the start is wrong by what the pose model's is wrong by
    assert after[0] < 0.1 and after[1] < 0.02
    f = hall.FOCAL / hall.MAP_SCALE
    assert np.allclose(answer["K"][:, 0, 0], f, rtol=0.005) and np.allclose(answer["K"][:, 1, 1], f, rtol=0.005)
    assert np.allclose(answer["K"][:, :2, 2], np.array(hall.SIZE) / hall.MAP_SCALE / 2)
    assert record["reprojection_px"][1] < 2 * NOISE_PX < record["reprojection_px"][0]
    assert record["kept_back_px"][1] < 2 * NOISE_PX < record["kept_back_px"][0]  # by matches that had no part in it
    assert record["tied"] == record["keyframes"] == len(SHOWN) and record["loose"] == []
    assert record["models"] == [*Places.names, "pycolmap"]
    json.dumps(record)


def test_each_views_depth_comes_to_one_scale_and_the_scene_keeps_its_frame_and_unit(
    refined: tuple[dict, np.ndarray, dict],
) -> None:
    scene, true, answer = refined
    w, h = (s // hall.MAP_SCALE for s in hall.SIZE)
    truth = np.stack([hall.cast(c, w, h, k / hall.FPS)[0] for c, k in zip(true, SHOWN, strict=True)])
    given = np.median(scene["depth"] / truth, axis=(1, 2))
    after = np.median(scene["depth"] * ratios(answer, (h, w)) / truth, axis=(1, 2))
    assert given.std() / given.mean() > 0.05 and after.std() / after.mean() < 0.01
    assert np.allclose(answer["c2w"][0], scene["c2w"][0])  # the first camera is where it was
    assert abs(np.median(np.log(answer["scale"]))) < 0.05  # and what was a metre still is, by the middle view
    # The cameras are at the depth's scale: their walk is as long, against the truth, as the depth is deep.
    walked = [np.linalg.norm(np.diff(c[:, :3, 3], axis=0), axis=1).sum() for c in (answer["c2w"], true)]
    assert walked[0] / walked[1] == pytest.approx(np.median(after), rel=0.01)


def test_a_depth_map_that_is_wrong_differently_near_and_far_is_put_right_all_over() -> None:
    scene, true = drifted()
    w, h = (s // hall.MAP_SCALE for s in hall.SIZE)
    tilt = np.exp(np.linspace(-0.12, 0.12, h))[:, None]  # the far (upper) part too near and the floor too far
    truth = np.stack([hall.cast(c, w, h, k / hall.FPS)[0] for c, k in zip(true, SHOWN, strict=True)])
    scene["depth"] = (scene["depth"] * tilt).astype(np.float32)
    answer = bundle.refine(PICTURES, scene, None, Places())
    assert answer["record"]["status"] == "refined"

    def within(depth: np.ndarray) -> float:
        """The middle view's median error after its own best scale."""
        relative = depth / truth
        return float(np.median(np.abs(relative / np.median(relative, axis=(1, 2), keepdims=True) - 1)))

    assert within(scene["depth"]) > 0.04 and within(scene["depth"] * ratios(answer, (h, w))) < 0.02


def test_a_grid_of_one_value_is_that_value_all_over_and_a_slope_is_a_slope() -> None:
    assert np.allclose(bundle.spread(np.full(bundle.FIELD[::-1], 1.3), (30, 50)), 1.3)
    cols, rows = np.meshgrid(np.linspace(0, 1, bundle.FIELD[0]), np.linspace(0, 1, bundle.FIELD[1]))
    v, u = np.mgrid[0:30, 0:50]
    assert np.allclose(bundle.spread(0.1 * cols - 0.2 * rows, (30, 50)), 0.1 * (u + 0.5) / 50 - 0.2 * (v + 0.5) / 30)


def test_a_view_without_points_gets_its_depth_from_the_views_beside_it() -> None:
    w, h = (s // hall.MAP_SCALE for s in hall.SIZE)
    c2w = np.stack([hall.camera(k / hall.FPS) for k in SHOWN])
    truth = np.stack([hall.cast(c, w, h, k / hall.FPS)[0] for c, k in zip(c2w, SHOWN, strict=True)])
    n, blind = len(SHOWN), len(SHOWN) // 2
    cameras = bundle.Cameras(c2w, np.full(n, float(hall.FOCAL)), np.array(hall.SIZE) / 2)
    wrong = np.exp(np.random.default_rng(4).normal(0, 0.05, n))  # each view's own scale, which only the points can tell
    xy = np.stack(
        np.meshgrid(np.linspace(20, hall.SIZE[0] - 20, 12), np.linspace(20, hall.SIZE[1] - 20, 8)), -1
    ).reshape(-1, 2)
    rows = [(k, *at) for k in range(n) if k != blind for at in xy]
    view, places = np.array([r[0] for r in rows]), np.array([r[1:] for r in rows])
    col, row = (places * [w, h] / hall.SIZE).astype(int).T
    K = np.array([[cameras.focal[0], 0, hall.SIZE[0] / 2], [0, cameras.focal[0], hall.SIZE[1] / 2], [0, 0, 1]])
    scene = {"c2w": c2w, "K": np.tile(K, (n, 1, 1))}
    points = bundle.lifted(scene, view, *places.T, truth[view, row, col])
    turned = np.arange(len(points))  # each point is shown twice: by its view, and by the furthest one, for the angle
    seen = bundle.Seen(turned, view, places, len(points))
    free = np.stack([bundle.smooth(d) for d in truth])
    fields = []
    for scales in (np.zeros(n), np.full(n, 0.1)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(bundle, "widest", lambda seen, cameras, points: np.full(seen.count, 90.0))
            fields.append(
                bundle.depth_fields(seen, cameras, points, scales, truth * wrong[:, None, None], hall.SIZE, free)
            )
    for found in fields:  # wherever it began
        assert np.abs(np.median(found, axis=(1, 2)) + np.log(wrong)).max() < 0.02


def test_who_walks_does_not_vote_and_a_person_known_is_not_asked() -> None:
    scene, true = drifted()
    n, (w, h) = len(SHOWN), (s // hall.MAP_SCALE for s in hall.SIZE)
    models = Places()
    people = np.stack([hall.cast(c, w, h, k / hall.FPS)[1] == hall.WALKER for c, k in zip(true, SHOWN, strict=True)])
    assert people.any()
    answer = bundle.refine(PICTURES, scene, people.astype(np.uint8), models)
    assert answer["record"]["status"] == "refined" and errors(answer["c2w"], true)[0] < 0.1
    assert len(models.kept) == n and all(keep.shape == (hall.SIZE[1], hall.SIZE[0]) for keep in models.kept)
    share = [1 - keep.mean() for keep in models.kept]
    assert np.allclose(share, people.mean((1, 2)), atol=1e-3)  # each picture's own mask, at the picture's size
    free = bundle.refine(
        PICTURES, scene, None, Places()
    )  # and with nobody pointed out, theirs are left out all the same
    assert errors(free["c2w"], true)[0] < 0.1


class Blind(Places):
    def match(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return super().match(a, b)[:10]


def test_without_enough_matches_the_scene_is_left_as_it_is() -> None:
    scene, _ = drifted()
    answer = bundle.refine(PICTURES, scene, None, Blind())
    assert answer["record"]["status"] == "kept" and "enough matches" in answer["record"]["why"]
    assert np.array_equal(answer["c2w"], scene["c2w"]) and np.array_equal(answer["K"], scene["K"])
    assert (answer["scale"] == 1).all()


@pytest.mark.parametrize(("limit", "value"), [("MOVED_MAX", 1e-4), ("TURNED_MAX_DEG", 0.1)])
def test_an_answer_that_moves_a_camera_too_far_is_not_used(
    monkeypatch: pytest.MonkeyPatch, limit: str, value: float
) -> None:
    monkeypatch.setattr(bundle, limit, value)
    scene, _ = drifted()
    answer = bundle.refine(PICTURES, scene, None, Places())
    assert answer["record"]["status"] == "kept" and "a camera moved" in answer["record"]["why"]
    assert np.array_equal(answer["c2w"], scene["c2w"])


class Cut(Places):
    """Nothing in the last two keyframes is matched."""

    def detect(self, picture: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        xy, names = super().detect(picture, keep)
        return xy, names + 10_000 if hall.read_number(picture[None])[0] >= SHOWN[-2] else names


def test_keyframes_that_nothing_ties_to_the_others_stand_to_them_as_the_model_has_it() -> None:
    scene, true = drifted()
    answer = bundle.refine(PICTURES, scene, None, Cut())
    assert answer["record"]["status"] == "refined" and answer["record"]["stretches"] == [[0, 13], [14, 15]]
    old, new = (np.linalg.inv(c[-3]) @ c[-2] for c in (scene["c2w"], answer["c2w"]))
    assert np.allclose(old, new, atol=1e-3)  # as the first of them stood to the last one before them


class Whip(Places):
    """The camera whips round between two keyframes: what is matched over frame ``AT`` are pictures no more than 2 frames apart."""

    AT = 37

    def detect(self, picture: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, tuple[int, np.ndarray]]:
        xy, names = super().detect(picture, keep)
        return xy, (int(hall.read_number(picture[None])[0]), names)

    def match(self, a: tuple[int, np.ndarray], b: tuple[int, np.ndarray]) -> np.ndarray:
        low, high = sorted((a[0], b[0]))
        return np.zeros((0, 2), int) if low < self.AT < high and high - low > 2 else super().match(a[1], b[1])


def frames_after(gaps: list[int]) -> bundle.Between:
    """The walk's frames between the keyframes ``gaps`` and the next ones."""
    there = [(k, frame) for k in gaps for frame in range(SHOWN[k] + 1, SHOWN[k + 1])]
    after = np.array([k for k, _ in there])
    share = np.array([(frame - SHOWN[k]) / (SHOWN[k + 1] - SHOWN[k]) for k, frame in there])
    return bundle.Between(np.stack([picture_of(frame) for _, frame in there]), after, share, None)


def test_the_frames_between_two_keyframes_that_share_nothing_make_one_walk_of_two_parts() -> None:
    scene, true = drifted()
    apart = bundle.refine(PICTURES, scene, None, Whip())
    assert apart["record"]["stretches"] == [[0, 7], [8, 15]] and bundle.gaps_of(apart["record"]) == [7]
    assert apart["record"]["part"] == [0] * 8 + [1] * 8
    joined = bundle.refine(PICTURES, scene, None, Whip(), between=frames_after([7]))
    record = joined["record"]
    assert record["stretches"] == [[0, 15]] and bundle.gaps_of(record) == [] and record["between"] == 4
    assert joined["c2w"].shape == scene["c2w"].shape and len(joined["scale"]) == len(
        SHOWN
    )  # nothing of the frames between
    assert errors(joined["c2w"], true)[0] < 0.2 < 0.5 < errors(apart["c2w"], true)[0]


def test_a_frame_between_begins_on_the_way_and_chains_run_through_neighbouring_gaps() -> None:
    c2w = np.tile(np.eye(4), (2, 1, 1))
    c2w[1, :3, :3], c2w[1, :3, 3] = turned(1, 40), (2, 0, 4)
    start = bundle.Cameras(c2w, np.array([100.0, 110.0]), np.zeros(2))
    whole = bundle.among(start, bundle.Between(np.zeros((1, 2, 2, 3)), np.array([0]), np.array([0.25]), None))
    assert np.allclose(whole.c2w[2, :3, :3], turned(1, 10)) and np.allclose(whole.c2w[2, :3, 3], (0.5, 0, 1))
    assert whole.focal.tolist() == [100, 110, 100]
    assert bundle.chains(9, np.array([2, 2, 3, 6])) == [[2, 9, 10, 3, 11, 4], [6, 12, 7]]


def test_pairs_are_the_near_ones_and_a_spread_of_those_that_see_the_same() -> None:
    shared = np.eye(40)
    shared[0, 10:40] = shared[10:40, 0] = 0.9  # the walk ends where it began
    found = bundle.pairs(shared)
    assert all((i, i + k) in found for k in range(1, bundle.NEAR + 1) for i in range(40 - k))
    assert [j for i, j in found if i == 0 and j > bundle.NEAR] == list(
        range(10, 40)
    )  # each of the thirty asks for its one
    lonely = np.eye(40)
    assert len(bundle.pairs(lonely)) == sum(40 - k for k in range(1, bundle.NEAR + 1))
    everywhere = bundle.pairs(np.ones((40, 40)))
    assert (0, 39) in everywhere and len(everywhere) <= 40 * (bundle.NEAR + bundle.FAR)
    assert sorted(everywhere) == everywhere and all(i < j for i, j in everywhere)


def test_a_place_hidden_from_the_other_camera_is_not_shared() -> None:
    scene, _ = drifted(turn_sd=0.0)
    shared = bundle.shares(scene)
    assert np.allclose(shared, shared.T) and shared.max() <= 1 and shared[4, 5] > 0.5
    walled = {**scene, "depth": scene["depth"].copy()}
    walled["depth"][5] = 0.4  # something right in front of it
    assert bundle.shares(walled)[4, 5] < 0.05


def test_a_chain_of_matches_is_one_point_and_a_chain_that_contradicts_itself_none() -> None:
    points = [np.array([[1.0, 1], [2, 2]]), np.array([[3.0, 3], [4, 4]]), np.array([[5.0, 5], [6, 6]])]
    good = {(0, 1): np.array([[0, 0]]), (1, 2): np.array([[0, 0]]), (0, 2): np.array([[1, 1]])}
    seen = bundle.tracks(points, good)
    assert seen.count == 2
    chain = seen.xy[seen.point == seen.point[(seen.xy == [1, 1]).all(1)][0]]
    assert chain.tolist() == [[1, 1], [3, 3], [5, 5]]
    both = good | {(0, 2): np.array([[1, 0]])}  # the first picture's two keypoints are both the third's first
    assert bundle.tracks(points, both).count == 0


class Crowd(Places):
    """The keyframes ``few`` show only so many of the places, as in a crowd or a blur, and those between them and the next nothing at all."""

    few = {3: 12, 4: 0, 5: 12, 9: 0, 10: 25}

    def detect(self, picture: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        xy, names = super().detect(picture, keep)
        k = SHOWN.index(int(hall.read_number(picture[None])[0]))
        return xy[: self.few.get(k)], names[: self.few.get(k)]


def test_keyframes_lost_in_a_crowd_do_not_keep_the_others_from_being_put_right() -> None:
    scene, true = drifted()
    answer = bundle.refine(PICTURES, scene, None, Crowd())
    record = answer["record"]
    assert record["status"] == "refined" and {4, 9} <= set(record["loose"]) <= {3, 4, 5, 9, 10}
    before, after = errors(scene["c2w"], true), errors(answer["c2w"], true)
    assert (
        after[0] < before[0] / 2 and after[1] < 0.08
    )  # the model's own error of a step (PLACE_SD), where nothing else says
    steps = [np.linalg.norm(np.diff(c[:, :3, 3], axis=0), axis=1) for c in (answer["c2w"], true)]
    ratio = steps[0] / np.maximum(steps[1], 1e-9)
    assert ratio.max() / ratio.min() < 1.5  # no part of the walk slipped to a scale of its own


def test_too_few_keyframes_with_matches_of_their_own_are_not_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    scene, _ = drifted()
    monkeypatch.setattr(Crowd, "few", dict.fromkeys(range(11), 0))
    answer = bundle.refine(PICTURES, scene, None, Crowd())
    assert answer["record"]["status"] == "kept" and "the matches of 5 of 16 keyframes hold" in answer["record"]["why"]


def test_the_adjustments_steps_go_down_its_own_sum() -> None:
    """The gradient that ``equations`` makes is that of ``cost``, by differences, for a camera's turn, place and scale, the lens and a point."""
    scene, _ = drifted()
    rng, n = np.random.default_rng(4), 4
    point, view = (a.ravel() for a in np.meshgrid(np.arange(40), np.arange(n)))
    places = rng.uniform([-2, 0, -9], [2, 3, -7], (40, 3))
    start = bundle.Cameras(scene["c2w"][:n], np.full(n, 200.0), np.array([128.0, 96.0]))
    cam = np.einsum("mji,mj->mi", start.c2w[view, :3, :3], places[point] - start.c2w[view, :3, 3])
    xy = cam[:, :2] / cam[:, 2:] * 200 + start.centre + rng.normal(0, 3, (len(view), 2))
    depth = np.where(rng.random(len(view)) < 0.8, cam[:, 2] * rng.normal(1, 0.1, len(view)), 0)
    sum_ = bundle.Adjustment(bundle.Seen(point, view, xy, 40), depth, start, ())
    how = bundle.Round(4.0, np.inf, 0.3, True)
    at = bundle.State(sum_.R, sum_.t, rng.normal(0, 0.05, n), 210.0, places + rng.normal(0, 0.05, places.shape))
    at = sum_.moved(at, rng.normal(0, 0.01, 7 * n + 1), np.zeros((40, 3)))

    def cost(move: np.ndarray, points: np.ndarray) -> float:
        there = sum_.moved(at, move, points)
        return sum_.cost(there, sum_.misses(there, how), how)

    _, g, _, e, _ = sum_.equations(at, sum_.misses(at, how), how)
    tiny, none, still = 1e-6, np.zeros(7 * n + 1), np.zeros((40, 3))
    by_view = [
        (cost(none + tiny * unit, still) - cost(none - tiny * unit, still)) / (2 * tiny) for unit in np.eye(7 * n + 1)
    ]
    assert np.allclose(by_view, 2 * g, rtol=1e-3, atol=1)
    for k in range(3):
        push = still.copy()
        push[7, k] = tiny
        assert (cost(none, push) - cost(none, -push)) / (2 * tiny) == pytest.approx(2 * e[7, k], rel=1e-3)


# ---- the scan's side --------------------------------------------------------------------------------------------


def answered(models: Places) -> Callable[..., dict[str, np.ndarray]]:
    """What ``warm.Depth.refine`` gives: ``poses.refine_answer``'s file, read."""

    def ask(pictures: np.ndarray, scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        found = bundle.refine(pictures, matcher=models, **bundle.held(dict(scene)))
        return {**found, "record": np.array(json.dumps(found["record"]))}

    return ask


def test_the_scan_takes_the_answer_or_stays_as_it_was_and_says_which() -> None:
    scene, true = drifted()
    lines: list[str] = []
    after, record = bundle.put_right(answered(Places()), PICTURES, scene, None, lines.append)
    assert record["status"] == "refined" and errors(after["c2w"], true)[0] < 0.1
    assert after["depth"].dtype == np.float32 and after["conf"] is scene["conf"]
    assert len(lines) == 1 and lines[0].startswith("cameras: put right by ")

    same, record = bundle.put_right(answered(Blind()), PICTURES, scene, None, lines.append)
    assert same is scene and record["status"] == "kept" and record["why"] in lines[1]

    same, record = bundle.put_right(old_pack, PICTURES, scene, None, lines.append)
    assert same is scene and record["status"] == "failed" and "kornia" in record["why"] and "kornia" in lines[2]


def test_a_walk_that_falls_apart_is_asked_again_with_the_frames_between_and_never_fails_for_want_of_them() -> None:
    scene, true = drifted()
    lines: list[str] = []
    wanted: list[list[int]] = []

    def give(gaps: list[int]) -> bundle.Between:
        wanted.append(gaps)
        return frames_after(gaps)

    after, record = bundle.put_right(answered(Whip()), PICTURES, scene, None, lines.append, give)
    assert wanted == [[7]] and record["stretches"] == [[0, 15]] and errors(after["c2w"], true)[0] < 0.2
    assert len(lines) == 1 and "in 1 part" in lines[0]

    def broken(gaps: list[int]) -> bundle.Between:
        raise OSError("the video is gone")

    for giver in (broken, lambda gaps: None):
        _, record = bundle.put_right(answered(Whip()), PICTURES, scene, None, lines.append, giver)
        assert record["status"] == "refined" and record["stretches"] == [[0, 7], [8, 15]]
    assert "the video is gone" in lines[1]
    bundle.put_right(answered(Places()), PICTURES, scene, None, lines.append, broken)  # a whole walk asks for none
    assert "gone" not in lines[-1]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_a_scan_is_put_right_before_it_is_measured(tmp_path: Path) -> None:
    """The whole conversion with a pose model whose windows are laid wrong: the capture's cameras are nearer the truth with
    ``refine``, the step is told, and ``capture.json`` has the record."""
    room = hall.make_room()
    hall.encode(room.frames, tmp_path / "walk.mp4")

    class Slipping(hall.Models):
        """Each window's cameras are turned a little against each other, as the real model's are."""

        def see(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
            out = super().see(pictures)
            for w2c in out["w2c"][1:]:
                w2c[:3, :3] = turned(1, self.rng.normal(0, 0.8)) @ turned(0, self.rng.normal(0, 0.8)) @ w2c[:3, :3]
            return out

    made, turns = {}, {}
    for name, refine in (("base", None), ("refined", answered(Places())), ("whip", answered(Whip()))):
        steps: list[str] = []
        models = Slipping(room)
        made[name] = run.convert(
            tmp_path / "walk.mp4", tmp_path / name, see=models.see, metric=models.metric, refine=refine,
            say=lambda _: None, step=lambda told, *_, steps=steps: steps.append(told),
        )  # fmt: skip
        assert (run.ALIGNING in steps) == (refine is not None)
        order = np.concatenate([models.windows[0], *(w[join.SHARED :] for w in models.windows[1:])])
        rows = np.loadtxt(tmp_path / name / "odometry.csv", delimiter=",", skiprows=1)
        x, y, z, w = rows[:, 5:9].T
        c2w = np.tile(np.eye(4), (len(rows), 1, 1))
        c2w[:, :3, 3] = rows[:, 2:5]
        c2w[:, :3, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                                   2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                                   2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)  # fmt: skip
        turns[name] = errors(c2w, room.c2w[order])[0]
    assert "refined" not in made["base"] and made["refined"]["refined"]["status"] == "refined"
    assert turns["refined"] < 0.15 < 0.8 < turns["base"] and turns["whip"] < 0.3
    assert made["refined"]["refined"]["between"] == 0 and made["whip"]["refined"]["between"] > 0
    assert [len(made[name]["refined"]["stretches"]) for name in ("refined", "whip")] == [1, 1]


# ---- the frames between the keyframes -----------------------------------------------------------------------------


def test_a_window_is_laid_on_what_stands_and_not_on_who_walks_beside() -> None:
    """Two views agree on the man who keeps pace, and on little else: his depth says nothing of the window's size."""
    size = (20, 30)
    depth, trust, moving = np.full((1, *size), 4.0), np.zeros((1, *size), np.uint8), np.zeros((1, *size), bool)
    moving[0, :, :12] = True
    depth[0, :, :12] = 1.5
    trust[0, :, :12] = 2
    world = track.World(np.zeros(1), np.eye(4)[None], np.eye(3)[None], depth, trust, moving, 20.0, None, None)
    assert np.array_equal(
        track.standing(world, 0), np.where(moving[0], 0, 4.0)
    )  # nothing still is trusted: all that is still
    trust[0, :10, 20:] = 1
    assert (track.standing(world, 0) > 0).sum() == 100  # what is still and trusted
    moving[:] = True
    assert np.array_equal(track.standing(world, 0) > 0, trust[0] > 0)  # all of it moves: as well as it goes


def test_the_frames_between_two_keyframes_take_up_what_the_two_were_moved_by() -> None:
    """A window whose lens is 9% long and whose cameras turn too little for it, between two keyframes that are right."""
    rng, (w, h) = np.random.default_rng(5), (s // hall.MAP_SCALE for s in hall.SIZE)
    times = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    true = np.stack([hall.camera(t) for t in times])
    f = hall.FOCAL / hall.MAP_SCALE
    K = np.tile(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), (len(times), 1, 1))
    depth = np.stack([hall.cast(c, w, h, t)[0] for c, t in zip(true, times, strict=True)])
    ends = np.array([0, 5])
    world = track.World(times[ends], true[ends], K[ends], depth[ends].astype(np.float32), np.full((2, h, w), 2, np.uint8),
                        np.zeros((2, h, w), bool), 20.0)  # fmt: skip
    slip = [turned(1, 0.4 * k) @ turned(0, -0.2 * k) for k in range(len(times))]  # degrees, more the later
    window = {"c2w": true.copy(), "K": K @ np.diag([1.09, 1.09, 1]) * rng.normal(1, 0.01, (6, 1, 1)) * [[1], [1], [0]] + [[0] * 3, [0] * 3, [0, 0, 1]], "depth": depth * np.linspace(1.0, 1.1, 6)[:, None, None] / 1.3,
              "conf": 1 + rng.random(depth.shape)}  # fmt: skip
    window["c2w"][:, :3, :3] = np.stack([s @ c[:3, :3] for s, c in zip(slip, true, strict=True)])
    laid = track.lay(window, (0, 5), world, (0, 1))
    done = track.settle_between(laid, times, (0, 5), world, (0, 1))
    assert np.allclose(done["c2w"][ends], true[ends], atol=1e-9)  # the keyframes are the world's
    assert np.allclose(done["K"][:, 0, 0], f) and np.allclose(done["K"][:, 1, 1], f)
    assert np.allclose(done["K"][:, :, 2], K[:, :, 2])
    relative = np.median(done["depth"] / depth, axis=(1, 2))
    assert np.allclose(relative, 1, atol=0.01) and np.ptp(np.median(laid["depth"] / depth, axis=(1, 2))) > 0.05

    def worst(c2w: np.ndarray) -> float:
        cosine = (np.einsum("nij,nij->n", c2w[:, :3, :3], true[:, :3, :3]) - 1) / 2
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max())

    assert worst(laid["c2w"]) > 1 and worst(done["c2w"]) < 0.02
    outside = track.settle_between(laid, times - 0.3, (3, 5), world, (0, 1))  # before the first of the two: moved as it
    a, b = outside["c2w"][0, :3, :3] @ laid["c2w"][0, :3, :3].T, true[0, :3, :3] @ laid["c2w"][3, :3, :3].T
    assert np.allclose(a, b)


def test_a_step_that_the_model_made_much_too_short_comes_right() -> None:
    """Somebody who keeps pace beside the camera makes the model think it stands: the points and their depth say how far it went."""
    scene, true = drifted()
    short = (scene["c2w"][8, :3, 3] - scene["c2w"][7, :3, 3]) * 0.7
    scene["c2w"][8:, :3, 3] -= short
    answer = bundle.refine(PICTURES, scene, None, Places())
    assert answer["record"]["status"] == "refined" and errors(answer["c2w"], true)[1] < 0.03
    way = [np.linalg.norm(c[8, :3, 3] - c[7, :3, 3]) for c in (answer["c2w"], true)]
    assert way[0] / way[1] == pytest.approx(1, abs=0.05)


def test_between_two_keyframes_held_a_wrong_step_apart_things_keep_the_size_the_depth_gives_them() -> None:
    scene, true = drifted()
    some = slice(4, 8)
    truth = np.stack(
        [
            hall.cast(c, *(s // hall.MAP_SCALE for s in hall.SIZE), k / hall.FPS)[0]
            for c, k in zip(true, SHOWN, strict=True)
        ]
    )[some]
    c2w = true[some].copy()
    c2w[:, :3, 3] = c2w[0, :3, 3] + 0.5 * (c2w[:, :3, 3] - c2w[0, :3, 3])  # half the way
    window = {"c2w": c2w, "K": scene["K"][some], "depth": truth.astype(np.float32)}
    answer = bundle.refine(PICTURES[some], window, None, Places(), still=(0, 3))
    assert answer["record"]["status"] == "refined"
    size = np.median(ratios(answer, truth.shape[1:]), axis=(1, 2))
    assert np.abs(np.log(size)).max() < 0.1  # by the points alone all would be half as large


def test_cameras_held_still_stay_and_the_others_come_to_them() -> None:
    scene, true = drifted()
    k = slice(3, 9)  # a window of six, its cameras wrong against each other from the fourth keyframe on
    window = {name: scene[name][k].copy() for name in ("c2w", "K", "depth")}
    window["K"][:, [0, 1], [0, 1]] = hall.FOCAL / hall.MAP_SCALE  # the scan's lens, which is right
    window["c2w"][[0, 5]] = true[k][[0, 5]]
    w, h = (s // hall.MAP_SCALE for s in hall.SIZE)
    truth = np.stack([hall.cast(c, w, h, n / hall.FPS)[0] for c, n in zip(true[k], SHOWN[k], strict=True)])
    window["depth"][[0, 5]] = truth[[0, 5]]  # and what it says of the two is the scan's: ``track.lay``
    answer = bundle.refine(PICTURES[k], window, None, Places(), still=[0, 5])
    assert answer["record"]["status"] == "refined", answer["record"]
    assert np.allclose(answer["c2w"][[0, 5]], true[k][[0, 5]], atol=1e-9) and np.allclose(answer["K"], window["K"])
    assert np.abs(answer["c2w"][:, :3, 3] - true[k][:, :3, 3]).max() < 0.01 and errors(answer["c2w"], true[k])[0] < 0.1
    depth = window["depth"] * ratios(answer, (h, w))
    assert np.allclose(np.median(depth / truth, axis=(1, 2)), 1, atol=0.01)  # in the keyframes' own metres


class Turned(hall.Models):
    """Its windows' cameras are a little off between their first and last."""

    def see(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        out = super().see(pictures)
        for w2c in out["w2c"][1:-1]:
            w2c[:3, :3] = turned(1, self.rng.normal(0, 0.8)) @ turned(0, self.rng.normal(0, 0.8)) @ w2c[:3, :3]
        return out


@pytest.fixture(scope="module")
def righted(tmp_path_factory: pytest.TempPathFactory) -> tuple[hall.Room, Path]:
    """The hall's walk and its scan, whose cameras were put right: ``walk.mp4`` and ``capture/`` in the folder."""
    if not shutil.which("ffmpeg"):
        pytest.skip("needs FFmpeg")
    room, folder = hall.make_room(), tmp_path_factory.mktemp("righted")
    hall.encode(room.frames, folder / "walk.mp4")
    models = Turned(room)  # with exact cameras there would be nothing to put right
    meta = run.convert(folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None,
                       refine=answered(Places()))  # fmt: skip
    assert meta["refined"]["status"] == "refined"
    return room, folder


def old_pack(pictures: np.ndarray, scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    raise RuntimeError("The matching models failed: ModuleNotFoundError: No module named 'kornia'")


def worst_turn(room: hall.Room, index: Path, fps: int) -> float:
    frames = json.loads(index.read_text())["frames"]
    return errors(np.array([f["c2w"] for f in frames]), room.c2w[[hall.FPS // fps * f["index"] for f in frames]])[0]


def test_a_track_asks_for_its_frames_only_where_its_keyframes_were_put_right(
    righted: tuple[hall.Room, Path], tmp_path: Path
) -> None:
    room, folder = righted
    capture, places, asks = tmp_path / "capture", answered(Places()), []
    shutil.copytree(folder / "capture", capture)

    def ask(pictures: np.ndarray, scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        asks.append(scene)
        return places(pictures, scene)

    def worst(name: str, refine: bundle.Refine | None, lines: list[str]) -> float:
        track.build(capture, folder / "walk.mp4", tmp_path / name, see=Turned(room).see, fps=5, say=lines.append,
                    refine=refine)  # fmt: skip
        return worst_turn(room, tmp_path / name / "frames.json", 5)

    lines: list[str] = []
    plain = worst("plain", None, lines)
    assert worst("asked", ask, lines) < 0.3 < 0.8 < plain and not lines
    frames, before = (
        json.loads((tmp_path / name / "frames.json").read_text())["frames"] for name in ("asked", "plain")
    )
    assert all(f["refined"] for f in frames) and all(f["refined"] == f["keyframe"] for f in before)
    lens = {round(f["K"][0][0], 3) for f in frames} | {round(f["K"][0][0], 3) for f in before}
    assert len(lens) == 1  # one video, one lens: the keyframes'
    assert asks and all(scene["still"].size == 2 for scene in asks)
    assert any(scene["people"].any() for scene in asks)  # who walks is left out, though no person model is there
    assert worst("old", old_pack, lines) == pytest.approx(plain)
    assert len(lines) == 2 and all(
        "kornia" in line for line in lines
    )  # after two failures in a row it is not asked again
    assert "in this window" in lines[0] and "from here on" in lines[1]

    lines.clear()
    asked = []

    def full_once(pictures: np.ndarray, scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        asked.append(1)
        if len(asked) == 1:
            raise RuntimeError("CUDA out of memory")
        return places(pictures, scene)

    worst("once", full_once, lines)
    once = json.loads((tmp_path / "once" / "frames.json").read_text())["frames"]
    assert len(lines) == 1 and sum(f["refined"] for f in once) > sum(
        f["keyframe"] for f in once
    )  # the other windows are put right

    meta = json.loads((capture / "capture.json").read_text())
    del meta["refined"]  # a capture made before there was such a thing
    (capture / "capture.json").write_text(json.dumps(meta))
    asks.clear()
    worst("before", ask, lines)
    assert not asks


class JobModels:
    """The API's models as ``trackjob`` uses them; without ``refine`` where none is given, as before there was one."""

    people = None

    def __init__(self, room: hall.Room, refine: bundle.Refine | None) -> None:
        self.video = Turned(room).see
        if refine is not None:
            self.refine = refine

    def start(self) -> None: ...

    def status(self) -> dict:
        return {"state": "ready", "device": "cpu", "error": None}


def test_the_track_job_asks_the_same_models_and_an_older_pack_makes_the_track_as_before(
    righted: tuple[hall.Room, Path], vault: Vault
) -> None:
    room, folder = righted
    moment = vault.day_path(DAY) / "moments" / "mo_scan_20261020_101500"
    shutil.copytree(folder / "capture", moment / "capture")
    (moment / "scene.json").write_text("{}")
    original.keep(moment, folder / "walk.mp4")
    turns = {}
    for name, refine in (("asked", answered(Places())), ("old", old_pack), ("none", None)):
        models = JobModels(room, refine)
        made = trackjob.make(vault, models, DAY, moment.name, lambda *_: None, lambda: False, 0)  # type: ignore[arg-type]
        assert made["count"] == hall.SECONDS * track.LIVE_FPS_CPU
        turns[name] = worst_turn(room, moment / trackjob.FRAMES, track.LIVE_FPS_CPU)
        shutil.rmtree(moment / trackjob.FOLDER)  # else the next one goes on from it
    # The worst of the track's frames: 0.15 to 0.33 degrees by how the video was encoded (six settings of x264, and CI's build), against 1.6 to 2.4 as they were.
    assert turns["asked"] < 0.5 < 1 < turns["old"] == pytest.approx(turns["none"])


def test_a_turn_and_its_vector_are_the_same_turn() -> None:
    for R in (np.eye(3), turned(0, 0.01), turned(1, 40) @ turned(2, -70), turned(2, 175)):
        assert np.allclose(track.turn_matrix(track.turn_vector(R)), R, atol=1e-9)


# ---- a picture whose shape the model rounds ------------------------------------------------------------------------


def test_the_maps_of_a_wide_picture_come_at_its_shape() -> None:
    def look(size: tuple[int, int]) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
        h, w = size
        maps = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (1, h, w))
        K = np.array([[[400.0, 0, w / 2], [0, 410.0, h / 2], [0, 0, 1]]])
        return lambda pictures: {"depth": maps, "conf": maps, "K": K, "w2c": np.eye(4)[None, :3]}

    wide = np.zeros((1, 226, 640, 3), np.uint8)  # 864 x 304 at 640: the model answers 504 x 182
    got = capture.at_aspect(look((182, 504)))(wide)
    assert got["depth"].shape == got["conf"].shape == (1, 178, 504)
    assert abs(504 / 178 / (640 / 226) - 1) < dataset.ASPECT_TOL < abs(504 / 182 / (640 / 226) - 1)
    assert got["K"][0, 1, 1] / 178 == pytest.approx(410 / 182) and got["K"][0, 1, 2] == pytest.approx(89)
    assert got["K"][0, 0].tolist() == [400, 0, 252]
    assert np.abs(got["depth"][0, :, 0] + 0.5 - (np.arange(178) + 0.5) * 182 / 178).max() <= 0.5  # each row the nearest
    ordinary = look((280, 504))
    assert capture.at_aspect(ordinary)(np.zeros((1, 360, 640, 3), np.uint8))["depth"].shape == (1, 280, 504)


# ---- the scorer (``eval/videoscan/poses.py``) ----------------------------------------------------------------------


def test_the_stand_is_scored_by_where_each_pixel_truly_belongs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A floor and the one frame that saw it (``test_eval_behind``): drawn from another place, its pixels lie where they belong
    when the frame's camera is the true one, and as far off as the picture says when it is a degree out."""
    pytest.importorskip("open3d")
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "eval/videoscan"))
    import poses as scorer
    import test_eval_behind as floor

    monkeypatch.setattr(scorer, "STAND_STEP", 1)
    scan, (w, h) = floor.floor_scan(), floor.SIZE
    depth = (floor.floor_hits() @ floor.FORWARD)[None]
    axes = np.stack([floor.RIGHT, -floor.UP, floor.FORWARD], 1)
    sets = scorer.coordinates(scan)
    same = (1.0, np.eye(3), np.zeros(3))

    def median(turn: np.ndarray, people: list[dict]) -> tuple[float, int]:
        camera = scorer.Truth(np.zeros((1, 3)), (turn @ axes)[None], np.array([0]))
        shown = scorer.Shown(camera, depth, floor.LENS, people)
        px = scorer.misses(
            scan, sets, shown, same, np.array([0.0, 1.0, 1.0]), np.array([0.0, -1.5, -2.0]), np.radians(60), (w, h)
        )
        return float(np.median(px)), len(px)

    nobody = [{"things": []}]
    right, count = median(np.eye(3), nobody)
    assert count > 300 and right < 0.7  # a pixel's middle is not where the view's ray met the floor: half a pixel
    five, ten = median(turned(1, 5.0), nobody)[0], median(turned(1, 10.0), nobody)[0]
    # 5 degrees is 2.7 px of this view (31 px of focal length) from where the frame stood, less from 1.4 m further off.
    assert 1.2 < five < 2.7 and ten == pytest.approx(2 * five, rel=0.1)
    everywhere = {"things": [{"kind": "person", "foot": [0, -2, 0], "height": 200.0}]}
    monkeypatch.setattr(scorer, "PERSON_M", 50.0)
    monkeypatch.setattr(scorer, "GROUND_M", -99.0)
    assert np.isnan(median(np.eye(3), [everywhere])[0])  # a person's pixels are not scored


# ---- the child's side -------------------------------------------------------------------------------------------


class Features:
    """``recon/learned.py``'s ``Features`` as ``poses.Matching`` uses it."""

    def __init__(self, places: Places) -> None:
        self.places = places

    def detect(self, picture: np.ndarray) -> tuple:
        xy, names = self.places.detect(picture, None)
        return xy - 0.5, names, picture.shape[:2], 1.0

    @staticmethod
    def pixels(found: tuple) -> np.ndarray:
        return found[0]

    def match(self, a: tuple, b: tuple) -> np.ndarray:
        return self.places.match(a[1], b[1])


def test_the_child_answers_a_refine_request_from_its_two_files(tmp_path: Path) -> None:
    scene, true = drifted()
    people = np.zeros((len(SHOWN), 24, 32), np.uint8)
    people[:, :12] = 1  # half of every picture
    shot = tmp_path / "shot.npy"
    np.save(shot, PICTURES)
    np.savez(tmp_path / "shot.scene.npz", **{k: scene[k] for k in ("c2w", "K", "depth")}, people=people)
    poses.refine_answer(poses.Matching(Features(Places())), shot)
    with np.load(tmp_path / "shot.npz") as held:
        answer = dict(held)
    record = json.loads(str(answer["record"]))
    assert record["status"] == "refined" and record["models"] == [*poses.MATCHING_NAMES, "pycolmap"]
    assert errors(answer["c2w"], true)[0] < 0.2 and answer["scale"].shape == (len(SHOWN), *bundle.FIELD[::-1])

    xy, found = poses.Matching(Features(Places())).detect(PICTURES[0], np.zeros((hall.SIZE[1], hall.SIZE[0]), bool))
    assert len(xy) == len(found[1][0]) == len(found[1][1]) == 0  # no keypoint where nothing is to be kept


def test_the_child_takes_the_frames_between_and_does_not_look_at_the_same_keyframes_twice(tmp_path: Path) -> None:
    scene, _ = drifted()
    places, shot = Whip(), tmp_path / "shot.npy"
    model = poses.Matching(Features(places))
    more = {f"between_{name}": part for name, part in frames_after([7])._asdict().items() if part is not None}
    for extra in ({}, more):
        np.save(shot, PICTURES)
        np.savez(tmp_path / "shot.scene.npz", **{k: scene[k] for k in ("c2w", "K", "depth")}, **extra)
        poses.refine_answer(model, shot)
    with np.load(tmp_path / "shot.npz") as held:
        record = json.loads(str(held["record"]))
    assert record["between"] == 4 and record["stretches"] == [[0, 15]]
    assert len(places.kept) == len(SHOWN) + 4


def test_the_matching_models_are_never_downloaded_by_a_scan(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert poses.torch_home() == tmp_path / "torch"  # beside the depth models, in the app's own folder
    with pytest.raises(FileNotFoundError, match="not on this PC.*3D from video pack fetches them"):
        poses.load_matching("cpu")
    assert not (tmp_path / "torch").exists()


def test_a_fetched_file_that_is_not_the_one_tested_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    files = poses.matching_weights()
    opened: list[str] = []
    asked: list[str] = []

    def download(url: str, path: Path, sha256: str) -> None:  # as torch.hub's: the hash first, the name after
        asked.append(url)
        if hashlib.sha256(b"weights").hexdigest() != sha256:
            raise RuntimeError(f'invalid hash value (expected "{sha256[:8]}")')
        path.write_bytes(b"weights")

    monkeypatch.setattr(poses, "download_matching", download)
    monkeypatch.setattr(poses, "matching_models", opened.append)
    poses.fetch_matching()  # does not raise: the pack stands without them
    seen = capsys.readouterr()
    assert seen.out == "" and "not fetched" in seen.err and "invalid hash" in seen.err
    assert not files[0].exists() and opened == []  # never opened
    assert all("/resolve/main/" not in url for url in poses.MATCHING_FROM.values())  # a revision, not a branch

    for path in files:  # what is on the disk is checked too, and a scan does not open it
        path.write_bytes(b"other")
    with pytest.raises(FileNotFoundError, match="not on this PC"):
        poses.load_matching("cpu")
    assert opened == []

    monkeypatch.setattr(poses, "MATCHING", dict.fromkeys(poses.MATCHING, hashlib.sha256(b"weights").hexdigest()))
    asked.clear()
    poses.fetch_matching()
    assert "ALIKED-n16 and LightGlue: ready" in capsys.readouterr().out and asked == [*poses.MATCHING_FROM.values()]
    poses.fetch_matching()
    assert len(asked) == len(files) and opened == ["cpu", "cpu"]  # right files are not fetched again
    notice = (files[0].parent / "NOTICE-matching.txt").read_text(encoding="utf-8")
    assert "Copyright (c) 2022, Zhao Xiaoming" in notice and "Apache License" in notice


def test_bundle_and_the_matcher_load_from_their_files_without_the_ingest_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_package(name: str) -> types.ModuleType:
        raise ImportError(name)

    for name in ("bundle", "learned"):
        monkeypatch.delitem(sys.modules, f"daycube_{name}", raising=False)
    monkeypatch.setattr(poses.importlib, "import_module", no_package)
    loaded = poses.beside("videoscan", "bundle")
    assert (
        loaded is not bundle
        and Path(loaded.__file__) == Path(bundle.__file__)
        and poses.beside("videoscan", "bundle") is loaded
    )
    assert hasattr(poses.beside("recon", "learned"), "Features")
    assert loaded.EDGE == join.EDGE  # the one number it has to repeat, since it cannot import it
