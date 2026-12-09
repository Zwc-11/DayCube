"""The people and cars of the simulated square (``eval/videoscan/walkers.py``) and the scorer of what a scan finds of them
(``eval/videoscan/objects.py``), on what runs without Blender, a depth model or a rendered walk. Not covered: ``town.py`` itself, which
imports Blender (its constants are checked against ``walkers.py`` by reading it)."""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from ingest.videoscan import objects as scan

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py)
import walkers  # noqa: E402

TOWN = (PROJECT_ROOT / "eval/videoscan/town.py").read_text(encoding="utf-8")
STEP_S = 0.1  # the scan's frames, ten a second


def constant(name: str) -> list:
    """The numbers of the constant ``name`` (``TRUCK = np.array([...])``, ``TREES = [...]``) in ``town.py``'s source."""
    found = re.search(rf"^{name} = (?:np\.array\()?(\[.*?\])", TOWN, re.M | re.S)
    assert found, name
    return ast.literal_eval(found.group(1))


def looped(thing: str) -> list:
    """The list of places the loop that builds ``thing`` (``bench``, ``bin``...) goes over in ``town.py``."""
    for found in re.finditer(r"enumerate\((\[.*?\])\):\n(.*)\n", TOWN):
        if f'"{thing}{{k}}"' in found.group(2):
            return ast.literal_eval(found.group(1))
    raise AssertionError(thing)


# ---- the figures ------------------------------------------------------------------------------------------------------------


def test_the_squares_fixed_things_here_are_the_ones_town_py_builds() -> None:
    assert (
        list(walkers._TRUCK) == constant("TRUCK")[:2] and list(walkers._CAR) == constant("CAR")[:2]
    )  # (x, y, z): the footprint is x, y
    assert list(walkers.TREE_TRUNKS) == [tuple(t[:2]) for t in constant("TREES")]
    assert {(x, y, hx, hy, t) for x, y, hx, hy, t in walkers.RECTS if (hx, hy) == (0.9, 0.25)} == {
        (x, y, 0.9, 0.25, t) for x, y, t in looped("bench")
    }
    assert {(x, y) for x, y, hx, hy, _ in walkers.RECTS if (hx, hy) == (0.8, 0.35)} == {
        tuple(p) for p in looped("planter")
    }
    assert [x for x, y, r in walkers.CIRCLES if (y, r) == (-6.6, 0.07)] == looped("lamp")
    assert [(x, y) for x, y, r in walkers.CIRCLES if r == 0.28] == [tuple(p) for p in looped("bin")]


def test_no_figure_and_not_the_phone_goes_through_anything_in_the_square() -> None:
    times = np.arange(0.0, walkers.SECONDS + STEP_S / 2, STEP_S)
    for w in walkers.WALKERS:
        assert min(walkers.clearance(w.path(float(t))[0]) for t in times) >= walkers.BODY_M, w.name
    assert min(walkers.clearance(walkers.walk(float(t))[0][:2]) for t in times) > walkers.BODY_M  # the phone's holder
    for c in walkers.CARS:  # a parked car stands clear of the square's fixed things: its corners and its middle
        h = np.array(c.heading) / np.linalg.norm(c.heading)
        left = np.array([-h[1], h[0]])
        corners = [
            np.array(c.centre) + a * h * c.length / 2 + b * left * c.width / 2 for a in (-1, 0, 1) for b in (-1, 0, 1)
        ]
        assert min(walkers.clearance(p, cars=False) for p in corners) > 0.2, c.name
    assert walkers.clearance(np.array([11.0, 5.4])) == 0.0  # inside the truck: the check can fail


def test_the_figures_are_as_the_module_says() -> None:
    names = [w.name for w in walkers.WALKERS]
    assert names == ["ahead", "cross_a", "cross_b", "curve", "still"] and [c.name for c in walkers.CARS] == [
        "parked_a",
        "parked_b",
    ]
    speeds = {n: [walkers.truth(t)[names.index(n)]["speed"] for t in np.arange(0, 16, 0.5)] for n in names}
    assert max(speeds["still"]) == 0.0 and all(
        c["speed"] == 0.0 for c in walkers.truth(3.0)[5:]
    )  # one stands, the cars are parked
    assert all(s == pytest.approx(walkers.SPEED, rel=0.15) for s in speeds["ahead"])  # he walks at the phone's pace
    assert all(s > walkers.WALKING_MPS for s in speeds["cross_a"][:20] + speeds["curve"])  # and the others walk
    ahead = walkers.WALKERS[0]
    for t in (2.0, 9.0):  # the man ahead is LEAD_M of the phone's path in front of it
        assert np.linalg.norm(ahead.path(t)[0] - walkers.walk(t)[0][:2]) == pytest.approx(walkers.LEAD_M, abs=0.3)
    a, b = (walkers.WALKERS[1], walkers.WALKERS[2])
    closest = min(np.linalg.norm(a.path(float(t))[0] - b.path(float(t))[0]) for t in np.arange(0, 12, 0.05))
    assert closest == pytest.approx(0.6, abs=0.05)  # the two who cross pass each other 0.6 m apart
    for who in (a, b):  # and cross the phone's path 4 to 5 m in front of it
        t = min(np.arange(0, 12, 0.05), key=lambda t: abs(who.path(float(t))[0][1] - walkers.walk(float(t))[0][1]))
        ahead_m = float((who.path(float(t))[0] - walkers.walk(float(t))[0][:2]) @ walkers.walk(float(t))[1][:2])
        assert 3.5 < ahead_m < 5.5, (who.name, ahead_m)
    for state in walkers.truth(7.0):
        assert (
            np.linalg.norm(state["heading"]) == pytest.approx(1.0)
            and state["heading"][2] == 0.0
            and state["foot"][2] == 0.0
        )
    assert walkers.truth(0.0)[5]["length"] == walkers.CARS[0].length and walkers.truth(0.0)[0]["height"] == 1.78


def test_the_bodies_are_the_height_they_are_said_to_be_and_swing_when_they_walk() -> None:
    for w in walkers.WALKERS:
        boxes = walkers.parts(w, 5.0)
        assert max(c[2] + size[2] / 2 for c, size, _ in boxes) == pytest.approx(w.height, abs=1e-6), (
            w.name
        )  # the head's top is the height
        assert min(c[2] - size[2] / 2 for c, size, _ in boxes) == pytest.approx(
            0.0, abs=1e-6
        )  # and the shoes are on the ground
    walker, still = walkers.WALKERS[1], walkers.WALKERS[4]

    def legs(w: walkers.Walker, t: float) -> list:
        return [c for c, _, colour in walkers.parts(w, t) if colour == w.trousers]

    assert not np.allclose(legs(walker, 5.0), legs(walker, 5.4), atol=1e-3)  # the legs move as they walk
    assert np.allclose(legs(still, 1.0), legs(still, 3.0))  # and a person who stands does not
    assert walkers.gait(0.0, 3.3) == 0.0 and abs(walkers.gait(walkers.SPEED, walkers.STRIDE_M / 4)) == pytest.approx(
        1.0
    )


def test_the_answer_key_a_render_writes_is_every_figures_place_at_each_phone_moment() -> None:
    snap = walkers.snapshot(3.2)
    assert set(snap) == {"t", "phone", "holder", "things"} and len(snap["things"]) == 7
    assert snap["holder"]["eye_m"] == pytest.approx(walkers.EYE, abs=0.03)
    assert np.allclose(
        snap["phone"]["eye"][:2], snap["holder"]["foot"][:2], atol=0.05
    )  # the holder stands under the phone
    json.dumps(snap)  # it is plain JSON
    near = np.array([walkers.snapshot(t)["phone"]["eye"] for t in (4.0, 4.2)])
    assert np.linalg.norm(near[1] - near[0]) == pytest.approx(0.2 * walkers.SPEED, abs=0.03)
    eye, forward = walkers.phone(2.0)
    assert walkers.in_view(eye, forward, eye + forward * 5, 20) and not walkers.in_view(
        eye, forward, eye - forward * 5, 20
    )
    side = (
        np.cross(forward, [0, 0, 1]) / np.linalg.norm(np.cross(forward, [0, 0, 1])) * 6
    )  # 6 m to the side of a point 5 m ahead: 50 degrees out
    assert not walkers.in_view(eye, forward, eye + forward * 25, 20)  # too far
    assert not walkers.in_view(eye, forward, eye + forward * 5 + side, 20) and walkers.in_view(
        eye, forward, eye + forward * 5 + side, 20, margin_m=3.0
    )


# ---- the scorer on a scan made of the truth, moved ---------------------------------------------------------------------------

SCALE = 1.1  # the scan's metre is this many true metres
YAW = math.radians(35)


def similarity() -> tuple[float, np.ndarray, np.ndarray]:
    """A made-up scan world: y up, 1.1 true metres to its metre, turned 35 degrees about up and shifted. ``p_true = s R p_scan + t``."""
    to_z_up = np.array(
        [[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]
    )  # scan (x, y up, z) -> true (x, -z, y up): a right-handed turn
    c, s = math.cos(YAW), math.sin(YAW)
    about_up = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return SCALE, about_up @ to_z_up, np.array([3.0, -2.0, 0.0])


def to_scan(p: np.ndarray) -> np.ndarray:
    s, R, t = similarity()
    return (np.asarray(p) - t) @ R / s


def to_scan_dir(v: np.ndarray) -> np.ndarray:
    return np.asarray(v) @ similarity()[1]


def made_scan(
    seconds: float = 6.0,
    *,
    foot_error_m: float = 0.0,
    heading_error_deg: float = 0.0,
    names: tuple[str, ...] = ("cross_a", "still"),
) -> tuple[dict, dict]:
    """A scan's ``objects.json`` and ``frames.json`` made from the truth: each named figure that is in view, one track each, placed
    where it truly is (carried into the scan's made-up world) plus ``foot_error_m`` along x and its heading turned by ``heading_error_deg``."""
    times = [round(k * STEP_S, 6) for k in range(round(seconds / STEP_S))]
    frames = []
    for t in times:
        eye, forward = walkers.phone(t)
        c2w = np.eye(4)
        c2w[:3, 3] = to_scan(eye)
        frames.append({"t": t, "c2w": c2w.tolist()})
    objects: list[dict] = []
    for name in names:
        samples = []
        for t in times:
            state = next(x for x in walkers.truth(t) if x["name"] == name)
            h = np.array(state["heading"])
            c, s = math.cos(math.radians(heading_error_deg)), math.sin(math.radians(heading_error_deg))
            turned = np.array([c * h[0] - s * h[1], s * h[0] + c * h[1], 0.0])
            foot = to_scan(np.array(state["foot"]) + [foot_error_m, 0, 0])
            samples.append({"t": t, "foot": foot.tolist(), "heading": to_scan_dir(turned).tolist(), "speed": state["speed"], "seen": True, "score": 0.9,
                            "foot_from": "ground"})  # fmt: skip
        objects.append({"id": len(objects), "kind": state["kind"], "class": state["kind"], "ego": False, "height_m": state["height"] / SCALE, "width_m": 0.5,
                        "length_m": None, "colours": {"upper": None, "lower": None}, "samples": samples})  # fmt: skip
    holder = [{"t": t, "foot": to_scan(np.array([*walkers.walk(t)[0][:2], 0.0])).tolist(), "heading": to_scan_dir(walkers.walk(t)[1]).tolist(), "speed": walkers.SPEED,
               "seen": True, "score": 1.0, "foot_from": "camera"} for t in times]  # fmt: skip
    objects.append({"id": len(objects), "kind": "person", "class": "person", "ego": True, "height_m": walkers.EYE / SCALE / scan.EYE_TO_STATURE, "width_m": 0.4,
                    "length_m": None, "colours": {"upper": None, "lower": None}, "samples": holder})  # fmt: skip
    doc = {"version": 1, "stage": "objects", "fps": 1 / STEP_S, "up": [0, 1, 0], "ground": {"point": to_scan(np.array([0.0, 0.0, 0.0])).tolist(), "normal": [0, 1, 0]},
           "objects": objects}  # fmt: skip
    return doc, {"frames": frames}


def score(doc: dict, frames: dict) -> dict:
    return scoring.score(doc, frames, scoring.Truth.module())


def test_a_scan_that_is_the_truth_in_a_world_of_its_own_scores_zero_errors() -> None:
    doc, frames = made_scan()
    got = score(doc, frames)
    assert got["scale"] == pytest.approx(SCALE, abs=1e-3)
    assert got["people"]["foot_cm"]["all"]["median"] < 0.5 and got["people"]["height_pct"]["median"] < 0.1
    assert got["people"]["heading_deg"]["median"] < 0.5 and got["ids"]["switches"] == 0 and got["false"] == []
    assert "cross_a" not in got["missed"] and "still" not in got["missed"]  # the two that are in the file are found ...
    assert {"ahead", "parked_a"} <= set(got["missed"])  # ... and those in view that are not in it are missed
    assert got["ground_cm"] < 0.5
    assert (
        got["ego"]["eye_cm"] < 0.5 and got["ego"]["foot_cm"]["median"] < 0.5 and got["ego"]["heading_deg"]["p90"] < 1.0
    )
    assert set(got["figures"]) == {"ahead", "cross_a", "cross_b", "curve", "still", "parked_a", "parked_b"}
    assert (
        got["figures"]["cross_a"]["found"] > 20
        and got["figures"]["cross_a"]["tracks"] == [0]
        and got["figures"]["still"]["tracks"] == [1]
    )


def test_the_errors_it_reports_are_the_ones_it_was_given() -> None:
    doc, frames = made_scan(foot_error_m=0.12, heading_error_deg=20.0)
    got = score(doc, frames)
    assert got["people"]["foot_cm"]["all"]["median"] == pytest.approx(12.0, abs=1.0)  # 12 cm along x, all of them
    assert got["people"]["heading_deg"]["median"] == pytest.approx(
        20.0, abs=1.0
    )  # while walking: cross_a walks, the still one does not
    assert got["people"]["heading_deg"]["n"] > 0
    smaller = {
        **doc,
        "objects": [{**o, "height_m": o["height_m"] * 1.1} if not o["ego"] else o for o in doc["objects"]],
    }
    assert score(smaller, frames)["people"]["height_pct"]["median"] == pytest.approx(10.0, abs=0.5)


def test_an_id_that_changes_is_a_switch_a_thing_that_matches_nothing_is_false_and_a_figure_never_found_is_missed() -> (
    None
):
    doc, frames = made_scan(names=("cross_a",))
    walker = doc["objects"][0]
    half = len(walker["samples"]) // 2
    first, second = (
        {**walker, "samples": walker["samples"][:half]},
        {**walker, "id": 1, "samples": walker["samples"][half:]},
    )
    holder = {**doc["objects"][-1], "id": 3}
    nowhere = {
        **walker,
        "id": 2,
        "kind": "person",
        "samples": [{**s, "foot": [50.0, 0.0, 50.0]} for s in walker["samples"][:12]],
    }
    got = score({**doc, "objects": [first, second, nowhere, holder]}, frames)
    assert (
        got["figures"]["cross_a"]["tracks"] == [0, 1]
        and got["figures"]["cross_a"]["switches"] == 1
        and got["ids"]["switches"] == 1
    )
    assert got["false"] == [2] and got["ids"]["false_tracks"] == 1
    assert (
        "still" in got["missed"] or got["figures"]["still"]["expected"] < scoring.EXPECT_FRAMES
    )  # nothing of it was in the file


def test_two_figures_close_together_are_matched_one_to_one_by_the_best_total() -> None:
    a, b = (
        {"name": "a", "kind": "person", "foot": [0.0, 0.0, 0.0]},
        {"name": "b", "kind": "person", "foot": [1.0, 0.0, 0.0]},
    )
    got = scoring.match_frame(
        [(7, "person", np.array([0.4, 0.0, 0.0])), (8, "person", np.array([0.6, 0.0, 0.0]))], [a, b]
    )
    assert {k: v[0] for k, v in got.items()} == {7: "a", 8: "b"}  # not both to the nearer one
    assert scoring.match_frame([(1, "person", np.array([9.0, 0.0, 0.0]))], [a, b]) == {}  # past the gate
    car = {"name": "c", "kind": "car", "foot": [0.0, 0.0, 0.0]}
    assert scoring.match_frame([(1, "person", np.array([0.0, 0.0, 0.0]))], [car]) == {}  # a person is not a car
    assert (
        scoring.match_frame([(1, "truck", np.array([0.0, 2.5, 0.0]))], [car])[1][0] == "c"
    )  # a truck is the car's kind, within its gate
    assert scoring.match_frame([(1, "animal", np.array([0.0, 0.0, 0.0]))], [car, a]) == {}  # no figure is an animal


def test_the_truth_read_from_a_file_is_the_modules_between_its_moments(tmp_path: Path) -> None:
    times = [k / 5 for k in range(100)]
    (tmp_path / "walkers.json").write_text(
        json.dumps({"up": [0, 0, 1], "frames": [walkers.snapshot(t) for t in times]})
    )
    truth = scoring.Truth.file(tmp_path / "walkers.json")
    for t in (3.0, 3.1, 7.45, 19.8):
        mine, theirs = truth.at(t), walkers.snapshot(t)
        assert np.allclose(mine["phone"]["eye"], theirs["phone"]["eye"], atol=0.02)
        for a, b in zip(mine["things"], theirs["things"], strict=True):
            assert (
                a["name"] == b["name"]
                and np.allclose(a["foot"], b["foot"], atol=0.02)
                and np.linalg.norm(a["heading"]) == pytest.approx(1.0)
            )
    assert truth.at(-1.0)["t"] == 0.0 and truth.at(99.0)["t"] == pytest.approx(19.8)  # outside the file: its ends


def test_the_angle_between_headings_is_along_the_ground() -> None:
    assert scoring.angle_deg(np.array([1.0, 0.0, 5.0]), np.array([0.0, 1.0, -3.0])) == pytest.approx(90.0)
    assert scoring.angle_deg(np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])) == pytest.approx(180.0)
    assert scoring.angle_deg(np.zeros(3), np.array([1.0, 0.0, 0.0])) == 180.0  # no heading is as wrong as it can be
    assert scoring.spread([]) == {"n": 0, "median": None, "p90": None} and scoring.spread([1, 2, 3])["median"] == 2.0


def test_the_report_is_a_few_lines_that_name_every_figure() -> None:
    doc, frames = made_scan()
    text = scoring.report(score(doc, frames))
    assert "people" in text and "vehicles" in text and "ego:" in text and all(w.name in text for w in walkers.WALKERS)


# ---- placing under a real scan's depth, with the true masks (``eval/videoscan/place_true.py``) --------------------------------


def test_the_renders_camera_in_poses_json_is_the_ray_casters_camera() -> None:
    import place_true  # noqa: E402  (eval/videoscan/place_true.py)
    import walker_town as wt

    for t in (0.0, 3.3, 11.9):
        eye, forward = walkers.phone(t)
        up = np.cross(np.cross(forward, [0.0, 0.0, 1.0]), forward)
        pose = {
            "position": [float(x) for x in eye],
            "forward": [float(x) for x in forward],
            "up": [float(x) for x in up / np.linalg.norm(up)],
        }
        assert np.allclose(place_true.true_camera(pose), wt.camera(t), atol=1e-9)


def test_the_true_masks_answer_in_the_workers_arrays_for_the_pictures_in_order(tmp_path: Path) -> None:
    import place_true
    import walker_town as wt

    sim = tmp_path
    (sim / "phone").mkdir()
    frames = []
    for i in range(2):
        eye, forward = walkers.phone(i / 5)
        up = np.cross(np.cross(forward, [0.0, 0.0, 1.0]), forward)
        frames.append(
            {
                "t": i / 5,
                "position": [float(x) for x in eye],
                "forward": [float(x) for x in forward],
                "up": [float(x) for x in up / np.linalg.norm(up)],
            }
        )
        z, _, _ = wt.cast(wt.camera(i / 5), 160, 90, i / 5)
        np.save(sim / "phone" / f"{i:04d}.npy", z.astype(np.float32))
    (sim / "poses.json").write_text(json.dumps({"phone": {"size": [160, 90], "hfov": 1.21, "frames": frames}}))
    model = place_true.TrueMasks(sim, [0, 1], (90, 160))
    answer = model(np.zeros((2, 90, 160, 3), np.uint8))
    assert answer["masks"].shape == (2, 90, 160) and set(np.unique(answer["inst_class"])) <= {"person", "car"}
    assert answer["inst_picture"].max() <= 1 and len(answer["inst_picture"]) > 0 and model.at == 2


def holds_over(frames: list[dict[int, float]], spacing_m: float) -> dict[str, list[int]]:
    """Which track holds each of two people (``a`` at 0 and ``b`` at ``spacing_m``, standing) in each of the frames, as
    ``scoring.keep_frame`` pairs them: ``frames`` give each track's x in each."""
    things = [
        {"name": "a", "kind": "person", "foot": [0.0, 0.0, 0.0]},
        {"name": "b", "kind": "person", "foot": [spacing_m, 0.0, 0.0]},
    ]
    holds: dict[int, str] = {}
    held: dict[str, list[int]] = {"a": [], "b": []}
    for at in frames:
        got = scoring.keep_frame([(i, "person", np.array([x, 0.0, 0.0])) for i, x in at.items()], things, holds)
        for track, (name, _) in got.items():
            held[name].append(track)
    return held


def changes(seq: list[int]) -> int:
    return sum(1 for a, b in zip(seq, seq[1:], strict=False) if a != b)


def test_tracks_that_are_all_displaced_the_same_way_by_more_than_the_spacing_do_not_switch() -> None:
    """The crowd a stand-in scan put 1.2 and 1.5 m short of two people 1.2 m apart (the far second one more): the track on the
    first is then nearer the first person than the second's track is, and the nearest-figure match of the frame gives the first
    person to the second's track."""
    spacing = 1.2
    true = {7: 0.0, 8: spacing}
    short = {7: -1.16, 8: spacing - 1.54}
    held = holds_over([true, true, short, short, short], spacing)
    assert set(held["a"]) == {7} and set(held["b"]) <= {8} and changes(held["a"]) == 0 and changes(held["b"]) == 0
    alone = scoring.match_frame([(i, "person", np.array([x, 0.0, 0.0])) for i, x in short.items()], things_of(spacing))
    assert alone[8][0] == "a" and 7 not in alone  # each frame alone: the second track has the first person


def things_of(spacing: float) -> list[dict]:
    return [
        {"name": "a", "kind": "person", "foot": [0.0, 0.0, 0.0]},
        {"name": "b", "kind": "person", "foot": [spacing, 0.0, 0.0]},
    ]


def test_two_tracks_that_really_trade_two_people_are_two_switches() -> None:
    spacing = 3.0  # farther apart than the gate: a track that goes to the other person has left the one it held
    true = {7: 0.0, 8: spacing}
    traded = {7: spacing, 8: 0.0}
    held = holds_over([true, true, traded, traded], spacing)
    assert held["a"] == [7, 7, 8, 8] and held["b"] == [8, 8, 7, 7]
    assert changes(held["a"]) + changes(held["b"]) == 2
    # a track that dies and another that takes over is one switch for the person
    handover = holds_over([{7: 0.0}, {7: 0.0}, {9: 0.0}, {9: 0.0}], spacing)
    assert handover["a"] == [7, 7, 9, 9] and changes(handover["a"]) == 1
