"""``videoscan.objects``: a thing's place, size and colours from a mask, the camera holder, and the file (no models, no video:
made-up cameras, masks and depth)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ingest.videoscan import ids, objects
from ingest.videoscan.objects import Plane, View
from ingest.videoscan.people import Instance

H, W = 360, 640  # the picture, px
FOCAL = W / 2 / math.tan(math.radians(69.4) / 2)  # the town's phone lens
K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]])
GROUND_Y = -1.5  # the floor under a camera at the origin held 1.5 m up (+y is up in a scan)
UP = np.array([0.0, 1.0, 0.0])
FACING_MINUS_Z = np.diag(
    [1.0, -1.0, -1.0]
)  # x right, y down (world -y), forward -z: a scan's first camera looks along -z
REACH_M = 25.0
PIXEL_QUANTUM = (
    1.5  # px: a mask's rows are whole pixels (half a pixel each side) and the bottom is read at a pixel's edge
)


def plane() -> Plane:
    return Plane(np.array([0.0, GROUND_Y, 0.0]), UP)


def view(eye: tuple[float, float, float] = (0.0, 0.0, 0.0), n: int = 0, depth_file: Path | None = None,
         turn: float = 0.0) -> View:  # fmt: skip
    """A camera at ``eye`` looking along -z turned by ``turn`` radians about up."""
    c2w = np.eye(4)
    c, s = math.cos(turn), math.sin(turn)
    c2w[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ FACING_MINUS_Z
    c2w[:3, 3] = eye
    return View(n, n / 10, K, c2w, (H, W), depth_file, (H // 10, W // 10) if depth_file else (0, 0))


def card_mask(v: View, x: float, z: float, tall: float, wide: float) -> np.ndarray:
    """The mask of an upright card ``wide`` wide and ``tall`` tall whose bottom edge middle is on the ground at (x, z)."""
    corners = [(x + sx * wide / 2, GROUND_Y + up * tall, z) for sx in (-1, 1) for up in (0.0, 1.0)]
    seen = [v.project(np.array(c)) for c in corners]
    assert all(s is not None for s in seen)
    us, vs = [s[0] for s in seen], [s[1] for s in seen]  # type: ignore[index]
    rows, cols = np.arange(H) + 0.5, np.arange(W) + 0.5
    return ((rows >= min(vs)) & (rows <= max(vs)))[:, None] & ((cols >= min(us)) & (cols <= max(us)))[None, :]


def contact_of(v: View, x: float, z: float) -> np.ndarray:
    return np.array([x, GROUND_Y, z])


def picture() -> np.ndarray:
    return np.full((H, W, 3), 128, np.uint8)


def drawn(mask: np.ndarray, upper: tuple[int, int, int], lower: tuple[int, int, int]) -> np.ndarray:
    """A picture with the mask's upper half in ``upper`` and its lower half in ``lower`` (the rest grey)."""
    out = picture()
    rows = np.flatnonzero(mask.any(1))
    middle = (rows[0] + rows[-1]) // 2
    out[: middle + 1][mask[: middle + 1]] = upper
    out[middle + 1 :][mask[middle + 1 :]] = lower
    return out


def depth_file(tmp: Path, v: View, card: np.ndarray | None, card_z: float) -> View:
    """``v`` with its depth grid at a tenth of the picture's size: the ground below the horizon, ``card_z`` where the ``card`` mask is."""
    h, w = H // 10, W // 10
    rows = (np.arange(h) + 0.5) * 10
    below = rows > H / 2
    ground = np.where(below, -GROUND_Y * FOCAL / np.maximum(rows - H / 2, 1e-6), 0.0)
    grid = np.tile(ground[:, None], (1, w))
    if card is not None:
        small = card[5::10, 5::10]
        grid = np.where(small, card_z, grid)
    (tmp / "d.f16").write_bytes(grid.astype("<f2").tobytes())
    return View(v.n, v.t, v.K, v.c2w, v.size, tmp / "d.f16", (h, w))


def ray_error_m(distance: float) -> float:
    """What a mask's bottom edge being a pixel and a half off is, on the ground at ``distance`` metres, from a camera 1.5 m up:
    the ground ray's change per pixel is ``distance**2 / (height * focal)``."""
    return PIXEL_QUANTUM * distance**2 / (-GROUND_Y * FOCAL)


@pytest.mark.parametrize(("x", "z"), [(0.0, -4.0), (1.2, -6.0), (-2.0, -8.0), (0.5, -12.0), (-2.0, -4.5)])
def test_a_person_standing_on_the_ground_is_put_where_their_lowest_pixels_ray_meets_it(x: float, z: float) -> None:
    v = view()
    mask = card_mask(v, x, z, 1.72, 0.5)
    seen = objects.place(Instance("person", 0.9, mask), picture(), 0, v, plane(), REACH_M)
    assert seen is not None and "ground" in seen.how and seen.kind == "person"
    away = np.array([x, 0.0, z]) / np.linalg.norm([x, z])
    assert np.allclose(
        seen.centre, contact_of(v, x, z) + objects.PERSON_NEAR_TO_CENTRE_M * away, atol=ray_error_m(abs(z)) + 0.02
    )
    assert seen.centre[1] == pytest.approx(GROUND_Y)  # on the plane
    assert seen.height == pytest.approx(1.72, abs=0.04 + 0.01 * abs(z))
    assert seen.extent_m == pytest.approx(0.5, abs=0.03)
    assert not seen.top_cut and not seen.side_cut


def test_a_camera_that_has_turned_and_moved_puts_the_same_person_in_the_same_place() -> None:
    eye, turn = (1.0, 0.1, -0.5), 0.3
    v = view(eye, turn=turn)
    target = np.array([3.0, GROUND_Y, -7.0])
    local = v.c2w[:3, :3].T @ (target - v.eye)  # in the camera: x right, y down, z forward
    corners = [target + up * 1.7 * UP + s * 0.25 * v.c2w[:3, 0] for up in (0, 1) for s in (-1, 1)]
    seen_at = [v.project(c) for c in corners]
    assert local[2] > 0 and all(s is not None for s in seen_at)
    rows, cols = np.arange(H) + 0.5, np.arange(W) + 0.5
    us, vs = [s[0] for s in seen_at], [s[1] for s in seen_at]  # type: ignore[index]
    mask = ((rows >= min(vs)) & (rows <= max(vs)))[:, None] & ((cols >= min(us)) & (cols <= max(us)))[None, :]
    seen = objects.place(
        Instance("person", 0.9, mask), picture(), 3, v, Plane(np.array([0.0, GROUND_Y, 0.0]), UP), REACH_M
    )
    assert seen is not None
    assert np.linalg.norm(seen.centre - target) < objects.PERSON_NEAR_TO_CENTRE_M + ray_error_m(local[2]) + 0.03


def test_a_person_whose_feet_are_out_of_the_picture_is_put_by_the_depth_of_their_lower_part(tmp_path: Path) -> None:
    v = view()
    z = -2.8  # as near as the man who walks just ahead
    mask = card_mask(v, 0.2, z, 1.78, 0.5)
    assert mask[-1].any()  # the card's bottom is below the picture
    with_depth = depth_file(tmp_path, v, mask, -z)
    seen = objects.place(Instance("person", 0.9, mask), picture(), 0, with_depth, plane(), REACH_M)
    assert seen is not None and seen.how == "depth" and seen.top_cut is False
    # the depth is the card's, so the lower part's place dropped onto the plane is the card's foot, a little behind it
    away = np.array([0.2, 0.0, z]) / np.linalg.norm([0.2, z])
    assert np.allclose(seen.centre, contact_of(v, 0.2, z) + objects.PERSON_NEAR_TO_CENTRE_M * away, atol=0.1)
    # with no depth the same mask cannot be placed
    assert objects.place(Instance("person", 0.9, mask), picture(), 0, v, plane(), REACH_M) is None


def test_what_cannot_be_placed_is_discarded() -> None:
    v = view()
    ok = card_mask(v, 0.0, -5.0, 1.7, 0.5)
    assert objects.place(Instance("person", 0.9, ok), picture(), 0, v, plane(), REACH_M) is not None
    specks = np.zeros((H, W), bool)
    specks[100:105, 100:105] = True
    assert objects.place(Instance("person", 0.9, specks), picture(), 0, v, plane(), REACH_M) is None  # too small
    assert (
        objects.place(Instance("person", 0.1, ok), picture(), 0, v, plane(), REACH_M) is None
    )  # under a person's score
    assert objects.place(Instance("car", 0.4, ok), picture(), 0, v, plane(), REACH_M) is None  # under a thing's score
    assert objects.place(Instance("person", 0.9, ok), picture(), 0, v, plane(), 4.0) is None  # past the scan's reach
    giant = card_mask(v, 0.0, -20.0, 5.0, 0.5)  # a person 5 m tall is a model's error, not a person
    assert objects.place(Instance("person", 0.9, giant), picture(), 0, v, plane(), REACH_M) is None
    under = Plane(np.array([0.0, 1.0, 0.0]), UP)  # a plane over the camera's head: the ray does not go down to it
    assert objects.place(Instance("person", 0.9, ok), picture(), 0, v, under, REACH_M) is None
    above_the_horizon = np.zeros((H, W), bool)
    above_the_horizon[20:100, 300:340] = True  # lowest pixel above the horizon: its ray never reaches the floor
    assert objects.place(Instance("person", 0.9, above_the_horizon), picture(), 0, v, plane(), REACH_M) is None


def test_a_camera_that_looks_away_from_a_figure_does_not_see_it_through_its_own_back() -> None:
    v = view()
    assert v.project(np.array([0.0, GROUND_Y, 5.0])) is None  # a place behind the camera has no picture coordinates


def test_a_car_is_placed_by_its_nearest_ground_and_given_its_classes_size() -> None:
    v = view()
    mask = card_mask(v, 1.0, -9.0, 1.45, 1.8)
    seen = objects.place(Instance("car", 0.9, mask), picture(), 0, v, plane(), REACH_M)
    assert seen is not None and seen.kind == "car"
    away = np.array([1.0, 0.0, -9.0]) / np.linalg.norm([1.0, 9.0])
    assert np.allclose(
        seen.centre,
        contact_of(v, 1.0, -9.0) + objects.TYPICAL["car"].near_to_centre * away,
        atol=ray_error_m(9.0) + 0.03,
    )
    assert seen.height == pytest.approx(1.45, abs=0.06)
    assert (
        objects.TYPICAL["car"].width == 1.8 and objects.TYPICAL["car"].length == 4.5
    )  # a vehicle's size is its class's
    assert objects.TYPICAL["car"].centre_sd == pytest.approx(
        4.5 / math.sqrt(12)
    )  # and its middle is only known to within its length


def test_the_kinds_are_the_models_classes() -> None:
    assert [objects.kind_of(c) for c in ("person", "car", "bicycle", "motorcycle", "bus", "truck")] == [
        "person", "car", "bicycle", "motorcycle", "bus", "truck",
    ]  # fmt: skip
    assert (
        objects.kind_of("dog") == "animal"
        and objects.kind_of("horse") == "animal"
        and objects.kind_of("bird") == "animal"
    )
    assert objects.kind_of("chair") == "other" and objects.kind_of("suitcase") == "other"
    assert set(objects.KINDS.values()) | {"animal", "other"} == set(objects.TYPICAL)


def test_a_things_colours_are_the_medians_of_its_upper_and_lower_halves() -> None:
    v = view()
    mask = card_mask(v, 0.0, -5.0, 1.7, 0.5)
    seen = objects.place(
        Instance("person", 0.9, mask), drawn(mask, (200, 40, 40), (30, 50, 130)), 0, v, plane(), REACH_M
    )
    assert seen is not None
    assert seen.upper is not None and seen.lower is not None
    assert np.allclose(seen.upper, (200, 40, 40), atol=1) and np.allclose(seen.lower, (30, 50, 130), atol=1)
    car = objects.place(
        Instance("car", 0.9, card_mask(v, 0, -9, 1.45, 1.8)),
        drawn(card_mask(v, 0, -9, 1.45, 1.8), (190, 40, 40), (10, 10, 10)),
        0,
        v,
        plane(),
        REACH_M,
    )
    assert car is not None and car.lower is None and car.upper is not None  # a vehicle has one colour: its paint


def test_the_heading_is_the_velocitys_when_walking_else_the_last_else_facing_the_camera() -> None:
    facing = np.array([0.0, -1.0])
    walking = objects.WALKING_MPS * 3
    assert objects.heading_in_plane(np.array([walking, 0.0]), walking, None, facing).tolist() == [1.0, 0.0]
    last = np.array([0.0, 1.0])
    assert objects.heading_in_plane(np.array([0.1, 0.0]), 0.1, last, facing).tolist() == [
        0.0,
        1.0,
    ]  # slow: the last one
    assert objects.heading_in_plane(np.array([0.1, 0.0]), 0.1, None, facing).tolist() == [
        0.0,
        -1.0,
    ]  # none yet: facing it
    assert objects.heading_in_plane(np.array([0.0, 0.0]), objects.WALKING_MPS, None, facing).tolist() == [
        0.0,
        -1.0,
    ]  # not over


def ego_views(eye_height: float, speed: float, count: int = 40, bounce: float = 0.02) -> list[View]:
    """A camera held ``eye_height`` above the floor moving along +x at ``speed`` m/s at 10 frames a second, bouncing a little."""
    out = []
    for k in range(count):
        eye = (speed * k / 10, GROUND_Y + eye_height + bounce * math.sin(2 * math.pi * 1.9 * k / 10), 0.0)
        out.append(view(eye, n=k, turn=-math.pi / 2))  # looking along +x
    return out


def test_the_camera_holder_stands_under_the_camera_with_the_stature_its_height_implies() -> None:
    holder = objects.ego(ego_views(1.5, 1.3), plane(), 10.0)
    assert holder["ego"] is True and holder["kind"] == "person" and holder["class"] == "person"
    assert holder["height_m"] == pytest.approx(
        1.5 / objects.EYE_TO_STATURE, abs=0.01
    )  # the camera at the eyes, the stature over it
    assert holder["width_m"] == pytest.approx(objects.SHOULDER_OVER_STATURE * holder["height_m"], abs=0.01)
    assert holder["length_m"] is None and holder["colours"] == {"upper": None, "lower": None}
    first, last = holder["samples"][0], holder["samples"][-1]
    assert first["foot"][1] == pytest.approx(GROUND_Y) and last["foot"][0] == pytest.approx(
        1.3 * 3.9, abs=0.05
    )  # under the camera
    assert last["foot"][2] == pytest.approx(0.0)
    assert all(s["seen"] and s["score"] == 1.0 and s["foot_from"] == "camera" for s in holder["samples"])
    mid = holder["samples"][20]
    assert mid["heading"] == pytest.approx([1.0, 0.0, 0.0], abs=0.02) and mid["speed"] == pytest.approx(
        1.3, abs=0.1
    )  # smoothed walk


def test_a_camera_held_lower_gives_a_smaller_stature_and_the_constant_is_kept() -> None:
    # a phone held at the chest, 1.25 m up: the file says the holder is 1.25 / 0.936 = 1.34 m tall, as the module says it will
    low = objects.ego(ego_views(1.25, 1.3), plane(), 10.0)
    assert low["height_m"] == pytest.approx(1.25 / objects.EYE_TO_STATURE, abs=0.01)
    assert low["height_m"] < objects.ego(ego_views(1.5, 1.3), plane(), 10.0)["height_m"]
    assert objects.EYE_TO_STATURE == 0.936


def test_a_camera_that_stands_still_faces_where_it_looks() -> None:
    holder = objects.ego(ego_views(1.5, 0.0), plane(), 10.0)
    assert {tuple(s["heading"]) for s in holder["samples"]} == {
        (1.0, 0.0, 0.0)
    }  # no walk: the way the camera looks, level
    assert max(s["speed"] for s in holder["samples"]) < objects.WALKING_MPS


def test_the_ground_is_the_recorded_height_or_the_floor_of_the_depth(tmp_path: Path) -> None:
    flat = depth_file(tmp_path, view(), None, 0.0)
    assert objects.ground_plane([flat], recorded=-1.2).point.tolist() == [0.0, -1.2, 0.0]  # recorded: no new fit
    found = objects.ground_plane([flat])  # none recorded: the floor of the depth
    assert (
        found is not None
        and found.point[1] == pytest.approx(GROUND_Y, abs=objects.FLOOR_BIN_M)
        and found.up.tolist() == [0, 1, 0]
    )
    no_depth = View(0, 0.0, K, view().c2w, (H, W))
    assert objects.ground_plane([no_depth]) is None
    assert (
        objects.ground_plane([no_depth], recorded=float("nan")) is None
    )  # a recorded height that is not a number is none
    assert objects.recorded_ground({"mesh": {"ground": {"height": -1.43}}}) == -1.43
    for scene in (
        {},
        {"mesh": None},
        {"mesh": {"ground": None}},
        {"mesh": {"ground": {"height": "x"}}},
        {"mesh": {"ground": {"height": True}}},
    ):
        assert objects.recorded_ground(scene) is None


# ---- the file --------------------------------------------------------------------------------------------------------------

KINDS = {"person", "car", "bicycle", "motorcycle", "bus", "truck", "animal", "other"}
FOOT_FROM = {"ground", "depth", "stature", "predicted", "camera"}


def number(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def colour(c: object) -> bool:
    return isinstance(c, list) and len(c) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in c)


def problems(doc: dict, frames: dict | None = None) -> list[str]:
    """Everything wrong with an ``objects.json`` (its document), field by field, against the contract in docs/live.md; the track's
    ``frames.json`` too, where given (the sample times are its frames')."""
    bad: list[str] = []
    if list(doc) != ["version", "stage", "fps", "up", "ground", "objects"]:
        bad.append(f"keys {list(doc)}")
    if doc.get("version") != 1 or doc.get("stage") != "objects":
        bad.append("version or stage")
    if not number(doc.get("fps")) or doc["fps"] <= 0:
        bad.append("fps")
    up = np.array(doc.get("up", [0, 0, 0]), float)
    if up.shape != (3,) or not np.isclose(np.linalg.norm(up), 1.0, atol=1e-5):
        bad.append("up is not a unit vector")
    ground = doc.get("ground", {})
    if list(ground) != ["point", "normal"] or len(ground["point"]) != 3 or not all(number(v) for v in ground["point"]):
        bad.append("ground")
    elif not np.allclose(ground["normal"], doc["up"], atol=1e-5):
        bad.append("the ground's normal is not up")
    ids = [o.get("id") for o in doc.get("objects", [])]
    if ids != list(range(objects.FIRST_ID, objects.FIRST_ID + len(ids))):
        bad.append(f"ids {ids}")
    if sum(1 for o in doc["objects"] if o.get("ego")) != 1:
        bad.append("not exactly one ego")
    times = None if frames is None else {round(f["t"], 6) for f in frames["frames"]}
    for o in doc["objects"]:
        name = f"object {o.get('id')}"
        if sorted(o) != sorted(
            ["id", "kind", "class", "ego", "height_m", "height_from", "width_m", "length_m", "colours", "samples"]
        ):
            bad.append(f"{name}: keys {sorted(o)}")
            continue
        if (
            o["kind"] not in KINDS
            or not isinstance(o["class"], str)
            or not o["class"]
            or not isinstance(o["ego"], bool)
        ):
            bad.append(f"{name}: kind, class or ego")
        if o["ego"] and (o["kind"] != "person" or o["class"] != "person"):
            bad.append(f"{name}: an ego who is not a person")
        if (
            not number(o["height_m"])
            or not 0.05 < o["height_m"] < 5
            or not number(o["width_m"])
            or not 0.05 < o["width_m"] < 15
        ):
            bad.append(f"{name}: height_m or width_m")
        vehicle = o["kind"] in {"car", "truck", "bus"}
        if (
            vehicle
            and not (number(o["length_m"]) and o["length_m"] > 0)
            or o["kind"] == "person"
            and o["length_m"] is not None
        ):
            bad.append(f"{name}: length_m")
        c = o["colours"]
        if list(c) != ["upper", "lower"] or (
            o["kind"] == "person" and not o["ego"] and not (colour(c["upper"]) and colour(c["lower"]))
        ):
            bad.append(f"{name}: colours {c}")
        if o["kind"] != "person" and c["lower"] is not None or c["upper"] is not None and not colour(c["upper"]):
            bad.append(f"{name}: colours {c}")
        if o["height_from"] not in ("measured", "prior", "camera"):
            bad.append(f"{name}: height_from {o['height_from']}")
        samples = o["samples"]
        if not samples or not samples[0]["seen"] or not samples[-1]["seen"]:
            bad.append(f"{name}: a track starts and ends on a sighting")
        last_t = -1.0
        for s in samples:
            if list(s) != ["t", "foot", "heading", "speed", "seen", "score", "foot_from", "cut", "range_sd"]:
                bad.append(f"{name}: sample keys {list(s)}")
                break
            if not number(s["t"]) or s["t"] <= last_t or (times is not None and round(s["t"], 6) not in times):
                bad.append(f"{name}: t {s['t']}")
            last_t = s["t"]
            foot, heading = np.array(s["foot"], float), np.array(s["heading"], float)
            if foot.shape != (3,) or not np.isfinite(foot).all() or abs((foot - ground["point"]) @ up) > 2e-3:
                bad.append(f"{name}: foot {s['foot']} is not on the ground")
            if heading.shape != (3,) or abs(np.linalg.norm(heading) - 1) > 2e-3 or abs(heading @ up) > 2e-3:
                bad.append(f"{name}: heading {s['heading']} is not a unit vector in the ground plane")
            if (
                not number(s["speed"])
                or s["speed"] < 0
                or not isinstance(s["seen"], bool)
                or not number(s["score"])
                or not 0 <= s["score"] <= 1
            ):
                bad.append(f"{name}: speed, seen or score")
            if (
                not (set(s["foot_from"].split("+")) <= FOOT_FROM)
                or not set(s["cut"].split("+")) <= {"", "bottom", "top", "side"}
                or (s["seen"] and s["foot_from"] == "predicted")
                or (not s["seen"] and s["foot_from"] != "predicted")
            ):
                bad.append(f"{name}: foot_from {s['foot_from']}")
        if frames is not None and times is not None:
            ts = [round(s["t"], 6) for s in samples]
            every = sorted(t for t in times if ts[0] <= t <= ts[-1])
            if ts != every:
                bad.append(f"{name}: not one sample per frame from its first to its last")
    return bad


def test_a_document_is_the_followed_things_by_when_they_appeared_and_the_holder_last() -> None:
    views = ego_views(1.5, 1.3)
    holder = objects.ego(views, plane(), 10.0)
    sample = {
        "t": 0.0,
        "foot": [0.0, GROUND_Y, -5.0],
        "heading": [0.0, 0.0, 1.0],
        "speed": 0.0,
        "seen": True,
        "score": 0.9,
        "foot_from": "ground",
        "cut": "",
        "range_sd": 0.1,
    }
    thing = {
        "kind": "car", "class": "car", "ego": False, "height_m": 1.45, "height_from": "measured", "width_m": 1.8, "length_m": 4.5,
        "colours": {"upper": [10, 20, 30], "lower": None}, "samples": [sample],
    }  # fmt: skip
    earlier = {**thing, "samples": [{**sample, "t": 0.5}]}
    doc = objects.document(10.0, plane(), [earlier, {**thing, "samples": [{**sample, "t": 0.2}]}], holder)
    assert [o["id"] for o in doc["objects"]] == [
        1,
        2,
        3,
    ]  # from 1: a frame's ids file holds an id as its own byte, 0 being none
    assert [o["samples"][0]["t"] for o in doc["objects"][:2]] == [0.2, 0.5] and doc["objects"][2]["ego"] is True
    assert doc["up"] == [0.0, 1.0, 0.0] and doc["ground"] == {"point": [0.0, GROUND_Y, 0.0], "normal": [0.0, 1.0, 0.0]}
    assert [p for p in problems(doc) if "frame" not in p] == []


def test_writing_lists_the_file_in_the_index_and_removing_takes_it_out(tmp_path: Path) -> None:
    index = {"version": 1, "stage": "track", "fps": 10, "history_s": 2.0, "frames": [{"index": 0}]}
    (tmp_path / "frames.json").write_text(json.dumps(index))
    holder = objects.ego(ego_views(1.5, 1.3, 5), plane(), 10.0)
    objects.write(tmp_path, objects.document(10.0, plane(), [], holder))
    listed = json.loads((tmp_path / "frames.json").read_text())
    assert (
        list(listed) == ["version", "stage", "fps", "history_s", "frames", "objects"]
        and listed["objects"] == "objects.json"
    )
    assert listed["frames"] == index["frames"]  # nothing else in the index changed
    assert json.loads((tmp_path / "objects.json").read_text())["stage"] == "objects"
    objects.remove(tmp_path)
    assert json.loads((tmp_path / "frames.json").read_text()) == index and not (tmp_path / "objects.json").exists()
    objects.remove(tmp_path)  # nothing to remove is not an error
    objects.remove(tmp_path / "nowhere")


def test_a_frames_ids_file_is_listed_on_its_own_line_and_goes_with_the_objects(tmp_path: Path) -> None:
    frames = [{"index": k, "key": f"f{k:06d}"} for k in range(3)]
    index = {"version": 1, "stage": "track", "fps": 10, "history_s": 2.0, "frames": frames}
    (tmp_path / "frames.json").write_text(json.dumps(index))
    line = ids.write(tmp_path, "f000001", np.array([[0, 1, 1], [255, 0, 2]], np.uint8))
    assert line == {"file": "f000001.id8", "w": 3, "h": 2}
    assert (tmp_path / "f000001.id8").read_bytes() == bytes([0, 1, 1, 255, 0, 2])  # a byte a pixel, row-major
    holder = objects.ego(ego_views(1.5, 1.3, 5), plane(), 10.0)
    objects.write(tmp_path, objects.document(10.0, plane(), [], holder), {"f000001": line})
    listed = json.loads((tmp_path / "frames.json").read_text())
    assert [f.get("ids") for f in listed["frames"]] == [
        None,
        line,
        None,
    ]  # only the frame that has one; version stays 1
    assert listed["version"] == 1
    (tmp_path / "f000009.id8").write_bytes(b"\x00")  # one an earlier run left and no line names
    objects.remove(tmp_path)
    assert json.loads((tmp_path / "frames.json").read_text()) == index and not list(tmp_path.glob("*.id8"))


def test_the_ids_are_the_followed_things_nearest_on_top_and_255_only_where_the_frames_mask_is() -> None:
    moving = np.zeros((6, 8), bool)  # the track's grid: 6 rows of 8
    moving[1:5, 1:4] = True  # two walkers the person model found, and the rim the mask was grown by
    moving[1:3, 6:8] = True  # a mover nobody found
    far, near = (
        np.zeros((12, 16), bool),
        np.zeros((12, 16), bool),
    )  # the instances, at the picture's size (twice the grid)
    far[4:10, 2:8] = True  # grid rows 2 to 4, columns 1 to 3
    near[2:10, 2:4] = True  # grid rows 1 to 4, column 1: in front of the far one
    parked = np.zeros((12, 16), bool)
    parked[10:12, 10:16] = True  # a thing in no mover's pixel (a parked car)
    painted = ids.paint([far, near, parked], [9.0, 3.0, 12.0], moving)
    assert (
        painted[3, 1] == 2 and painted[3, 3] == 1
    )  # where the two overlap, the nearer's (number 2); else each its own
    assert painted[1, 6] == ids.OTHER and painted[0, 0] == ids.NONE and painted[5, 6] == 3
    got = ids.final(painted, {1: 5, 2: 7, 3: 300}, moving)
    assert (got[3, 1], got[3, 3], got[1, 6], got[0, 0]) == (7, 5, ids.OTHER, ids.NONE)
    assert got[5, 6] == ids.NONE  # an id past a byte: 255 in the frame's mask, none out of it
    assert not ((got == ids.OTHER) & ~moving).any()  # 255 only where the frame's mask is set
    unfollowed = ids.final(painted, {2: 7}, moving)  # the far one was never followed: a masked pixel of no thing
    assert (unfollowed[3, 3], unfollowed[3, 1]) == (ids.OTHER, 7)


def test_the_constants_say_where_they_come_from() -> None:
    assert objects.WALKING_MPS == 0.4 and objects.OBJECT_SCORE > objects.PEOPLE_SCORE
    assert 0.9 < objects.EYE_TO_STATURE < 0.95  # Drillis and Contini: the eyes are at 0.936 of the stature
    assert objects.PERSON_NEAR_TO_CENTRE_M == pytest.approx(0.5 * 0.152 * 1.70)  # noqa: SIM300
    assert all(t.height[0] < t.height[1] for t in objects.TYPICAL.values())
    assert {t.group for t in objects.TYPICAL.values()} >= {
        "person",
        "vehicle",
        "bicycle",
        "motorcycle",
        "animal",
        "other",
    }


# ---- cut masks, fused ranges, births, the speed that is told (S20c) ---------------------------------------------------------


def test_a_mask_cut_by_the_pictures_bottom_has_no_ground_range_no_height_and_cannot_start_a_track(
    tmp_path: Path,
) -> None:
    close = card_mask(view(), 0.0, -1.0, 1.7, 0.5)  # the feet are out of the picture's bottom
    v = depth_file(tmp_path, view(), close, 1.0)
    seen = objects.place(Instance("person", 0.9, close), picture(), 0, v, plane(), REACH_M)
    assert seen is not None and seen.bottom_cut and seen.how == "depth"
    assert math.isnan(seen.height) and not seen.whole and not objects.as_place(seen).start
    v = view()
    ok = objects.place(Instance("person", 0.9, card_mask(v, 0.0, -5.0, 1.7, 0.5)), picture(), 0, v, plane(), REACH_M)
    assert ok is not None and ok.whole and "ground" in ok.how and "stature" in ok.how and objects.as_place(ok).start
    assert ok.height == pytest.approx(1.7, abs=0.05) and ok.cut == ""


def test_a_mask_whose_lowest_part_is_another_instance_is_cut_at_the_bottom(tmp_path: Path) -> None:
    behind = card_mask(view(), 0.0, -8.0, 1.7, 0.5)
    v = depth_file(tmp_path, view(), behind, 8.0)
    rows = np.flatnonzero(behind.any(1))
    in_front = np.zeros((H, W), bool)
    in_front[rows[-1] - 30 : rows[-1] + 40, :] = behind.any(0)[None, :] | True
    in_front &= ~behind
    alone = objects.place(Instance("person", 0.9, behind), picture(), 0, v, plane(), REACH_M)
    hidden = objects.place(Instance("person", 0.9, behind), picture(), 0, v, plane(), REACH_M, in_front)
    assert alone is not None and alone.whole
    assert hidden is not None and hidden.bottom_cut and not objects.as_place(hidden).start
    assert "ground" not in hidden.how


def test_the_ranges_are_fused_by_their_variances_and_one_that_disagrees_is_left_out() -> None:
    e = objects.Estimate
    r, sd, used = objects.fuse([e("ground", 10.0, 0.1), e("depth", 10.5, 0.5)])
    assert r == pytest.approx((10.0 / 0.01 + 10.5 / 0.25) / (1 / 0.01 + 1 / 0.25)) and sd < 0.1 and len(used) == 2
    r, sd, used = objects.fuse([e("ground", 10.0, 0.1), e("depth", 14.0, 0.3)])  # 4 m apart: not one place
    assert [u.name for u in used] == ["ground"] and r == 10.0
    assert objects.fuse([]) is None


def test_a_frames_depth_scale_is_read_from_the_floor_the_masks_do_not_cover(tmp_path: Path) -> None:
    v = depth_file(tmp_path, view(), None, 0.0)
    assert objects.depth_scale(v, plane(), v.depth(), None) == pytest.approx(1.0, abs=0.02)
    half = v.depth() * 0.7  # a depth map that is a third too short
    assert objects.depth_scale(v, plane(), half, None) == pytest.approx(1 / 0.7, abs=0.03)
    assert objects.depth_scale(v, plane(), np.zeros_like(half), None) is None  # no floor to read it from


def test_a_speed_is_told_only_when_the_tracks_own_error_allows_and_else_it_is_zero_facing_the_camera() -> None:
    views = {n: view(n=n) for n in range(6)}
    pl = plane()
    steps = []
    state = np.array([[0.0, -5.0, 1.0, 0.0]] * 6)
    from ingest.videoscan.follow import Followed, Place

    seen = objects.Seen(
        0, "person", "person", 0.9, np.zeros(3), np.zeros(2), 1.7, 0.5, False, False, False, "ground", None, None, None, (0, 1, 0, 1),
        None, 100, np.eye(2),
    )  # fmt: skip
    places = [Place("person", np.zeros(2), np.eye(2), 0.35, seen) for _ in range(6)]
    unsure = Followed(np.arange(6), state, np.ones(6, bool), places, np.full(6, 0.5))
    thing = objects.thing(unsure, pl, views, 10.0)
    assert all(s["speed"] == 0.0 for s in thing["samples"])
    sure = Followed(np.arange(6), state, np.ones(6, bool), places, np.full(6, 0.05))
    assert all(s["speed"] == pytest.approx(1.0) for s in objects.thing(sure, pl, views, 10.0)["samples"])
    steps.clear()


def test_a_height_is_measured_only_from_at_least_three_whole_sightings() -> None:
    from ingest.videoscan.follow import Followed, Place

    def followed(whole: int) -> Followed:
        seens = [
            objects.Seen(
                0, "person", "person", 0.9, np.zeros(3), np.zeros(2), 1.8 if k < whole else float("nan"), 0.5, False, False, k >= whole,
                "ground", None, None, None, (0, 1, 0, 1), None, 100, np.eye(2),
            )
            for k in range(4)
        ]  # fmt: skip
        places = [Place("person", np.zeros(2), np.eye(2), 0.35, s) for s in seens]
        return Followed(np.arange(4), np.zeros((4, 4)), np.ones(4, bool), places, np.zeros(4))

    views = {n: view(n=n) for n in range(4)}
    assert objects.thing(followed(3), plane(), views, 10.0)["height_from"] == "measured"
    two = objects.thing(followed(2), plane(), views, 10.0)
    assert two["height_from"] == "prior" and two["height_m"] == round(objects.STATURE_M, 3)
