"""What a repair is made of (``ingest.imagined``: ``trust``, ``fill``, ``facts``, ``anchors``), each on numbers made by hand:
which real pixels are kept, the fill without a model, the sentence, the lens a photograph fills. ``test_imagined_request.py``
has them together on a room."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ingest.imagined import anchors, facts, fill, trust


def test_a_hole_takes_the_nearest_known_colours_and_what_is_known_stays() -> None:
    picture = np.zeros((40, 61, 3), np.uint8)  # an odd side: the pyramid's levels do not halve evenly
    picture[:, :30], picture[:, 30:] = (200, 0, 0), (0, 0, 200)
    known = np.zeros((40, 61), bool)
    known[:, 5:10] = known[:, 50:55] = True
    out = fill.spread(picture, known)
    assert np.array_equal(out[known], picture[known])
    assert out[20, 0].tolist() == [200, 0, 0] and out[20, 60].tolist() == [0, 0, 200]
    row = out[20].astype(int)
    assert (np.diff(row[10:50, 0]) <= 1).all() and 40 < row[30, 0] < 160  # and between them one runs into the other
    assert np.array_equal(fill.spread(picture, np.zeros_like(known)), picture)  # nothing known: nothing to spread


def test_the_fill_is_the_sky_above_the_horizon_and_the_ground_below_it() -> None:
    picture = np.full((20, 20, 3), 128, np.uint8)
    known = np.zeros((20, 20), bool)
    picture[8:10, 5:9], picture[12:14, 5:9] = (90, 0, 0), (0, 80, 0)  # a roof above the horizon, some ground below it
    known[8:10, 5:9] = known[12:14, 5:9] = True
    rises = np.zeros((20, 20), bool)
    rises[:10] = True
    sky = np.array([160, 190, 220], np.uint8)
    out = fill.fill(picture, known, rises, sky)
    assert np.array_equal(out[known], picture[known])
    assert (out[rises & ~known] == sky).all() and (out[~rises & ~known] == (0, 80, 0)).all()  # no roof on the ground
    room = fill.fill(picture, known, rises, None)  # indoors: the nearest colour everywhere
    assert room[7, 6, 0] > room[14, 6, 0] and not (room == sky).all(-1).any()


def test_the_horizon_is_where_a_level_camera_looks_and_moves_with_its_pitch() -> None:
    level = anchors.pose(np.zeros(3), np.array([0.0, 0, 1]), np.array([0.0, 1, 0]))
    rises = fill.rises(level, 50.0, (40, 20))
    assert rises[:10].all() and not rises[10:].any()
    down = anchors.pose(np.zeros(3), np.array([0.0, -5 / 50, 1]), np.array([0.0, 1, 0]))  # 5 px at a focal length of 50
    assert fill.rises(down, 50.0, (40, 20))[:5].all() and not fill.rises(down, 50.0, (40, 20))[5:].any()


def frames(sky_rows: int) -> SimpleNamespace:
    """A stand-in for a scan of one level keyframe whose top ``sky_rows`` of 20 meet no mesh."""
    seen = np.full((20, 40), 3.0, np.float32)
    seen[:sky_rows] = np.inf
    picture = np.zeros((40, 80, 3), np.uint8)
    picture[: 2 * sky_rows] = (150, 180, 210)
    axes = (np.array([0.0, 0, 1]), np.array([-1.0, 0, 0]), np.array([0.0, 1, 0]), np.array([1.0, 1.0, 0.5, 0.5]))
    return SimpleNamespace(pictures=[picture], seen=[seen], camera=lambda j: axes)


def test_the_sky_is_what_the_keyframes_see_above_the_horizon_past_the_mesh() -> None:
    scan = frames(8)
    scan.pictures[0][10:16] = (90, 60, 50)  # the roofs under it, which the mesh lacks too
    found = fill.sky_colour(scan)  # type: ignore[arg-type]
    assert found is not None and found.tolist() == [150, 180, 210]
    assert fill.sky_colour(frames(0)) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("seers", "agree", "mover", "level"),
    [
        (3, 0.5, False, trust.KEPT),
        (1, 0.0, False, trust.DOUBTFUL),  # nobody confirms it
        (5, 0.25, False, trust.DOUBTFUL),  # most of the others show another colour
        (3, 1.0, True, trust.GONE),  # a walker on the wall
        (0, 0.0, False, trust.GONE),  # nothing is there
    ],
)
def test_a_real_pixel_is_kept_when_half_of_the_others_agree_and_no_mover_is_there(
    seers: int, agree: float, mover: bool, level: int
) -> None:
    found = trust.Evidence(*(np.array([[value]]) for value in (seers, agree, mover)))
    assert trust.levels(found).tolist() == [[level]]


def test_the_lens_of_a_photograph_is_the_widest_it_fills() -> None:
    landscape = {"fx": 0.75, "fy": 0.75 * 16 / 9, "cx": 0.5, "cy": 0.5}  # square pixels at 16:9
    found = anchors.lens(landscape, (832, 480))
    assert found.focal == pytest.approx(0.75 * 480 * 16 / 9)  # 832 x 480 is narrower than 16:9: the height is filled
    left, top, right, bottom = found.box
    assert (top, bottom) == (0.0, 1.0) and 0 < left < right < 1
    assert (right - left) / (bottom - top) * 16 / 9 == pytest.approx(832 / 480)
    portrait = {"fx": 1.2, "fy": 1.2 * 9 / 16, "cx": 0.5, "cy": 0.5}
    left, top, right, bottom = anchors.lens(portrait, (832, 480)).box
    assert (left, right) == (0.0, 1.0) and 0 < top < bottom < 1  # a portrait one gives a strip of its middle


def test_a_clip_leaves_from_and_returns_to_the_outermost_photograph_that_is_not_crowded() -> None:
    t = np.arange(21.0)  # 20 s: 2 s are looked at on either side
    empty = np.zeros(21)
    assert anchors.ends(t, empty) == (0, 20)
    crowd = empty.copy()
    crowd[[0, 1, 19, 20]] = 0.5, 0.04, 0.3, 0.9  # a back at either end
    assert anchors.ends(t, crowd) == (1, 18)
    assert anchors.ends(t, np.full(21, 0.6)) == (0, 20)  # crowded everywhere: nothing is gained by going in
    assert anchors.ends(np.array([3.0]), np.zeros(1)) == (0, 0)


def test_the_camera_leaves_one_photograph_and_returns_to_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anchors, "EASE", 4)
    up = np.array([0.0, 1, 0])
    stand = np.stack([anchors.pose(np.array([0.0, 2, k]), np.array([0.0, -0.3, 1]), up) for k in range(13)])
    first, last = (anchors.pose(np.array([0.0, 1, z]), np.array([0.1, 0, 1]), up) for z in (3.0, 15.0))
    c2w, focal = anchors.leave_and_return(stand, 300.0, (first, 600.0), (last, 500.0))
    assert np.allclose(c2w[0], first) and np.allclose(c2w[-1], last) and (focal[0], focal[-1]) == (600.0, 500.0)
    assert np.array_equal(c2w[4:9], stand[4:9]) and (focal[4:9] == 300).all()
    assert (np.diff(focal[:5]) < 0).all() and (np.diff(focal[8:]) > 0).all()
    assert all(np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3)) and np.linalg.det(m[:3, :3]) > 0 for m in c2w)


def scan(folder: Path, sky: float | None, things: list[tuple[str, float, int]] | None) -> Path:
    """A moment's facts: the share of its picture that is sky, and its track's ``things`` (class, m/s, times seen)."""
    (folder / "capture").mkdir(parents=True)
    (folder / "capture" / "capture.json").write_text(json.dumps({} if sky is None else {"sky": sky}))
    if things is not None:
        (folder / "track").mkdir()
        listed = [
            {
                "class": name,
                "ego": False,
                "samples": [{"speed": speed, "seen": True}] * seen + [{"speed": 9, "seen": False}],
            }
            for name, speed, seen in things
        ]
        (folder / "track" / "objects.json").write_text(json.dumps({"objects": listed}))
    return folder


def test_the_sentence_names_what_was_found_and_nothing_else(tmp_path: Path) -> None:
    said = "continuing naturally in the same light and style: a photographic, realistic phone video."
    assert facts.prompt(tmp_path / "nothing known") == f"The same place, {said}"
    assert facts.prompt(scan(tmp_path / "room", 0.0, None)) == f"The same place indoors, {said}"
    street = [
        ("car", 0.0, 40), ("car", 0.1, 9), ("bench", 0.0, 5), ("umbrella", 0.0, 50),  # an umbrella is somebody's
        ("person", 0.0, 90), ("dog", 0.0, 90), ("bus", 7.0, 30), ("truck", 0.0, 2),  # who, what passed, a glimpse
    ]  # fmt: skip
    assert (
        facts.prompt(scan(tmp_path / "street", 0.2, street))
        == f"The same place outdoors with a bench and a car, {said}"
    )
    three = scan(tmp_path / "three", None, [("oven", 0, 3), ("chair", 0, 3), ("tv", 0, 3)])
    assert facts.prompt(three) == f"The same place with a chair, an oven and a tv, {said}"


def test_the_smoothstep_ends_are_exact() -> None:
    a = anchors.pose(
        np.zeros(3), np.array([0.0, 0, 1]), np.array([math.sin(0.1), math.cos(0.1), 0])
    )  # a phone held askew
    assert np.allclose(anchors.between(a, np.eye(4), 0.0), a)
