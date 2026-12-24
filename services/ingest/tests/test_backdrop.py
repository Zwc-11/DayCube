"""The backdrop of a video's scan (``ingest.splat.backdrop``): the sky's colours by elevation and none indoors, the ground's map where
the frames saw ground, spread past it and one colour at its edge, what movers do not do to either, and how it is made once, for a new
scan and for an old one, and never at a scan's cost. The scene is ``test_splat``'s: a checkered ground and a wall under a plain sky."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ingest.phone.importer import import_phone
from ingest.splat import backdrop, dataset
from ingest.vault import Vault, read_json
from test_splat import GROUND_Y, make_model_capture, with_movers

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

SKY = np.array([140, 180, 230])  # ``test_splat._texture``'s
GROUND = np.array([135, 130, 170])  # its ground's mean: a checker of 60 and 210 red, and so on
CODEC = 6  # levels a flat colour may move through the video's and the map's encoding


def capture(folder: Path, sky: float | None = 0.3) -> Path:
    """The model's capture with its share of sky (None: it does not say)."""
    made = make_model_capture(folder)
    if sky is not None:
        info = json.loads((made / "capture.json").read_text())
        (made / "capture.json").write_text(json.dumps(info | {"sky": sky}))
    return made


def scan(vault: Vault, made: Path) -> Path:
    import_phone(vault, [made], transcribe=False, say=lambda _: None)
    return next(vault.root.glob("*/moments/mo_scan_*"))


def test_the_sky_is_what_the_pictures_show_over_the_horizon(tmp_path: Path) -> None:
    made = capture(tmp_path / "walk")
    seen = backdrop.above(backdrop.read(made, made / "rgb.mp4"), outdoors=True)
    stops = seen["sky"]
    assert seen["room"] is None and stops is not None and [s["deg"] for s in stops] == list(backdrop.STOPS_DEG)
    for stop in stops:  # up to the zenith, which no picture shows
        assert np.abs(np.array(stop["rgb"]) - SKY).max() <= CODEC


def test_a_far_house_that_the_scan_does_not_trust_is_not_the_sky(tmp_path: Path) -> None:
    """Most of what is not trusted over the horizon is a house with windows; the sky is what is plain."""
    made = capture(tmp_path / "walk")
    frames = backdrop.read(made, made / "rgb.mp4")
    colour = frames.colour.copy()
    house = np.where(np.indices(colour.shape[1:3]).sum(0)[..., None] % 6 < 3, 90, 200).astype(np.uint8)
    colour[:, :, colour.shape[2] // 4 :] = house[:, colour.shape[2] // 4 :]
    stops = backdrop.above(replace(frames, colour=colour), outdoors=True)["sky"]
    assert stops is not None and all(np.abs(np.array(s["rgb"]) - SKY).max() <= CODEC for s in stops)
    colour[:] = house  # no sky at all: the tone of the street
    seen = backdrop.above(replace(frames, colour=colour), outdoors=True)
    assert seen["sky"] is None and seen["room"] is not None


def test_a_stop_that_few_pixels_look_at_has_the_nearest_ones_colour_and_too_few_make_no_sky() -> None:
    low, high = np.full(1000, 2.0), np.full(1000, 21.0)
    colour = np.repeat([[200, 210, 220], [170, 190, 210]], 1000, 0)
    stops = backdrop.ramp(np.concatenate([low, high, [70.0]]), np.concatenate([colour, [[255, 0, 0]]]))
    assert stops is not None
    assert [s["rgb"] for s in stops] == [[200, 210, 220]] * 3 + [[170, 190, 210]] * 5
    assert backdrop.ramp(low[:10], colour[:10]) is None


def test_trees_on_the_horizon_that_are_as_plain_as_the_dusk_are_not_its_colour() -> None:
    elevation = np.concatenate([np.full(5000, 12.0), np.full(3000, 1.0), np.full(1000, 1.0)])
    colour = np.repeat([[80, 88, 92], [20, 19, 13], [62, 66, 70]], [5000, 3000, 1000], 0).astype(np.uint8)
    stops = backdrop.ramp(elevation, colour)
    assert stops is not None and [s["rgb"] for s in stops[:3]] == [[62, 66, 70], [80, 88, 92], [80, 88, 92]]


def test_the_ground_is_the_colour_seen_spread_past_it_and_one_colour_at_the_edge(tmp_path: Path) -> None:
    made = capture(tmp_path / "walk")
    frames = backdrop.read(made, made / "rgb.mp4")
    plane = backdrop.height(frames)
    assert plane == pytest.approx(GROUND_Y, abs=backdrop.LEVEL_M)
    place, colour = backdrop.floor(frames, GROUND_Y)
    assert len(place) > 10_000 and place[:, 1].max() < 0  # the ground ahead of a camera that walks from z = 0 along -z
    picture, low, high = backdrop.lay(place, colour)
    past = np.concatenate([place.min(0) - low, high - place.max(0)])  # how far the map goes beyond what was seen
    assert past.min() > backdrop.MARGIN_M - 1e-6
    assert np.abs(picture.astype(float).mean((0, 1)) - GROUND).max() < 12
    edge = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]]).astype(int)
    assert np.ptp(edge, 0).max() <= CODEC  # past the map's edge the viewer draws one colour


def test_the_map_has_each_colour_where_it_was_seen() -> None:
    """Row 0 is the least z, column 0 the least x: red ground at small x and z, blue at large."""
    there = np.stack(np.meshgrid(np.arange(0, 4, 0.1), np.arange(0, 4, 0.1)), -1).reshape(-1, 2)
    place = np.concatenate([there, there + [20, 0], there + [0, 20]])
    colour = np.repeat([[200, 0, 0], [0, 200, 0], [0, 0, 200]], len(there), 0).astype(np.uint8)
    picture, low, high = backdrop.lay(place, colour)
    cell = (high - low) / backdrop.CELLS
    for x, z, channel in ((2, 2, 0), (22, 2, 1), (2, 22, 2)):
        column, row = ((np.array([x, z]) - low) / cell).astype(int)
        assert picture[row, column].argmax() == channel and picture[row, column].max() > 180


def test_what_moves_colours_neither_the_sky_nor_the_ground(tmp_path: Path) -> None:
    made = capture(tmp_path / "walk")
    whole = backdrop.read(made, made / "rgb.mp4")
    with_movers(made, {k: (slice(0, 180), slice(0, 200)) for k in range(18)})  # five eighths of every picture
    masked = backdrop.read(made, made / "rgb.mp4")
    assert masked.moving[:, :, : 200 // backdrop.STEP].all() and not masked.moving[:, :, 200 // backdrop.STEP :].any()
    assert len(backdrop.floor(masked, GROUND_Y)[0]) < 0.6 * len(backdrop.floor(whole, GROUND_Y)[0])
    red = masked.colour.copy()
    red[masked.moving] = [255, 0, 0]
    assert backdrop.above(replace(masked, colour=red), True) == backdrop.above(masked, True)


def test_a_scan_gets_its_files_and_its_entry_once(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = scan(vault, capture(tmp_path / "drop" / "walk"))
    lines: list[str] = []
    entry = backdrop.make(vault, moment, lines.append)
    assert entry is not None and read_json(moment / "scene.json")["backdrop"] == entry
    assert set(entry) == {"file", "sky", "room", "ground"} and entry["room"] is None
    assert entry["ground"]["plane"] == pytest.approx(GROUND_Y, abs=backdrop.LEVEL_M)
    assert dataset._video_size(moment / entry["ground"]["file"])[:2] == (backdrop.CELLS, backdrop.CELLS)
    record = read_json(moment / entry["file"])
    assert record["sky"] == entry["sky"] and record["ground_pixels"] > 0 and record["seconds"] > 0
    assert sum(line.startswith("Backdrop for") for line in lines) == 1
    monkeypatch.setattr(backdrop, "build", lambda *_: pytest.fail("made twice"))
    assert backdrop.make(vault, moment, lines.append) == entry


def test_the_ground_lies_on_the_meshs_plane_where_the_mesh_has_one(vault: Vault, tmp_path: Path) -> None:
    moment = scan(vault, capture(tmp_path / "drop" / "walk"))
    scene = read_json(moment / "scene.json")
    vault.write_json(moment / "scene.json", scene | {"mesh": {"ground": {"height": GROUND_Y - 0.01}}})
    entry = backdrop.make(vault, moment, lambda _: None)
    assert entry is not None and entry["ground"]["plane"] == GROUND_Y - 0.01


def test_a_room_gets_no_sky_but_one_tone_whatever_is_lit_high_up(vault: Vault, tmp_path: Path) -> None:
    entry = backdrop.make(vault, scan(vault, capture(tmp_path / "drop" / "walk", sky=0.0)), lambda _: None)
    assert entry is not None and entry["sky"] is None and entry["ground"] is not None
    assert len(entry["room"]) == 1 and entry["room"][0]["deg"] == 0
    made = capture(tmp_path / "hall", sky=0.0)
    frames = backdrop.read(made, made / "rgb.mp4")
    colour = np.where(frames.elevation[..., None] > 15, [60, 140, 230], [120, 110, 95]).astype(
        np.uint8
    )  # a blue window
    assert backdrop.above(replace(frames, colour=colour), False)["room"] == [{"deg": 0.0, "rgb": [120, 110, 95]}]


def test_a_backdrop_that_cannot_be_made_is_said_and_the_scan_is_as_it_was(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = scan(vault, capture(tmp_path / "drop" / "walk"))
    before = read_json(moment / "scene.json")

    def broken(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(backdrop, "write_map", broken)
    lines: list[str] = []
    assert backdrop.make(vault, moment, lines.append) is None
    assert len(lines) == 1 and "disk full" in lines[0] and read_json(moment / "scene.json") == before


def test_an_old_scan_is_given_one_when_the_viewer_asks(
    vault: Vault, client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    moment = scan(vault, capture(tmp_path / "drop" / "walk"))
    ask = {"url": f"/moment/{moment.name}/backdrop", "params": {"date": moment.parent.parent.name}}
    assert client.post(**ask).status_code == 401
    assert client.post(**ask, headers=auth).status_code == 409  # no preview yet: not a finished world
    scene = read_json(moment / "scene.json")
    vault.write_json(moment / "scene.json", scene | {"splat": {"status": "lidar", "depth_by": "model"}})
    entry = client.post(**ask, headers=auth).json()["backdrop"]
    assert entry["sky"] and entry["ground"]
    assert client.get(f"/moment/{moment.name}", params=ask["params"]).json()["scene"]["backdrop"] == entry
    shown = client.get(f"/vault/{moment.parent.parent.name}/moments/{moment.name}/{entry['ground']['file']}")
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/jpeg"
    ask["url"] = "/moment/mo_none/backdrop"
    assert client.post(**ask, headers=auth).status_code == 404
