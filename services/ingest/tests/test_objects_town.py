"""The things in a video as objects, end to end on the simulated square without Blender (``tests/walker_town.py``): five people and two
parked cars seen from a walking phone, the two depth models and the person model standing in for themselves with the truth, the
track made as the job makes it (``track.build``), the objects made from it (``objects.build``) and scored against the truth
(``eval/videoscan/objects.py``).

What is measured here is the stand-in's: true depth and true masks (at 384 x 216, held at the track's 640 x 360 pixel for pixel), so
the bounds below are what the geometry and the tracker give on a scan with no model error, and no more. The real scan's are the
orchestrator's to measure (docs/live.md, "Things as objects")."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
import walker_town as wt
from fastapi.testclient import TestClient
from ingest.api import days, videos
from ingest.config import PROJECT_ROOT
from ingest.imagined import Preempted
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import follow, objects, original, people, run, track, trackjob
from test_objects import problems

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py: the scorer)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

SECONDS = 16.0
REACH_M = 25.0  # how far the objects are placed: the capture's own reach in this stand-in is 5.8 m (a trust of its own depth that the
# town's wide ground does not earn), which would leave out all but the nearest two figures; the test gives its own
# What the stand-in measured (``python eval/videoscan/objects.py`` on its track; the first run of this file), and the bounds the tests hold it to:
# a little over, so that a change of the filter's tuning does not fail them but a change that costs a quarter of the accuracy does.
PEOPLE_FOOT_CM = (10.0, 30.0)  # median and 90th percentile; measured 5.2 and 19.7 cm over 354 samples
VEHICLE_FOOT_CM = (
    120.0,
    220.0,
)  # measured 83 and 167 cm over 122: a car's middle is only known to within about half its length
HEIGHT_PCT = 5.0  # 90th percentile over the tracks; measured 1.0 % for people and 2.35 % for cars
HEADING_DEG = (5.0, 30.0)  # while walking, median and 90th percentile; measured 0.9 and 16.1 degrees over 323 samples
SPEED_MS = (
    0.1,
    0.3,
)  # the absolute error of a person's speed, median and 90th percentile; measured 0.02 and 0.16 m/s over 405 samples
EGO_EYE_CM = 5.0  # the camera's height as the holder's stature gives it back; measured 0.2 cm
GROUND_CM = 5.0  # the scan's floor against the true one; measured 1.4 cm
COLOUR_TOL = 25  # per channel: the video's compression and the mask's rim; measured at most 12


@dataclass
class Walk:
    town: wt.Town
    folder: Path
    track: Path  # the track as ``track.build`` leaves it (no objects)


@pytest.fixture(scope="module")
def walk(tmp_path_factory: pytest.TempPathFactory) -> Walk:
    folder = tmp_path_factory.mktemp("town")
    town = wt.make_town(SECONDS)
    hall.encode(town.frames, folder / "walk.mp4")
    models = hall.Models(town)
    run.convert(folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None)
    track.build(
        folder / "capture", folder / "walk.mp4", folder / "track", see=models.see, fps=hall.FPS, say=lambda _: None
    )
    return Walk(town, folder, folder / "track")


def build(walk: Walk, tmp: Path, look: wt.Instances | None = None) -> tuple[dict, dict, dict | None, Path]:
    """The objects of a copy of the track, from ``look`` (every figure, truly, by default): the document, the index, what ``build``
    returned and the folder."""
    folder = tmp / "track"
    shutil.copytree(walk.track, folder)
    made = objects.build(
        folder, walk.folder / "walk.mp4", look=look or wt.Instances(walk.town), reach_m=REACH_M, say=lambda _: None
    )
    return (
        json.loads((folder / "objects.json").read_text()),
        json.loads((folder / "frames.json").read_text()),
        made,
        folder,
    )


@pytest.fixture(scope="module")
def base(walk: Walk, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, dict, dict | None, Path]:
    return build(walk, tmp_path_factory.mktemp("objects"))


@pytest.fixture(scope="module")
def scored(base: tuple[dict, dict, dict | None, Path]) -> dict:
    return scoring.score(base[0], base[1], scoring.Truth.module())


def gaps_over_the_keep_time(walk: Walk, name: str) -> int:
    """How many times the figure ``name`` is out of the stand-in's view for longer than ``TRACK_KEEP_S``: each is one more id."""
    label = wt.label_of(name)
    seen = [k for k in range(len(walk.town.frames)) if walk.town.visible(label, k)]
    return sum(1 for a, b in zip(seen, seen[1:], strict=False) if (b - a) / hall.FPS > follow.TRACK_KEEP_S)


# ---- the file ----------------------------------------------------------------------------------------------------------------


def test_the_file_is_in_the_contracts_form_in_every_field(base: tuple[dict, dict, dict | None, Path]) -> None:
    doc, index, made, folder = base
    assert problems(doc, index) == []
    assert (
        list(index) == ["version", "stage", "fps", "history_s", "frames", "objects"]
        and index["objects"] == "objects.json"
    )
    assert doc["up"] == [
        0.0,
        1.0,
        0.0,
    ]  # a scan is y up (the spec's example says -y; the cameras' own y axis, down, is -y)
    assert doc["fps"] == index["fps"] == hall.FPS
    assert doc["ground"]["point"][1] == pytest.approx(
        -wt.walkers.EYE, abs=0.05
    )  # the floor, the phone's height under the first camera
    holders = [o for o in doc["objects"] if o["ego"]]
    assert len(holders) == 1 and doc["objects"][-1]["ego"]  # the holder is the last
    assert len(holders[0]["samples"]) == len(index["frames"])  # the holder is in every frame
    assert made is not None and made["objects"] == len(doc["objects"]) - 1  # the holder is not counted
    assert made["people"] == sum(1 for o in doc["objects"] if o["kind"] == "person" and not o["ego"])
    assert json.loads((folder / "objects.json").read_text()) == doc  # and what is written is what was built


def test_the_things_are_the_figures_each_with_the_ids_the_rule_gives(
    walk: Walk, base: tuple[dict, dict, dict | None, Path], scored: dict
) -> None:
    doc = base[0]
    assert scored["missed"] == [] and scored["false"] == []
    for name, f in scored["figures"].items():
        # one id for a figure, and another each time it was out of view for longer than the keep time (or, for a far one,
        # a track is not born until it is near enough for its place to be known: ``BIRTH_SD_M``)
        assert 1 <= len(f["tracks"]) <= 2 + gaps_over_the_keep_time(walk, name), (name, f)
        assert f["switches"] == len(f["tracks"]) - 1
    assert scored["ids"]["switches"] <= 2, scored["ids"]
    kinds = {o["class"] for o in doc["objects"]}
    assert kinds == {"person", "car"}
    cars = [o for o in doc["objects"] if o["kind"] == "car"]
    assert all(o["length_m"] == 4.5 and o["width_m"] == 1.8 and o["colours"]["lower"] is None for o in cars)


def test_each_frame_a_followed_thing_is_seen_in_has_its_ids_and_an_ids_pixels_are_that_things_figure(
    walk: Walk, base: tuple[dict, dict, dict | None, Path], scored: dict
) -> None:
    doc, index, _, folder = base
    seen: dict[float, set[int]] = {}
    for o in doc["objects"]:
        for s in o["samples"]:
            if s["seen"] and not o["ego"]:
                seen.setdefault(round(s["t"], 6), set()).add(o["id"])
    owner = {i: wt.label_of(name) for name, f in scored["figures"].items() for i in f["tracks"]}
    on_figure = total = 0
    for f in index["frames"]:
        t = round(f["t"], 6)
        assert ("ids" in f) == bool(seen.get(t)), t  # a file exactly where a followed thing is seen
        if "ids" not in f:
            continue
        h, w = f["ids"]["h"], f["ids"]["w"]
        assert (w, h) == (f["mask"]["w"], f["mask"]["h"]) and f["ids"]["file"] == f"{f['key']}.id8"
        got = np.frombuffer((folder / f["ids"]["file"]).read_bytes(), np.uint8).reshape(h, w)
        moving = np.frombuffer((folder / f["mask"]["file"]).read_bytes(), np.uint8).reshape(h, w) > 0
        assert set(np.unique(got)) - {0, 255} <= seen[t]  # only the things seen in that frame
        assert not ((got == 255) & ~moving).any()  # 255 only in the frame's mask
        labels = wt.Instances(walk.town).labels(f["index"], (h, w))
        for i in set(np.unique(got)) - {0, 255}:
            if i in owner:
                on_figure += int(((got == i) & (labels == owner[i])).sum())
                total += int((got == i).sum())
    assert total > 1000 and on_figure / total > 0.8, (on_figure, total)  # the rest: the rim grown into the frame's mask


def test_the_feet_heights_and_headings_are_within_the_bounds_measured_on_the_stand_in(scored: dict) -> None:
    p, v = scored["people"], scored["vehicles"]
    assert p["foot_cm"]["all"]["n"] > 300
    assert p["foot_cm"]["all"]["median"] <= PEOPLE_FOOT_CM[0] and p["foot_cm"]["all"]["p90"] <= PEOPLE_FOOT_CM[1], p[
        "foot_cm"
    ]
    assert (
        p["foot_cm"]["depth"]["n"] > 50 and p["foot_cm"]["depth"]["p90"] <= PEOPLE_FOOT_CM[1]
    )  # the man just ahead, feet out of the picture
    assert v["foot_cm"]["all"]["median"] <= VEHICLE_FOOT_CM[0] and v["foot_cm"]["all"]["p90"] <= VEHICLE_FOOT_CM[1], v[
        "foot_cm"
    ]
    assert p["height_pct"]["p90"] <= HEIGHT_PCT and v["height_pct"]["p90"] <= HEIGHT_PCT
    assert p["heading_deg"]["n"] > 200
    assert p["heading_deg"]["median"] <= HEADING_DEG[0] and p["heading_deg"]["p90"] <= HEADING_DEG[1], p["heading_deg"]
    assert p["speed_ms"]["median"] <= SPEED_MS[0] and p["speed_ms"]["p90"] <= SPEED_MS[1], p["speed_ms"]
    assert scored["ground_cm"] <= GROUND_CM and abs(scored["scale"] - 1) < 0.01


def test_the_foot_error_of_a_person_does_not_grow_with_the_pixels_it_is_read_from(
    base: tuple[dict, dict, dict | None, Path],
) -> None:
    """A foot read from the ground ray is good to a pixel's worth: at 4 to 6 m that is 4 cm, at 13 to 20 m 34 cm
    (``distance**2 / (1.5 m * focal)``): the sum of the two bounds the near and the far samples both."""
    doc, index, _, _ = base
    truth = scoring.Truth.module()
    fit = scoring.fit_world(index, truth)
    focal = wt.focal(640)
    worst = 0.0
    for o in doc["objects"]:
        if o["kind"] != "person" or o["ego"]:
            continue
        for s in o["samples"]:
            if not s["seen"] or "ground" not in s["foot_from"].split("+"):
                continue
            now = truth.at(s["t"])
            mine = scoring.carry(fit, np.array(s["foot"]))
            best = min(
                np.linalg.norm(mine[:2] - np.array(t["foot"])[:2]) for t in now["things"] if t["kind"] == "person"
            )
            d = float(np.linalg.norm((np.array(now["phone"]["eye"]) - mine)[:2]))
            allowed = 0.30 + 2 * d**2 / (
                wt.walkers.EYE * focal
            )  # a foot's own reach (the nearer toe or heel is up to 0.3 m off the body's axis) and two pixels
            worst = max(worst, best / allowed)
    assert worst < 1.0, worst


# ---- ids -----------------------------------------------------------------------------------------------------------------------


def test_an_id_is_kept_through_a_miss_of_three_frames(
    walk: Walk, base: tuple[dict, dict, dict | None, Path], tmp_path: Path
) -> None:
    label = wt.label_of("ahead")
    model = wt.Instances(walk.town)
    model.drop(label, {60, 61, 62})  # the man ahead is not found for three frames in the middle of the walk
    doc, index, _, _ = build(walk, tmp_path, model)
    result = scoring.score(doc, index, scoring.Truth.module())
    assert (
        result["figures"]["ahead"]["tracks"]
        and len(result["figures"]["ahead"]["tracks"]) == 1
        and result["figures"]["ahead"]["switches"] == 0
    )
    (mine,) = [o for o in doc["objects"] if o["id"] in result["figures"]["ahead"]["tracks"]]
    missed = [s for s in mine["samples"] if not s["seen"]]
    # the file says so: it was predicted there (and in the one frame at 10.6 s that the stand-in's mask is under a speck)
    assert [round(s["t"], 1) for s in missed if s["t"] < 9] == [6.0, 6.1, 6.2] and len(missed) <= 4
    assert all(s["foot_from"] == "predicted" and s["score"] == 0.0 for s in missed)
    before, after = mine["samples"][59], mine["samples"][63]
    walked = np.linalg.norm(np.array(after["foot"]) - np.array(before["foot"]))
    for s in missed[:3]:  # and the place it predicted is between where it was and where it was next
        between = np.array(before["foot"]) + (np.array(after["foot"]) - np.array(before["foot"])) * (s["t"] - 5.9) / 0.4
        assert np.linalg.norm(np.array(s["foot"]) - between) < 0.15 * walked + 0.05
    first, last = mine["samples"][0]["t"], mine["samples"][-1]["t"]
    assert (
        len(mine["samples"]) == round((last - first) * hall.FPS) + 1
    )  # a sample for every frame from the first to the last


def test_two_walkers_who_cross_in_front_of_the_camera_keep_their_ids(
    scored: dict, base: tuple[dict, dict, dict | None, Path]
) -> None:
    doc = base[0]
    a, b = scored["figures"]["cross_a"], scored["figures"]["cross_b"]
    assert (
        len(a["tracks"]) == len(b["tracks"]) == 1 and a["tracks"] != b["tracks"] and a["switches"] == b["switches"] == 0
    )
    # they pass 0.6 m apart at 5.85 s (``walkers``): both are found on both sides of it
    ta, tb = (next(o for o in doc["objects"] if o["id"] == f["tracks"][0]) for f in (a, b))
    for track_ in (ta, tb):
        seen = [s["t"] for s in track_["samples"] if s["seen"]]
        assert min(seen) < 5.0 and max(seen) > 6.2
    assert np.allclose(ta["colours"]["upper"], (205, 40, 40), atol=COLOUR_TOL)  # the red shirt kept its id
    assert np.allclose(tb["colours"]["upper"], (230, 200, 40), atol=COLOUR_TOL)  # and the yellow one


def test_a_thing_that_is_not_there_is_a_false_track_and_one_that_is_never_found_is_missed(
    walk: Walk, tmp_path: Path
) -> None:
    town = dataclasses.replace(walk.town, labels=walk.town.labels.copy())
    phantom = 90
    blob = town.labels[
        30:50, 80:150, 250:290
    ]  # a dog-sized blob on the ground to the right for two seconds, where nobody is:
    blob[blob == 0] = phantom  # painted over the ground and the sky only, so that no figure loses a pixel
    model = wt.Instances(town, extra={phantom: "dog"})
    model.drop(wt.label_of("parked_b"), range(len(town.frames)))  # and a figure the model never finds
    folder = tmp_path / "track"
    shutil.copytree(walk.track, folder)
    objects.build(folder, walk.folder / "walk.mp4", look=model, reach_m=REACH_M, say=lambda _: None)
    doc = json.loads((folder / "objects.json").read_text())
    index = json.loads((folder / "frames.json").read_text())
    result = scoring.score(doc, index, scoring.Truth.module())
    assert result["missed"] == ["parked_b"]
    assert len(result["false"]) == 1  # the blob's track, and no other
    (dog,) = [o for o in doc["objects"] if o["id"] in result["false"]]
    assert dog["kind"] == "animal" and dog["class"] == "dog" and 2.9 < dog["samples"][0]["t"] < 5.1
    others = scoring.score(doc, index, scoring.Truth.module())["figures"]
    assert others["ahead"]["switches"] == others["cross_a"]["switches"] == 0  # nothing else was disturbed


# ---- a person who stands, the camera's holder, the rest of the track -----------------------------------------------------


def test_a_person_who_stands_still_keeps_one_heading_the_one_facing_the_camera_when_first_seen(
    scored: dict, base: tuple[dict, dict, dict | None, Path]
) -> None:
    doc, index, _, _ = base
    (mine,) = [o for o in doc["objects"] if o["id"] in scored["figures"]["still"]["tracks"]]
    headings = np.array([s["heading"] for s in mine["samples"]])
    assert np.allclose(headings, headings[0], atol=1e-6)  # the same all along: it never walks
    assert max(s["speed"] for s in mine["samples"]) < objects.WALKING_MPS
    first = mine["samples"][0]
    camera = next(np.array(f["c2w"])[:3, 3] for f in index["frames"] if abs(f["t"] - first["t"]) < 1e-6)
    toward = camera - np.array(first["foot"])
    toward[1] = 0.0
    assert headings[0] @ (toward / np.linalg.norm(toward)) == pytest.approx(1.0, abs=1e-3)  # facing the camera


def test_the_camera_holders_height_is_the_phones_over_the_eye_to_stature_ratio(
    base: tuple[dict, dict, dict | None, Path], scored: dict
) -> None:
    holder = next(o for o in base[0]["objects"] if o["ego"])
    assert holder["height_m"] == pytest.approx(
        wt.walkers.EYE / objects.EYE_TO_STATURE, abs=0.03
    )  # 1.5 m up is 1.60 m tall
    assert (
        scored["ego"]["eye_cm"] <= EGO_EYE_CM
        and scored["ego"]["foot_cm"]["p90"] <= 5.0
        and scored["ego"]["heading_deg"]["p90"] <= 5.0
    )
    moving = [s for s in holder["samples"] if s["speed"] > objects.WALKING_MPS]
    assert len(moving) > 0.9 * len(holder["samples"])  # the walk is at 1.2 m/s (``walkers.SPEED``)


def test_the_objects_leave_the_tracks_masks_and_movers_as_they_were(
    walk: Walk, base: tuple[dict, dict, dict | None, Path]
) -> None:
    def digest(folder: Path) -> str:
        files = sorted(p for p in folder.iterdir() if p.suffix in {".u8", ".f16", ".jpg"})
        return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()

    assert digest(base[3]) == digest(walk.track)  # the frames' pictures, depths and movers: byte for byte
    index, before = base[1], json.loads((walk.track / "frames.json").read_text())
    frames = [
        {k: v for k, v in f.items() if k != "ids"} for f in index["frames"]
    ]  # a frame gains its ids, and nothing else
    assert {k: v for k, v in index.items() if k != "objects"} | {"frames": frames} == before


def test_building_again_replaces_the_file_and_a_stopped_build_leaves_none(
    walk: Walk, base: tuple[dict, dict, dict | None, Path], tmp_path: Path
) -> None:
    folder = tmp_path / "track"
    shutil.copytree(base[3], folder)  # a track that has its objects
    objects.build(folder, walk.folder / "walk.mp4", look=wt.Instances(walk.town), reach_m=REACH_M, say=lambda _: None)
    assert json.loads((folder / "objects.json").read_text()) == base[0]  # the same again
    assert json.loads((folder / "frames.json").read_text()) == base[1]  # with the same ids files listed
    with pytest.raises(track.Stopped):
        objects.build(
            folder,
            walk.folder / "walk.mp4",
            look=wt.Instances(walk.town),
            reach_m=REACH_M,
            say=lambda _: None,
            stopped=lambda: True,
        )
    left = json.loads((folder / "frames.json").read_text())
    assert not (folder / "objects.json").exists() and "objects" not in left
    assert not list(folder.glob("*.id8")) and not any("ids" in f for f in left["frames"])  # nor any ids


def test_a_scan_with_nothing_in_reach_has_only_its_holder_and_one_with_no_floor_has_no_file(
    walk: Walk, tmp_path: Path
) -> None:
    folder = tmp_path / "track"
    shutil.copytree(walk.track, folder)
    made = objects.build(
        folder, walk.folder / "walk.mp4", look=wt.Instances(walk.town), reach_m=0.01, say=lambda _: None
    )
    assert (
        made is not None and made["objects"] == 0 and made["people"] == 0
    )  # all of them are past a reach of a centimetre
    assert [o["ego"] for o in json.loads((folder / "objects.json").read_text())["objects"]] == [True]
    for f in folder.glob("*.f16"):
        f.write_bytes(
            bytes(f.stat().st_size)
        )  # a track whose depth knows nothing: there is no floor to stand anything on
    told: list[str] = []
    assert (
        objects.build(folder, walk.folder / "walk.mp4", look=wt.Instances(walk.town), reach_m=REACH_M, say=told.append)
        is None
    )
    assert any("ground" in line for line in told) and not (folder / "objects.json").exists()
    assert "objects" not in json.loads((folder / "frames.json").read_text())


def test_a_video_with_fewer_pictures_than_the_track_is_refused_and_leaves_no_file(walk: Walk, tmp_path: Path) -> None:
    folder = tmp_path / "track"
    shutil.copytree(walk.track, folder)
    short = tmp_path / "short.mp4"
    hall.encode(walk.town.frames[:20], short)
    with pytest.raises(ValueError, match="pictures"):
        objects.build(folder, short, look=wt.Instances(walk.town), reach_m=REACH_M, say=lambda _: None)
    assert not (folder / "objects.json").exists()


def test_the_scorer_reads_the_truth_from_walkers_json_as_from_the_module(
    base: tuple[dict, dict, dict | None, Path], tmp_path: Path
) -> None:
    times = [k / 5 for k in range(100)]  # town.py's phone moments
    (tmp_path / "walkers.json").write_text(
        json.dumps(
            {"up": [0, 0, 1], "hfov_deg": wt.walkers.PHONE_HFOV_DEG, "frames": [wt.walkers.snapshot(t) for t in times]}
        )
    )
    from_module = scoring.score(base[0], base[1], scoring.Truth.module())
    from_file = scoring.score(base[0], base[1], scoring.Truth.file(tmp_path / "walkers.json"))
    for key in ("people", "vehicles"):
        assert from_file[key]["foot_cm"]["all"]["median"] == pytest.approx(
            from_module[key]["foot_cm"]["all"]["median"], abs=1.5
        )
    assert from_file["ids"] == from_module["ids"] and from_file["missed"] == from_module["missed"]


def test_the_movers_union_is_the_person_masks_alone(walk: Walk) -> None:
    """The answer's ``masks`` (what ``people.find`` reads) are the people's, with the cars' instances beside them and none of their pixels
    in it, and ``people.find`` gives the same masks whether or not the answer lists instances."""
    model = wt.Instances(walk.town)
    pictures = np.asarray(walk.town.frames[[40, 41, 42]])
    answer = model(pictures)
    assert set(answer) >= {"masks", "inst_picture", "inst_class", "inst_score", "inst_masks", "inst_size"}
    width = int(answer["inst_size"][1])
    each = [np.unpackbits(m, axis=-1)[:, :width].astype(bool) for m in answer["inst_masks"]]
    for k in range(len(pictures)):
        mine = [m for m, p in zip(each, answer["inst_picture"], strict=True) if p == k]
        names = [c for c, p in zip(answer["inst_class"], answer["inst_picture"], strict=True) if p == k]
        persons = np.logical_or.reduce(
            [m for m, c in zip(mine, names, strict=True) if c == "person"] or [np.zeros_like(answer["masks"][k], bool)]
        )
        cars = np.logical_or.reduce(
            [m for m, c in zip(mine, names, strict=True) if c == "car"] or [np.zeros_like(persons)]
        )
        assert ((answer["masks"][k] != 0) == persons).all() and not ((answer["masks"][k] != 0) & cars).any()
    assert "car" in set(answer["inst_class"].tolist())
    union = people.find(model, pictures, (54, 96)).masks
    plain = people.find(
        lambda p: {k: v for k, v in model(p).items() if not k.startswith("inst_")}, pictures, (54, 96)
    ).masks
    assert all((a == b).all() for a, b in zip(union, plain, strict=True))


# ---- the track job makes them and the API serves them ------------------------------------------------------------------------

DAY = "2026-10-20"
MOMENT = "mo_scan_20261020_101500"


class JobModels:
    """The API's depth models as ``trackjob`` uses them, with the person model of the test (or none)."""

    def __init__(self, walk: Walk, people: object | None) -> None:
        self.video = hall.Models(walk.town).see
        self.people = people

    def start(self) -> None:
        pass

    def status(self) -> dict:
        return {"state": "ready", "device": "Stand-in GPU", "error": None}

    def close(self) -> None:
        pass


def moment_of(
    vault: Vault, walk: Walk, *, objects_too: bool = False, source: tuple[dict, dict, dict | None, Path] | None = None
) -> Path:
    """The scan's moment in the vault: its capture, the video it was made from and its frames (made: the job goes on from them)."""
    moment = vault.day_path(DAY) / "moments" / MOMENT
    shutil.copytree(walk.folder / "capture", moment / "capture")
    shutil.copytree(source[3] if source else walk.track, moment / "track")
    (moment / "scene.json").write_text(json.dumps({"splat": {}}))
    original.keep(moment, walk.folder / "walk.mp4")
    return moment


def test_the_track_job_writes_the_objects_lists_them_and_records_how_many(vault: Vault, walk: Walk) -> None:
    moment, told = moment_of(vault, walk), []
    result = trackjob.make(
        vault, JobModels(walk, wt.Instances(walk.town)), DAY, MOMENT, lambda *a: told.append(a), lambda: False, 0
    )
    doc = json.loads((moment / "track" / "objects.json").read_text())
    index = json.loads((moment / "track" / "frames.json").read_text())
    assert problems(doc, index) == [] and index["objects"] == "objects.json" and index["stage"] == "track"
    counted = {
        "objects": len(doc["objects"]) - 1,
        "people": sum(1 for o in doc["objects"] if o["kind"] == "person" and not o["ego"]),
    }
    assert (
        result["objects"] == counted["objects"] >= 3 and result["people"] == counted["people"] >= 3
    )  # the three within the stand-in's reach
    entry = read_json(moment / "scene.json")["track"]
    assert entry["objects"] == counted["objects"] and entry["people"] == counted["people"]
    assert entry["frames"] == "track/frames.json" and entry["count"] == 160
    assert set(result) == {
        "day",
        "moment",
        "windows",
        "count",
        "fps",
        "movers_share",
        "seconds",
        "device",
        "objects",
        "people",
    }
    assert (trackjob.PLACING, 160, 160) in told and told[-1][0] in {
        trackjob.TRACKING,
        trackjob.PLACING,
    }  # the frames' progress, as its own step
    assert trackjob.PLACING == "Placing the people and cars in it"


def test_a_video_that_arrives_while_the_objects_are_made_stops_them_and_the_track_is_made_again_later(
    vault: Vault, walk: Walk
) -> None:

    moment, told = moment_of(vault, walk), []
    with pytest.raises(Preempted):
        trackjob.make(
            vault,
            JobModels(walk, wt.Instances(walk.town)),
            DAY,
            MOMENT,
            lambda name, *a: told.append(name),
            lambda: trackjob.PLACING in told,
            0,
        )
    assert not (moment / "track" / "objects.json").exists() and "track" not in read_json(
        moment / "scene.json"
    )  # not a track the viewer can use
    assert "objects" not in json.loads((moment / "track" / "frames.json").read_text())


def test_without_a_person_model_or_with_one_that_fails_the_track_stands_without_objects(
    vault: Vault, walk: Walk, base: tuple[dict, dict, dict | None, Path], caplog: pytest.LogCaptureFixture
) -> None:
    moment = moment_of(vault, walk, source=base)  # a moment whose track has objects from an earlier run
    assert (moment / "track" / "objects.json").is_file()
    result = trackjob.make(vault, JobModels(walk, None), DAY, MOMENT, lambda *a: None, lambda: False, 0)
    assert set(result) == {
        "day",
        "moment",
        "windows",
        "count",
        "fps",
        "movers_share",
        "seconds",
        "device",
    }  # as before objects
    assert not (moment / "track" / "objects.json").exists() and "objects" not in json.loads(
        (moment / "track" / "frames.json").read_text()
    )
    assert "objects" not in read_json(moment / "scene.json")["track"]  # and the old ones are not the new track's

    def fails(pictures: object) -> dict:
        raise RuntimeError("the person model's weights are not on this PC")

    with caplog.at_level("WARNING", logger="daycube.track"):
        again = trackjob.make(vault, JobModels(walk, fails), DAY, MOMENT, lambda *a: None, lambda: False, 0)
    assert again["count"] == 160 and "objects" not in again and not (moment / "track" / "objects.json").exists()
    assert any(
        "no objects" in r.message and "weights" in r.message for r in caplog.records
    )  # one line, with the reason


def test_the_scans_log_line_says_how_many_things_it_found(vault: Vault, walk: Walk) -> None:
    moment_of(vault, walk)
    done = videos.tracked(
        vault, JobModels(walk, wt.Instances(walk.town)), DAY, MOMENT, lambda *a: None, lambda: False, 0
    )
    (line,) = read_lines(vault.root / videos.SCANS)
    assert line["status"] == "complete" and line["objects"] == done["objects"] and line["people"] == done["people"]


def test_the_api_serves_the_objects_beside_the_track_and_says_how_many(
    client: TestClient, vault: Vault, base: tuple[dict, dict, dict | None, Path]
) -> None:
    assert (
        f"{trackjob.FOLDER}/{objects.FILE_OBJECTS}" == days.TRACK_OBJECTS
    )  # the API's start does not load the track's code: it says it twice
    moment = vault.day_path(DAY) / "moments" / "mo_001"
    shutil.copytree(base[3], moment / "track", dirs_exist_ok=True)
    (moment / "original.mp4").write_bytes(b"v")
    scene = json.loads((moment / "scene.json").read_text())
    counts = {"objects": 9, "people": 6}
    scene["track"] = {
        "frames": "track/frames.json",
        "fps": 10,
        "count": 160,
        "movers_share": 0.01,
        "seconds": 3.0,
        "device": "GPU",
        "video": "original.mp4",
    } | counts
    (moment / "scene.json").write_text(json.dumps(scene))
    api = f"/vault/{DAY}/moments/mo_001/track"
    served = client.get(f"{api}/objects.json")
    assert served.status_code == 200 and served.headers["content-type"].startswith("application/json")
    assert served.json() == base[0] and served.json()["stage"] == "objects"
    assert client.get(f"{api}/frames.json").json()["objects"] == "objects.json"
    for other in ("other.json", "../scene.json", "objects.json.bak"):
        assert client.get(f"{api}/{other}").status_code == 404
    listed = next(f["ids"] for f in base[1]["frames"] if "ids" in f)
    ids_file = client.get(f"{api}/{listed['file']}")  # a frame's object ids, as its depth and mask are served
    assert ids_file.status_code == 200 and ids_file.headers["content-type"] == "application/octet-stream"
    assert (
        ids_file.content == (base[3] / listed["file"]).read_bytes()
        and len(ids_file.content) == listed["w"] * listed["h"]
    )
    got = client.get("/moment/mo_001", params={"date": DAY}).json()["track"]
    assert got["objects"] == 9 and got["people"] == 6 and got["count"] == 160
    scene["track"] = {k: v for k, v in scene["track"].items() if k not in counts}
    (moment / "scene.json").write_text(json.dumps(scene))
    assert "objects" not in client.get("/moment/mo_001", params={"date": DAY}).json()["track"]
