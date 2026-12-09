"""``videoscan.objects`` on a crowd (S20c, ``walker_town.crowd``): four people who walk in a loose line in front of the phone at its
pace, so that the near ones hide the legs of the far ones, and a person who crosses at an arm's length from the lens (``close_by``:
cut by every edge of the picture). The person model's stand-in shakes the bottom of every mask by ``JITTER_PX`` rows. This is what
the first real walk had and the first stand-in did not: close-ups, hidden feet, a crowd. True depth and masks otherwise, so the numbers
are what the geometry and the tracker give; the real model's are measured on the rendered walk."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import moving_room as hall
import pytest
import walker_town as wt
from ingest.config import PROJECT_ROOT
from ingest.videoscan import objects, run, track

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py: the scorer)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

SECONDS = 12.0
REACH_M = 25.0  # as ``test_objects_town``: the stand-in's own reach is 5.8 m
JITTER_PX = 2.0  # rows of noise at the bottom of every mask, of the stand-in's 384-px pictures: ``FOOT_SD_FRAC`` (0.3% of the long side)
# is 1.15 px of them, rounded up to a whole row; to be replaced by the real model's, measured against the rendered walk
# What was measured (a sweep over simulated crowds at 10 and 2 fps), and the bounds the tests hold it to:
SPEED_10 = (
    0.1,
    0.4,
)  # median and 90th percentile of the speed's absolute error (m/s) at 10 a second; measured 0.03 and 0.21 over 428 samples
SPEED_2_MEDIAN = 0.25  # at 2 a second; measured 0.08 (p90 1.2: a track of a few sightings; 83 samples)
# 90th percentile over the tracks at 10 a second: 0.8 % with the first seed; over 155 runs of the whole pipeline with the stand-in depth
# model's noise seeded 0 to 44 and 120 to 127 (another processor and another FFmpeg give another noise), the worst was 12.02 %, in 26 of
# the 102 runs made before the matching was changed past 5 %. The bound is that worst and 3 points: a far figure's height is a range
# away from its mask's, and at 12 m (the crowd's last third) the range is told to 0.1 to 0.4 m.
HEIGHT_PCT = 15.0
SWITCHES = 2  # ids a figure changes; measured 0 at both rates


@dataclass
class Crowd:
    doc: dict
    index: dict
    scored: dict
    folder: Path
    town: wt.Town


def crowd_walk(folder: Path, fps: int) -> Crowd:
    close = wt.walkers.Walker("close", 1.72, wt.close_by(), (90, 90, 160), (40, 40, 40))
    with wt.scene(people=[*wt.crowd(), close], cars=[]):
        town = wt.make_town(SECONDS)
        hall.encode(town.frames, folder / "walk.mp4")
        models = hall.Models(town)
        run.convert(folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None)
        track.build(
            folder / "capture", folder / "walk.mp4", folder / "track", see=models.see, fps=fps, say=lambda _: None
        )
        objects.build(
            folder / "track",
            folder / "walk.mp4",
            look=wt.Instances(town, jitter_px=JITTER_PX),
            reach_m=REACH_M,
            say=lambda _: None,
        )
        doc = json.loads((folder / "track/objects.json").read_text())
        index = json.loads((folder / "track/frames.json").read_text())
        return Crowd(doc, index, scoring.score(doc, index, scoring.Truth.module()), folder, town)


@pytest.fixture(scope="module")
def fast(tmp_path_factory: pytest.TempPathFactory) -> Crowd:
    return crowd_walk(tmp_path_factory.mktemp("crowd10"), 10)


@pytest.fixture(scope="module")
def slow(tmp_path_factory: pytest.TempPathFactory) -> Crowd:
    return crowd_walk(tmp_path_factory.mktemp("crowd2"), 2)


def test_no_track_is_born_from_a_cut_instance(fast: Crowd, slow: Crowd) -> None:
    for c in (fast, slow):
        mine = [o for o in c.doc["objects"] if not o["ego"]]
        assert mine and all(o["samples"][0]["cut"] == "" and o["samples"][0]["seen"] for o in mine)


def test_the_man_just_ahead_keeps_one_id_while_a_person_passes_at_an_arms_length(fast: Crowd, slow: Crowd) -> None:
    for c in (fast, slow):
        ahead = c.scored["figures"]["crowd_0"]
        assert len(ahead["tracks"]) == 1 and ahead["switches"] == 0 and ahead["recall"] > 0.8, ahead
        assert c.scored["ids"]["switches"] <= SWITCHES and c.scored["false"] == [] and c.scored["missed"] == []
    near = fast.scored["figures"]["close"]
    assert near["recall"] is not None and near["recall"] > 0.5  # he is in the picture
    close_samples = [
        s for o in fast.doc["objects"] if not o["ego"] for s in o["samples"] if s["seen"] and "bottom" in s["cut"]
    ]
    assert (
        close_samples
    )  # and the cut masks (his, and the hidden legs of the far ones) are placed by the depth, not born from


def test_the_speed_and_the_height_stay_within_the_bounds_measured_on_the_crowd(fast: Crowd, slow: Crowd) -> None:
    p = fast.scored["people"]
    assert p["speed_ms"]["n"] > 300
    assert p["speed_ms"]["median"] <= SPEED_10[0] and p["speed_ms"]["p90"] <= SPEED_10[1], p["speed_ms"]
    assert p["height_pct"]["p90"] <= HEIGHT_PCT, p["height_pct"]
    assert slow.scored["people"]["speed_ms"]["median"] <= SPEED_2_MEDIAN, slow.scored["people"]["speed_ms"]


def test_the_samples_say_what_was_cut_and_the_ranges_they_are_made_of(fast: Crowd) -> None:
    seen = [s for o in fast.doc["objects"] if not o["ego"] for s in o["samples"] if s["seen"]]
    assert {s["cut"] for s in seen} >= {"", "bottom"}
    assert all(set(s["foot_from"].split("+")) <= {"ground", "depth", "stature"} for s in seen)
    assert all(s["range_sd"] is not None and s["range_sd"] > 0 for s in seen)
    assert all("ground" not in s["foot_from"] and "stature" not in s["foot_from"] for s in seen if "bottom" in s["cut"])


PERTURBED_RUNS = 3  # each is one pass of ``objects.build`` over the fast crowd's track: about 4.5 s


def test_the_man_just_ahead_keeps_his_id_when_the_mask_bottoms_are_shaken_another_way(fast: Crowd) -> None:
    """Another processor or another FFmpeg gives the stand-in depth model another noise, and a track's places move by a few
    centimetres: in 1 of 102 runs of the whole pipeline with other noise seeds, the two nearest people swapped ids in one frame
    (a track's own place a hair past its gate, and the assignment taking each the other's). The same track with the model's mask
    bottoms shaken from other seeds must give the same answer."""
    with wt.scene(
        people=[*wt.crowd(), wt.walkers.Walker("close", 1.72, wt.close_by(), (90, 90, 160), (40, 40, 40))], cars=[]
    ):
        for seed in range(1, 1 + PERTURBED_RUNS):
            objects.build(
                fast.folder / "track",
                fast.folder / "walk.mp4",
                look=wt.Instances(fast.town, jitter_px=JITTER_PX, seed=seed),
                reach_m=REACH_M,
                say=lambda _: None,
            )
            doc = json.loads((fast.folder / "track/objects.json").read_text())
            index = json.loads((fast.folder / "track/frames.json").read_text())
            scored = scoring.score(doc, index, scoring.Truth.module())
            for name in ("crowd_0", "crowd_1"):
                figure = scored["figures"][name]
                assert len(figure["tracks"]) == 1 and figure["switches"] == 0, (seed, name, figure)
            assert scored["people"]["speed_ms"]["p90"] <= SPEED_10[1], (seed, scored["people"]["speed_ms"])
