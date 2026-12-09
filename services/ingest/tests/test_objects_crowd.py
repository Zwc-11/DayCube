"""``videoscan.objects`` on a crowd (S20c, ``walker_town.crowd``): four people who walk in a loose line in front of the phone at its
pace, so that the near ones hide the legs of the far ones, and a person who crosses at an arm's length from the lens (``close_by``:
cut by every edge of the picture). The person model's stand-in shakes the bottom of every mask by ``JITTER_PX`` rows. This is what
the first real walk had and the first stand-in did not: close-ups, hidden feet, a crowd. True depth and masks otherwise, so the numbers
are what the geometry and the tracker give; the real model's are measured on the rendered walk."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock

import moving_room as hall
import numpy as np
import pytest
import walker_town as wt
from ingest.config import PROJECT_ROOT
from ingest.videoscan import keyframes, objects, run, track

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
    fit: object  # the scorer's alignment of the scan's world to the town's
    truth: list  # (t, the town's things at t), for every frame of the track


def crowd_walk(folder: Path, fps: int, keyframes_s: list[float] | None = None) -> Crowd:
    close = wt.walkers.Walker("close", 1.72, wt.close_by(), (90, 90, 160), (40, 40, 40))
    with wt.scene(people=[*wt.crowd(), close], cars=[]):
        town = wt.make_town(SECONDS)
        hall.encode(town.frames, folder / "walk.mp4")
        models = hall.Models(town)
        with mock.patch.object(
            keyframes,
            "pick",
            wraps=keyframes.pick,
            **(
                {"side_effect": lambda *_: np.array([round(t * run.SCAN_FPS) for t in keyframes_s])}
                if keyframes_s
                else {}
            ),
        ):
            run.convert(
                folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None
            )
        if keyframes_s:  # the scan really had the keyframes that were asked for
            seconds = [
                float(row.split(",")[0]) for row in (folder / "capture/odometry.csv").read_text().splitlines()[1:]
            ]
            assert seconds == pytest.approx(keyframes_s)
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
        truth = scoring.Truth.module()
        times = [round(float(f["t"]), 6) for f in index["frames"]]
        return Crowd(
            doc,
            index,
            scoring.score(doc, index, truth),
            folder,
            town,
            scoring.fit_world(index, truth),
            [(t, list(truth.at(t)["things"])) for t in times],
        )


AROUND = 8  # frames either side of an id change that the failure message lists
MOST_CHANGES = 3  # id changes of crowd_0 the failure message shows the frames around
NEAR_M = 1.5  # ... for the tracks within this of where the figure was


def diagnosis(c: Crowd, label: str) -> str:
    """Everything a failed id test needs to be reproduced from its log, as one line of JSON (built only on failure)."""
    frames = c.index["frames"]
    odometry = (c.folder / "capture/odometry.csv").read_text().splitlines()[1:]
    keys = [[float(row.split(",")[0]), int(row.split(",")[1])] for row in odometry if row.strip()]
    who = {o["id"]: o for o in c.doc["objects"] if not o["ego"]}
    first = {i: next(n for n, f in enumerate(frames) if f["t"] == o["samples"][0]["t"]) for i, o in who.items()}
    per_frame: list[dict[int, str]] = []  # frame -> {track id: the figure it is matched to}
    for k, (_, things) in enumerate(c.truth):
        seen = [
            (i, str(o["kind"]), scoring.carry(c.fit, np.array(o["samples"][j]["foot"])))
            for i, o in who.items()
            for j in [k - first[i]]
            if 0 <= j < len(o["samples"]) and o["samples"][j]["seen"]
        ]
        per_frame.append({i: name for i, (name, _) in scoring.match_frame(seen, things).items()})
    spans: dict[str, dict[int, list[int]]] = {}
    for k, row in enumerate(per_frame):
        for i, name in row.items():
            span = spans.setdefault(name, {}).setdefault(i, [k, k])
            span[1] = k
    changes = []
    last: int | None = None
    for k, row in enumerate(per_frame):
        now = next((i for i, name in row.items() if name == "crowd_0"), None)
        if now is not None and last is not None and now != last:
            changes.append(k)
        last = now if now is not None else last
    windows = []
    for k0 in changes[:MOST_CHANGES]:
        rows = []
        for k in range(max(0, k0 - AROUND), min(len(frames), k0 + AROUND + 1)):
            things = {t["name"]: t for t in c.truth[k][1]}
            here = np.array(things["crowd_0"]["foot"])[:2]
            for i, o in who.items():
                j = k - first[i]
                if not 0 <= j < len(o["samples"]):
                    continue
                s = o["samples"][j]
                foot = scoring.carry(c.fit, np.array(s["foot"]))[:2]
                if float(np.linalg.norm(foot - here)) <= NEAR_M:
                    rows.append(
                        [k, i, s["seen"], s["cut"], s["foot_from"], s["range_sd"], [round(float(x), 2) for x in foot]]
                    )
            rows.append(
                [k, "truth"]
                + [[n, [round(float(x), 2) for x in things[n]["foot"][:2]]] for n in ("crowd_0", "crowd_1", "close")]
            )
        windows.append({"change_at_frame": k0, "rows": rows})
    return json.dumps(
        {
            "run": label,
            "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
            "scan_keyframes_seconds_and_frame": keys,
            "track_frames": [[f["index"], f["t"], f["keyframe"]] for f in frames],
            "figures": c.scored["figures"],
            "tracks_per_figure_first_last_frame": spans,
            "id_changes_of_crowd_0": windows,
        },
        default=str,
        separators=(",", ":"),
    )


def require(ok: bool, c: Crowd, label: str) -> None:
    """Fail with ``diagnosis`` unless ``ok`` (the message is built only on failure)."""
    if not ok:
        pytest.fail(diagnosis(c, label), pytrace=False)


# The keyframes (seconds) that a CI runner with FFmpeg 8.0.1 picked for this walk's video (this box's FFmpeg 6.1.1 picks 0.2, 0.9, 2.0,
# 3.2, 3.8, 4.6, 5.8, 6.4, 8.0, 8.7, 9.8, 10.6, 11.7): the colour conversion differs a little, and so do the keyframes, and with them
# the scan's windows and the depth of every picture between them. With these the last windows' depth is 1.6 and 2.3 times too small.
RUNNER_KEYFRAMES_S = [0.2, 0.9, 2.0, 3.4, 4.2, 5.0, 5.8, 6.6, 8.1, 9.1, 10.1, 10.9, 11.7]


@pytest.fixture(scope="module", params=["this box's keyframes", "a CI runner's keyframes"])
def fast(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Crowd:
    return crowd_walk(
        tmp_path_factory.mktemp("crowd10"), 10, RUNNER_KEYFRAMES_S if request.param.startswith("a CI") else None
    )


@pytest.fixture(scope="module")
def slow(tmp_path_factory: pytest.TempPathFactory) -> Crowd:
    return crowd_walk(tmp_path_factory.mktemp("crowd2"), 2)


def test_no_track_is_born_from_a_cut_instance(fast: Crowd, slow: Crowd) -> None:
    for c in (fast, slow):
        mine = [o for o in c.doc["objects"] if not o["ego"]]
        assert mine and all(o["samples"][0]["cut"] == "" and o["samples"][0]["seen"] for o in mine)


def test_the_man_just_ahead_keeps_one_id_while_a_person_passes_at_an_arms_length(fast: Crowd, slow: Crowd) -> None:
    for label, c in (("fast", fast), ("slow", slow)):
        ahead = c.scored["figures"]["crowd_0"]
        require(len(ahead["tracks"]) == 1 and ahead["switches"] == 0 and ahead["recall"] > 0.8, c, label)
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
            again = replace(fast, doc=doc, index=index, scored=scored)
            for name in ("crowd_0", "crowd_1"):
                figure = scored["figures"][name]
                require(
                    len(figure["tracks"]) == 1 and figure["switches"] == 0, again, f"fast, mask bottoms seed {seed}"
                )
            assert scored["people"]["speed_ms"]["p90"] <= SPEED_10[1], (seed, scored["people"]["speed_ms"])
