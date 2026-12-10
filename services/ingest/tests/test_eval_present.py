"""``eval/videoscan/present.py``, the two numbers of the present-only replay, on what runs without a render or a model: the mask's leak
and waste counted on made-up masks and on a tiny cast of the simulated square, and the motion compensation on a scan made of the
truth (``test_eval_objects.made_scan``), where moving a place by its velocity must leave only what the place was off by."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from ingest.splat import dataset
from ingest.videoscan.capture import write_maps
from test_eval_objects import made_scan

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py)
import present  # noqa: E402
import walkers  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")


def test_the_leak_is_the_peoples_pixels_left_in_and_the_waste_the_rest_thrown_out() -> None:
    person = np.zeros((4, 5), int)
    person[0, :2] = 1  # a walker
    person[3, 4] = 5  # one who stands
    left_out = np.zeros((4, 5), bool)
    left_out[0, 0] = True  # one of the walker's two pixels
    left_out[1, 1] = True  # one pixel of the place
    counts = present.leak_waste(left_out, person, {1})
    assert counts == {"walking": 2, "walking_in": 1, "standing": 1, "standing_in": 1, "other": 17, "other_out": 1}
    assert present.shares(counts)["leak_walking"] == 0.5 and present.shares(counts)["waste"] == round(1 / 17, 4)
    assert present.shares({k: 0 for k in counts})["leak_walking"] is None


def test_the_viewers_velocity_is_a_central_difference_of_the_samples_and_none_where_the_speed_is_zero() -> None:
    samples = [{"t": 0.1 * k, "foot": [1.5 * 0.1 * k, 0.0, 0.0], "speed": 1.5} for k in range(4)]
    assert np.allclose(present.velocities(samples), [[1.5, 0.0, 0.0]] * 4)  # one-sided at the ends, central between
    samples[2]["speed"] = 0.0
    assert np.allclose(present.velocities(samples)[2], 0.0) and np.allclose(present.velocities(samples[:1]), 0.0)


def test_moving_a_true_place_by_its_velocity_leaves_no_error_where_holding_it_lags_by_the_speed_times_the_time() -> (
    None
):
    doc, frames = made_scan(names=("cross_a", "still"))
    got = present.compensation(doc, frames, scoring.Truth.module())
    half = 0.5 / doc["fps"]
    assert got["half_interval_s"] == half
    walking = got["walking"]
    speed_cm = 100 * 1.25  # cross_a's (``walkers.WALKERS``): a straight line at 1.25 m/s
    assert walking["place_cm"]["move"]["median"] < 0.5 and walking["motion_cm"]["move"]["median"] < 0.5
    # half of the samples are a quarter interval away and half a half interval: the median is between the two
    assert walking["motion_cm"]["hold"]["median"] == pytest.approx(speed_cm * 0.75 * half, abs=0.3)
    assert walking["place_cm"]["hold"]["median"] == pytest.approx(speed_cm * 0.75 * half, abs=0.3)
    (last,) = [r for r in got["by_dt"] if r["dt_s"] == half]
    assert last["motion_cm"]["hold"]["p90"] == pytest.approx(
        speed_cm * half, abs=0.3
    )  # still's are 0: cross_a's above them
    biased, _ = made_scan(
        names=("cross_a",), foot_error_m=0.2
    )  # a place off by 20 cm: moving it does not take that away
    off = present.compensation(biased, frames, scoring.Truth.module())["walking"]
    assert (
        off["place_cm"]["move"]["median"] == pytest.approx(20.0, abs=1.0) and off["motion_cm"]["move"]["median"] < 0.5
    )


def tiny_walk(tmp_path: Path) -> tuple[Path, Path]:
    """A moment whose capture's movers are the people of the square as the true camera sees them at two moments, at 80 x 45 for a
    160 x 90 video, and the render of those moments (``poses.json``, ``phone/NNNN.npy``, ``walkers.json``)."""
    sim, capture = tmp_path / "sim", tmp_path / "moment" / "capture"
    (sim / "phone").mkdir(parents=True)
    capture.mkdir(parents=True)
    times = [0.0, 0.2]
    poses, truth = [], []
    for t in times:
        eye, forward = walkers.phone(t)
        up = np.cross(np.cross(forward, [0.0, 0.0, 1.0]), forward)
        poses.append(
            {"t": t, "position": eye.tolist(), "forward": forward.tolist(), "up": (up / np.linalg.norm(up)).tolist()}
        )
        truth.append(walkers.snapshot(t))
    (sim / "poses.json").write_text(json.dumps({"phone": {"size": [160, 90], "frames": poses}}))
    (sim / "walkers.json").write_text(json.dumps({"frames": truth}))
    for i in range(len(times)):
        z, _, _ = present.wt.cast(present.place_true.true_camera(poses[i]), 160, 90, times[i])
        np.save(sim / "phone" / f"{i:04d}.npy", z.astype(np.float32))
    moving = np.stack([present.people_seen(sim, poses, i, (80, 45)) > 0 for i in range(len(times))])
    write_maps(capture / "movers", moving.astype(np.uint8) * 255, "gray")
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy"] + [
        f"{t}, {k}" + ", 0" * 11 for k, t in enumerate(times)
    ]
    (capture / "odometry.csv").write_text("\n".join(rows) + "\n")
    (capture / "capture.json").write_text(json.dumps({"video": [160, 90], "depth": [80, 45], "keyframes": len(times)}))
    return capture.parent, sim


def test_masks_made_from_the_true_people_leave_few_in_and_growing_them_trades_leak_for_waste(tmp_path: Path) -> None:
    moment, sim = tiny_walk(tmp_path)
    exact = present.masks(moment, sim, grow=0)
    assert exact["keyframes"] == 2 and exact["size"] == [160, 90] and exact["walking"] > 100
    assert exact["leak_walking"] < 0.15 and exact["waste"] < 0.01  # only the rim the half-size mask misses
    grown = present.masks(moment, sim, grow=dataset.MASK_GROW)
    assert grown["leak_walking"] < exact["leak_walking"] and grown["waste"] > exact["waste"]
