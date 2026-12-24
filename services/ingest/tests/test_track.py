"""``videoscan.track``: every frame of a scanned video in the scan's world (the hall of ``moving_room``, with the
depth models' stand-ins)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
from ingest.videoscan import track
from test_movers import Hall, rates, walked  # noqa: F401

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")


def run_build(walk: Hall, out: Path, fps: float = 5, **options: object) -> dict:
    return track.build(
        walk.folder / "capture", walk.folder / "walk.mp4", out, see=walk.models.see, fps=fps, say=lambda _: None,
        **options,
    )  # fmt: skip


@pytest.fixture(scope="module")
def made(walked: Hall, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, int]:  # noqa: F811
    out = tmp_path_factory.mktemp("track") / "track"
    before = walked.models.calls
    return out, run_build(walked, out), walked.models.calls - before


def index(out: Path) -> dict:
    return json.loads((out / "frames.json").read_text())


def test_the_track_has_a_frame_for_every_tick_in_the_contracts_form(made: tuple[Path, dict, int]) -> None:
    out, result, _ = made
    listed = index(out)
    assert list(listed) == ["version", "stage", "fps", "history_s", "frames"]
    assert (listed["version"], listed["stage"], listed["fps"], listed["history_s"]) == (1, "track", 5, track.HISTORY_S)
    frames = listed["frames"]
    assert result["count"] == len(frames) == round(hall.SECONDS * 5)
    assert [f["index"] for f in frames] == list(range(len(frames)))
    assert [f["t"] for f in frames] == [pytest.approx(k / 5) for k in range(len(frames))]
    assert len({f["key"] for f in frames}) == len(frames)
    frame = frames[3]
    assert set(frame) == {"key", "index", "t", "keyframe", "refined", "K", "c2w", "image", "depth", "mask"}
    assert not any(f["refined"] for f in frames)  # this capture's cameras are the pose model's own
    assert len(frame["K"]) == 3 and len(frame["c2w"]) == 4 and frame["c2w"][3] == [0, 0, 0, 1]
    for part in ("image", "depth", "mask"):
        assert (out / frame[part]["file"]).is_file()
    d, m = frame["depth"], frame["mask"]
    assert (d["w"], d["h"]) == (m["w"], m["h"])
    assert (out / d["file"]).stat().st_size == 2 * d["w"] * d["h"] and (out / m["file"]).stat().st_size == d["w"] * d[
        "h"
    ]
    assert (
        np.isfinite(np.array([f["c2w"] for f in frames])).all()
        and np.isfinite(np.array([f["K"] for f in frames])).all()
    )


def test_a_frame_at_a_keyframes_time_is_that_keyframe(made: tuple[Path, dict, int], walked: Hall) -> None:  # noqa: F811
    out = made[0]
    world = track.read_world(walked.folder / "capture")
    frames = index(out)["frames"]
    keyed = [f for f in frames if f["keyframe"]]
    assert keyed and all(any(abs(f["t"] - t) < 1e-4 for t in world.t) for f in keyed)
    for f in keyed:
        k = int(np.argmin(np.abs(world.t - f["t"])))
        assert np.allclose(f["c2w"], world.c2w[k], atol=1e-9)  # the pose splat/cameras.json is made from


def test_the_frames_between_are_laid_in_the_scans_world_in_metres(made: tuple[Path, dict, int], walked: Hall) -> None:  # noqa: F811
    out = made[0]
    world = track.read_world(walked.folder / "capture")
    keys = np.rint(world.t * hall.FPS).astype(int)
    a, b = walked.room.c2w[keys][:, :3, 3], world.c2w[:, :3, 3]
    U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    errors, depth_errors = [], []
    for f in index(out)["frames"]:
        if f["keyframe"]:
            continue
        n = round(f["t"] * hall.FPS)
        true = R @ walked.room.c2w[n][:3, 3] + b.mean(0) - R @ a.mean(0)
        errors.append(np.linalg.norm(np.array(f["c2w"])[:3, 3] - true))
        z = (
            np.frombuffer((out / f["depth"]["file"]).read_bytes(), "<f2")
            .astype(float)
            .reshape(f["depth"]["h"], f["depth"]["w"])
        )
        truth = walked.room.depth[n]
        ok = z > 0
        depth_errors.append(np.median(np.abs(z[ok] - truth[ok]) / truth[ok]))
    assert errors and max(errors) < 0.15 and np.median(depth_errors) < 0.03, (max(errors), np.median(depth_errors))


def test_the_walker_is_in_the_mask_of_the_frames_they_are_in(made: tuple[Path, dict, int], walked: Hall) -> None:  # noqa: F811
    out = made[0]
    in_walker, out_walker = [], []
    for f in index(out)["frames"]:
        m = np.frombuffer((out / f["mask"]["file"]).read_bytes(), np.uint8).reshape(f["mask"]["h"], f["mask"]["w"])
        assert set(np.unique(m)) <= {0, 1}
        (in_walker if hall.WALKS[0] + 0.5 < f["t"] < hall.WALKS[1] - 0.5 else out_walker).append(m.mean())
    assert np.mean(in_walker) > 3 * np.mean(out_walker) and np.mean(out_walker) < 0.02
    assert made[1]["movers_share"] == pytest.approx(np.mean(in_walker + out_walker), abs=0.02)


def test_the_windows_hold_two_keyframes_and_what_lies_between(made: tuple[Path, dict, int], walked: Hall) -> None:  # noqa: F811
    _, result, calls = made
    assert calls == result["windows"] > 0
    assert result["windows"] == track.count_windows(
        range(round(hall.SECONDS * 5)), 5, track.read_world(walked.folder / "capture").t
    )
    assert max(len(w) for w in walked.models.windows[-calls:]) <= track.CHUNK + 2


def test_a_stopped_track_goes_on_from_its_frames_and_ends_as_one_that_was_not(walked: Hall, tmp_path: Path) -> None:  # noqa: F811
    whole = tmp_path / "whole"
    run_build(walked, whole)
    out = tmp_path / "part"
    asked = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) == 3

    with pytest.raises(track.Stopped):
        run_build(walked, out, stopped=stopped)
    part = index(out)["frames"]
    assert 0 < len(part) < len(index(whole)["frames"])
    kept = {f["key"]: (out / f["depth"]["file"]).read_bytes() for f in part}
    before = walked.models.calls
    result = run_build(walked, out)
    assert walked.models.calls - before < result["windows"]  # the windows done are not asked again
    assert index(out)["frames"][: len(part)] == part
    assert all((out / f"{k}.f16").read_bytes() == v for k, v in kept.items())
    assert [f["key"] for f in index(out)["frames"]] == [f["key"] for f in index(whole)["frames"]]


def test_a_track_at_another_rate_starts_over(walked: Hall, tmp_path: Path) -> None:  # noqa: F811
    out = tmp_path / "t"
    run_build(walked, out, fps=2)
    assert len(index(out)["frames"]) == 16
    run_build(walked, out, fps=5)
    assert len(index(out)["frames"]) == 40 and index(out)["fps"] == 5
    assert not list(out.glob("f0000*.jpg"))[40:]  # nothing of the first is left
    (out / "f000003.u8").unlink()  # a frame whose file is gone: the rest cannot be trusted
    assert track.read_partial(out, 5, (256, 192)) == [] and not out.exists()


def test_the_rates_are_named_with_their_sources() -> None:
    assert (track.LIVE_FPS, track.LIVE_FPS_CPU, track.HISTORY_S) == (10, 2, 3.0)
    source = Path(track.__file__).read_text()
    for name in ("LIVE_FPS", "LIVE_FPS_CPU", "HISTORY_S"):
        assert source.split(f"\n{name} = ")[0].splitlines()[-1].startswith("#"), name
