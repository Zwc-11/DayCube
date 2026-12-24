"""A dropped video's world trained as a photographic splat, in the background (``splat.run.train_video``, ``api.videos``,
``api.jobs``): the settings, what Brush is told, the queue, giving way to a drop, the route that asks again, the scene's and the
log's fields, and the fetch of the trainer. Brush is a stand-in script here: it is never downloaded or run."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api import create_app, videos
from ingest.api.jobs import AGAIN, RANK, WORDS, Jobs
from ingest.config import Settings
from ingest.imagined import Preempted
from ingest.imagined import job as imagined
from ingest.items import poses
from ingest.splat import brush, export
from ingest.splat import run as splat
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import original
from test_splat import fake_brush, make_capture, make_model_capture, with_movers

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
MOMENT = "mo_001"
MOMENT_URL = f"/moment/{MOMENT}"
MODEL_KEYFRAMES, MODEL_SIZE = (
    18,
    640,
)  # test_splat.make_model_capture: its keyframes, its video's long side (the training set's size)
ASK = f"/moment/{MOMENT}/splat"
WAIT_S = 60  # a job on this box's two cores, in a worker thread beside the test's own
# Every flag of Brush 0.3.0 that ``brush.train`` passes, from its source at the tag v0.3.0 (crates/brush-process/src/config.rs,
# crates/brush-dataset/src/config.rs, crates/brush-train/src/config.rs): a flag that is not here is a guess.
BRUSH_FLAGS = {"--total-steps", "--max-splats", "--growth-stop-iter", "--sh-degree", "--max-resolution",
               "--eval-split-every", "--eval-every", "--eval-save-to-disk", "--export-every", "--export-path",
               "--export-name"}  # fmt: skip


def wait_until(condition: Callable[[], bool], seconds: float = WAIT_S) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "stuck"
        time.sleep(0.01)


def recording_brush(folder: Path, slow_once: Path | None = None) -> Path:
    """``test_splat.fake_brush`` that writes the arguments it was given to ``argv.json`` beside its export; with ``slow_once``
    (a file that is made as it begins), the first run waits to be ended."""
    script = folder / "recording_brush.py"
    script.write_text(
        "import json, pathlib, runpy, sys, time\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--export-path') + 1])\n"
        "(out / 'argv.json').write_text(json.dumps(args))\n"
        f"slow = {str(slow_once)!r} if {slow_once is not None} else None\n"
        "if slow and not pathlib.Path(slow).exists():\n"
        "    pathlib.Path(slow).write_text('begun')\n"
        "    print('Loaded dataset with 10 training, 2 eval views', flush=True)\n"
        "    time.sleep(120)\n"
        f"runpy.run_path({str(fake_brush(folder).with_name('fake_brush.py'))!r}, run_name='__main__')\n"
    )
    launcher = folder / "launch_brush"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(0o755)
    return launcher


class Models:
    """The API's depth models as the queueing asks of them: only ``status``."""

    def __init__(self, device: str | None = "Stand-in GPU") -> None:
        self.device = device

    def status(self) -> dict:
        return {"state": "ready", "device": self.device, "error": None}


def video_world(vault: Vault, tmp_path: Path) -> Path:
    """The seeded moment as a depth model's scan: its capture, its kept video and a scene with its preview."""
    moment = vault.day_path(DAY) / "moments" / MOMENT
    shutil.copytree(make_model_capture(tmp_path / "walk"), moment / "capture")
    original.keep(moment, moment / "capture" / "rgb.mp4")
    scene = read_json(moment / "scene.json") | {"kind": "camera-path", "splat": {"status": "lidar"}}
    (moment / "scene.json").write_text(json.dumps(scene))
    return moment


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "tools").mkdir()
    path = recording_brush(tmp_path / "tools")
    monkeypatch.setenv("DAYCUBE_BRUSH", str(path))
    return path


# The settings.


def test_the_settings_of_a_video_scan_are_each_a_named_constant_and_hold_out_enough_frames() -> None:
    tuning = splat.video_tuning(57, 960)
    assert tuning.keywords() == {"steps": splat.VIDEO_STEPS, "max_resolution": 960, "sh_degree": splat.VIDEO_SH_DEGREE,
                                 "max_splats": splat.VIDEO_MAX_SPLATS, "eval_every_n_frames": 11,
                                 "growth_stop_iter": splat.VIDEO_STEPS // 2}  # fmt: skip
    assert splat.video_tuning(57, 1440).max_resolution == splat.VIDEO_MAX_RESOLUTION  # never past it
    assert splat.video_tuning(57, 640).max_resolution == 640  # and never up
    for frames in range(6, 121):  # every scan the app makes (``videoscan.run.FEWEST`` to ``MOST``)
        held = math.ceil(frames / splat.eval_every(frames))  # Brush holds out the multiples of n: the first, too
        assert held >= (5 if frames >= 21 else 2) and held <= math.ceil(frames / splat.EVAL_LEAST_EVERY)
    assert math.ceil(57 / splat.eval_every(57)) >= 5


def test_brush_is_given_only_flags_that_its_source_documents_and_the_video_settings(
    vault: Vault, tmp_path: Path, trainer: Path
) -> None:
    video_world(vault, tmp_path)
    result = splat.train_video(vault, DAY, MOMENT, step=lambda *a: None, stopped=lambda: False, say=lambda _: None)
    args = json.loads((vault.root / "derived" / "splat" / DAY / MOMENT / "export" / "argv.json").read_text())
    flags = [a for a in args if a.startswith("--")]
    assert set(flags) <= BRUSH_FLAGS and len(flags) == len(set(flags))
    assert flags.pop(flags.index("--eval-save-to-disk"))  # a switch: the held-out pictures' renders, for our own score
    given = {f: args[args.index(f) + 1] for f in flags}
    assert (given["--total-steps"], given["--max-splats"], given["--sh-degree"]) == (
        str(splat.VIDEO_STEPS), str(splat.VIDEO_MAX_SPLATS), str(splat.VIDEO_SH_DEGREE))  # fmt: skip
    assert given["--growth-stop-iter"] == str(splat.VIDEO_STEPS // 2) and given["--eval-every"] == "1500"
    assert given["--eval-split-every"] == str(splat.eval_every(18)) and int(given["--max-resolution"]) <= 960
    assert result["steps"] == splat.VIDEO_STEPS


# Brush's process.


def test_a_training_that_is_asked_to_stop_ends_brush_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "slow.py"
    script.write_text(
        "import sys, time\nprint('Loaded dataset with 9 training, 1 eval views', flush=True)\ntime.sleep(60)\n"
    )
    monkeypatch.setattr(brush, "install", lambda: Path(sys.executable))
    monkeypatch.setattr(brush, "STOP_POLL_S", 0.05)
    began = time.monotonic()
    with pytest.raises(brush.Stopped):
        brush.train(script, tmp_path / "out", stopped=lambda: time.monotonic() - began > 0.5, timeout_s=30)
    assert time.monotonic() - began < 10  # not the sixty seconds of the trainer


def test_brush_says_how_many_frames_it_trains_on_and_holds_out() -> None:
    progress = brush.Progress()
    progress.read("[2026-10-25T15:37:31Z INFO  brush_cli] Loaded dataset with 403 training, 17 eval views")
    assert (progress.train_views, progress.eval_views) == (403, 17)


# The queue.


def test_a_training_waits_for_every_scan_track_and_painting() -> None:
    assert (RANK["video"], RANK["track"], RANK["imagine"], RANK["splat"]) == (0, 1, 2, 3)
    jobs, order, hold = Jobs(), [], threading.Event()

    def scan(job_id: str, step: Callable) -> dict:
        order.append("scan")
        assert hold.wait(WAIT_S)
        return {}

    jobs.admit_video(scan, Path("."), time.monotonic())
    wait_until(lambda: order == ["scan"])
    jobs.admit_imagine(DAY, MOMENT, lambda step, stopped, preempted: order.append("paint") or {})
    training = jobs.admit_splat(DAY, MOMENT, lambda step, stopped, preempted: order.append("splat") or {"splats": 1})
    jobs.admit_track(DAY, MOMENT, lambda step, stopped, preempted: order.append("track") or {})
    assert jobs.admit_splat(DAY, MOMENT, lambda *a: {}) == training  # one job a moment
    jobs.admit_video(lambda job_id, step: order.append("second") or {}, Path("."), time.monotonic())
    hold.set()
    wait_until(lambda: (jobs.get(training) or {})["status"] == "complete")
    assert order == ["scan", "second", "track", "paint", "splat"]  # the training trains on what was painted
    found = jobs.latest("splat", MOMENT)
    assert found is not None and found["id"] == training and found["result"] == {"splats": 1}
    assert WORDS["splat"][1] == "The photographic 3D could not be trained"


def test_a_training_gives_way_to_a_video_and_begins_again_after_it() -> None:
    jobs, order, begun = Jobs(), [], threading.Event()

    def trains(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        order.append(f"splat {preempted}")
        begun.set()
        if preempted == 0:
            wait_until(stopped)
            raise Preempted
        return {"splats": 2}

    job = jobs.admit_splat(DAY, MOMENT, trains)
    assert begun.wait(WAIT_S)
    jobs.admit_video(lambda job_id, step: order.append("video") or {}, Path("."), time.monotonic())
    wait_until(lambda: (jobs.get(job) or {})["status"] == "complete")
    assert order == ["splat 0", "video", "splat 1"] and (jobs.get(job) or {})["preempted"] == 1


def test_a_scan_on_a_gpu_queues_the_track_then_the_painting_then_the_training_and_a_processor_queues_no_training(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    video_world(vault, tmp_path)
    monkeypatch.setenv("DAYCUBE_SPLAT_TRAIN", "1")
    order: list[str] = []
    monkeypatch.setattr(videos, "tracked", lambda *a: order.append("track") or {})
    monkeypatch.setattr(videos, "trained", lambda *a: order.append("splat") or {})
    monkeypatch.setattr(imagined, "wanted", lambda depth, moment: True)
    monkeypatch.setattr(imagined, "imagine", lambda *a: order.append("paint") or {})

    def scan_video(vault: Vault, video: Path, **options: object) -> dict:
        return {"day": DAY, "moment": MOMENT, "capture": {"duration_s": 1.0, "keyframes": 18}}

    monkeypatch.setattr("ingest.videoscan.run.scan_video", scan_video)
    store = SimpleNamespace(update=lambda day: None)

    def scanned(device: str) -> list[str]:
        order.clear()
        jobs, folder = Jobs(), tmp_path / f"drop-{device[:3]}"
        folder.mkdir()
        (folder / "walk.mp4").write_bytes(b"v")
        key = jobs.admit_video(
            lambda job_id, step: videos.timed(vault, store, jobs, Models(device), job_id, folder, folder / "walk.mp4", step),  # type: ignore[arg-type]
            folder, time.monotonic())  # fmt: skip
        wait_until(lambda: (jobs.get(key) or {})["status"] == "complete")
        wait_until(lambda: all(j["status"] in ("complete", "failed") for j in jobs.jobs.values()))
        return [j["kind"] for j in jobs.jobs.values()]

    with caplog.at_level(logging.INFO, logger="daycube.api"):
        assert scanned("Stand-in GPU") == ["video", "track", "imagine", "splat"]
        assert order == ["track", "paint", "splat"]
        assert not any("is not trained" in r.getMessage() for r in caplog.records)
        assert scanned("cpu") == ["video", "track", "imagine"]  # no training, and one line that says why
        assert order == ["track", "paint"]
    said = [r.getMessage() for r in caplog.records if "is not trained" in r.getMessage()]
    assert said == [f"{MOMENT} is not trained: {videos.NO_GPU}"]


def test_no_training_is_queued_where_brush_is_not_installed_and_a_scan_never_downloads_it(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    video_world(vault, tmp_path)
    monkeypatch.delenv("DAYCUBE_BRUSH", raising=False)
    monkeypatch.delenv("DAYCUBE_SPLAT_TRAIN", raising=False)
    monkeypatch.setenv("DAYCUBE_TOOLS", str(tmp_path / "no-tools"))
    monkeypatch.setattr(brush.urllib.request, "urlopen", lambda *a, **k: pytest.fail("a scan downloaded Brush"))
    with caplog.at_level(logging.INFO, logger="daycube.api"):
        assert videos.splat_later(vault, Jobs(), Models(), DAY, MOMENT) is None
    assert [r.getMessage() for r in caplog.records if "not trained" in r.getMessage()] == [
        f"{MOMENT} is not trained: {videos.NO_TRAINER}"]  # fmt: skip


# The work, its record and the log.


def test_the_trained_splat_is_in_the_scene_and_the_scans_log_has_its_line(
    vault: Vault, tmp_path: Path, trainer: Path
) -> None:
    moment = video_world(vault, tmp_path)
    told: list[tuple[str, int, int]] = []
    result = videos.trained(vault, "Stand-in GPU", DAY, MOMENT, lambda *a: told.append(a), lambda: False, 1)
    entry = read_json(moment / "scene.json")["splat"]
    assert (
        entry["status"] == "trained"
        and entry["trained"] == "splat/scene.splat"
        and (moment / entry["trained"]).is_file()
    )
    assert (entry["psnr_db"], entry["splats"], entry["seconds"] > 0) == (27.5, 2, True)
    assert (
        entry["training"]["steps"] == splat.VIDEO_STEPS and entry["training"]["held_out_frames"] == 1
    )  # Brush's own count
    assert entry["training"]["eval_every"] == splat.eval_every(18) and entry["training"]["psnr_db"] == 27.5
    assert entry["training"]["masked"] is False and entry["training"]["masked_share"] == 0.0  # a capture without movers
    assert result["device"] == "Stand-in GPU" and result["psnr_db"] == 27.5 and result["steps"] == splat.VIDEO_STEPS
    assert told[0] == (splat.PREPARING, 0, 0) and told[-1][0] == splat.TRAINING and told[-1][2] == splat.VIDEO_STEPS
    (line,) = read_lines(vault.root / videos.SCANS)
    assert line.pop("at") and line == {"moment": MOMENT, "kind": "splat", "status": "complete", "preempted": 1,
                                       "device": "Stand-in GPU", "psnr_db": 27.5, "seconds": entry["seconds"],
                                       "splats": 2, "steps": splat.VIDEO_STEPS}  # fmt: skip
    assert splat.has_trained(moment) and splat.wanted(moment)


def test_a_training_that_fails_says_it_in_words_and_leaves_the_preview_and_a_failed_line(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\necho out of memory\nexit 3\n")
    broken.chmod(0o755)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(broken))
    with pytest.raises(RuntimeError, match="could not be trained"):
        videos.trained(vault, "GPU", DAY, MOMENT, lambda *a: None, lambda: False, 0)
    assert read_json(moment / "scene.json")["splat"]["status"] == "failed"
    assert (moment / "splat" / "lidar.splat").is_file() and not splat.has_trained(moment)
    assert [(r["kind"], r["status"]) for r in read_lines(vault.root / videos.SCANS)] == [("splat", "failed")]


def test_a_dropped_video_ends_brush_and_the_training_begins_again_with_one_line_in_the_log(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    marker = tmp_path / "begun"
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(recording_brush(tmp_path / "tools", marker)))
    monkeypatch.setattr(brush, "STOP_POLL_S", 0.05)
    jobs, order = Jobs(), []
    job = jobs.admit_splat(
        DAY, MOMENT, lambda *a: order.append("splat") or videos.trained(vault, "GPU", DAY, MOMENT, *a)
    )
    wait_until(marker.exists)
    assert read_json(moment / "scene.json")["splat"]["status"] == "training"
    jobs.admit_video(lambda key, step: order.append("video") or {}, Path("."), time.monotonic())
    wait_until(lambda: (jobs.get(job) or {})["status"] == "complete")
    assert order == ["splat", "video", "splat"] and (jobs.get(job) or {})["preempted"] == 1
    assert read_json(moment / "scene.json")["splat"]["status"] == "trained"
    assert [(r["kind"], r["preempted"]) for r in read_lines(vault.root / videos.SCANS)] == [("splat", 1)]


# Asking again (``POST /moment/{id}/splat``).


def test_asking_for_a_training_answers_404_409_with_the_reason_and_202_once_and_the_same_job_twice(
    client: TestClient, vault: Vault, auth: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask = {"params": {"date": DAY}, "headers": auth}
    assert client.post(ASK, params={"date": DAY}).status_code == 401
    assert client.post("/moment/mo_nowhere/splat", **ask).status_code == 404
    assert client.post(ASK, params={"date": "2026-01-01"}, headers=auth).status_code == 404
    assert client.post("/moment/not.a.name/splat", **ask).status_code == 400
    assert client.post(ASK, **ask).json()["detail"] == videos.NO_WORLD  # a recording: no capture
    moment = video_world(vault, tmp_path)
    monkeypatch.delenv("DAYCUBE_BRUSH", raising=False)
    monkeypatch.delenv("DAYCUBE_SPLAT_TRAIN", raising=False)
    monkeypatch.setenv("DAYCUBE_TOOLS", str(tmp_path / "no-tools"))
    client.app.state.depth = Models("cpu")
    refused = client.post(ASK, **ask)
    assert (refused.status_code, refused.json()["detail"]) == (409, videos.NO_GPU)
    client.app.state.depth = Models()
    refused = client.post(ASK, **ask)
    assert (refused.status_code, refused.json()["detail"]) == (409, videos.NO_TRAINER)
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(recording_brush(tmp_path / "tools")))
    gate = threading.Event()
    real = splat.train_video

    def held(*args: object, **kwargs: object) -> dict:
        assert gate.wait(WAIT_S)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(splat, "train_video", held)
    first = client.post(ASK, **ask)
    assert first.status_code == 202
    job_id = first.json()["job_id"]
    assert client.post(ASK, **ask).json()["job_id"] == job_id  # asked twice while it is queued or running: one job
    gate.set()
    wait_until(lambda: client.get(f"/jobs/{job_id}").json()["status"] in ("complete", "failed"))
    done = client.get(f"/jobs/{job_id}").json()
    assert (done["status"], done["kind"], done["result"]["psnr_db"]) == ("complete", "splat", 27.5)
    assert client.get("/jobs", params={"kind": "splat", "moment": MOMENT}).json()["id"] == job_id
    got = client.get(f"/moment/{MOMENT}", params={"date": DAY}).json()["scene"]["splat"]
    assert got["status"] == "trained" and got["splats"] == 2 and (moment / got["trained"]).is_file()
    made = client.post(ASK, **ask)
    assert (made.status_code, made.json()["detail"]) == (409, videos.TRAINED)


# The trainer comes with the pack.


def test_the_packs_fetch_installs_brush_and_a_trainer_that_cannot_be_had_does_not_fail_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exe = tmp_path / "brush_app"
    exe.write_bytes(b"x" * 2_000_000)
    asked: list[str] = []
    monkeypatch.setattr(brush, "install", lambda say=print: asked.append("install") or say("Downloading Brush") or exe)
    poses.fetch_brush()
    seen = capsys.readouterr()
    assert asked == ["install"] and seen.out.startswith(f"brush {brush.VERSION}: ready (") and "2 MB" in seen.out
    assert (
        "Downloading Brush" in seen.err and "Downloading" not in seen.out
    )  # the install's own words are not a model's line

    def refused(say: Callable[[str], None] = print) -> Path:
        raise RuntimeError("Brush download has SHA-256 0, expected 1; not used")

    monkeypatch.setattr(brush, "install", refused)
    poses.fetch_brush()  # does not raise: the models are fetched, and the pack stands
    seen = capsys.readouterr()
    assert seen.out == "" and "not fetched" in seen.err and "SHA-256" in seen.err


def test_without_the_ingest_package_the_trainers_file_is_loaded_by_its_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def no_package(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(poses.importlib, "import_module", no_package)
    loaded = poses.load_brush()
    assert Path(loaded.__file__) == Path(brush.__file__) and loaded.VERSION == brush.VERSION and loaded is not brush
    assert loaded.RELEASES == brush.RELEASES  # the pinned release and its hash


# One owner for the training of a depth model's scan.


def two_scans(vault: Vault, tmp_path: Path) -> tuple[Path, Path]:
    """A LiDAR scan and a depth model's, each with its capture kept in its moment and its preview made (status ``lidar``)."""
    folders = []
    for name, capture in (
        ("mo_scan_lidar", make_capture(tmp_path / "lidar")),
        ("mo_scan_video", make_model_capture(tmp_path / "walk")),
    ):
        moment = vault.day_path(DAY) / "moments" / name
        moment.mkdir(parents=True)
        shutil.copytree(capture, moment / "capture")
        (moment / "scene.json").write_text(json.dumps({"kind": "camera-path", "splat": {"status": "lidar"}}))
        folders.append(moment)
    return folders[0], folders[1]


def test_the_receivers_scheduler_trains_a_lidar_scan_and_leaves_a_depth_models_to_the_api(
    vault: Vault, tmp_path: Path, trainer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingest.jobs import stages
    from ingest.jobs.store import Jobs as Store

    two_scans(vault, tmp_path)
    queued: list[tuple[str, str]] = []
    real = stages.enqueue

    def enqueue(jobs: object, name: str, inputs: dict) -> tuple[int, bool]:
        queued.append((name, inputs["moment"]))
        return real(jobs, name, inputs)

    monkeypatch.setattr(stages, "enqueue", enqueue)
    stages.discover(vault, Store.of(vault.root))
    assert brush.allowed()
    assert [q for q in queued if q[0] == "splat_train"] == [("splat_train", "mo_scan_lidar")]
    assert ("scan_mesh", "mo_scan_video") in queued  # its other stages are the same as any scan's


def test_a_depth_models_capture_is_trained_with_the_video_settings_where_no_settings_are_given_and_a_lidars_as_before(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lidar, video = two_scans(vault, tmp_path)
    given: list[dict] = []

    def train(*args: object, **kwargs: object) -> brush.Result:
        given.append(kwargs)
        raise RuntimeError("stand-in trainer: only what it was given matters")

    monkeypatch.setattr(brush, "train", train)
    monkeypatch.setattr(brush, "allowed", lambda: True)
    for moment in (lidar, video):
        with pytest.raises(RuntimeError, match="stand-in"):
            splat.splat_moment(vault, DAY, moment.name, train=True, say=lambda _: None)
    old, new = given
    assert old["steps"] == 30_000 and old.get("growth_stop_iter") is None and old.get("sh_degree") is None
    keywords = splat.video_tuning(MODEL_KEYFRAMES, MODEL_SIZE).keywords()
    assert {k: new[k] for k in keywords} == keywords
    assert old["save_renders"] is False and new["save_renders"] is True


# Whether the scan can be trained (``splat_possible`` of ``GET /moment/{id}``).


def test_the_moment_says_whether_it_can_be_trained(
    client: TestClient, vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def possible() -> bool:
        body = client.get(MOMENT_URL, params={"date": DAY}).json()
        return body["splat_possible"]

    monkeypatch.delenv("DAYCUBE_BRUSH", raising=False)
    monkeypatch.delenv("DAYCUBE_SPLAT_TRAIN", raising=False)
    monkeypatch.setenv("DAYCUBE_TOOLS", str(tmp_path / "no-tools"))
    client.app.state.depth = Models()
    assert possible() is False  # a recording: not a video's world
    moment = video_world(vault, tmp_path)
    assert possible() is False  # no trainer installed
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(recording_brush(tmp_path / "tools")))
    client.app.state.depth = Models("cpu")
    assert possible() is False  # models on a processor
    client.app.state.depth = Models(None)
    assert possible() is False  # models not loaded: a GET starts nothing, so it says no
    client.app.state.depth = Models()
    assert possible() is True  # the one case the route accepts
    scene = read_json(moment / "scene.json")
    (moment / "splat").mkdir(exist_ok=True)
    (moment / "splat" / "trained.splat").write_bytes(b"x")
    (moment / "scene.json").write_text(
        json.dumps(scene | {"splat": {"status": "trained", "trained": "splat/trained.splat"}})
    )
    assert possible() is False  # trained


# A place without people: the movers masked out of the training, a set Brush cannot train with its masks, and a splat trained again.

MOVERS = {
    k: (slice(60, 120), slice(100, 160)) for k in range(0, MODEL_KEYFRAMES, 3)
}  # a walker in every third keyframe


def picky_brush(folder: Path, *, after_eval: bool = False) -> Path:
    """``recording_brush`` that fails on a training set with masks, as Brush does on a mask it cannot read: before its first held-out
    evaluation, or with ``after_eval`` after it; a set without masks it trains."""
    trains = recording_brush(folder).with_name("recording_brush.py")
    script = folder / "picky_brush.py"
    script.write_text(
        "import pathlib, runpy, sys\n"
        "if (pathlib.Path(sys.argv[1]) / 'masks').is_dir():\n"
        "    print('Loaded dataset with 15 training, 3 eval views', flush=True)\n"
        + ("    print('Eval iter 1500: PSNR 21.0, ssim 0.70', flush=True)\n" if after_eval else "")
        + "    print('Scene loader encountered an error while loading an image', flush=True)\n"
        "    sys.exit(101)\n"
        f"runpy.run_path({str(trains)!r}, run_name='__main__')\n"
    )
    launcher = folder / ("picky_brush.cmd" if os.name == "nt" else "picky_brush")
    if os.name == "nt":
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        launcher.chmod(0o755)
    return launcher


def train(vault: Vault, say: Callable[[str], None] = lambda _: None) -> dict:
    return splat.train_video(vault, DAY, MOMENT, step=lambda *a: None, stopped=lambda: False, say=say)


def test_the_movers_are_masked_out_of_what_brush_learns_and_the_training_says_how_much(
    vault: Vault, tmp_path: Path, trainer: Path
) -> None:
    moment = video_world(vault, tmp_path)
    with_movers(moment / "capture", MOVERS)
    assert splat.has_movers(moment / "capture") and not splat.stale(moment)  # not trained yet: nothing is stale
    lines: list[str] = []
    train(vault, lines.append)
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    masks = json.loads((work / "dataset.json").read_text())["masks"]
    training = read_json(moment / "scene.json")["splat"]["training"]
    assert training["masked"] is True and training["masked_share"] == masks["share"] > 0
    assert masks["pictures"] == len(MOVERS) == len(list((work / "train" / "masks").glob("*.png")))
    assert any(line.startswith(f"Masks: the movers of {len(MOVERS)} of {MODEL_KEYFRAMES} pictures") for line in lines)
    assert not splat.stale(moment) and not splat.train_again(moment)


def test_a_masked_set_that_brush_fails_on_before_its_first_evaluation_is_trained_again_without_its_masks(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    moment = video_world(vault, tmp_path)
    with_movers(moment / "capture", MOVERS)
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(picky_brush(tmp_path / "tools")))
    lines: list[str] = []
    with caplog.at_level(logging.WARNING, logger="daycube.splat"):
        result = train(vault, lines.append)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["status"] == "trained" and result["splats"] == 2  # a scan is never left without a splat by its masks
    assert entry["training"]["masked"] is False and entry["training"]["masked_share"] == 0.0
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    assert not (work / "train" / "masks").exists() and "Scene loader" in (work / "brush-masked.log").read_text()
    assert any("before its first evaluation" in line for line in lines)
    assert [r.getMessage() for r in caplog.records if "without the masks" in r.getMessage()] != []
    assert not splat.stale(moment)  # ``masked: false`` is stamped: it is not trained again at every start


def test_a_masked_set_that_brush_fails_on_after_an_evaluation_fails_as_any_training_does(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    with_movers(moment / "capture", MOVERS)
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(picky_brush(tmp_path / "tools", after_eval=True)))
    with pytest.raises(RuntimeError, match="could not be trained"):
        train(vault)
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    assert read_json(moment / "scene.json")["splat"]["status"] == "failed"
    assert (work / "train" / "masks").is_dir() and not (work / "brush-masked.log").exists()  # not tried again


def test_a_training_again_that_fails_leaves_the_last_splat_and_its_ply_as_they_were(
    vault: Vault, tmp_path: Path, trainer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    train(vault)
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    before = (moment / "splat" / "scene.splat").read_bytes(), (work / "export" / "splat.ply").read_bytes()
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\necho out of memory\nexit 3\n")
    broken.chmod(0o755)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(broken))
    with pytest.raises(RuntimeError, match="could not be trained"):
        train(vault)
    assert ((moment / "splat" / "scene.splat").read_bytes(), (work / "export" / "splat.ply").read_bytes()) == before
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["status"] == "failed" and (moment / entry["trained"]).is_file()  # the viewer still shows the last one


def trained_before_masks(vault: Vault, capture: Path, name: str, **entry: object) -> Path:
    """A depth model's scan ``name`` with the capture ``capture`` and its video kept, whose splat was trained before the masks (its
    ``training`` has no ``masked``), its scene's ``splat`` entry changed by ``entry``."""
    moment = vault.day_path(DAY) / "moments" / name
    shutil.copytree(capture, moment / "capture")
    original.keep(moment, moment / "capture" / "rgb.mp4")
    (moment / "splat").mkdir()
    (moment / "splat" / "scene.splat").write_bytes(bytes(32))
    old = {"status": "trained", "trained": "splat/scene.splat", "training": {"trainer": "Brush 0.3.0", "steps": 15000}}
    (moment / "scene.json").write_text(json.dumps({"kind": "camera-path", "splat": old | entry}))
    return moment


class Loading(Models):
    """The API's models while they load: ``loading`` for their first ``looks`` looks, then ready on a GPU."""

    def __init__(self, looks: int) -> None:
        super().__init__()
        self.looks = looks

    def status(self) -> dict:
        self.looks -= 1
        return {"state": "loading", "device": None, "error": None} if self.looks >= 0 else super().status()


def test_at_the_apis_start_a_splat_trained_with_its_people_is_trained_again_once_behind_every_job(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    capture = make_model_capture(tmp_path / "walk")
    with_movers(capture, MOVERS)
    stale = trained_before_masks(vault, capture, "mo_scan_a")
    done = trained_before_masks(vault, capture, "mo_scan_b", training={"masked": True, "masked_share": 0.01})
    tried = trained_before_masks(
        vault, capture, "mo_scan_c", status="failed", error="out of memory"
    )  # a try that failed
    assert [splat.train_again(m) for m in (stale, done, tried)] == [True, False, False]
    assert [splat.stale(m) for m in (stale, done, tried)] == [
        True,
        False,
        True,
    ]  # the failed one still shows its people
    monkeypatch.setenv("DAYCUBE_SPLAT_TRAIN", "1")
    monkeypatch.setattr(videos, "READY_POLL_S", 0.01)
    order: list[str] = []
    monkeypatch.setattr(videos, "trained", lambda vault, device, day, moment, *a: order.append(f"again {moment}") or {})
    jobs, hold = Jobs(), threading.Event()
    assert videos.retrain_later(vault, jobs, None) == []  # an API that keeps no models
    with caplog.at_level(logging.INFO, logger="daycube.api"):
        assert (
            videos.retrain_later(vault, jobs, Models("cpu")) == []
        )  # models on a processor: nothing, and the log says why
    assert f"mo_scan_a is not trained: {videos.NO_GPU}" in [r.getMessage() for r in caplog.records]

    def scan(job_id: str, step: Callable) -> dict:
        order.append("scan")
        assert hold.wait(WAIT_S)
        return {}

    jobs.admit_video(scan, Path("."), time.monotonic())
    wait_until(lambda: order == ["scan"])
    loading = Loading(3)
    (again,) = videos.retrain_later(vault, jobs, loading, ready_s=WAIT_S)  # it waits for the models to load
    queued = jobs.get(again) or {}
    assert loading.looks < 0 and (queued["moment"], queued["kind"]) == ("mo_scan_a", "splat")
    assert videos.retrain_later(vault, jobs, Models()) == [again]  # asked again while it waits: the same job
    jobs.admit_imagine(DAY, "mo_scan_b", lambda *a: order.append("paint") or {})
    jobs.admit_splat(DAY, "mo_scan_c", lambda *a: order.append("first training") or {})
    hold.set()
    wait_until(lambda: (jobs.get(again) or {})["status"] == "complete")
    assert order == ["scan", "paint", "first training", "again mo_scan_a"] and max(RANK.values()) < AGAIN


def test_a_training_again_that_gives_way_to_a_video_is_queued_again_behind_every_other_job() -> None:
    jobs, order, begun, hold = Jobs(), [], threading.Event(), threading.Event()

    def again(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        order.append(f"again {preempted}")
        begun.set()
        if preempted == 0:
            wait_until(stopped)
            raise Preempted
        return {}

    def scan(job_id: str, step: Callable) -> dict:
        order.append("video")
        assert hold.wait(WAIT_S)
        return {}

    job = jobs.admit_splat(DAY, MOMENT, again, again=True)
    assert begun.wait(WAIT_S)
    jobs.admit_video(scan, Path("."), time.monotonic())
    wait_until(lambda: order == ["again 0", "video"])
    jobs.admit_imagine(DAY, MOMENT, lambda *a: order.append("paint") or {})  # queued while the video is scanned
    hold.set()
    wait_until(lambda: (jobs.get(job) or {})["status"] == "complete")
    assert order == ["again 0", "video", "paint", "again 1"]  # at its own rank again, not a first training's


def test_the_moment_says_whether_its_splat_holds_its_people_and_the_apis_start_asks_for_the_training_again(
    client: TestClient, vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stale() -> bool:
        return client.get(MOMENT_URL, params={"date": DAY}).json()["splat_stale"]

    assert stale() is False  # a recording
    moment = video_world(vault, tmp_path)
    assert stale() is False  # not trained
    with_movers(moment / "capture", MOVERS)
    (moment / "splat").mkdir(exist_ok=True)
    (moment / "splat" / "scene.splat").write_bytes(bytes(32))
    entry = {"status": "trained", "trained": "splat/scene.splat", "training": {"steps": 15000}}
    (moment / "scene.json").write_text(json.dumps(read_json(moment / "scene.json") | {"splat": entry}))
    assert stale() is True  # trained before the masks, with movers
    entry["training"] |= {"masked": False, "masked_share": 0.0}  # trained again, without masks where Brush could not
    (moment / "scene.json").write_text(json.dumps(read_json(moment / "scene.json") | {"splat": entry}))
    assert stale() is False
    asked: list[tuple] = []
    monkeypatch.setattr(videos, "retrain_later", lambda *a: asked.append(a) or [])
    app = create_app(Settings(vault_root=vault.root, vector_search=False, _env_file=None))
    with TestClient(app):  # a start of the API
        wait_until(lambda: len(asked) == 1)
    assert (
        asked[0][0].root == vault.root and asked[0][1] is app.state.jobs and asked[0][2] is None
    )  # it keeps no models here


def test_a_training_again_that_fails_before_it_writes_the_scene_is_tried_once_and_can_still_be_asked_for(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    capture = make_model_capture(tmp_path / "walk")
    with_movers(capture, MOVERS)
    refused, busy = (trained_before_masks(vault, capture, name) for name in ("mo_scan_a", "mo_scan_b"))
    monkeypatch.setenv("DAYCUBE_SPLAT_TRAIN", "1")
    real = splat.dataset.build

    def build(capture: Path, out: Path, **options: object) -> dict:
        if "mo_scan_a" in str(out):
            raise ValueError("its depth maps are 1x1 but its video is 640x360")  # the capture refused: a SplatError
        return real(capture, out, **options)  # type: ignore[arg-type]

    def train_again(name: str) -> None:
        splat.train_video(vault, DAY, name, step=lambda *a: None, stopped=lambda: False, say=lambda _: None)

    monkeypatch.setattr(splat.dataset, "build", build)
    with pytest.raises(splat.SplatError, match="1x1"):
        train_again("mo_scan_a")
    with splat.exclusive(vault.root / "derived" / "splat" / DAY / "mo_scan_b"), pytest.raises(splat.Busy):
        train_again("mo_scan_b")  # another process makes its 3D
    for moment, why in ((refused, "1x1"), (busy, "another process")):
        entry = read_json(moment / "scene.json")["splat"]
        # the try is recorded, and the last splat is still the one shown
        assert entry["status"] == "failed" and why in entry["error"] and (moment / entry["trained"]).is_file()
        assert not splat.train_again(moment) and splat.stale(moment)
        assert videos.splat_blocked(vault, Models(), DAY, moment.name) is None  # the page offers it: a person can ask
    assert videos.retrain_later(vault, Jobs(), Models()) == []  # the next start leaves them alone
    said = [r.getMessage() for r in caplog.records if "not tried again at a start" in r.getMessage()]
    assert [line.split(":")[0] for line in said] == ["mo_scan_a", "mo_scan_b"]


def test_a_finished_splat_waits_while_windows_refuses_to_replace_the_one_a_viewer_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "scene.splat"
    target.write_bytes(b"old")
    real, refused = os.replace, []

    def windows(source: str, destination: str) -> None:  # a viewer has the file open for three looks
        if len(refused) < 3:
            refused.append(destination)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real(source, destination)

    monkeypatch.setattr(os, "replace", windows)
    monkeypatch.setattr(export, "SWAP_POLL_S", 0.01)
    export.swap(target, b"new")
    assert target.read_bytes() == b"new" and len(refused) == 3 and list(tmp_path.iterdir()) == [target]

    def always(source: str, destination: str) -> None:  # a viewer that does not let go
        raise PermissionError(13, "in use")

    monkeypatch.setattr(os, "replace", always)
    began = time.monotonic()
    with pytest.raises(PermissionError, match="in use"):
        export.swap(target, b"newer", wait_s=0.2)
    assert 0.2 <= time.monotonic() - began < WAIT_S  # it waited as long as it was told, and no longer
    assert target.read_bytes() == b"new" and list(tmp_path.iterdir()) == [
        target
    ]  # the old one as it was, nothing left beside it
    assert export.SWAP_WAIT_S == 60.0 and export.SWAP_POLL_S < export.SWAP_WAIT_S


def test_a_finished_splat_that_windows_will_not_let_in_is_a_failed_training_and_the_last_one_stays(
    vault: Vault, tmp_path: Path, trainer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    train(vault)
    before = (moment / "splat" / "scene.splat").read_bytes()
    real = os.replace

    def windows(source: str, destination: str) -> None:  # the viewer reads the trained splat throughout
        if Path(destination).name == "scene.splat":
            raise PermissionError(13, "in use")
        real(source, destination)

    monkeypatch.setattr(os, "replace", windows)
    monkeypatch.setattr(export, "SWAP_WAIT_S", 0.1)
    monkeypatch.setattr(export, "SWAP_POLL_S", 0.01)
    with pytest.raises(RuntimeError, match="could not be trained"):
        train(vault)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["status"] == "failed" and "in use" in entry["error"]  # not left saying ``training``
    assert (moment / "splat" / "scene.splat").read_bytes() == before and (moment / entry["trained"]).is_file()
