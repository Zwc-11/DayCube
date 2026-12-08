"""A dropped video's world trained as a photographic splat, in the background (``splat.run.train_video``, ``api.videos``,
``api.jobs``): the settings, what Brush is told, the queue, giving way to a drop, the route that asks again, the scene's and the
log's fields, and the fetch of the trainer. Brush is a stand-in script here: it is never downloaded or run."""

from __future__ import annotations

import json
import logging
import math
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
from ingest.api import videos
from ingest.api.jobs import RANK, WORDS, Jobs
from ingest.imagined import Preempted
from ingest.imagined import job as imagined
from ingest.items import poses
from ingest.splat import brush
from ingest.splat import run as splat
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import original
from test_splat import fake_brush, make_capture, make_model_capture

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
               "--eval-split-every", "--eval-every", "--export-every", "--export-path", "--export-name"}  # fmt: skip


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


def test_a_training_waits_for_every_scan_and_track_and_goes_before_a_painting() -> None:
    assert (RANK["video"], RANK["track"], RANK["splat"], RANK["imagine"]) == (0, 1, 2, 3)
    jobs, order, hold = Jobs(), [], threading.Event()

    def scan(job_id: str, step: Callable) -> dict:
        order.append("scan")
        assert hold.wait(WAIT_S)
        return {}

    jobs.admit_video(scan, Path("."), time.monotonic())
    wait_until(lambda: order == ["scan"])
    painting = jobs.admit_imagine(DAY, MOMENT, lambda step, stopped, preempted: order.append("paint") or {})
    training = jobs.admit_splat(DAY, MOMENT, lambda step, stopped, preempted: order.append("splat") or {"splats": 1})
    jobs.admit_track(DAY, MOMENT, lambda step, stopped, preempted: order.append("track") or {})
    assert jobs.admit_splat(DAY, MOMENT, lambda *a: {}) == training  # one job a moment
    jobs.admit_video(lambda job_id, step: order.append("second") or {}, Path("."), time.monotonic())
    hold.set()
    wait_until(lambda: (jobs.get(painting) or {})["status"] == "complete")
    assert order == ["scan", "second", "track", "splat", "paint"]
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


def test_a_scan_on_a_gpu_queues_the_track_then_the_training_then_the_painting_and_a_processor_queues_no_training(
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
        assert scanned("Stand-in GPU") == ["video", "track", "splat", "imagine"]
        assert order == ["track", "splat", "paint"]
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
