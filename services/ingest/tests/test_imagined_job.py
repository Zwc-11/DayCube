"""The painting as a job (``ingest.imagined.job``, ``api.jobs``): not queued by a scan as shipped; where ``BY_ITSELF`` is on,
queued after a video scan where the painter and a GPU are, behind every scan waiting, the card handed over and handed back whichever way it ends, and a dropped video
stopping it. The model is replaced by a stand-in ``paint.py`` that sleeps, fails or fills the mask with one colour; the
depth models by a ``Depth`` that says what was done to it. No model runs here."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imagined_room as room
import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api.jobs import Jobs
from ingest.config import PROJECT_ROOT
from ingest.imagined import Preempted, job, lift, request
from ingest.vault import Vault, read_json, read_lines

MOMENT = "mo_scan_20261020_101500"
SMALL, FEW = (96, 54), 3
WAIT_S = 20  # work that takes longer than this is stuck
GPU = {"state": "ready", "device": "Stand-in GPU", "load_s": 31.5, "warm_s": 6.25, "error": None}
CPU = GPU | {"device": "cpu"}
OFF = {"state": "off", "device": None, "load_s": None, "warm_s": None, "error": None}
PAINT = (250, 120, 20)

# Stands in for services/painter/paint.py: the same arguments (the request folder, the model), the files it leaves.
# STAND_IN: ``paints`` fills the mask, ``sleeps`` stops at step 2 until ended, ``stalls`` writes step 1 and then nothing (alive,
# but stuck), ``fails`` ends with an error.
STAND_IN = """
import json, os, sys, time
from pathlib import Path
import numpy as np

folder, model = Path(sys.argv[1]), sys.argv[2]
mode = os.environ["STAND_IN"]
(folder / "pid.txt").write_text(str(os.getpid()))
(folder / "args.txt").write_text(" ".join(sys.argv[1:]))
if mode == "fails":
    (folder / "error.txt").write_text("Traceback (most recent call last):\\nValueError: the stand-in was told to fail\\n")
    sys.exit(1)
for step in (1, 2, 3):
    (folder / "progress.txt").write_text(f"step {step}/3\\n")
    if mode == "sleeps" and step == 2 or mode == "stalls":
        time.sleep(120)
    time.sleep(0.25)
src, mask = np.load(folder / "src.npy"), np.load(folder / "mask.npy")
np.save(folder / "painted.npy", np.where(mask[..., None], np.array([250, 120, 20], np.uint8), src))
(folder / "filled.mp4").write_bytes(b"a stand-in clip")
(folder / "run.json").write_text(json.dumps({
    "model": model, "steps": 3, "seconds": 0.8, "painted_share": float(mask.mean()), "peak_gb": 1.5, "prompt": "words",
}))
"""


class Card:
    """The depth models: says what was done to it, in order, and what it is doing."""

    def __init__(self, events: list[str], status: dict[str, Any] = GPU) -> None:
        self.events, self.shown, self.fail_to_start = events, status, False

    def status(self) -> dict[str, Any]:
        return dict(self.shown)

    def close(self) -> None:
        self.events.append("close")
        self.shown = OFF

    def start(self) -> None:
        self.events.append("start")
        if self.fail_to_start:
            raise RuntimeError("The pose models' environment is not installed")
        self.shown = GPU

    def metric(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        """The metric model, for the lift of the painted pixels that met no mesh: sky everywhere, so nothing is lifted."""
        self.events.append("metric")
        return {"depth": np.ones(pictures.shape[:3], np.float32), "sky": np.ones(pictures.shape[:3], np.float32)}


@pytest.fixture
def events() -> list[str]:
    return []


@pytest.fixture
def painter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[str]) -> Path:
    """The stand-in painter as the painter pack's interpreter and script; ``events`` hears when it runs."""
    script = tmp_path / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", sys.executable)
    monkeypatch.setenv("STAND_IN", "paints")
    monkeypatch.setattr(job, "PAINT", script)
    monkeypatch.setattr(job, "POLL_S", 0.05)
    monkeypatch.setattr(request, "SIZE", SMALL)
    monkeypatch.setattr(request, "FRAMES", FEW)
    real = job.paint

    def heard(*args: Any, **more: Any) -> Any:
        events.append("paint")
        return real(*args, **more)

    monkeypatch.setattr(job, "paint", heard)
    return script


@pytest.fixture
def files(vault: Vault) -> Path:
    """A moment holding only the files ``wanted`` looks for, empty: what the job's orchestration needs, with no Open3D."""
    moment = vault.day_path(DAY) / "moments" / MOMENT
    for name in ("mesh/scene.glb", "mesh/frames/index.json", "splat/cameras.json"):
        (moment / name).parent.mkdir(parents=True, exist_ok=True)
        (moment / name).write_bytes(b"")
    return moment


@pytest.fixture
def scan(vault: Vault) -> Path:
    """The scan moment the painting is of: the box room, in its day of the vault."""
    moment = vault.day_path(DAY) / "moments" / MOMENT
    room.make_moment(moment)
    return moment


def imagine(
    vault: Vault, card: Card, steps: list, stopped: Callable[[], bool] = lambda: False, preempted: int = 0
) -> Any:
    return job.imagine(vault, card, DAY, MOMENT, lambda *told: steps.append(told), stopped, preempted)  # type: ignore[arg-type]


def lines(vault: Vault) -> list[dict]:
    return read_lines(vault.root / job.LOG)


def test_no_scan_is_painted_by_itself_until_a_painting_beats_the_fill_without_a_model(
    files: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    here = tmp_path / "python"
    here.write_text("")
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(here))
    assert job.BY_ITSELF is False and not job.wanted(SimpleNamespace(status=lambda: GPU), files)  # type: ignore[arg-type]


def test_a_scan_is_painted_only_where_the_pack_is_installed_and_the_models_run_on_a_gpu(
    files: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    here = tmp_path / "python"
    here.write_text("")
    monkeypatch.setattr(job, "BY_ITSELF", True)
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(here))
    assert job.painter_python() == here
    assert job.wanted(SimpleNamespace(status=lambda: GPU), files)  # type: ignore[arg-type]
    for device in (CPU, OFF):  # on a processor a painting would take days; with no models there is no GPU to know of
        assert not job.wanted(SimpleNamespace(status=lambda device=device: device), files)  # type: ignore[arg-type]
    assert not job.wanted(None, files)  # an API that keeps no depth models
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(tmp_path / "nowhere"))
    assert job.painter_python() is None and not job.wanted(SimpleNamespace(status=lambda: GPU), files)  # type: ignore[arg-type]
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(here))
    (files / "mesh" / "scene.glb").unlink()  # a scan with no mesh has nothing to paint behind
    assert not job.wanted(SimpleNamespace(status=lambda: GPU), files)  # type: ignore[arg-type]


def test_the_model_the_job_asks_for_is_the_one_the_desktop_pack_downloads() -> None:
    """The two sit in different languages (``job.MODEL_ID``, ``packs.rs``): one line each, and this test between them."""
    packs = (PROJECT_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "packs.rs").read_text(encoding="utf-8")
    assert f'pub const PAINTER_MODEL: &str = "{job.MODEL_ID}";' in packs


def test_the_painters_steps_are_read_from_its_last_line(tmp_path: Path) -> None:
    assert job.progress(tmp_path) is None
    (tmp_path / "progress.txt").write_text("loading the models\n")
    assert job.progress(tmp_path) is None
    (tmp_path / "progress.txt").write_text(
        "loading the models\nstep 3/30\nstep 4/30\nstep 5/"
    )  # the last is half written
    assert job.progress(tmp_path) == (4, 30)
    (tmp_path / "progress.txt").write_text("step 29/30\nstep 30/30\ndecoding\n")
    assert job.progress(tmp_path) == (30, 30)


def test_a_painting_hands_over_the_card_paints_and_takes_the_card_back(
    vault: Vault, scan: Path, painter: Path, events: list[str]
) -> None:
    steps: list[tuple[str, int, int]] = []
    result = imagine(vault, Card(events), steps, preempted=0)
    lifts = ["metric"] * events.count("metric")  # the lift asks the models after they start (not without the cameras)
    assert events == ["close", "paint", "start", *lifts]  # closed before the painter runs, started when it ends
    assert [step for step in steps if step[2]] == [(job.STEP, k, 3) for k in (1, 2, 3)]
    assert steps[0] == (job.IMAGINING, 0, 0) and steps[-1] == (job.IMAGINED, 0, 0)
    points = np.frombuffer((scan / "imagined" / "points.bin").read_bytes(), lift.RECORD)
    assert len(points) > 0 and (points["rgb"] == PAINT).all()
    assert result.pop("seconds") > 0
    assert result == {
        "day": DAY, "moment": MOMENT, "points": len(points), "painted_share": read_json(scan / "scene.json")["imagined"]["painted_share"],
        "views": read_json(scan / "imagined" / "imagined.json")["views"], "sampler": None, "steps": 3, "peak_gb": 1.5,
    }  # fmt: skip
    assert read_json(scan / "scene.json")["imagined"]["points"] == "imagined/points.bin"
    assert not (vault.root / "derived" / "imagined" / DAY / MOMENT).exists()  # the working folder is gone
    (line,) = lines(vault)
    assert (line["status"], line["moment"], line["points"], line["preempted"]) == ("complete", MOMENT, len(points), 0)
    assert line["depth_close_s"] >= 0
    assert line["depth_restart"] == {"load_s": 31.5, "warm_s": 6.25}  # what the hand-over cost the next drop
    assert line["run"]["peak_gb"] == 1.5 and "prompt" not in line["run"]
    assert line["request"]["real_share"] > 0
    assert line["views"] == result["views"] and line["lifted"]["frames"] == 0  # the stand-in's models see only sky


def test_the_painter_is_asked_for_the_pinned_model_in_its_own_folder(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    kept: list[Path] = []
    real = job.paint
    monkeypatch.setattr(
        job, "paint", lambda python, folder, *rest: (kept.append(folder), real(python, folder, *rest))[1]
    )
    imagine(vault, Card(events), [])
    assert kept == [vault.root / "derived" / "imagined" / DAY / MOMENT]
    assert job.MODEL_ID == "Wan-AI/Wan2.1-VACE-1.3B-diffusers"


def test_a_dropped_video_ends_the_painter_and_gives_the_card_back(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAND_IN", "sleeps")
    folder = vault.root / "derived" / "imagined" / DAY / MOMENT
    steps: list[tuple[str, int, int]] = []

    def stopped() -> bool:
        return (folder / "progress.txt").is_file() and "2/3" in (folder / "progress.txt").read_text()

    with pytest.raises(Preempted):
        imagine(vault, Card(events), steps, stopped, preempted=1)
    assert events == ["close", "paint", "start"]  # the models are started again, though the painting is not finished
    assert all(step[0] != job.IMAGINED for step in steps)  # it does not say it is done
    assert not (scan / "imagined").exists() and "imagined" not in read_json(scan / "scene.json")
    assert not folder.exists()
    (line,) = lines(vault)
    assert (line["status"], line["preempted"]) == ("preempted", 1) and "depth_restart" in line


def test_the_painter_that_was_stopped_is_gone_when_the_stop_returns(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAND_IN", "sleeps")
    seen: list[int] = []
    folder = vault.root / "derived" / "imagined" / DAY / MOMENT

    def stopped() -> bool:
        pid = folder / "pid.txt"
        if pid.is_file() and pid.read_text() and (folder / "progress.txt").is_file():
            seen.append(int(pid.read_text()))
            return True
        return False

    with pytest.raises(Preempted):
        imagine(vault, Card(events), [], stopped)
    assert seen
    with pytest.raises(ProcessLookupError):
        os.kill(seen[0], 0)  # its card memory is free: the process is not there, nor a zombie that holds it


def test_a_painter_that_writes_no_progress_for_the_stall_limit_is_ended_and_the_painting_fails(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAND_IN", "stalls")
    monkeypatch.setattr(job, "STALL_S", 1.0)
    folder = vault.root / "derived" / "imagined" / DAY / MOMENT
    began = time.monotonic()
    with pytest.raises(RuntimeError, match=job.STALLED):
        imagine(vault, Card(events), [])
    assert time.monotonic() - began < WAIT_S  # not the stand-in's two minutes
    assert events == ["close", "paint", "start"]  # ended as for a drop: the card comes back
    with pytest.raises(ProcessLookupError):
        os.kill(int((folder / "pid.txt").read_text()), 0)  # the painter is gone
    (line,) = lines(vault)
    assert (line["status"], line["error"]) == ("failed", job.STALLED) and not (scan / "imagined").exists()


def test_a_painting_that_fails_is_followed_by_its_moments_training_without_painted_views(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingest.splat import run

    monkeypatch.setenv("STAND_IN", "stalls")
    monkeypatch.setattr(job, "STALL_S", 1.0)
    jobs, order = Jobs(), []
    painting = jobs.admit_imagine(DAY, MOMENT, lambda *a: order.append("paint") or imagine(vault, Card(events), []))
    training = jobs.admit_splat(DAY, MOMENT, lambda *a: order.append("splat") or {"views": run.has_views(scan)})
    wait_until(lambda: (jobs.get(training) or {})["status"] == "complete")
    assert ((jobs.get(painting) or {})["status"], (jobs.get(painting) or {})["message"]) == ("failed", job.STALLED)
    assert order == ["paint", "splat"] and (jobs.get(training) or {})["result"] == {"views": False}


def test_a_painter_that_fails_is_a_message_for_a_person_and_the_card_still_comes_back(
    vault: Vault,
    scan: Path,
    painter: Path,
    events: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("STAND_IN", "fails")
    with pytest.raises(RuntimeError, match=job.FAILED):
        imagine(vault, Card(events), [])
    assert events == ["close", "paint", "start"]
    assert "the stand-in was told to fail" in caplog.text
    folder = vault.root / "derived" / "imagined" / DAY / MOMENT
    assert (folder / "error.txt").is_file() and (folder / "paint.log").is_file() and not list(folder.glob("*.npy"))
    (line,) = lines(vault)
    assert line["status"] == "failed" and not (scan / "imagined").exists()


def test_a_painting_without_the_pack_says_how_to_install_it(
    vault: Vault, scan: Path, events: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(tmp_path / "nowhere"))
    with pytest.raises(RuntimeError, match="Imagined views"):
        imagine(vault, Card(events), [])
    assert events == []  # the card is not touched


def test_a_depth_that_will_not_start_does_not_lose_the_painting(
    vault: Vault, scan: Path, painter: Path, events: list[str]
) -> None:
    card = Card(events)
    card.fail_to_start = True
    result = imagine(vault, card, [])
    assert result["points"] > 0 and events == ["close", "paint", "start"]  # nothing lifted: the models are not there
    assert lines(vault)[0]["depth_restart"] == {"load_s": None, "warm_s": None}  # off: the next scan says why


def test_the_depth_models_are_waited_for_so_that_what_they_cost_is_on_record(
    vault: Vault, scan: Path, painter: Path, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    card = Card(events)
    states = iter([{**GPU, "state": "loading", "device": None}, {**GPU, "state": "loading", "device": None}, GPU])
    card.start = lambda: events.append("start")  # type: ignore[method-assign]
    card.status = lambda: dict(next(states, GPU))  # type: ignore[method-assign]
    monkeypatch.setattr(job, "RESTART_S", 30)
    assert job.restart(card) == {"load_s": 31.5, "warm_s": 6.25}  # type: ignore[arg-type]


# The jobs: what waits and what gives way.


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, "stuck"
        time.sleep(0.01)


def scanned(order: list[str], name: str, hold: threading.Event | None = None) -> Callable[[str, Callable], dict]:
    def scan(job_id: str, step: Callable) -> dict:
        order.append(name)
        if hold is not None:
            assert hold.wait(WAIT_S)
        return {"day": DAY, "moment": MOMENT}

    return scan


def test_a_painting_gives_way_to_a_video_and_begins_again_after_it() -> None:
    jobs, order, begun = Jobs(), [], threading.Event()

    def paints(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        order.append(f"paint {preempted}")
        begun.set()
        if preempted == 0:
            wait_until(stopped)  # runs until a video is dropped
            raise Preempted
        return {"day": DAY, "moment": MOMENT, "points": 7, "painted_share": 0.5}

    painting = jobs.admit_imagine(DAY, MOMENT, paints)
    assert begun.wait(WAIT_S)
    video = jobs.admit_video(scanned(order, "video"), Path("."), time.monotonic())
    wait_until(lambda: (jobs.get(painting) or {})["status"] == "complete")
    assert order == ["paint 0", "video", "paint 1"]
    done = jobs.get(painting)
    assert done is not None and (done["kind"], done["moment"], done["preempted"], done["pct"]) == (
        "imagine",
        MOMENT,
        1,
        100,
    )
    assert done["result"]["points"] == 7
    video_job = jobs.get(video)
    assert video_job is not None and video_job["status"] == "complete" and video_job["kind"] == "video"


def test_a_painting_waits_for_every_scan_that_is_waiting_not_only_the_one_before_it() -> None:
    jobs, order, hold = Jobs(), [], threading.Event()
    jobs.admit_video(scanned(order, "first", hold), Path("."), time.monotonic())
    wait_until(lambda: order == ["first"])
    painting = jobs.admit_imagine(DAY, MOMENT, lambda step, stopped, preempted: order.append("paint") or {})
    assert jobs.dropped() is False  # a painting is not a video: it does not stop another
    jobs.admit_video(scanned(order, "second"), Path("."), time.monotonic())
    assert jobs.dropped() is True
    hold.set()
    wait_until(lambda: (jobs.get(painting) or {})["status"] == "complete")
    assert order == ["first", "second", "paint"]
    assert jobs.dropped() is False


def test_a_moment_is_painted_by_one_job_at_a_time_and_again_after_it_ends() -> None:
    jobs, release = Jobs(), threading.Event()

    def paints(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        assert release.wait(WAIT_S)
        return {}

    first = jobs.admit_imagine(DAY, MOMENT, paints)
    assert jobs.admit_imagine(DAY, MOMENT, paints) == first
    other = jobs.admit_imagine(DAY, "mo_other", paints)
    assert other != first
    release.set()
    wait_until(lambda: all((jobs.get(key) or {})["status"] == "complete" for key in (first, other)))
    assert jobs.admit_imagine(DAY, MOMENT, paints) not in (first, other)


def test_the_painting_tells_its_steps_as_the_job_message() -> None:
    jobs, messages = Jobs(), []

    def paints(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        step(job.IMAGINING, 0, 0)
        step(job.STEP, 12, 30)
        messages.append(jobs.latest("imagine", MOMENT))
        return {}

    key = jobs.admit_imagine(DAY, MOMENT, paints)
    wait_until(lambda: (jobs.get(key) or {})["status"] == "complete")
    (during,) = messages
    assert (during["message"], during["pct"], during["total"]) == (
        "Imagining what the video did not see, step 12 of 30",
        40,
        30,
    )


def test_a_painting_that_breaks_says_so_in_words_for_a_person() -> None:
    def meant(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        raise RuntimeError(job.FAILED)

    def unmeant(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        return {"half": 1 / 0}

    jobs = Jobs()
    saying = jobs.admit_imagine(DAY, MOMENT, meant)
    wait_until(lambda: (jobs.get(saying) or {})["status"] == "failed")
    assert (jobs.get(saying) or {})["message"] == job.FAILED
    odd = jobs.admit_imagine(DAY, "mo_odd", unmeant)
    wait_until(lambda: (jobs.get(odd) or {})["status"] == "failed")
    assert (jobs.get(odd) or {})["message"] == "What the video did not see could not be imagined"


# Through the API.


@pytest.fixture
def api(
    client: TestClient, vault: Vault, scan: Path, monkeypatch: pytest.MonkeyPatch, events: list[str]
) -> list[tuple]:
    """A scan that answers with the box room's moment, a painting that is only noted, and the models of a GPU. Returns
    the paintings that were started."""
    started: list[tuple] = []

    def noted(
        vault: Vault, depth: Any, day: str, moment: str, step: Callable, stopped: Callable, preempted: int
    ) -> dict:
        started.append((day, moment, preempted))
        return {"day": day, "moment": moment, "points": 3, "painted_share": 0.25}

    monkeypatch.setattr(job, "imagine", noted)
    monkeypatch.setattr(
        "ingest.videoscan.run.scan_video",
        lambda vault, video, **options: {"day": DAY, "moment": MOMENT, "capture": {}, "splat": {}, "mesh": None},
    )
    client.app.state.depth = Card(events)  # type: ignore[attr-defined]
    monkeypatch.setattr(client.app.state.store, "update", lambda day: None)  # type: ignore[attr-defined]
    return started


def drop(client: TestClient, auth: dict[str, str]) -> str:
    return client.post("/videos", content=b"video bytes", headers=auth).json()["job_id"]


def finished(client: TestClient, job_id: str) -> dict:
    wait_until(lambda: client.get(f"/jobs/{job_id}").json()["status"] in ("complete", "failed"))
    return client.get(f"/jobs/{job_id}").json()


def test_a_scan_that_is_done_queues_its_painting_and_the_job_is_found_by_moment(
    client: TestClient, auth: dict[str, str], api: list[tuple], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    here = tmp_path / "python"
    here.write_text("")
    monkeypatch.setattr(job, "BY_ITSELF", True)
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(here))
    assert client.get("/jobs", params={"kind": "imagine", "moment": MOMENT}).json() is None  # none yet
    assert finished(client, drop(client, auth))["status"] == "complete"
    wait_until(
        lambda: (
            (client.get("/jobs", params={"kind": "imagine", "moment": MOMENT}).json() or {}).get("status") == "complete"
        )
    )
    found = client.get("/jobs", params={"kind": "imagine", "moment": MOMENT}).json()
    assert (found["kind"], found["stage"], found["moment"], found["date"], found["preempted"]) == (
        "imagine",
        "imagine",
        MOMENT,
        DAY,
        0,
    )
    assert found["result"] == {"day": DAY, "moment": MOMENT, "points": 3, "painted_share": 0.25}
    assert api == [(DAY, MOMENT, 0)]
    assert client.get(f"/jobs/{found['id']}").json()["kind"] == "imagine"
    assert client.get("/jobs", params={"kind": "imagine", "moment": "mo_nothing"}).json() is None
    assert client.get("/jobs", params={"kind": "video", "moment": MOMENT}).json() is None  # a video job has no moment
    assert client.get("/jobs", params={"kind": "imagine"}).status_code == 422


@pytest.mark.parametrize(
    ("by_itself", "installed", "status"),
    [(False, True, GPU), (True, False, GPU), (True, True, CPU), (True, True, OFF)],
    ids=["as shipped", "no pack", "cpu", "no models"],
)
def test_a_scan_is_not_followed_by_a_painting_as_shipped_nor_without_the_pack_or_a_gpu(
    client: TestClient,
    auth: dict[str, str],
    api: list[tuple],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    events: list[str],
    by_itself: bool,
    installed: bool,
    status: dict,
) -> None:
    here = tmp_path / "python"
    here.write_text("")
    monkeypatch.setattr(job, "BY_ITSELF", by_itself)
    monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(here if installed else tmp_path / "nowhere"))
    client.app.state.depth = Card(events, status)  # type: ignore[attr-defined]
    assert finished(client, drop(client, auth))["status"] == "complete"
    time.sleep(0.2)
    assert api == [] and client.get("/jobs", params={"kind": "imagine", "moment": MOMENT}).json() is None


def test_the_job_of_a_painting_is_a_job_like_any_other(client: TestClient) -> None:
    jobs: Jobs = client.app.state.jobs  # type: ignore[attr-defined]
    key = jobs.admit_imagine(DAY, MOMENT, lambda step, stopped, preempted: {"points": 0})
    found = finished(client, key)
    assert found["status"] == "complete" and found["pct"] == 100 and found["stage"] == "imagine"
    assert json.dumps(found)  # nothing in it that JSON cannot carry
