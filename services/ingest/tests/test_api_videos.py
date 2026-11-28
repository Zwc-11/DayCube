"""``POST /videos`` (api/videos.py): a dropped video is kept in the inbox while a job scans it, and
removed when the job ends; what the scan has seen so far is served while it runs (api/live.py), and each
scan leaves its timeline in the log. The scan itself is replaced by a stand-in: no model runs here."""

import logging
import shutil
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api import create_app
from ingest.api.jobs import Jobs
from ingest.config import Settings
from ingest.vault import Vault, read_lines
from ingest.videoscan import run

MOMENT = "mo_scan_20261020_101500"
MODIFIED_MS = 1_700_000_000_000  # 2023-11-14, a time no test run is at
WAIT_S = 10  # a job that takes longer than this is stuck
HALFWAY = f"{run.MEASURING} 2 of 4"  # where the stand-in stops when asked to hold
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg for the live view's JPEGs")
MAPS, PICTURE = (24, 32), (48, 64)  # the stand-in's depth maps and pictures (h, w)
DEPTH_K = np.array([[50.0, 0, 16], [0, 50.0, 12], [0, 0, 1]])  # at the maps' size
OFF = {"state": "off", "device": None, "load_s": None, "warm_s": None, "error": None}


class StandIn:
    """Replaces ``scan_video``: records what it was handed (the file as it was while the scan ran),
    goes through the steps of a scan (four depth windows, the first two done at ``hold``), says a terminal's
    lines, paths among them, and answers with a day and a moment. ``hold`` stops it until released. With ``live``
    it publishes what a scan does: the first picture (and stops there while ``first_hold`` is set), then its first
    two windows, six keyframes and ten."""

    def __init__(self, vault: Vault) -> None:
        self.inbox = vault.root / "inbox" / "videos"
        self.calls: list[dict] = []
        self.indexed: list[str] = []
        self.active = self.most = 0
        self.hold: threading.Event | None = None
        self.first_hold: threading.Event | None = None
        self.live = False
        self.fail: Exception | None = None
        self.messages: list[str] = []  # every message the job was given, in order
        self.lock = threading.Lock()

    def __call__(
        self,
        vault: Vault,
        video: Path,
        *,
        say: Callable[[str], None] = print,
        step: Callable[[str, int, int], None],
        **options: object,
    ) -> dict:
        with self.lock:
            self.active += 1
            self.most = max(self.most, self.active)
            self.calls.append(
                {"video": video, "bytes": video.read_bytes(), "mtime": video.stat().st_mtime, "options": options}
            )
        try:
            say(f"{video.name}: 12.3 s, 120 scanned, 40 keyframes")
            step(run.READING, 0, 0)
            step(run.STARTING, 0, 0)
            if self.live:
                options["live"].first(  # type: ignore[attr-defined]
                    np.full((*PICTURE, 3), 90, np.uint8),
                    {"K": DEPTH_K[None], "depth": np.full((1, *MAPS), 2.0, np.float32)},
                )
                if self.first_hold is not None:
                    assert self.first_hold.wait(WAIT_S), "the stand-in was never released"
            for finished in (1, 2):
                say(f"window {finished}:{finished + 6} of 24")
                if self.live:
                    keyframes = 2 + 4 * finished  # six, then ten
                    options["live"].grown(  # type: ignore[attr-defined]
                        np.full((10, *PICTURE, 3), 90, np.uint8), np.arange(10) / 10,
                        {"c2w": np.tile(np.eye(4), (keyframes, 1, 1)), "K": np.tile(DEPTH_K, (keyframes, 1, 1)),
                         "depth": np.full((keyframes, *MAPS), 2.0, np.float32)},
                    )  # fmt: skip
                step(run.MEASURING, finished, 4)
            if self.hold is not None:
                assert self.hold.wait(WAIT_S), "the stand-in was never released"
            if self.fail is not None:
                raise self.fail
            step(run.MEASURING, 4, 4)
            step(run.SCALING, 0, 0)
            step(run.FILING, 0, 0)
            say(f"Point preview: 9 points in {video.parent / 'splat' / 'lidar.splat'}")
            step(run.PREVIEW, 0, 0)
            return {
                "day": DAY,
                "moment": MOMENT,
                "capture": {"duration_s": 12.3, "keyframes": 40},
                "splat": {},
                "mesh": None,
            }
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def scan(vault: Vault, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> StandIn:
    stand_in = StandIn(vault)
    monkeypatch.setattr("ingest.videoscan.run.scan_video", stand_in)
    jobs, update = client.app.state.jobs, client.app.state.jobs.update

    def record(job_id: str, **changes: object) -> None:
        if "message" in changes:
            stand_in.messages.append(str(changes["message"]))
        update(job_id, **changes)

    monkeypatch.setattr(jobs, "update", record)
    monkeypatch.setattr(client.app.state.store, "update", lambda day: stand_in.indexed.append(day))
    return stand_in


def drop(client: TestClient, auth: dict[str, str], data: bytes = b"video bytes", **query: object) -> httpx.Response:
    return client.post("/videos", params=query, content=data, headers=auth)


def ended(job: dict) -> bool:
    return job["status"] in ("complete", "failed")


def wait_for(client: TestClient, job_id: str, until: Callable[[dict], bool] = ended) -> dict:
    deadline = time.monotonic() + WAIT_S
    while not until(job := client.get(f"/jobs/{job_id}").json()):
        assert time.monotonic() < deadline, job
        time.sleep(0.01)
    return job


def test_a_dropped_video_is_scanned_in_a_job_and_its_copy_removed(
    client: TestClient, auth: dict[str, str], scan: StandIn, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="daycube.api")
    response = drop(client, auth, b"the bytes", name="walk.mp4", modified=MODIFIED_MS)
    assert response.status_code == 202
    job = wait_for(client, response.json()["job_id"])
    assert (job["stage"], job["status"], job["result"]) == ("video", "complete", {"day": DAY, "moment": MOMENT})
    assert (job["message"], job["pct"]) == ("Updating search", 100)
    # What the scan was handed: the bytes, named as the file was, dated as the file was.
    (call,) = scan.calls
    assert (call["video"].name, call["bytes"], call["mtime"]) == ("walk.mp4", b"the bytes", MODIFIED_MS / 1000)
    assert call["video"].is_relative_to(scan.inbox)
    assert set(call["options"]) == {
        "depth",
        "live",
    }  # the API's models (none here) and the live view; the rest are the CLI's defaults
    assert scan.indexed == [DAY]  # the day's search records were brought up to date
    assert list(scan.inbox.iterdir()) == []


def test_the_job_says_the_step_it_is_at_and_never_a_terminal_line(
    client: TestClient, auth: dict[str, str], scan: StandIn, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="daycube.api")
    scan.hold = threading.Event()
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    job = wait_for(client, job_id, lambda job: job["message"] == HALFWAY)
    # Half-way through the depth windows: the count is the step's own, and so is how far it is.
    assert (job["status"], job["stage"], job["pct"], job["total"]) == ("running", "video", 50, 4)
    scan.hold.set()
    job = wait_for(client, job_id)
    assert (job["status"], job["message"]) == ("complete", "Updating search")
    # Every message the job was given is a step, in the order they came, and none holds a path.
    assert scan.messages == [
        run.READING,
        run.STARTING,
        f"{run.MEASURING} 1 of 4",
        HALFWAY,
        f"{run.MEASURING} 4 of 4",
        run.SCALING,
        run.FILING,
        run.PREVIEW,
        "Updating search",
    ]
    assert not [m for m in scan.messages if "/" in m or "\\" in m or "walk.mp4" in m]
    # The terminal's lines went to the log, paths and all.
    assert "walk.mp4: 12.3 s, 120 scanned, 40 keyframes" in caplog.text and "lidar.splat" in caplog.text


def test_a_step_with_no_count_leaves_the_percentage_as_it_was() -> None:
    jobs = Jobs()
    with jobs.lock:
        job_id = jobs.register("video", None)
    jobs.tell(job_id, run.MEASURING, 3, 4)
    job = jobs.get(job_id)
    assert job is not None and (job["message"], job["pct"], job["total"]) == (f"{run.MEASURING} 3 of 4", 75, 4)
    jobs.tell(job_id, run.SCALING, 0, 0)
    job = jobs.get(job_id)
    assert job is not None and (job["message"], job["pct"], job["total"]) == (run.SCALING, 75, 0)  # none made up


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (RuntimeError("The pose models' environment is not installed: uv sync --project services/poses"), True),
        (ValueError("walk.mp4: 3 keyframes, and a world needs 6: the camera has to move"), True),
        (KeyError("an internal detail"), False),
        (OSError("another internal detail"), False),
    ],
)
def test_a_failed_scan_says_why_when_the_reason_is_meant_for_people(
    client: TestClient,
    auth: dict[str, str],
    scan: StandIn,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    said: bool,
) -> None:
    scan.fail = error
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    job = wait_for(client, job_id)
    assert job["status"] == "failed" and "result" not in job
    assert job["message"] == (str(error) if said else "The video could not be scanned")
    assert said or "Video scan failed" in caplog.text  # a bug is logged, not shown
    assert list(scan.inbox.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("../../x.mp4", "x.mp4"),
        ("..\\..\\x.mp4", "x.mp4"),
        ("/etc/passwd.mp4", "passwd.mp4"),
        ("C:\\Windows\\Temp\\y.mov", "y.mov"),
        ("my walk (1).mp4", "my_walk_1_.mp4"),
        ("..", "video"),
        ("a/..", "video"),
        ("", "video"),
        ("live", "video"),  # the name of the folder that holds the live view, beside the copy
        ("a" * 500 + ".mp4", "a" * 124 + ".mp4"),
    ],
)
def test_a_hostile_name_cannot_leave_the_inbox(
    client: TestClient, auth: dict[str, str], vault: Vault, scan: StandIn, name: str, kept: str
) -> None:
    before = set(vault.root.parent.rglob("*"))
    job_id = drop(client, auth, name=name).json()["job_id"]
    assert wait_for(client, job_id)["status"] == "complete"
    (call,) = scan.calls
    assert call["video"].name == kept
    assert call["video"].parent.parent == scan.inbox  # one folder of its own, straight under the inbox
    logs = vault.root / "logs"  # where the scan's line is written
    assert set(vault.root.parent.rglob("*")) - before <= {scan.inbox.parent, scan.inbox, logs, logs / "scans.jsonl"}


def test_no_name_is_a_video(client: TestClient, auth: dict[str, str], scan: StandIn) -> None:
    assert wait_for(client, drop(client, auth).json()["job_id"])["status"] == "complete"
    assert scan.calls[0]["video"].name == "video"


def test_without_the_vault_token_nothing_is_kept_or_scanned(client: TestClient, vault: Vault, scan: StandIn) -> None:
    assert client.post("/videos", content=b"x").status_code == 401
    assert client.post("/videos", content=b"x", headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert not scan.inbox.exists() and scan.calls == []


def test_a_second_video_waits_until_the_first_ends(client: TestClient, auth: dict[str, str], scan: StandIn) -> None:
    scan.hold = threading.Event()
    first = drop(client, auth, name="a.mp4").json()["job_id"]
    second = drop(client, auth, name="b.mp4").json()["job_id"]
    third = drop(client, auth, name="c.mp4").json()["job_id"]
    wait_for(client, first, lambda job: job["message"] == HALFWAY)
    # The others are admitted and wait; nothing else has begun.
    assert [client.get(f"/jobs/{job}").json()["status"] for job in (first, second, third)] == [
        "running", "queued", "queued"
    ]  # fmt: skip
    assert [call["video"].name for call in scan.calls] == ["a.mp4"]
    scan.hold.set()
    for job in (first, second, third):
        assert wait_for(client, job)["status"] == "complete"
    assert [call["video"].name for call in scan.calls] == ["a.mp4", "b.mp4", "c.mp4"]  # in the order dropped
    assert scan.most == 1
    assert list(scan.inbox.iterdir()) == []


def test_a_refused_upload_leaves_nothing_in_the_inbox(
    client: TestClient, auth: dict[str, str], scan: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ingest.api.videos.MAX_BYTES", 4)
    assert drop(client, auth, b"12345", name="big.mp4").status_code == 413
    assert list(scan.inbox.iterdir()) == []
    monkeypatch.setattr("ingest.api.jobs.MAX_JOBS", 1)
    scan.hold = threading.Event()
    first = drop(client, auth, b"1234", name="a.mp4")
    assert first.status_code == 202
    assert drop(client, auth, b"1234", name="b.mp4").status_code == 429  # the registry is full of active jobs
    assert [video.name for video in scan.inbox.glob("*/*")] == ["a.mp4"]
    scan.hold.set()
    wait_for(client, first.json()["job_id"])


def live_url(job_id: str, name: str = "") -> str:
    return f"/jobs/{job_id}/live" + (f"/{name}" if name else "")


def logged(vault: Vault) -> list[dict]:
    return read_lines(vault.root / "logs" / "scans.jsonl")


@needs_ffmpeg
def test_the_live_view_is_served_while_the_scan_runs_and_gone_when_it_ends(
    client: TestClient, auth: dict[str, str], vault: Vault, scan: StandIn
) -> None:
    client.app.state.depth = SimpleNamespace(status=lambda: {"device": "Stand-in GPU"}, last_call_s=0.3214)
    scan.live, scan.first_hold, scan.hold = True, threading.Event(), threading.Event()
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    wait_for(client, job_id, lambda job: "first_live_ms" in job["timeline"])
    response = client.get(live_url(job_id))
    assert response.status_code == 200 and response.headers["content-type"] == "application/json"
    first = response.json()
    assert (first["version"], first["stage"], [f["key"] for f in first["frames"]]) == (1, "first", ["first"])
    (frame,) = first["frames"]
    assert (frame["index"], frame["t"], frame["image"], frame["depth"]) == (
        0, 0.0, {"name": "first.jpg", "w": 64, "h": 48}, {"name": "first.f16", "w": 32, "h": 24}
    )  # fmt: skip
    assert np.array(frame["K"]) == pytest.approx(
        np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
    )  # at the picture
    picture, depth = client.get(live_url(job_id, "first.jpg")), client.get(live_url(job_id, "first.f16"))
    assert (picture.status_code, picture.headers["content-type"], picture.content[:2]) == (
        200,
        "image/jpeg",
        b"\xff\xd8",
    )
    assert (depth.status_code, depth.headers["content-type"]) == (200, "application/octet-stream")
    assert np.frombuffer(depth.content, "<f2").tolist() == [2.0] * (24 * 32)

    # Only the names that frames.json lists: not a file the folder holds, not one beside it, not a way out of it.
    (folder,) = scan.inbox.iterdir()
    (folder / "live" / "unlisted.jpg").write_bytes(b"x")
    for name in (
        "unlisted.jpg",
        "k000.jpg",
        "frames.json",
        "walk.mp4",
        "%2e%2e",  # (a bare ``..`` never reaches the server: the client folds it into the path)
        "..%2Fwalk.mp4",
        "..%2F..%2F.token",
    ):
        assert client.get(live_url(job_id, name)).status_code == 404, name

    scan.first_hold.set()
    job = wait_for(client, job_id, lambda job: job["message"] == HALFWAY)
    grown = client.get(live_url(job_id)).json()
    assert (grown["version"], grown["stage"]) == (3, "windows")  # the first frame, then one version for each window
    assert [f["key"] for f in grown["frames"]] == [f"k{k:03d}" for k in range(10)]  # the first frame's entry is gone
    assert client.get(live_url(job_id, "first.jpg")).status_code == 404
    assert client.get(live_url(job_id, "k009.f16")).status_code == 200
    # The timeline so far, in the order it came; the device and the first frame's call are the models'.
    assert list(job["timeline"]) == ["received_ms", "first_live_ms", "device", "model_call_s", "first_window_ms"]
    assert job["timeline"]["device"] == "Stand-in GPU" and job["timeline"]["model_call_s"] == 0.321
    times = [job["timeline"][k] for k in ("received_ms", "first_live_ms", "first_window_ms")]
    assert times == sorted(times) and 0 <= times[0] < WAIT_S * 1000

    # The viewer's measure arrives while the scan runs: it is in the timeline, and in the line the scan ends with.
    assert client.post(f"/jobs/{job_id}/seen", json={"first_3d_ms": 1234.5}, headers=auth).status_code == 204
    scan.hold.set()
    job = wait_for(client, job_id)
    assert list(job["timeline"])[-2:] == ["first_3d_ms", "complete_ms"] and job["timeline"]["first_3d_ms"] == 1234.5
    assert job["timeline"]["first_window_ms"] <= job["timeline"]["complete_ms"]
    assert client.get(live_url(job_id)).status_code == 404  # the copy is gone, and the folder with it
    assert client.get(live_url(job_id, "k009.f16")).status_code == 404
    (line,) = logged(vault)
    assert datetime.fromisoformat(line.pop("at")).tzinfo is not None
    assert line == {"name": "walk.mp4", "video_s": 12.3, "keyframes": 40, "timeline": job["timeline"],
                    "device": "Stand-in GPU", "status": "complete"}  # fmt: skip


def test_a_scan_waiting_its_turn_has_published_nothing_and_an_unknown_job_has_no_view(
    client: TestClient, auth: dict[str, str], scan: StandIn
) -> None:
    scan.hold = threading.Event()
    first = drop(client, auth, name="a.mp4").json()["job_id"]
    second = drop(client, auth, name="b.mp4").json()["job_id"]
    wait_for(client, first, lambda job: job["message"] == HALFWAY)
    assert client.get(live_url(second)).json() == {"version": 0, "stage": "none", "frames": []}
    assert client.get(live_url(second, "first.jpg")).status_code == 404
    index = client.post(f"/ingest/{DAY}", json={"steps": ["index"]}, headers=auth).json()["job_id"]  # not a video's
    for job_id in ("unknown", index):
        assert client.get(live_url(job_id)).status_code == 404
        assert client.post(f"/jobs/{job_id}/seen", json={"first_3d_ms": 1}, headers=auth).status_code == 404
    assert "timeline" not in client.get(f"/jobs/{index}").json()
    scan.hold.set()
    wait_for(client, second)


def test_the_job_has_its_timeline_from_the_moment_the_post_arrived(
    client: TestClient, auth: dict[str, str], scan: StandIn
) -> None:
    scan.hold = threading.Event()
    job_id = drop(client, auth, name="a.mp4").json()["job_id"]
    job = wait_for(client, job_id, lambda job: job["message"] == HALFWAY)
    assert list(job["timeline"]) == ["received_ms"] and 0 <= job["timeline"]["received_ms"] < WAIT_S * 1000
    scan.hold.set()
    assert list(wait_for(client, job_id)["timeline"]) == ["received_ms", "complete_ms"]  # no live view, no such marks
    streamed = client.get(f"/jobs/{job_id}?stream=1").text
    assert '"timeline": {"received_ms"' in streamed


def test_a_first_3d_that_arrives_after_the_scan_ended_is_a_line_of_its_own(
    client: TestClient, auth: dict[str, str], vault: Vault, scan: StandIn
) -> None:
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    wait_for(client, job_id)
    assert client.post(f"/jobs/{job_id}/seen", json={"first_3d_ms": 2500}, headers=auth).status_code == 204
    scanned, seen = logged(vault)
    assert (scanned["status"], "first_3d_ms" in scanned["timeline"]) == ("complete", False)
    assert set(seen) == {"at", "job", "first_3d_ms"} and (seen["job"], seen["first_3d_ms"]) == (job_id, 2500)
    assert (
        client.get(f"/jobs/{job_id}").json()["timeline"].get("first_3d_ms") is None
    )  # the job's record is as it ended


@pytest.mark.parametrize("body", [{"first_3d_ms": -1}, {"first_3d_ms": "soon"}, {}, {"first_3d_ms": 1, "more": 2}])
def test_the_viewers_measure_needs_the_token_and_a_number_of_milliseconds(
    client: TestClient, auth: dict[str, str], scan: StandIn, body: dict
) -> None:
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    wait_for(client, job_id)
    assert client.post(f"/jobs/{job_id}/seen", json={"first_3d_ms": 5}).status_code == 401
    assert client.post(f"/jobs/{job_id}/seen", json=body, headers=auth).status_code == 422


def test_a_scan_that_fails_leaves_its_line_with_the_marks_it_reached(
    client: TestClient, auth: dict[str, str], vault: Vault, scan: StandIn
) -> None:
    scan.fail = RuntimeError("The depth models failed")
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    assert wait_for(client, job_id)["status"] == "failed"
    ((line,),) = [logged(vault)]
    assert (line["status"], line["keyframes"], line["video_s"], line["device"]) == ("failed", None, None, None)
    assert list(line["timeline"]) == ["received_ms"]


def test_health_says_what_the_depth_models_are_doing(client: TestClient) -> None:
    assert client.get("/health").json()["depth"] == OFF  # the API keeps none
    ready = {"state": "ready", "device": "Stand-in GPU", "load_s": 4.2, "warm_s": 6.1, "error": None}
    client.app.state.depth = SimpleNamespace(status=lambda: ready)
    assert client.get("/health").json()["depth"] == ready


class Models:
    """``warm.Depth`` as the API holds it: what the app does to it is in ``events``."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def start(self) -> None:
        self.events.append("start")

    def close(self) -> None:
        self.events.append("close")

    def status(self) -> dict:
        return {"state": "loading", "device": None, "load_s": None, "warm_s": None, "error": None}


@pytest.mark.parametrize(
    ("warm", "depth_warm", "environment", "kept"),
    [(True, True, True, True), (False, True, True, False), (True, False, True, False), (True, True, False, False)],
)
def test_a_warm_api_loads_the_depth_models_when_it_starts_and_lets_them_go_when_it_stops(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, warm: bool, depth_warm: bool, environment: bool, kept: bool
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    monkeypatch.setattr(api, "poses_python", lambda: Path("python") if environment else None)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=depth_warm, _env_file=None)
    with TestClient(create_app(settings, warm=warm)) as running:
        assert [m.events for m in made] == ([["start"]] if kept else [])
        assert (running.get("/health").json()["depth"]["state"] == "loading") is kept
    assert [m.events for m in made] == ([["start", "close"]] if kept else [])


def test_the_depth_models_are_kept_unless_the_setting_says_not(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).depth_warm is True
    monkeypatch.setenv("DAYCUBE_DEPTH_WARM", "0")
    assert Settings(_env_file=None).depth_warm is False
