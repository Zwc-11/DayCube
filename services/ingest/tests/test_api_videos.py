"""``POST /videos`` (api/videos.py): a dropped video is kept in the inbox while a job scans it, and
removed when the job ends; what the scan has seen so far is served while it runs (api/live.py), and each
scan leaves its timeline in the log. The scan itself is replaced by a stand-in: no model runs here."""

import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api import create_app
from ingest.api.jobs import CANCELLED, Jobs, Wait
from ingest.config import Settings
from ingest.vault import Vault, read_lines
from ingest.videoscan import run
from pack_app import INSTALLED_AT, INSTALLING_AT, StandInApp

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
                "capture": {"duration_s": 12.3, "keyframes": 40, "movers_share": 0.04, "people_share": 0.17},
                "splat": {},
                "mesh": None,
            }
        finally:
            with self.lock:
                self.active -= 1


def arm(vault: Vault, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> StandIn:
    """``client``'s scans done by a ``StandIn`` and its job's messages and its search updates recorded."""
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


@pytest.fixture
def scan(vault: Vault, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> StandIn:
    return arm(vault, client, monkeypatch)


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
    assert line == {"name": "walk.mp4", "video_s": 12.3, "keyframes": 40, "movers_share": 0.04, "people_share": 0.17,
                    "timeline": job["timeline"], "device": "Stand-in GPU", "status": "complete"}  # fmt: skip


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
    # No packs folder: the interpreter alone says whether the pack is there.
    monkeypatch.delenv("DAYCUBE_PACKS", raising=False)
    monkeypatch.setattr(api.packs, "poses_python", lambda: Path("python") if environment else None)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=depth_warm, _env_file=None)
    with TestClient(create_app(settings, warm=warm)) as running:
        assert [m.events for m in made] == ([["start"]] if kept else [])
        assert (running.get("/health").json()["depth"]["state"] == "loading") is kept
    assert [m.events for m in made] == ([["start", "close"]] if kept else [])


def test_the_depth_models_are_kept_unless_the_setting_says_not(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).depth_warm is True
    monkeypatch.setenv("DAYCUBE_DEPTH_WARM", "0")
    assert Settings(_env_file=None).depth_warm is False


# ---- A video dropped where its pack is not installed yet (api/packs.py): accepted, and scanned once the pack is there ----

WAITING_WORDS = "3D from video needs its pack: about 7 GB, downloaded once"
UPDATING_WORDS = "3D from video pack is updating"
POLL_S = 0.02  # how often the tests' API looks whether a pack has come (``jobs.WAIT_POLL_S`` is a second)


class Desktop:
    """The API as the desktop app runs it before the "3D from video" pack is installed: a warm API whose depth models are
    ``Models`` stand-ins (made when the environment appears, ``made``), its scans done by a ``StandIn``, and an app that
    installs the pack when asked (``app``, ``pack_app.py``)."""

    def __init__(
        self, client: TestClient, scan: StandIn, app: StandInApp, made: list[Models], auth: dict[str, str]
    ) -> None:
        self.client, self.scan, self.app, self.made, self.auth = client, scan, app, made, auth

    def drop(self, name: str = "walk.mp4") -> str:
        response = drop(self.client, self.auth, name=name)
        assert response.status_code == 202
        return response.json()["job_id"]

    def job(self, job_id: str) -> dict:
        return self.client.get(f"/jobs/{job_id}").json()

    def install(self) -> None:
        assert self.client.post("/packs/poses/install", headers=self.auth).status_code == 202

    def installing(self) -> None:
        """The stand-in app has begun: the state says so, and uv has made the interpreter."""
        self.install()
        deadline = time.monotonic() + WAIT_S
        while not self.client.get("/packs/poses").json()["installing"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)


@pytest.fixture
def desktop(vault: Vault, tmp_path: Path, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Iterator[Desktop]:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    monkeypatch.setattr(api, "warm_up", lambda store, stop: None)  # the stand-in scans replace what it would index
    monkeypatch.setattr("ingest.api.jobs.WAIT_POLL_S", POLL_S)
    app = StandInApp(tmp_path / "app", monkeypatch, install=True)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as client:
        yield Desktop(client, arm(vault, client, monkeypatch), app, made, auth)


def waiting(job: dict) -> bool:
    return job.get("waiting") == "poses"


def test_a_video_dropped_without_its_pack_is_kept_and_waits_for_it_and_nothing_else_waits(desktop: Desktop) -> None:
    job_id = desktop.drop("walk.mp4")
    job = desktop.job(job_id)
    assert (job["status"], job["stage"], job["waiting"], job["message"]) == ("queued", "video", "poses", WAITING_WORDS)
    assert [call["video"].name for call in desktop.scan.calls] == []
    (folder,) = desktop.scan.inbox.iterdir()  # the upload is kept while it waits
    assert (folder / "walk.mp4").read_bytes() == b"video bytes"
    assert desktop.client.get("/health").json()["depth"] == OFF and desktop.made == []  # no pack, no models
    # An index build asked for meanwhile runs: the worker is not held, and nothing is queued behind the video.
    index = desktop.client.post(f"/ingest/{DAY}", json={"steps": ["index"]}, headers=desktop.auth).json()["job_id"]
    assert wait_for(desktop.client, index)["status"] == "complete" and desktop.scan.indexed == [DAY]
    time.sleep(10 * POLL_S)
    assert waiting(desktop.job(job_id)) and desktop.scan.calls == []  # still there, however long it waits
    assert desktop.client.get(live_url(job_id)).json() == {"version": 0, "stage": "none", "frames": []}


def test_the_job_runs_when_the_pack_is_in_and_not_before_the_install_is_complete(desktop: Desktop) -> None:
    job_id = desktop.drop()
    desktop.installing()
    # uv has made the interpreter and the state says installing: the pack is not there yet, and so no models start.
    assert desktop.app.poses.is_file() and desktop.client.get("/packs/poses").json()["installed"] is False
    time.sleep(10 * POLL_S)
    assert waiting(desktop.job(job_id)) and desktop.made == [] and desktop.scan.calls == []
    desktop.app.go()
    job = wait_for(desktop.client, job_id)
    assert (job["status"], job["result"]) == ("complete", {"day": DAY, "moment": MOMENT})
    assert "waiting" not in job
    # The models were made once, as the pack came, and started; the scan was handed them.
    (models,) = desktop.made
    assert models.events == ["start"]
    (call,) = desktop.scan.calls
    assert call["options"]["depth"] is models and desktop.client.app.state.depth is models
    # What the job said as the scan went: the steps of a scan as ever, none of them the words of the wait.
    assert desktop.scan.messages[0] == run.READING and WAITING_WORDS not in desktop.scan.messages
    # The install's seconds, from the state file, are in the timeline and not in the first-3D clock.
    assert job["timeline"]["pack_install_s"] == INSTALLED_AT - INSTALLING_AT
    assert list(job["timeline"])[:3] == ["received_ms", "pack_install_s", "admitted_ms"]
    # The marks count from the POST: the scan's own times are the marks less the moment it was let go.
    assert job["timeline"]["admitted_ms"] >= 1000 * 10 * POLL_S  # it waited at least as long as the test looked on
    assert desktop.app.calls() == [["--install-pack", "poses"]]


def test_two_videos_that_wait_both_wait_and_run_in_the_order_they_were_dropped(desktop: Desktop) -> None:
    first, second = desktop.drop("a.mp4"), desktop.drop("b.mp4")
    assert [waiting(desktop.job(job)) for job in (first, second)] == [True, True]
    desktop.installing()
    desktop.app.go()
    for job in (first, second):
        assert wait_for(desktop.client, job)["status"] == "complete"
    assert [call["video"].name for call in desktop.scan.calls] == ["a.mp4", "b.mp4"]
    assert desktop.scan.most == 1 and len(desktop.made) == 1  # one at a time, one set of models
    assert list(desktop.scan.inbox.iterdir()) == []


def test_a_video_dropped_once_the_pack_is_in_is_not_made_to_wait_and_makes_the_models_that_the_api_lacked(
    desktop: Desktop,
) -> None:
    desktop.app.interpreter("poses")  # installed from the tools window, say: the API was not asked and keeps no models
    assert desktop.made == [] and desktop.client.app.state.depth is None
    job_id = desktop.drop()
    job = wait_for(desktop.client, job_id)
    assert (
        job["status"] == "complete"
        and "waiting" not in job
        and not {"pack_install_s", "admitted_ms"} & set(job["timeline"])
    )
    assert len(desktop.made) == 1 and desktop.scan.calls[0]["options"]["depth"] is desktop.made[0]
    assert desktop.app.calls() == []  # nobody asked the app for anything


def test_the_depth_models_are_made_once_whoever_asks_and_the_api_closes_them_when_it_stops(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as running:
        holder = running.app.state.depths
        assert holder.ensure() is None and made == []  # no environment yet
        app.interpreter("poses")
        found: list[object] = []
        threads = [threading.Thread(target=lambda: found.append(holder.ensure())) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_S)
        assert len(made) == 1 and len({id(depth) for depth in found}) == 1  # a lock: one, however many ask
        assert made[0].events == ["start"] and running.app.state.depth is made[0]
        assert running.get("/health").json()["depth"]["state"] == "loading"
    assert made[0].events == ["start", "close"]  # closed whenever it was made


def test_an_api_that_keeps_no_models_makes_none_when_the_pack_comes(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter("poses")
    for warm, depth_warm in ((False, True), (True, False)):
        settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=depth_warm, _env_file=None)
        with TestClient(create_app(settings, warm=warm)) as running:
            assert running.app.state.depths.ensure() is None and running.app.state.depth is None
    assert made == []


# What the app writes to ``poses.state`` around an update of an installed pack (``packs.rs``): the old lock stays until it is done.
OLD_LOCK, NEW_LOCK = "a" * 64, "b" * 64
UPDATING = {"state": "installing", "updating": True, "at": INSTALLING_AT, "lock": OLD_LOCK}
UPDATED = {"state": "installed", "at": INSTALLED_AT, "lock": NEW_LOCK}


@pytest.mark.parametrize(
    ("state", "kept", "why"),
    [
        (None, True, "no state file: a pack from before the app wrote one, or a checkout"),
        ({"state": "installed", "at": INSTALLED_AT, "lock": OLD_LOCK}, True, "installed"),
        (UPDATING, False, "an update replaces the environment: nothing runs from it meanwhile"),
        ({"state": "installing", "at": INSTALLING_AT}, False, "a first install is not complete"),
        (
            {"state": "failed", "why": "uv sync failed", "at": INSTALLED_AT},
            False,
            "an install that failed is not usable",
        ),
        (
            {"state": "installed", "at": INSTALLED_AT, "lock": OLD_LOCK, "update_failed": "uv sync failed"},
            True,
            "an update that failed leaves the pack as it was, installed",
        ),
    ],
)
def test_the_depth_models_start_with_the_api_only_where_the_pack_is_there_to_use(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: dict | None, kept: bool, why: str
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter("poses")  # uv made it when the pack was first installed, and an update leaves it where it is
    app.state("poses", state)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as running:
        assert [m.events for m in made] == ([["start"]] if kept else []), why
        assert running.app.state.depths.ensure() is (made[0] if kept else None), why
        assert running.get("/health").json()["depth"] == (made[0].status() if kept else OFF), why


def test_a_pack_that_updates_when_the_api_starts_has_its_models_started_by_the_wait_when_the_update_is_done(
    vault: Vault, tmp_path: Path, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    monkeypatch.setattr(api, "warm_up", lambda store, stop: None)  # the stand-in scans replace what it would index
    monkeypatch.setattr("ingest.api.jobs.WAIT_POLL_S", POLL_S)
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter("poses")
    app.state("poses", UPDATING)  # the app marked the update before it started this API
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as client:
        scan = arm(vault, client, monkeypatch)
        # Nothing runs from the environment that the update replaces: the API made no models, and says so.
        assert made == [] and client.app.state.depth is None and client.get("/health").json()["depth"] == OFF
        status = client.get("/packs/poses").json()
        assert (status["installed"], status["installing"], status["failed"]) == (False, True, None)
        # A video dropped meanwhile is kept and waits for the pack, as it does for an install.
        first = drop(client, auth, name="a.mp4").json()["job_id"]
        job = client.get(f"/jobs/{first}").json()
        # The words are those of an update: the pack is there, and the person has nothing to decide.
        assert (job["status"], job["waiting"], job["message"]) == ("queued", "poses", UPDATING_WORDS)
        assert status["updating"] is True
        time.sleep(10 * POLL_S)
        assert made == [] and scan.calls == [] and client.get(f"/jobs/{first}").json().get("waiting") == "poses"
        # The update is done: the wait sees it, starts the models (once) and lets the video go.
        app.state("poses", UPDATED)
        done = wait_for(client, first)
        assert (done["status"], "waiting" in done) == ("complete", False)
        (models,) = made
        assert models.events == ["start"] and client.app.state.depth is models
        assert scan.calls[0]["options"]["depth"] is models
        # The seconds of the update are the state file's, as an install's are.
        assert done["timeline"]["pack_install_s"] == INSTALLED_AT - INSTALLING_AT
        # A video dropped after it goes straight in, with the same models: they are not made again.
        second = drop(client, auth, name="b.mp4").json()["job_id"]
        assert "waiting" not in client.get(f"/jobs/{second}").json()
        assert wait_for(client, second)["status"] == "complete"
        assert len(made) == 1 and [call["options"]["depth"] for call in scan.calls] == [models, models]


def test_the_look_at_the_pack_that_the_app_makes_when_an_update_ends_starts_the_depth_models_once_with_no_video_dropped(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter("poses")
    app.state("poses", UPDATING)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as client:
        # While the update runs a look at the pack starts nothing: it is not there to use.
        found = client.get("/packs/poses").json()
        assert (found["installed"], found["updating"]) == (False, True) and made == []
        app.state("poses", UPDATED)
        found = client.get("/packs/poses").json()  # the one look the app makes when the update has ended
        assert (found["installed"], found["updating"]) == (True, False)
        (models,) = made
        assert models.events == ["start"] and client.app.state.depth is models
        assert client.get("/health").json()["depth"]["state"] == "loading"
        # Asking again, as the viewer's chip does every second and the app may do again, starts nothing: it is one set.
        for _ in range(3):
            assert client.get("/packs/poses").json()["installed"] is True
        assert len(made) == 1 and models.events == ["start"] and client.app.state.depths.ensure() is models
    assert models.events == ["start", "close"]


def test_the_look_at_the_pack_when_an_install_ends_starts_the_depth_models_once_with_no_video_dropped(
    desktop: Desktop,
) -> None:
    desktop.installing()  # the stand-in app has begun and uv has made the interpreter
    assert desktop.client.get("/packs/poses").json()["updating"] is False  # an install, not an update
    assert desktop.made == []
    desktop.app.go()
    deadline = time.monotonic() + WAIT_S
    while not desktop.client.get("/packs/poses").json()[
        "installed"
    ]:  # each look is the app's: the first that finds it in
        assert time.monotonic() < deadline
        time.sleep(0.01)
    (models,) = desktop.made
    assert models.events == ["start"] and desktop.client.app.state.depth is models
    desktop.client.get("/packs/poses")
    assert len(desktop.made) == 1 and models.events == ["start"]


@pytest.mark.parametrize(
    ("name", "warm", "depth_warm", "state"),
    [
        # The painter is not the depth models' pack; an API that keeps no models keeps none.
        ("painter", True, True, {"state": "installed", "at": INSTALLED_AT}),
        ("poses", False, True, {"state": "installed", "at": INSTALLED_AT}),
        ("poses", True, False, {"state": "installed", "at": INSTALLED_AT}),
        ("poses", True, True, {"state": "failed", "why": "uv sync failed", "at": INSTALLED_AT}),
        ("poses", True, True, UPDATING),
    ],
)
def test_a_look_at_a_pack_starts_the_depth_models_only_where_the_api_keeps_them_and_the_poses_pack_is_there(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, warm: bool, depth_warm: bool, state: dict
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter(name)  # the pack that is looked at is there, and no other
    app.state(name, state)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=depth_warm, _env_file=None)
    with TestClient(create_app(settings, warm=warm)) as client:
        assert made == []  # not at the API's start either: the poses pack is not there to start them
        assert client.get(f"/packs/{name}").status_code == 200
        assert made == [] and client.app.state.depth is None


def test_a_pack_whose_update_failed_is_used_as_it_was_and_one_whose_install_failed_is_not(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.api as api

    made: list[Models] = []
    monkeypatch.setattr(api, "Depth", lambda: made.append(Models()) or made[-1])
    app = StandInApp(tmp_path / "app", monkeypatch)
    app.interpreter("poses")
    app.state("poses", UPDATING)
    settings = Settings(vault_root=vault.root, vector_search=False, depth_warm=True, _env_file=None)
    with TestClient(create_app(settings, warm=True)) as running:
        holder = running.app.state.depths
        assert holder.ensure() is None and made == []
        # The update did not work: the app leaves the state as it was, with the old lock and why.
        app.state("poses", {"state": "installed", "at": INSTALLED_AT, "lock": OLD_LOCK, "update_failed": "no network"})
        assert holder.ensure() is made[0] and len(made) == 1
        assert running.get("/packs/poses").json()["installed"] is True
    # A first install that failed leaves an interpreter that is not a pack: no models, whatever the interpreter says.
    other = StandInApp(tmp_path / "other", monkeypatch)
    other.interpreter("poses")
    other.state("poses", {"state": "failed", "why": "uv sync failed", "at": INSTALLED_AT})
    with TestClient(create_app(settings, warm=True)) as running:
        assert running.app.state.depths.ensure() is None and len(made) == 1


def test_outside_the_desktop_app_a_video_without_the_pack_fails_as_it_did(
    client: TestClient, auth: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAYCUBE_DESKTOP", raising=False)
    monkeypatch.setenv("DAYCUBE_POSES_PYTHON", str(tmp_path / "no" / "python"))
    job_id = drop(client, auth, name="walk.mp4").json()["job_id"]
    job = wait_for(client, job_id)
    assert (job["status"], job["message"]) == (
        "failed",
        "The pose models' environment is not installed: uv sync --project services/poses",
    )
    assert "waiting" not in job
    assert list((client.app.state.vault.root / "inbox" / "videos").iterdir()) == []


def test_a_painting_neither_waits_for_nor_gives_way_to_a_video_that_waits_for_its_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ingest.api.jobs.WAIT_POLL_S", POLL_S)
    jobs, there = Jobs(), threading.Event()
    wait = Wait("poses", WAITING_WORDS, there.is_set)
    video = jobs.admit_video(lambda job_id, step: {}, tmp_path, time.monotonic(), wait)
    assert jobs.dropped() is False  # it is not waiting for the worker
    painted: list[bool] = []

    def imagine(step: Callable[[str, int, int], None], stopped: Callable[[], bool], preempted: int) -> dict:
        painted.append(stopped())
        return {}

    job = jobs.admit_imagine(DAY, MOMENT, imagine)
    deadline = time.monotonic() + WAIT_S
    while (found := jobs.get(job)) is not None and found["status"] != "complete":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert painted == [False] and jobs.get(job)["preempted"] == 0  # type: ignore[index]
    assert (jobs.get(video) or {}).get("status") == "queued"  # the video is still waiting
    there.set()
    while (jobs.get(video) or {}).get("status") != "complete":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert jobs.dropped() is False


def test_a_video_that_arrives_while_others_wait_waits_behind_them_even_if_the_pack_has_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ingest.api.jobs.WAIT_POLL_S", 0.3)  # slow enough that the second arrives before the first look
    jobs, there, ran = Jobs(), threading.Event(), []
    wait = Wait("poses", WAITING_WORDS, there.is_set)

    def scan(job_id: str, step: Callable[[str, int, int], None]) -> dict:
        ran.append(job_id)
        return {}

    first = jobs.admit_video(scan, tmp_path, time.monotonic(), wait)
    there.set()  # the pack is there before the second video arrives, and the first has not been admitted yet
    second = jobs.admit_video(scan, tmp_path, time.monotonic(), wait)
    assert [(jobs.get(job) or {}).get("waiting") for job in (first, second)] == ["poses", "poses"]
    deadline = time.monotonic() + WAIT_S
    while len(ran) < 2:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert ran == [first, second]


# ---- POST /jobs/{id}/cancel ----


def test_a_video_that_waits_for_its_pack_can_be_cancelled_and_its_upload_goes(desktop: Desktop) -> None:
    job_id, other = desktop.drop("a.mp4"), desktop.drop("b.mp4")
    assert desktop.client.post(f"/jobs/{job_id}/cancel").status_code == 401  # a token, as for any change
    assert len(list(desktop.scan.inbox.iterdir())) == 2
    response = desktop.client.post(f"/jobs/{job_id}/cancel", headers=desktop.auth)
    assert response.status_code == 200
    job = response.json()
    assert (job["status"], job["message"], CANCELLED) == ("failed", "Cancelled", "Cancelled")
    assert "waiting" not in job and "result" not in job
    assert desktop.job(job_id)["status"] == "failed"
    assert [folder.name for folder in desktop.scan.inbox.glob("*/*")] == [
        "b.mp4"
    ]  # its own folder is gone, the other's is not
    assert desktop.client.get(live_url(job_id)).status_code == 404
    assert desktop.client.get(f"/jobs/{job_id}").json()["timeline"].keys() == {
        "received_ms"
    }  # no scan ran: no more marks
    # The pack comes: the other video is scanned, the cancelled one never is.
    desktop.installing()
    desktop.app.go()
    assert wait_for(desktop.client, other)["status"] == "complete"
    assert [call["video"].name for call in desktop.scan.calls] == ["b.mp4"]
    assert desktop.job(job_id)["message"] == "Cancelled"
    assert list(desktop.scan.inbox.iterdir()) == []


def test_a_video_that_waits_its_turn_behind_a_scan_can_be_cancelled_and_is_never_scanned(
    client: TestClient, auth: dict[str, str], scan: StandIn
) -> None:
    scan.hold = threading.Event()
    first = drop(client, auth, name="a.mp4").json()["job_id"]
    second = drop(client, auth, name="b.mp4").json()["job_id"]
    wait_for(client, first, lambda job: job["message"] == HALFWAY)
    assert client.get(f"/jobs/{second}").json()["status"] == "queued"
    cancelled = client.post(f"/jobs/{second}/cancel", headers=auth)
    assert (cancelled.status_code, cancelled.json()["message"]) == (200, "Cancelled")
    assert [folder.name for folder in scan.inbox.glob("*/*")] == ["a.mp4"]
    scan.hold.set()
    assert wait_for(client, first)["status"] == "complete"
    third = drop(client, auth, name="c.mp4").json()["job_id"]  # the worker went on past the cancelled one
    assert wait_for(client, third)["status"] == "complete"
    assert [call["video"].name for call in scan.calls] == ["a.mp4", "c.mp4"]
    assert client.get(f"/jobs/{second}").json()["status"] == "failed"


def test_a_scan_that_is_running_is_not_cancelled_and_neither_is_one_that_has_ended_or_is_not_a_video(
    client: TestClient, auth: dict[str, str], scan: StandIn
) -> None:
    scan.hold = threading.Event()
    job_id = drop(client, auth, name="a.mp4").json()["job_id"]
    wait_for(client, job_id, lambda job: job["message"] == HALFWAY)
    running = client.post(f"/jobs/{job_id}/cancel", headers=auth)
    assert (running.status_code, running.json()["detail"]) == (409, "The video is being scanned")
    scan.hold.set()
    assert wait_for(client, job_id)["status"] == "complete"  # it went on
    ended = client.post(f"/jobs/{job_id}/cancel", headers=auth)
    assert (ended.status_code, ended.json()["detail"]) == (409, "The job has ended")
    index = client.post(f"/ingest/{DAY}", json={"steps": ["index"]}, headers=auth).json()["job_id"]
    assert client.post(f"/jobs/{index}/cancel", headers=auth).status_code == 409
    assert client.post("/jobs/unknown/cancel", headers=auth).status_code == 404
    assert client.get(f"/jobs/{job_id}").json()["status"] == "complete"


def test_a_cancelled_job_that_the_registry_has_let_go_does_not_stop_the_worker(
    client: TestClient, auth: dict[str, str], scan: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ingest.api.jobs.MAX_JOBS", 3)
    scan.hold = threading.Event()
    first = drop(client, auth, name="a.mp4").json()["job_id"]
    second = drop(client, auth, name="b.mp4").json()["job_id"]
    wait_for(client, first, lambda job: job["message"] == HALFWAY)
    assert client.post(f"/jobs/{second}/cancel", headers=auth).status_code == 200
    third = drop(client, auth, name="c.mp4").json()["job_id"]  # full: the cancelled job (finished) makes room
    assert client.get(f"/jobs/{second}").status_code == 200
    fourth = drop(client, auth, name="d.mp4").json()["job_id"]
    assert client.get(f"/jobs/{second}").status_code == 404  # gone, its entry still in the worker's queue
    scan.hold.set()
    for job in (first, third, fourth):
        assert wait_for(client, job)["status"] == "complete"
    assert [call["video"].name for call in scan.calls] == ["a.mp4", "c.mp4", "d.mp4"]
