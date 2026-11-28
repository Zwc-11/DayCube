"""``POST /videos`` (api/videos.py): a dropped video is kept in the inbox while a job scans it, and
removed when the job ends. The scan itself is replaced by a stand-in: no model runs here."""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api.jobs import Jobs
from ingest.vault import Vault
from ingest.videoscan import run

MOMENT = "mo_scan_20261020_101500"
MODIFIED_MS = 1_700_000_000_000  # 2023-11-14, a time no test run is at
WAIT_S = 10  # a job that takes longer than this is stuck
HALFWAY = f"{run.MEASURING} 2 of 4"  # where the stand-in stops when asked to hold


class StandIn:
    """Replaces ``scan_video``: records what it was handed (the file as it was while the scan ran),
    goes through the steps of a scan (four depth windows, the first two done at ``hold``), says a terminal's
    lines, paths among them, and answers with a day and a moment. ``hold`` stops it until released."""

    def __init__(self, vault: Vault) -> None:
        self.inbox = vault.root / "inbox" / "videos"
        self.calls: list[dict] = []
        self.indexed: list[str] = []
        self.active = self.most = 0
        self.hold: threading.Event | None = None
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
            for finished in (1, 2):
                say(f"window {finished}:{finished + 6} of 24")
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
            return {"day": DAY, "moment": MOMENT, "capture": {}, "splat": {}, "mesh": None}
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
    assert call["options"] == {}  # the CLI's defaults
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
    assert set(vault.root.parent.rglob("*")) - before <= {scan.inbox.parent, scan.inbox}  # and nothing was left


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
