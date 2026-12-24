"""The track as a job (``videoscan.trackjob``, ``api.jobs``, ``api.videos``) and what the API serves of it."""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api import videos
from ingest.api.jobs import WORDS, Jobs
from ingest.imagined import Preempted
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import original, track, trackjob
from test_movers import Hall, walked  # noqa: F401

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
MOMENT = "mo_scan_20261020_101500"
WAIT_S = 20


def wait_until(condition: Callable[[], bool], seconds: float = WAIT_S) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "stuck"
        time.sleep(0.01)


class Models:
    """The API's depth models as ``trackjob`` uses them: ``start``, ``status``, ``video``, ``close``."""

    def __init__(self, walk: Hall, device: str | None = "Stand-in GPU", state: str = "ready") -> None:
        self.walk, self.device, self.state, self.closed = walk, device, state, False
        self.video = walk.models.see
        self.people: Callable | None = None  # the person model: these captures were made without one

    def start(self) -> None:
        pass

    def status(self) -> dict:
        return {"state": self.state, "device": self.device, "error": None}

    def close(self) -> None:
        self.closed = True


def moment_of(vault: Vault, walk: Hall, *, kept: bool = True) -> Path:
    moment = vault.day_path(DAY) / "moments" / MOMENT
    shutil.copytree(walk.folder / "capture", moment / "capture")
    (moment / "scene.json").write_text(json.dumps({"splat": {}}))
    if kept:
        original.keep(moment, walk.folder / "walk.mp4")
    return moment


def test_the_track_is_made_on_a_gpu_at_ten_a_second_and_recorded(vault: Vault, walked: Hall) -> None:  # noqa: F811
    moment, told = moment_of(vault, walked), []
    result = trackjob.make(vault, Models(walked), DAY, MOMENT, lambda *a: told.append(a), lambda: False, 0)
    assert result["fps"] == track.LIVE_FPS == 10 and result["count"] == 80 and result["device"] == "Stand-in GPU"
    assert set(result) == {"day", "moment", "windows", "count", "fps", "movers_share", "seconds", "device"}
    entry = read_json(moment / "scene.json")["track"]
    assert entry == {"frames": "track/frames.json", "fps": 10, "count": 80, "movers_share": result["movers_share"],
                     "seconds": result["seconds"], "device": "Stand-in GPU", "video": "original.mp4"}  # fmt: skip
    assert read_json(moment / "scene.json")["splat"] == {}  # the rest of the scene is as it was
    assert told[0] == (trackjob.TRACKING, 0, 0) and told[-1] == (
        trackjob.TRACKING,
        result["windows"],
        result["windows"],
    )
    assert trackjob.TRACKING == "Making it play with the video"


def test_the_track_is_made_on_a_processor_at_a_lower_rate(vault: Vault, walked: Hall) -> None:  # noqa: F811
    moment_of(vault, walked)
    for device in ("cpu", None):
        result = trackjob.make(vault, Models(walked, device), DAY, MOMENT, lambda *a: None, lambda: False, 0)
        assert (result["fps"], result["count"]) == (track.LIVE_FPS_CPU, 16)  # a new rate: it begins again


def test_models_the_job_loaded_itself_are_let_go_and_the_scans_model_is_asked_for(
    vault: Vault,
    walked: Hall,  # noqa: F811
) -> None:
    moment_of(vault, walked)
    made: list[Models] = []

    def own(model: str) -> Models:
        made.append(Models(walked))
        made[-1].asked = model  # type: ignore[attr-defined]
        return made[-1]

    trackjob.make(vault, None, DAY, MOMENT, lambda *a: None, lambda: False, 0, models=own)
    assert len(made) == 1 and made[0].closed and made[0].asked == "depth-anything/DA3-BASE"  # type: ignore[attr-defined]
    api = Models(walked)
    trackjob.make(vault, api, DAY, MOMENT, lambda *a: None, lambda: False, 0)
    assert not api.closed  # the API's are the API's


def test_a_dropped_video_stops_the_track_which_is_made_again_from_its_frames(vault: Vault, walked: Hall) -> None:  # noqa: F811
    moment = moment_of(vault, walked)
    asked = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) == 4

    with pytest.raises(Preempted):
        trackjob.make(vault, Models(walked), DAY, MOMENT, lambda *a: None, stopped, 0)
    assert "track" not in read_json(moment / "scene.json")  # a part of a track is not one the viewer can use
    part = len(json.loads((moment / trackjob.FRAMES).read_text())["frames"])
    assert 0 < part < 80
    before = walked.models.calls
    result = trackjob.make(vault, Models(walked), DAY, MOMENT, lambda *a: None, lambda: False, 1)
    assert result["count"] == 80 and walked.models.calls - before < result["windows"]
    assert read_json(moment / "scene.json")["track"]["count"] == 80


def test_models_that_are_still_loading_wait_and_give_way_to_a_video() -> None:
    models = SimpleNamespace(start=lambda: None, status=lambda: {"state": "loading", "device": None, "error": None})
    with pytest.raises(Preempted):
        trackjob.ready(models, lambda: True)  # type: ignore[arg-type]
    broken = SimpleNamespace(start=lambda: None, status=lambda: {"state": "failed", "device": None, "error": "No card"})
    with pytest.raises(RuntimeError, match="No card"):
        trackjob.ready(broken, lambda: False)  # type: ignore[arg-type]


def test_a_scan_without_its_video_or_its_depth_model_has_no_track(vault: Vault, walked: Hall) -> None:  # noqa: F811
    moment = moment_of(vault, walked, kept=False)
    assert not trackjob.wanted(moment)
    with pytest.raises(RuntimeError, match="not there"):
        trackjob.make(vault, Models(walked), DAY, MOMENT, lambda *a: None, lambda: False, 0)
    original.keep(moment, walked.folder / "walk.mp4")
    assert trackjob.wanted(moment)
    meta = json.loads((moment / "capture" / "capture.json").read_text())
    (moment / "capture" / "capture.json").write_text(json.dumps(meta | {"by": "lidar"}))
    assert not trackjob.wanted(moment)  # a LiDAR scan has its own depth
    assert not trackjob.wanted(moment / "nowhere")


def test_the_kept_video_is_a_copy_named_by_its_type_and_the_older_one_goes(tmp_path: Path) -> None:
    video = tmp_path / "Clip.MOV"
    video.write_bytes(b"as recorded")
    moment = tmp_path / "moment"
    moment.mkdir()
    assert original.keep(moment, video) == "original.mov" and (moment / "original.mov").read_bytes() == b"as recorded"
    video.write_bytes(b"x")
    video.rename(tmp_path / "odd.avi")
    assert original.keep(moment, tmp_path / "odd.avi") == "original.mp4" and not (moment / "original.mov").exists()
    assert original.find(moment) == moment / "original.mp4" and original.find(tmp_path) is None


# The queue.


def test_a_track_waits_for_every_scan_and_goes_before_a_painting() -> None:
    jobs, order, hold = Jobs(), [], threading.Event()

    def scan(job_id: str, step: Callable) -> dict:
        order.append("scan")
        assert hold.wait(WAIT_S)
        return {"day": DAY, "moment": MOMENT}

    jobs.admit_video(scan, Path("."), time.monotonic())
    wait_until(lambda: order == ["scan"])
    painting = jobs.admit_imagine(DAY, MOMENT, lambda step, stopped, preempted: order.append("paint") or {})
    tracking = jobs.admit_track(DAY, MOMENT, lambda step, stopped, preempted: order.append("track") or {"count": 1})
    jobs.admit_video(
        lambda job_id, step: order.append("second") or {"day": DAY, "moment": MOMENT}, Path("."), time.monotonic()
    )
    hold.set()
    wait_until(lambda: (jobs.get(painting) or {})["status"] == "complete")
    assert order == ["scan", "second", "track", "paint"]
    found = jobs.latest("track", MOMENT)
    assert (
        found is not None and found["id"] == tracking and found["kind"] == "track" and found["result"] == {"count": 1}
    )


def test_a_track_gives_way_to_a_video_and_is_queued_again_behind_it() -> None:
    jobs, order, begun = Jobs(), [], threading.Event()

    def makes(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        order.append(f"track {preempted}")
        begun.set()
        if preempted == 0:
            wait_until(stopped)
            raise Preempted
        return {"count": 3}

    tracking = jobs.admit_track(DAY, MOMENT, makes)
    assert jobs.admit_track(DAY, MOMENT, makes) == tracking  # one job a moment
    assert begun.wait(WAIT_S)
    jobs.admit_video(
        lambda job_id, step: order.append("video") or {"day": DAY, "moment": MOMENT}, Path("."), time.monotonic()
    )
    wait_until(lambda: (jobs.get(tracking) or {})["status"] == "complete")
    assert order == ["track 0", "video", "track 1"]
    done = jobs.get(tracking)
    assert done is not None and (done["preempted"], done["pct"]) == (1, 100)


def test_the_tracks_steps_are_its_message_and_a_failure_is_in_words_for_a_person() -> None:
    jobs, messages = Jobs(), []

    def makes(step: Callable, stopped: Callable, preempted: int) -> dict:
        step(trackjob.TRACKING, 3, 12)
        messages.append(jobs.get(key)["message"])  # type: ignore[index]
        raise RuntimeError("The depth models took too long to load")

    key = jobs.admit_track(DAY, MOMENT, makes)
    wait_until(lambda: (jobs.get(key) or {})["status"] == "failed")
    assert messages == ["Making it play with the video 3 of 12"]
    failed = jobs.get(key)
    assert failed is not None and "took too long" in json.dumps(failed) and WORDS["track"][0] == "Track failed"


def test_a_tracks_line_is_written_to_the_scan_log_when_it_ends_but_not_when_it_gives_way(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes = iter([{"day": DAY, "moment": MOMENT, "windows": 4, "count": 80, "fps": 10, "movers_share": 0.05,
                      "seconds": 12.5, "device": "Stand-in GPU"}, Preempted(), RuntimeError("no")])  # fmt: skip

    def make(*_: object) -> dict:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(trackjob, "make", make)
    (vault.day_path(DAY) / "moments" / MOMENT).mkdir(parents=True, exist_ok=True)
    log = vault.root / videos.SCANS
    assert videos.tracked(vault, None, DAY, MOMENT, lambda *a: None, lambda: False, 2)["count"] == 80
    (line,) = read_lines(log)
    assert line.pop("at") and line == {"moment": MOMENT, "kind": "track", "status": "complete", "preempted": 2,
                                       "frames": 80, "fps": 10, "seconds": 12.5, "device": "Stand-in GPU",
                                       "movers_share": 0.05}  # fmt: skip
    with pytest.raises(Preempted):
        videos.tracked(vault, None, DAY, MOMENT, lambda *a: None, lambda: True, 0)
    assert len(read_lines(log)) == 1  # the run that gave way is not a line: the next one is
    with pytest.raises(RuntimeError):
        videos.tracked(vault, None, DAY, MOMENT, lambda *a: None, lambda: False, 1)
    assert [r["status"] for r in read_lines(log)] == ["complete", "failed"]


# What the API serves.


def put_track(vault: Vault, count: int = 2) -> Path:
    moment = vault.day_path(DAY) / "moments" / "mo_001"
    (moment / "track").mkdir()
    frames = [{"key": f"f{k:06d}", "index": k, "t": k / 10} for k in range(count)]
    (moment / "track" / "frames.json").write_text(json.dumps({"version": 1, "stage": "track", "frames": frames}))
    (moment / "track" / "f000000.f16").write_bytes(np.arange(8, dtype="<f2").tobytes())
    (moment / "track" / "f000000.u8").write_bytes(bytes(range(8)))
    (moment / "original.mp4").write_bytes(bytes(range(256)) * 40)
    scene = read_json(moment / "scene.json")
    scene["track"] = {"frames": "track/frames.json", "fps": 10, "count": count, "movers_share": 0.07, "seconds": 12.3,
                      "device": "GPU", "video": "original.mp4"}  # fmt: skip
    (moment / "scene.json").write_text(json.dumps(scene))
    return moment


def test_the_moment_has_its_track_or_null(client: TestClient, vault: Vault) -> None:
    url = {"url": "/moment/mo_001", "params": {"date": DAY}}
    assert client.get(**url).json()["track"] is None
    moment = put_track(vault)
    assert client.get(**url).json()["track"] == {"frames": "track/frames.json", "fps": 10, "count": 2,
                                                 "movers_share": 0.07, "seconds": 12.3, "device": "GPU",
                                                 "video": "original.mp4"}  # fmt: skip
    (moment / "original.mp4").unlink()
    assert client.get(**url).json()["track"]["video"] is None  # the track is there, its clock is not
    scene = read_json(moment / "scene.json")
    scene["track"]["count"] = 3  # an index that does not hold what the scene says
    (moment / "scene.json").write_text(json.dumps(scene))
    assert client.get(**url).json()["track"] is None
    scene["track"]["count"] = 2
    (moment / "scene.json").write_text(json.dumps(scene))
    (moment / "track" / "frames.json").write_text("{not json")
    assert client.get(**url).json()["track"] is None


def test_the_asset_route_serves_a_tracks_files_and_the_video_in_ranges_and_no_other_json(
    client: TestClient, vault: Vault
) -> None:
    put_track(vault)
    base = f"/vault/{DAY}/moments/mo_001"
    index = client.get(f"{base}/track/frames.json")
    assert index.status_code == 200 and index.headers["content-type"].startswith("application/json")
    assert index.json()["stage"] == "track"
    for name, size in (("f000000.f16", 16), ("f000000.u8", 8)):
        got = client.get(f"{base}/track/{name}")
        assert got.headers["content-type"] == "application/octet-stream" and len(got.content) == size
    assert np.frombuffer(client.get(f"{base}/track/f000000.f16").content, "<f2").tolist() == list(range(8))
    whole = client.get(f"{base}/original.mp4")
    assert whole.status_code == 200 and whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes" and len(whole.content) == 256 * 40
    part = client.get(f"{base}/original.mp4", headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.content == whole.content[100:200]
    assert part.headers["content-range"] == f"bytes 100-199/{256 * 40}"
    painted = vault.day_path(DAY) / "moments" / "mo_001" / "replay" / "painted"
    (painted / "one").mkdir(parents=True)
    for listed in ("views.json", "one/views.json", "one/other.json"):
        (painted / listed).write_text('{"frames": []}')
    for listed in ("views.json", "one/views.json"):  # what a model painted, as a track's frames
        assert client.get(f"{base}/replay/painted/{listed}").json() == {"frames": []}
    for other in ("scene.json", "meta.json", "track/other.json", "transcript.json", "replay/painted/one/other.json"):
        assert client.get(f"{base}/{other}").status_code == 404
    assert client.get(f"/vault/{DAY}/moments/mo_001/../mo_001/scene.json").status_code == 404
    for kind, media in (("mov", "video/quicktime"), ("webm", "video/webm"), ("mkv", "video/x-matroska")):
        (vault.day_path(DAY) / "moments" / "mo_001" / f"original.{kind}").write_bytes(b"x")
        assert client.get(f"{base}/original.{kind}").headers["content-type"] == media


def test_the_api_names_the_track_file_the_job_writes() -> None:
    from ingest.api import days

    assert days.TRACK_FRAMES == trackjob.FRAMES  # the API's start does not load the track's code, so it says it twice


def test_a_deleted_recording_takes_its_kept_video_and_its_track_with_it(client: TestClient, vault: Vault) -> None:
    moment = put_track(vault)
    client.headers["Authorization"] = f"Bearer {vault.token}"
    response = client.request(
        "DELETE", f"/day/{DAY}/hours", json={"t0": f"{DAY}T12:30:00-04:00", "t1": f"{DAY}T12:41:00-04:00"}
    )
    assert response.status_code == 200 and not moment.exists()  # the moment's folder goes whole: original.* and track/


# Asking for a track again (``POST /moment/{id}/track``).

JOB_WAIT_S = 90  # a track of the hall's 8 s on this box's two cores, in a worker thread beside the test's own: 20 s was not enough under load
SEEDED = "mo_001"  # the vault's seeded moment, which these tests make a scan of
ASK = f"/moment/{SEEDED}/track"
DIES_AFTER = 3  # windows that the models answer before their worker is killed: a part of the track is written first


class Flaky(Models):
    """The API's models, whose worker the kernel can kill (``warm.Depth``: "The depth models stopped"): ``video`` answers
    ``dies_after`` windows and then raises, until ``dies_after`` is None, as ``warm.Depth`` starts a dead child again at the
    next call. While ``gate`` is set a window waits for it."""

    def __init__(self, walk: Hall, dies_after: int | None = None) -> None:
        super().__init__(walk)
        self.dies_after: int | None = dies_after
        self.asked = 0
        self.gate: threading.Event | None = None
        see = walk.models.see

        def video(pictures: np.ndarray) -> dict:
            self.asked += 1
            if self.gate is not None:
                assert self.gate.wait(WAIT_S)
            if self.dies_after is not None and self.asked > self.dies_after:
                raise RuntimeError("The depth models stopped")
            return see(pictures)

        self.video = video


def scan_of(vault: Vault, walk: Hall, *, kept: bool = True) -> Path:
    """The seeded moment as the scan of a depth model: the walk's capture and, with ``kept``, its video."""
    moment = vault.day_path(DAY) / "moments" / SEEDED
    shutil.copytree(walk.folder / "capture", moment / "capture")
    if kept:
        original.keep(moment, walk.folder / "walk.mp4")
    return moment


def ended(client: TestClient, job_id: str) -> dict:
    wait_until(lambda: client.get(f"/jobs/{job_id}").json()["status"] in ("complete", "failed"), JOB_WAIT_S)
    return client.get(f"/jobs/{job_id}").json()


def test_a_track_that_failed_is_made_again_when_asked_and_not_before(
    client: TestClient,
    vault: Vault,
    auth: dict[str, str],
    walked: Hall,  # noqa: F811
) -> None:
    scan_of(vault, walked)
    models = client.app.state.depth = Flaky(walked, DIES_AFTER)
    first = client.post(ASK, params={"date": DAY}, headers=auth)
    assert first.status_code == 202
    failed = ended(client, first.json()["job_id"])
    assert (failed["status"], failed["kind"], failed["message"]) == ("failed", "track", "The depth models stopped")
    moment = client.get(f"/moment/{SEEDED}", params={"date": DAY}).json()
    assert moment["track"] is None and "track" not in moment["scene"]
    assert (vault.day_path(DAY) / "moments" / SEEDED / trackjob.FRAMES).is_file()  # the part that was made is kept
    # Nothing asks again by itself: the one job is the one that failed, and the models were not called again.
    asked = models.asked
    time.sleep(0.5)
    tracks = [job for job in client.app.state.jobs.jobs.values() if job["kind"] == "track"]
    assert [job["id"] for job in tracks] == [failed["id"]] and models.asked == asked
    latest = client.get("/jobs", params={"kind": "track", "moment": SEEDED}).json()
    assert latest["id"] == failed["id"] and latest["status"] == "failed"

    # The worker is alive again; the person asks, and a new job goes on from what was made.
    models.dies_after = None
    second = client.post(ASK, params={"date": DAY}, headers=auth)
    assert second.status_code == 202 and second.json()["job_id"] != failed["id"]
    done = ended(client, second.json()["job_id"])
    assert (done["status"], done["result"]["count"], done["result"]["fps"]) == ("complete", 80, track.LIVE_FPS)
    moment = client.get(f"/moment/{SEEDED}", params={"date": DAY}).json()
    assert moment["track"]["count"] == 80 and moment["track"]["device"] == "Stand-in GPU"
    assert moment["scene"]["track"]["frames"] == trackjob.FRAMES
    latest = client.get("/jobs", params={"kind": "track", "moment": SEEDED}).json()
    assert latest["id"] == done["id"]  # the newest job is the one a viewer follows

    # Made now: asking again says so, and queues nothing.
    again = client.post(ASK, params={"date": DAY}, headers=auth)
    assert again.status_code == 409 and again.json()["detail"] == "The track is already made"
    assert len([job for job in client.app.state.jobs.jobs.values() if job["kind"] == "track"]) == 2


def test_asking_for_a_track_that_cannot_be_made_or_is_made_is_a_409_and_an_unknown_moment_a_404(
    client: TestClient,
    vault: Vault,
    auth: dict[str, str],
    walked: Hall,  # noqa: F811
) -> None:
    ask = {"params": {"date": DAY}, "headers": auth}
    missing = client.post("/moment/mo_nowhere/track", **ask)
    assert (missing.status_code, missing.json()["detail"]) == (404, "No such moment")
    other_day = client.post(ASK, params={"date": "2026-01-01"}, headers=auth)
    assert (other_day.status_code, other_day.json()["detail"]) == (404, "No such moment")
    assert client.post("/moment/not.a.name/track", **ask).status_code == 400  # the id is a name in the day's folder
    assert client.post(ASK, params={"date": DAY}).status_code == 401  # it spends the card: it needs the token

    # The seeded moment holds no capture: there is nothing to make a track from.
    none = client.post(ASK, **ask)
    assert (none.status_code, none.json()["detail"]) == (409, "This scan has no video to play with")
    moment = scan_of(vault, walked, kept=False)  # a capture whose video was not kept (a scan from before the video was)
    no_video = client.post(ASK, **ask)
    assert (no_video.status_code, no_video.json()["detail"]) == (409, "This scan has no video to play with")
    original.keep(moment, walked.folder / "walk.mp4")
    put_track(vault)  # with its video, and its track made
    made = client.post(ASK, **ask)
    assert (made.status_code, made.json()["detail"]) == (409, "The track is already made")
    # An index with no entry in the scene is not a track made (a part of one is left by a track that failed).
    scene = read_json(moment / "scene.json")
    del scene["track"]
    (moment / "scene.json").write_text(json.dumps(scene))
    assert not trackjob.has_track(moment) and (moment / trackjob.FRAMES).is_file()
    assert not trackjob.has_track(moment / "nowhere")
    assert [job for job in client.app.state.jobs.jobs.values() if job["kind"] == "track"] == []


def test_asking_twice_while_the_track_is_made_is_one_job(
    client: TestClient,
    vault: Vault,
    auth: dict[str, str],
    walked: Hall,  # noqa: F811
) -> None:
    scan_of(vault, walked)
    models = client.app.state.depth = Flaky(walked)
    models.gate = threading.Event()
    first = client.post(ASK, params={"date": DAY}, headers=auth).json()["job_id"]
    # The job is running, held in its first window.
    wait_until(lambda: client.get(f"/jobs/{first}").json()["status"] == "running" and models.asked == 1)
    second = client.post(ASK, params={"date": DAY}, headers=auth)
    assert second.status_code == 202 and second.json()["job_id"] == first
    models.gate.set()
    assert ended(client, first)["status"] == "complete"
    assert [job["id"] for job in client.app.state.jobs.jobs.values() if job["kind"] == "track"] == [first]


def test_the_scans_own_queueing_and_the_asking_share_one_function(
    vault: Vault,
    walked: Hall,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = scan_of(vault, walked)
    jobs, ran, hold = Jobs(), threading.Event(), threading.Event()

    def tracking(*args: object) -> dict:
        ran.set()
        assert hold.wait(WAIT_S)
        return {"count": 1}

    monkeypatch.setattr(videos, "tracked", tracking)
    key = videos.track_later(vault, jobs, None, DAY, SEEDED)
    assert ran.wait(WAIT_S)  # running
    assert key is not None and videos.track_later(vault, jobs, None, DAY, SEEDED) == key  # one job a moment
    hold.set()
    wait_until(lambda: (jobs.get(key) or {})["status"] == "complete")
    shutil.rmtree(moment / "capture")
    assert videos.track_later(vault, jobs, None, DAY, SEEDED) is None  # nothing to make it from: no job


# Whether a track can be made (``track_possible`` of ``GET /moment/{id}``): what the viewer offers to make one by.


def test_the_moment_says_whether_a_track_can_be_made_for_it(
    client: TestClient,
    vault: Vault,
    walked: Hall,  # noqa: F811
) -> None:
    def possible() -> tuple[object, object]:
        body = client.get(f"/moment/{SEEDED}", params={"date": DAY}).json()
        return body["track_possible"], body["track"] is not None

    assert possible() == (False, False)  # a recording: no capture at all
    moment = scan_of(vault, walked, kept=False)
    assert possible() == (False, False)  # a depth model's capture whose video was not kept
    original.keep(moment, walked.folder / "walk.mp4")
    assert possible() == (True, False)  # the two it is made from, and no track: the viewer offers to make one
    put_track(vault)
    assert possible() == (True, True)  # made: the field does not say so, `track` does
    meta = json.loads((moment / "capture" / "capture.json").read_text())
    (moment / "capture" / "capture.json").write_text(json.dumps(meta | {"by": "lidar"}))
    assert possible()[0] is False  # a LiDAR scan has its own depth
    (moment / "capture" / "capture.json").write_text("{torn")
    assert possible()[0] is False  # a capture that does not parse is not one
