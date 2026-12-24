"""Deleting a span of a day (DELETE /day/{date}/hours, ingest/forget.py): what it held leaves the
source files, the search database file, the notes and the review, and nothing written later can
bring it back."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import CAPTURE_DAY, DAY, capture_session
from fastapi.testclient import TestClient
from ingest import forget, holds
from ingest.api import create_app, videos
from ingest.api.jobs import Jobs
from ingest.config import Settings
from ingest.forget import _cut_csv, _cut_zip
from ingest.notes import Notes
from ingest.store import LifeStore
from ingest.time import instant
from ingest.vault import Vault, read_lines

GONE = "Wikipedia"  # only in the morning's 09:05-09:11 (the click, the page, the copy)


@pytest.fixture
def api(vault: Vault) -> Iterator[TestClient]:
    settings = Settings(vault_root=vault.root, vector_search=False, _env_file=None)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        client.headers["Authorization"] = f"Bearer {vault.token}"
        yield client


def delete(api: TestClient, day: str, t0: str, t1: str) -> object:
    return api.request("DELETE", f"/day/{day}/hours", json={"t0": f"{day}T{t0}-04:00", "t1": f"{day}T{t1}-04:00"})


def everything(vault: Vault) -> bytes:
    """Every byte the vault holds, so a deleted phrase can be looked for anywhere in it."""
    return b"".join(p.read_bytes() for p in sorted(vault.root.rglob("*")) if p.is_file())


def test_a_deleted_span_leaves_capture_search_notes_and_the_database_file(vault: Vault, api: TestClient) -> None:
    capture_session(vault)
    Notes(LifeStore(vault)).write_day(CAPTURE_DAY)
    api.post(f"/day/{CAPTURE_DAY}/review").raise_for_status()
    assert GONE.encode() in everything(vault)
    response = delete(api, CAPTURE_DAY, "09:05:00", "09:11:00")
    assert response.status_code == 200, response.text
    assert response.json()["removed"]["capture"] == 5  # the search, its page, the click, the page, the copy
    assert GONE.encode() not in everything(vault)  # logs, notes, review, timeline, daycube.sqlite and its WAL
    assert not api.get("/search", params={"q": "wikipedia"}).json()["evidence"]
    browser = read_lines(vault.root / "capture" / CAPTURE_DAY / "browser.jsonl")
    assert [r["t"][11:19] for r in browser] == [
        "09:00:00",
        "09:12:00",
        "09:20:00",
        "09:25:00",
        "09:25:10",
        "09:30:10",
        "09:31:00",
    ]
    assert api.get("/search", params={"q": "marmoset"}).json()["evidence"]  # what lies outside the span stays
    daily = (vault.root / "notes" / "Daily" / f"{CAPTURE_DAY}.md").read_text(encoding="utf-8")
    assert "CS 136" in daily and "linear probing" not in daily.lower()


def test_nothing_written_later_brings_the_span_back(vault: Vault, api: TestClient) -> None:
    capture_session(vault)
    delete(api, CAPTURE_DAY, "09:05:00", "09:11:00").raise_for_status()
    late = {"id": "late", "t": f"{CAPTURE_DAY}T09:06:00-04:00", "kind": "page", "url": "https://en.wikipedia.org/"}
    after = dict(late, id="after", t=f"{CAPTURE_DAY}T09:40:00-04:00")
    Vault(vault.root).append_lines(
        vault.root / "capture" / CAPTURE_DAY / "browser.jsonl", [late, after]
    )  # the receiver
    ids = [r["id"] for r in read_lines(vault.root / "capture" / CAPTURE_DAY / "browser.jsonl")]
    assert "after" in ids and "late" not in ids
    assert api.get(f"/day/{CAPTURE_DAY}/deletions").json()[0]["t0"] == f"{CAPTURE_DAY}T09:05:00-04:00"


def test_a_recording_in_the_span_goes_whole_and_the_day_stays_valid(vault: Vault, api: TestClient) -> None:
    folder = vault.day_path(DAY)
    meta = json.loads((folder / "moments" / "mo_001" / "meta.json").read_text(encoding="utf-8"))
    assert meta["t0"] == f"{DAY}T12:40:00-04:00"
    before = read_lines(folder / "events.jsonl")
    response = delete(api, DAY, "12:30:00", "12:41:00")
    assert response.status_code == 200, response.text
    assert response.json()["removed"]["recordings"] == 1
    assert not (folder / "moments" / "mo_001").exists()
    events = read_lines(folder / "events.jsonl")
    span = (instant(f"{DAY}T12:30:00-04:00"), instant(f"{DAY}T12:41:00-04:00"))
    assert all(not span[0] <= instant(e["t"]) < span[1] and e.get("moment_id") != "mo_001" for e in events)
    assert len(events) < len(before)
    graph = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
    assert all(n["id"] != "mo_001" for n in graph["nodes"]) and all(
        "mo_001" not in json.dumps(e) for e in graph["edges"]
    )
    assert Vault(vault.root).validate(DAY)["valid"]
    assert api.get(f"/day/{DAY}").status_code == 200
    for place in json.loads((folder / "day.json").read_text(encoding="utf-8"))["places"]:
        a, b = instant(place["t0"]), instant(place["t1"])
        assert not (span[0] <= a < span[1] or span[0] < b <= span[1]) or (a < span[0] and b > span[1])


class Held:
    """Files that a program has open, as Windows has them: they cannot be removed, nor the folders they are in, until they are ``let_go``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
        self.paths, unlink = set(paths), Path.unlink
        self.tries = 0

        def held(path: Path, missing_ok: bool = False) -> None:
            if path in self.paths:
                self.tries += 1
                raise PermissionError(13, "[WinError 32] the file is being used by another process", str(path))
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", held)

    def let_go(self) -> None:
        self.paths.clear()


RECORDING = ("12:30:00", "12:41:00")  # the span that mo_001 is in


@pytest.mark.parametrize("name", ["replay/new/matte/000001.png", "track/f000007.jpg", "video.mp4"])
def test_a_file_that_is_held_open_is_said_and_the_next_deletion_takes_it(
    vault: Vault, api: TestClient, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    moment = vault.day_path(DAY) / "moments" / "mo_001"
    for file in ("replay/new/matte/000001.png", "track/f000007.jpg", "track/z.jpg", "video.mp4", "zz.bin"):
        (moment / file).parent.mkdir(parents=True, exist_ok=True)
        (moment / file).write_bytes(b"x")
    monkeypatch.setattr(forget, "HELD_S", 0.6)
    held = Held(monkeypatch, moment / name)
    first = delete(api, DAY, *RECORDING).json()
    assert first["left"] == [f"{DAY}/moments/mo_001/{name}"] and first["removed"]["recordings"] == 0 and held.tries > 2
    assert sorted(p.relative_to(moment).as_posix() for p in moment.rglob("*") if p.is_file()) == sorted(
        [forget.MARK, name]
    )
    assert (
        api.get(f"/day/{DAY}").status_code == 200 and Vault(vault.root).validate(DAY)["valid"]
    )  # the day does not have it
    assert api.get(f"/day/{DAY}/deletions").json()[-1]["left"] == first["left"]
    assert forget.finish(vault) == first["left"]
    held.let_go()
    again = delete(api, CAPTURE_DAY, "03:00:00", "03:01:00").json()  # any deletion takes it
    assert again["removed"]["recordings"] == 1 and "left" not in again and not moment.exists()


def test_a_folder_that_does_not_go_at_the_last_is_still_found(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    moment, rmdir = vault.day_path(DAY) / "moments" / "mo_001", Path.rmdir
    outside = vault.root.parent / "elsewhere"
    outside.mkdir()
    (outside / "kept.txt").write_text("x")
    (moment / "link").symlink_to(outside)
    monkeypatch.setattr(forget, "HELD_S", 0.3)
    with monkeypatch.context() as open_in_explorer:

        def held(path: Path) -> None:
            if path == moment:
                raise PermissionError(13, "[WinError 32]", str(path))
            rmdir(path)

        open_in_explorer.setattr(Path, "rmdir", held)
        left = forget.forget(vault, DAY, tuple(instant(f"{DAY}T{t}-04:00") for t in RECORDING))["left"]
    assert left == [f"{DAY}/moments/mo_001"] and [p.name for p in moment.iterdir()] == [forget.MARK]
    assert forget.finish(vault) == [] and not moment.exists() and (outside / "kept.txt").is_file()


def test_a_file_that_is_let_go_soon_is_waited_for(
    vault: Vault, api: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = vault.day_path(DAY) / "moments" / "mo_001"
    spoken = vault.root / "derived" / "speech" / DAY / "mo_001" / "words.json"
    spoken.parent.mkdir(parents=True)
    spoken.write_bytes(b"x")
    held = Held(monkeypatch, moment / "scene.json", spoken)
    threading.Timer(0.7, held.let_go).start()
    done = delete(api, DAY, *RECORDING).json()
    assert (
        done["removed"]["recordings"] == 1 and "left" not in done and not moment.exists() and not spoken.parent.exists()
    )


def test_what_was_left_goes_when_the_api_starts(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    spoken = vault.root / "derived" / "speech" / DAY / "mo_001" / "words.json"
    spoken.parent.mkdir(parents=True)
    spoken.write_bytes(b"x")
    monkeypatch.setattr(forget, "HELD_S", 0.3)
    held = Held(monkeypatch, spoken)
    done = forget.forget(vault, DAY, tuple(instant(f"{DAY}T{t}-04:00") for t in RECORDING))
    assert done["left"] == [spoken.relative_to(vault.root).as_posix()] and done["removed"]["recordings"] == 1
    held.let_go()
    with TestClient(create_app(Settings(vault_root=vault.root, vector_search=False, _env_file=None))):
        deadline = time.monotonic() + 5
        while spoken.parent.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    assert not spoken.parent.exists()


def test_a_folder_that_an_old_deletion_left_goes_with_the_next_one_and_one_being_imported_does_not(
    vault: Vault, api: TestClient
) -> None:
    moments = vault.day_path(DAY) / "moments"
    for name in ("mo_scan_left", "mo_scan_coming"):
        (moments / name / "track").mkdir(parents=True)
        (moments / name / "track" / "f000000.jpg").write_bytes(b"x")
    long_ago = time.time() - 2 * forget.ABANDONED_S
    for path in [*(moments / "mo_scan_left").rglob("*"), moments / "mo_scan_left"]:
        os.utime(path, (long_ago, long_ago))
    delete(api, DAY, "03:00:00", "03:01:00")
    assert not (moments / "mo_scan_left").exists() and (moments / "mo_scan_coming/track/f000000.jpg").is_file()


def writing(moment: Path, begun: threading.Event) -> Callable:
    """A job's work that writes a file in ``moment`` every 10 ms until it is told to stop, making its folder again as a careless one would."""

    def work(step: object, stopped: Callable[[], bool], preempted: int) -> dict:
        for n in range(10**6):
            (moment / "track").mkdir(parents=True, exist_ok=True)
            (moment / "track" / f"f{n:06d}.jpg").write_bytes(b"x")
            begun.set()
            if stopped():
                raise videos.Preempted
            time.sleep(0.01)
        return {}

    return work


def test_a_job_that_writes_in_the_recording_is_stopped_first_and_none_begins_after(
    vault: Vault, api: TestClient
) -> None:
    moment, jobs, begun = vault.day_path(DAY) / "moments" / "mo_001", Jobs(), threading.Event()
    work = videos.in_moment(vault, DAY, "mo_001", writing(moment, begun))
    running = jobs.admit_track(DAY, "mo_001", work)
    waiting = jobs.admit_splat(DAY, "mo_001", work)
    assert begun.wait(5)
    done = delete(api, DAY, *RECORDING).json()
    assert done["removed"]["recordings"] == 1 and "left" not in done
    deadline = time.monotonic() + 5
    while any(jobs.get(j)["status"] != "failed" for j in (running, waiting)) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [(jobs.get(j)["status"], jobs.get(j)["message"]) for j in (running, waiting)] == [
        ("failed", holds.DELETED)
    ] * 2
    assert not moment.exists()


def test_a_job_that_does_not_stop_keeps_the_recording_findable(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    moment, over = vault.day_path(DAY) / "moments" / "mo_001", threading.Event()
    span = tuple(instant(f"{DAY}T{t}-04:00") for t in RECORDING)
    monkeypatch.setattr(forget.holds, "STOP_S", 0.2)
    inside = threading.Event()

    def stubborn() -> None:
        with holds.working(moment):
            inside.set()
            over.wait(10)

    thread = threading.Thread(target=stubborn)
    thread.start()
    assert inside.wait(5)
    first = forget.forget(vault, DAY, span)
    assert first["left"] == [f"{DAY}/moments/mo_001"] and [p.name for p in moment.iterdir()] == [forget.MARK]
    over.set()
    thread.join()
    assert forget.forget(vault, DAY, span)["removed"]["recordings"] == 1 and not moment.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is not installed")
def test_an_imported_memo_in_the_span_goes_with_the_original_the_inbox_kept(vault: Vault, api: TestClient) -> None:
    from ingest.phone import inbox

    drop = inbox.folder(vault)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=30", "-c:a", "aac",
         "-metadata", "creation_time=2026-10-24T19:40:30.000000Z", str(drop / "memo.m4a")],
        check=True,
    )  # fmt: skip
    assert inbox.process(vault, now=time.time() + 60, say=lambda _: None, transcribe=False)["imported"]
    original = next((drop / "imported").rglob("memo.m4a"))
    moment = vault.root / "2026-10-24" / "moments" / "mo_voice_20261024_194030"
    assert moment.is_dir()
    response = delete(api, "2026-10-24", "15:39:00", "15:41:00")  # the memo ran from 15:40:00 to 15:40:30
    assert response.status_code == 200, response.text
    removed = response.json()["removed"]
    assert removed["recordings"] == 1 and removed["phone originals"] == 1
    assert not original.exists() and not moment.exists()


def test_items_made_from_a_recording_in_the_span_go(vault: Vault, api: TestClient) -> None:
    def items(day: str, ident: str, recorded: dict | None, moment: str | None = None) -> Path:
        folder = vault.root / day / "items" / ident
        (folder / "crops").mkdir(parents=True)
        source = {"kind": "scan", "file": "walk", "recorded": recorded, "moment": moment}
        (folder / "items.json").write_text(json.dumps({"id": ident, "source": source, "items": []}), encoding="utf-8")
        return folder

    at = lambda clock: f"{DAY}T{clock}-04:00"  # noqa: E731
    inside = items(DAY, "it_000000000001", {"t0": at("12:35:00"), "duration_s": 600})  # 12:35 to 12:45
    before = items(DAY, "it_000000000002", {"t0": at("11:00:00"), "duration_s": 600})
    unknown = items(DAY, "it_000000000003", None)  # does not say when: cannot be shown to lie outside
    elsewhere = items("2026-10-19", "it_000000000004", None)
    of_the_recording = items("2026-10-19", "it_000000000005", None, moment="mo_001")  # mo_001 began at 12:40
    response = delete(api, DAY, "12:40:00", "12:41:00")
    assert response.status_code == 200, response.text
    assert response.json()["removed"]["item sets"] == 3
    assert not inside.exists() and not unknown.exists() and not of_the_recording.exists()
    assert before.exists() and elsewhere.exists()
    assert [s["id"] for s in api.get("/items").json()] == ["it_000000000002", "it_000000000004"]


def test_memories_taken_in_the_span_go_with_their_scene(vault: Vault, api: TestClient) -> None:
    def memory(ident: str, source: dict) -> Path:
        folder = vault.root / DAY / "memories" / ident
        folder.mkdir(parents=True)
        (folder / "memory.json").write_text(json.dumps({"splats": 1, "source": source}), encoding="utf-8")
        (folder / "memory.splat").write_bytes(bytes(32))
        return folder

    frame = memory("mem_00000000000a", {"moment": "mo_001", "frame": 3, "t_s": 1.0, "t0": f"{DAY}T12:40:00-04:00"})
    local = instant(f"{DAY}T09:07:00-04:00").astimezone().replace(tzinfo=None)  # EXIF: the PC's wall time
    photo = memory("mem_00000000000b", {"file": "IMG_1.jpg", "taken": local.isoformat()})
    later = memory("mem_00000000000c", {"file": "IMG_2.jpg", "taken": f"{DAY}T18:00:00-04:00"})
    assert delete(api, DAY, "09:00:00", "09:15:00").json()["removed"]["memories"] == 1
    assert not photo.exists() and frame.exists() and later.exists()
    # A frame of a recording goes with it, though the frame itself is just after the span.
    assert delete(api, DAY, "12:30:00", "12:40:30").json()["removed"]["memories"] == 1
    assert not frame.exists() and later.exists()


@pytest.mark.parametrize(
    ("t0", "t1"), [("10:00:00", "09:00:00"), ("23:30:00", "2026-10-21T00:30:00-04:00"), ("09:00:00", "09:00:00")]
)
def test_a_span_must_lie_in_its_day_and_end_after_it_starts(vault: Vault, api: TestClient, t0: str, t1: str) -> None:
    end = t1 if "T" in t1 else f"{DAY}T{t1}-04:00"
    response = api.request("DELETE", f"/day/{DAY}/hours", json={"t0": f"{DAY}T{t0}-04:00", "t1": end})
    assert response.status_code == 422
    assert not (vault.root / "deletions.jsonl").exists()


def test_deleting_needs_the_vault_token(vault: Vault, api: TestClient) -> None:
    del api.headers["Authorization"]
    assert delete(api, DAY, "09:00:00", "10:00:00").status_code == 401


def test_sensor_rows_in_the_span_go_from_a_csv_and_a_zip(tmp_path: Path) -> None:
    base = 1_792_605_600  # 2026-10-21T18:00:00Z
    text = "time,seconds_elapsed,latitude\n" + "".join(f"{(base + s) * 10**9},{s},43.6\n" for s in range(0, 600, 60))
    span = (instant("2026-10-21T18:02:00+00:00"), instant("2026-10-21T18:05:00+00:00"))
    cut, removed = _cut_csv(text, span)
    assert removed == 3 and [line.split(",")[1] for line in cut.splitlines()[1:]] == [
        "0",
        "60",
        "300",
        "360",
        "420",
        "480",
        "540",
    ]
    import zipfile

    path = tmp_path / "walk.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Location.csv", text)
        archive.writestr("Metadata.csv", "device,version\nphone,1\n")
    assert _cut_zip(path, span) == 3
    with zipfile.ZipFile(path) as archive:
        assert (
            archive.read("Location.csv").decode() == cut
            and archive.read("Metadata.csv") == b"device,version\nphone,1\n"
        )


def test_the_last_hour_is_deleted_a_day_at_a_time(
    vault: Vault, api: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    import ingest.api

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:
            return dt.datetime(2026, 10, 23, 0, 20, tzinfo=tz)

    monkeypatch.setattr(ingest.api.deps, "datetime", Clock)
    response = api.request("DELETE", "/recent", params={"minutes": 60})
    assert response.status_code == 200, response.text
    spans = [(d["date"], d["t0"][11:16], d["t1"][11:16]) for d in response.json()["deleted"]]
    assert spans == [("2026-10-22", "23:20", "00:00"), ("2026-10-23", "00:00", "00:20")]


def test_a_span_deleted_inside_a_stretch_is_cut_out_of_the_timeline(vault: Vault, api: TestClient) -> None:
    """Five minutes deleted from ninety of coding: the timeline keeps what was in front before
    and after, says nothing of the span, and joins nothing across it."""
    from ingest.review import timeline
    from test_day_review import DAY as CODED
    from test_day_review import ZONE, golden

    golden(vault, CODED)
    timeline.write(vault, CODED, ZONE)
    assert delete(api, CODED, "09:40:00", "09:45:00").status_code == 200
    desk = [(s["t"][11:19], s["until"][11:19]) for s in timeline.read(vault, CODED) if s["category"] == "coding"]
    assert desk == [("09:00:00", "09:40:00"), ("09:45:00", "10:30:00")]
    assert timeline.write(vault, CODED, ZONE)["desk_s"] == 9000 - 300
