"""The desk microphone (capture/microphone.py): sound above the room opens a recording with the 2 s
before it, two quiet minutes close it, too little sound is dropped, nothing is heard while you are
away or it is off, a crash's recording is kept at the next start, and a kept recording becomes the
vault's sound of the day with its conversations job."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from capture import microphone
from capture.microphone import BLOCK_S, CLOSE_AFTER_S, PRE_ROLL_S, RATE, SETTINGS, SPOOL, Gate, Recorder, level_db

T0 = 1_800_000_000.0
BLOCK = int(RATE * BLOCK_S)


def quiet(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0, 30, BLOCK).astype(np.int16)  # about -60 dBFS: a quiet room


def loud(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(BLOCK) / RATE
    return (3000 * np.sin(2 * np.pi * 220 * t) + rng.normal(0, 30, BLOCK)).astype(np.int16)  # speech-loud


def recorder(tmp_path: Path, kept: list, present: list[bool] | None = None, **kw: object) -> Recorder:
    (tmp_path / SETTINGS).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / SETTINGS).write_text(json.dumps({"enabled": True}))

    def encode(raw: Path, target: Path, rate: int) -> None:
        target.write_bytes(raw.read_bytes())

    def keep(path: Path, start: datetime, device: str) -> None:
        kept.append((path.read_bytes(), start, device))

    return Recorder(tmp_path, lambda: (present or [True])[-1], keep, encode=encode, **kw)


def play(rec: Recorder, blocks: list[np.ndarray], start: float = T0) -> float:
    t = start
    for block in blocks:
        t += BLOCK_S
        rec.feed(block, t)
    return t


def test_the_gate_follows_the_room() -> None:
    rng = np.random.default_rng(0)
    gate = Gate()
    assert not any(gate(level_db(quiet(rng))) for _ in range(100))
    assert gate(level_db(loud(rng)))
    hum = (rng.normal(0, 600, BLOCK)).astype(np.int16)  # a louder room (-35 dBFS): a fan, after a while, is the room
    for _ in range(600):
        gate(level_db(hum))
    assert not gate(level_db(hum)) and gate(level_db(loud(rng)))
    fresh = Gate()
    assert fresh(level_db(loud(rng)))  # talk already going when it starts listening


def test_sound_opens_a_recording_with_what_came_before_and_quiet_closes_it(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    kept: list = []
    rec = recorder(tmp_path, kept)
    rec.device_name = "USB microphone"
    t = play(rec, [quiet(rng) for _ in range(300)])  # 30 s of a quiet room: nothing kept
    assert rec.recording is None and not (tmp_path / SPOOL).exists()
    speech_at = t
    t = play(rec, [loud(rng) for _ in range(200)], t)  # 20 s of talk
    assert rec.recording is not None and rec.state()["recording_since"] is not None
    t = play(rec, [quiet(rng) for _ in range(int(CLOSE_AFTER_S / BLOCK_S) + 5)], t)
    assert rec.recording is None and len(kept) == 1
    data, start, device = kept[0]
    assert device == "desk"
    assert start.timestamp() == pytest.approx(speech_at - PRE_ROLL_S + BLOCK_S, abs=0.11)
    seconds = len(data) / 2 / RATE
    assert seconds == pytest.approx(PRE_ROLL_S + 20 + CLOSE_AFTER_S, abs=0.5)
    assert not list((tmp_path / SPOOL).glob("*"))  # the spool is emptied once kept
    assert rec.state()["kept_today"] in (0, 1)  # counted under the day it began (UTC)


def test_a_moment_of_noise_is_dropped(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    kept: list = []
    rec = recorder(tmp_path, kept)
    t = play(rec, [quiet(rng) for _ in range(100)])
    t = play(rec, [loud(rng) for _ in range(30)], t)  # a door: 3 s
    play(rec, [quiet(rng) for _ in range(int(CLOSE_AFTER_S / BLOCK_S) + 5)], t)
    assert kept == [] and rec.dropped == 1 and not list((tmp_path / SPOOL).glob("*"))


def test_nothing_is_heard_while_away_or_switched_off(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    kept: list = []
    present = [True]
    opened: list[str | None] = []

    class Stream:
        def __init__(self) -> None:
            self.closed = False

        def stop(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    streams: list[Stream] = []

    def open_stream(device: str | None, push: object) -> tuple[Stream, str]:
        opened.append(device)
        streams.append(Stream())
        return streams[-1], "USB microphone"

    rec = recorder(tmp_path, kept, present, open_stream=open_stream, check_s=0.01)
    rec.step()
    assert rec.state()["state"] == "listening" and rec.device_name == "USB microphone" and opened == [None]
    play(rec, [quiet(rng) for _ in range(50)] + [loud(rng) for _ in range(120)])
    present.append(False)  # you left: what was said is kept, and the microphone is let go
    rec.step()
    assert rec.state()["state"] == "away or paused" and len(kept) == 1 and streams[0].closed and rec.stream is None
    present.append(True)
    (tmp_path / SETTINGS).write_text(json.dumps({"enabled": False}))
    rec.step()
    assert rec.state()["state"] == "off" and rec.stream is None and len(opened) == 1


def test_a_recording_a_crash_left_is_kept_at_the_next_start(tmp_path: Path) -> None:
    spool = tmp_path / SPOOL
    spool.mkdir(parents=True)
    raw = spool / "20270115T080000000000Z.pcm"
    raw.write_bytes(np.zeros(RATE * 30, np.int16).tobytes())
    raw.with_suffix(".json").write_text(json.dumps({"t0": T0, "rate": RATE, "device": "USB microphone"}))
    kept: list = []
    rec = recorder(tmp_path, kept)
    rec.finish_left_over()
    assert len(kept) == 1 and kept[0][1] == datetime.fromtimestamp(T0, UTC)
    assert not list(spool.glob("*"))


def test_a_recording_that_cannot_be_kept_waits_in_the_spool(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)

    def fail(path: Path, start: datetime, device: str) -> None:
        raise OSError("disk full")

    rec = Recorder(tmp_path, lambda: True, fail, encode=lambda raw, target, rate: target.write_bytes(b"x"))
    t = play(rec, [loud(rng) for _ in range(120)])
    play(rec, [quiet(rng) for _ in range(int(CLOSE_AFTER_S / BLOCK_S) + 5)], t)
    assert "disk full" in rec.state()["error"] and len(list((tmp_path / SPOOL).glob("*.pcm"))) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs FFmpeg and ffprobe")
def test_a_kept_recording_is_sound_of_the_day_with_its_conversations_job(tmp_path: Path) -> None:
    from ingest.jobs.store import Jobs
    from ingest.phone.importer import keep_sound
    from ingest.vault import Vault

    vault = Vault(tmp_path / "vault")
    vault.initialize()
    rng = np.random.default_rng(5)
    raw = tmp_path / "rec.pcm"
    raw.write_bytes(np.concatenate([loud(rng) for _ in range(100)]).tobytes())
    target = tmp_path / "rec.m4a"
    microphone.encode_m4a(raw, target, RATE)
    start = datetime.fromtimestamp(T0, UTC)
    kept = keep_sound(vault, target, "desk", start, say=lambda _: None)
    assert kept["audio"].startswith("sources/audio/desk/") and kept["duration_s"] == pytest.approx(10, abs=0.2)
    assert (vault.root / kept["audio"]).is_file()
    jobs = Jobs.of(vault.root)
    try:
        job = jobs.get(kept["job"])
    finally:
        jobs.close()
    assert job["stage"] == "conversations" and job["inputs"]["t0"] == start.isoformat()
