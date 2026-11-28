"""The desk microphone: what is said at the computer, kept as sound of the day.

While you are at the computer (recording not paused, and not away: ``Receiver.person_away``, no
input and no gaze for five minutes, or the lock screen), the receiver listens to Windows' default
input device, or the one named in ``vault/capture/microphone.json``. Sound well above the room's
own level opens a recording (``Gate``: 10 dB over the quietest tenth of the last minute and above
-60 dBFS, or above -30 dBFS whatever the room, so talk already going when it starts listening
counts), with the 2 s before it. Two minutes without such sound, an hour, leaving, a pause or the
receiver stopping closes it. A recording that held less than 8 s of such sound is dropped: no
conversation can be in it.

A closed recording goes to the vault as the phone app's hours do (``ingest.phone.importer.
keep_sound``): ``sources/audio/desk/<UTC start>.m4a`` and a ``conversations`` job, which finds the
talks in it with a speech detector (at least 8 s of speech), each a talk moment with its speech job
(who spoke, what was said: ``docs/speech.md``). Kept as 16 kHz mono AAC at 32 kbps, about 14 MB an
hour of recording; nothing between recordings, and nothing at all while paused or away. While a
recording is open its sound is in ``vault/capture/microphone/`` as raw samples with a note of
their start; a recording left there by a crash is finished at the next start.

Off unless switched on: ``python -m capture mic on`` (``{"enabled": true}``). Windows shows its own
microphone-in-use icon in the taskbar while the stream is open, which is only while you are at
the computer; ``doctor`` and ``/status`` (``microphone``) say whether it is listening or recording,
on which device, and how much was kept today.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("capture.microphone")

RATE = 16_000
BLOCK_S = 0.1
FLOOR_S = 60.0  # the room's level: the quietest tenth of this long
ABOVE_DB = 10.0
MIN_DB = -60.0
LOUD_DB = -30.0  # talk close to a desk microphone: sound whatever the room's level
PRE_ROLL_S = 2.0
CLOSE_AFTER_S = 120.0  # as the conversations job joins speech
MAX_S = 3600.0
MIN_ACTIVE_S = 8.0  # the conversations job keeps stretches with at least 8 s of speech
DEVICE = "desk"
BITRATE = "32k"
SETTINGS = Path("capture") / "microphone.json"
SPOOL = Path("capture") / "microphone"


def settings(vault_root: Path) -> dict:
    try:
        value = json.loads((vault_root / SETTINGS).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def level_db(samples: np.ndarray) -> float:
    """A block's loudness in dB of full scale (int16 samples)."""
    x = np.asarray(samples, dtype=np.float64) / 32768.0
    rms = math.sqrt(float(np.mean(x * x))) if len(x) else 0.0
    return 20 * math.log10(max(rms, 1e-6))


class Gate:
    """Whether a block is sound above the room: ``ABOVE_DB`` over the quietest tenth of the last
    ``FLOOR_S`` of blocks and above ``MIN_DB``, or above ``LOUD_DB``."""

    def __init__(self, block_s: float = BLOCK_S) -> None:
        self.levels: deque[float] = deque(maxlen=max(10, int(FLOOR_S / block_s)))

    def __call__(self, db: float) -> bool:
        self.levels.append(db)
        floor = float(np.percentile(self.levels, 10)) if len(self.levels) >= 10 else db
        return db > LOUD_DB or db > max(floor + ABOVE_DB, MIN_DB)

    def reset(self) -> None:
        self.levels.clear()


@dataclass
class Open:
    t0: float  # epoch seconds of its first sample
    path: Path  # raw int16 samples
    samples: int = 0
    active_s: float = 0.0
    last_active: float = 0.0


class Recorder(threading.Thread):
    """Listens while ``present()`` says you are at the computer; keeps recordings with ``keep``
    (a path to finished audio, its UTC start, its device name)."""

    def __init__(
        self,
        vault_root: Path,
        present: Callable[[], bool],
        keep: Callable[[Path, datetime, str], Any],
        *,
        open_stream: Callable[[str | None, Callable[[np.ndarray], None]], Any] | None = None,
        encode: Callable[[Path, Path, int], None] | None = None,
        clock: Callable[[], float] = time.time,
        check_s: float = 1.0,
    ) -> None:
        super().__init__(name="desk microphone", daemon=True)
        self.vault_root = vault_root
        self.spool = vault_root / SPOOL
        self.present, self.keep, self.clock, self.check_s = present, keep, clock, check_s
        self.open_stream = open_stream or open_sounddevice
        self.encode = encode or encode_m4a
        self.blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=600)
        self.stopping = threading.Event()
        self.stream: Any = None
        self.device_name: str | None = None
        self.gate = Gate()
        self.recording: Open | None = None
        self.pre_roll: deque[np.ndarray] = deque(maxlen=int(PRE_ROLL_S / BLOCK_S))
        self.state_name = "starting"
        self.error: str | None = None
        self.kept: list[dict] = []  # today's: start, seconds, active seconds
        self.dropped = 0

    # -- the thread -----------------------------------------------------------------------------

    def run(self) -> None:
        self.finish_left_over()
        while not self.stopping.is_set():
            try:
                self.step()
            except Exception as error:  # noqa: BLE001 - the microphone must never stop the receiver
                log.exception("desk microphone")
                self.error = f"{type(error).__name__}: {error}"[:200]
                self._close("error")
                self._release()
                self.stopping.wait(30)
        self._close("stopped")
        self._release()
        self.state_name = "stopped"

    def stop(self) -> None:
        self.stopping.set()

    def step(self) -> None:
        wanted = settings(self.vault_root)
        if not wanted.get("enabled"):
            self._close("switched off")
            self._release()
            self.state_name = "off"
            self.stopping.wait(5 * self.check_s)
            return
        if not self.present():
            self._close("away or paused")
            self._release()
            self.state_name = "away or paused"
            self.stopping.wait(self.check_s)
            return
        if self.stream is None:
            device = wanted.get("device")
            self.stream, self.device_name = self.open_stream(device, self._push)
            self.gate.reset()
            self.error = None
        self.state_name = "recording" if self.recording is not None else "listening"
        deadline = time.monotonic() + self.check_s
        while time.monotonic() < deadline and not self.stopping.is_set():
            try:
                block = self.blocks.get(timeout=0.2)
            except queue.Empty:
                continue
            self.feed(block, self.clock())

    def _push(self, block: np.ndarray) -> None:
        """From the audio callback: never blocks; a full queue drops the oldest."""
        try:
            self.blocks.put_nowait(block)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self.blocks.get_nowait()
            with contextlib.suppress(queue.Full):
                self.blocks.put_nowait(block)

    # -- recordings -----------------------------------------------------------------------------

    def feed(self, block: np.ndarray, now: float) -> None:
        """One block of int16 samples that ended at ``now``."""
        block = np.asarray(block, dtype=np.int16).reshape(-1)
        active = self.gate(level_db(block))
        seconds = len(block) / RATE
        rec = self.recording
        if rec is None:
            self.pre_roll.append(block)
            if not active:
                return
            before = list(self.pre_roll)
            start = now - sum(len(b) for b in before) / RATE
            rec = self.recording = self._open(start)
            for b in before:
                self._write(rec, b)
            self.pre_roll.clear()
        else:
            self._write(rec, block)
        if active:
            rec.active_s += seconds
            rec.last_active = now
        if now - rec.last_active >= CLOSE_AFTER_S:
            self._close("quiet")
        elif rec.samples / RATE >= MAX_S:
            self._close("an hour")

    def _open(self, start: float) -> Open:
        self.spool.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(start, UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = self.spool / f"{stamp}.pcm"
        path.with_suffix(".json").write_text(json.dumps({"t0": start, "rate": RATE, "device": self.device_name}))
        path.write_bytes(b"")
        return Open(start, path, last_active=start)

    def _write(self, rec: Open, block: np.ndarray) -> None:
        with rec.path.open("ab") as out:
            out.write(np.ascontiguousarray(block, dtype="<i2").tobytes())
        rec.samples += len(block)

    def _close(self, why: str) -> None:
        rec, self.recording = self.recording, None
        self.pre_roll.clear()
        if rec is None:
            return
        meta = {"t0": rec.t0, "rate": RATE, "device": self.device_name, "active_s": round(rec.active_s, 1)}
        rec.path.with_suffix(".json").write_text(json.dumps(meta))
        self._finish(rec.path, meta, why)

    def _finish(self, raw: Path, meta: dict, why: str) -> None:
        """Encode a closed recording and keep it, or drop it when it held too little sound."""
        seconds = raw.stat().st_size / 2 / meta.get("rate", RATE) if raw.exists() else 0.0
        active = meta.get("active_s")
        if (active is not None and active < MIN_ACTIVE_S) or seconds < MIN_ACTIVE_S:
            self.dropped += 1
            _remove(raw)
            return
        target = raw.with_suffix(".m4a")
        start = datetime.fromtimestamp(float(meta["t0"]), UTC)
        try:
            self.encode(raw, target, int(meta.get("rate", RATE)))
            self.keep(target, start, DEVICE)
        except Exception as error:  # noqa: BLE001 - kept for the next start to try again
            log.warning("desk recording from %s not kept yet: %s", start.isoformat(), error)
            self.error = f"keeping a recording: {error}"[:200]
            return
        _remove(raw, target)
        self.kept = [k for k in self.kept if k["start"][:10] == start.date().isoformat()]
        self.kept.append({"start": start.isoformat(), "seconds": round(seconds, 1), "active_s": active, "why": why})
        log.info("desk recording kept: %s, %.0f s (%s)", start.isoformat(), seconds, why)

    def finish_left_over(self) -> None:
        """Recordings a crash left in the spool: kept as if closed then (their sound is all there)."""
        if not self.spool.is_dir():
            return
        for raw in sorted(self.spool.glob("*.pcm")):
            try:
                meta = json.loads(raw.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = None
            if not isinstance(meta, dict) or "t0" not in meta:
                continue
            meta.setdefault("active_s", None)  # not known: kept if long enough, the job decides
            self._finish(raw, meta, "left over")

    def _release(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.stop()
                stream.close()
        while not self.blocks.empty():
            with contextlib.suppress(queue.Empty):
                self.blocks.get_nowait()

    def state(self) -> dict:
        today = datetime.now(UTC).date().isoformat()
        kept = [k for k in self.kept if k["start"][:10] == today]
        return {
            "running": self.is_alive(),
            "state": self.state_name,
            "device": self.device_name,
            "recording_since": None
            if self.recording is None
            else datetime.fromtimestamp(self.recording.t0, UTC).isoformat(),
            "kept_today": len(kept),
            "kept_today_s": round(sum(k["seconds"] for k in kept), 1),
            "dropped": self.dropped,
            "error": self.error,
        }


def _remove(*paths: Path) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink()
        if path.suffix == ".pcm":
            with contextlib.suppress(OSError):
                path.with_suffix(".json").unlink()


def open_sounddevice(device: str | None, push: Callable[[np.ndarray], None]) -> tuple[Any, str]:
    """An input stream on ``device`` (a name, or part of one; None: Windows' default), 16 kHz mono
    int16 in blocks of 100 ms (the host converts), already started; and the device's name."""
    import sounddevice as sd  # type: ignore[import-not-found]

    index = None
    if device:
        matches = [
            i
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0 and device.casefold() in d["name"].casefold()
        ]
        if not matches:
            raise RuntimeError(f"no input device named like {device!r}")
        index = matches[0]
    info = sd.query_devices(index if index is not None else sd.default.device[0], "input")

    def callback(data: Any, frames: int, when: Any, status: Any) -> None:
        push(np.array(data[:, 0], dtype=np.int16))

    stream = sd.InputStream(
        samplerate=RATE, channels=1, dtype="int16", blocksize=int(RATE * BLOCK_S), device=index, callback=callback
    )
    stream.start()
    return stream, str(info["name"])


def encode_m4a(raw: Path, target: Path, rate: int) -> None:
    from ingest.moments.media import executable

    subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", str(raw), "-c:a", "aac", "-b:a", BITRATE, "-ar", str(RATE), "-ac", "1", str(target)],
        check=True, capture_output=True, timeout=900,
    )  # fmt: skip


def start(receiver: Any, vault_root: Path) -> Recorder:
    """The recorder, running: it listens only while switched on and you are at the computer."""
    from ingest.phone.importer import keep_sound
    from ingest.vault import Vault

    vault = Vault(vault_root)

    def present() -> bool:
        return not receiver.paused and not receiver.person_away()

    def keep(path: Path, begun: datetime, device: str) -> None:
        with vault.lock:
            keep_sound(vault, path, device, begun, say=log.info)

    recorder = Recorder(vault_root, present, keep)
    recorder.start()
    return recorder
