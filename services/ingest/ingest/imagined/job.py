"""Painting in the background: a finished scan's unseen part, as a job (``api.jobs``) that runs after any scan waiting.

``wanted`` says whether a scan is painted at all; ``imagine`` is the work, step by step:

1. ``request.make``: the view to paint, on the processor; the depth models stay loaded, so a drop is served at once.
2. The card is handed over. The painter needs about 9.4 GB and the depth models about 3 GB of a 12 GB card, so the
   models are closed (``Depth.close``) before the painter starts and started again (``Depth.start``) when it ends,
   whichever way it ends.
3. ``services/painter/paint.py`` runs as a child in its own environment; ``progress.txt`` gives ``step k/N``.
4. ``lift.write``: the painted pixels become points in the moment.

A dropped video wins (``stopped``): the painter's process is ended, the models are started, and ``Preempted`` goes
back to the job, which is queued again behind the scan and starts from the beginning: a painting is not resumed.
Every painting leaves a line in ``vault/logs/imagined.jsonl``.
"""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ..config import PROJECT_ROOT, environment_python
from ..vault import Record, Vault, read_json
from ..videoscan.warm import Depth
from . import Preempted

log = logging.getLogger("daycube.imagined")
MODEL_ID = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"  # Apache-2.0, 19.04 GB: the desktop pack downloads it (``packs.rs``)
PAINT = PROJECT_ROOT / "services" / "painter" / "paint.py"
LOG = Path("logs") / "imagined.jsonl"  # a line a painting: how it ended, and what the hand-over of the card cost
IMAGINING, IMAGINED = "Imagining what the video did not see", "Imagined what the video did not see"
STEP = f"{IMAGINING}, step"  # the job's message is "<STEP> k of N" (``Jobs.tell``)
FAILED = "The painter stopped; its own messages are in the API's log"
POLL_S = 1.0  # how often the painter's progress is read and a dropped video looked for
EXIT_S = 10  # a painter asked to end that is still there after this long is killed
RESTART_S = 300  # the depth models take about 30 s to load; one that is not ready after this is left to its scan
STEP_LINE = re.compile(r"step (\d+)/(\d+)")  # ``paint.py``'s ``progress.txt``
Step = Callable[[str, int, int], None]  # ``step(name, done, total)``, as ``api.jobs``


def painter_python() -> Path | None:
    """The painter pack's interpreter: ``DAYCUBE_PAINTER_PYTHON`` (the desktop app's), else the checkout's
    ``services/painter/.venv``; None where the pack is not installed."""
    return environment_python("painter", windowless=False)


def wanted(depth: Depth | None, moment: Path) -> bool:
    """Whether a finished scan is painted: the painter pack is installed, the depth worker's models run on a GPU (on a
    processor a painting would take days) and the moment has what the request is made from."""
    device = depth.status()["device"] if depth is not None else None
    made = (moment / "mesh" / "scene.glb", moment / "mesh" / "frames" / "index.json", moment / "splat" / "cameras.json")
    return painter_python() is not None and device not in (None, "cpu") and all(file.is_file() for file in made)


def progress(folder: Path) -> tuple[int, int] | None:
    """The painter's last ``step k/N``, or None before its first."""
    try:
        lines = (folder / "progress.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    steps = [m for line in reversed(lines) if (m := STEP_LINE.fullmatch(line.strip()))]
    return (int(steps[0][1]), int(steps[0][2])) if steps else None


def end(child: subprocess.Popen[bytes]) -> None:
    """End the painter and wait for it: the card is free when this returns."""
    child.terminate()
    try:
        child.wait(timeout=EXIT_S)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def last_line(path: Path) -> str:
    """The last line of ``path``: the painter's error, at the end of its traceback."""
    try:
        return path.read_text(encoding="utf-8").strip().splitlines()[-1]
    except (OSError, IndexError):
        return "no error.txt; see paint.log"


def paint(python: Path, folder: Path, step: Step, stopped: Callable[[], bool]) -> Record:
    """Run ``paint.py`` on the request ``folder`` and wait for it, telling its steps; its ``run.json``. Raises
    ``Preempted`` (the painter ended) when ``stopped`` says so, RuntimeError when the painter fails."""
    with (folder / "paint.log").open("wb") as output:
        child = subprocess.Popen(
            [str(python), str(PAINT), str(folder), MODEL_ID],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
        told = None
        try:
            while child.poll() is None:
                if stopped():
                    raise Preempted
                if (now := progress(folder)) != told and now is not None:
                    told = now
                    step(STEP, *now)
                time.sleep(POLL_S)
        finally:
            if child.poll() is None:
                end(child)
    if child.returncode != 0:
        log.warning("The painter failed (exit %s): %s", child.returncode, last_line(folder / "error.txt"))
        raise RuntimeError(FAILED)
    return read_json(folder / "run.json")


def restart(depth: Depth) -> dict[str, float | None]:
    """Start the depth models again and wait for them, so that what the hand-over cost the next drop is on record: the
    models' ``load_s`` and ``warm_s``. Nothing, if they cannot be started or are not ready in ``RESTART_S``."""
    with contextlib.suppress(RuntimeError, OSError):  # the next scan tries again and says why it cannot
        depth.start()
    deadline = time.monotonic() + RESTART_S
    while (status := depth.status())["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(POLL_S)
    return {"load_s": status["load_s"], "warm_s": status["warm_s"]}


def imagine(
    vault: Vault, depth: Depth, date: str, moment: str, step: Step, stopped: Callable[[], bool], preempted: int
) -> Record:
    """Paint the unseen part of the scan ``moment`` of ``date`` and write it into the moment (``lift.write``): the
    job's work. ``preempted`` is how many times this painting was stopped for a video before. Raises ``Preempted``
    when ``stopped`` says so, RuntimeError (worded for a person) when the painting cannot be made."""
    from . import lift, request  # numpy and Open3D load with the first painting, not with the API

    python, path = painter_python(), vault.day_path(date) / "moments" / moment
    if python is None:
        raise RuntimeError('Install the "Imagined views" pack first: the tray icon › Doctor and GPU packs…')
    folder = vault.root / "derived" / "imagined" / date / moment
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    line: Record = {"at": datetime.now(UTC).isoformat(), "moment": moment, "status": "failed", "preempted": preempted}
    step(IMAGINING, 0, 0)
    try:
        asked = request.make(path, folder, stopped=stopped)
        line["request"] = {k: asked[k] for k in ("real_share", "seconds")}
        closing = time.monotonic()
        depth.close()
        line["depth_close_s"] = round(time.monotonic() - closing, 2)
        try:
            run = paint(python, folder, step, stopped)
            line["run"] = {k: v for k, v in run.items() if k != "prompt"}
        finally:
            line["depth_restart"] = restart(depth)
        info = lift.write(
            vault, path, folder, voxel_m=read_json(path / "scene.json")["mesh"]["voxel_m"], preempted=preempted
        )
        line |= {"status": "complete", "points": info["points"]}
        shutil.rmtree(folder, ignore_errors=True)
        step(IMAGINED, 0, 0)
        return {"day": date, "moment": moment, "points": info["points"], "painted_share": info["painted_share"]}
    except Preempted:
        line["status"] = "preempted"
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        if folder.is_dir():  # what a failure leaves is the painter's logs, not the clip's arrays
            for big in folder.glob("*.npy"):
                big.unlink()
        with contextlib.suppress(OSError):
            vault.append_lines(vault.root / LOG, [line])
