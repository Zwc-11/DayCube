"""Painting in the background: a finished scan's unseen part, as a job (``api.jobs``) that runs after any scan waiting.

``wanted`` says whether a scan is painted by itself, which it is not (``BY_ITSELF``); ``imagine`` is the work, step by step:

1. ``request.make``: the view to paint, on the processor; the depth models stay loaded, so a drop is served at once.
2. The card is handed over. The painter needs about 8.2 GB (derived; 9.35 GB measured with the old settings) and the
   depth models about 3 GB of a 12 GB card, so the models are closed (``Depth.close``) before the painter starts and
   started again (``Depth.start``) when it ends, whichever way it ends.
3. ``services/painter/paint.py`` runs as a child in its own environment; ``progress.txt`` gives ``step k/N``. A painter
   whose ``progress.txt`` does not change for ``STALL_S`` is ended as for a drop, and the painting fails (``STALLED``).
4. ``lift.write``: the painted pixels become points in the moment (those that met no mesh placed by the depth models, started
   again), and the painted frames are kept as views for the training, which runs after this job (``api.jobs.RANK``).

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
# A painter whose ``progress.txt`` has not changed for this long is stuck: it is ended as for a drop and the painting fails, since
# it would hold the card and every job behind it, its moment's training too. ``paint.py`` writes the file as each phase starts and
# after each step. The longest phases measured on the RTX 5070 (request 67, docs/imagined-server.md) are silent ones: reading the
# prompt 92.4 s, loading the painter 72.4 s, decoding 66.2 s (a step with the old settings took 29.1 s). About six and a half
# times the longest leaves room for a slower card or disk, an interpreter that imports torch first and a decode tried again in
# tiles after running out of memory; a painter that hangs costs ten minutes.
STALL_S = 600.0
STALLED = (
    f"The painter made no progress for {STALL_S / 60:.0f} minutes and was stopped; the world is trained without what it would "
    "have painted"
)
STEP_LINE = re.compile(r"step (\d+)/(\d+)")  # ``paint.py``'s ``progress.txt``
Step = Callable[[str, int, int], None]  # ``step(name, done, total)``, as ``api.jobs``


# A scan is not painted by itself. On the simulated walk no painting beat filling the holes without a model (``fill``): the video's
# sky colour over its nearest ground colour scored PSNR 14.21 dB and LPIPS 0.657 on what no frame saw, the default painter 9.58 dB
# and 0.674, the old 30-step one 10.69 dB and 0.682 (request 82; docs/imagined-server.md, "Repair"). True again when a
# setting of ``request.Repair`` beats that fill on both (``eval/imagined/score.py``). ``imagine`` paints whatever this says.
BY_ITSELF = False


def painter_python() -> Path | None:
    """The painter pack's interpreter: ``DAYCUBE_PAINTER_PYTHON`` (the desktop app's), else the checkout's
    ``services/painter/.venv``; None where the pack is not installed."""
    return environment_python("painter", windowless=False)


def wanted(depth: Depth | None, moment: Path) -> bool:
    """Whether a finished scan is painted by itself: ``BY_ITSELF`` says so, the painter pack is installed, the depth worker's models
    run on a GPU (on a processor a painting would take days) and the moment has what the request is made from."""
    if not BY_ITSELF:
        return False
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


def heartbeat(folder: Path) -> tuple[int, int] | None:
    """When ``progress.txt`` was last written, and its size: the painter is alive while this changes. None before it exists."""
    try:
        stat = (folder / "progress.txt").stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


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
    ``Preempted`` (the painter ended) when ``stopped`` says so, RuntimeError when the painter fails, and ``STALLED`` (the
    painter ended) when its ``progress.txt`` has not changed for ``STALL_S``."""
    with (folder / "paint.log").open("wb") as output:
        child = subprocess.Popen(
            [str(python), str(PAINT), str(folder), MODEL_ID],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
        told, beat, quiet = None, None, time.monotonic()
        try:
            while child.poll() is None:
                if stopped():
                    raise Preempted
                if (pulse := heartbeat(folder)) != beat:
                    beat, quiet = pulse, time.monotonic()
                elif time.monotonic() - quiet > STALL_S:
                    log.warning("The painter wrote no progress for %.0f s: it is ended", STALL_S)
                    raise RuntimeError(STALLED)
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
    when ``stopped`` says so before the painter has finished (after it, a drop only ends the depth models' lift early),
    RuntimeError (worded for a person) when the painting cannot be made. Returns the ``day``, the ``moment``, its ``points``,
    ``painted_share`` and ``views``, the painter's ``sampler``, ``steps`` and ``peak_gb`` (its ``run.json``), and ``seconds``,
    the job's own, from the request to the points."""
    from . import lift, request  # numpy and Open3D load with the first painting, not with the API

    python, path = painter_python(), vault.day_path(date) / "moments" / moment
    if python is None:
        raise RuntimeError('Install the "Imagined views" pack first: the tray icon › Doctor and GPU packs…')
    began, folder = time.monotonic(), vault.root / "derived" / "imagined" / date / moment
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
        info = lift.write(vault, path, folder, voxel_m=read_json(path / "scene.json")["mesh"]["voxel_m"],
                          preempted=preempted, depth=depth, stopped=stopped)  # fmt: skip
        line |= {"status": "complete", "points": info["points"], "views": info["views"], "lifted": info["lifted"]}
        shutil.rmtree(folder, ignore_errors=True)
        step(IMAGINED, 0, 0)
        return {"day": date, "moment": moment, "points": info["points"], "painted_share": info["painted_share"],
                "views": info["views"], "sampler": run.get("sampler"), "steps": run.get("steps"), "peak_gb": run.get("peak_gb"),
                "seconds": round(time.monotonic() - began, 1)}  # fmt: skip
    except Preempted:
        line["status"] = "preempted"
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except RuntimeError as error:  # worded for a person: the log says the same
        line["error"] = str(error)
        raise
    finally:
        if folder.is_dir():  # what a failure leaves is the painter's logs, not the clip's arrays
            for big in folder.glob("*.npy"):
                big.unlink()
        with contextlib.suppress(OSError):
            vault.append_lines(vault.root / LOG, [line])
