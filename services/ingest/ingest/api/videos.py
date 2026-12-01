"""A video dropped on the viewer: kept in the vault's inbox while it is scanned into a world, then
removed. The scan is a job (``api.jobs``), followed at ``GET /jobs/{id}``; what it has seen so far is at
``/jobs/{id}/live`` (``api.live``). Each scan leaves a line in ``vault/logs/scans.jsonl``: its timeline. The video is
copied into its moment first (``videoscan.original``: the moment keeps it as it was recorded), and a second job, the
track (``videoscan.trackjob``), makes it play in the world's 3D; its line in the log is its own."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request

from ..imagined import Preempted
from ..imagined import job as imagined
from ..store import LifeStore
from ..vault import Record, Vault
from ..videoscan.live import Live
from ..videoscan.warm import Depth
from .days import SAFE_ID
from .deps import AUTHORIZED, TheDepths, TheStore, TheVault
from .jobs import Jobs, Step, TheJobs

log = logging.getLogger("daycube.api")
router = APIRouter()
MAX_BYTES = 8 * 1024**3  # the most the phone receiver takes of one file
NAME_MAX = 128  # and of a file's name
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
LIVE = "live"  # the folder in the copy's own that holds the scan's live view (``videoscan.live``)
NO_MOMENT = "No such moment"  # what ``make_track`` says of a moment, or a day, that is not in the vault
SCANS = Path("logs") / "scans.jsonl"  # a line a scan: its timeline (docs/splat.md); ``api.live`` adds the viewer's


def safe_name(name: str) -> str:
    """The file's base name (whichever slash it was written with), with letters, digits and ``._-`` kept, at
    most ``NAME_MAX`` long from its end (so the extension stays), and never empty, hidden, a step up or the
    name of the live view's folder, which is beside it."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    kept = UNSAFE.sub("_", base)[-NAME_MAX:].lstrip(".")
    return "video" if kept in ("", LIVE) else kept


async def save(request: Request, path: Path) -> None:
    """The request's body as the file ``path``, in the pieces the server hands over; 413 past ``MAX_BYTES``."""
    size = 0
    with path.open("wb") as out:
        async for piece in request.stream():
            size += len(piece)
            if size > MAX_BYTES:
                raise HTTPException(413, f"A video can be at most {MAX_BYTES >> 30} GB")
            await asyncio.to_thread(out.write, piece)  # the disk's pace is not the event loop's


def log_line(line: str) -> None:
    """The scan's lines for a terminal, paths and all: kept in the log, never sent to the viewer."""
    log.info("%s", line)


def scan(
    vault: Vault, store: LifeStore, folder: Path, video: Path, step: Step, depth: Depth | None, live: Live
) -> Record:
    """The saved ``video`` as a scan moment, then its day's search records brought up to date as an index
    job does. ``step`` hears the steps; ``folder``, the copy, goes either way: the moment keeps what it
    needs (its capture). ``depth`` is the API's models, ``live`` takes what the scan sees as it goes.
    Returns the ``day`` and ``moment`` and the scan's ``capture``."""
    try:
        from ..videoscan.run import scan_video  # numpy and the 3D code load with the first video, not with the API

        done = scan_video(vault, video, say=log_line, step=step, depth=depth, live=live)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    day = done["day"]
    step("Updating search", 0, 0)
    try:
        store.update(day)
    except Exception:
        log.exception("Indexing %s after a video scan failed", day)  # the world is made; search catches up later
    return {"day": day, "moment": done["moment"], "capture": done["capture"]}


def stamped(jobs: Jobs, job_id: str, depth: Depth | None) -> Callable[[str], None]:
    """What the job's timeline hears of the live view: when its first frame and its first window were published
    (``Live``'s ``published``) and, of the API's own models, the device they run on and the first frame's call."""

    def told(stage: str) -> None:
        jobs.stamp(job_id, "first_live_ms" if stage == "first" else "first_window_ms")
        if stage == "first" and depth is not None:
            jobs.stamp(job_id, "device", depth.status()["device"])
            jobs.stamp(job_id, "model_call_s", None if depth.last_call_s is None else round(depth.last_call_s, 3))

    return told


def track_later(vault: Vault, jobs: Jobs, depth: Depth | None, day: str, moment: str) -> str | None:
    """Queue the track of the world ``moment`` of ``day`` (``videoscan.trackjob``): behind every scan waiting and before any
    painting; the job already queued or running for it, if there is one. Returns the job's id, or None where the scan has no
    video to make one with (``trackjob.wanted``) or the registry holds too many active jobs. A scan is done whatever this
    does; ``POST /moment/{id}/track`` asks for it again, as a track that failed is never made again until it is asked."""
    from ..videoscan import trackjob  # the track's code loads with the first video, as the scan's

    if not trackjob.wanted(vault.day_path(day) / "moments" / moment):
        return None
    try:
        return jobs.admit_track(day, moment, partial(tracked, vault, depth, day, moment))
    except HTTPException:
        log.warning("%s has no track: the registry holds too many active jobs", moment)
        return None


def tracked(vault: Vault, depth: Depth | None, day: str, moment: str, step: Step, stopped: Callable[[], bool],
            preempted: int) -> Record:  # fmt: skip
    """The track job's work (``trackjob.make``) with its line written to ``SCANS`` whichever way it ends, except by
    giving way to a dropped video (``Preempted``: it is queued again, and its line is the run that ends)."""
    from ..videoscan import trackjob

    line: Record = {"at": datetime.now(UTC).isoformat(), "moment": moment, "kind": "track", "status": "failed",
                    "preempted": preempted}  # fmt: skip
    try:
        result = trackjob.make(vault, depth, day, moment, step, stopped, preempted)
        line |= {"status": "complete", "frames": result["count"], "fps": result["fps"], "seconds": result["seconds"],
                 "device": result["device"], "movers_share": result["movers_share"]}  # fmt: skip
        return result
    except Preempted:
        line = {}
        raise
    finally:
        if line:
            try:
                vault.append_lines(vault.root / SCANS, [line])
            except OSError:
                log.exception("Writing %s failed", SCANS)  # the log never stops a track


def paint_later(vault: Vault, jobs: Jobs, depth: Depth | None, day: str, moment: str) -> None:
    """Queue the painting of what the new world never saw (``ingest.imagined``): behind every scan waiting, and only
    where the painter pack is installed and the depth models run on a GPU. The scan is done, whatever this does."""
    if not imagined.wanted(depth, vault.day_path(day) / "moments" / moment):
        return
    try:
        jobs.admit_imagine(day, moment, partial(imagined.imagine, vault, depth, day, moment))
    except HTTPException:
        log.warning("%s is not painted: the registry holds too many active jobs", moment)


def timed(vault: Vault, store: LifeStore, jobs: Jobs, depth: Depth | None, job_id: str, folder: Path, video: Path,
          step: Step) -> Record:  # fmt: skip
    """``scan``, with its timeline (``Jobs.stamp``) kept and its line written to ``SCANS`` whichever way it ends."""
    capture: Record = {}
    try:
        live = Live(folder / LIVE, stamped(jobs, job_id, depth), say=log_line)
        done = scan(vault, store, folder, video, step, depth, live)
        capture = done["capture"]
        jobs.stamp(job_id, "complete_ms")
        track_later(vault, jobs, depth, done["day"], done["moment"])  # before the painting: it needs the models
        paint_later(vault, jobs, depth, done["day"], done["moment"])
        return {"day": done["day"], "moment": done["moment"]}
    finally:
        timeline = jobs.close_timeline(job_id)
        line = {"at": datetime.now(UTC).isoformat(), "name": video.name, "video_s": capture.get("duration_s"),
                "keyframes": capture.get("keyframes"), "movers_share": capture.get("movers_share"),
                "people_share": capture.get("people_share"), "timeline": timeline, "device": timeline.get("device"),
                "status": "complete" if "complete_ms" in timeline else "failed"}  # fmt: skip
        try:
            vault.append_lines(vault.root / SCANS, [line])
        except OSError:
            log.exception("Writing %s failed", SCANS)  # the log never stops a scan


@router.post("/videos", dependencies=AUTHORIZED, status_code=202)
async def drop_video(
    request: Request,
    vault: TheVault,
    store: TheStore,
    jobs: TheJobs,
    depths: TheDepths,
    name: str = "",
    modified: Annotated[int | None, Query(ge=0)] = None,
) -> Record:
    """The body is the video's bytes. ``name`` is the file's name, of which only a safe base name is kept;
    ``modified`` is its last-modified time in milliseconds since the epoch (the browser's ``lastModified``),
    given to the saved copy: the day of a scan whose container has no creation time.

    The upload is kept whether or not the "3D from video" pack is there. In the desktop app, where a person can install it
    (``api.packs``), a video that arrives without it is queued as ``waiting`` for it and scanned once it is there; elsewhere
    its scan fails and says how to install the environment, as it always did."""
    started = time.monotonic()  # the job's timeline counts from the POST's arrival
    folder = vault.root / "inbox" / "videos" / uuid4().hex  # one folder an upload: the name cannot collide
    video = folder / safe_name(name)
    try:
        folder.mkdir(parents=True)
        await save(request, video)
        if modified is not None:
            seconds = modified / 1000
            with contextlib.suppress(OverflowError, OSError):  # a time the platform cannot hold: the upload's own
                os.utime(video, (seconds, seconds))
        wait = request.app.state.waits["poses"] if os.environ.get("DAYCUBE_DESKTOP") == "1" else None
        job_id = jobs.admit_video(
            # the models are the API's when the scan begins: a pack installed since the drop has made them (``DepthHolder``)
            lambda job_id, step: timed(vault, store, jobs, depths.ensure(), job_id, folder, video, step),
            folder,
            started,
            wait,
        )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # a refused or broken upload leaves nothing behind
        raise
    return {"job_id": job_id}


@router.post("/moment/{moment_id}/track", dependencies=AUTHORIZED, status_code=202)
def make_track(
    moment_id: str, vault: TheVault, jobs: TheJobs, depths: TheDepths, date: Annotated[str, Query()]
) -> Record:
    """Queue the track of a scan whose track is not made (``track_later``), as when it was scanned: the job already queued
    or running for it, if there is one, so that two askers follow one job. The moment is found as ``GET /moment/{id}``
    does, by its ``date``. This is the only way back from a track that failed (the depth models stopped, say): it is not
    queued again by a start or by a failure, which would spend the card at each start where the models cannot run. 404
    for no such moment, 409 for a scan with no video kept to make it from, and for one whose track is made. Answers the
    ``job_id``, which ``GET /jobs/{id}`` follows."""
    from ..videoscan import trackjob

    if not SAFE_ID.fullmatch(moment_id):
        raise ValueError("Invalid moment id")
    try:
        folder = vault.day_path(date) / "moments" / moment_id
    except FileNotFoundError:
        raise HTTPException(404, NO_MOMENT) from None
    if not (folder / "scene.json").is_file():
        raise HTTPException(404, NO_MOMENT)
    if not trackjob.wanted(folder):
        raise HTTPException(409, "This scan has no video to play with")
    if trackjob.has_track(folder):
        raise HTTPException(409, "The track is already made")
    job_id = track_later(vault, jobs, depths.ensure(), date, moment_id)
    if job_id is None:
        raise HTTPException(429, "Too many active jobs")
    return {"job_id": job_id}
