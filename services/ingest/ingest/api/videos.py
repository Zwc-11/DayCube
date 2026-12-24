"""A video dropped on the viewer: kept in the vault's inbox while it is scanned into a world, then
removed. The scan is a job (``api.jobs``), followed at ``GET /jobs/{id}``; what it has seen so far is at
``/jobs/{id}/live`` (``api.live``). Each scan leaves a line in ``vault/logs/scans.jsonl``: its timeline. The video is
copied into its moment first (``videoscan.original``: the moment keeps it as it was recorded), and a second job, the
track (``videoscan.trackjob``), makes it play in the world's 3D; its line in the log is its own. Where the painter pack is
installed and the depth models run on a GPU, a painting (``ingest.imagined``) imagines what the video never saw; where the trainer
is installed too, a training makes the world a photographic splat (``splat.run.train_video``) after the painting, from the
keyframes and the track's frames; its line is its own too (``kind: "splat"``). At the API's start, a splat trained before its
movers were masked, or without the track its moment has now, is trained again, once, behind every other job (``retrain_later``)."""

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
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request

from .. import holds
from ..imagined import Preempted
from ..imagined import job as imagined
from ..store import LifeStore
from ..vault import Record, Vault, read_json
from ..videoscan.live import Live
from ..videoscan.warm import Depth
from .days import SAFE_ID
from .deps import AUTHORIZED, TheDepths, TheStore, TheVault
from .jobs import Imagine, Jobs, Step, TheJobs

log = logging.getLogger("daycube.api")
router = APIRouter()
MAX_BYTES = 8 * 1024**3  # the most the phone receiver takes of one file
NAME_MAX = 128  # and of a file's name
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
LIVE = "live"  # the folder in the copy's own that holds the scan's live view (``videoscan.live``)
NO_MOMENT = "No such moment"  # what ``find_moment`` says of a moment, or a day, that is not in the vault
# Why a scan is not trained (``splat_blocked``): said in the log when the scan is done, and answered by ``POST /moment/{id}/splat``.
NO_WORLD = "This scan has no video world to train"
TRAINED = "The photographic 3D is already trained"
NO_GPU = "There is no GPU to train it on: the depth models do not run on one, and training on a processor is not useful"
NO_TRAINER = "The trainer is not installed on this PC: the 3D from video pack installs it"
SCANS = Path("logs") / "scans.jsonl"  # a line a scan: its timeline (docs/splat.md); ``api.live`` adds the viewer's
# How long the start's training again (``retrain_later``) waits for the depth models to load, and how often it looks: the load takes
# about 30 s (``videoscan.trackjob.READY_S`` waits as long for the same models).
READY_S = 300.0
READY_POLL_S = 1.0
REPLAYING = "Making its photographs ready"  # the track job's last step, "<REPLAYING> k of N": the frames done of all (``splat.replay``)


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
    with contextlib.suppress(holds.Deleted):  # the moment it was there: the jobs that follow find it gone too
        add_backdrop(vault, day, done["moment"])
    step("Updating search", 0, 0)
    try:
        store.update(day)
    except Exception:
        log.exception("Indexing %s after a video scan failed", day)  # the world is made; search catches up later
    return {"day": day, "moment": done["moment"], "capture": done["capture"]}


def add_backdrop(vault: Vault, day: str, moment: str) -> Record | None:
    """The soft sky and ground behind the scan ``moment`` of ``day`` (``splat.backdrop``), made now, in seconds, or the one it has;
    None where it has none. A scan never fails because of it."""
    from ..splat import backdrop  # numpy loads with the first video, not with the API

    return backdrop.make(vault, vault.day_path(day) / "moments" / moment, log_line)


def add_replay(vault: Vault, day: str, moment: str, **more: Any) -> Record | None:
    """What draws the photographs of ``moment``'s track from beside the phone's path (``splat.replay.make``, given ``more``), made now, or the one
    it has; None where it has no track for one or it could not be made. A track never fails because of it."""
    from ..splat import replay

    return replay.make(vault, vault.day_path(day) / "moments" / moment, log_line, **more)


def in_moment(vault: Vault, day: str, moment: str, work: Imagine) -> Imagine:
    """``work`` (a track, a training, a painting) as one that writes in the folder of ``moment`` (``holds.working``): a deletion of the recording ends it, the
    job then failing with ``holds.DELETED``, and it does not begin in one that is gone."""

    def run(step: Step, stopped: Callable[[], bool], preempted: int) -> Record:
        with holds.working(vault.day_path(day, must_exist=False) / "moments" / moment) as unwanted:
            try:
                return work(step, lambda: unwanted() or stopped(), preempted)
            except Exception:
                if unwanted():
                    raise holds.Deleted from None
                raise

    return run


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
        return jobs.admit_track(day, moment, in_moment(vault, day, moment, partial(tracked, vault, depth, day, moment)))
    except HTTPException:
        log.warning("%s has no track: the registry holds too many active jobs", moment)
        return None


def tracked(vault: Vault, depth: Depth | None, day: str, moment: str, step: Step, stopped: Callable[[], bool],
            preempted: int) -> Record:  # fmt: skip
    """The track job's work (``trackjob.make``, then its replay, ``add_replay``: a track whose replay gave way to a video is made, and goes on with the replay) with its line written to ``SCANS`` whichever way it ends, except by
    giving way to a dropped video (``Preempted``: it is queued again, and its line is the run that ends)."""
    from ..videoscan import track, trackjob

    folder = vault.day_path(day) / "moments" / moment
    line: Record = {"at": datetime.now(UTC).isoformat(), "moment": moment, "kind": "track", "status": "failed",
                    "preempted": preempted}  # fmt: skip
    try:
        if preempted and trackjob.has_track(folder):
            result = {"day": day, "moment": moment} | read_json(folder / "scene.json")["track"]
        else:
            result = trackjob.make(vault, depth, day, moment, step, stopped, preempted)
        try:
            add_replay(vault, day, moment, step=partial(step, REPLAYING), stopped=stopped)
        except track.Stopped:
            raise Preempted from None
        line |= {"status": "complete", "frames": result["count"], "fps": result["fps"], "seconds": result["seconds"],
                 "device": result["device"], "movers_share": result["movers_share"]}  # fmt: skip
        line |= {k: result[k] for k in ("objects", "people") if k in result}  # the things in it, where they were made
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


def gpu_of(depth: Depth | None) -> str | None:
    """The card the API's depth models run on (``Depth.status``), or None for a processor, or models that are not loaded."""
    device = depth.status()["device"] if depth is not None else None
    return None if device in (None, "cpu") else str(device)


def splat_blocked(vault: Vault, depth: Depth | None, day: str, moment: str, *, again: bool = False) -> str | None:
    """Why the scan ``moment`` of ``day`` is not trained now, in words for a person; None where it can be: its world is a depth
    model's with its preview made, it is not trained yet (or, with ``again``, its trained splat is one the API trains again:
    ``splat.run.train_again``), the depth models run on a GPU (training on a processor is not useful) and the trainer is installed
    (``splat.brush.allowed``: a scan never downloads it)."""
    from ..splat import brush, run  # the training's code loads with the first video, not with the API's start

    folder = vault.day_path(day) / "moments" / moment
    if not run.wanted(folder):
        return NO_WORLD
    if run.has_trained(folder) and not (again and run.train_again(folder)):
        return TRAINED
    if gpu_of(depth) is None:
        return NO_GPU
    return None if brush.allowed() else NO_TRAINER


def splat_later(
    vault: Vault, jobs: Jobs, depth: Depth | None, day: str, moment: str, *, again: bool = False
) -> str | None:
    """Queue the training of the world ``moment`` of ``day`` as a photographic splat (``splat.run.train_video``): behind every
    scan, track and painting waiting (with ``again``, a splat trained again, ``retrain_later``: behind every job), so that it
    trains on the moment's track where that was made and on the keyframes alone where it failed (and on its painted views where
    ``splat.run.TRAIN_ON_IMAGINED`` says so);
    the job already queued or running for it, if there is one. Returns the job's id, or None, with one line in the log saying why
    (``splat_blocked``, or a registry with too many active jobs). A scan is done whatever this does; ``POST /moment/{id}/splat``
    asks for it again, as a training that failed is never queued again until it is asked."""
    why = splat_blocked(vault, depth, day, moment, again=again)
    if why is not None:
        log.info("%s is not trained: %s", moment, why)
        return None
    try:
        work = partial(trained, vault, gpu_of(depth), day, moment)
        return jobs.admit_splat(day, moment, in_moment(vault, day, moment, work), again=again)
    except HTTPException:
        log.warning("%s is not trained: the registry holds too many active jobs", moment)
        return None


def retrain_later(vault: Vault, jobs: Jobs, depth: Depth | None, *, ready_s: float = READY_S) -> list[str]:
    """At the API's start (``create_app``'s lifespan, in a thread of its own): queue the training again of every depth model's scan
    whose trained splat holds the people its capture has movers for, or was trained without the track its moment now has
    (``splat.run.train_again``: trained before the masks, or before the track's frames were trained on), so that the place is
    trained without its people and from more of the video; the old splat stays until the new one is written (``splat.run``). Each is the
    same job as a first training (``splat_later``, ``again``: it waits behind every job and gives way to a dropped video), queued
    once: one that fails is ``failed``, not trained, and is not queued again at the next start. ``depth`` is the API's models: they are waited for
    while they load, up to ``ready_s`` or until the API stops (``jobs.halt``); none (an API that keeps no models), or models that do
    not run on a GPU, queue nothing (``splat_blocked`` says why in the log). Returns the jobs' ids."""
    from ..jobs.stages import scan_inputs
    from ..splat import run

    if depth is None:
        return []
    due = [
        i for i, _ in scan_inputs(vault.root) if run.train_again(vault.day_path(i["date"]) / "moments" / i["moment"])
    ]
    if not due:
        return []
    deadline = time.monotonic() + ready_s
    while depth.status()["state"] == "loading":
        if jobs.halt.wait(READY_POLL_S) or time.monotonic() > deadline:
            log.info("%d scans are not trained again: the depth models did not load in time", len(due))
            return []
    log.info("%d scans were trained with their people or without their track: they are trained again", len(due))
    queued = [splat_later(vault, jobs, depth, i["date"], i["moment"], again=True) for i in due]
    return [job for job in queued if job is not None]


def trained(vault: Vault, device: str | None, day: str, moment: str, step: Step, stopped: Callable[[], bool],
            preempted: int) -> Record:  # fmt: skip
    """The training job's work (``splat.run.train_video``) with its line written to ``SCANS`` whichever way it ends, except by
    giving way to a dropped video (``Preempted``: it is queued again, and its line is the run that ends). ``device`` is the card
    the depth models ran on when it was queued: Brush uses the card the PC has, and that one is it."""
    from ..splat import run

    line: Record = {"at": datetime.now(UTC).isoformat(), "moment": moment, "kind": "splat", "status": "failed",
                    "preempted": preempted, "device": device}  # fmt: skip
    try:
        result = run.train_video(vault, day, moment, step=step, stopped=stopped, say=log_line)
        line |= {"status": "complete"} | {k: result[k] for k in ("psnr_db", "seconds", "splats", "steps")}
        return result | {"device": device}
    except Preempted:
        line = {}
        raise
    finally:
        if line:
            try:
                vault.append_lines(vault.root / SCANS, [line])
            except OSError:
                log.exception("Writing %s failed", SCANS)  # the log never stops a training


def paint_later(vault: Vault, jobs: Jobs, depth: Depth | None, day: str, moment: str) -> None:
    """Queue the painting of what the new world never saw (``ingest.imagined``): behind every scan and track waiting and before
    the training, and only where the painter pack is installed and the depth models run on a GPU. The scan is done, whatever
    this does."""
    if not imagined.wanted(depth, vault.day_path(day) / "moments" / moment):
        return
    try:
        jobs.admit_imagine(
            day, moment, in_moment(vault, day, moment, partial(imagined.imagine, vault, depth, day, moment))
        )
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
        paint_later(vault, jobs, depth, done["day"], done["moment"])  # before the training: it trains on it
        splat_later(vault, jobs, depth, done["day"], done["moment"])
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


def find_moment(vault: Vault, date: str, moment_id: str) -> Path:
    """The folder of the moment ``moment_id`` of ``date``, found as ``GET /moment/{id}`` does. ValueError (400) for an id that
    is not a name in the day's folder, 404 for no such moment or day."""
    if not SAFE_ID.fullmatch(moment_id):
        raise ValueError("Invalid moment id")
    try:
        folder = vault.day_path(date) / "moments" / moment_id
    except FileNotFoundError:
        raise HTTPException(404, NO_MOMENT) from None
    if not (folder / "scene.json").is_file():
        raise HTTPException(404, NO_MOMENT)
    return folder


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

    folder = find_moment(vault, date, moment_id)
    if not trackjob.wanted(folder):
        raise HTTPException(409, "This scan has no video to play with")
    if trackjob.has_track(folder):
        raise HTTPException(409, "The track is already made")
    job_id = track_later(vault, jobs, depths.ensure(), date, moment_id)
    if job_id is None:
        raise HTTPException(429, "Too many active jobs")
    return {"job_id": job_id}


@router.post("/moment/{moment_id}/backdrop", dependencies=AUTHORIZED)
def make_backdrop(moment_id: str, vault: TheVault, date: Annotated[str, Query()]) -> Record:
    """The backdrop of a video's scan from before scans were given one, made while the viewer waits (seconds, no model): answers
    ``{"backdrop": ...}``, the entry that ``scene.json`` has from then on, null where the video saw neither sky nor ground (or it
    could not be made). 404 for no such moment, 409 for a scan that is not a video's world."""
    from ..splat import run

    if not run.wanted(find_moment(vault, date, moment_id)):
        raise HTTPException(409, "This scan is not a video's world")
    try:
        return {"backdrop": add_backdrop(vault, date, moment_id)}
    except holds.Deleted:
        raise HTTPException(404, NO_MOMENT) from None


@router.post("/moment/{moment_id}/replay", dependencies=AUTHORIZED)
def make_replay(moment_id: str, vault: TheVault, jobs: TheJobs, date: Annotated[str, Query()]) -> Record:
    """The replay of a track that has none yet, made while the viewer waits (no model; about an eighth of a second a frame): answers ``{"replay": ...}``, the entry that ``scene.json`` has
    from then on, null where it could not be made. 404 for no such moment, 409 for one without a track that is replayed (``splat.replay.wanted``) and where a dropped
    video goes first: the viewer asks again when the scan is next opened."""
    from ..splat import replay
    from ..videoscan import track

    if not replay.wanted(find_moment(vault, date, moment_id)):
        raise HTTPException(409, "This moment has no track that is replayed")
    try:
        made = add_replay(vault, date, moment_id, stopped=jobs.dropped)
    except holds.Deleted:
        raise HTTPException(404, NO_MOMENT) from None
    except track.Stopped:
        raise HTTPException(409, "A dropped video goes first") from None
    return {"replay": made if made and not made.get("failed") else None}


@router.post("/moment/{moment_id}/splat", dependencies=AUTHORIZED, status_code=202)
def make_splat(
    moment_id: str, vault: TheVault, jobs: TheJobs, depths: TheDepths, date: Annotated[str, Query()]
) -> Record:
    """Queue the training of a scan's photographic splat again (``splat_later``), as the track's ``POST /moment/{id}/track`` does:
    the job already queued or running for it, if there is one, so that two askers follow one job. The moment is found as
    ``GET /moment/{id}`` does, by its ``date``. A training that failed, or was not queued (no trainer then), is not queued
    again by a start or by a failure: it would spend the card at each start where Brush cannot run. 404 for no such moment, 409
    with the reason (``splat_blocked``) for a scan that is not a video's world, one that is trained, a PC with no GPU for the depth
    models and one without the trainer. Answers the ``job_id``, which ``GET /jobs/{id}`` follows."""
    find_moment(vault, date, moment_id)
    depth = depths.ensure()
    why = splat_blocked(vault, depth, date, moment_id)
    if why is not None:
        raise HTTPException(409, why)
    job_id = splat_later(vault, jobs, depth, date, moment_id)
    if job_id is None:
        raise HTTPException(429, "Too many active jobs")
    return {"job_id": job_id}
