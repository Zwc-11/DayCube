"""A video dropped on the viewer: kept in the vault's inbox while it is scanned into a world, then
removed. The scan is a job (``api.jobs``), followed at ``GET /jobs/{id}``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request

from ..store import LifeStore
from ..vault import Record, Vault
from .deps import AUTHORIZED, TheStore, TheVault
from .jobs import Step, TheJobs

log = logging.getLogger("daycube.api")
router = APIRouter()
MAX_BYTES = 8 * 1024**3  # the most the phone receiver takes of one file
NAME_MAX = 128  # and of a file's name
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    """The file's base name (whichever slash it was written with), with letters, digits and ``._-`` kept, at
    most ``NAME_MAX`` long from its end (so the extension stays), and never empty, hidden or a step up."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    return UNSAFE.sub("_", base)[-NAME_MAX:].lstrip(".") or "video"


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


def scan(vault: Vault, store: LifeStore, folder: Path, video: Path, step: Step) -> Record:
    """The saved ``video`` as a scan moment, then its day's search records brought up to date as an index
    job does. ``step`` hears the steps; ``folder``, the copy, goes either way: the moment keeps what it
    needs (its capture)."""
    try:
        from ..videoscan.run import scan_video  # numpy and the 3D code load with the first video, not with the API

        done = scan_video(vault, video, say=log_line, step=step)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    day = done["day"]
    step("Updating search", 0, 0)
    try:
        store.update(day)
    except Exception:
        log.exception("Indexing %s after a video scan failed", day)  # the world is made; search catches up later
    return {"day": day, "moment": done["moment"]}


@router.post("/videos", dependencies=AUTHORIZED, status_code=202)
async def drop_video(
    request: Request,
    vault: TheVault,
    store: TheStore,
    jobs: TheJobs,
    name: str = "",
    modified: Annotated[int | None, Query(ge=0)] = None,
) -> Record:
    """The body is the video's bytes. ``name`` is the file's name, of which only a safe base name is kept;
    ``modified`` is its last-modified time in milliseconds since the epoch (the browser's ``lastModified``),
    given to the saved copy: the day of a scan whose container has no creation time."""
    folder = vault.root / "inbox" / "videos" / uuid4().hex  # one folder an upload: the name cannot collide
    video = folder / safe_name(name)
    try:
        folder.mkdir(parents=True)
        await save(request, video)
        if modified is not None:
            seconds = modified / 1000
            with contextlib.suppress(OverflowError, OSError):  # a time the platform cannot hold: the upload's own
                os.utime(video, (seconds, seconds))
        job_id = jobs.admit_video(lambda step: scan(vault, store, folder, video, step))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # a refused or broken upload leaves nothing behind
        raise
    return {"job_id": job_id}
