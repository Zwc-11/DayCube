"""Jobs: bring a day's search records up to date, or scan a dropped video (``api.videos``), in the
background; and follow one."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import Field

from ..store import LifeStore
from ..vault import Record
from .deps import AUTHORIZED, RequestModel, TheStore, TheVault, state
from .search import sse

log = logging.getLogger("daycube.api")
router = APIRouter()
MAX_JOBS = 100
ACTIVE, FINISHED = {"queued", "running"}, {"complete", "failed"}
Step = Callable[[str, int, int], None]  # ``step(name, done, total)``: which step a scan is at; 0 total, no count
Scan = Callable[[str, Step], Record]  # ``scan(job_id, step)``: the work, telling its steps


@dataclass
class Upload:
    """What the API keeps of a dropped video beside its job: where its copy is (the scan's live view is a folder
    in it) and its timeline: milliseconds since the POST arrived, by name (docs/splat.md)."""

    folder: Path
    started: float  # ``time.monotonic()`` when the POST arrived
    marks: dict[str, float | str | None] = field(default_factory=dict)
    closed: bool = False  # True once the scan's line is in ``logs/scans.jsonl``: a mark after it is a line of its own


class IngestRequest(RequestModel):
    steps: list[str] = Field(default_factory=lambda: ["index"], min_length=1)


class Jobs:
    """This process's jobs; they are gone on restart."""

    def __init__(self) -> None:
        self.jobs: dict[str, Record] = {}
        self.uploads: dict[str, Upload] = {}  # the video jobs' (``api.videos``), kept as long as their jobs
        self.lock = threading.Lock()
        self.scans: queue.SimpleQueue[tuple[str, Scan]] = queue.SimpleQueue()  # in the order they were admitted
        self.scanner: threading.Thread | None = None  # started with the first video

    def register(self, stage: str, date: str | None) -> str:
        """A new queued job (``self.lock`` held). A full registry gives up its oldest finished job."""
        if len(self.jobs) >= MAX_JOBS:
            finished = next((key for key, job in self.jobs.items() if job["status"] in FINISHED), None)
            if finished is None:
                raise HTTPException(429, "Too many active jobs")
            del self.jobs[finished]
            self.uploads.pop(finished, None)
        job_id = uuid4().hex
        self.jobs[job_id] = {
            "id": job_id,
            "date": date,
            "status": "queued",
            "stage": stage,
            "pct": 0,
            "message": "Queued",
            "created_at": datetime.now(UTC).isoformat(),
        }
        return job_id

    def admit(self, date: str, tasks: BackgroundTasks, store: LifeStore) -> str:
        """The job for ``date``: the one already queued or running, else a new one. Admission and
        registration are one operation, so concurrent clients share work, also when the queue is full."""
        with self.lock:
            for key, job in self.jobs.items():
                if job["date"] == date and job["status"] in ACTIVE:
                    return key
            job_id = self.register("index", date)
            tasks.add_task(self.run, job_id, date, store)
            return job_id

    def admit_video(self, scan: Scan, folder: Path, started: float) -> str:
        """A video scan: ``scan(job_id, step)`` runs after the ones admitted before it, one at a time (the
        models are one set), and the job is queued until then. Its ``result`` is what ``scan`` returns;
        ``message`` is the step it is at (see ``tell``). ``folder`` holds the dropped copy and ``started`` is
        when its POST arrived (``time.monotonic()``): the job's ``timeline`` counts from it."""
        with self.lock:
            job_id = self.register("video", None)  # the day is the video's own, known when it is scanned
            self.uploads[job_id] = Upload(folder, started)
            if self.scanner is None:
                self.scanner = threading.Thread(target=self.scan_videos, name="video-scans", daemon=True)
                self.scanner.start()
        self.stamp(job_id, "received_ms")  # the body is all on disk
        self.scans.put((job_id, scan))
        return job_id

    def stamp(self, job_id: str, name: str, value: float | str | None = None) -> bool:
        """Put ``name`` in a video job's timeline, once: ``value``, or the milliseconds since its POST arrived.
        False, and nothing put, for a job with no timeline or one that is closed (``close_timeline``)."""
        with self.lock:
            upload = self.uploads.get(job_id)
            if upload is None or upload.closed:
                return False
            upload.marks.setdefault(name, round(1000 * (time.monotonic() - upload.started)) if value is None else value)
            return True

    def close_timeline(self, job_id: str) -> dict[str, float | str | None]:
        """The timeline as it is, and no more marks in it: the scan's line is about to be logged."""
        with self.lock:
            upload = self.uploads[job_id]
            upload.closed = True
            return dict(upload.marks)

    def upload(self, job_id: str) -> Upload | None:
        with self.lock:
            return self.uploads.get(job_id)

    def scan_videos(self) -> None:
        while True:
            self.run_scan(*self.scans.get())

    def tell(self, job_id: str, name: str, done: int, total: int) -> None:
        """A step of a scan: its ``name`` is the message, with how far it is when it has a count (``total``
        over 0), which is also ``pct``. A step with no count leaves ``pct`` as it was: none is made up;
        ``total`` says whether ``pct`` is of this step."""
        if total > 0:
            self.update(job_id, message=f"{name} {done} of {total}", pct=round(100 * done / total), total=total)
        else:
            self.update(job_id, message=name, total=0)

    def run_scan(self, job_id: str, scan: Scan) -> None:
        self.update(job_id, status="running")
        try:
            result = scan(job_id, lambda name, done, total: self.tell(job_id, name, done, total))
        except (RuntimeError, ValueError) as error:  # worded for a person (``videoscan.run``, ``splat.run``)
            self.update(job_id, status="failed", message=str(error))
        except Exception:
            log.exception("Video scan failed")
            self.update(job_id, status="failed", message="The video could not be scanned")
        else:
            self.update(job_id, status="complete", pct=100, result=result)

    def update(self, job_id: str, **changes: object) -> None:
        with self.lock:
            self.jobs[job_id].update(changes)

    def run(self, job_id: str, date: str, store: LifeStore) -> None:
        self.update(job_id, status="running", stage="index", pct=10)
        try:
            result = store.update(date)
        except Exception:
            log.exception("Index job failed for %s", date)
            self.update(job_id, status="failed", message="Index build failed; run daycube validate for diagnostics")
        else:
            self.update(job_id, status="complete", pct=100, result=result, message="Vault index updated")

    def get(self, job_id: str) -> Record | None:
        """A copy of the job; a video's has its ``timeline`` (``stamp``)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            upload = self.uploads.get(job_id)
            return dict(job) if upload is None else {**job, "timeline": dict(upload.marks)}


TheJobs = Annotated[Jobs, state("jobs")]


@router.post("/ingest/{date}", dependencies=AUTHORIZED, status_code=202)
def ingest_day(
    date: str, body: IngestRequest, tasks: BackgroundTasks, vault: TheVault, store: TheStore, jobs: TheJobs
) -> Record:
    vault.day_path(date)
    if set(body.steps) != {"index"}:
        raise HTTPException(501, "Only the index stage is implemented. Capture/moments/summaries are planned.")
    return {"job_id": jobs.admit(date, tasks, store)}


@router.get("/jobs/{job_id}", response_model=None)
def job(job_id: str, jobs: TheJobs, stream: bool = False) -> Record | StreamingResponse:
    found = jobs.get(job_id)
    if found is None:
        raise HTTPException(404, "Job not found; jobs are process-local and expire on restart")
    if not stream:
        return found

    async def generate() -> AsyncIterator[str]:
        previous = ""
        while (current := jobs.get(job_id)) is not None:
            serialized = json.dumps(current)
            if serialized != previous:
                yield sse("progress", current)
                previous = serialized
            if current["status"] in FINISHED:
                break
            await asyncio.sleep(0.2)

    return StreamingResponse(generate(), media_type="text/event-stream")
