"""Jobs: bring a day's search records up to date, scan a dropped video (``api.videos``), make its video play in its 3D
(``ingest.videoscan.trackjob``), train its world as a photographic splat (``ingest.splat.run``), or paint what the video
never saw (``ingest.imagined``), in the background; and follow one."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import queue
import shutil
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

from ..imagined import Preempted
from ..store import LifeStore
from ..vault import Record
from .deps import AUTHORIZED, RequestModel, TheStore, TheVault, state
from .search import sse

log = logging.getLogger("daycube.api")
router = APIRouter()
MAX_JOBS = 100
ACTIVE, FINISHED = {"queued", "running"}, {"complete", "failed"}
Step = Callable[[str, int, int], None]  # ``step(name, done, total)``: which step a scan is at; 0 total, no count
Work = Callable[
    [str, Step], Record
]  # ``work(job_id, step)``: a scan, a track, a training or a painting, telling its steps
# ``imagine(step, stopped, preempted)``: a painting (``ingest.imagined.job``), which asks ``stopped()`` as it goes. A track
# (``ingest.videoscan.trackjob``) and a training (``ingest.splat.run.train_video``) are the same call.
Imagine = Callable[[Step, Callable[[], bool], int], Record]
# What waiting work is ranked by, the lower first: every scan goes before any track, every track before any painting and every
# painting before any training. A track needs the depth models, which a painting takes off the card (``imagined.job``); a
# training trains on what the painting made (its painted views, ``splat.dataset.add_imagined``), and the painting's card memory
# (docs/imagined-server.md, "What it costs") does not fit beside Brush's. A painting that gives way to a video is queued again at its rank, so it still runs before
# its moment's training. A splat trained again (``api.videos.retrain_later``: trained with its people in it, or without the
# painted views its moment has now) is a training too, but waits behind every other job: what a new video makes is wanted first.
VIDEO, TRACK, IMAGINE, SPLAT, AGAIN = 0, 1, 2, 3, 4
RANK = {"video": VIDEO, "track": TRACK, "imagine": IMAGINE, "splat": SPLAT}
WORDS = {  # what the log says and what the job says (a failure that is not meant for people) when work fails
    "video": ("Video scan failed", "The video could not be scanned"),
    "track": ("Track failed", "The video could not be made to play with its 3D"),
    "splat": ("Splat training failed", "The photographic 3D could not be trained"),
    "imagine": ("Imagining failed", "What the video did not see could not be imagined"),
}
WAITING = "Waiting for the video that was dropped"  # a painting that gave way
# How often a video that waits for its pack (``Wait``) looks whether the pack is there. A person watches the chip, and the
# look is a stat of the interpreter and the read of a small state file (``api.packs``), so a second is a quick answer
# and no load.
WAIT_POLL_S = 1.0
CANCELLED = "Cancelled"  # what a job ended by ``Jobs.cancel`` says


@dataclass
class Upload:
    """What the API keeps of a dropped video beside its job: where its copy is (the scan's live view is a folder
    in it) and its timeline: milliseconds since the POST arrived, by name (docs/splat.md)."""

    folder: Path
    started: float  # ``time.monotonic()`` when the POST arrived
    marks: dict[str, float | str | None] = field(default_factory=dict)
    closed: bool = False  # True once the scan's line is in ``logs/scans.jsonl``: a mark after it is a line of its own


@dataclass
class Wait:
    """What a video job waits for before it is admitted to the worker (``Jobs.admit_video``): the pack that its scan runs
    in. ``pack`` is the job's ``waiting`` and ``words`` what it says meanwhile. ``ready()`` is asked once when the video
    arrives and then every ``WAIT_POLL_S``, never from the worker; ``took()`` is the seconds the install took, once ``ready``
    and where the install was seen, for the job's timeline (``pack_install_s``)."""

    pack: str
    words: str
    ready: Callable[[], bool]
    took: Callable[[], float | None] = lambda: None


class IngestRequest(RequestModel):
    steps: list[str] = Field(default_factory=lambda: ["index"], min_length=1)


class Jobs:
    """This process's jobs; they are gone on restart."""

    def __init__(self) -> None:
        self.jobs: dict[str, Record] = {}
        self.uploads: dict[str, Upload] = {}  # the video jobs' (``api.videos``), kept as long as their jobs
        self.lock = threading.Lock()
        # Waiting scans and paintings, scans first, each in the order they were admitted (the counter breaks ties, so the
        # work itself is never compared).
        self.work: queue.PriorityQueue[tuple[int, int, str, Work]] = queue.PriorityQueue()
        self.order = itertools.count()
        self.worker: threading.Thread | None = None  # started with the first scan or painting
        # Videos that wait for their pack, in the order they were dropped: (job id, scan, what it waits for). They are not
        # in ``work``, so they hold neither the worker nor the paintings behind them; ``gate`` admits them.
        self.waiting: list[tuple[str, Work, Wait]] = []
        self.gate: threading.Thread | None = None  # alive while any video waits
        self.halt = threading.Event()  # set when the API stops: the gate looks no more

    def register(self, stage: str, date: str | None, **more: object) -> str:
        """A new queued job (``self.lock`` held) of ``kind`` ``stage``, with the fields ``more``. A full registry gives
        up its oldest finished job."""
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
            "kind": stage,
            "pct": 0,
            "message": "Queued",
            "created_at": datetime.now(UTC).isoformat(),
            **more,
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

    def admit_video(self, scan: Work, folder: Path, started: float, wait: Wait | None = None) -> str:
        """A video scan: ``scan(job_id, step)`` runs after the ones admitted before it, one at a time (the
        models are one set), and the job is queued until then. Its ``result`` is what ``scan`` returns;
        ``message`` is the step it is at (see ``tell``). ``folder`` holds the dropped copy and ``started`` is
        when its POST arrived (``time.monotonic()``): the job's ``timeline`` counts from it. A painting that
        is running gives way to it (``dropped``). With ``wait``, a video whose pack is not there is accepted all the
        same: its job is queued with ``waiting`` (the pack's name) and ``wait.words`` as its message, and it is
        admitted when ``wait.ready()`` says so, after the videos that came before it (a video that arrives while
        others wait, waits behind them)."""
        ready = wait is None or wait.ready()  # not under the lock: it looks at the disk and may start the models
        with self.lock:
            holds = wait is not None and (not ready or bool(self.waiting))
            more = {"waiting": wait.pack, "message": wait.words} if holds and wait is not None else {}
            job_id = self.register("video", None, **more)  # the day is the video's own, known when it is scanned
            self.uploads[job_id] = Upload(folder, started)
            if holds and wait is not None:
                self.waiting.append((job_id, scan, wait))
                self.hold()
            self.start()
        self.stamp(job_id, "received_ms")  # the body is all on disk
        if not holds:
            self.work.put((VIDEO, next(self.order), job_id, scan))
        return job_id

    def admit_moment(self, kind: str, date: str, moment: str, work: Imagine, rank: int | None = None) -> str:
        """The job of ``kind`` (``imagine``, ``track`` or ``splat``) for the scan ``moment`` of ``date``: the one already queued
        or running for the moment, else a new one, ranked as ``RANK`` says (or as ``rank``). ``work(step, stopped, preempted)``
        is the work;
        ``stopped()`` turns true while a video waits, and the work then raises ``Preempted``: the job is queued again, behind
        that scan, with its ``preempted`` one more. Its ``result`` is what ``work`` returns."""
        with self.lock:
            for key, job in self.jobs.items():
                if job["kind"] == kind and job["moment"] == moment and job["status"] in ACTIVE:
                    return key
            job_id = self.register(kind, date, moment=moment, preempted=0)
            self.start()
        self.work.put(
            (
                RANK[kind] if rank is None else rank,
                next(self.order),
                job_id,
                lambda key, step: work(step, self.dropped, self.preempted(key)),
            )
        )
        return job_id

    def admit_imagine(self, date: str, moment: str, imagine: Imagine) -> str:
        """The painting of what the scan ``moment`` of ``date`` never saw (``admit_moment``): it waits behind every scan and
        track and goes before every training, which trains on what it paints."""
        return self.admit_moment("imagine", date, moment, imagine)

    def admit_track(self, date: str, moment: str, track: Imagine) -> str:
        """The track of the scan ``moment`` of ``date`` (its video playing in its 3D; ``admit_moment``): it waits behind every
        scan and goes before every painting and training."""
        return self.admit_moment("track", date, moment, track)

    def admit_splat(self, date: str, moment: str, train: Imagine, *, again: bool = False) -> str:
        """The training of the scan ``moment`` of ``date`` as a photographic splat (``admit_moment``): it waits behind every scan,
        track and painting, so that it trains on its moment's painted views where the painting completes; ``again`` (a splat
        trained again, ``AGAIN``), behind every job. A training that gives way to a video begins again after it: Brush has nothing
        to go on from."""
        return self.admit_moment("splat", date, moment, train, AGAIN if again else None)

    def start(self) -> None:
        """The thread that does the work, one at a time, begun once (``self.lock`` held)."""
        if self.worker is None:
            self.worker = threading.Thread(target=self.work_through, name="video-scans", daemon=True)
            self.worker.start()

    def hold(self) -> None:
        """The thread that admits the waiting videos, begun when the first waits and gone when none does (``self.lock`` held)."""
        if self.gate is None:
            self.gate = threading.Thread(target=self.admit_waiting, name="video-waits", daemon=True)
            self.gate.start()

    def admit_waiting(self) -> None:
        """Every ``WAIT_POLL_S``: ask each pack that a video waits for whether it is there, and put the videos of the
        packs that are into ``work``, in the order they were dropped, with their ``waiting`` gone and the install's
        seconds and the time they were let go (``admitted_ms``) in their timelines. Ends, with ``self.gate`` cleared, when no video waits."""
        while not self.halt.wait(WAIT_POLL_S):
            with self.lock:
                waits = {wait.pack: wait for _, _, wait in self.waiting}
                if not waits:
                    self.gate = None
                    return
            there = {pack: wait.ready() for pack, wait in waits.items()}  # not under the lock: a look at the disk
            took = {pack: wait.took() for pack, wait in waits.items() if there[pack]}
            admitted: list[tuple[str, float | None]] = []
            with self.lock:
                for entry in list(self.waiting):
                    job_id, scan, wait = entry
                    if there.get(wait.pack):  # a video that began to wait after the look is not in ``there``: next time
                        self.waiting.remove(entry)
                        self.jobs[job_id].pop("waiting", None)
                        self.jobs[job_id].update(message="Queued")
                        self.work.put((VIDEO, next(self.order), job_id, scan))
                        admitted.append((job_id, took[wait.pack]))
            for job_id, seconds in admitted:
                if seconds is not None:
                    self.stamp(job_id, "pack_install_s", round(seconds, 1))
                self.stamp(
                    job_id, "admitted_ms"
                )  # the marks count from the POST: a scan's own times are theirs less this

    def dropped(self) -> bool:
        """Whether a video waits to be scanned: a track, a training or a painting gives way to it. One that waits for its pack does not: it is
        not for the worker until the pack is there, and a painting that gave way to it would only start again."""
        with self.lock:
            return any(
                job["kind"] == "video" and job["status"] == "queued" and "waiting" not in job
                for job in self.jobs.values()
            )

    def preempted(self, job_id: str) -> int:
        """How many times the track, training or painting ``job_id`` gave way to a video."""
        with self.lock:
            return int(self.jobs[job_id]["preempted"])

    def latest(self, kind: str, moment: str) -> Record | None:
        """The newest job of this ``kind`` for the scan ``moment`` (tracks, trainings and paintings carry one), or None."""
        with self.lock:
            found = next(
                (
                    key
                    for key, job in reversed(self.jobs.items())
                    if job["kind"] == kind and job.get("moment") == moment
                ),
                None,
            )
        return None if found is None else self.get(found)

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

    def work_through(self) -> None:
        while True:
            rank, _, job_id, work = self.work.get()
            self.run_work(job_id, work, rank)

    def tell(self, job_id: str, name: str, done: int, total: int) -> None:
        """A step of a scan: its ``name`` is the message, with how far it is when it has a count (``total``
        over 0), which is also ``pct``. A step with no count leaves ``pct`` as it was: none is made up;
        ``total`` says whether ``pct`` is of this step."""
        if total > 0:
            self.update(job_id, message=f"{name} {done} of {total}", pct=round(100 * done / total), total=total)
        else:
            self.update(job_id, message=name, total=0)

    def run_work(self, job_id: str, work: Work, rank: int) -> None:
        """A scan, a track, a training or a painting, to its end. A track, training or painting that gives way to a video is queued
        again at the ``rank`` it was queued at (a training again, ``AGAIN``, stays behind every other job). A job that was cancelled
        while it waited its turn (``cancel``) is not run, whether or not the registry has let it go since."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job["status"] != "queued":
                return
            job["status"] = "running"
            logged, said = WORDS[job["kind"]]
        try:
            result = work(job_id, lambda name, done, total: self.tell(job_id, name, done, total))
        except Preempted:
            with self.lock:
                job = self.jobs[job_id]
                job.update(status="queued", message=WAITING, pct=0, total=0, preempted=job["preempted"] + 1)
            self.work.put((rank, next(self.order), job_id, work))
        except (RuntimeError, ValueError) as error:  # worded for a person (``videoscan.run``, ``splat.run``)
            self.update(job_id, status="failed", message=str(error))
        except Exception:
            log.exception(logged)
            self.update(job_id, status="failed", message=said)
        else:
            self.update(job_id, status="complete", pct=100, result=result)

    def cancel(self, job_id: str) -> Record:
        """End a video's job that has not begun, whether it waits for its pack or for its turn: it is ``failed``, with
        ``CANCELLED`` as its message, and its upload is removed. 404 for an unknown job, 409 for one that is not a dropped
        video's, is running or has ended. The scan it was queued for is not run (``run_work``)."""
        with self.lock:
            job, upload = self.jobs.get(job_id), self.uploads.get(job_id)
            if job is None:
                raise HTTPException(404, "Job not found; jobs are process-local and expire on restart")
            if upload is None or job["kind"] != "video":
                raise HTTPException(409, "Only a dropped video's job can be cancelled")
            if job["status"] != "queued":
                raise HTTPException(
                    409, "The video is being scanned" if job["status"] == "running" else "The job has ended"
                )
            self.waiting = [entry for entry in self.waiting if entry[0] != job_id]
            job.pop("waiting", None)
            job.update(status="failed", message=CANCELLED, pct=0, total=0)
            upload.closed = True  # it ran no scan: no line in ``logs/scans.jsonl``, and no mark after this
        shutil.rmtree(upload.folder, ignore_errors=True)
        found = self.get(job_id)
        assert found is not None
        return found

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


@router.post("/jobs/{job_id}/cancel", dependencies=AUTHORIZED)
def cancel_job(job_id: str, jobs: TheJobs) -> Record:
    """End a dropped video's job that is waiting for its pack or for its turn (``Jobs.cancel``): it is ``failed``,
    "Cancelled", and its upload is gone. 409 once it is running or has ended."""
    return jobs.cancel(job_id)


@router.get("/jobs", response_model=None)
def latest(kind: str, moment: str, jobs: TheJobs) -> Record | None:
    """The newest job of this ``kind`` for the scan ``moment`` (a ``track``, ``splat`` or ``imagine`` job carries one), or null."""
    return jobs.latest(kind, moment)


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
