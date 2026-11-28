"""What a video scan has seen so far, for the viewer to draw while the scan runs (``ingest.videoscan.live``,
docs/api.md): its frames and their files, and the viewer's own measure of how long the first 3D took."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import Field

from ..vault import Record
from ..videoscan.live import FILE
from .deps import AUTHORIZED, RequestModel, TheVault
from .jobs import Jobs, TheJobs
from .videos import LIVE, SCANS

router = APIRouter()
NOTHING = {"version": 0, "stage": "none", "frames": []}  # a scan that has published nothing yet
TYPES = {".jpg": "image/jpeg", ".f16": "application/octet-stream"}


class Seen(RequestModel):
    first_3d_ms: float = Field(ge=0, allow_inf_nan=False)  # from the drop to the first 3D frame drawn


def live_folder(job_id: str, jobs: Jobs) -> Path:
    """The scan's live folder; 404 for a job that is not a video's, and once its copy (and so the folder) is gone."""
    upload = jobs.upload(job_id)
    if upload is None or not upload.folder.is_dir():
        raise HTTPException(404, "No live view: the job is unknown, not a video's, or has ended")
    return upload.folder / LIVE


def listed(folder: Path) -> Record | None:
    """``frames.json`` as the scan last wrote it; None before the first write."""
    try:
        return json.loads((folder / FILE).read_bytes())
    except FileNotFoundError:
        return None


@router.get("/jobs/{job_id}/live")
def frames(job_id: str, jobs: TheJobs) -> Response:
    """The frames so far (``version``, ``stage``, ``frames``); version 0 before the first."""
    body = listed(live_folder(job_id, jobs))
    return Response(json.dumps(body or NOTHING), media_type="application/json", headers={"Cache-Control": "no-store"})


@router.get("/jobs/{job_id}/live/{name}")
def frame_file(job_id: str, name: str, jobs: TheJobs) -> FileResponse:
    """A picture or a depth map that ``frames`` lists: no other name is served, whatever path it spells."""
    folder = live_folder(job_id, jobs)
    published = listed(folder)
    names = {f[kind]["name"] for f in published["frames"] for kind in ("image", "depth")} if published else set()
    if name not in names:
        raise HTTPException(404, "Not a file of this scan's live view")
    return FileResponse(folder / name, media_type=TYPES[Path(name).suffix])


@router.post("/jobs/{job_id}/seen", dependencies=AUTHORIZED, status_code=204)
def seen(job_id: str, body: Seen, jobs: TheJobs, vault: TheVault) -> None:
    """The viewer's measure of the first 3D, from the drop to the first frame drawn. It goes into the scan's
    timeline; a scan that has ended has written its line already, so this one is a line of its own."""
    if jobs.upload(job_id) is None:
        raise HTTPException(404, "Job not found, or not a video's")
    if not jobs.stamp(job_id, "first_3d_ms", body.first_3d_ms):
        vault.append_lines(
            vault.root / SCANS, [{"at": datetime.now(UTC).isoformat(), "job": job_id, **body.model_dump()}]
        )
