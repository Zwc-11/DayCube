"""The GPU packs of the desktop app that the viewer offers to install where a person needs one: whether a pack is there,
how its install is going, and the install itself.

A dropped video needs the "3D from video" pack (Depth Anything 3 and PyTorch, ``services/poses``), which the app does not
ship: it installs it on request, with its own code (``apps/desktop/src-tauri/src/packs.rs``), and says how that is going in
two files in the packs folder: ``<name>.state`` (``installing``, ``installed`` or ``failed`` with its reason) and
``<name>.log`` (uv's and the model fetch's output). The app tells this API where they are (``DAYCUBE_PACKS``) and how to
start the install (``DAYCUBE_APP_EXE``: ``<app> --install-pack <name>`` hands the request to the running app and leaves).
A video dropped before the pack is there waits for it (``Wait``, ``api.jobs``) and runs when it is.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from ..imagined.job import painter_python
from ..items.models import poses_python
from ..vault import Record
from .deps import AUTHORIZED, DepthHolder, TheDepths
from .jobs import Wait

log = logging.getLogger("daycube.api")
router = APIRouter()
LOG_LINES = 6  # the end of the install's log that a reader gets: enough to see why uv or the fetch stopped
LOG_TAIL_BYTES = (
    16 * 1024
)  # of the log that is read for them: uv and the fetch write at most a few hundred bytes a line
NO_POSES_CHECKOUT = "The pose models' environment is not installed: uv sync --project services/poses"
NO_PAINTER_CHECKOUT = "The painter's environment is not installed: uv sync --project services/painter"


@dataclass(frozen=True)
class Pack:
    """A pack this API can offer. ``label`` and ``size_gb`` are its row on the app's tools page
    (``apps/desktop/ui/tools.html``; a test reads that file), and ``checkout`` what a checkout is told, which has no app."""

    name: str
    label: str
    size_gb: int
    checkout: str

    def interpreter(self) -> Path | None:
        """The pack's interpreter where there is one: the installed pack's, else (in a checkout) the service's own."""
        return poses_python() if self.name == "poses" else painter_python()


POSES = Pack("poses", "3D from video", 7, NO_POSES_CHECKOUT)
PAINTER = Pack("painter", "Imagined views", 30, NO_PAINTER_CHECKOUT)
PACKS = {pack.name: pack for pack in (POSES, PAINTER)}


@dataclass(frozen=True)
class Status:
    """How a pack is, from its interpreter and its two files. ``installed`` is that the pack can be used: its interpreter
    is there and no install is running or has failed, because uv makes the interpreter when it starts and the pack is not
    complete until it is done (and its models are fetched). ``updating`` is that the install that runs is the app's update of
    an installed pack to its own ``uv.lock`` (``"updating": true`` in the state file, which the app writes only with
    ``installing``): the pack is installing, and the person has nothing to decide. ``at`` is when the state file was written,
    in seconds since the epoch."""

    installed: bool
    installing: bool
    updating: bool
    failed: str | None
    log: list[str]
    at: int | None


def packs_folder() -> Path | None:
    """The app's packs folder (``DAYCUBE_PACKS``, set by the desktop app), or None where there is none."""
    folder = os.environ.get("DAYCUBE_PACKS")
    return Path(folder) if folder else None


def read_state(folder: Path | None, name: str) -> dict:
    """``<name>.state`` as the app wrote it; empty where it is missing or is not a JSON object (no install seen)."""
    if folder is None:
        return {}
    try:
        found = json.loads((folder / f"{name}.state").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def last_lines(path: Path, count: int = LOG_LINES) -> list[str]:
    """The last ``count`` non-empty lines of a log. uv and the model fetch redraw their progress with a carriage return,
    which ends a line here as a line feed does."""
    try:
        with path.open("rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - LOG_TAIL_BYTES))
            raw = file.read()
    except OSError:
        return []
    lines = (line.strip() for line in re.split(r"[\r\n]", raw.decode("utf-8", errors="replace")))
    return [line for line in lines if line][-count:]


def status_of(pack: Pack) -> Status:
    folder = packs_folder()
    state = read_state(folder, pack.name)
    installing = state.get("state") == "installing"
    updating = installing and state.get("updating") is True
    failed = None
    if state.get("state") == "failed":
        failed = str(state.get("why") or "the install did not finish")
    at = state.get("at")
    return Status(
        installed=pack.interpreter() is not None and not installing and failed is None,
        installing=installing,
        updating=updating,
        failed=failed,
        log=[] if folder is None else last_lines(folder / f"{pack.name}.log"),
        at=at if isinstance(at, int) else None,
    )


def can_install() -> bool:
    """Whether this API can ask the app to install a pack: it runs in the desktop app (``DAYCUBE_DESKTOP``), which gave
    it the app's file (``DAYCUBE_APP_EXE``)."""
    exe = os.environ.get("DAYCUBE_APP_EXE")
    return os.environ.get("DAYCUBE_DESKTOP") == "1" and bool(exe) and Path(exe).is_file()


def waiting_words(pack: Pack) -> str:
    """What a video job says while it waits for ``pack``; the viewer's chip has the same words (``VideoDrop``)."""
    return f"{pack.label} needs its pack: about {pack.size_gb} GB, downloaded once"


def updating_words(pack: Pack) -> str:
    """What a video job says while it waits for ``pack`` that the app is bringing up to its own lock: the pack is there, and
    nothing is asked of the person."""
    return f"{pack.label} pack is updating"


def wait_for(pack: Pack, depths: DepthHolder) -> Wait:
    """A video job's wait for ``pack`` (``Jobs.admit_video``). The pack is there when ``Status.installed``; the depth
    models, which need the pack, are made and started then (``DepthHolder``), before the job is admitted, so that they
    load while it waits its turn. The install's seconds are the state file's, from the ``installing`` that this wait last
    saw to the ``installed`` it found: ``took()``. The words the job is given are those of the pack's state when it is
    asked the first time, on the video's arrival (``Jobs.admit_video`` reads them after it): an update's, not an install's."""
    began: list[int] = []  # the ``at`` of the last install this wait saw run, if any
    ended: list[int] = []  # and the ``at`` of the state it found when the pack was there

    def ready() -> bool:
        status = status_of(pack)
        wait.words = updating_words(pack) if status.updating else waiting_words(pack)
        if status.installing and status.at is not None:
            began[:] = [status.at]
        if not status.installed:
            return False
        ended[:] = [] if status.at is None else [status.at]
        if pack is POSES:
            depths.ensure()
        return True

    def took() -> float | None:
        return float(ended[0] - began[0]) if began and ended and ended[0] >= began[0] else None

    wait = Wait(pack.name, waiting_words(pack), ready, took)
    return wait


def pack_named(name: str) -> Pack:
    if name not in PACKS:
        raise HTTPException(404, f"No pack named {name}")
    return PACKS[name]


@router.get("/packs/{name}")
def pack_status(name: str, depths: TheDepths) -> Record:
    """Whether the pack is there (``installed``), is being installed (``installing``; ``updating`` where that is the app
    bringing an installed pack up to its own lock) or did not install (``failed``, its reason), the end of the install's
    ``log`` (``LOG_LINES`` lines), and what the viewer says of it: its ``label`` and ``size_gb``, whether this API can start
    the install (``can_install``) and, where it cannot, the command that does (``checkout``). No token: it changes nothing a
    person has not asked for. Where the poses pack is there, it also starts the depth models this API keeps
    (``DepthHolder.ensure``), which is what the app asks for when an install or an update of the pack has ended, so that the
    next video finds them warm and not cold; ``ensure`` does it once and is a look at what exists after that, so asking again
    starts nothing."""
    found = pack_named(name)
    status = status_of(found)
    if found is POSES and status.installed:
        depths.ensure()
    return {
        "name": found.name,
        "installed": status.installed,
        "installing": status.installing,
        "updating": status.updating,
        "failed": status.failed,
        "log": status.log,
        "size_gb": found.size_gb,
        "label": found.label,
        "can_install": can_install(),
        "checkout": found.checkout,
    }


def start_app(exe: str, name: str) -> None:
    """``<app> --install-pack <name>``, with no shell and no window, apart from this process: the app's second launch hands
    the request to the app that is running and leaves, and that app installs."""
    if sys.platform == "win32":
        options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    child = subprocess.Popen(  # the app's own file, named by the app, and a name from ``PACKS``: no shell
        [exe, "--install-pack", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        **options,
    )
    threading.Thread(target=child.wait, name="pack-install-launch", daemon=True).start()  # reaped when it leaves


@router.post("/packs/{name}/install", dependencies=AUTHORIZED, status_code=202)
def install_pack(name: str) -> JSONResponse:
    """Ask the app to install the pack, and answer at once: 202, with the install's progress at ``GET /packs/{name}``.
    200, and nothing started, where it is installed; 202, and nothing started, where it is being installed. 409 with the
    command to run where this API has no app to ask (a checkout)."""
    found = pack_named(name)
    status = status_of(found)
    if status.installed:
        return JSONResponse({"status": "installed"}, status_code=200)
    if status.installing:
        return JSONResponse({"status": "installing"}, status_code=202)
    if not can_install():
        raise HTTPException(409, found.checkout)
    try:
        start_app(os.environ["DAYCUBE_APP_EXE"], found.name)
    except OSError as error:
        log.exception("Starting the app to install the %s pack failed", found.name)
        raise HTTPException(500, "DayCube could not be asked to install the pack") from error
    return JSONResponse({"status": "installing"}, status_code=202)
