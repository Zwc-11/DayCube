"""What the routes share: the app's vault, store and settings, the bearer check, the clock and
the conditional (ETag) reply."""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Request
from fastapi.responses import Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict

from ..config import Settings
from ..store import LifeStore
from ..vault import Vault
from ..videoscan.warm import Depth

log = logging.getLogger("daycube.api")


def state(name: str) -> Any:
    """A dependency on something ``create_app`` put on the app (``app.state.<name>``)."""

    def get(request: Request) -> Any:
        return getattr(request.app.state, name)

    return Depends(get)


TheVault = Annotated[Vault, state("vault")]
TheStore = Annotated[LifeStore, state("store")]
TheSettings = Annotated[Settings, state("settings")]
TheDepth = Annotated[Depth | None, state("depth")]  # the depth models the API keeps loaded; None where it keeps none


class DepthHolder:
    """Where the API's depth models (``app.state.depth``, one ``Depth`` for every scan) come from. They are made, once and
    started, as soon as the poses environment exists: when the API starts, or later, when a pack installed while the app
    runs puts the environment there (``api.packs``), without a restart. ``allowed`` is whether this API keeps models at
    all (``warm`` and ``Settings.depth_warm``); ``exists`` whether the environment is there; ``make`` makes one."""

    def __init__(self, app_state: Any, *, allowed: bool, exists: Callable[[], bool], make: Callable[[], Depth]) -> None:
        self.state, self.allowed, self.exists, self.make = app_state, allowed, exists, make
        self.lock = threading.Lock()  # two callers at once make one
        self.made: Depth | None = None  # the one this holder made: what it closes

    def ensure(self) -> Depth | None:
        """The depth models the API has, else (where it keeps them and their environment exists) new ones, started;
        else None. Starting does not wait for the load: the models load in a child process of their own."""
        with self.lock:
            if self.state.depth is not None:
                return self.state.depth
            if not (self.allowed and self.exists()):
                return None
            depth = self.made = self.make()
            self.state.depth = depth
        try:
            depth.start()
        except (OSError, RuntimeError):
            log.exception("Starting the depth models failed")  # a scan tries again when it needs them
        return depth

    def close(self) -> None:
        """End the models this holder made (it may take seconds: not on the event loop)."""
        with self.lock:
            depth, self.made = self.made, None
        if depth is not None:
            depth.close()


TheDepths = Annotated[DepthHolder, state("depths")]


def authorize(
    vault: TheVault, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]
) -> None:
    if credentials is None or not secrets.compare_digest(credentials.credentials, vault.token):
        raise HTTPException(401, "A valid vault bearer token is required", headers={"WWW-Authenticate": "Bearer"})


AUTHORIZED = [Depends(authorize)]  # on every route that changes the vault or returns a secret


def local_now(settings: TheSettings) -> datetime:
    return datetime.now(ZoneInfo(settings.timezone))


Now = Annotated[datetime, Depends(local_now)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def conditional(request: Request, body: bytes, etag: str) -> Response:
    """``body`` with its tag, or an empty 304 when the client already holds that copy."""
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if etag in (tag.strip().removeprefix("W/") for tag in request.headers.get("if-none-match", "").split(",")):
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)
