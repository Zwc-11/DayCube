"""The desktop app's one origin: the built viewer at ``/`` and the vault API at ``/api``.

The viewer calls ``/api/...`` (the Vite dev server proxies that prefix to 127.0.0.1:7701), so one
loopback origin serving both needs no path, proxy or CORS changes. The app runs::

    python -m uvicorn ingest.desktop:create_desktop_app --factory --host 127.0.0.1 --port <port>

with the built viewer's folder in ``DAYCUBE_VIEWER_DIST``. Starlette does not run a mounted app's
lifespan, so this app runs the API's (vault initialisation, search warm-up) itself.

Only requests addressed to the loopback names are served: a web page that rebinds its own name to
127.0.0.1 (DNS rebinding) reaches this port as same-origin, but its requests carry its name in
``Host``, and are refused. The vault's GET endpoints need no token, so this is what keeps them local.

``/__desktop/token`` answers 204 to a request carrying the vault token and 401 otherwise: the app
checks the token it injected into the window from inside that window. ``DAYCUBE_DESKTOP_SELFTEST=1``
(only ``DayCube.exe --self-test`` sets it) also keeps a list of the requests the window made, at
``/__selftest``: proof that the window ran the viewer, without a person looking at it. In that mode the window's probe
also posts the GPU WebGL draws with and the interval between its frames to ``/__desktop/probe`` (token needed), and
``/__selftest`` answers the last report as ``probe``: whether ``--force_high_performance_gpu`` moved the window to the
discrete GPU is read from it, not from a person looking at the screen.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

NO_STORE = {"Cache-Control": "no-store"}
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}  # Vite names assets by content hash
LOOPBACK = ["127.0.0.1", "localhost"]

# What the window's probe posts to /__desktop/probe (selftest.rs, PROBE), and how much of it is believed. The probe runs
# in a web page, so the body is checked as any other input would be.
PROBE_KEYS = frozenset({"renderer", "frame_ms_median", "frame_ms_p95", "frames"})
# Characters. WebGL's unmasked renderer reads about 100 ("ANGLE (NVIDIA, NVIDIA GeForce RTX 5070 (0x00002F04) Direct3D11
# vs_5_0 ps_5_0, D3D11-32.0.15.7602)"); the probe cuts a longer one at the same number (selftest.rs, PROBE_RENDERER_CHARS).
PROBE_RENDERER_MAX = 256
# Bytes. Four fields: the longest renderer, even with every character escaped as \uXXXX (6 bytes each, 1.5 KB), fits.
PROBE_BODY_MAX = 4096
# requestAnimationFrame callbacks counted in the probe's seconds (selftest.rs, PROBE_FRAMES_S). A 2 s probe on a 1 kHz
# display counts 2 000: a count 50 times that is not a display's.
PROBE_FRAMES_MAX = 100_000
# Milliseconds. The probe lasts seconds, so an interval of a minute or more cannot have been measured.
PROBE_MS_MAX = 60_000.0


class Viewer:
    """The built viewer. Files are served as they are; any other path that is not a file gets
    ``index.html``, because the viewer routes on ``location.pathname`` (``/2026-10-20``, ...)."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.index = self.root / "index.html"
        if not self.index.is_file():
            raise FileNotFoundError(f"no built viewer at {self.root} (npm run build)")
        self.files = StaticFiles(directory=self.root)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            raise HTTPException(404)
        path = scope["path"]
        if path.startswith("/assets/"):
            response = await self._file(scope)
            if response is not None:
                response.headers.update(IMMUTABLE)
                await response(scope, receive, send)
                return
            await Response("Not found", 404, headers=NO_STORE)(scope, receive, send)
            return
        response = await self._file(scope) if path not in ("", "/", "/index.html") else None
        if response is None:
            response = FileResponse(self.index, media_type="text/html", headers=NO_STORE)
        await response(scope, receive, send)

    async def _file(self, scope: Scope) -> Response | None:
        try:
            response = await self.files.get_response(self.files.get_path(scope), scope)
        except HTTPException:
            return None
        return response if response.status_code in (200, 304) else None  # 304: the browser's copy is current


class Recorder:
    """The window's requests, for ``--self-test``: path, status and whether a token came with it."""

    def __init__(self, app: ASGIApp, limit: int = 2000) -> None:
        self.app, self.limit = app, limit
        self.seen: list[dict] = []
        self.lock = threading.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/__selftest":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        entry = {"method": scope["method"], "path": scope["path"], "bearer": headers.get(b"authorization", b"")
                 .startswith(b"Bearer "), "status": None}  # fmt: skip

        async def sending(message: dict) -> None:
            if message["type"] == "http.response.start":
                entry["status"] = message["status"]
            await send(message)

        with self.lock:
            if len(self.seen) < self.limit:
                self.seen.append(entry)
        await self.app(scope, receive, sending)


def read_probe(raw: bytes) -> dict | str:
    """The probe's report from a request body: ``{renderer, frame_ms_median, frame_ms_p95, frames}``, or why it is not one.

    ``renderer`` is a string or null (no WebGL); the two intervals are milliseconds or null (the window drew no frames:
    a hidden window's requestAnimationFrame does not run); ``frames`` is a count. Nothing else is accepted.
    """
    if len(raw) > PROBE_BODY_MAX:
        return f"the body is over {PROBE_BODY_MAX} bytes"
    try:
        body = json.loads(raw)
    except ValueError:
        return "the body is not JSON"
    if not isinstance(body, dict) or set(body) != PROBE_KEYS:
        return f"the body must be an object with exactly {sorted(PROBE_KEYS)}"
    renderer = body["renderer"]
    if renderer is not None and (not isinstance(renderer, str) or len(renderer) > PROBE_RENDERER_MAX):
        return f"renderer must be null or a string of at most {PROBE_RENDERER_MAX} characters"
    report: dict = {"renderer": renderer}
    for key in ("frame_ms_median", "frame_ms_p95"):
        value = body[key]
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int | float):
                return f"{key} must be null or a number"
            if not math.isfinite(value) or not 0 <= value <= PROBE_MS_MAX:
                return f"{key} must be between 0 and {PROBE_MS_MAX:g} ms"
            value = float(value)
        report[key] = value
    frames = body["frames"]
    if isinstance(frames, bool) or not isinstance(frames, int) or not 0 <= frames <= PROBE_FRAMES_MAX:
        return f"frames must be an integer from 0 to {PROBE_FRAMES_MAX}"
    report["frames"] = frames
    return report


def build(api: ASGIApp, viewer_dist: Path, *, record: bool = False) -> ASGIApp:
    """The parent app: ``api`` under ``/api`` (with its lifespan run here), the viewer at ``/``."""
    lifespan_of = getattr(getattr(api, "router", None), "lifespan_context", None)

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        if lifespan_of is None:
            yield
            return
        async with lifespan_of(api):
            yield

    recorder: Recorder | None = None
    last_probe: dict | None = None  # the window's last report (--self-test only), as read_probe made it

    def has_token(request: Request) -> bool:
        vault = getattr(getattr(api, "state", None), "vault", None)
        header = request.headers.get("authorization", "")
        return vault is not None and header.startswith("Bearer ") and secrets.compare_digest(header[7:], vault.token)

    async def token(request: Request) -> Response:
        return Response(status_code=204 if has_token(request) else 401, headers=NO_STORE)

    async def probe(request: Request) -> Response:
        nonlocal last_probe
        if not has_token(request):
            return Response(status_code=401, headers=NO_STORE)
        report = read_probe(await request.body())
        if isinstance(report, str):
            return JSONResponse({"error": report}, status_code=400, headers=NO_STORE)
        last_probe = report
        return Response(status_code=204, headers=NO_STORE)

    async def selftest(_: Request) -> JSONResponse:
        assert recorder is not None
        with recorder.lock:
            return JSONResponse({"requests": list(recorder.seen), "probe": last_probe}, headers=NO_STORE)

    routes = [
        Route("/__desktop/token", token),
        *([Route("/__desktop/probe", probe, methods=["POST"]), Route("/__selftest", selftest)] if record else []),
    ]
    app = Starlette(
        routes=[*routes, Mount("/api", app=api), Mount("/", app=Viewer(viewer_dist))],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=LOOPBACK)],
        lifespan=lifespan,
    )
    if record:
        recorder = Recorder(app)  # passes lifespan and other non-HTTP messages to the app
        return recorder
    return app


def create_desktop_app() -> ASGIApp:
    from .api import app as api  # the module's app: created once, warm

    dist = os.environ.get("DAYCUBE_VIEWER_DIST")
    if not dist:
        raise SystemExit("DAYCUBE_VIEWER_DIST is not set: the built viewer's folder")
    return build(api, Path(dist), record=os.environ.get("DAYCUBE_DESKTOP_SELFTEST") == "1")
