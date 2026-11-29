"""A stand-in for the desktop app's file (``DAYCUBE_APP_EXE``) and for the environment the app gives the API, for the tests of
the pack install (``api/packs.py``) and of the video that waits for its pack (``api/videos.py``).

The stand-in is run as the API runs the app, ``<file> --install-pack <name>``: it records its arguments and, when it is asked
to install, does what the app does to the packs folder: ``poses.state`` says ``installing``, the log gets uv's lines, the
interpreter appears (uv makes it first, long before the pack is complete) and, when the test says ``go``, the state says
``installed``. No pack is installed and no network is used.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

WAIT_S = 10  # a stand-in that has not run after this long was never started
INSTALLING_AT, INSTALLED_AT = 1000, 1042  # the ``at`` the stand-in writes, so that the install's seconds are known

SCRIPT = f"""
import json, os, sys, time
from pathlib import Path

folder = Path(os.environ["STAND_IN_APP"])
with (folder / "calls.jsonl").open("a", encoding="utf-8") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
if not os.environ.get("STAND_IN_INSTALL"):
    sys.exit(0)
packs, python = Path(os.environ["DAYCUBE_PACKS"]), Path(os.environ["DAYCUBE_POSES_PYTHON"])


def state(body):  # as the app writes it: to a file beside it, then renamed over it
    temp = packs / "poses.state.tmp"
    temp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(temp, packs / "poses.state")


packs.mkdir(parents=True, exist_ok=True)
state({{"state": "installing", "at": {INSTALLING_AT}}})
(packs / "poses.log").write_text("Resolved 120 packages\\nDownloading torch 10%\\rDownloading torch 100%\\n", encoding="utf-8")
python.parent.mkdir(parents=True, exist_ok=True)
python.write_bytes(b"")
while not (folder / "go").exists():
    time.sleep(0.01)
(packs / "poses.log").write_text("poses: ready (3.0 s)\\n", encoding="utf-8")
state({{"state": "installed", "at": {INSTALLED_AT}}})
"""


class StandInApp:
    """The app's file, in ``folder``, and the packs folder beside it, with the environment of the desktop app set for the
    test (``DAYCUBE_DESKTOP``, ``DAYCUBE_APP_EXE``, ``DAYCUBE_PACKS``, the two interpreters, absent)."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch, *, install: bool = False) -> None:
        self.folder = folder
        self.packs = folder / "packs"
        self.packs.mkdir(parents=True)
        self.poses = self.packs / "poses" / "bin" / "python"
        self.painter = self.packs / "painter" / "bin" / "python"
        script = folder / "app.py"
        script.write_text(SCRIPT, encoding="utf-8")
        if sys.platform == "win32":
            self.exe = folder / "DayCube.cmd"
            self.exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            self.exe = folder / "DayCube"
            self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            self.exe.chmod(0o755)
        monkeypatch.setenv("DAYCUBE_DESKTOP", "1")
        monkeypatch.setenv("DAYCUBE_APP_EXE", str(self.exe))
        monkeypatch.setenv("DAYCUBE_PACKS", str(self.packs))
        monkeypatch.setenv("DAYCUBE_POSES_PYTHON", str(self.poses))
        monkeypatch.setenv("DAYCUBE_PAINTER_PYTHON", str(self.painter))
        monkeypatch.setenv("STAND_IN_APP", str(folder))
        if install:
            monkeypatch.setenv("STAND_IN_INSTALL", "1")
        else:
            monkeypatch.delenv("STAND_IN_INSTALL", raising=False)

    def calls(self) -> list[list[str]]:
        """The arguments of each time the app was started, in order."""
        try:
            lines = (self.folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines]

    def wait_for_calls(self, count: int) -> list[list[str]]:
        """``calls()`` once there are ``count`` of them (the app is started apart from the request)."""
        deadline = time.monotonic() + WAIT_S
        while len(found := self.calls()) < count:
            assert time.monotonic() < deadline, f"the stand-in app was started {len(found)} times, not {count}"
            time.sleep(0.01)
        return found

    def go(self) -> None:
        """Let the installing stand-in finish: ``installed``."""
        (self.folder / "go").write_text("", encoding="utf-8")

    def state(self, name: str, body: dict | str | None) -> None:
        """Put ``<name>.state`` as the app left it (a dict is written as JSON; None removes the file)."""
        path = self.packs / f"{name}.state"
        if body is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")

    def interpreter(self, name: str, present: bool = True) -> None:
        path = self.poses if name == "poses" else self.painter
        if present:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        else:
            path.unlink(missing_ok=True)
