"""Stand-ins for the desktop app and for the "3D from video" pack, for apps/viewer/e2e/pack-install.spec.ts. No pack is
installed and no model runs. Run with the API's own Python, which has numpy:

    standin.py prepare <packs folder>   writes the app's stand-in file there; prints {"app": ..., "poses": ...} as JSON:
                                        where the app's file is, and where the pack's interpreter will appear
    standin.py app --install-pack NAME  what the API starts (through the file ``prepare`` wrote): does what the app does
                                        to the packs folder for an install, over a few seconds, and ends with the
                                        interpreter in place
    standin.py poses ...                what that interpreter is: it answers as ``ingest/items/poses.py --serve`` does,
                                        with a camera that walks straight ahead and a plain depth, not the models'

The folder is DAYCUBE_PACKS (the environment the desktop app gives the API), the interpreter's path DAYCUBE_POSES_PYTHON.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

INSTALL_STEPS = (  # what uv and the fetch print, one by one, and how long each takes (seconds): about four seconds in all
    ("Resolved 211 packages in 1.2s", 0.4),
    ("Downloading torch (2.5GiB)", 0.5),
    ("Downloading torch 31%\rDownloading torch 64%\rDownloading torch 100%", 2.0),  # a progress bar redraws one line
    ("Installed 208 packages in 2.1s", 0.4),
    ("depth-anything/DA3-BASE: ready (2.0 s)", 0.9),
)
LOAD_S = 1.0  # the "models" take this long to load before the server says ready
FIRST_WINDOW_S = 1.5  # and the first window of keyframes this long (a first call costs more, docs/splat.md): the scan's
# "Starting the depth models" step lasts as long, which is longer than the viewer's second between two looks at the job
WINDOW_STEP_M = 0.4  # the camera moves this far ahead between one keyframe and the next, in the stand-in's own unit
FOCAL = 0.8  # of the picture's width
METRES_PER_UNIT = 1.0  # the metric stand-in's depth is the video's, in metres


def packs_folder() -> Path:
    return Path(os.environ["DAYCUBE_PACKS"])


def write_state(name: str, body: dict) -> None:
    """As the app writes it: to a file beside it, then renamed over it."""
    folder = packs_folder()
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f"{name}.state.tmp"
    temp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(temp, folder / f"{name}.state")


def launcher(path: Path, mode: str) -> None:
    """A file the API can start, which runs this script in ``mode`` with this Python (and its arguments after it)."""
    if sys.platform == "win32":
        path.write_text(f'@"{sys.executable}" "{Path(__file__).resolve()}" {mode} %*\r\n', encoding="utf-8")
    else:
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" {mode} "$@"\n', encoding="utf-8")
        path.chmod(0o755)


def interpreter_path(folder: Path) -> Path:
    return folder / "poses" / ("python.cmd" if sys.platform == "win32" else "python")


def prepare(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    app = folder / ("DayCube.cmd" if sys.platform == "win32" else "DayCube")
    launcher(app, "app")
    print(json.dumps({"app": str(app), "poses": str(interpreter_path(folder))}))


def install(name: str) -> None:
    folder = packs_folder()
    with (folder / "app-calls.jsonl").open("a", encoding="utf-8") as calls:
        calls.write(json.dumps(sys.argv[1:]) + "\n")
    log = folder / f"{name}.log"
    log.write_text("", encoding="utf-8")
    write_state(name, {"state": "installing", "at": int(time.time())})
    python = Path(os.environ["DAYCUBE_POSES_PYTHON"])
    for number, (line, seconds) in enumerate(INSTALL_STEPS):
        with log.open("a", encoding="utf-8") as out:
            out.write(line + "\n")
        if number == 0:  # uv makes the environment when it starts, long before it is done
            python.parent.mkdir(parents=True, exist_ok=True)
            launcher(python, "poses")
        time.sleep(seconds)
    write_state(name, {"state": "installed", "at": int(time.time())})


def serve(args: list[str]) -> None:
    """``poses.py --serve <folder> [model] [--warm <shapes>]``, as the API's ``warm.Depth`` starts it (this is run in place
    of ``poses.py``: its path is the first argument and is not used)."""
    import numpy as np

    folder = Path(args[args.index("--serve") + 1])
    time.sleep(LOAD_S)
    print(f"ready Stand-in GPU {LOAD_S} 0.1", flush=True)
    first_window = True
    for line in sys.stdin:
        kind, _, name = line.strip().partition(" ")
        pictures = np.load(folder / f"{name}.npy")
        count, height, width = pictures.shape[:3]
        if kind == "video" and count > 1 and first_window:
            first_window = False
            time.sleep(FIRST_WINDOW_S)
        h, w = max(height // 4, 2), max(width // 4, 2)
        rows = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
        depth = np.broadcast_to(6.0 - 3.0 * rows, (count, h, w)).astype(np.float32)  # near at the bottom, as a floor is
        if kind == "metric":
            answer = {"depth": depth * METRES_PER_UNIT * 300 / (FOCAL * w), "sky": np.zeros((count, h, w), np.float32)}
        else:
            w2c = np.tile(np.eye(4)[:3], (count, 1, 1))
            w2c[:, 2, 3] = -WINDOW_STEP_M * np.arange(count)  # the camera's z in the first one's frame: ahead, step by step
            f = FOCAL * w
            K = np.tile(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), (count, 1, 1))
            conf = 1.0 + np.random.default_rng(7).random((count, h, w)).astype(np.float32)
            answer = {"w2c": w2c, "K": K, "depth": depth, "conf": conf}
        np.savez(folder / f"{name}.npz", **answer)
        print(name, flush=True)


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "prepare":
        prepare(Path(rest[0]))
    elif mode == "app":
        sys.argv = [sys.argv[0], *rest]
        if rest[:1] == ["--install-pack"] and len(rest) > 1:
            install(rest[1])
    elif mode == "poses":
        serve(rest)
    else:
        raise SystemExit(f"unknown mode {mode}")
