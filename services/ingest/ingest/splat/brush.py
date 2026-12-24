"""Brush (github.com/ArthurBrussee/brush, Apache-2.0) trains the splats: a Rust trainer that reaches
the GPU through WebGPU (DX12 or Vulkan), so the RTX 5070 (Blackwell, sm_120) trains with no CUDA
toolkit and no compiler. gsplat's prebuilt Windows wheels stop at PyTorch 2.4 with CUDA 12.4, which
cannot run on sm_120.

The release is pinned by version and SHA-256 and unpacked once into a per-user tools folder
(``DAYCUBE_TOOLS``, else ``%LOCALAPPDATA%/DayCube/tools`` or ``~/.cache/daycube/tools``);
``DAYCUBE_BRUSH`` points at a Brush of your own instead. It runs headless (a dataset on the
command line opens no window), and its log says how far it is and how well it fits the frames it
holds out (PSNR).

**Flags.** Brush's README says only "run ``brush --help``" (which a box with no GPU cannot do), so the flags below are
Brush's own words, from its source at the tag ``v0.3.0`` (``crates/brush-process/src/config.rs``,
``crates/brush-dataset/src/config.rs`` and ``crates/brush-train/src/config.rs``): the help text and the default of each
flag ``train`` passes. None is guessed; ``tests/test_splat_job.py`` holds the list and checks every flag that is passed
against it.

- ``--total-steps``, "Total number of steps to train for." (30000)
- ``--max-splats``, "Max nr. of splats. This is an upper bound, but the actual final number of splats might be lower than
  this." (10000000)
- ``--growth-stop-iter``, "Period after which splat growth stops." (15000)
- ``--sh-degree``, "SH degree of splats." (3)
- ``--max-resolution``, "Max resolution of images to load." (1920)
- ``--eval-split-every``, "Create an eval dataset by selecting every nth image" (none). In the source it is the images
  whose index is a multiple of n, so the first image is held out, and ``ceil(images / n)`` of them are.
- ``--eval-every``, "Eval every this many steps." (1000); the source also evaluates at the last step, so the last
  "Eval iter" line is the finished splat's PSNR on the held-out images, averaged over them.
- ``--eval-save-to-disk``, "Save the rendered eval images to disk. Uses export-path for the file location." (false): the source
  writes each held-out picture's render as ``<export path>/eval_<step>/<the picture's stem>.png`` at every evaluation
  (``crates/brush-process/src/train_stream.rs:241-252``), which is what a score of our own is made from (``renders``).
- ``--export-every`` "Export every this many steps." (5000), ``--export-path`` "Location to put exported files." (the
  working folder) and ``--export-name`` "Filename of exported ply file".

Not passed, and why: ``--refine-every`` ("how often splats are replaced and densified. This should roughly be the number of
images it takes to properly cover your scene", 200) and the learning rates are Brush's own, since nothing measured on a
video scan says that others are better.
"""

from __future__ import annotations

import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "0.3.0"
RELEASES = {
    "Windows": (
        "brush-app-x86_64-pc-windows-msvc.zip",
        "b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6",
        "brush_app.exe",
    ),
    "Linux": (
        "brush-app-x86_64-unknown-linux-gnu.tar.xz",
        "4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20",
        "brush_app",
    ),
}
URL = "https://github.com/ArthurBrussee/brush/releases/download/v{version}/{asset}"

EVAL = re.compile(r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)")
REFINE = re.compile(r"Refine iter (\d+), (\d+) splats")
LOADED = re.compile(
    r"Loaded dataset with (\d+) training, (\d+) eval views"
)  # brush_cli's own line, when it has read the frames
STEP = re.compile(r"(\d+)/(\d+)")
STOP_POLL_S = 1.0  # how often a training is asked whether it is to stop (``train``'s ``stopped``): a dropped video waits no longer


def tools_dir() -> Path:
    if os.environ.get("DAYCUBE_TOOLS"):
        return Path(os.environ["DAYCUBE_TOOLS"])
    if platform.system() == "Windows" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "DayCube" / "tools"
    return Path.home() / ".cache" / "daycube" / "tools"


def locate() -> Path | None:
    """The Brush to run, if there is one yet."""
    own = os.environ.get("DAYCUBE_BRUSH")
    if own:
        return Path(own) if Path(own).is_file() else None
    release = RELEASES.get(platform.system())
    if release is None:
        return None
    found = list((tools_dir() / f"brush-{VERSION}").rglob(release[2]))
    return found[0] if found else None


def allowed() -> bool:
    """Whether scans may be trained without being asked: Brush is installed (the first
    ``daycube splat`` installs it), or ``DAYCUBE_SPLAT_TRAIN=1``. Nothing fetches it on its own."""
    return locate() is not None or os.environ.get("DAYCUBE_SPLAT_TRAIN") == "1"


def install(say: Callable[[str], None] = print) -> Path:
    """Download the pinned release, check its hash, unpack it; returns the executable."""
    found = locate()
    if found:
        return found
    system = platform.system()
    if system not in RELEASES:
        raise RuntimeError(f"No Brush release for {system}; set DAYCUBE_BRUSH to a Brush executable")
    asset, digest, exe = RELEASES[system]
    folder = tools_dir() / f"brush-{VERSION}"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / asset
    url = URL.format(version=VERSION, asset=asset)
    say(f"Downloading Brush {VERSION} ({url})")
    with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as out:  # noqa: S310 - pinned https URL
        shutil.copyfileobj(response, out, length=1 << 20)
    h = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        archive.unlink()
        raise RuntimeError(f"Brush download has SHA-256 {h.hexdigest()}, expected {digest}; not used")
    if asset.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
    else:
        with tarfile.open(archive) as t:
            t.extractall(folder, filter="data")
    archive.unlink()
    found = locate()
    if found is None:
        raise RuntimeError(f"{exe} not found in the Brush release")
    if system != "Windows":
        found.chmod(0o755)
    return found


class Stopped(Exception):
    """The training was ended because ``train``'s ``stopped`` said so: Brush's process is gone, and nothing it wrote is kept."""


@dataclass
class Progress:
    step: int = 0
    total: int = 0
    splats: int = 0
    psnr: list[tuple[int, float]] = field(default_factory=list)
    ssim: float | None = None
    seconds: float = 0.0
    lines: list[str] = field(default_factory=list)
    train_views: int | None = None  # the frames it trains on and the frames it holds out, as it says it has read them
    eval_views: int | None = None

    def read(self, line: str) -> None:
        if m := LOADED.search(line):
            self.train_views, self.eval_views = int(m[1]), int(m[2])
        if m := EVAL.search(line):
            self.psnr.append((int(m[1]), float(m[2])))
            self.ssim = float(m[3])
            self.step = max(self.step, int(m[1]))
        if m := REFINE.search(line):
            self.splats = int(m[2])
            # Brush 0.3.0 run headless prints no progress bar: its refine lines carry the step.
            self.step = max(self.step, int(m[1]) - 1)
            return
        if "INFO" in line:
            return  # log lines name files and sizes, not progress
        for m in STEP.finditer(line):
            done, total = int(m[1]), int(m[2])
            if total == self.total or (self.total == 0 and total >= 100):
                self.step, self.total = done, total


class Failed(RuntimeError):
    """Brush ended with an error, or without its splat: ``progress`` is how far it got (its steps, its held-out evaluations and
    its last lines), for a caller that answers an early failure differently from a late one (``run``'s masks)."""

    def __init__(self, message: str, progress: Progress) -> None:
        super().__init__(message)
        self.progress = progress


def arguments(dataset: str, export: str, *, steps: int, max_resolution: int, eval_every_n_frames: int, sh_degree: int,
              max_splats: int, growth_stop_iter: int | None = None, save_renders: bool = False) -> list[str]:  # fmt: skip
    """What Brush is given after its own name (the module's docstring), for a training of the folder ``dataset`` into the folder
    ``export``: ``train``'s, and those of a benchmark that runs Brush by itself."""
    args = [
        dataset,
        "--total-steps", str(steps),
        "--max-resolution", str(max_resolution),
        "--sh-degree", str(sh_degree),
        "--max-splats", str(max_splats),
        "--eval-split-every", str(eval_every_n_frames),
        "--eval-every", str(max(1000, steps // 10)),
        "--export-every", str(steps),
        "--export-path", export,
        "--export-name", "splat.ply",
    ]  # fmt: skip
    if growth_stop_iter is not None:
        args += ["--growth-stop-iter", str(growth_stop_iter)]
    if save_renders:
        args += ["--eval-save-to-disk"]
    return args


def train(
    dataset: Path,
    export: Path,
    *,
    steps: int = 30_000,
    max_resolution: int = 1440,
    eval_every_n_frames: int = 25,
    sh_degree: int = 3,
    max_splats: int = 4_000_000,
    growth_stop_iter: int | None = None,
    save_renders: bool = False,
    log: Path | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    timeout_s: float = 6 * 3600,
    stopped: Callable[[], bool] | None = None,
) -> Progress:
    """Train on ``dataset`` (its transforms.json) and write ``export/splat.ply``. ``growth_stop_iter`` is the step after
    which splats stop growing (Brush's own, 15000 of its 30000, where None). With ``save_renders`` the held-out pictures' renders of
    the last evaluation are kept in the export (``renders``). ``stopped()`` is asked every ``STOP_POLL_S``
    seconds from a thread of its own; once it says so Brush's process is ended and ``Stopped`` is raised (nothing is kept).
    ``Failed`` where Brush exits with an error or without its splat. A ``masks/`` folder beside the dataset's pictures is Brush's
    own to read (``dataset``'s docstring): nothing is passed for it."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Brush timeout must be finite and positive")
    exe = install()
    export.mkdir(parents=True, exist_ok=True)
    args = [str(exe), *arguments(str(dataset), str(export.resolve()), steps=steps, max_resolution=max_resolution,
                                 eval_every_n_frames=eval_every_n_frames, sh_degree=sh_degree, max_splats=max_splats,
                                 growth_stop_iter=growth_stop_iter, save_renders=save_renders)]  # fmt: skip
    env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "info")}
    progress = Progress(total=steps)
    started = time.monotonic()
    stream = log.open("w", encoding="utf-8") if log else None

    def read_line(raw: bytes) -> None:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            return
        progress.read(line)
        if stream and not STEP.fullmatch(line) and "load_scene_img" not in line:
            stream.write(line[:2000] + "\n")
        progress.lines.append(line[:2000])
        del progress.lines[:-40]

    try:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=str(export)) as proc:
            assert proc.stdout is not None
            expired = threading.Event()

            def stop_overdue() -> None:
                if proc.poll() is None:
                    expired.set()
                    with suppress(ProcessLookupError):
                        proc.kill()

            watchdog = threading.Timer(timeout_s, stop_overdue)
            watchdog.daemon = True
            halted, finished = threading.Event(), threading.Event()

            def watch_for_stop() -> None:
                while not finished.wait(STOP_POLL_S):
                    if stopped is not None and stopped():
                        halted.set()
                        with suppress(ProcessLookupError):
                            proc.kill()
                        return

            watcher = threading.Thread(target=watch_for_stop, name="brush-stop", daemon=True)
            try:
                watchdog.start()
                if stopped is not None:
                    watcher.start()
                buffer = b""
                last = 0.0
                while chunk := proc.stdout.read1(65536):
                    buffer += chunk
                    # Progress bars redraw with carriage returns: either ends a line.
                    *done, buffer = re.split(rb"[\r\n]", buffer)
                    for raw in done:
                        read_line(raw)
                    # A broken trainer must not retain an unlimited unterminated line.
                    buffer = buffer[-(128 << 10) :]
                    now = time.monotonic()
                    if on_progress and now - last > 5:
                        progress.seconds = now - started
                        on_progress(progress)
                        last = now
                read_line(buffer)
                code = proc.wait()
                if halted.is_set():
                    raise Stopped("asked to stop")
                if expired.is_set():
                    raise RuntimeError(f"Brush ran past {timeout_s:g} s; stopped")
            finally:
                finished.set()
                watchdog.cancel()
                if proc.poll() is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                proc.wait(timeout=5)
                if watchdog.ident is not None:
                    watchdog.join(timeout=1)
                if watcher.ident is not None:
                    watcher.join(timeout=STOP_POLL_S + 1)
    finally:
        if stream:
            stream.close()
    progress.seconds = time.monotonic() - started
    if code != 0 or not (export / "splat.ply").is_file():
        tail = "\n".join(progress.lines[-12:])
        raise Failed(f"Brush exited with {code} and no splat.ply:\n{tail}", progress)
    for folder in export.glob("eval_*"):
        if folder != renders(export, steps):  # an earlier evaluation's
            shutil.rmtree(folder, ignore_errors=True)
    return progress


def renders(export: Path, steps: int) -> Path:
    """The folder of ``export`` where a training of ``steps`` steps with ``save_renders`` leaves its last evaluation's pictures."""
    return export / f"eval_{steps}"
