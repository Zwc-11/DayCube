"""The replay of a scan's track (docs/scan-replay.md): what the viewer needs, beside the track itself, to draw the photographs near the playing time
from a camera beside the phone's path. No model and no training: numpy and ffmpeg, about an eighth of a second a frame on two cores.

The track (``videoscan.track``) has each picture, its depth, its camera and a mask of what moves. The replay adds, for a coarse grid of each
frame's depth (``GRID`` samples on the long side), what one frame alone cannot say:

- **Far depth.** The track leaves depth past the capture's reach out (0). Its two nearest keyframes have it: their maps are carried into the
  frame's camera, and what is still unknown takes the nearest known sample's. Such a sample is not ``MEASURED``.
- **Votes.** A sample is ``CONFIRMED`` when more of its neighbours in time (two before, two after, within ``VOTE_S``) agree with it, in depth and
  in colour, than see through it. A nearer surface abstains; a farther one says that the space is empty. A mover is never confirmed.
- **Pieces.** What moves, on a plane a piece and cut out at the photograph's own size (``splat.pieces``); behind it, the still world's depth goes on from its surroundings.

It is a folder ``replay/<revision>/``, listed in ``scene.json``'s ``replay``: PNG pages, a frame's two tiles side by side (the still world, the pieces), in frame order, ``COLUMNS`` frames to a
row and ``rows`` rows to a page at most, so that no page is taller than ``PAGE_PX``; and ``matte/NNNNNN.png``, how much of each pixel of a photograph is a piece's. A tile's red and green are the
depth along the camera's axis in millimetres (red the high byte), blue the flags. The folder is written whole and named by its content before the entry points to it, and the one before goes after
that. The pictures and the cameras are the track's own: the entry has the hash of the ``frames.json`` it was made from (``track``), and a replay of another track is not used. A replay that could not be
made leaves ``{"track": ..., "failed": true}``: it is not tried again for that track.

Only a track whose frames say whether their cameras were put right (``refined``, true or false: ``videoscan.track.entry``) has one: a track of before replays says neither, and that scan's Live stays as it is.
Where they could not be put right the replay is less good, and still better than Live without it (docs/scan-replay.md, "Cameras that were not put right"). A long track is worked on ``STRETCH`` frames at a
time, with those within ``MARGIN_S`` of them, so that the memory it takes does not grow with the video.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .. import holds
from ..moments.media import executable
from ..vault import Vault, read_json
from ..videoscan import movers, track
from . import pieces

KEY = FOLDER = "replay"  # ``scene.json``'s entry, and the moment's folder
VERSION = 1
MATTES = "matte"  # the mattes' folder in the replay's
GRID = 252  # samples on the grid's long side: as many as the track's depth has (504 of the model's, every other)
COLUMNS = 4  # frames in a row of a page
PAGE_PX = 2048  # a page's height at most: the largest texture that WebGL 2 promises, and a tenth of a minute's frames to load at once
MEASURED, CONFIRMED, MOVER, BEHIND = (
    1,
    2,
    4,
    8,
)  # the blue channel's flags; ``BEHIND``: what a piece hides, at its surroundings' depth
MOST_MM = 65535  # what two bytes hold
VOTE_S = 2.0  # neighbours farther in time than this have no vote (an earlier experiment's)
VOTERS = 2  # ... and at most this many on each side
NEAR_M = 0.2  # nothing nearer is a surface (an earlier experiment's)
SAME_M, SAME_SHARE = 0.05, 0.055  # two depths agree within 5 cm and 5.5 % (an earlier experiment's)
SAME_COLOUR = 96  # of 765, the three channels' differences together: under it two samples are one surface's (an earlier experiment's)
STRETCH = 128  # frames worked on at once, or the next whole number of pages. Chosen for the memory: about 300 MB
MARGIN_S = (
    pieces.STEADY_S + 0.5
)  # frames this near a stretch are worked on with it: what steadies its pieces and votes on its samples, and a little to follow the pieces in
CHUNK = 32  # photographs decoded, or mattes encoded, by one FFmpeg
Tick = Callable[[], None]  # called between two frames: what it raises ends the work
_making = threading.Lock()  # one replay at a time: two viewers may ask for the same


def grid_size(width: int, height: int) -> tuple[int, int]:
    """The grid (columns, rows) of a picture ``width`` x ``height``."""
    scale = min(1.0, GRID / max(width, height))
    return max(2, round(width * scale)), max(2, round(height * scale))


def nearest(maps: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``maps`` (n, h, w) at ``size`` (columns, rows), each sample the one its centre falls in."""
    h, w = maps.shape[1:]
    rows = ((np.arange(size[1]) + 0.5) * h / size[1]).astype(int)
    columns = ((np.arange(size[0]) + 0.5) * w / size[0]).astype(int)
    return maps[:, rows[:, None], columns]


def lens(K: np.ndarray, picture: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """fx, fy, cx, cy at the grid's ``size`` of the intrinsics ``K`` at the ``picture``'s."""
    sx, sy = size[0] / picture[0], size[1] / picture[1]
    return np.array([K[0][0] * sx, K[1][1] * sy, K[0][2] * sx, K[1][2] * sy])


def lift(depth: np.ndarray, k: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """The world point of each sample of ``depth`` (h, w), (h, w, 3)."""
    h, w = depth.shape
    x, y = np.arange(w) + 0.5, (np.arange(h) + 0.5)[:, None]
    camera = np.stack([(x - k[2]) / k[0] * depth, (y - k[3]) / k[1] * depth, depth], -1)
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def look(points: np.ndarray, k: np.ndarray, c2w: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """Where ``points`` fall in a camera: depth, row, column, and whether they are in the picture."""
    local = (points - c2w[:3, 3]) @ c2w[:3, :3]
    z = local[..., 2]
    ahead = np.maximum(z, 1e-6)
    column = np.floor(local[..., 0] / ahead * k[0] + k[2])
    row = np.floor(local[..., 1] / ahead * k[1] + k[3])
    inside = (z > NEAR_M) & (column >= 0) & (column < size[0]) & (row >= 0) & (row < size[1])
    clip = lambda a, most: np.clip(np.nan_to_num(a), 0, most - 1).astype(int)  # noqa: E731
    return z, clip(row, size[1]), clip(column, size[0]), inside


def carried(points: np.ndarray, k: np.ndarray, c2w: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The depth map (rows, columns) that ``points`` give a camera, the nearest of those in a sample; 0 where there is none."""
    z, row, column, inside = look(points, k, c2w, size)
    out = np.full(size[0] * size[1], np.inf, np.float32)
    np.minimum.at(out, (row * size[0] + column)[inside], z[inside])
    return np.where(np.isfinite(out), out, 0).reshape(size[1], size[0])


def spread(depth: np.ndarray) -> np.ndarray:
    """``depth`` (h, w) with each unknown sample (0) given the mean of its known neighbours, again and again from the known ones outward."""
    out = depth.astype(np.float32).copy()
    if not (out > 0).any():
        return out
    while (hole := out <= 0).any():
        padded = np.pad(out, 1)
        around = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        count = (around > 0).sum(0)
        out = np.where(hole & (count > 0), around.sum(0) / np.maximum(count, 1), out)
    return out


def votes(depth: np.ndarray, rgb: np.ndarray, moving: np.ndarray, known: np.ndarray, k: np.ndarray, c2w: np.ndarray, t: np.ndarray, tick: Tick) -> np.ndarray:  # fmt: skip
    """Which samples (n, h, w) are confirmed: see the module's docstring."""
    n, h, w = depth.shape
    out = np.zeros(depth.shape, bool)
    for i in range(n):
        tick()
        points, balance = lift(depth[i], k[i], c2w[i]), np.zeros((h, w), np.int8)
        for j in range(max(0, i - VOTERS), min(n, i + VOTERS + 1)):
            if j == i or abs(t[i] - t[j]) > VOTE_S:
                continue
            z, row, column, inside = look(points, k[j], c2w[j], (w, h))
            there = depth[j][row, column]
            inside &= known[j][row, column] & ~moving[j][row, column]
            within = SAME_M + SAME_SHARE * z
            alike = np.abs(rgb[j][row, column].astype(np.int16) - rgb[i]).sum(-1) <= SAME_COLOUR
            balance += (inside & (np.abs(there - z) <= within) & alike).astype(np.int8)
            balance -= (inside & (there > z + within)).astype(np.int8)
        out[i] = (balance > 0) & known[i] & ~moving[i]
    return out


def ffmpeg(*said: str, given: bytes, folder: Path | None = None) -> bytes:
    """What FFmpeg writes to its output, given ``given`` as its input. Files are named from ``folder``, where it runs: FFmpeg reads a % in a file's
    path as a pattern, and a quote in a list as its end."""
    command = [executable("ffmpeg"), "-nostdin", "-v", "error", *said]
    return subprocess.run(command, input=given, stdout=subprocess.PIPE, check=True, cwd=folder).stdout


def pictures(folder: Path, files: list[str], size: tuple[int, int], pix_fmt: str = "rgb24") -> Iterator[np.ndarray]:
    """The track's pictures (JPEG) at ``size`` (width, height), one after the other, decoded ``CHUNK`` together: RGB (h, w, 3), or grey (h, w)."""
    shape = (size[1], size[0], 3) if pix_fmt == "rgb24" else (size[1], size[0])
    for a in range(0, len(files), CHUNK):
        some = files[a : a + CHUNK]
        raw = ffmpeg(
            "-f", "image2pipe", "-c:v", "mjpeg", "-i", "pipe:0", "-fps_mode", "passthrough", "-vf", f"scale={size[0]}:{size[1]}:flags=area",
            "-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1", given=b"".join((folder / f).read_bytes() for f in some),
        )  # fmt: skip
        if len(raw) != len(some) * int(np.prod(shape)):
            raise RuntimeError(f"a picture of {some[0]} to {some[-1]} did not decode")
        yield from np.frombuffer(raw, np.uint8).reshape(len(some), *shape)


def read_track(moment: Path) -> tuple[dict[str, Any], str]:
    """The moment's ``frames.json`` and its hash."""
    raw = (moment / track.STAGE / "frames.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:32]


class Keyframes(NamedTuple):
    """The capture's keyframes at the grid's size."""

    t: np.ndarray
    depth: np.ndarray
    k: np.ndarray
    c2w: np.ndarray
    reach_m: float

    def points(self, j: int) -> np.ndarray:
        """The world points that keyframe ``j`` has a depth for."""
        return lift(self.depth[j], self.k[j], self.c2w[j])[self.depth[j] > NEAR_M]


def keyframes(moment: Path, size: tuple[int, int]) -> Keyframes:
    world = track.read_world(moment / "capture")
    picture = world.depth.shape[2], world.depth.shape[1]
    k = np.stack([lens(K, picture, size) for K in world.K])
    return Keyframes(world.t, nearest(world.depth, size), k, world.c2w, world.reach_m)


def fill(depth: np.ndarray, past: np.ndarray, keys: Keyframes, k: np.ndarray, c2w: np.ndarray, t: np.ndarray, tick: Tick) -> None:  # fmt: skip
    """Gives each unknown sample (0) of the frames' ``depth`` (n, h, w) one, in place: where it is ``past`` the capture's reach the two nearest keyframes', then its surroundings'."""
    size = depth.shape[2], depth.shape[1]
    for i in range(len(depth)):
        tick()
        for j in np.argsort(np.abs(keys.t - t[i]))[:2] if past[i].any() else []:
            seen = carried(keys.points(j), k[i], c2w[i], size)
            hole = past[i] & (depth[i] <= 0) & (seen >= keys.reach_m)  # what is nearer the track would have
            depth[i][hole] = seen[hole]
        depth[i] = spread(depth[i])


def grids(moment: Path, frames: list[dict[str, Any]], keys: Keyframes, tick: Tick) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The still world of each of ``frames``: its depth in metres, unknown nowhere (n, h, w), and its flags; its pieces' planes (0 where there is none);
    and which samples are the pieces' own."""
    folder = moment / track.STAGE
    picture = frames[0]["image"]["w"], frames[0]["image"]["h"]
    size = grid_size(*picture)

    def read(frame: dict[str, Any], part: str, kind: str) -> np.ndarray:
        whole = np.fromfile(folder / frame[part]["file"], kind).reshape(1, frame[part]["h"], frame[part]["w"])
        return nearest(whole, size)[0]

    depth = np.stack([np.nan_to_num(read(f, "depth", "<f2").astype(np.float32)) for f in frames])
    t = np.array([f["t"] for f in frames])
    moving = np.stack([read(f, "mask", "u1") > 0 for f in frames])
    cuts = []
    for frame, metres, moves in zip(frames, depth, moving, strict=True):
        tick()
        cuts.append(pieces.cut(metres, moves, read(frame, "ids", "u1") if frame.get("ids") else None))
    flat, own = np.stack(pieces.steadied(cuts, t)), np.stack([c.own for c in cuts])
    loose = moving & (flat == 0)  # it moves and has no plane: the photograph's own depth is kept
    covered = np.stack([movers.grow(o, 1) for o in own])
    past = (depth <= NEAR_M) & ~covered
    known = ~past & ~covered
    depth[~known] = 0
    c2w = np.array([f["c2w"] for f in frames])
    k = np.stack([lens(f["K"], picture, size) for f in frames])
    fill(depth, past, keys, k, c2w, t, tick)
    small = np.stack(list(pictures(folder, [f["image"]["file"] for f in frames], size)))
    agreed = votes(depth, small, covered | loose, known, k, c2w, t, tick)
    flags = MEASURED * known + CONFIRMED * agreed + MOVER * loose + BEHIND * covered
    return depth, flags.astype(np.uint8), flat, own


def write_page(target: Path, still: np.ndarray, flags: np.ndarray, flat: np.ndarray) -> None:
    """The tiles of the frames' ``still`` depth and its ``flags``, each beside the frame's pieces' planes ``flat`` (n, h, w), as one PNG."""
    n, h, w = still.shape
    page = np.zeros((-(-n // COLUMNS) * h, 2 * COLUMNS * w, 3), np.uint8)
    for i in range(n):
        y, x = i // COLUMNS * h, i % COLUMNS * 2 * w
        for depth, blue, at in ((still[i], flags[i], x), (flat[i], MOVER * (flat[i] > 0), x + w)):
            mm = np.clip(np.round(depth * 1000), 0, MOST_MM).astype(np.uint16)
            page[y : y + h, at : at + w] = np.stack([mm >> 8, mm & 255, blue], -1)
    ffmpeg(
        "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{page.shape[1]}x{page.shape[0]}", "-i", "pipe:0", "-frames:v", "1", target.name,
        given=page.tobytes(), folder=target.parent,
    )  # fmt: skip


def write_mattes(folder: Path, first: int, moment: Path, frames: list[dict[str, Any]], own: np.ndarray, tick: Tick) -> None:  # fmt: skip
    """``folder/NNNNNN.png`` from ``first`` on: how much of each pixel of each of the ``frames``' photographs is a piece's, 0 to 255 (``pieces.matte``)."""
    size = frames[0]["image"]["w"], frames[0]["image"]["h"]
    greys = pictures(moment / track.STAGE, [f["image"]["file"] for f in frames], size, "gray")
    made: list[np.ndarray] = []
    for n, (grey, mine) in enumerate(zip(greys, own, strict=True), first + 1):
        tick()
        soft = pieces.matte(grey.astype(np.float32) / 255, mine) if mine.any() else np.zeros(grey.shape)
        made.append(np.round(255 * soft).astype(np.uint8))
        if len(made) == CHUNK or n == first + len(frames):
            ffmpeg(
                "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size[0]}x{size[1]}", "-i", "pipe:0", "-start_number", str(n - len(made)), "%06d.png",
                given=b"".join(m.tobytes() for m in made), folder=folder,
            )  # fmt: skip
            made.clear()


def stretches(t: np.ndarray, page: int) -> list[tuple[int, int, int, int]]:
    """The frames worked on at once, for frames at ``t`` and ``page`` frames to a page: first, the first and last (exclusive) that are kept, and last."""
    step = -(-STRETCH // page) * page
    found = []
    for a in range(0, len(t), step):
        b = min(a + step, len(t))
        first = min(max(0, a - VOTERS), int(np.searchsorted(t, t[a] - MARGIN_S)))
        last = max(min(len(t), b + VOTERS), int(np.searchsorted(t, t[b - 1] + MARGIN_S, side="right")))
        found.append((first, a, b, last))
    return found


def build(moment: Path, between: Callable[[int, int], None] = lambda done, total: None) -> dict[str, Any]:
    """Make the replay of ``moment``'s track; returns ``scene.json``'s entry for it. ``between`` is told, between two frames, how many are done of all;
    what it raises ends the work and leaves nothing of it."""
    started = time.monotonic()
    listed, made_from = read_track(moment)
    frames = listed["frames"]
    if len(frames) < 2:
        raise ValueError("a replay needs two frames")
    width, height = size = grid_size(frames[0]["image"]["w"], frames[0]["image"]["h"])
    rows = max(1, PAGE_PX // height)
    parts = stretches(np.array([f["t"] for f in frames]), rows * COLUMNS)
    steps = sum(
        3 * (last - first) + b - a for first, a, b, last in parts
    )  # three rounds of each stretch, and its mattes
    done = itertools.count(1)
    tick = lambda: between(len(frames) * next(done) // steps, len(frames))  # noqa: E731
    keys = keyframes(moment, size)
    root = moment / FOLDER
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp:
        new = Path(tmp)
        (new / MATTES).mkdir()
        names: list[str] = []
        for first, a, b, last in parts:
            still, flags, flat, own = (x[a - first : b - first] for x in grids(moment, frames[first:last], keys, tick))
            for c in range(0, b - a, rows * COLUMNS):
                names.append(f"grid{len(names):03d}.png")
                write_page(new / names[-1], *(x[c : c + rows * COLUMNS] for x in (still, flags, flat)))
            write_mattes(new / MATTES, a, moment, frames[a:b], own, tick)
        mattes = sorted((new / MATTES).iterdir())
        if len(mattes) != len(frames):
            raise RuntimeError("the mattes were not written")
        digest = hashlib.sha256(made_from.encode())
        for path in [*(new / name for name in names), *mattes]:
            digest.update(path.read_bytes())
        revision = digest.hexdigest()[:32]
        target = root / revision
        (target / MATTES).mkdir(parents=True, exist_ok=True)
        for path in [*(new / name for name in names), *mattes]:
            path.replace(target / path.relative_to(new))
    return {
        "version": VERSION, "track": made_from, "width": width, "height": height, "columns": COLUMNS, "rows": rows, "frames": len(frames),
        "pages": [f"{FOLDER}/{revision}/{name}" for name in names],
        "mattes": f"{FOLDER}/{revision}/{MATTES}",
        "bytes": sum(path.stat().st_size for path in target.rglob("*.png")), "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip


def wanted(moment: Path) -> bool:
    """Whether ``moment`` has a track that is replayed: one whose frames say whether their cameras were put right, either way, and the capture it was made from."""
    try:
        frames = read_track(moment)[0]["frames"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return any("refined" in f for f in frames) and (moment / "capture" / "capture.json").is_file()


def tidy(moment: Path, entry: dict[str, Any]) -> None:
    """Remove the replays of ``moment`` that ``entry``, now in its ``scene.json``, is not of, and what a run that was cut off left."""
    kept = {Path(page).parts[1] for page in entry.get("pages", [])}
    for old in (moment / FOLDER).glob("*/"):
        if old.name not in kept:
            shutil.rmtree(old, ignore_errors=True)


def make(
    vault: Vault,
    moment: Path,
    say: Callable[[str], None] = print,
    *,
    step: Callable[[int, int], None] = lambda done, total: None,
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any] | None:
    """The replay of ``moment``: the one it has, if it is of the track as it is now, else made. None where it has none (``wanted``) or it could not be made, which is
    said in one line and not tried again for the same track: the scan's Live is then what it was. ``step`` is told the frames done of all. Raises ``track.Stopped`` when
    ``stopped`` says so between two frames, and ``holds.Deleted`` for a recording that is deleted; neither leaves anything."""
    from .run import write_scene

    with holds.working(moment) as unwanted, _making:

        def between(done: int, total: int) -> None:
            if unwanted():
                raise holds.Deleted
            if stopped():
                raise track.Stopped
            step(done, total)

        if not wanted(moment):
            return None
        of = read_track(moment)[1]
        entry = read_json(moment / "scene.json").get(KEY)
        if entry and entry.get("track") == of:
            if entry.get("failed"):
                return None
            if all((moment / page).is_file() for page in entry["pages"]):
                return entry
        try:
            entry = build(moment, between)
        except (track.Stopped, holds.Deleted):
            raise
        except Exception as error:
            write_scene(vault, moment, {"track": of, "failed": True}, KEY)
            say(f"No replay for {moment.name} ({type(error).__name__}: {error}); its Live is as it was")
            return None
        write_scene(vault, moment, entry, KEY)
        tidy(moment, entry)
    say(f"Replay for {moment.name}: {entry['bytes'] / 1e6:.1f} MB in {entry['seconds']} s")
    return entry
