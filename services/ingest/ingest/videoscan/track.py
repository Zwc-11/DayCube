"""The track: every frame of a scanned video at ``LIVE_FPS``, with depth and a camera in the scan's own world.

The memory layer of a scan (the fused points and mesh, ``ingest.splat``) is the world with what moved taken out of
it. The track is the other layer: the video as it was, a frame at a time, each with its picture, its depth in
metres, its camera in the same world and a mask of what moves in it. A viewer that plays the video draws the frame
at its current time, and the few before it for a short history, in the world's own frame.

**Where each frame's pose comes from.** The scan's keyframes have theirs (``odometry.csv`` of the capture, which is
what ``splat/cameras.json`` is made from, so a track frame at a keyframe's time *is* that keyframe: its pose, its
settled depth and its mask are the capture's). The pictures between them are put through the pose model in windows
as the scan's were (``join.solve``): a window holds the two keyframes around a stretch and up to ``CHUNK`` of the
pictures between them (or, before the first keyframe and after the last, the two nearest), and is laid on the world
through those two, as ``join.join`` lays a window on the one before through the keyframes they share: the scale
from the ratio of the depths each gives the same pixels, then the rotation and place from the cameras
(``lay``). The window's other pictures come out in metres, in the world's frame.

**What moves** in a picture is what the keyframes, at least ``movers.MOVER_GAP_S`` away, look straight through
(``movers.mover_mask``) and the people the person model finds in it (``people``), standing still or not: the keyframes'
own masks are the capture's, which are that union already. Where the capture says it was made without the person model
(``people: null``) the track does not use it either, so that the masks of its frames agree with those of the keyframes
and of the memory layer; a model that fails in the middle is said in one line, and the rest of the frames have the
free-space masks alone.

**Files**, in the folder ``build`` is given (``moments/<id>/track/``), the ``Live`` folder of ``live.py`` with a
mask and a stage of its own (docs/live.md, "The track"):

- ``fNNNNNN.jpg``: the picture, ``keyframes.SIDE`` px on the long side; ``fNNNNNN.f16``: its depth in metres along the
  camera's z (little-endian float16, row-major, at most ``LIVE_DEPTH_W`` columns, 0 where unknown or past the capture's
  reach); ``fNNNNNN.u8``: one byte a pixel at the depth's size, 1 where something moves;
- ``frames.json``: ``{version, stage: "track", fps, history_s, frames: [...]}`` (``entry``), written after every window,
  so that a track that was stopped has a prefix of the video in it, and the next ``build`` goes on from there when it
  runs at the same ``fps`` and picture size, else starts over.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..items.store import jpeg
from ..splat import dataset
from ..vault import atomic_text
from . import join, keyframes, movers, people, settle
from .keyframes import SIDE
from .live import FILE, thin, thin_step
from .run import SCAN_FPS, Step, no_step

# The reference's temporal fusion runs at 10 Hz (its panel: 228 frames at 10 Hz). On an RTX 5070 one depth call
# took 0.043 s (request 74), so a 23.5 s video is 235 frames, about 70 windows, and about 10 s of depth.
LIVE_FPS = 10
# On a processor a window of 6 pictures takes about 25 s (request 65): 10 frames a second would add about 25 minutes to
# a 23 s video, 2 a second about 5.
LIVE_FPS_CPU = 2
# The reference's temporal-fusion slider: "now plus the last 3 s". The viewer offers 0 to this.
HISTORY_S = 3.0
VERSION, STAGE = 1, "track"
CHUNK = join.WINDOW - 2  # pictures between two keyframes that one window holds: it holds ``join.WINDOW`` with them
SAME_S = 1e-5  # two times this close are one (the capture writes its times to 6 decimals)


class Stopped(Exception):
    """``stopped()`` said so between two windows: what was written is kept (``frames.json`` lists it)."""


@dataclass
class World:
    """The scan's keyframes as its capture holds them."""

    t: np.ndarray  # (n,) seconds into the video
    c2w: np.ndarray  # (n, 4, 4) camera to world, OpenCV axes: the frame of ``splat/cameras.json``
    K: np.ndarray  # (n, 3, 3) at the maps' size, the principal point counted from a pixel's corner (a model's)
    depth: np.ndarray  # (n, h, w) metres, along the camera's z
    trust: np.ndarray  # (n, h, w) 0, 1 or 2: ``settle.settle``
    moving: np.ndarray  # (n, h, w) bool: ``movers``, with the people where the scan found them
    reach_m: float  # how far the capture's depth is trusted
    people: dict | None = (
        None  # ``capture.json``'s ``people`` (the person model that found them): None where it had none
    )

    def scene(self) -> dict[str, np.ndarray]:
        return {"depth": self.depth, "K": self.K, "c2w": self.c2w}


def read_world(capture: Path) -> World:
    """The keyframes of a depth model's capture folder (``capture.write``, kept in the moment by the importer)."""
    meta = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    (width, height), (mw, mh) = meta["video"], meta["depth"]
    odo = dataset.read_odometry(capture, width, height)
    seconds = np.loadtxt(capture / "odometry.csv", delimiter=",", skiprows=1, usecols=0, ndmin=1)  # not from the first
    c2w = odo.c2w.copy()
    c2w[:, :3, 1:3] *= -1  # OpenGL, as ``read_odometry`` gives it, to the OpenCV axes the capture was written in
    sx, sy = mw / width, mh / height  # the inverse of ``capture.intrinsics``
    K = np.zeros((len(c2w), 3, 3))
    K[:, 0, 0], K[:, 1, 1] = odo.K[:, 0] * sx, odo.K[:, 1] * sy
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = (odo.K[:, 2] + 0.5) * sx, (odo.K[:, 3] + 0.5) * sy, 1.0
    frames = [int(f) for f in odo.frame]
    maps = lambda name, fmt, dtype: dataset.read_maps([capture / name / f"{f:06d}.png" for f in frames], fmt, dtype)  # noqa: E731
    moving = dataset.read_movers(capture, frames, (mh, mw))
    return World(
        seconds[: len(c2w)], c2w, K, (maps("depth", "gray16le", "<u2") / 1000.0).astype(np.float32),
        maps("confidence", "gray", "u1"), np.zeros((len(c2w), mh, mw), bool) if moving is None else moving,
        float(meta["reach_m"]), meta.get("people"),
    )  # fmt: skip


def key_at(t: float, keys: np.ndarray) -> int | None:
    """The keyframe at second ``t`` (within ``SAME_S``), or None."""
    k = int(np.searchsorted(keys, t - SAME_S))
    return k if k < len(keys) and abs(keys[k] - t) <= SAME_S else None


def stretch(t: float, keys: np.ndarray) -> int:
    """The first of the two keyframes a window for a picture at ``t`` is laid through: the one before it, the first
    two for a picture before them all, the last two for one after."""
    return int(np.clip(np.searchsorted(keys, t, side="right") - 1, 0, len(keys) - 2))


def count_windows(frames: range, fps: float, keys: np.ndarray) -> int:
    """How many windows ``build`` makes of the pictures numbered ``frames``: a window to a stretch (or to ``CHUNK``
    of its pictures), and a keyframe ends the pictures before it."""
    count, held, current = 0, 0, -1
    for n in frames:
        if key_at(n / fps, keys) is not None:
            count, held = count + (1 if held else 0), 0
            continue
        s = stretch(n / fps, keys)
        if held and (s != current or held == CHUNK):
            count, held = count + 1, 0
        held, current = held + 1, s
    return count + (1 if held else 0)


def lay(window: dict, mine: tuple[int, int], world: World, theirs: tuple[int, int]) -> dict:
    """``window`` (``join.solve``'s answer: cameras, intrinsics, depth, confidence, in its own frame and unit) laid
    on the world through its two pictures ``mine`` that are the world's keyframes ``theirs``: the scale from the median,
    over their pixels, of the ratio of the world's depth to the window's (where the capture trusts its own and the
    window is confident and away from silhouettes), then the rotation and place that carry the window's two cameras
    onto the world's. Raises RuntimeError when the two share no such pixel."""
    ratios = [
        join.depth_ratios(window["depth"][m], window["conf"][m], np.where(world.trust[k] > 0, world.depth[k], 0.0))
        for m, k in zip(mine, theirs, strict=True)
    ]  # fmt: skip
    ratios = np.concatenate(ratios)
    if not len(ratios):
        raise RuntimeError("a window of the video could not be laid on its world: its keyframes share no depth")
    scaled = join.move(window, float(np.exp(np.median(ratios))), np.eye(3), np.zeros(3))
    R, t = join.rigid_between(scaled["c2w"][list(mine)], world.c2w[list(theirs)])
    return join.move(scaled, 1.0, R, t)


def entry(key: str, n: int, fps: float, keyframe: bool, K: np.ndarray, c2w: np.ndarray, picture: tuple[int, int],
          depth: tuple[int, int]) -> dict:  # fmt: skip
    """One frame of ``frames.json``. ``K`` and ``depth``'s size are at the picture's: (width, height) tuples."""
    if not (np.isfinite(K).all() and np.isfinite(c2w).all()):
        raise ValueError(f"{key}: its camera is not a finite number")
    return {
        "key": key, "index": n, "t": round(n / fps, 6), "keyframe": keyframe,
        "K": K.tolist(), "c2w": c2w.tolist(),
        "image": {"file": f"{key}.jpg", "w": picture[0], "h": picture[1]},
        "depth": {"file": f"{key}.f16", "w": depth[0], "h": depth[1]},
        "mask": {"file": f"{key}.u8", "w": depth[0], "h": depth[1]},
    }  # fmt: skip


def read_partial(out: Path, fps: float, size: tuple[int, int]) -> list[dict]:
    """The frames an earlier ``build`` left in ``out`` (a prefix of the video's, every file there) when it ran at
    this ``fps`` and picture ``size``; else ``out`` is emptied and there are none."""
    try:
        listed = json.loads((out / FILE).read_text(encoding="utf-8"))
        frames = listed["frames"]
        ok = (listed["version"], listed["stage"], listed["fps"]) == (VERSION, STAGE, fps) and all(
            f["index"] == k and (f["image"]["w"], f["image"]["h"]) == size
            and all((out / f[part]["file"]).is_file() for part in ("image", "depth", "mask"))
            for k, f in enumerate(frames)
        )  # fmt: skip
    except (OSError, ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        shutil.rmtree(out, ignore_errors=True)
        return []
    return frames


def build(
    capture: Path,
    video: Path,
    out: Path,
    *,
    see: join.Look,
    fps: float,
    say: Callable[[str], None] = print,
    step: Step = no_step,
    stopped: Callable[[], bool] = lambda: False,
    find_people: people.Find | None = None,
) -> dict:
    """Write the track of ``video`` (the file the scan was made from) into ``out`` at ``fps`` frames a second, in the
    world of ``capture`` (the moment's capture folder). ``see(pictures)`` is the pose model (``join.Look``).
    ``step(name, done, total)`` is told, as ``"windows"``, how many windows are done of all; ``stopped()`` is asked before
    each window, and when it says so ``Stopped`` is raised with the frames so far in ``out``. ``find_people`` is the person
    model (``people.Find``), used where the capture was made with one. Returns ``{count, windows,
    keyframes, movers_share, seconds}``. Raises ValueError for a capture that is not on the scan's frame grid, or a
    video that decodes to nothing."""
    started = time.monotonic()
    world = read_world(capture)
    info = keyframes.describe(video)
    scan_fps = min(SCAN_FPS, info.fps)
    idx = np.rint(world.t * scan_fps).astype(int)
    if not np.allclose(idx / scan_fps, world.t, atol=SAME_S):
        raise ValueError(
            f"{capture.name}: its keyframes are not on the frames of {video.name} at {scan_fps:g} a second"
        )
    pictures = keyframes.grab(video, scan_fps, info, idx, SIDE)
    height, width = pictures.shape[1:3]
    scene, smooth = world.scene(), settle.smooth_maps(world.scene())
    earlier = (out / FILE).is_file()
    entries = read_partial(out, fps, (width, height))
    if earlier and not entries:
        say("track: what an earlier run wrote is not at this rate or size, or is not whole: starting over")
    out.mkdir(parents=True, exist_ok=True)
    total = round(info.duration * fps)
    first = len(entries)
    windows = count_windows(range(first), fps, world.t)  # of the frames kept, as they would be cut again
    planned = windows + count_windows(range(first, total), fps, world.t)
    if first:
        say(f"track: going on from frame {first} of {total}")
    mh, mw = world.depth.shape[1:]
    grid = thin_step(mw)
    size = (-(-mw // grid), -(-mh // grid))  # the depth's and the mask's: the map's, taken at every ``grid``-th pixel
    use_people = find_people if world.people is not None else None
    if find_people is not None and use_people is None:
        say(
            "track: the scan was made without the person model: the masks are the free-space test's alone, as the scan's"
        )

    def people_in(held: list[tuple[int, np.ndarray]]) -> dict[int, np.ndarray]:
        """The people in the pictures ``held`` (frame number, picture), as masks of the track's grid by frame number; none
        where the model is not used or fails (it is said once, and it is not asked again)."""
        nonlocal use_people
        if use_people is None:
            return {}
        try:
            found = people.find(use_people, np.stack([p for _, p in held]), (size[1], size[0]))
        except Exception as error:  # a track never fails because of the person model
            say(f"track: people not found, the free-space masks alone from here on ({type(error).__name__}: {error})")
            use_people = None
            return {}
        return {n: mask for (n, _), mask in zip(held, found.masks, strict=True)}

    def publish() -> None:
        atomic_text(
            out / FILE,
            json.dumps({"version": VERSION, "stage": STAGE, "fps": fps, "history_s": HISTORY_S, "frames": entries}),
        )

    def write(n: int, picture: np.ndarray, K_map: np.ndarray, c2w: np.ndarray, depth: np.ndarray, mask: np.ndarray,
              keyframe: bool) -> None:  # fmt: skip
        key = f"f{n:06d}"
        K = np.array(K_map, np.float64)
        K[0] *= width / mw  # the picture's size, not the map's: a model's centre counts from a pixel's corner
        K[1] *= height / mh
        listed = entry(key, n, fps, keyframe, K, np.asarray(c2w, np.float64), (width, height), size)
        small = thin(np.where(depth > world.reach_m, 0.0, depth))  # what the capture does not trust is unknown
        assert small.shape == mask.shape == (size[1], size[0])
        jpeg(picture, out / f"{key}.jpg", max(height, width))
        (out / f"{key}.f16").write_bytes(small.tobytes())
        (out / f"{key}.u8").write_bytes(mask.astype(np.uint8).tobytes())
        entries.append(listed)

    pending: list[tuple[int, np.ndarray]] = []
    current = -1

    def flush() -> None:
        nonlocal windows
        if not pending:
            return
        if stopped():
            publish()
            raise Stopped
        a = current
        anchors = [(float(world.t[k]), pictures[k], k) for k in (a, a + 1)]
        held = [(n / fps, picture, n) for n, picture in pending]
        order = sorted([(t, p, ("key", k)) for t, p, k in anchors] + [(t, p, ("frame", n)) for t, p, n in held],
                       key=lambda item: item[0])  # fmt: skip
        mine = tuple(k for k, (_, _, tag) in enumerate(order) if tag[0] == "key")
        laid = lay(join.solve(see, np.stack([p for _, p, _ in order])), mine, world, (a, a + 1))  # type: ignore[arg-type]
        seen = people_in(pending)
        for m, (t, picture, tag) in enumerate(order):
            if tag[0] == "key":
                continue
            depth, K, c2w = laid["depth"][m], laid["K"][m], laid["c2w"][m]
            mask = movers.mover_mask(depth, K, c2w, t, scene, world.t, smooth=smooth)
            write(tag[1], picture, K, c2w, depth, mask | seen.get(tag[1], False), False)
        pending.clear()
        windows += 1
        step("windows", windows, planned)
        publish()

    decoded = 0
    for n, picture in enumerate(keyframes.frames(video, fps, width, height)):
        decoded = n + 1
        if n < first:
            continue
        k = key_at(n / fps, world.t)
        if k is not None:
            flush()
            write(n, picture, world.K[k], world.c2w[k], world.depth[k], world.moving[k][::grid, ::grid], True)
            continue
        s = stretch(n / fps, world.t)
        if pending and (s != current or len(pending) == CHUNK):
            flush()
        pending.append((n, picture))
        current = s
    flush()
    if not decoded:
        raise ValueError(f"{video.name}: no picture could be decoded")
    publish()
    step("windows", windows, windows)
    ones = sum(int(np.frombuffer((out / f["mask"]["file"]).read_bytes(), np.uint8).sum()) for f in entries)
    cells = sum(f["mask"]["w"] * f["mask"]["h"] for f in entries)
    return {
        "count": len(entries), "windows": windows, "keyframes": sum(f["keyframe"] for f in entries),
        "movers_share": round(ones / cells, 4) if cells else 0.0, "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip
