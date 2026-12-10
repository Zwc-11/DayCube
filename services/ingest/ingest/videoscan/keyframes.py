"""Which frames of a video to use: equal steps in how far the picture has moved, and near each step
the sharpest frame.

Motion is read from small gray pictures (``SCAN_SIDE`` px on the long side): the picture is cut into
``GRID`` x ``GRID`` tiles, each tile's shift from the previous picture is the peak of their phase
correlation (numpy only, no optical flow library), and the picture's motion is the median of the
tiles' shifts as a fraction of the diagonal. On a walk it agrees with dense optical flow (Farneback)
to a correlation of 0.974 and picks the same number of keyframes within 3%; the median over tiles
leaves out a person crossing the view.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..moments.media import executable, probe

SIDE = 640  # pixels on the long side of the pictures handed to the models (``grab``)
SCAN_SIDE = 160  # pixels on the long side of the pictures the motion scan reads
GRID = 3  # tiles across and down, each followed on its own


def at_rate(fps: float) -> str:
    """FFmpeg's filter that takes a video's pictures at ``fps`` a second so that picture ``n`` is the one on screen at ``n / fps``
    seconds from the file's start: the last frame that starts at or before that time (``round=up``), and the first frame before
    the video's first starts (``start_time=0``: a video stream that starts after the file's other streams). FFmpeg's own default
    (``round=near``, no start time) keeps the last frame within half an interval *after* it: from a 30 fps video, the frame 0.233 s
    (7 frames) later at 2 a second and 0.033 s (1 frame) later at 10, and a stream that starts late shifts every picture by its
    start (``tests/test_videoscan.py`` decodes a video whose frames carry their own number). When the rate divides the video's (2
    and 10 of 30) the picture is the frame at that time exactly; otherwise it is the one shown then, taken up to one of the video's
    frame intervals before it."""
    return f"fps={fps}:round=up:start_time=0"


@dataclass(frozen=True)
class Info:
    w: int  # as displayed: a phone video's rotation tag applied, which is how ffmpeg decodes it
    h: int
    fps: float
    duration: float  # seconds
    made: str  # when it was recorded: ISO 8601, UTC


def describe(video: Path) -> Info:
    """The displayed size, frame rate, length and recording time of a video (``moments.media.probe``).
    A file with no clock in it was made when it was last written."""
    info = probe(video)
    stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = stream["r_frame_rate"].split("/")
    turn = next((abs(int(d["rotation"])) for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    w, h = int(stream["width"]), int(stream["height"])
    if turn in (90, 270):
        w, h = h, w
    made = (info["format"].get("tags") or {}).get("creation_time")
    if not made:
        made = time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(video.stat().st_mtime))
    return Info(w, h, float(num) / float(den), float(info["format"]["duration"]), made)


def frames(video: Path, fps: float, w: int, h: int, *, gray: bool = False) -> Iterator[np.ndarray]:
    """The video's pictures at ``fps`` frames a second, scaled to w x h, as uint8: (h, w) gray or
    (h, w, 3) RGB, picture ``n`` the one on screen at ``n / fps`` seconds (``at_rate``). Stopping early ends the decoder."""
    size = w * h * (1 if gray else 3)
    proc = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-i", str(video), "-vf", f"{at_rate(fps)},scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "pipe:1"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert proc.stdout is not None
    try:
        while len(buf := proc.stdout.read(size)) == size:
            yield np.frombuffer(buf, np.uint8).reshape((h, w) if gray else (h, w, 3))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()


def _between(m: float, c: float, p: float) -> float:
    """Where, in samples from the middle one, the parabola through three neighbouring samples peaks."""
    d = m - 2 * c + p
    return 0.0 if abs(d) < 1e-12 else 0.5 * (m - p) / d


def shift(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> float:
    """How far (pixels) picture b is from picture a: the peak of their phase correlation, placed
    between samples. ``window`` tapers the picture's edges, which the transform would otherwise take
    for a jump."""
    A, B = np.fft.rfft2((a - a.mean()) * window), np.fft.rfft2((b - b.mean()) * window)
    R = A * np.conj(B)
    r = np.fft.irfft2(R / np.maximum(np.abs(R), 1e-9), s=a.shape)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    h, w = r.shape
    dy = y + _between(r[(y - 1) % h, x], r[y, x], r[(y + 1) % h, x])
    dx = x + _between(r[y, (x - 1) % w], r[y, x], r[y, (x + 1) % w])
    dy, dx = (dy + h / 2) % h - h / 2, (dx + w / 2) % w - w / 2  # a shift past half the tile is one the other way
    return float(np.hypot(dx, dy))


def sharpness(g: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian of a gray picture: motion blur lowers it."""
    lap = g[1:-1, 1:-1] * -4 + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def scan(video: Path, fps: float, info: Info) -> tuple[np.ndarray, np.ndarray]:
    """Per scanned frame: how far the picture moved since the one before (a fraction of the
    diagonal), and how sharp it is."""
    k = SCAN_SIDE / max(info.w, info.h)
    w, h = max(2, round(info.w * k) // 2 * 2), max(2, round(info.h * k) // 2 * 2)
    th, tw = h // GRID, w // GRID
    window = np.outer(np.hanning(th), np.hanning(tw))
    diag = float(np.hypot(w, h))

    def tiles(g: np.ndarray) -> list[np.ndarray]:
        return [g[i * th : (i + 1) * th, j * tw : (j + 1) * tw] for i in range(GRID) for j in range(GRID)]

    motion, sharp, before = [], [], None
    for picture in frames(video, fps, w, h, gray=True):
        g = picture.astype(np.float32)
        sharp.append(sharpness(g))
        now = tiles(g)
        if before is None:
            motion.append(0.0)
        else:
            motion.append(float(np.median([shift(a, b, window) for a, b in zip(before, now, strict=True)])) / diag)
        before = now
    if not motion:
        raise ValueError(f"{video.name}: no picture could be decoded")
    return np.array(motion), np.array(sharp)


def pick(motion: np.ndarray, sharp: np.ndarray, step: float, most: int) -> np.ndarray:
    """Frames spaced ``step`` apart in accumulated motion (at most ``most``); near each, the
    sharpest one: of those within a quarter step of the motion it stands at."""
    path = np.cumsum(motion)
    n = int(np.clip(round(path[-1] / step) + 1, 2, most))
    picks = []
    for target in np.linspace(0, path[-1], n):
        i = int(np.searchsorted(path, target))
        near = np.flatnonzero(np.abs(path - path[i]) <= step / 4)
        picks.append(int(near[np.argmax(sharp[near])]))
    return np.unique(picks)


def grab(video: Path, fps: float, info: Info, idx: np.ndarray, side: int) -> np.ndarray:
    """The scanned frames ``idx`` (sorted) as RGB pictures (n, h, w, 3), ``side`` pixels on the long side."""
    k = side / max(info.w, info.h)
    w, h = round(info.w * k) // 2 * 2, round(info.h * k) // 2 * 2
    want, out = set(idx.tolist()), []
    for i, picture in enumerate(frames(video, fps, w, h)):
        if i in want:
            out.append(picture)
        if i >= idx[-1]:
            break
    if len(out) != len(idx):
        raise RuntimeError(f"{video.name}: {len(out)} of {len(idx)} keyframes decoded")
    return np.stack(out)
