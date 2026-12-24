"""What stands behind a video scan where no frame saw anything: calm sky and ground in the video's own colours, and no model.

Seen from behind and above the phone, most of the picture was never filmed (69% of the simulated walk's from the viewer's Live
stand). A colour from the video itself is nearer the truth there than what a painter invents (request 82: 14.2 dB against 9.6).
So the viewer draws two soft surfaces behind everything the scan holds (docs/live.md, "The backdrop"):

- **The sky**, a colour for each elevation over the horizon (``STOPS_DEG``): the median of the keyframes' sky pixels that look
  about that high. A pixel is sky when it looks up, nothing in it moved, the scan does not trust its depth to be within its reach,
  and it is as plain as a sky (``PLAIN``): a far house is not trusted either, but it has windows. A capture whose metric model saw
  no sky (``capture.json`` ``sky``) is a room, as the importer files it: it gets no sky, nor does a walk whose sky cannot be told,
  but ``room``, one colour, the median of all that the pictures show over the horizon: a tone of the walls and ceiling, or of the
  street. (One, not one an elevation: a room with coloured light high up would get a sky.)
- **The ground**, a coarse map of the ground's colour on the scan's level ground (the mesh's plane, ``mesh.ground``, or the one
  ``ground.level`` finds in the keyframes' own depths): the mean of the pixels that saw each cell, by ``ground``'s rules (the
  frame's depth agrees with the plane, and it looks at it steeply enough), spread outward from the nearest seen ground and faded
  to the seen ground's mean at the map's edge, so that past its edge it is one colour. It is coarse on purpose: it must not read
  as filmed.

Written as ``splat/backdrop.jpg`` (the ground's map: row 0 is the least z, column 0 the least x) and ``splat/backdrop.json``
(the entry, its counts and seconds), and listed in ``scene.json`` as ``backdrop``: ``{file, sky, room, ground}``. Only a depth
model's capture gets one. Numpy and ffmpeg only.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..holds import working
from ..imagined.fill import spread
from ..moments.media import executable
from ..vault import Record, Vault, read_json
from . import dataset, ground
from .run import depth_model_capture, find_capture, write_scene

KEY, PARTS = "backdrop", ("sky", "room", "ground")  # its entry in ``scene.json``, and what may be in it
FILE, MAP = "splat/backdrop.json", "splat/backdrop.jpg"
# At most this many keyframes are read, spread over the walk: neighbours show the same sky and ground. Chosen.
FRAMES = 40
# Every this-many-th pixel of a depth map, along and across, is read: a cell of seen ground holds hundreds. Chosen.
STEP = 2
# The elevations the colour above the horizon is given at, degrees: a clear sky changes most near the horizon. Each has the
# pixels nearer to it than to the next. Chosen.
STOPS_DEG = (0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0)
# A stop with fewer pixels than this takes the colour of the one beside it; with no stop that has as many there is none. Chosen.
STOP_PIXELS = 500
# The sky changes by at most this many levels from one stop to the next: dark trees on the horizon are
# as plain as the sky (20 levels in a real video where the sky over them is 66 to 84). Chosen.
SKY_STEP = 40
# A pixel is as plain as a sky where no channel changes by more than this over it and its 8 neighbours, levels of 255. On the
# simulated walk's scan, of what is not trusted over the horizon 41% is sky, and 79% of what is this plain (4: 95%, 16: 65%), which
# puts the median on the sky at every elevation its pictures show. A camera's noise is mostly gone at a depth map's size: in a
# dark real video the sky's pixels pass.
PLAIN = 8
# The ground's map is this many cells a side, each at least ``CELL_M``: a metre tells a road from a lawn and shows no paving. On
# the simulated walk's own pictures and views from behind (the renders of ``eval/videoscan/town.py``; true poses and depth, the part no
# picture saw; scored by a script that is not in the repository) 0.5, 1 and 2 m score 13.42, 13.50 and 13.22 dB, and one colour for all the ground 12.18.
CELLS, CELL_M = 64, 1.0
# The map goes this far past the seen ground on every side, fading to the mean: the Live stand is at most 6 m behind the phone
# (``imagined.request``: ``BACK`` 1.5 units, each at most 4 m) and looks forward. Chosen: 3 to 48 m score within 0.2 dB there.
MARGIN_M = 12.0
# The bins that the ground's height is found in from the keyframes' own depths, metres: a depth model's error at 3 m
# (2.9% outdoors, ``dataset.MODEL_DEPTH_BOUND``'s note).
LEVEL_M = 0.09
JPEG_Q = 3  # ffmpeg's scale from 2 (best) to 31: the map is soft and ``CELLS`` px wide, a few kB

_making = threading.Lock()  # one at a time: two views that ask for one scan's get the same


@dataclass(frozen=True)
class Frames:
    """The keyframes, every ``STEP``-th pixel."""

    c2w: np.ndarray  # (n, 4, 4) camera to world, OpenGL's axes, metres, y up
    ray: np.ndarray  # (n, h, w, 3) the world direction a pixel looks, 1 long along the camera's forward
    depth: np.ndarray  # (n, h, w) metres along the forward, 0 for none
    sure: np.ndarray  # (n, h, w) bool: the scan trusts the depth
    moving: np.ndarray  # (n, h, w) bool: a mover
    colour: np.ndarray  # (n, h, w, 3) uint8
    source: dataset.Source

    @property
    def elevation(self) -> np.ndarray:
        """The degrees over the horizon that each pixel looks, (n, h, w)."""
        return np.degrees(np.arcsin(self.ray[..., 1] / np.linalg.norm(self.ray, axis=-1)))


def read(capture: Path, video: Path) -> Frames:
    """The keyframes of ``capture``, at most ``FRAMES`` of them, with the pictures of ``video``."""
    width, height, count = dataset._video_size(video)
    odo = dataset.read_odometry(capture, width, height)
    maps = {int(p.stem): p for p in (capture / "depth").glob("*.png")}
    size = dataset.depth_size(maps, width, height)
    have = [i for i in range(min(count, len(odo.frame))) if int(odo.frame[i]) in maps and np.isfinite(odo.c2w[i]).all()]
    picks = np.array(have)[np.unique(np.linspace(0, len(have) - 1, min(FRAMES, len(have))).round().astype(int))]
    colour, decoded = dataset.frames_at(video, picks, size)
    picks, colour = picks[decoded], colour[decoded]
    names = [maps[int(odo.frame[i])] for i in picks]
    depth = dataset.read_maps(names, "gray16le", "<u2")
    sure = dataset.read_maps([capture / "confidence" / p.name for p in names], "gray", "u1") > 0
    moving = dataset.read_movers(capture, [int(p.stem) for p in names], depth.shape[1:])
    v, u = np.mgrid[0 : size[1] : STEP, 0 : size[0] : STEP]
    ray = [
        dataset.unproject(u.ravel(), v.ravel(), np.ones(u.size), odo.K[i], odo.c2w[i], size[0] / width)
        - odo.c2w[i, :3, 3]
        for i in picks
    ]
    thin = np.s_[:, ::STEP, ::STEP]
    return Frames(
        c2w=odo.c2w[picks],
        ray=np.stack(ray).reshape(len(picks), *u.shape, 3).astype(np.float32),
        depth=depth[thin].astype(np.float32) / 1000,
        sure=sure[thin],
        moving=np.zeros_like(sure[thin]) if moving is None else moving[thin],
        colour=colour[thin],
        source=dataset.read_source(capture),
    )


def ramp(elevation: np.ndarray, colour: np.ndarray) -> list[Record] | None:
    """The median of ``colour`` (n, 3) near each of ``STOPS_DEG``, for pixels that look ``elevation`` (n,) degrees up:
    ``[{"deg", "rgb"}, ...]``, or None where no stop has ``STOP_PIXELS``. From the stop with the most pixels outward, a stop has
    only its pixels within ``SKY_STEP`` levels of the colour of the one before, and that colour itself where they are too few."""
    stops = np.array(STOPS_DEG)
    nearest = np.searchsorted((stops[1:] + stops[:-1]) / 2, elevation)
    count = np.bincount(nearest, minlength=len(stops))
    first = int(count.argmax())
    if count[first] < STOP_PIXELS:
        return None
    found = {first: np.median(colour[nearest == first], 0)}
    for k in [*range(first - 1, -1, -1), *range(first + 1, len(stops))]:
        beside = found[k + 1 if k < first else k - 1]
        own = colour[nearest == k]
        own = own[(np.abs(own - beside) <= SKY_STEP).all(1)]
        found[k] = np.median(own, 0) if len(own) >= STOP_PIXELS else beside
    return [{"deg": d, "rgb": found[k].round().astype(int).tolist()} for k, d in enumerate(STOPS_DEG)]


def plain(colour: np.ndarray) -> np.ndarray:
    """Which pixels of the pictures (n, h, w, 3) uint8 differ from none of their neighbours by over ``PLAIN``, (n, h, w)."""
    padded = np.pad(colour.astype(np.int16), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    around = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return (np.ptp(around, axis=(-2, -1)) <= PLAIN).all(-1)


def above(frames: Frames, outdoors: bool) -> dict[str, list[Record] | None]:
    """The colours over the horizon: ``sky`` (``ramp``), or else ``room``."""
    elevation = frames.elevation
    up = (elevation > 0) & ~frames.moving
    if outdoors:
        sky = up & ~(frames.sure & (frames.depth <= frames.source.reach_m)) & plain(frames.colour)
        if stops := ramp(elevation[sky], frames.colour[sky]):
            return {"sky": stops, "room": None}
    if up.sum() < STOP_PIXELS:
        return {"sky": None, "room": None}
    return {"sky": None, "room": [{"deg": 0.0, "rgb": np.median(frames.colour[up], 0).round().astype(int).tolist()}]}


def height(frames: Frames) -> float | None:
    """The height of the level ground in the keyframes' own trusted depths (``ground.level``); None for none."""
    n, h, w = frames.depth.shape
    points = frames.c2w[:, None, None, :3, 3] + frames.ray * frames.depth[..., None]
    a = np.arange(n * h * w).reshape(n, h, w)
    a, b, c, d = a[:, :-1, :-1].ravel(), a[:, :-1, 1:].ravel(), a[:, 1:, :-1].ravel(), a[:, 1:, 1:].ravel()
    known = (frames.sure & ~frames.moving & (frames.depth > 0)).ravel()
    quads = known[a] & known[b] & known[c] & known[d]
    triangles = np.concatenate([np.stack([a, c, b], 1)[quads], np.stack([b, c, d], 1)[quads]])
    return ground.level(points.reshape(-1, 3), triangles, frames.c2w[:, 1, 3], LEVEL_M)


def floor(frames: Frames, plane: float) -> tuple[np.ndarray, np.ndarray]:
    """The pixels that saw the ground at height ``plane``: their places (x, z), (m, 2), and colours (m, 3)."""
    down = frames.ray[..., 1] < 0
    with np.errstate(divide="ignore", invalid="ignore"):
        along = np.where(down, (plane - frames.c2w[:, None, None, 1, 3]) / frames.ray[..., 1], 0.0)
        agree = np.abs(frames.depth - along) < frames.source.depth_bound * along
    steep = -frames.ray[..., 1] >= ground.GROUND_GRAZE * np.linalg.norm(frames.ray, axis=-1)
    frame, row, col = np.nonzero(down & steep & agree & (along < frames.source.reach_m) & ~frames.moving)
    ray = frames.ray[frame, row, col]
    place = frames.c2w[frame, :3, 3] + ray * along[frame, row, col, None]
    return place[:, [0, 2]], frames.colour[frame, row, col]


def lay(place: np.ndarray, colour: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ground's map (``CELLS``, ``CELLS``, 3) uint8 from the pixels that saw it (``floor``), and the x, z of its least
    and greatest corners."""
    low, high = place.min(0) - MARGIN_M, place.max(0) + MARGIN_M
    side = max(CELLS * CELL_M, float((high - low).max()))
    low = (low + high) / 2 - side / 2
    cell = side / CELLS
    at = np.minimum((place - low) / cell, CELLS - 1).astype(int) @ [1, CELLS]
    count = np.bincount(at, minlength=CELLS**2)
    total = np.stack([np.bincount(at, colour[:, k], CELLS**2) for k in range(3)], 1)
    seen = (count > 0).reshape(CELLS, CELLS)
    mean = (total / np.maximum(count, 1)[:, None]).reshape(CELLS, CELLS, 3)
    middle = (np.arange(CELLS) + 0.5) * cell
    border = np.minimum(np.minimum(middle, side - middle), MARGIN_M) / MARGIN_M  # 0 at the edge, 1 from the margin in
    keep = np.minimum(border[:, None], border[None])[..., None]
    picture = spread(np.rint(mean).astype(np.uint8), seen) * keep + mean[seen].mean(0) * (1 - keep)
    return np.rint(picture).astype(np.uint8), low, low + side


def write_map(path: Path, picture: np.ndarray) -> None:
    """``picture`` as a JPEG, put in place whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.jpg")
    subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{picture.shape[1]}x{picture.shape[0]}", "-i", "pipe:0", "-frames:v", "1",
         "-pix_fmt", "yuvj444p", "-q:v", str(JPEG_Q), str(part)],
        input=picture.tobytes(), check=True,
    )  # fmt: skip
    part.replace(path)


def build(vault: Vault, moment: Path) -> Record | None:
    """The backdrop of the scan moment's folder ``moment``, written and listed in its ``scene.json``. None, and listed as
    null, where neither the sky nor the ground was seen."""
    started = time.monotonic()
    scene, capture = read_json(moment / "scene.json"), find_capture(vault, moment)
    if capture is None or not depth_model_capture(capture, moment):
        raise ValueError("it has no capture of a depth model")
    kept = moment / str(scene.get("video"))
    frames = read(capture, kept if kept.is_file() else capture / "rgb.mp4")
    colours = above(frames, outdoors=read_json(capture / "capture.json").get("sky") != 0)
    plane = ((scene.get("mesh") or {}).get("ground") or {}).get("height")
    plane = height(frames) if plane is None else plane
    place, colour = floor(frames, plane) if plane is not None else (np.empty((0, 2)), np.empty((0, 3)))
    entry: Record = {"file": FILE, **colours, "ground": None}
    if len(place):
        picture, low, high = lay(place, colour)
        write_map(moment / MAP, picture)
        entry["ground"] = {"plane": round(float(plane), 3), "file": MAP,
                           "bounds": {"min": low.round(3).tolist(), "max": high.round(3).tolist()}}  # fmt: skip
    made = entry if any(entry[k] for k in PARTS) else None
    counts = {"frames": len(frames.c2w), "ground_pixels": len(place)}
    vault.write_json(moment / FILE, entry | counts | {"seconds": round(time.monotonic() - started, 2)})
    write_scene(vault, moment, made, KEY)
    return made


def make(vault: Vault, moment: Path, say: Callable[[str], None] = print) -> Record | None:
    """The backdrop of ``moment`` (``build``), or the one it has. None for a scan that has none, or whose could not be made: it is
    said in one line, and the scan is what it was. ``holds.Deleted`` for one that is deleted."""
    with working(moment), _making:
        try:
            scene = read_json(moment / "scene.json")
            if KEY in scene:
                return scene[KEY]
            entry = build(vault, moment)
        except Exception as error:
            say(f"No backdrop for {moment.name} ({type(error).__name__}: {error}); the scan is as it was")
            return None
    say(f"Backdrop for {moment.name}: {', '.join(k for k in PARTS if entry[k]) if entry else 'nothing seen'}")
    return entry
