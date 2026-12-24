"""The video's own frames in a video scan's training set, beside its keyframes.

``dataset.build`` reads the capture alone: the 16 keyframes of a 20 s walk, 57 of a 23 s one, where the scenes of the 3D Gaussian
splatting papers have 100 pictures and more. The track (``videoscan.track``, made before the training) has a camera, a depth map and
a mask of what moves for every picture of the video at ``LIVE_FPS``, in the capture's own world. ``add`` puts the sharpest of them
into the set ``build`` wrote, between the keyframes:

- **Which** (``pick``): the video is cut into ``wanted`` equal windows; a window with a keyframe in it has its picture, and each
  other one gives its sharpest track frame. Windows with nothing to give (beside a held-out keyframe, or with several keyframes in the
  next) are made up for from the frames that are left, the farthest in time from every picture of the set first, until it has
  ``wanted``. A picture that is the one before it again (a track at 10 a second of a video of 5) is never taken, nor a frame whose
  camera was not put right (below) or whose depth disagrees with the keyframe's beside it by more than the capture's own bound.
  Where that keyframe has too little depth of its own to compare (a close crowd), the camera's matches are what is known, and the
  frame is taken: its depth gives a starting point only where a keyframe confirms it.
- **Pictures** come from the kept video, at the training set's size, taken at exactly the track's times (``keyframes.at_rate``, the
  filter the track itself was made with): the track's own JPEGs are 640 px and compressed for a viewer.
- **Cameras.** The pose model gives every picture of the track a lens of its own (419 to 543 px of focal length on the simulated walk,
  filmed with one of 462), and cameras that stand some 18 px from each other's surfaces at 640 px wide: trained on together they blur.
  So only the frames that were matched to keyframes with right cameras are taken (``refined`` in ``frames.json``:
  ``videoscan.track``, ``videoscan.bundle``), each by itself: 0.3 px from the keyframes and each other in the median on the simulated walk.
  Where no frame was, the keyframes alone are trained on: laying the frames on the pictures of keyframes that are themselves 15 px
  apart leaves them 12 px from those and from each other.
- **Half a pixel.** Brush counts the principal point from a pixel's corner
  (``crates/brush-render/src/shaders/rasterize.wgsl:63``: a pixel is drawn at its index + 0.5), as the track does and ``build``
  does not: the keyframes of a set with track frames are moved by that half pixel, so that the two agree.
- **Masks**: the track's movers and people, grown as the keyframes' are (``dataset.training_mask``).
- **Held out**: the keyframes that a training without the track holds out, no others, written to Brush's ``transforms_val.json``;
  and no track frame within ``HELD_GAP_S`` of one is trained on, or the score would be that of a neighbour 0.1 s away.
- **Starting points** (``fuse``): every trained picture's depth, but a point only where a keyframe's depth confirms it and none looks
  through it. The held-out keyframes give none.

What ``build`` wrote is kept beside it (``KEYS``) and ``drop`` puts it back: a set that Brush cannot train on is trained as it was
before there was a track. A capture without a track never comes here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ..moments.media import executable
from ..videoscan import keyframes, settle
from ..videoscan.join import lift
from ..videoscan.live import FILE, thin_step
from . import dataset, export

# How many pictures a set has, keyframes and track frames together. The first scenes the 3D Gaussian splatting paper is scored on
# (Kerbl et al., arXiv 2308.04079) are Mip-NeRF 360's: "We captured between 100 and 330 images in each scene" (arXiv 2111.12077).
# The upper bound is chosen, not measured: 200 pictures get their 125 passes in 25,000 steps (``run.video_steps``).
FEWEST, MOST = 100, 200
# Windows a second between the two bounds: at the track's 10 frames a second each has two to choose the sharper from, and at a walk
# of 1.4 m a second they are 0.28 m apart. 20 to 40 s of video are 100 to 200 pictures.
PER_S = 5
# No track frame this near in time to a held-out keyframe is trained on. On the simulated walk (``fixtures/video-walk``) a frame's
# neighbour, as it is, predicts it to 17.1 dB at 0.2 s, 16.3 at 0.4, 15.4 at 0.6, 14.6 at 1 and 12.4 at 10 s: a held-out score with
# a neighbour trained on is partly that. Half a second is 0.7 m of a walk. Chosen from that curve, which has no knee: a longer gap is
# a stricter score and a poorer splat, since a second of the video is lost to training for each picture held out.
HELD_GAP_S = 0.5
STEM = "track_"  # the pictures' and masks' names: ``images/track_NNNNN.jpg``, after the keyframes' ``NNNNN.jpg`` in order of name
KEYS = ".keyframes"  # ``build``'s own ``transforms.json`` and ``init.ply`` are kept under this suffix
# A starting point is asked of this many keyframes, the nearest to its picture's camera: one of them has to have measured its surface and
# none may look through it. The keyframes' depth was settled among them (``settle``), a track frame's was not: on the simulated walk what
# lies far off in it was up to a quarter too near. Of the starting points there, a cell of 5 cm each, 4% hung in the air by this rule and 65% of
# the surfaces that the pictures show had one; 33% and 71% where any two pictures half a second away may agree; 0.4% and 49% where two
# keyframes have to; 3% and 59% by ``build``'s own rule for its keyframes.
WITNESSES = 4
NEAR_M = 0.2  # a depth nearer than this is no starting point, as in ``dataset.build``
CHECKED = 3000  # pixels of a frame's depth compared with the keyframe's beside it: ``dataset.build``'s own sample for its check
AT_ONCE = 50  # frames whose depth is held at once for that (chosen: 7 MB of a map of 252 x 140 each)
UNSURE = 1e-3  # the weight of a view's own depth where it is not trusted, against 1 where it is: never 0, a mean is divided by it


@dataclass(frozen=True)
class Track:
    """A finished track (``videoscan.track``): its folder, its frames a second and ``frames.json``'s entries."""

    folder: Path
    fps: float
    frames: list[dict]

    def times(self) -> np.ndarray:
        return np.array([f["t"] for f in self.frames], np.float64)

    def maps(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Frame ``k``'s depth (metres, 0 where unknown or past the capture's reach) and what moves in it (bool)."""
        depth, mask = self.frames[k]["depth"], self.frames[k]["mask"]
        metres = np.frombuffer((self.folder / depth["file"]).read_bytes(), "<f2").reshape(depth["h"], depth["w"])
        moving = np.frombuffer((self.folder / mask["file"]).read_bytes(), np.uint8).reshape(mask["h"], mask["w"])
        return metres.astype(np.float32), moving > 0


def read(folder: Path) -> Track:
    """The track in ``folder`` (``moments/<id>/track``)."""
    index = json.loads((folder / FILE).read_text(encoding="utf-8"))
    return Track(folder, float(index["fps"]), index["frames"])


def wanted(duration_s: float) -> int:
    """How many pictures the training set of a video of ``duration_s`` seconds is to have."""
    return int(np.clip(round(duration_s * PER_S), FEWEST, MOST))


def score(video: Path, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """How sharp each picture of the video is at ``fps`` a second (``keyframes.sharpness``, at ``dataset.SCORE_W`` px on the long
    side), and whether it is another picture than the one before it."""
    info = keyframes.describe(video)
    k = min(1.0, dataset.SCORE_W / max(info.w, info.h))
    size = (max(2, round(info.w * k / 2) * 2), max(2, round(info.h * k / 2) * 2))
    sharp, fresh = [], []
    before = None
    for picture in keyframes.frames(video, fps, *size, gray=True):
        sharp.append(keyframes.sharpness(picture.astype(np.float32)))
        fresh.append(before is None or not np.array_equal(picture, before))
        before = picture
    return np.array(sharp), np.array(fresh, bool)


def pick(sharp: np.ndarray, allowed: np.ndarray, fps: float, key_times: np.ndarray, target: int) -> np.ndarray:
    """The track frames to train on, in order: of each of ``target`` equal windows with no keyframe in it (their seconds:
    ``key_times``), the sharpest frame that is ``allowed``. Where that makes more than ``target`` with the keyframes, evenly fewer;
    where it makes less, the allowed frames that are left are added one by one, each the farthest in time (in whole frames) from
    the keyframes and what is taken, the sharper of two as far, until there are ``target`` or none is left."""
    n = len(sharp)
    window = np.arange(n) * target // n
    keyed = set((np.minimum((key_times * fps + 1e-6).astype(int), n - 1) * target // n).tolist())
    found = []
    for w in range(target):
        frames = np.flatnonzero((window == w) & allowed)
        if w not in keyed and len(frames):
            found.append(int(frames[np.argmax(sharp[frames])]))
    room = max(0, target - len(key_times))
    if len(found) > room:
        found = [found[k] for k in np.unique(np.linspace(0, len(found) - 1, room).round().astype(int))] if room else []
    left = allowed.copy()
    left[found] = False
    at = np.arange(n) / fps
    away = np.abs(at[:, None] - np.concatenate([key_times, at[found]])[None]).min(1, initial=np.inf)
    while len(found) < room and left.any():
        k = max(np.flatnonzero(left).tolist(), key=lambda i: (round(away[i] * fps), sharp[i]))
        found.append(k)
        left[k] = False
        away = np.minimum(away, np.abs(at - at[k]))
    return np.array(sorted(found), int)


def clear_of(times: np.ndarray, held: np.ndarray, gap_s: float = HELD_GAP_S) -> np.ndarray:
    """Which of ``times`` (n,) are further than ``gap_s`` from every held-out second ``held``."""
    if not len(held):
        return np.ones(len(times), bool)
    return np.abs(times[:, None] - held[None]).min(1) > gap_s + 1e-6


def grid_K(K: np.ndarray, picture: tuple[int, int], maps: tuple[int, int], step: int) -> np.ndarray:
    """Intrinsics ``K`` of a ``picture`` (width, height; the centre counted from a pixel's corner) for its depth map of size ``maps``
    columns taken at every ``step``-th pixel (``live.thin``): the sample ``i`` is the map's pixel ``i * step``."""
    out = np.array(K, np.float64)
    # not one factor for both: a model's 504 x 280 map of a 640 x 360 picture is 1.2% flatter
    out[0] *= maps[0] / picture[0]
    out[1] *= maps[1] / picture[1]
    out[:2, 2] = (out[:2, 2] - 0.5) / step + 0.5
    out[0, 0], out[1, 1] = out[0, 0] / step, out[1, 1] / step
    return out


def picture_K(frame: dict) -> np.ndarray:
    """The intrinsics of a frame of ``transforms.json`` that ``build`` wrote, with the centre counted from a pixel's corner."""
    return np.array([[frame["fl_x"], 0, frame["cx"] + 0.5], [0, frame["fl_y"], frame["cy"] + 0.5], [0, 0, 1.0]])


@dataclass
class Views:
    """Depth maps of one size with their cameras, as ``settle`` reads them (OpenCV axes, metres)."""

    depth: np.ndarray  # (n, h, w)
    K: np.ndarray  # (n, 3, 3) at that size, the centre counted from a pixel's corner
    c2w: np.ndarray  # (n, 4, 4)
    sure: np.ndarray  # (n, h, w) bool: a depth that is trusted

    def scene(self) -> dict[str, np.ndarray]:
        return {"depth": self.depth, "K": self.K, "c2w": self.c2w, "conf": np.where(self.sure, 1.0, UNSURE)}

    def smooth(self) -> list[np.ndarray]:
        """Where each view's depth is trusted and away from silhouettes: what ``settle.sight`` may read of it."""
        return [s & e for s, e in zip(self.sure, settle.smooth_maps({"depth": self.depth}), strict=True)]

    def __add__(self, other: Views) -> Views:
        return Views(*(np.concatenate([getattr(self, f.name), getattr(other, f.name)]) for f in fields(self)))

    def only(self, keep: np.ndarray) -> Views:
        return Views(*(getattr(self, f.name)[keep] for f in fields(self)))


def keyframe_views(capture: Path, frames: list[dict], step: int) -> Views:
    """The capture's own depth of its keyframes ``frames`` (``transforms.json``'s), at every ``step``-th pixel."""
    numbers = [int(f["frame"]) for f in frames]
    depth = dataset.read_maps([capture / "depth" / f"{n:06d}.png" for n in numbers], "gray16le", "<u2")
    trust = dataset.read_maps([capture / "confidence" / f"{n:06d}.png" for n in numbers], "gray", "u1")
    moving = dataset.read_movers(capture, numbers, depth.shape[1:])
    size = (depth.shape[2], depth.shape[1])
    sure = trust > 0
    if moving is not None:
        sure &= ~np.stack([dataset.training_mask(m, size) for m in moving])
    K = np.stack([grid_K(picture_K(f), (f["w"], f["h"]), size, step) for f in frames])
    c2w = np.stack([np.array(f["transform_matrix"], np.float64) @ dataset.MIRROR for f in frames])
    return Views((depth[:, ::step, ::step] / 1000.0).astype(np.float32), K, c2w, sure[:, ::step, ::step])


def put_right(track: Track) -> np.ndarray:
    """Which of the track's frames had their camera matched to keyframes with right ones (bool): each says so itself."""
    return np.array([f.get("refined") is True for f in track.frames], bool)


def track_views(track: Track, picks: np.ndarray, K: np.ndarray, size: tuple[int, int], maps: tuple[int, int], step: int) -> tuple[Views, np.ndarray]:  # fmt: skip
    """The track's depth of its frames ``picks`` (its maps are the capture's, of size ``maps``, at every ``step``-th pixel), with the
    lenses ``K`` (n, 3, 3) of pictures of ``size``, and what moves in each (bool)."""
    read_maps = [track.maps(k) for k in picks.tolist()]
    depth, moving = (np.stack([m[i] for m in read_maps]) for i in (0, 1))
    c2w = np.stack([np.array(track.frames[k]["c2w"], np.float64) for k in picks.tolist()])
    left_out = np.stack([dataset.training_mask(m, (m.shape[1], m.shape[0])) for m in moving])
    return Views(depth, np.stack([grid_K(k, size, maps, step) for k in K]), c2w, (depth > 0) & ~left_out), moving


def lenses(track: Track, picks: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The track's own intrinsics of its frames ``picks`` (n, 3, 3), for pictures of ``size``."""
    out = []
    for f in (track.frames[k] for k in picks.tolist()):
        out.append(np.diag([size[0] / f["image"]["w"], size[1] / f["image"]["h"], 1.0]) @ np.array(f["K"], np.float64))
    return np.array(out).reshape(-1, 3, 3)


def disagreement(views: Views, keys: Views, beside: np.ndarray) -> np.ndarray:
    """How far each view's depth is from that of the keyframe ``beside`` it (its number in ``keys``) where both see a place: the
    median relative difference; NaN where they share too little to say."""
    scene, smooth = keys.scene(), keys.smooth()
    out = np.full(len(views.depth), np.nan)
    rng = np.random.default_rng(0)
    for k, j in enumerate(beside.tolist()):
        points = lift(views.depth[k], views.K[k], views.c2w[k])[views.sure[k]]
        if len(points) > CHECKED:
            points = points[rng.choice(len(points), CHECKED, replace=False)]
        seen = settle.sight(points, scene, j, smooth)
        if seen is not None:
            out[k] = float(np.median(np.abs(seen.rel[seen.seen])))
    return out


def fuse(views: Views, keys: int, colours: np.ndarray, reach_m: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Starting points of ``views``, the first ``keys`` of them keyframes, coloured from ``colours`` (n, h, w, 3; the pictures at the
    depth maps' size): each view's depth where it is sure, away from silhouettes and within ``reach_m``, after hearing the
    ``WITNESSES`` keyframes nearest to it (``settle.consensus``): at least one measured the same surface and none looks through it.
    Returns the points, their colours and how many depths were asked."""
    scene, smooth = views.scene(), views.smooth()
    known = np.arange(keys)
    points, rgb, asked = [], [], 0
    for i in range(len(views.depth)):
        witnesses = settle.nearest(scene, views.c2w[i, :3, 3], views.c2w[i, :3, 2], known[known != i], WITNESSES)
        depth, hit, ahead = settle.consensus(i, scene, witnesses, smooth)
        own = smooth[i] & (views.depth[i] > NEAR_M) & (views.depth[i] < reach_m)
        keep = own & (hit >= 1) & (ahead == 0)
        asked += int(own.sum())
        points.append(lift(depth, views.K[i], views.c2w[i])[keep])
        rgb.append(colours[i][keep])
    return np.concatenate(points), np.concatenate(rgb).astype(np.float64), asked


def shrunk(pattern: Path, count: int, size: tuple[int, int]) -> np.ndarray:
    """``count`` pictures named ``pattern`` (FFmpeg's ``%05d``, from 0) at ``size`` (width, height): (n, h, w, 3) RGB."""
    raw = subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-start_number", "0", "-i", str(pattern),
         "-vf", f"scale={size[0]}:{size[1]}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    out = np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)
    if len(out) != count:
        raise RuntimeError(f"expected {count} pictures {pattern.name}, decoded {len(out)}")
    return out


def write_pictures(video: Path, fps: float, picks: np.ndarray, images: Path, size: tuple[int, int]) -> None:
    """The video's pictures number ``picks`` at ``fps`` a second (each the one on screen at ``n / fps`` seconds:
    ``keyframes.frames``) as ``images/track_NNNNN.jpg``, numbered from 0 in their order, at ``size`` and ``dataset.extract``'s quality."""
    encode = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size[0]}x{size[1]}", "-r", "1", "-i", "pipe:0", "-fps_mode", "passthrough", "-q:v", "2",
         "-start_number", "0", str(images / f"{STEM}%05d.jpg")],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert encode.stdin is not None
    sent = 0
    try:
        for picture in taken(video, fps, picks, size):
            encode.stdin.write(picture.tobytes())
            sent += 1
    finally:
        encode.stdin.close()
        code = encode.wait()
    if code != 0 or sent != len(picks):
        raise RuntimeError(f"{video.name}: {sent} of {len(picks)} pictures of the track written")


def taken(video: Path, fps: float, picks: np.ndarray, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """The pictures number ``picks`` (ascending) of the video at ``fps`` a second, in order."""
    want, last = set(picks.tolist()), int(picks[-1])
    for n, picture in enumerate(keyframes.frames(video, fps, *size)):
        if n in want:
            yield picture
        if n >= last:
            return


def entry(name: str, K: np.ndarray, c2w: np.ndarray, size: tuple[int, int], t: float, number: int) -> dict:
    """A track frame of ``transforms.json``: ``K`` at the picture's ``size`` (the centre from a pixel's corner, Brush's own),
    ``c2w`` in OpenCV's axes, ``t`` seconds from the first keyframe and ``track``, its number in the track."""
    return {
        "file_path": name, "transform_matrix": [[round(float(v), 7) for v in row] for row in c2w @ dataset.MIRROR],
        "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
        "w": size[0], "h": size[1], "t": round(t, 4), "track": number,
    }  # fmt: skip


def add(out: Path, capture: Path, video: Path, folder: Path, every: int, say: Callable[[str], None] = print, *,
        as_laid: bool = False) -> dict | None:  # fmt: skip
    """Put the frames of the track in ``folder`` into the training set ``out`` that ``dataset.build`` wrote from ``capture``, their
    pictures from ``video``, the file the track was made from (the module's docstring). ``every``: the keyframes whose index is a
    multiple of it are held out, as Brush would hold them out of ``build``'s set. ``as_laid``: take the frames whose camera was
    not ``put_right`` too, as the track laid them, for a benchmark. Returns ``frames`` (how many went in), ``of`` (the track's), ``trained`` and ``held_out`` pictures,
    ``heldout_gap_s``, ``rough`` (the track's frames whose camera was not put right), ``badly_laid`` (left out for their depth, of
    those that could be taken), ``masks`` (the track frames', as ``dataset.write_masks``) and ``init``; None, said, where the track has no picture to give. ``build``'s own files are
    kept for ``drop``. Raises where a file is missing or cannot be decoded, with the set perhaps half changed: ``drop``."""
    transforms = json.loads((out / "transforms.json").read_text(encoding="utf-8"))
    keys = transforms["frames"]
    size = (keys[0]["w"], keys[0]["h"])
    seconds = np.loadtxt(capture / "odometry.csv", delimiter=",", skiprows=1, usecols=0, ndmin=1)
    key_t = seconds[[f["frame"] for f in keys]]  # seconds into the video; the frames' own ``t`` counts from the first
    held = np.arange(len(keys)) % every == 0
    track = read(folder)
    sharp, fresh = score(video, track.fps)
    n = min(len(sharp), len(track.frames))
    t = track.times()[:n]
    maps = map_size(capture)
    step = thin_step(maps[0])
    known = keyframe_views(capture, keys, step)
    allowed = fresh[:n] & ~np.array([f["keyframe"] for f in track.frames[:n]]) & clear_of(t, key_t[held])
    right = np.ones(n, bool) if as_laid else put_right(track)[:n]
    usable, bound = allowed & right, dataset.read_source(capture).depth_bound
    asked = np.flatnonzero(usable)
    for some in (asked[k : k + AT_ONCE] for k in range(0, len(asked), AT_ONCE)):
        views, _ = track_views(track, some, lenses(track, some, size), size, maps, step)
        beside = np.abs(t[some][:, None] - key_t[None]).argmin(1)
        off = disagreement(views, known, beside)
        # On a real walk in a crowd half the keyframes had next to no trusted depth. 33 of the 36 frames beside them could be matched
        # to other keyframes, 29 within 2 px of the epipolar line (1.1 px in the median, the keyframes among themselves 1.0).
        usable[some] = (off <= bound) | (np.isnan(off) & right[some] & (not as_laid))
    bad = len(asked) - int(usable.sum())
    picks = pick(sharp[:n], usable, track.fps, key_t, wanted(n / track.fps))
    if not len(picks):
        say(f"The track gives the training no pictures ({int((~right).sum())} of {n} have a rough camera, {bad} a depth unlike the "
            "keyframes'): the keyframes alone")  # fmt: skip
        return None
    K = lenses(track, picks, size)
    views, moving = track_views(track, picks, K, size, maps, step)
    for name in ("transforms.json", "init.ply"):
        shutil.copyfile(out / name, out / f"{name}{KEYS}")
    write_pictures(video, track.fps, picks, out / "images", size)
    masks = dataset.write_masks(out / dataset.MASKS, moving, size, stem=STEM)
    added = [entry(f"images/{STEM}{k:05d}.jpg", K[k], views.c2w[k], size, float(t[number] - key_t[0]), number)
             for k, number in enumerate(picks.tolist())]  # fmt: skip
    centred = [f | {"cx": f["cx"] + 0.5, "cy": f["cy"] + 0.5} for f in keys]  # Brush's own way, as the track's are
    for name, frames in (
        ("transforms.json", [f for f, h in zip(centred, held, strict=True) if not h] + added),
        (dataset.HELD_OUT, [f for f, h in zip(centred, held, strict=True) if h]),
    ):
        (out / name).write_text(json.dumps({**transforms, "frames": frames}, indent=1), encoding="utf-8")
    small = (views.depth.shape[2], views.depth.shape[1])
    colours = np.concatenate([shrunk(out / "images" / "%05d.jpg", len(keys), small)[~held],
                              shrunk(out / "images" / f"{STEM}%05d.jpg", len(picks), small)])  # fmt: skip
    init = start(out, known.only(~held) + views, int((~held).sum()), colours, dataset.reach(capture))
    trained = int((~held).sum()) + len(picks)
    say(f"Track: {len(picks)} of {n} frames trained on beside {int((~held).sum())} keyframes, none within {HELD_GAP_S} s of the "
        f"{int(held.sum())} held out; left out: {int((~right).sum())} with a rough camera, {bad} for their depth"
        + f"; {init['points']:,} starting points that a keyframe confirms")  # fmt: skip
    return {"frames": len(picks), "of": n, "trained": trained, "held_out": int(held.sum()), "heldout_gap_s": HELD_GAP_S,
            "rough": int((~right).sum()), "badly_laid": bad, "masks": masks, "init": init}  # fmt: skip


def start(out: Path, views: Views, keys: int, colours: np.ndarray, reach_m: float) -> dict:
    """``init.ply`` of the set ``out`` from ``views``, ``keys`` of them keyframes (``fuse``), merged on ``build``'s grid, with ``build``'s sky. Returns
    ``points``, ``from_points``, ``asked`` (the depths that keyframes were asked about) and ``voxel_m``."""
    xyz, rgb, asked = fuse(views, keys, colours, reach_m)
    if not len(xyz):
        raise RuntimeError("no keyframe confirms a surface")
    points, shades, used = dataset.voxel_merge(xyz, rgb, dataset.VOXEL_M, dataset.MAX_POINTS)
    count = len(points)
    if (out / "sky.ply").is_file():
        sky = export.read_ply(out / "sky.ply")
        points = np.concatenate([points, np.stack([sky["x"], sky["y"], sky["z"]], 1)])
        shades = np.concatenate([shades, np.stack([sky["red"], sky["green"], sky["blue"]], 1)])
    dataset.write_ply(out / "init.ply", points, shades)
    return {"points": count, "from_points": len(xyz), "asked": asked, "voxel_m": round(used, 4)}


def drop(out: Path) -> None:
    """The training set ``out`` as ``dataset.build`` wrote it, after ``add`` or a part of it. Nothing where none were added."""
    if not (out / f"transforms.json{KEYS}").is_file():
        return
    (out / dataset.HELD_OUT).unlink(missing_ok=True)
    for name in ("transforms.json", "init.ply"):
        if (out / f"{name}{KEYS}").is_file():
            (out / f"{name}{KEYS}").replace(out / name)
    for path in [*(out / "images").glob(f"{STEM}*"), *(out / dataset.MASKS).glob(f"{STEM}*")]:
        path.unlink()
    with suppress(OSError):  # the keyframes' own masks are in it, or there is none
        (out / dataset.MASKS).rmdir()


def map_size(capture: Path) -> tuple[int, int]:
    """(width, height) of the capture's depth maps."""
    return dataset.png_size(min((capture / "depth").glob("*.png")))


def seen_by(out: Path, folder: Path, maps: tuple[int, int], reach_m: float, *, masked: bool) -> list[export.Frame]:
    """The track frames of the training set ``out`` as ``export.real`` tests a splat against them, beside the keyframes
    (``export.real_frames``): the track's depth, trusted where it is a depth and not at a silhouette."""
    listed = [f for f in dataset.real_frames(out, held_out=False) if "track" in f]
    if not listed:
        return []
    track, step = read(folder), thin_step(maps[0])
    frames = []
    for f in listed:
        depth, moving = track.maps(f["track"])
        h, w = depth.shape
        K = np.array([[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1.0]])
        K = grid_K(K, (f["w"], f["h"]), maps, step)
        left = dataset.training_mask(moving, (w, h)) if masked and moving.any() else None
        frames.append(export.Frame(
            np.linalg.inv(np.array(f["transform_matrix"])), np.array([K[0, 0], K[1, 1], K[0, 2] - 0.5, K[1, 2] - 0.5]),
            np.round(np.minimum(depth, 65.0) * 1000).astype(np.uint16),
            (depth > 0) & settle.smooth_maps({"depth": [depth]})[0], left, reach_m,
        ))  # fmt: skip
    return frames
