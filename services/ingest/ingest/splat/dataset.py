"""A LiDAR scan (Stray Scanner layout) as a Gaussian-splat training set: the sharpest frames of the
video, each with ARKit's pose and the camera's intrinsics, in nerfstudio's ``transforms.json``, and
a starting point cloud fused from the LiDAR depth.

No structure from motion is run: ARKit already knows where the camera was for every frame (metres,
gravity aligned, y up). Stray Scanner writes those poses in the OpenCV camera convention (x right,
y down, looking along +z: on 2026-10-24 the +z axis pointed along the walk, cosine 0.93, and -z
against it); nerfstudio and Brush read OpenGL's (y up, looking along -z), so the camera's y and z
axes are flipped on reading. The video's sensor is landscape, so a phone held upright gives
sideways frames; poses and intrinsics are in that same sensor frame, so nothing is turned here.

**Frames.** The video is decoded once at 480 px to score sharpness (variance of the Laplacian:
walking blurs frames), and the sharpest frame of every window of ``len / target`` frames is kept.
A second pass writes those frames at the training size and, from the same decode, a copy the size of
the depth maps (256 x 192 from Stray Scanner), for colouring the points.

**Points.** Each kept frame's depth map (millimetres) is back-projected where ARKit's
confidence is medium or high and the depth is in the LiDAR's reliable range (5.5 m), moved into the world by
the frame's pose, coloured from the frame, and merged on a voxel grid (the grid coarsens until at
most ``max_points`` remain). Beyond that range ARKit's depth is its estimate rather than a LiDAR
return (to 15 m, any confidence): a quarter of those pixels, on a 10 cm grid, seed the trees and
walls the LiDAR cannot reach, so Brush does not have to grow them from nothing, but not the pixels at a
depth step (``join.edges``): their depth is a blend of two surfaces, which seen from the side are dark streaks of
points flying between them. Brush starts from these points instead of random splats, which is what lets a forward
walk, with little parallax, train.

**Movers.** A capture of a depth model has a ``movers/`` folder (``videoscan.movers``): 255 where a pixel is
something that moved (a walker, kept at every place they stood, which is not a place). Those pixels are left out of
the points, both tiers, and of the pose check. A capture without the folder (a LiDAR phone's, and any made before
it) has no movers, and its points are what they were.

**Masks: a place without people.** The same pixels are left out of what Brush learns from: a training picture with a
mover gets a mask, ``masks/<stem>.png`` beside ``images/<stem>.jpg`` (``training_mask``, ``write_mask``), so the trained
splat holds the place and no person at any of the places they stood. Brush 0.3.0's rule, from its source at the tag
``v0.3.0``:

- lookup: the mask of ``<dir>/<stem>.<ext>`` is the file whose stem is ``<stem>`` (any extension, compared lower-cased)
  in ``<dir>/../masks/`` (``crates/brush-dataset/src/formats/mod.rs:91-104``, ``find_mask_path``;
  ``crates/brush-vfs/src/lib.rs:312``, ``files_with_stem``), looked up for each frame of ``transforms.json`` on its own
  (``crates/brush-dataset/src/formats/nerfstudio.rs:133``): a frame with no mask file is trained on whole, so a set may
  mix the two, and each picture is a batch of its own that says whether it is masked
  (``crates/brush-dataset/src/scene_loader.rs:111-117``). A picture with no mover has no mask file;
- polarity: a grey mask's value (its first channel; a mask with alpha, its alpha) becomes the picture's alpha
  (``crates/brush-dataset/src/scene.rs:136-146``), paired pixel by pixel in raster order (``zip``), so the mask is written
  at the training picture's own size; and the training loss is multiplied by that alpha
  (``crates/brush-train/src/train.rs:164-167``, ``total_err * alpha_input`` where ``batch.alpha_is_mask``): **0 is not
  learned from, 255 is**, a value between counts in proportion;
- evaluation: the held-out score is not masked. ``crates/brush-train/src/eval.rs:32-60`` compares every pixel's colour
  (``gt_rgb``, the picture's own, the mask only in its alpha, which is dropped) for the PSNR and the SSIM, so a held-out
  picture's people count as error against a splat that is trained without them (docs/splat.md).

**The video's own frames.** A video scan whose moment has its track is trained on the track's frames beside the keyframes that
``build`` takes (``dense.add``); a capture without one on ``build``'s set alone.

**Painted views.** Where the training is told to (``run.TRAIN_ON_IMAGINED``, off), a video scan whose moment has an imagined layer
with its views (``ingest.imagined.lift``: the frames a model painted where the video saw nothing, each with its mask and
camera) is trained on them too (``add_imagined``): each is a
training picture with its own intrinsics, its pose in the set's OpenGL convention, and a mask that learns its painted pixels
only. Brush 0.3.0 holds out frames by their index in ``transforms.json`` unless the set has a ``transforms_val.json``, and then
holds out exactly that file's frames (``crates/brush-dataset/src/formats/nerfstudio.rs:233-272``); so the real frames that
``--eval-split-every`` would hold out are written there, and the held-out score stays the real frames' alone.

**Check.** Points seen from one frame are projected into the next kept frame with that frame's
pose and intrinsics; their colours must match the frame's far better than at a pose turned by
5 degrees (``check``), or the conventions are wrong and training would waste the GPU.

**Other sources.** A capture made from a plain video by a depth model has the same layout and a
``capture.json`` beside ``odometry.csv`` (``read_source``). Its video can be any aspect and hold
keyframes only; its depth maps, of any size but the video's aspect, are trusted to ``reach_m``
(no far tier), its first poses are as good as any (no settling period) and its pose check tolerates
more depth error between frames.

ffmpeg does all the decoding (video, 16-bit depth PNGs, confidence), so nothing beyond numpy is
needed.
"""

from __future__ import annotations

import csv
import json
import shutil
import struct
import subprocess
import threading
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..moments.media import executable
from ..videoscan import movers, people
from ..videoscan.join import EDGE, edges
from .export import read_ply

DEPTH_W, DEPTH_H = 256, 192  # Stray Scanner's depth maps; any other capture's are read from its PNGs
ASPECT_TOL = 0.02  # how far (relative) a capture's depth maps' aspect may differ from its video's
SETTLE_S = 0.5  # seconds from the start of a Stray Scanner capture before ARKit's tracking has settled
LIDAR_DEPTH_BOUND = 0.03  # relative depth error the pose check tolerates of a LiDAR: 0.9% on 2026-10-24
# A depth model's own depth is good to a few percent of the distance (0.3% indoors and 2.9% outdoors on the
# check itself), while a wrong pose or convention gave 49% and 60%.
MODEL_DEPTH_BOUND = 0.10
FAR_DEPTH_M = 15.0  # how far ``build`` takes ARKit's estimates past the LiDAR as starting points (its far tier)
SELECT_CHARS = 8000  # the longest frame selection handed to the decoder (a Windows command line holds 32,767)
SCORE_W = 480
VOXEL_M, MAX_POINTS = (
    0.02,
    1_200_000,
)  # the starting points are merged on this grid, which grows until at most this many remain
MASKS = (
    "masks"  # the training set's folder of masks, beside ``images``, as Brush looks for them (the module's docstring)
)
# A training picture's movers are grown by this many pixels at ``LIVE_DEPTH_W`` columns before they become its mask: the masks are
# known to miss a person's lower legs and shoes (``videoscan.people``: the free-space test cannot look through what stands on a floor
# as near as its margin, and the person model's outline is tight), and a pixel of a person left in is a ghost in the place, while a
# pixel of the place left out is seen by the pictures before and after it. At 256 columns a phone's 69.4 degree lens
# (``eval/videoscan/walkers.PHONE_HFOV_DEG``) has a focal length of 185 px, so 6 px is 0.10 m, about a shoe's height, at 3 m, within
# which 82% of the people of a real walk stood (``videoscan.movers.MOVER_REACH_M``). On the simulated walk with walkers
# (``eval/videoscan/present.py``, 16 keyframes, the free-space test's movers alone: the person model does not see its box figures) it
# leaves 44.0% of the walking people's pixels in against 56.5% ungrown and throws out 5.3% of the other pixels against 1.1%
# (2: 51.2% and 2.4%; 4: 47.1% and 3.8%; 8: 41.2% and 6.8%; 12: 35.8% and 10.1%).
MASK_GROW = 6
# Painted views in the training set (``add_imagined``). Their pictures and masks are named with this stem, beside the real ones.
IMAGINED = "imagined_"
VIEWS = "views"  # the imagined layer's folder of painted views (``ingest.imagined.lift``)
HELD_OUT = "transforms_val.json"  # Brush's own name for the held-out frames (``nerfstudio.rs:234-241``)
REAL = ".real"  # the set's own files (``KEPT``), kept under this suffix while painted views are in it
KEPT = ("transforms.json", "init.ply", HELD_OUT)
# At most this many painted views for each real frame trained on. Brush takes the training views in shuffled passes, one a step
# (``crates/brush-dataset/src/scene_loader.rs:81-100``), so the share of the views that are painted is the share of the steps
# spent on them: at one for one, the real frames keep at least half of the steps (and the 81 painted frames of a clip are more
# than the 57 keyframes of a 23 s walk). A painted view learns its painted pixels alone, the share the painter reports (66% of
# the one clip measured), so a painted view counts for less than a real one in the loss. Chosen, not measured: no training with
# painted views has run on a GPU.
IMAGINED_PER_REAL = 1.0


@dataclass
class Odometry:
    frame: np.ndarray  # (n,) frame numbers, as the depth files are named
    t: np.ndarray  # (n,) seconds from the first frame
    c2w: np.ndarray  # (n, 4, 4) camera to world, OpenGL convention (converted from Stray's OpenCV), metres
    K: np.ndarray  # (n, 4) fx, fy, cx, cy at the video's resolution


@dataclass(frozen=True)
class Source:
    """What a capture's depth and poses can be trusted for."""

    settle_s: float  # seconds from the start left out: ARKit's poses before its tracking settles
    reach_m: float | None  # how far its depth is reliable; None: the LiDAR's own range
    depth_bound: float  # the depth error ``check`` tolerates between frames


def read_source(capture: Path) -> Source:
    """The limits of a capture's depth. ``capture.json`` beside ``odometry.csv`` saying
    ``"by": "depth model"`` gives its ``reach_m`` (the 98th percentile of the depths it trusts) and
    no settling period; a capture without one is a Stray Scanner's, with ARKit's."""
    path = capture / "capture.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if info.get("by") != "depth model":
        return Source(SETTLE_S, None, LIDAR_DEPTH_BOUND)
    reach = info.get("reach_m")
    if not isinstance(reach, int | float) or reach <= 0:
        raise ValueError(f"{path}: a depth model's capture needs a positive reach_m, got {reach!r}")
    return Source(0.0, float(reach), MODEL_DEPTH_BOUND)


def reach(capture: Path) -> float:
    """How far the capture's depth says what its frames saw: a depth model's ``reach_m`` (``read_source``: the 98th percentile of
    the depths it trusts, to which its mesh is fused), else ``FAR_DEPTH_M``, the farthest ``build`` takes ARKit's estimates.
    Past it lie the sky and far haze: the painted points stop there (``imagined.lift``) and a frame's untrusted depth there is
    taken as a ray seen to its end (``export.real``)."""
    found = read_source(capture).reach_m
    return FAR_DEPTH_M if found is None else found


def frame_rate(t: np.ndarray) -> float:
    """Frames a second of a capture whose frames are at ``t`` seconds: the median spacing, since a
    keyframe capture's vary. 0 for a single frame."""
    return 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 0.0


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from a PNG's header: its 8-byte signature, then the IHDR chunk's 4-byte
    length, its name and the two big-endian integers."""
    with path.open("rb") as stream:
        head = stream.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path.name} is not a PNG")
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def depth_size(depth_of: dict[int, Path], width: int, height: int) -> tuple[int, int]:
    """(width, height) of a capture's depth maps, from its first PNG's header (Stray Scanner's when
    it has none). Poses and intrinsics are scaled by one factor, the maps' width over the video's
    (``width`` x ``height``), so a capture whose maps' aspect is not the video's is refused."""
    if not depth_of:
        return DEPTH_W, DEPTH_H
    first = depth_of[min(depth_of)]
    w, h = png_size(first)
    if abs((w / h) / (width / height) - 1) > ASPECT_TOL:
        raise ValueError(
            f"{first.parent.parent}: its depth maps are {w}x{h} (aspect {w / h:.3f}) but its video is "
            f"{width}x{height} ({width / height:.3f}); they must agree to within {ASPECT_TOL:.0%}"
        )
    return w, h


def rotation(q: np.ndarray) -> np.ndarray:
    """Rotation matrices from quaternions (n, 4) as x, y, z, w."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        1,
    )


def read_odometry(capture: Path, width: int, height: int) -> Odometry:
    """``odometry.csv``: a row per video frame (time, frame, position, orientation and, from newer
    Stray Scanner versions, the frame's own intrinsics; else ``camera_matrix.csv``'s)."""
    with (capture / "odometry.csv").open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if len(r) >= 9]
    col = {name: header.index(name) for name in header}
    num = lambda r, k: float(r[col[k]]) if k in col and r[col[k]].strip() else np.nan  # noqa: E731
    data = np.array([[num(r, k) for k in ("timestamp", "x", "y", "z", "qx", "qy", "qz", "qw", "fx", "fy", "cx", "cy")]
                     for r in rows])  # fmt: skip
    frame = np.array([int(r[col["frame"]]) for r in rows])
    c2w = np.tile(np.eye(4), (len(rows), 1, 1))
    c2w[:, :3, :3] = rotation(data[:, 4:8])
    c2w[:, :3, 1:3] *= -1  # OpenCV camera axes (y down, z forward) to OpenGL's (y up, z back)
    c2w[:, :3, 3] = data[:, 1:4]
    K = data[:, 8:12]
    if not np.isfinite(K).all():
        m = np.loadtxt(capture / "camera_matrix.csv", delimiter=",")
        K = np.tile([m[0, 0], m[1, 1], m[0, 2], m[1, 2]], (len(rows), 1))
    # Intrinsics are for the video's resolution; a capture exported smaller says so by its size.
    sx, sy = width / (2 * np.median(K[:, 2])), height / (2 * np.median(K[:, 3]))
    if abs(sx - 1) > 0.05 or abs(sy - 1) > 0.05:
        K = K * [sx, sy, sx, sy]
    return Odometry(frame, data[:, 0] - data[0, 0], c2w, K)


def usable_frames(odo: Odometry, n: int, source: Source) -> np.ndarray:
    """Which of the first ``n`` frames can be used: those with a pose, from the end of the
    capture's settling period (``Source.settle_s``)."""
    return np.isfinite(odo.c2w[:n, 0, 0]) & (odo.t[:n] >= source.settle_s)


def _video_size(video: Path) -> tuple[int, int, int]:
    out = subprocess.run(
        [executable("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True, timeout=600,
    ).stdout.strip().split(",")  # fmt: skip
    return int(out[0]), int(out[1]), int(out[2])


def sharpness(video: Path, width: int, height: int) -> np.ndarray:
    """Variance of the Laplacian of every frame, at ``SCORE_W`` px across."""
    h = round(height * SCORE_W / width / 2) * 2
    size = SCORE_W * h
    proc = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-i", str(video), "-vf", f"scale={SCORE_W}:{h},format=gray",
         "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    scores = []
    assert proc.stdout is not None
    while chunk := proc.stdout.read(size):
        if len(chunk) < size:
            break
        g = np.frombuffer(chunk, np.uint8).reshape(h, SCORE_W).astype(np.float32)
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        scores.append(float(lap.var()))
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {video.name}")
    return np.array(scores)


def choose(scores: np.ndarray, target: int, usable: np.ndarray) -> np.ndarray:
    """The sharpest frame of each of ``target`` equal windows of the usable frames. A video can
    decode to fewer frames than its poses: frames without a score are not usable."""
    frames = np.nonzero(usable[: len(scores)])[0]
    edges = np.linspace(0, len(frames), min(target, len(frames)) + 1).astype(int)
    picked = [
        int(frames[a + np.argmax(scores[frames[a:b]])]) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a
    ]
    return np.array(picked, dtype=int)


def extract(
    video: Path,
    picks: np.ndarray,
    images: Path,
    size: tuple[int, int],
    small_size: tuple[int, int] = (DEPTH_W, DEPTH_H),
) -> np.ndarray:
    """Write the picked frames as JPEGs at ``size`` (``images/00000.jpg``...) and return them at
    ``small_size``, the depth maps' size, RGB, for colouring the points.

    One ffmpeg decodes every frame in order (the same frames, counted the same way, as
    ``sharpness``) and the picked ones are passed to a second that writes them. No frame list is
    given to ffmpeg: a ``select`` expression of 420 terms is refused by some builds ("Cannot
    allocate memory", FFmpeg on Windows, 2026-10-25)."""
    images.mkdir(parents=True, exist_ok=True)
    width, height = size
    frame_bytes = width * height * 3
    wanted = {int(i) for i in picks}
    last = max(wanted)
    decode = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-i", str(video),
         "-vf", f"scale={width}:{height}:flags=lanczos,format=rgb24", "-fps_mode", "passthrough",
         "-f", "rawvideo", "pipe:1"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    encode = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "1", "-i", "pipe:0",
         "-filter_complex", f"[0:v]split=2[big][b];[b]scale={small_size[0]}:{small_size[1]}:flags=area,format=rgb24[small]",
         "-map", "[big]", "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0", str(images / "%05d.jpg"),
         "-map", "[small]", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )  # fmt: skip
    assert decode.stdout is not None and encode.stdin is not None and encode.stdout is not None
    out: list[bytes] = []
    reader = threading.Thread(target=lambda: out.append(encode.stdout.read()), daemon=True)  # type: ignore[union-attr]
    reader.start()
    sent = index = 0
    try:
        while index <= last and len(frame := decode.stdout.read(frame_bytes)) == frame_bytes:
            if index in wanted:
                encode.stdin.write(frame)
                sent += 1
            index += 1
    finally:
        encode.stdin.close()
        if decode.poll() is None:
            decode.kill()  # the frames after the last pick are not needed
        decode.wait()
        decode.stdout.close()
        reader.join()
    if encode.wait() != 0 or sent != len(wanted):
        raise RuntimeError(f"ffmpeg could not extract frames from {video.name} ({sent} of {len(wanted)} written)")
    small = np.frombuffer(out[0] if out else b"", np.uint8).reshape(-1, small_size[1], small_size[0], 3)
    if len(small) != len(picks):
        raise RuntimeError(f"expected {len(picks)} frames from {video.name}, got {len(small)}")
    return small


def frames_at(
    video: Path, picks: np.ndarray, size: tuple[int, int] = (DEPTH_W, DEPTH_H)
) -> tuple[np.ndarray, np.ndarray]:
    """The picked frames (decoded frame numbers, counted as in ``sharpness``) at ``size``, RGB, and
    whether each was decoded (a video can decode a frame short of its packet count). When the picks
    fit in a command line, the decoder scales and hands over only those; else every frame up to
    the last pick, the others dropped here."""
    width, height = size
    frame_bytes = width * height * 3
    wanted = {int(i): k for k, i in enumerate(picks)}
    out = np.zeros((len(picks), height, width, 3), np.uint8)
    select = "+".join(f"eq(n\\,{i})" for i in sorted(wanted))
    few = 0 < len(select) <= SELECT_CHARS
    decode = subprocess.Popen(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-i", str(video),
         "-vf", (f"select='{select}'," if few else "") + f"scale={width}:{height}:flags=area,format=rgb24",
         "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert decode.stdout is not None
    found = np.zeros(len(picks), bool)
    try:
        for index in sorted(wanted) if few else range(max(wanted, default=-1) + 1):
            if len(frame := decode.stdout.read(frame_bytes)) != frame_bytes:
                break
            if index in wanted:
                out[wanted[index]] = np.frombuffer(frame, np.uint8).reshape(height, width, 3)
                found[wanted[index]] = True
    finally:
        if decode.poll() is None:
            decode.kill()
        decode.wait()
        decode.stdout.close()
    if found.sum() < len(picks) - 1:
        raise RuntimeError(f"{video.name}: {int(found.sum())} of {len(picks)} frames decoded")
    return out, found


def read_movers(capture: Path, frames: list[int], shape: tuple[int, int]) -> np.ndarray | None:
    """Where the capture's ``movers/NNNNNN.png`` says the pixels of ``frames`` (numbers, as the depth files are named)
    moved: bool (n, h, w), ``shape`` being the depth maps' (h, w). None for a capture without the folder or the files:
    no movers. A frame whose file is missing has none. Raises ValueError for maps of another size than the depth's."""
    paths = [capture / "movers" / f"{frame:06d}.png" for frame in frames]
    have = [p.is_file() for p in paths]
    if not any(have):
        return None
    found = read_maps([p for p in paths if p.is_file()], "gray", "u1") > 0
    if found.shape[1:] != tuple(shape):
        raise ValueError(f"{capture.name}: its movers are {found.shape[2]}x{found.shape[1]} but its depth is "
                         f"{shape[1]}x{shape[0]}; they must be the one size")  # fmt: skip
    out = np.zeros((len(paths), *shape), bool)
    out[have] = found
    return out


def training_mask(moving: np.ndarray, size: tuple[int, int], grow: int = MASK_GROW) -> np.ndarray:
    """What Brush is not to learn from in a training picture ``size`` (width, height) px: its capture's movers (bool, at the
    depth map's (h, w), ``read_movers``) grown by ``grow`` pixels at ``LIVE_DEPTH_W`` columns (``movers.band`` scales it to the
    map; ``MASK_GROW``, which the eval sweeps) and then resized to the picture (``people.fit``). Bool (height, width), true
    where it is left out."""
    grown = movers.grow(moving, movers.band(moving.shape[1], grow)) if grow and moving.any() else moving
    return people.fit(grown, (size[1], size[0]))


def write_mask(path: Path, left_out: np.ndarray) -> None:
    """``left_out`` (h, w, bool) as Brush's mask: an 8-bit grey PNG, 0 where Brush does not learn and 255 where it does (the
    module's docstring). Written here, with zlib, as the format's own two chunks (IHDR, a grey image of depth 8; IDAT, rows
    each led by filter byte 0): the core has no image library, and one picture's mask needs no decoder."""
    h, w = left_out.shape
    rows = np.zeros((h, w + 1), np.uint8)
    rows[:, 1:] = np.where(left_out, 0, 255)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + head + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b"")
    )


def write_masks(folder: Path, moving: np.ndarray, size: tuple[int, int], *, stem: str = "") -> dict:
    """The masks of the training pictures whose movers are ``moving`` (n, h, w; bool at the depth map's size, in the
    pictures' order) at the pictures' ``size`` (width, height): ``folder/NNNNN.png`` for each picture with a mover, named as
    ``extract`` names the picture (after ``stem``, where the pictures' names begin with one), and none for a picture without one
    (Brush trains on it whole). Returns ``pictures`` (how many have a mask) and ``share``, the mean share of the training
    pictures' pixels left out."""
    written, left = 0, 0.0
    for k, frame in enumerate(moving):
        if not frame.any():
            continue
        mask = training_mask(frame, size)
        folder.mkdir(parents=True, exist_ok=True)
        write_mask(folder / f"{stem}{k:05d}.png", mask)
        written += 1
        left += float(mask.mean())
    return {"pictures": written, "share": round(left / len(moving), 4) if len(moving) else 0.0}


def read_maps(paths: list[Path], pix_fmt: str, dtype: str) -> np.ndarray:
    """PNGs (depth: 16-bit, confidence: 8-bit) decoded by one ffmpeg, in order, at the size of the first one: a capture's maps are all the one
    size (``depth_size``). It is given their bytes, not their names: it reads a % in a path as a pattern, and a quote as a name's end."""
    raw = subprocess.run(
        [executable("ffmpeg"), "-v", "fatal", "-f", "image2pipe", "-c:v", "png", "-i", "pipe:0", "-fps_mode", "passthrough",
         "-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1"],
        input=b"".join(p.read_bytes() for p in paths), check=True, capture_output=True, timeout=1800,
    ).stdout  # fmt: skip
    width, height = png_size(paths[0])
    maps = np.frombuffer(raw, dtype).reshape(-1, height, width)
    if len(maps) != len(paths):
        raise RuntimeError(f"expected {len(paths)} maps, decoded {len(maps)}")
    return maps


def read_confidence(capture: Path, frames: list[int]) -> np.ndarray | None:
    """The confidence maps (0 to 2) of the given frames, in order; None for a capture that has none of them. A frame whose own map is missing
    gets zeros, so that its depth is not used: nothing says how good it is. (All the frames' depth was taken as sure when one map was lost.)"""
    paths = [capture / "confidence" / f"{frame:06d}.png" for frame in frames]
    have = [k for k, path in enumerate(paths) if path.is_file()]
    if not have:
        return None
    found = read_maps([paths[k] for k in have], "gray", "u1")
    if len(have) == len(paths):
        return found
    maps = np.zeros((len(paths), *found.shape[1:]), np.uint8)
    maps[have] = found
    return maps


def unproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, K: np.ndarray, c2w: np.ndarray, s: float) -> np.ndarray:
    """World points of depth-map pixels (u, v) at depth z; K at the video's resolution, ``s`` the
    depth map's width over the video's."""
    fx, fy, cx, cy = K
    x = ((u + 0.5) / s - 0.5 - cx) / fx * z
    y = ((v + 0.5) / s - 0.5 - cy) / fy * z
    cam = np.stack([x, -y, -z], 1)  # OpenCV (y down, z forward) to OpenGL (y up, z back)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def back_project(depth_m: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray, s: float) -> np.ndarray:
    """World points (m, 3) of one depth map where ``mask``, in ``np.nonzero(mask)`` order."""
    v, u = np.nonzero(mask)
    return unproject(u, v, depth_m[v, u], K, c2w, s)


def voxel_merge(xyz: np.ndarray, rgb: np.ndarray, size: float, cap: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Average points and colours per voxel; the voxel grows until at most ``cap`` remain."""
    while True:
        keys = np.floor((xyz - xyz.min(0)) / size).astype(np.int64)
        span = keys.max(0) + 1
        flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
        uniq, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
        if len(uniq) <= cap:
            break
        size *= float(np.sqrt(len(uniq) / cap)) * 1.05
    out_xyz = np.stack([np.bincount(inverse, xyz[:, k], len(uniq)) for k in range(3)], 1) / counts[:, None]
    out_rgb = np.stack([np.bincount(inverse, rgb[:, k], len(uniq)) for k in range(3)], 1) / counts[:, None]
    return out_xyz.astype(np.float32), np.clip(np.round(out_rgb), 0, 255).astype(np.uint8), size


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """A binary point cloud: x, y, z as floats, red, green, blue as bytes."""
    record = np.zeros(
        len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    record["x"], record["y"], record["z"] = xyz.T
    record["red"], record["green"], record["blue"] = rgb.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")  # fmt: skip
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(record.tobytes())


def project(
    points: np.ndarray, K: np.ndarray, c2w: np.ndarray, s: float, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel coordinates at the depth maps' size of world points seen by a camera, and whether
    each is in front of it and inside the frame. ``shape``: the maps' rows and columns."""
    fx, fy, cx, cy = K
    w2c = np.linalg.inv(c2w)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = -cam[:, 2]
    zs = np.where(z > 1e-3, z, 1.0)
    u = ((cam[:, 0] / zs) * fx + cx + 0.5) * s - 0.5
    v = ((-cam[:, 1] / zs) * fy + cy + 0.5) * s - 0.5
    inside = (z > 0.05) & (u >= 0) & (u <= shape[1] - 1) & (v >= 0) & (v <= shape[0] - 1)
    return u, v, inside


def sky_shell(
    positions: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray,
    images: np.ndarray,
    s: float,
    *,
    count: int = 150_000,
    lowest_deg: float = -10.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Points on a sphere far around the walk (three times its reach from its middle), above
    ``lowest_deg`` of elevation, each coloured from the kept frame that looks most directly at it;
    points no frame sees are left out.

    Brush renders on black and starts only from these points: with nothing past the LiDAR's 15 m,
    the sky between the trees starts black and is learned as floaters in front of them, which the
    held-out frames do not see (2026-10-24: 14.6 dB PSNR, SSIM 0.21 at 9,000 steps)."""
    centre = positions.mean(0)
    radius = max(100.0, 3.0 * float(np.linalg.norm(positions - centre, axis=1).max()))
    floor = np.sin(np.radians(lowest_deg))
    total = int(count * 2 / (1 - floor))  # an even spread over the whole sphere, the cap above ``floor`` kept
    i = np.arange(total) + 0.5
    y = 1 - 2 * i / total
    ring = np.sqrt(np.clip(1 - y * y, 0, None))
    phi = i * np.pi * (3 - np.sqrt(5))
    keep = y >= floor
    points = centre + radius * np.stack([ring * np.cos(phi), y, ring * np.sin(phi)], 1)[keep]
    best = np.full(len(points), -np.inf)
    colours = np.zeros((len(points), 3), np.uint8)
    for k in range(len(c2w)):
        u, v, inside = project(points, K[k], c2w[k], s, images.shape[1:3])
        if not inside.any():
            continue
        ahead = -c2w[k][:3, 2]
        towards = points[inside] - c2w[k][:3, 3]
        aligned = towards @ ahead / np.linalg.norm(towards, axis=1)
        idx = np.nonzero(inside)[0]
        better = aligned > best[idx]
        idx = idx[better]
        best[idx] = aligned[better]
        colours[idx] = images[k][np.round(v[idx]).astype(int), np.round(u[idx]).astype(int)]
    seen = np.isfinite(best)
    return points[seen].astype(np.float32), colours[seen], radius


def depth_error(
    points: np.ndarray, K: np.ndarray, c2w: np.ndarray, depth_m: np.ndarray, good: np.ndarray, s: float
) -> float | None:
    """Median relative difference between the depth world points should have in a frame and the
    depth its LiDAR measured there (``good``: pixels to trust). None when too few land in it."""
    u, v, inside = project(points, K, c2w, s, depth_m.shape)
    w2c = np.linalg.inv(c2w)
    z = -(points[inside] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    ui, vi = np.round(u[inside]).astype(int), np.round(v[inside]).astype(int)
    measured = depth_m[vi, ui]
    keep = good[vi, ui]
    if keep.sum() < 50:
        return None
    return float(np.median(np.abs(z[keep] - measured[keep]) / measured[keep]))


def turned(c2w: np.ndarray, degrees: float) -> np.ndarray:
    """The pose turned about the world's up axis by ``degrees``."""
    a = np.radians(degrees)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    out = c2w.copy()
    out[:3, :3] = R @ c2w[:3, :3]
    return out


def tilted(c2w: np.ndarray, degrees: float) -> np.ndarray:
    """The pose pitched about the camera's own x axis by ``degrees``."""
    a = np.radians(degrees)
    out = c2w.copy()
    out[:3, :3] = c2w[:3, :3] @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return out


MIRROR = np.diag([1.0, -1.0, -1.0, 1.0])


def colour_error(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    colours: np.ndarray,
    K_from: np.ndarray,
    c2w_from: np.ndarray,
    image: np.ndarray,
    K_to: np.ndarray,
    c2w_to: np.ndarray,
    s: float,
) -> float | None:
    """Mean colour difference of depth pixels of one frame carried into another (both poses as
    given), against that frame's colours there."""
    points = unproject(u, v, z, K_from, c2w_from, s)
    pu, pv, inside = project(points, K_to, c2w_to, s, image.shape[:2])
    if inside.sum() < 50:
        return None
    got = image[np.round(pv[inside]).astype(int), np.round(pu[inside]).astype(int)].astype(np.float32)
    return float(np.abs(got - colours[inside].astype(np.float32)).mean())


def check(samples: list[dict], s: float, depth_bound: float) -> dict:
    """Do poses and intrinsics agree with the LiDAR and the video? Depth pixels of one kept frame
    are carried into the next.

    - Geometry: the depth they should have there against the depth measured there, at the
      recorded pose and at two wrong ones (a second later; tilted 5 degrees, since a flat floor
      looks the same a second later). On 2026-10-24: 0.9% against 9.4% a second later. The
      recorded pose's must be under ``depth_bound``, the capture's (``Source.depth_bound``).
    - Colour: the frame's colours there against theirs, with the poses read in this convention
      and in the mirrored one (OpenCV against OpenGL axes). Geometry alone cannot tell those apart
      over flat ground, walking forward and walking backward fit it alike; the picture can. On
      2026-10-24: 25.3 against 39.3 (8-bit levels).
    """
    now, later, tilt, colour, mirrored = [], [], [], [], []
    for x in samples:
        err = lambda pose: depth_error(x["points"], x["K_to"], pose, x["depth_to"], x["good_to"], s)  # noqa: E731,B023
        a, b = err(x["c2w_to"]), err(x["c2w_later"])
        # Pitched, a vertical wall keeps its depths; turned, a floor does: the worse of the two.
        c = [e for e in (err(tilted(x["c2w_to"], 5.0)), err(turned(x["c2w_to"], 5.0))) if e is not None]
        if a is not None:
            now.append(a)
        if b is not None:
            later.append(b)
        if c:
            tilt.append(max(c))
        c = colour_error(
            x["u"], x["v"], x["z"], x["colours"], x["K_from"], x["c2w_from"], x["image_to"], x["K_to"], x["c2w_to"], s
        )
        m = colour_error(x["u"], x["v"], x["z"], x["colours"], x["K_from"], x["c2w_from"] @ MIRROR, x["image_to"], x["K_to"],
                         x["c2w_to"] @ MIRROR, s)  # fmt: skip
        if c is not None and m is not None:
            colour.append(c)
            mirrored.append(m)
    if len(now) < 5 or len(colour) < 5:
        return {"pairs": len(now), "ok": False, "reason": "too few frames see the same points"}
    error = float(np.median(now))
    base = max(float(np.median(later)) if later else 0.0, float(np.median(tilt)) if tilt else 0.0) or float("inf")
    c, m = float(np.median(colour)), float(np.median(mirrored))
    # The wrong-pose error is reported, not required: a corridor seen from a level camera keeps its
    # depths under small turns (on 2026-10-24 it was 7 times the true pose's; in a synthetic hall,
    # barely more). The colour test is what tells a mirrored convention, the depth bound what
    # tells wrong intrinsics or depth from another frame.
    return {"pairs": len(now), "depth_error": round(error, 4), "wrong_pose_error": round(base, 4),
            "colour_error": round(c, 2), "mirrored_colour_error": round(m, 2),
            "ok": error < depth_bound and c < 0.85 * m}  # fmt: skip


def build(
    capture: Path,
    out: Path,
    *,
    target: int = 1260,
    long_side: int = 1440,
    max_depth_m: float = 5.5,
    min_confidence: int = 1,
    voxel_m: float = VOXEL_M,
    max_points: int = MAX_POINTS,
    far_depth_m: float = FAR_DEPTH_M,
    far_voxel_m: float = 0.10,
    far_points: int = 300_000,
    sky_points: int = 150_000,
    video: Path | None = None,
    say: Callable[[str], None] = print,
) -> dict:
    """Write ``out/transforms.json``, ``out/images/``, ``out/init.ply`` (Brush's starting points),
    ``out/lidar.ply`` (the LiDAR's returns only) and, for a capture with movers, ``out/masks/`` (``write_masks``) from a
    capture folder; returns what was made, with the pose check and ``masks`` (``write_masks``' answer, None for a capture
    without movers). ``video``: the capture's video when it is kept elsewhere (a moment's
    ``video.mp4``). A depth model's capture (``read_source``) is fused to its own ``reach_m`` in
    place of ``max_depth_m``, with no far points. Raises ValueError for a capture whose depth maps
    do not have its video's aspect."""
    video = video or capture / "rgb.mp4"
    width, height, count = _video_size(video)
    odo = read_odometry(capture, width, height)
    n = min(count, len(odo.frame))
    depth_of = {int(p.stem): p for p in (capture / "depth").glob("*.png")} if (capture / "depth").is_dir() else {}
    dw, dh = depth_size(depth_of, width, height)  # before the slow part: a capture it refuses costs nothing
    source = read_source(capture)
    near_m = max_depth_m if source.reach_m is None else source.reach_m
    far_m = far_depth_m if source.reach_m is None else near_m  # a depth model's depth has no tier past its reach
    # The check needs 5 pairs: a model's keyframes, a second apart, are used in every pair, not every third.
    pair_every = 3 if source.reach_m is None else 1
    lidar = "LiDAR " if source.reach_m is None else ""  # what the log calls a scanner's depth
    say(f"Scoring {n} frames for sharpness")
    scores = sharpness(video, width, height)[:n]
    n = len(scores)  # a video can decode a frame short of its packet count
    # ARKit's first poses come before tracking settles (on 2026-10-24 the first looked 34 degrees
    # down, a second later 8): frames from the first half second are not trained on.
    usable = usable_frames(odo, n, source)
    picks = choose(scores, target, usable)
    scale = min(1.0, long_side / max(width, height))  # never larger than the video
    size = (round(width * scale / 2) * 2, round(height * scale / 2) * 2)
    say(f"Writing {len(picks)} frames at {size[0]}x{size[1]}")
    small = extract(video, picks, out / "images", size, (dw, dh))

    frames = []
    for k, i in enumerate(picks):
        fx, fy, cx, cy = odo.K[i]
        frames.append({
            "file_path": f"images/{k:05d}.jpg",
            "transform_matrix": [[round(float(v), 7) for v in row] for row in odo.c2w[i]],
            "fl_x": fx * size[0] / width, "fl_y": fy * size[1] / height,
            "cx": (cx + 0.5) * size[0] / width - 0.5, "cy": (cy + 0.5) * size[1] / height - 0.5,
            "w": size[0], "h": size[1],
            "t": round(float(odo.t[i]), 4), "frame": int(odo.frame[i]),
        })  # fmt: skip

    with_depth = [k for k, i in enumerate(picks) if int(odo.frame[i]) in depth_of]
    moving_all = read_movers(capture, [int(odo.frame[i]) for i in picks], (dh, dw))
    masks = write_masks(out / MASKS, moving_all, size) if moving_all is not None else None
    points: list[np.ndarray] = []
    colours: list[np.ndarray] = []
    far: list[np.ndarray] = []
    far_colours: list[np.ndarray] = []
    samples = []
    init = None
    if with_depth:
        say(f"Fusing {lidar}depth from {len(with_depth)} frames")
        depth = read_maps([depth_of[int(odo.frame[picks[k]])] for k in with_depth], "gray16le", "<u2")
        conf = read_confidence(capture, [int(odo.frame[picks[k]]) for k in with_depth])
        moving = None if moving_all is None else moving_all[with_depth]
        rng = np.random.default_rng(0)
        # Frames about 0.9 s apart are compared: closer, a wrong pose barely moves anything.
        duration = float(odo.t[picks[-1]] - odo.t[picks[0]]) or 1.0
        gap = max(1, round(0.9 * len(with_depth) / duration))
        for j, k in enumerate(with_depth):
            i = picks[k]
            d = depth[j].astype(np.float32) / 1000.0
            mask = (d > 0.2) & (d < near_m)
            if conf is not None:
                mask &= conf[j] >= min_confidence
            if moving is not None:
                mask &= ~moving[j]
            pts = back_project(d, odo.K[i], odo.c2w[i], mask, dw / width)
            v, u = np.nonzero(mask)
            col = small[k][v, u]
            points.append(pts)
            colours.append(col)
            # ARKit marks most of what is past the LiDAR as low confidence: as seeds they only
            # need to be near, so any confidence will do.
            beyond = (d >= near_m) & (d < far_m) & (rng.random(d.shape) < 0.25) & (edges(d) < EDGE)
            if moving is not None:
                beyond &= ~moving[j]
            if beyond.any():
                fv, fu = np.nonzero(beyond)
                far.append(back_project(d, odo.K[i], odo.c2w[i], beyond, dw / width))
                far_colours.append(small[k][fv, fu])
            if j + gap < len(with_depth) and len(pts) and j % pair_every == 0:
                nxt = picks[with_depth[j + gap]]
                pick = np.sort(rng.choice(len(pts), min(3000, len(pts)), replace=False))
                d_next = depth[j + gap].astype(np.float32) / 1000.0
                good = (d_next > 0.2) & (d_next < near_m) & (conf[j + gap] >= 2 if conf is not None else True)
                if moving is not None:
                    good &= ~moving[j + gap]
                samples.append({
                    "points": pts[pick], "u": u[pick], "v": v[pick], "z": d[v[pick], u[pick]], "colours": col[pick],
                    "K_from": odo.K[i], "c2w_from": odo.c2w[i],
                    "K_to": odo.K[nxt], "c2w_to": odo.c2w[nxt], "c2w_later": odo.c2w[min(nxt + 30, n - 1)],
                    "depth_to": d_next, "good_to": good, "image_to": small[with_depth[j + gap]],
                })  # fmt: skip
        xyz = np.concatenate(points)
        rgb = np.concatenate(colours).astype(np.float64)
        merged, merged_rgb, used = voxel_merge(xyz, rgb, voxel_m, max_points)
        init = {"points": int(len(merged)), "from_points": int(len(xyz)), "voxel_m": round(used, 4), "far_points": 0}
        write_ply(out / "lidar.ply", merged, merged_rgb)  # the LiDAR's own returns, for the preview
        if far:
            fxyz, frgb, far_used = voxel_merge(
                np.concatenate(far), np.concatenate(far_colours).astype(np.float64), far_voxel_m, far_points
            )
            write_ply(out / "far.ply", fxyz, frgb)
            merged = np.concatenate([merged, fxyz])
            merged_rgb = np.concatenate([merged_rgb, frgb])
            init["far_points"] = int(len(fxyz))
            init["far_voxel_m"] = round(far_used, 4)
        if sky_points:
            sxyz, srgb, radius = sky_shell(odo.c2w[picks, :3, 3], odo.K[picks], odo.c2w[picks], small, dw / width,
                                           count=sky_points)  # fmt: skip
            write_ply(out / "sky.ply", sxyz, srgb)
            merged = np.concatenate([merged, sxyz])
            merged_rgb = np.concatenate([merged_rgb, srgb])
            init["sky_points"] = int(len(sxyz))
            init["sky_radius_m"] = round(radius, 1)
        write_ply(out / "init.ply", merged, merged_rgb)
        say(
            f"Starting cloud: {init['points']:,} {lidar or 'depth '}points from {len(xyz):,} (voxel {used * 100:.1f} cm),"
            f" {init['far_points']:,} beyond its range and {init.get('sky_points', 0):,} on the sky"
            f" {init.get('sky_radius_m', 0):.0f} m out"
        )

    transforms = {"camera_model": "OPENCV", "frames": frames}
    if init:
        transforms["ply_file_path"] = "init.ply"
    (out / "transforms.json").write_text(json.dumps(transforms, indent=1), encoding="utf-8")
    verdict = check(samples, dw / width, source.depth_bound) if samples else {"pairs": 0, "ok": None}
    span = odo.c2w[picks, :3, 3]
    return {
        "frames": len(picks),
        "size": list(size),
        "video_frames": n,
        "sharpness": {
            "kept_median": round(float(np.median(scores[picks])), 1),
            "all_median": round(float(np.median(scores)), 1),
        },
        "path_m": round(float(np.linalg.norm(np.diff(odo.c2w[:n, :3, 3], axis=0), axis=1).sum()), 1),
        "extent_m": [round(float(v), 1) for v in span.max(0) - span.min(0)],
        "init": init,
        "check": verdict,
        "masks": masks,  # None: the capture has no movers
    }


# Painted views (``add_imagined``): what an imagined layer (``ingest.imagined.lift``) adds to the training set ``build`` wrote.

CONVENTION = "opencv"  # C1's ``cameras.convention``: camera axes x right, y down, looking along +z


def imagined_cameras(cameras: dict) -> np.ndarray:
    """The camera-to-world matrices (n, 4, 4) of an imagined request's ``cameras`` (``request.json``, kept as the views'
    ``cameras.json``) in OpenGL's convention, the training set's: ``convention`` must be the token ``CONVENTION`` (OpenCV's
    axes), whose y and z axes are flipped as Stray Scanner's are (``read_odometry``). ValueError, saying what it found, for
    anything else: a pose read in the wrong axes trains a painted view looking the wrong way."""
    if cameras.get("convention") != CONVENTION:
        raise ValueError(f"the painted views' cameras.convention is {cameras.get('convention')!r}, not {CONVENTION!r}")
    return np.asarray(cameras["c2w"], np.float64).reshape(-1, 4, 4) @ MIRROR


def add_imagined(out: Path, layer: Path, every: int, say: Callable[[str], None] = print) -> dict | None:
    """Put the painted views of an imagined layer ``layer`` (``moments/<id>/imagined``: ``views/`` and ``points.bin``) into the
    training set ``out`` that ``build`` wrote, with Brush's held-out frames written by hand (the module's docstring):

    - held out: the real frames whose index is a multiple of ``every`` (those ``--eval-split-every`` holds out of the set without
      painted views) go to ``HELD_OUT``, or stay there where the set has one already (``dense.add``); Brush then splits nothing off
      ``transforms.json``, so no painted view is held out;
    - painted views: at most ``IMAGINED_PER_REAL`` for each real frame left to train on, evenly through the clip, as
      ``images/imagined_NNNNN.jpg`` with the request's intrinsics and their poses in OpenGL's convention (``imagined_cameras``),
      each with ``"imagined": true`` and its mask, 255 where painted and 0 where real, as ``masks/imagined_NNNNN.png``;
    - starting points: the layer's points (painted pixels on the mesh and lifted by the depth models) added to ``init.ply``.

    The set's own ``transforms.json``, ``init.ply`` and ``HELD_OUT`` are kept beside them (``REAL``) for ``drop_imagined``. Returns ``views`` (how
    many went in), ``of`` (how many the layer has), ``held_out`` and ``points``; None, said, where the layer has no views (painted
    before they were kept) or its cameras cannot be read."""
    from ..imagined.lift import RECORD  # the points' layout: ``imagined.lift`` imports this module

    views = layer / VIEWS
    try:
        cameras = json.loads((views / "cameras.json").read_text(encoding="utf-8"))
        c2w = imagined_cameras(cameras)
        (w, h), K, times = cameras["size"], np.asarray(cameras["K"], np.float64), cameras["t"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        say(f"The painted views are not trained on: {error}")
        return None
    if not all((views / f"{k:05d}.jpg").is_file() and (views / f"{k:05d}.png").is_file() for k in range(len(c2w))):
        say(f"The painted views are not trained on: {views} lacks a picture or a mask of one of its {len(c2w)} cameras")
        return None
    transforms = json.loads((out / "transforms.json").read_text(encoding="utf-8"))
    real = transforms["frames"]
    if (out / HELD_OUT).is_file():
        held, kept = json.loads((out / HELD_OUT).read_text(encoding="utf-8"))["frames"], real
    else:
        held, kept = [f for k, f in enumerate(real) if k % every == 0], [f for k, f in enumerate(real) if k % every]
    count = min(len(c2w), int(IMAGINED_PER_REAL * len(kept)))
    picks = np.unique(np.linspace(0, len(c2w) - 1, count).round().astype(int)) if count else np.zeros(0, int)
    painted = []
    for k in picks.tolist():
        stem = f"{IMAGINED}{k:05d}"
        (out / MASKS).mkdir(exist_ok=True)
        shutil.copyfile(views / f"{k:05d}.jpg", out / "images" / f"{stem}.jpg")
        shutil.copyfile(views / f"{k:05d}.png", out / MASKS / f"{stem}.png")
        painted.append({
            "file_path": f"images/{stem}.jpg", "transform_matrix": [[round(float(v), 7) for v in row] for row in c2w[k]],
            "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]), "w": int(w), "h": int(h),
            "t": times[k], "imagined": True,
        })  # fmt: skip
    for name in KEPT:
        if (out / name).is_file():
            shutil.copyfile(out / name, out / f"{name}{REAL}")
    points = np.frombuffer((layer / "points.bin").read_bytes(), RECORD) if (layer / "points.bin").is_file() else None
    if points is not None and len(points) and (out / "init.ply").is_file():
        init = read_ply(out / "init.ply")
        xyz = np.concatenate([np.stack([init["x"], init["y"], init["z"]], 1), points["xyz"]])
        rgb = np.concatenate([np.stack([init["red"], init["green"], init["blue"]], 1), points["rgb"]])
        write_ply(out / "init.ply", xyz, rgb)
    for name, frames in ((HELD_OUT, held), ("transforms.json", kept + painted)):
        (out / name).write_text(json.dumps({**transforms, "frames": frames}, indent=1), encoding="utf-8")
    added = 0 if points is None or not (out / "init.ply").is_file() else len(points)
    say(f"Painted views: {len(picks)} of {len(c2w)} trained on beside {len(kept)} real frames, {len(held)} real frames "
        f"held out, {added:,} starting points")  # fmt: skip
    return {"views": len(picks), "of": len(c2w), "held_out": len(held), "points": added}


def drop_imagined(out: Path) -> None:
    """The training set ``out`` as it was before ``add_imagined``: its own ``transforms.json``, ``init.ply`` and ``HELD_OUT`` (none
    for a set of ``build``'s alone), and no painted view. Nothing where none were added."""
    if not (out / f"transforms.json{REAL}").is_file():
        return
    (out / HELD_OUT).unlink(missing_ok=True)
    for name in KEPT:
        if (out / f"{name}{REAL}").is_file():
            (out / f"{name}{REAL}").replace(out / name)
    for path in [*(out / "images").glob(f"{IMAGINED}*"), *(out / MASKS).glob(f"{IMAGINED}*")]:
        path.unlink()


def real_frames(out: Path, *, held_out: bool = True) -> list[dict]:
    """The real frames of the training set ``out``, in order of their pictures' names (``build``'s keyframes, each with its
    ``frame``, then the track's, each with its ``track``: ``dense.add``): those of ``transforms.json`` that are not painted views
    and, with ``held_out``, those of ``HELD_OUT``."""
    files = ["transforms.json", HELD_OUT] if held_out else ["transforms.json"]
    frames = [f for name in files if (out / name).is_file()
              for f in json.loads((out / name).read_text(encoding="utf-8"))["frames"] if not f.get("imagined")]  # fmt: skip
    return sorted(frames, key=lambda f: f["file_path"])


def trained_frames(out: Path) -> list[dict]:
    """The frames of the training set ``out`` that Brush reads from ``transforms.json``, in its order."""
    return json.loads((out / "transforms.json").read_text(encoding="utf-8"))["frames"]


# The held-out score without the people (``people_free_psnr``).

SCORED_MIN = 0.05  # a held-out picture with less of itself outside its mask than this is not scored


def people_free_psnr(out: Path, renders: Path) -> float | None:
    """The PSNR (dB, the mean over the held-out pictures, as Brush's own is) of the training set ``out``'s held-out pictures
    against ``renders`` (Brush's: ``--eval-save-to-disk``'s ``<stem>.png``) over the pixels no mask leaves out. Brush's own score
    counts the people in those pictures as error against a splat trained without them. A picture is read at its render's size.
    None where no held-out picture has its render."""
    scores = []
    for picture in sorted((out / "images").glob("*.jpg")):
        render = renders / f"{picture.stem}.png"
        if not render.is_file():
            continue
        w, h = png_size(render)
        drawn, true = read_picture(render, (w, h)), read_picture(picture, (w, h))
        mask = out / MASKS / f"{picture.stem}.png"
        seen = read_picture(mask, (w, h))[..., 0] > 127 if mask.is_file() else np.ones((h, w), bool)
        if seen.mean() >= SCORED_MIN:
            error = float(((drawn[seen].astype(np.float64) - true[seen]) ** 2).mean())
            scores.append(10 * np.log10(255.0**2 / max(error, 1e-9)))
    return round(float(np.mean(scores)), 2) if scores else None


def read_picture(path: Path, size: tuple[int, int]) -> np.ndarray:
    """A picture as RGB (h, w, 3) at ``size`` (width, height); bilinear where it is resized, as Brush reads its own."""
    raw = subprocess.run(
        [executable("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-vf", f"scale={size[0]}:{size[1]}:flags=bilinear",
         "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3)
