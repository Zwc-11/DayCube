"""A box room with a walker in it, for the tests of ``videoscan.movers`` and ``videoscan.track``.

A hall (floor, two side walls, an end wall) that a camera walks along for 8 s, swaying and turning as a hand-held
one does, filmed at 10 frames a second. Two boxes stand in it: one stays where it is the whole time, and one, the
"walker" (0.5 x 1.7 x 0.4 m), crosses the hall from the left wall to the right in 3 s (from 2 s to 5 s) and is not
there before or after. Every frame is rendered by ray casting: its picture, its true depth, and which object each
pixel is (``BACKGROUND``, ``STILL``, ``WALKER``).

``Models`` answers as the two depth models would if they knew the world: the true cameras and depths, window by
window, each in the frame of its own first camera and in a unit of its own, with a little noise. A picture says which
frame of the walk it is by a row of 8 black and white blocks (its number in binary) in its top left corner.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS, SECONDS = 10, 8
FRAMES = FPS * SECONDS
SIZE = (256, 192)  # the video, px
MAP_SCALE = 4  # the models' depth maps are this much smaller than the video
FOCAL = 200.0  # px, at a 256 px wide video
LEFT, RIGHT, END = -2.5, 3.0, -12.0  # the hall's walls (world metres, y up)
HEIGHT, PITCH_DEG, YAW_DEG, SWAY_M, SPEED = 1.5, -8.0, 32.0, 0.5, 0.7  # the camera's
STILL_BOX = np.array([[1.4, 0.0, -9.0], [2.4, 1.0, -8.0]])  # low and high corners of the box that stays
WALKER_SIZE = np.array([0.5, 1.7, 0.4])
WALKER_Z = -7.0  # the walker's middle, along the hall
WALKS = (2.0, 5.0)  # seconds the walker is in the hall: from the left wall's side to the right wall's
WALKER_FROM, WALKER_TO = LEFT + 0.3, RIGHT - 0.3  # their middle's x at those times
BACKGROUND, STILL, WALKER = 0, 1, 2
BITS = 8  # blocks in the row that numbers a frame
UNITS = (0.8, 1.3, 0.55, 1.6)  # metres in one unit of the model's answer, a different one for each window
NOISE = 0.005  # relative noise on the depth stand-in's every pixel

# Depth that disagrees between views as Depth Anything 3's does (``Models(..., **DA3)``). Measured on three static
# captures (town, TUM office, truck; ``docs/live.md``, "The free-space test on a static scene"), over the pairs of views
# that ``settle.sight`` compares: a pair's spread (1.4826 x the median absolute deviation of ``rel``) has a median of
# 0.019 to 0.054, and 77 to 80 % of the places that both see agree within the pair's ``tol`` (a Gaussian would give
# 99.7 %), the rest are off by a window's own scale or by patches of the picture that the model gets wrong, the same
# patch from every view of its window. ``scale_sd``: a window's scale error, relative (a standard deviation);
# ``patch_p``: the share of the world's ``patch_m`` metre cells that a window gets wrong; ``patch_sd``: how wrongly,
# relative; ``noise``: a pixel's, relative. They were fitted by hand to the pair statistics above (``tests/test_movers.py``
# checks them against the measured ranges); the measured tails are not symmetric (more places further than the other
# view says than nearer), the stand-in's are, with the nearer tail as heavy as the further one (harder, not easier).
DA3 = {"scale_sd": 0.06, "noise": 0.012, "patch_p": 0.45, "patch_sd": 0.25, "patch_m": 1.0}


def camera(t: float) -> np.ndarray:
    """The camera at second t (OpenCV axes, camera to world): swaying across the hall as it walks the length of
    it, panning to one side and the other, pitched down a little, never rolled."""
    yaw, pitch = math.radians(YAW_DEG) * math.sin(2 * math.pi * t / 8 + 0.5), math.radians(PITCH_DEG)
    forward = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], 1)  # x right, y down, z forward
    c2w[:3, 3] = [SWAY_M * math.sin(2 * math.pi * t / 8), HEIGHT, -SPEED * t]
    return c2w


def walker_at(t: float) -> np.ndarray | None:
    """The walker's low and high corners at second t, or None while they are not in the hall."""
    if not WALKS[0] <= t <= WALKS[1]:
        return None
    x = WALKER_FROM + (WALKER_TO - WALKER_FROM) * (t - WALKS[0]) / (WALKS[1] - WALKS[0])
    low = np.array([x - WALKER_SIZE[0] / 2, 0.0, WALKER_Z - WALKER_SIZE[2] / 2])
    return np.stack([low, low + WALKER_SIZE])


def box_hit(origin: np.ndarray, ray: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Where along each ray (a z-depth, as ``ray`` is per unit of it) it enters ``box``; inf where it does not."""
    with np.errstate(divide="ignore", invalid="ignore"):
        near, far = (box[0] - origin) / ray, (box[1] - origin) / ray
        enter, leave = np.minimum(near, far).max(-1), np.maximum(near, far).min(-1)
    return np.where((enter <= leave) & (enter > 0), enter, np.inf)


def cast(c2w: np.ndarray, w: int, h: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-depth (h, w), what each pixel sees (``BACKGROUND``, ``STILL`` or ``WALKER``) and the world point it sees,
    from the camera ``c2w`` at second t, for a picture w x h of a 256 px wide video's field of view."""
    f = FOCAL * w / SIZE[0]
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ray = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ c2w[:3, :3].T  # per unit of z-depth
    origin = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        shell = np.min(
            [
                np.where(ray[..., 1] < 0, -origin[1] / ray[..., 1], np.inf),  # floor
                np.where(ray[..., 0] < 0, (LEFT - origin[0]) / ray[..., 0], np.inf),
                np.where(ray[..., 0] > 0, (RIGHT - origin[0]) / ray[..., 0], np.inf),
                np.where(ray[..., 2] < 0, (END - origin[2]) / ray[..., 2], np.inf),
            ],
            0,
        )
    hits = [shell, box_hit(origin, ray, STILL_BOX)]
    if (box := walker_at(t)) is not None:
        hits.append(box_hit(origin, ray, box))
    which = np.argmin(hits, 0)
    z = np.min(hits, 0)
    return z, which, origin + ray * z[..., None]


def colour(points: np.ndarray, which: np.ndarray) -> np.ndarray:
    """A 25 cm checker with a finer pattern on it (texture enough for phase correlation and the colour check);
    the walker is tinted."""
    p = points * 4
    checker = (np.floor(p[..., 0]) + np.floor(p[..., 1]) + np.floor(p[..., 2])) % 2
    fine = 0.5 + 0.5 * np.sin(p[..., 0] * 9.0) * np.sin(p[..., 2] * 7.0 + p[..., 1] * 5.0)
    rgb = np.stack([60 + 150 * checker, 50 + 160 * fine, 200 - 120 * checker * fine], -1)
    rgb = np.where((which == WALKER)[..., None], rgb * [1.0, 0.5, 0.5] + [60, 0, 0], rgb)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def number(picture: np.ndarray, k: int) -> np.ndarray:
    """``picture`` (h, w, 3) with ``k`` written in binary in a row of ``BITS`` blocks, each 1/16 of the width, in its
    top left corner: white for a 1, black for a 0."""
    h, w = picture.shape[:2]
    out = picture.copy()
    for b in range(BITS):
        out[: h // 12, b * w // 16 : (b + 1) * w // 16] = 255 if (k >> b) & 1 else 0
    return out


def read_number(pictures: np.ndarray) -> np.ndarray:
    """The frame numbers ``number`` wrote into ``pictures`` (n, h, w, 3), at whatever size they have now: each block's
    middle is read, which the video's compression and scaling leave alone."""
    h, w = pictures.shape[1:3]
    gray = pictures.mean(-1)
    bits = [gray[:, h // 48 : h // 16, (2 * b + 1) * w // 32 - w // 64 : (2 * b + 1) * w // 32 + w // 64].mean((1, 2)) > 128
            for b in range(BITS)]  # fmt: skip
    return sum((bit.astype(int) << b for b, bit in enumerate(bits)), np.zeros(len(pictures), int))


@dataclass
class Room:
    """The walk: the video's frames and, per frame, the true camera (OpenCV axes, camera to world, world metres,
    y up), the true depth and what each pixel is, at the models' map size."""

    frames: np.ndarray  # (n, h, w, 3) uint8
    c2w: np.ndarray  # (n, 4, 4)
    depth: np.ndarray  # (n, h / MAP_SCALE, w / MAP_SCALE)
    what: np.ndarray  # (n, h / MAP_SCALE, w / MAP_SCALE): BACKGROUND, STILL, WALKER
    K: np.ndarray  # (3, 3) at the maps' size, the principal point counted from a pixel's corner (a model's)

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.frames)) / FPS


def make_room(frames: int = FRAMES) -> Room:
    w, h = SIZE
    c2w = np.stack([camera(k / FPS) for k in range(frames)])
    pictures, depth, what = [], [], []
    for k in range(frames):
        _, which, points = cast(c2w[k], w, h, k / FPS)
        pictures.append(number(colour(points, which), k))
        z, which, _ = cast(c2w[k], w // MAP_SCALE, h // MAP_SCALE, k / FPS)
        depth.append(z)
        what.append(which)
    f = FOCAL * w / SIZE[0] / MAP_SCALE
    K = np.array([[f, 0, w / MAP_SCALE / 2], [0, f, h / MAP_SCALE / 2], [0, 0, 1.0]])
    return Room(np.stack(pictures), c2w, np.stack(depth), np.stack(what), K)


def encode(frames: np.ndarray, path: Path, *, started: str = "2026-10-21T18:20:00.000000Z") -> None:
    """The frames as an H.264 video at ``FPS``."""
    height, width = frames.shape[1:3]
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "pipe:0", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12",
         "-metadata", f"creation_time={started}", str(path)],
        input=np.ascontiguousarray(frames).tobytes(), check=True,
    )  # fmt: skip


class Models:
    """The two depth models as they would answer if they knew the world (the module's docstring). ``windows`` holds,
    for each window asked, the frame numbers of its pictures; ``calls`` counts the windows."""

    def __init__(
        self, room: Room, noise: float = NOISE, seed: int = 7, *, scale_sd: float = 0.0, patch_p: float = 0.0,
        patch_sd: float = 0.0, patch_m: float = 1.0,
    ) -> None:  # fmt: skip
        self.room, self.noise, self.rng, self.windows = room, noise, np.random.default_rng(seed), []
        self.scale_sd, self.patch_p, self.patch_sd, self.patch_m = scale_sd, patch_p, patch_sd, patch_m

    def patch_error(self, ks: np.ndarray) -> np.ndarray:
        """A relative error for every pixel of the frames ``ks`` of one window: ``patch_p`` of the world's ``patch_m``
        metre cells are wrong by a normal error of ``patch_sd``, the same for every pixel (of any frame of the
        window) whose place is in the cell."""
        h, w = self.room.depth.shape[1:]
        points = np.stack([cast(self.room.c2w[k], w, h, k / FPS)[2] for k in ks])
        cells = np.floor(points / self.patch_m).astype(np.int64).reshape(-1, 3)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        wrong = self.rng.random(inverse.max() + 1) < self.patch_p
        error = wrong * self.patch_sd * self.rng.standard_normal(len(wrong))
        return error[inverse].reshape(len(ks), h, w)

    @property
    def calls(self) -> int:
        return len(self.windows)

    def see(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        ks = read_number(pictures)
        self.windows.append(ks)
        unit = UNITS[(len(self.windows) - 1) % len(UNITS)]
        rel = np.linalg.inv(self.room.c2w[ks[0]]) @ self.room.c2w[ks]  # the cameras in the first one's frame
        rel[:, :3, 3] /= unit
        truth = self.room.depth[ks]
        depth = truth / unit * (1 + self.noise * self.rng.standard_normal(truth.shape))
        if self.scale_sd:
            depth = depth * (1 + self.scale_sd * self.rng.standard_normal())
        if self.patch_p:
            depth = depth * (1 + self.patch_error(ks))
        conf = 1 + 4 / (1 + truth / 3) + 0.2 * self.rng.random(depth.shape)  # surer where near
        return {"w2c": np.linalg.inv(rel)[:, :3], "K": np.tile(self.room.K, (len(ks), 1, 1)), "depth": depth,
                "conf": conf}  # fmt: skip

    def metric(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        (k,) = read_number(pictures)
        depth = self.room.depth[k] * 300 / self.room.K[0, 0]  # metres for a 300 px focal length
        return {"depth": depth[None], "sky": np.zeros((1, *depth.shape), np.float32)}
