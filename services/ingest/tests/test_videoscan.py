"""A plain video as a scan: the conversion against a procedural world with stand-ins for the two models
(no model, no network), the pieces that make it, and the moment it becomes."""

from __future__ import annotations

import json
import math
import re
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ingest import contracts
from ingest.cli import build_parser
from ingest.config import PROJECT_ROOT
from ingest.items import models, poses
from ingest.moments.media import probe
from ingest.phone.importer import import_phone
from ingest.splat import dataset, mesh
from ingest.splat.run import SplatError, depth_by, mesh_moment, splat_moment
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import capture, join, keyframes, run, settle

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

FPS, FRAMES = 10, 80  # an 8 s walk
FOCAL = 200.0  # px, at a 256 px wide video
MAP_SCALE = 4  # the stand-in model's depth maps are this much smaller than the video
LEFT, RIGHT, END = -2.5, 3.0, -12.0  # the walls: two beside the walk, one at its end (world metres, y up)
BOX = np.array([[0.8, 0.0, -6.5], [1.8, 1.0, -5.5]])  # a box on the floor ahead
HEIGHT, PITCH_DEG, YAW_DEG, SWAY_M, SPEED = 1.5, -8.0, 32.0, 0.5, 0.7
UNITS = (0.8, 1.3, 0.55, 1.6)  # metres in one unit of the model's answer, a different one for each window
SKY_M = 9.0  # past this the metric stand-in says "sky" (and gives nonsense there)
NOISE = 0.005  # relative noise on the depth stand-in's every pixel


@dataclass
class Walk:
    """A camera walk through the procedural world: the video's frames and, per frame, the true camera
    (OpenCV axes, camera to world, world metres, y up) and the true depth at the model's map size."""

    frames: np.ndarray  # (n, h, w, 3) uint8, as displayed
    c2w: np.ndarray  # (n, 4, 4)
    depth: np.ndarray  # (n, h / MAP_SCALE, w / MAP_SCALE)
    K: np.ndarray  # (3, 3) at the maps' size, principal point from a pixel's corner (a model's convention)


def camera(t: float) -> np.ndarray:
    """The camera at second t: swaying across the hall as it walks the length of it, panning to one
    side and the other, pitched down a little, never rolled."""
    yaw, pitch = math.radians(YAW_DEG) * math.sin(2 * math.pi * t / 8 + 0.5), math.radians(PITCH_DEG)
    forward = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], 1)  # x right, y down, z forward
    c2w[:3, 3] = [SWAY_M * math.sin(2 * math.pi * t / 8), HEIGHT, -SPEED * t]
    return c2w


def cast(c2w: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """z-depth (h, w) and the world point (h, w, 3) each pixel of a w x h picture sees."""
    f = FOCAL * w / 256
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ray = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ c2w[:3, :3].T  # per unit of z-depth
    origin = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        near, far = (BOX[0] - origin) / ray, (BOX[1] - origin) / ray
        enter, leave = np.minimum(near, far).max(-1), np.maximum(near, far).min(-1)
        hits = [
            np.where(ray[..., 1] < 0, -origin[1] / ray[..., 1], np.inf),  # floor
            np.where(ray[..., 0] < 0, (LEFT - origin[0]) / ray[..., 0], np.inf),
            np.where(ray[..., 0] > 0, (RIGHT - origin[0]) / ray[..., 0], np.inf),
            np.where(ray[..., 2] < 0, (END - origin[2]) / ray[..., 2], np.inf),
            np.where((enter <= leave) & (enter > 0), enter, np.inf),  # the box
        ]
    z = np.min(hits, 0)
    return z, origin + ray * z[..., None]


def colour(points: np.ndarray) -> np.ndarray:
    """A 25 cm checker with a finer pattern on it: texture enough for phase correlation and the colour check."""
    p = points * 4
    checker = (np.floor(p[..., 0]) + np.floor(p[..., 1]) + np.floor(p[..., 2])) % 2
    fine = 0.5 + 0.5 * np.sin(p[..., 0] * 9.0) * np.sin(p[..., 2] * 7.0 + p[..., 1] * 5.0)
    return np.clip(np.stack([60 + 150 * checker, 50 + 160 * fine, 200 - 120 * checker * fine], -1), 0, 255).astype(
        np.uint8
    )


def make_walk(w: int = 256, h: int = 192) -> Walk:
    c2w = np.stack([camera(k / FPS) for k in range(FRAMES)])
    frames = np.stack([colour(cast(c, w, h)[1]) for c in c2w])
    depth = np.stack([cast(c, w // MAP_SCALE, h // MAP_SCALE)[0] for c in c2w])
    f = FOCAL * w / 256 / MAP_SCALE
    return Walk(frames, c2w, depth, np.array([[f, 0, w / MAP_SCALE / 2], [0, f, h / MAP_SCALE / 2], [0, 0, 1.0]]))


def encode(
    frames: np.ndarray, path: Path, *, started: str | None = "2026-10-21T18:20:00.000000Z", turn: int = 0
) -> None:
    """The frames as an H.264 video at ``FPS``; ``turn`` 90: stored sideways with a rotation tag (as a
    phone held upright stores it) that makes players, and ffmpeg's decoder, turn it back."""
    # The frames as they are stored: turned a quarter turn clockwise, so that the tag turns them upright.
    stored = np.rot90(frames, -(turn // 90), axes=(1, 2)) if turn else frames
    height, width = stored.shape[1:3]
    flat = path.with_name("flat-" + path.name) if turn else path
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "pipe:0", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12",
         *(["-metadata", f"creation_time={started}"] if started else []), str(flat)],
        input=np.ascontiguousarray(stored).tobytes(), check=True,
    )  # fmt: skip
    if turn:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-display_rotation", str(turn), "-i", str(flat),
                        "-c", "copy", str(path)], check=True)  # fmt: skip


def signature(pictures: np.ndarray) -> np.ndarray:
    """The mean colour of each block of a 12 x 16 grid, per picture: whatever the size, the same picture
    gives nearly the same numbers (how the stand-ins tell which frame of the walk they were handed)."""
    n, h, w = pictures.shape[:3]
    ys, xs = np.linspace(0, h, 13).astype(int), np.linspace(0, w, 17).astype(int)
    blocks = [pictures[:, y0:y1, x0:x1].mean((1, 2)) for y0, y1 in zip(ys[:-1], ys[1:], strict=True)
              for x0, x1 in zip(xs[:-1], xs[1:], strict=True)]  # fmt: skip
    return np.stack(blocks, 1).reshape(n, -1)


class StandIn:
    """The two models as they would answer if they knew the world: the true cameras and depths, but
    as the real pose model gives them, window by window, each in the frame of its own first camera (at
    the identity) and in a unit of its own, with a little noise on the depth; and the metric model's
    depth, in its own unit (metres for a 300 px focal length) with nonsense where it calls sky."""

    def __init__(self, walk: Walk) -> None:
        self.walk, self.rng, self.windows = walk, np.random.default_rng(7), []
        self.steps: list[tuple[str, int, int]] = []  # as ``convert`` told them
        self.margins: list[tuple[float, float]] = []  # per picture identified: the best and second-best distance
        self.signatures = signature(walk.frames)

    def identify(self, pictures: np.ndarray) -> np.ndarray:
        seen = signature(pictures)
        distances = [((self.signatures - s) ** 2).sum(1) for s in seen]
        self.margins += [tuple(map(float, np.sort(d)[:2])) for d in distances]
        return np.array([int(np.argmin(d)) for d in distances])

    def see(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        ks = self.identify(pictures)
        self.windows.append(ks)
        unit = UNITS[(len(self.windows) - 1) % len(UNITS)]
        rel = np.linalg.inv(self.walk.c2w[ks[0]]) @ self.walk.c2w[ks]  # the cameras in the first one's frame
        rel[:, :3, 3] /= unit
        depth = self.walk.depth[ks] / unit * (1 + NOISE * self.rng.standard_normal(self.walk.depth[ks].shape))
        conf = 1 + 4 / (1 + self.walk.depth[ks] / 3) + 0.2 * self.rng.random(depth.shape)  # surer where near
        return {"w2c": np.linalg.inv(rel)[:, :3], "K": np.tile(self.walk.K, (len(ks), 1, 1)), "depth": depth,
                "conf": conf}  # fmt: skip

    def metric(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        (k,) = self.identify(pictures)
        truth = self.walk.depth[k]
        sky = truth > SKY_M
        depth = np.where(sky, 7 * truth, truth) * 300 / self.walk.K[0, 0]
        return {"depth": depth[None], "sky": sky[None].astype(np.float32)}

    def keyframes(self) -> np.ndarray:
        """The walk's frame of each keyframe, in order (a window's first ``run.SHARED`` repeat the one before's last)."""
        return np.concatenate([self.windows[0], *(w[run.SHARED :] for w in self.windows[1:])])


def convert_walk(folder: Path, walk: Walk, **video: object) -> tuple[Path, dict, StandIn]:
    encode(walk.frames, folder / "walk.mp4", **video)
    stand_in = StandIn(walk)
    out = folder / "capture"
    try:
        meta = run.convert(
            folder / "walk.mp4", out, see=stand_in.see, metric=stand_in.metric, say=lambda _: None,
            step=lambda *told: stand_in.steps.append(told),
        )  # fmt: skip
    except Exception as error:
        error.add_note(context(folder, stand_in))
        raise
    return out, meta, stand_in


@pytest.fixture(scope="module")
def walked(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, StandIn]:
    return convert_walk(tmp_path_factory.mktemp("walk"), make_walk())


def rigid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t that carry points a onto b best (Kabsch: no scaling)."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - ca @ R.T


def context(folder: Path, stand_in: StandIn, meta: dict | None = None, odo: dataset.Odometry | None = None) -> str:
    """What differs between machines, in lines, for the message of a failed assert: FFmpeg, the video as it
    decodes, the keyframes picked and how surely the stand-ins identified them, and (with ``odo``) where the
    cameras' up went. Each part that cannot be had says why instead of raising."""
    lines: list[str] = []

    def part(name: str, make: Callable[[], str]) -> None:
        try:
            lines.append(f"{name}: {make()}")
        except Exception as error:
            lines.append(f"{name}: unavailable ({type(error).__name__}: {error})")

    video = folder / "walk.mp4"
    fps = min(run.SCAN_FPS, FPS)
    info = None

    def ffmpeg() -> str:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]

    def describe() -> str:
        nonlocal info
        info = keyframes.describe(video)
        return f"{info.w}x{info.h} at {info.fps} fps, {info.duration:.2f} s (the walk: {FRAMES} frames at {FPS})"

    def decoded() -> str:
        assert info is not None
        n = sum(1 for _ in keyframes.frames(video, fps, info.w, info.h))
        return f"{n} frames at {fps} fps (the walk has {FRAMES})"

    def picked() -> str:
        order = stand_in.keyframes()
        return f"{len(order)} identified in order {order.tolist()}, strictly increasing: {bool((np.diff(order) > 0).all())}"

    def windows() -> str:
        return "; ".join(str(w.tolist()) for w in stand_in.windows)

    def margin() -> str:
        gaps = [f"{best:.0f}/{second:.0f}" for best, second in stand_in.margins]
        worst = min((second - best) / max(second, 1e-9) for best, second in stand_in.margins)
        return f"best/second signature distance per picture {gaps}; smallest relative gap {worst:.3f}"

    def chosen() -> str:
        return f"capture.json keyframes {meta['keyframes']}, metres_per_unit {meta['metres_per_unit']}"

    def tilt() -> str:
        order = stand_in.keyframes()
        truth = stand_in.walk.c2w[order].copy()
        truth[:, :3, 1:3] *= -1  # OpenGL, as the odometry
        U, _, Vt = np.linalg.svd(sum(b[:3, :3] @ a[:3, :3].T for a, b in zip(truth, odo.c2w, strict=True)))
        fit = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        angle = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))  # noqa: E731
        y_off = angle(odo.c2w[:, :3, 1], truth[:, :3, 1] @ fit.T)  # each camera's y against the truth's, after the fit
        seen_up = settle.up_axis(
            odo.c2w * np.array([1, -1, -1, 1])
        )  # the odometry in OpenCV axes, as ``convert`` met it
        truth_up = settle.up_axis(stand_in.walk.c2w[order])
        return (f"up_axis alone: the odometry's {angle(seen_up, np.array([0.0, 1.0, 0.0])):.2f} deg from y, the truth's "
                f"{angle(truth_up, np.array([0.0, 1.0, 0.0])):.2f} deg from the true up {np.array([0, 1, 0]).tolist()}; "
                f"cameras' y off the truth after the fit: median {np.median(y_off):.2f}, max {y_off.max():.2f} deg")  # fmt: skip

    part("ffmpeg", ffmpeg)
    part("video", describe)
    part("decoded", decoded)
    if meta is not None:
        part("capture", chosen)
    part("keyframes", picked)
    part("windows", windows)
    part("identification", margin)
    if odo is not None:
        part("tilt", tilt)
    return "\n".join(lines)


def up_error_deg(walk: Walk, order: np.ndarray, odo: dataset.Odometry) -> float:
    """How far the output's y axis is from the world's up, in the frame the fit finds from the cameras' own turns."""
    opengl = walk.c2w[order].copy()
    opengl[:, :3, 1:3] *= -1  # the odometry is read in OpenGL's axes
    U, _, Vt = np.linalg.svd(sum(b[:3, :3] @ a[:3, :3].T for a, b in zip(opengl, odo.c2w, strict=True)))
    turn = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    up = turn @ [0.0, 1.0, 0.0]  # the world's up, as the output sees it
    return math.degrees(math.acos(np.clip(up[1], -1, 1)))


def test_a_video_becomes_a_capture_in_metres_with_up_and_depth(walked: tuple[Path, dict, StandIn]) -> None:
    out, meta, stand_in = walked
    order = stand_in.keyframes()
    odo = dataset.read_odometry(out, *meta["video"])
    why = lambda: context(out.parent, stand_in, meta, odo)  # noqa: E731  (evaluated only by a failed assert)
    assert len(order) == meta["keyframes"] and len(stand_in.windows) >= 3, (
        why()
    )  # joined from several windows, none whole
    walk = stand_in.walk
    assert len(odo.t) == len(order) and (np.diff(odo.t) > 0).all(), why()

    # The path, after a rigid fit and no scale: metres are right (the first window's unit is 0.8 m).
    truth = walk.c2w[order, :3, 3]
    R, t = rigid(truth, odo.c2w[:, :3, 3])
    length = np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()
    assert np.abs(truth @ R.T + t - odo.c2w[:, :3, 3]).max() < 0.02 * length, why()
    assert meta["metres_per_unit"] == pytest.approx(UNITS[0], rel=0.02), why()

    # Up: the output's y axis is the world's up, in the frame the fit finds from the cameras' own turns.
    assert up_error_deg(walk, order, odo) < 2.0, why()

    # Depth: within 2% of the truth, where the capture trusts it; the sky the metric model called is not trusted.
    names = sorted((out / "depth").glob("*.png"))
    depth = dataset.read_maps(names, "gray16le", "<u2") / 1000.0
    trust = dataset.read_maps(sorted((out / "confidence").glob("*.png")), "gray", "u1")
    assert depth.shape[1:] == walk.depth.shape[1:] == tuple(meta["depth"][::-1]), why()
    assert set(np.unique(trust)) <= {0, 1, 2}, why()
    sure = trust > 0
    assert np.median(np.abs(depth[sure] - walk.depth[order][sure]) / walk.depth[order][sure]) < 0.02, why()
    picked = np.unique(np.linspace(0, len(order) - 1, run.METRIC_FRAMES).round().astype(int))
    sky = walk.depth[order][picked] > SKY_M
    assert sky.any() and (trust[picked][sky] == 0).all(), why()

    # The pipeline takes it: its poses agree with its depth, and everything the capture says about itself is there.
    report = dataset.build(out, out.parent / "train", target=40, long_side=256, say=lambda _: None)
    assert report["check"]["ok"] is True and report["frames"] == len(order), why()
    assert list(meta) == ["by", "made_from", "model", "metric_model", "keyframes", "duration_s", "video", "depth",
                          "metres_per_unit", "reach_m", "sky", "seconds"]  # fmt: skip
    assert meta == json.loads((out / "capture.json").read_text()), why()
    assert (meta["by"], meta["made_from"], meta["model"], meta["metric_model"]) == (
        "depth model", "walk.mp4", run.MODEL, run.METRIC_MODEL), why()  # fmt: skip
    assert meta["video"] == [256, 192] and meta["duration_s"] == pytest.approx(FRAMES / FPS, abs=0.1), why()
    assert 0 < meta["reach_m"] <= math.ceil(walk.depth.max()), why()
    # the median over the frames the metric model saw
    assert meta["sky"] == round(float(np.median(sky.mean((1, 2)))), 4) > 0, why()


CI_KEYFRAMES = [1, 16, 23, 27, 33, 36, 43, 59, 66, 71, 73, 78]  # what FFmpeg 8's decoder led the picking to


def test_the_up_of_a_conversion_holds_for_the_keyframes_another_ffmpeg_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On CI the keyframes were these, not 24 and 42 for 23 and 43: the picture then had too few sure, flat normals in
    # the cone, and a handful of tilted ones moved up by 18 degrees. Forced, so that every FFmpeg runs it.
    monkeypatch.setattr(keyframes, "pick", lambda *_args, **_kw: np.array(CI_KEYFRAMES))
    out, meta, stand_in = convert_walk(tmp_path, make_walk())
    odo = dataset.read_odometry(out, *meta["video"])
    why = lambda: context(out.parent, stand_in, meta, odo)  # noqa: E731
    assert stand_in.keyframes().tolist() == CI_KEYFRAMES, why()
    assert up_error_deg(stand_in.walk, stand_in.keyframes(), odo) < 2.0, why()


UP = np.array([0.0, 0.0, 1.0])  # the cameras' up, which the scenes below are made around (camera axes, identity pose)
SIDE_PX, FOCAL_PX = 96, 300.0


def plane(tilt_deg: float) -> np.ndarray:
    """The depth map of a flat surface whose normal is ``tilt_deg`` from ``UP``, in a SIDE_PX picture."""
    t = math.radians(tilt_deg)
    normal = np.array([math.sin(t), 0.0, math.cos(t)])
    u, v = np.meshgrid(np.arange(SIDE_PX) + 0.5, np.arange(SIDE_PX) + 0.5)
    rays = np.stack([(u - SIDE_PX / 2) / FOCAL_PX, (v - SIDE_PX / 2) / FOCAL_PX, np.ones_like(u)], -1)
    return (5.0 / (rays @ normal)).astype(np.float32)


def scene_of(depth: list[np.ndarray], conf: list[np.ndarray]) -> dict:
    n = len(depth)
    K = np.array([[FOCAL_PX, 0, SIDE_PX / 2], [0, FOCAL_PX, SIDE_PX / 2], [0, 0, 1.0]])
    return {
        "c2w": np.tile(np.eye(4), (n, 1, 1)),
        "K": np.tile(K, (n, 1, 1)),
        "depth": np.stack(depth),
        "conf": np.stack(conf),
    }


def test_up_stays_the_cameras_when_only_a_handful_of_the_pictures_positions_are_tilted_level_ground() -> None:
    rng = np.random.default_rng(3)
    clutter = lambda: plane(60) * (1 + 0.3 * rng.random((SIDE_PX, SIDE_PX)))  # noqa: E731  (rough: nothing flat in it)
    patch = np.s_[40:56, 40:56]  # 16 px square: about 12 of the 1058 sampled positions of two pictures
    first, second = clutter(), clutter()
    first[patch] = plane(20)[patch]  # sure, flat and within the cone, but tilted
    sure = [rng.random((SIDE_PX, SIDE_PX)), rng.random((SIDE_PX, SIDE_PX))]
    sure[0][patch] = 2.0  # above the median: it passes the confidence filter
    # Nearly every normal that passes the filters is in the patch: judged against those it would be all the evidence,
    # judged against the pictures' positions it is about 1% of them.
    assert settle.surface_up(scene_of([first, second], sure), UP).tolist() == UP.tolist()


def test_up_is_corrected_by_a_few_degrees_when_level_ground_fills_a_real_share_of_the_pictures() -> None:
    tilt = 5.0
    depth = plane(60)
    depth[:, : SIDE_PX * 2 // 5] = plane(tilt)[:, : SIDE_PX * 2 // 5]  # two fifths of each picture: the floor
    sure = np.ones((SIDE_PX, SIDE_PX)) + np.random.default_rng(4).random((SIDE_PX, SIDE_PX)) * 0.1
    up = settle.surface_up(scene_of([depth, depth.copy()], [sure, sure]), UP)
    floor = np.array([math.sin(math.radians(tilt)), 0.0, math.cos(math.radians(tilt))])
    assert math.degrees(math.acos(np.clip(up @ floor, -1, 1))) < 1.0
    assert math.degrees(math.acos(np.clip(up @ UP, -1, 1))) > 3.0  # it moved, to the floor and not by luck


def test_a_conversion_tells_its_steps_and_how_many_depth_windows_are_done(walked: tuple[Path, dict, StandIn]) -> None:
    _, _, stand_in = walked
    windows = len(stand_in.windows)  # the pose model was asked once for each
    assert windows >= 3
    assert stand_in.steps == [
        (run.READING, 0, 0),
        (run.STARTING, 0, 0),  # where the first window loads the models: no count, never "0 of N"
        *[(run.MEASURING, finished, windows) for finished in range(1, windows + 1)],  # after each window
        (run.SCALING, 0, 0),
    ]  # fmt: skip
    # In words for a person: no step carries a number, a path or a model's name.
    assert all(name.replace(" ", "").isalpha() for name, _, _ in stand_in.steps)


def test_a_video_held_upright_is_made_at_the_size_it_shows(tmp_path: Path) -> None:
    # Stored 256 x 192 (landscape) with a rotation tag: ffmpeg decodes it 192 x 256.
    out, meta, _ = convert_walk(tmp_path, make_walk(192, 256), turn=90, started=None)
    source, shown = keyframes.describe(tmp_path / "walk.mp4"), keyframes.describe(out / "rgb.mp4")
    assert (source.w, source.h) == (shown.w, shown.h) == (192, 256)  # the capture's video has no tag: stored upright
    assert meta["video"] == [192, 256] and meta["depth"] == [48, 64]
    assert shown.made == source.made  # no clock in the source: the time it was written, kept in the capture


def test_a_video_whose_camera_does_not_move_is_refused_before_a_model_runs(tmp_path: Path) -> None:
    encode(np.repeat(make_walk().frames[:1], 30, 0), tmp_path / "still.mp4")

    def never(pictures: np.ndarray) -> dict[str, np.ndarray]:
        raise AssertionError("a model was run")

    with pytest.raises(ValueError, match="the camera has to move"):
        run.convert(tmp_path / "still.mp4", tmp_path / "capture", see=never, metric=never, say=lambda _: None)
    assert not (tmp_path / "capture").exists()


def test_a_file_that_is_no_video_has_no_motion(tmp_path: Path) -> None:
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="no picture could be decoded"):
        keyframes.scan(tmp_path / "bad.mp4", 10.0, keyframes.Info(256, 192, 10.0, 1.0, "2026-10-21T18:20:00.000000Z"))


def streams(path: Path) -> list[str]:
    return sorted(s["codec_type"] for s in probe(path)["streams"])


def test_the_keyframe_video_has_no_sound(tmp_path: Path) -> None:
    # A phone's video has an audio track as long as the recording; a Stray Scanner capture's rgb.mp4 has none.
    encode(make_walk().frames[:20], tmp_path / "silent.mp4")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(tmp_path / "silent.mp4"), "-f", "lavfi", "-i",
         "sine=frequency=300:duration=2", "-c:v", "copy", "-c:a", "aac", str(tmp_path / "walk.mp4")],
        check=True,
    )  # fmt: skip
    assert streams(tmp_path / "walk.mp4") == ["audio", "video"]
    info = keyframes.describe(tmp_path / "walk.mp4")
    capture.keyframe_video(tmp_path / "walk.mp4", tmp_path / "rgb.mp4", FPS, np.array([0, 5, 10, 15]), info, 1920)
    assert streams(tmp_path / "rgb.mp4") == ["video"]


def test_the_share_of_sky_is_the_median_over_the_frames_the_metric_model_looked_at() -> None:
    n, h, w = 4, 8, 8
    scene = {"K": np.tile(np.diag([300.0, 300.0, 1.0]), (n, 1, 1)), "depth": np.ones((n, h, w)),
             "conf": np.ones((n, h, w))}  # fmt: skip
    rows = iter([None, 2, 4, 6])  # rows of sky per frame; the first frame comes back without a mask

    def metric(picture: np.ndarray) -> dict[str, np.ndarray]:
        sky_rows = next(rows)
        answer = {"depth": np.ones((1, h, w))}
        if sky_rows is not None:
            mask = np.full((1, h, w), 0.2)  # under the threshold: not sky
            mask[:, :sky_rows] = 0.9
            answer["sky"] = mask
        return answer

    scale, sky, share = settle.metres(metric, np.zeros((n, 1, 1, 3)), scene, count=n)
    assert scale == pytest.approx(1.0) and sorted(sky) == [1, 2, 3]  # masks only where the model gave them
    assert share == pytest.approx(np.median([0.0, 2 / 8, 4 / 8, 6 / 8]))  # a frame without a mask counts 0


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    return q * np.sign(np.linalg.det(q))


def window(rng: np.random.Generator, m: int = 3, size: tuple[int, int] = (24, 32)) -> dict:
    """m keyframes seen by a model: planes of depth (smooth, as a floor or a wall is) at random cameras."""
    v, u = np.mgrid[0 : size[0], 0 : size[1]]
    depth = np.stack([2 + 0.02 * u * rng.uniform(0.5, 1.5) + 0.03 * v * rng.uniform(0.5, 1.5) for _ in range(m)])
    c2w = np.tile(np.eye(4), (m, 1, 1))
    c2w[:, :3, :3] = [random_rotation(rng) for _ in range(m)]
    c2w[:, :3, 3] = rng.uniform(-3, 3, (m, 3))
    return {"c2w": c2w, "depth": depth.astype(np.float32), "conf": rng.uniform(1, 2, depth.shape).astype(np.float32)}


def test_a_window_is_laid_on_the_one_before_by_the_keyframes_they_share() -> None:
    rng = np.random.default_rng(3)
    done = window(rng)
    s, R, t = 0.37, random_rotation(rng), np.array([2.0, -1.0, 0.5])
    # The same three keyframes as another window sees them: in a frame of its own, a unit s times smaller ...
    mine = {k: v.copy() for k, v in done.items()}
    mine["c2w"][:, :3, :3] = R.T @ done["c2w"][:, :3, :3]
    mine["c2w"][:, :3, 3] = (done["c2w"][:, :3, 3] - t) @ R / s
    mine["depth"] = done["depth"] / s
    gross = rng.random(mine["depth"].shape) < 0.2  # ... and a fifth of its depths wildly wrong
    mine["depth"] = np.where(gross, mine["depth"] * rng.choice([0.1, 7.0], gross.shape), mine["depth"]).astype(
        np.float32
    )
    found = join.scale_between(mine, done, 0, 3)
    assert found == pytest.approx(s, rel=1e-4)
    moved = join.move(mine, found, np.eye(3), np.zeros(3))
    got_R, got_t = join.rigid_between(moved["c2w"], done["c2w"])
    assert got_R == pytest.approx(R, abs=1e-4) and got_t == pytest.approx(t, abs=1e-3)
    assert np.allclose(join.move(moved, 1.0, got_R, got_t)["c2w"], done["c2w"], atol=1e-3)


def test_keyframes_are_spaced_by_motion_and_the_sharpest_near_each_step_is_taken() -> None:
    slow, fast = np.array([0.0] + [0.01] * 60), np.array([0.0] + [0.02] * 60)
    # A step of 0.12 in a total motion of 0.6 and of 1.2: the ends and a frame at every step between.
    slower, faster = keyframes.pick(slow, np.ones(61), 0.12, 120), keyframes.pick(fast, np.ones(61), 0.12, 120)
    assert (len(slower), len(faster)) == (6, 11)
    assert len(keyframes.pick(fast, np.ones(61), 0.12, 5)) == 5  # at most
    sharp = np.ones(61)
    sharp[12], sharp[13] = 0.1, 5.0  # a blurred frame and a sharp one, 1% of the picture's diagonal apart
    picks = keyframes.pick(slow, sharp, 0.12, 120)
    assert 13 in picks and 12 not in picks and len(picks) == 6
    assert keyframes.pick(np.zeros(20), np.ones(20), 0.12, 120).tolist() == [0]  # a camera that stands still


def test_phase_correlation_follows_a_shifted_picture() -> None:
    rng = np.random.default_rng(1)
    base = rng.random((70, 90))
    a, b = base[10:50, 10:50], base[13:53, 14:54]  # b is 3 down and 4 right of a
    assert keyframes.shift(a, b, np.outer(np.hanning(40), np.hanning(40))) == pytest.approx(5.0, abs=0.3)
    assert keyframes.sharpness(rng.random((20, 20)).astype(np.float32)) > keyframes.sharpness(
        np.full((20, 20), 0.5, np.float32)
    )


def test_a_sample_between_pixels_is_bilinear_and_outside_the_picture_is_zero() -> None:
    image = np.array([[0.0, 10.0], [20.0, 30.0]], np.float32)
    x = np.array([0.5, 0.25, 1.5, 1.0, -3.0, 5.0, 0.0, -0.5])
    y = np.array([0.5, 0.0, 0.0, 1.0, -3.0, 1.0, 1.0, 0.0])
    # the middle of the four; a quarter of the way along the top row; half way to the zero beyond the
    # border; a pixel's own value; far outside either way; a pixel's own value; half way to the border
    assert settle.sample(image, x, y) == pytest.approx([15.0, 2.5, 5.0, 30.0, 0.0, 0.0, 20.0, 0.0])
    smooth = np.ones((4, 5), bool)  # the test of ``consensus``: within 1% of the border is "in"
    inside = settle.sample(smooth, np.array([2.0, 4.0, 4.005, 4.02, -0.02]), np.full(5, 1.0))
    assert (inside > 0.99).tolist() == [True, True, True, False, False]


def test_a_quaternion_gives_the_rotation_back() -> None:
    rng = np.random.default_rng(5)
    for _ in range(50):
        R = random_rotation(rng)
        assert dataset.rotation(capture.quaternion(R)[None])[0] == pytest.approx(R, abs=1e-9)
    half_turn = np.diag([1.0, -1.0, -1.0])  # w is 0: the signs come from the other terms
    assert dataset.rotation(capture.quaternion(half_turn)[None])[0] == pytest.approx(half_turn, abs=1e-9)


def test_what_the_pose_model_answers_leaves_out_what_it_does_not_have() -> None:
    depth, sky = np.zeros((2, 3, 3)), np.ones((2, 3, 3), bool)
    metric = SimpleNamespace(extrinsics=None, intrinsics=None, depth=depth, conf=None, sky=sky)
    assert poses.answer(metric) == {"depth": depth, "sky": sky}
    full = SimpleNamespace(extrinsics="e", intrinsics="i", depth="d", conf="c", sky=None)
    assert poses.answer(full) == {"w2c": "e", "K": "i", "depth": "d", "conf": "c"}


def test_the_pose_child_is_told_which_model_to_load(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []

    def popen(command: list[str], **options: object) -> SimpleNamespace:
        started.append(command)
        return SimpleNamespace(stdin=SimpleNamespace(close=lambda: None), wait=lambda timeout: 0)

    monkeypatch.setattr(models, "poses_python", lambda: Path("python"))
    monkeypatch.setattr(models.subprocess, "Popen", popen)
    for named in (models.Poses(), models.Poses("depth-anything/DA3METRIC-LARGE")):
        with named:
            pass
    child = str(Path(models.__file__).with_name("poses.py"))
    assert [(c[1], c[3]) for c in started] == [(child, models.POSES), (child, "depth-anything/DA3METRIC-LARGE")]


def run_fetch(monkeypatch: pytest.MonkeyPatch, loaded: list[str], fails: str | None = None) -> None:
    """``python poses.py --fetch`` with a stand-in for the Depth Anything 3 package (never the real one):
    the models it was asked to load go into ``loaded``, in order; the one named in ``fails`` cannot be loaded."""

    class DepthAnything3:
        @staticmethod
        def from_pretrained(name: str) -> object:
            loaded.append(name)
            if name == fails:
                raise OSError(f"no route to the hub for {name}")
            return object()

    monkeypatch.setitem(
        sys.modules, "depth_anything_3", SimpleNamespace(api=SimpleNamespace(DepthAnything3=DepthAnything3))
    )
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", sys.modules["depth_anything_3"].api)
    monkeypatch.setattr(sys, "argv", ["poses.py", "--fetch"])
    runpy.run_path(poses.__file__, run_name="__main__")


def test_every_model_the_app_runs_is_listed_once_in_the_file_that_runs_them() -> None:
    assert (
        poses.MODELS
        == (poses.MODEL, run.MODEL, run.METRIC_MODEL)
        == (poses.MODEL, poses.VIDEO_MODEL, poses.METRIC_MODEL)
    )
    assert len(set(poses.MODELS)) == 3 and run.MODEL == "depth-anything/DA3-BASE"


def test_fetch_loads_each_model_once_in_order_and_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loaded: list[str] = []
    run_fetch(monkeypatch, loaded)
    assert loaded == list(poses.MODELS)
    lines = capsys.readouterr().out.splitlines()
    assert [re.fullmatch(r"(\S+): ready \(\d+\.\d s\)", line) is not None for line in lines] == [True] * 3
    assert [line.split(":")[0] for line in lines] == list(poses.MODELS)


def test_fetch_stops_at_the_first_model_that_cannot_be_loaded_and_names_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loaded: list[str] = []
    with pytest.raises(SystemExit) as stopped:
        run_fetch(monkeypatch, loaded, fails=poses.VIDEO_MODEL)
    assert stopped.value.code == 1
    assert loaded == [poses.MODEL, poses.VIDEO_MODEL]  # the third is never asked for
    seen = capsys.readouterr()
    assert [line.split(":")[0] for line in seen.out.splitlines()] == [poses.MODEL]  # the second never says ready
    assert f"{poses.VIDEO_MODEL}: no route to the hub for {poses.VIDEO_MODEL}" in seen.err
    assert poses.METRIC_MODEL not in seen.out + seen.err


def test_the_command_takes_videos_and_defaults_to_the_measured_configuration(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = build_parser().parse_args(["scan-video", "a.mp4", "b.mp4"])
    assert [str(v) for v in args.videos] == ["a.mp4", "b.mp4"] and args.train is False
    assert (args.frames, args.model) == (run.MOST, run.MODEL)
    assert (
        run.MODEL == "depth-anything/DA3-BASE"
    )  # the largest any-view model both of its licence statements call Apache-2.0
    with pytest.raises(SystemExit):
        build_parser().parse_args(["scan-video", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())  # argparse wraps it
    assert "DA3-LARGE-1.1 is more accurate" in help_text and "CC BY-NC 4.0" in help_text and "Apache-2.0" in help_text


def test_the_two_models_are_used_one_after_the_other_and_the_scan_is_filed_with_its_3d(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walk = make_walk()
    encode(walk.frames, tmp_path / "walk.mp4")
    stand_in, events = StandIn(walk), []

    class Child:
        def __init__(self, model: str) -> None:
            self.model = model

        def __enter__(self) -> Child:
            events.append(f"open {self.model}")
            return self

        def __exit__(self, *error: object) -> None:
            events.append(f"close {self.model}")

        def __call__(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
            return (stand_in.see if self.model == run.MODEL else stand_in.metric)(pictures)

    monkeypatch.setattr(run, "poses_python", lambda: None)
    monkeypatch.delenv("DAYCUBE_DESKTOP", raising=False)
    with pytest.raises(RuntimeError, match="uv sync --project services/poses"):
        run.scan_video(vault, tmp_path / "walk.mp4", say=lambda _: None)
    monkeypatch.setenv("DAYCUBE_DESKTOP", "1")  # the app sets it for every Python child
    with pytest.raises(RuntimeError) as refused:
        run.scan_video(vault, tmp_path / "walk.mp4", say=lambda _: None)
    assert str(refused.value) == 'Install the "3D from video" pack first: the tray icon › Doctor and GPU packs…'
    monkeypatch.delenv("DAYCUBE_DESKTOP")
    # The words name the app's own: the pack's row on its tools page, and the tray's item that opens that page.
    app = PROJECT_ROOT / "apps" / "desktop"
    assert "<b>3D from video</b>" in (app / "ui" / "tools.html").read_text(encoding="utf-8")
    assert '"Doctor and GPU packs…"' in (app / "src-tauri" / "src" / "tray.rs").read_text(encoding="utf-8")
    monkeypatch.setattr(run, "poses_python", lambda: Path("python"))
    monkeypatch.setattr(run, "Poses", Child)
    steps: list[tuple[str, int, int]] = []
    done = run.scan_video(vault, tmp_path / "walk.mp4", say=lambda _: None, step=lambda *told: steps.append(told))
    assert events == [
        f"open {run.MODEL}",
        f"close {run.MODEL}",
        f"open {run.METRIC_MODEL}",
        f"close {run.METRIC_MODEL}",
    ]
    # Each step once, in the order the work goes: the depth windows count up, nothing else has a count.
    expected = [
        run.READING,
        run.STARTING,
        run.MEASURING,
        run.SCALING,
        run.FILING,
        run.PREVIEW,
        *([run.MESH] if mesh.available() else []),
    ]
    assert list(dict.fromkeys(name for name, _, _ in steps)) == expected
    counted = [(done_, total) for name, done_, total in steps if name == run.MEASURING]
    assert counted == [(k, len(stand_in.windows)) for k in range(1, len(stand_in.windows) + 1)]
    assert all(total == 0 for name, _, total in steps if name != run.MEASURING)
    assert done["moment"].startswith("mo_scan_") and done["capture"]["keyframes"] == len(stand_in.keyframes())
    assert done["splat"]["status"] == "lidar" and done["splat"]["depth_by"] == "model"
    assert (done["mesh"] is None) == (not mesh.available())
    assert read_json(vault.day_path(done["day"]) / "moments" / done["moment"] / "scene.json")["splat"] == done["splat"]


def test_the_moment_a_video_scan_becomes_says_its_depth_is_a_models(
    vault: Vault, walked: tuple[Path, dict, StandIn], tmp_path: Path
) -> None:
    out, meta, _ = walked
    imported = import_phone(vault, [out], transcribe=False, say=lambda _: None)
    ((day, written),) = imported["days"].items()
    folder = vault.day_path(day) / "moments" / written["moments"][0]
    assert read_json(folder / "meta.json")["title"] == "Video scan"
    assert json.loads((folder / "capture" / "capture.json").read_text()) == meta
    scene = read_json(folder / "scene.json")
    assert scene["depth"] == f"estimated by {run.MODEL}, not yet fused" and scene["source"]["name"] == "rgb.mp4"
    assert scene["capture"]["depth_frames"] == meta["keyframes"]

    lines: list[str] = []
    entry = splat_moment(vault, day, folder.name, train=False, say=lines.append)
    assert entry["status"] == "lidar" and entry["depth_by"] == "model" and entry["points"] > 1000
    assert read_json(folder / "scene.json")["splat"]["depth_by"] == "model"
    assert any(line.startswith("Poses agree with the depth: depth off by") for line in lines)
    assert any(line.startswith("Point preview: ") for line in lines)
    assert not any("LiDAR" in line for line in lines)  # the depth is a model's estimate, not a scanner's
    assert len(json.loads((folder / "splat" / "cameras.json").read_text())["t"]) == meta["keyframes"]  # every keyframe

    # A capture whose depth the reader refuses is a SplatError (the job runner does not retry it), not a ValueError.
    refused = json.loads((folder / "capture" / "capture.json").read_text()) | {"reach_m": 0}
    (folder / "capture" / "capture.json").write_text(json.dumps(refused))
    with pytest.raises(SplatError, match="positive reach_m"):
        splat_moment(vault, day, folder.name, train=False, say=lambda _: None)


def test_a_model_scans_mesh_says_so_and_a_scanners_depth_does_not(
    vault: Vault, walked: tuple[Path, dict, StandIn]
) -> None:
    pytest.importorskip("open3d")
    out, _, _ = walked
    ((day, written),) = import_phone(vault, [out], transcribe=False, say=lambda _: None)["days"].items()
    folder = vault.day_path(day) / "moments" / written["moments"][0]
    made = mesh_moment(vault, day, folder.name, say=lambda _: None)
    assert made["status"] == "made" and made["depth_by"] == "model"
    assert read_json(folder / "scene.json")["mesh"]["depth_by"] == "model"
    assert depth_by(out) == {"depth_by": "model"} and depth_by(folder / "mesh") == {}  # no capture.json: a scanner's
    (folder / "capture" / "capture.json").write_text(json.dumps({"by": "depth model", "reach_m": -1}))
    with pytest.raises(SplatError, match="positive reach_m"):
        mesh_moment(vault, day, folder.name, say=lambda _: None)


def indoors_or_out(out: Path, sky: float | None, into: Path) -> Path:
    """A copy of a capture whose ``capture.json`` says ``sky`` (None: says nothing about it)."""
    copy = shutil.copytree(out, into)
    meta = json.loads((copy / "capture.json").read_text())
    meta.pop("sky")
    (copy / "capture.json").write_text(json.dumps(meta | ({} if sky is None else {"sky": sky})))
    return copy


@pytest.mark.parametrize(("sky", "kind"), [(0.0, "house"), (0.01, "outdoor"), (None, "outdoor")])
def test_a_video_scan_that_falls_in_no_place_gets_one_of_its_own(
    vault: Vault, walked: tuple[Path, dict, StandIn], tmp_path: Path, sky: float | None, kind: str
) -> None:
    capture_folder = indoors_or_out(walked[0], sky, tmp_path / "capture")
    ((day, written),) = import_phone(vault, [capture_folder], transcribe=False, say=lambda _: None)["days"].items()
    (moment,) = written["moments"]
    data = read_json(vault.day_path(day) / "day.json")
    contracts.validate("day", data)
    assert vault.validate(day)["valid"]
    (place,) = data["places"]  # the day has nowhere else: no sensors, no GPS
    meta = read_json(vault.day_path(day) / "moments" / moment / "meta.json")
    assert place["id"] == "sc-" + moment.removeprefix("mo_scan_") and meta["place"] == place["id"]
    assert (place["name"], place["kind"]) == ("Video scan", kind)
    assert (place["lat"], place["lon"], place["osm_id"], place["venue"]) == (None, None, None, None)
    assert (place["floors_visited"], place["layer_index"], place["conf"]) == ([0], 0, 0.5)
    assert place["t0"] == meta["t0"]  # the moment's own span
    span = (datetime.fromisoformat(place["t1"]) - datetime.fromisoformat(place["t0"])).total_seconds()
    assert abs(span - meta["duration_s"]) < 1
    event = next(e for e in read_lines(vault.day_path(day) / "events.jsonl") if e.get("moment_id") == moment)
    assert event["place"] == place["id"]


def test_importing_the_same_video_again_replaces_its_place(
    vault: Vault, walked: tuple[Path, dict, StandIn], tmp_path: Path
) -> None:
    out = walked[0]
    for k, (sky, kind) in enumerate([(0.0, "house"), (0.0, "house"), (0.05, "outdoor")]):  # alike twice, then not
        capture_folder = indoors_or_out(out, sky, tmp_path / f"capture-{k}")
        ((day, _),) = import_phone(vault, [capture_folder], transcribe=False, say=lambda _: None)["days"].items()
        (place,) = read_json(vault.day_path(day) / "day.json")["places"]
        assert place["kind"] == kind and place["layer_index"] == 0
