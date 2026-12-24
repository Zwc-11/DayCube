"""Scans into 3D: the training set from a capture (frames, OpenGL poses from Stray's OpenCV ones,
the LiDAR's points, the pose check), the splats the viewer loads, and the whole run on a moment
with a stand-in for Brush (no GPU in tests)."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ingest.phone import stray
from ingest.splat import brush, dataset, export, mesh
from ingest.splat import frames as mesh_frames
from ingest.splat.run import SplatError, cameras, find_capture, mesh_moment, splat_moment
from ingest.vault import Vault, read_json
from ingest.videoscan import movers
from ingest.videoscan.capture import write_maps

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

W, H, F = 640, 480, 500.0  # video size and focal length
GROUND_Y, WALL_X = -1.4, 2.0
FRAMES = 90
SPEED = 1.2  # m/s along -z (north), looking ahead
MODEL_FRAMES, MODEL_REACH_M = 18, 8.5  # a depth model's keyframes, a second apart; where its depth stops being trusted


def _pose(k: int, yaw_deg: float = 0.0, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Position and OpenCV camera-to-world rotation (x right, y down, z forward) at frame k of a
    capture at ``fps`` frames a second: walking along world -z with the camera looking the way it
    walks, turned ``yaw_deg`` to the left."""
    t = k / fps
    position = np.array([0.0, 0.0, -SPEED * t])
    a = math.radians(yaw_deg)
    forward = np.array([-math.sin(a), 0.0, -math.cos(a)])
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, forward)
    return position, np.stack([right, down, forward], 1)


def _quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """x, y, z, w of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return (x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x), (R[2, 1] - R[1, 2]) / (4 * x))


def _cast(
    position: np.ndarray,
    R: np.ndarray,
    w: int,
    h: int,
    video: tuple[int, int] = (W, H),
    limit_m: float = 30.0,
    *,
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast the scene from a camera (OpenCV rotation R) whose ``video`` frames are scaled to
    w x h: z-depth in metres (0: nothing within ``limit_m``) and the world point each pixel sees. The
    scene: the ground, and a wall to the right with a recess every other 1.5 m (it changes along the
    walk, as real places do), and, given its low and high corners, a box standing on the ground."""
    s = w / video[0]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = ((u + 0.5) / s - 0.5 - video[0] / 2) / F
    y = ((v + 0.5) / s - 0.5 - video[1] / 2) / F
    rays = np.stack([x, y, np.ones_like(x)], -1) @ R.T  # world direction per unit of z-depth
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = np.where(rays[..., 1] < -1e-6, (GROUND_Y - position[1]) / rays[..., 1], np.inf)
        t_wall = np.where(rays[..., 0] > 1e-6, (WALL_X - position[0]) / rays[..., 0], np.inf)
        along = np.nan_to_num(-(position[2] + t_wall * rays[..., 2]) / 1.5, posinf=0, neginf=0)
        t_back = np.where(rays[..., 0] > 1e-6, (WALL_X + 1.5 - position[0]) / rays[..., 0], np.inf)
    t_wall = np.where(np.floor(along) % 2 == 1, t_back, t_wall)
    z = np.minimum(t_ground, t_wall)
    if box is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            at_low, at_high = ((np.asarray(corner) - position) / rays for corner in box)  # z-depth at each face
        enter = np.minimum(at_low, at_high).max(-1)  # the ray is inside the box between its last entry ...
        leave = np.maximum(at_low, at_high).min(-1)  # ... and its first exit
        z = np.minimum(z, np.where((enter > 0) & (enter < leave), enter, np.inf))
    z = np.where(np.isfinite(z) & (z < limit_m), z, 0.0)
    return z, position + rays * z[..., None]


def _texture(z: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Colours of world points: a 25 cm checker with a finer pattern on it (textured enough for
    the colour check), sky where nothing was hit."""
    p = points * 4
    checker = (np.floor(p[..., 0]) + np.floor(p[..., 1]) + np.floor(p[..., 2])) % 2
    fine = 0.5 + 0.5 * np.sin(p[..., 0] * 9.0) * np.sin(p[..., 2] * 7.0 + p[..., 1] * 5.0)
    rgb = np.stack([60 + 150 * checker, 50 + 160 * fine, 200 - 120 * checker * fine], -1)
    rgb[z == 0] = [140, 180, 230]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_capture(
    folder: Path,
    *,
    frames: int = FRAMES,
    start: datetime | None = None,
    video_size: tuple[int, int] = (W, H),
    maps_size: tuple[int, int] = (dataset.DEPTH_W, dataset.DEPTH_H),
    fps: float = 30.0,
    depth_limit_m: float = 30.0,
    depth_scales: tuple[float, ...] = (1.0,),
    info: dict | None = None,
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unsure: Callable[[np.ndarray], np.ndarray] | None = None,
    blind: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Path:
    """A Stray Scanner folder: the video, depth and confidence PNGs ray-cast from a textured ground
    and wall, and the poses in Stray's OpenCV convention. With the other arguments, a capture of
    another shape: a ``video_size`` and ``maps_size`` of any aspect, ``fps`` frames a second, depth
    that stops at ``depth_limit_m`` and is off by ``depth_scales``, in turn frame by frame (a depth
    model's scale is not the same in every frame), the ``capture.json`` ``info`` of a depth model's,
    a ``box`` standing on the ground (its low and high corners), and where the model was ``unsure``
    (confidence 0, the depth kept) or ``blind`` (no depth): functions of a depth map's world points
    (rows, columns, 3) to the pixels, (rows, columns), that are so."""
    folder.mkdir(parents=True)
    began = start or datetime(2026, 10, 21, 18, 20, tzinfo=UTC)
    (vw, vh), (mw, mh) = video_size, maps_size
    video = np.stack([_texture(*_cast(*_pose(k, fps=fps), vw, vh, video_size, box=box)) for k in range(frames)])
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vw}x{vh}", "-r", f"{fps:g}",
         "-i", "pipe:0", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "16",
         "-metadata", f"creation_time={began.strftime('%Y-%m-%dT%H:%M:%S.000000Z')}", str(folder / "rgb.mp4")],
        input=video.tobytes(), check=True,
    )  # fmt: skip
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy"]
    depths, confidence = [], []
    for k in range(frames):
        p, R = _pose(k, fps=fps)
        q = _quat(R)
        rows.append(f"{1000 + k / fps:.4f}, {k:06d}, {p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}, "
                    f"{q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f}, {F}, {F}, {vw / 2}, {vh / 2}")  # fmt: skip
        z, points = _cast(p, R, mw, mh, video_size, depth_limit_m, box=box)
        z = z * depth_scales[k % len(depth_scales)]
        sure = np.where(z > 0, 2, 0)
        if unsure:
            sure[unsure(points)] = 0
        confidence.append(sure)
        if blind:
            z = np.where(blind(points), 0.0, z)
        depths.append(np.round(z * 1000).astype("<u2"))
    (folder / "odometry.csv").write_text("\n".join(rows) + "\n")
    (folder / "camera_matrix.csv").write_text(f"{F}, 0.0, {vw / 2}\n0.0, {F}, {vh / 2}\n0.0, 0.0, 1.0\n")
    if info:
        (folder / "capture.json").write_text(json.dumps(info))
    for name, data, fmt in (("depth", np.stack(depths), "gray16le"),
                            ("confidence", np.stack(confidence).astype("u1"), "gray")):  # fmt: skip
        (folder / name).mkdir()
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{mw}x{mh}",
             "-i", "pipe:0", "-start_number", "0", str(folder / name / "%06d.png")],
            input=data.tobytes(), check=True,
        )  # fmt: skip
    return folder


def test_a_capture_becomes_a_training_set_with_opengl_poses_and_lidar_points(tmp_path: Path) -> None:
    capture = make_capture(tmp_path / "scan")
    report = dataset.build(capture, tmp_path / "train", target=30, long_side=320, say=lambda _: None)
    assert report["frames"] == 30 and report["size"] == [320, 240]
    assert report["check"]["ok"] and report["check"]["depth_error"] < 0.01
    assert report["check"]["colour_error"] < 0.5 * report["check"]["mirrored_colour_error"]
    transforms = json.loads((tmp_path / "train" / "transforms.json").read_text())
    assert transforms["ply_file_path"] == "init.ply"
    frame = transforms["frames"][0]
    assert (tmp_path / "train" / frame["file_path"]).is_file()
    assert frame["fl_x"] == pytest.approx(F / 2) and frame["w"] == 320
    # OpenGL: the camera looks along its -z axis, which points the way it walks (world -z).
    c2w = np.array(frame["transform_matrix"])
    assert (-c2w[:3, 2]) @ np.array([0, 0, -1.0]) == pytest.approx(1.0, abs=1e-4)
    assert c2w[:3, 1] @ np.array([0, 1.0, 0]) == pytest.approx(1.0, abs=1e-4)  # y up
    # The LiDAR's points are on the ground and the wall they were rendered from.
    points = export.read_ply(tmp_path / "train" / "lidar.ply")
    xyz = np.stack([points["x"], points["y"], points["z"]], 1)
    on = np.minimum(
        np.abs(xyz[:, 1] - GROUND_Y), np.minimum(np.abs(xyz[:, 0] - WALL_X), np.abs(xyz[:, 0] - WALL_X - 1.5))
    )
    assert len(xyz) > 1000 and np.quantile(on, 0.95) < 0.05
    assert report["init"]["far_points"] > 0  # the wall and ground past 5.5 m
    # The sky shell: far out, above -10 degrees, coloured from frames that see it, part of init.ply.
    sky = export.read_ply(tmp_path / "train" / "sky.ply")
    sxyz = np.stack([sky["x"], sky["y"], sky["z"]], 1).astype(float)
    path = np.array([np.array(f["transform_matrix"])[:3, 3] for f in transforms["frames"]])
    reach = np.linalg.norm(sxyz - path.mean(0), axis=1)
    assert len(sxyz) == report["init"]["sky_points"] > 0
    assert reach == pytest.approx(np.full(len(reach), report["init"]["sky_radius_m"]), rel=0.01)
    assert report["init"]["sky_radius_m"] >= 100
    assert (sxyz[:, 1] - path.mean(0)[1] >= np.sin(np.radians(-10)) * reach - 0.5).all()
    assert (np.stack([sky["red"], sky["green"], sky["blue"]], 1).sum(1) > 0).mean() > 0.9
    init = export.read_ply(tmp_path / "train" / "init.ply")
    assert len(init) == report["init"]["points"] + report["init"]["far_points"] + report["init"]["sky_points"]


def test_a_frame_that_lost_its_confidence_map_is_not_used_and_the_others_are_judged_by_theirs(tmp_path: Path) -> None:
    from ingest.recon import single

    capture = make_capture(tmp_path / "scan", frames=36, unsure=lambda points: np.ones(points.shape[:2], bool))
    sure = make_capture(tmp_path / "sure", frames=36) / "confidence" / "000023.png"
    shutil.copy(sure, capture / "confidence" / "000023.png")
    (capture / "confidence" / "000022.png").unlink()
    readings = single.lidar_of(capture, single.read_scene(capture, capture / "rgb.mp4"), [21, 22, 23])
    assert not readings[21][1].any() and not readings[22][1].any()
    depth, confidence = readings[23]
    report = dataset.build(capture, tmp_path / "train", target=36, long_side=320, sky_points=0, say=lambda _: None)
    assert report["init"]["from_points"] == np.count_nonzero((depth > 0.2) & (depth < 5.5) & (confidence >= 1)) > 0
    shutil.rmtree(capture / "confidence")  # a capture without any: every frame's depth is taken as it is, as before
    assert dataset.read_confidence(capture, [21, 22]) is None
    assert (single.lidar_of(capture, single.read_scene(capture, capture / "rgb.mp4"), [22])[22][1] == 2).all()


def look_backwards(capture: Path) -> None:
    """The same walk with the camera looking backwards: what reading Stray's poses as OpenGL did."""
    lines = (capture / "odometry.csv").read_text().splitlines()
    turned = [lines[0]]
    for line in lines[1:]:
        cells = [c.strip() for c in line.split(",")]
        _, R = _pose(int(cells[1]))
        q = _quat(R @ np.diag([1.0, -1.0, -1.0]))
        cells[5:9] = [f"{v:.6f}" for v in q]
        turned.append(", ".join(cells))
    (capture / "odometry.csv").write_text("\n".join(turned) + "\n")


def test_the_check_refuses_poses_in_the_wrong_convention(tmp_path: Path) -> None:
    capture = make_capture(tmp_path / "scan")
    look_backwards(capture)
    report = dataset.build(capture, tmp_path / "train", target=30, long_side=320, say=lambda _: None)
    assert report["check"]["ok"] is False


def make_model_capture(
    folder: Path,
    *,
    frames: int = MODEL_FRAMES,
    maps_size: tuple[int, int] = (320, 180),
    depth_scales: tuple[float, ...] = (1.0,),
    **scene: Any,
) -> Path:
    """What a depth model makes from a plain 16:9 video: keyframes a second apart, depth maps of the
    video's aspect that stop at 9 m, and a ``capture.json`` trusting them to ``MODEL_REACH_M``. The
    ``scene`` is ``make_capture``'s ``box``, ``unsure`` and ``blind``."""
    info = {"by": "depth model", "made_from": "walk.mp4", "model": "synthetic", "metric_model": "synthetic",
            "keyframes": frames, "duration_s": float(frames), "video": [640, 360], "depth": list(maps_size),
            "metres_per_unit": 1.0, "reach_m": MODEL_REACH_M, "seconds": 1.0}  # fmt: skip
    return make_capture(folder, frames=frames, video_size=(640, 360), maps_size=maps_size, fps=1.0,
                        depth_limit_m=9.0, depth_scales=depth_scales, info=info, **scene)  # fmt: skip


def with_movers(capture: Path, boxes: dict[int, tuple[slice, slice]]) -> np.ndarray:
    """``capture`` (a depth model's: ``make_model_capture``) with a ``movers/`` folder: in each keyframe of ``boxes`` (its number ->
    rows, columns at the maps' size) a rectangle of movers, in the others none; its ``capture.json`` says their share, as
    ``videoscan.capture.write`` does. Returns the masks (n, h, w)."""
    info = json.loads((capture / "capture.json").read_text())
    (mw, mh), n = info["depth"], info["keyframes"]
    moving = np.zeros((n, mh, mw), bool)
    for k, (rows, cols) in boxes.items():
        moving[k, rows, cols] = True
    write_maps(capture / "movers", moving.astype(np.uint8) * 255, "gray")
    (capture / "capture.json").write_text(json.dumps(info | {"movers_share": round(float(moving.mean()), 4)}))
    return moving


def test_a_picture_with_movers_has_a_mask_brush_finds_by_its_stem_and_a_picture_without_has_none(
    tmp_path: Path,
) -> None:
    capture = make_model_capture(tmp_path / "walk")
    moving = with_movers(capture, {2: (slice(40, 120), slice(100, 140)), 5: (slice(0, 30), slice(0, 20))})
    report = dataset.build(capture, tmp_path / "train", target=100, long_side=320, say=lambda _: None)
    assert report["size"] == [320, 180]  # the maps' own size here: no resizing between them
    folder = tmp_path / "train" / dataset.MASKS
    pictures = [
        Path(f["file_path"]) for f in json.loads((tmp_path / "train" / "transforms.json").read_text())["frames"]
    ]
    # Brush's lookup: the file with the picture's stem in <the pictures' folder>/../masks; only the two pictures with movers have one
    assert {p.parent.name for p in pictures} == {"images"}
    assert sorted(p.name for p in folder.iterdir()) == [f"{pictures[2].stem}.png", f"{pictures[5].stem}.png"]
    got = dataset.read_maps([folder / f"{pictures[k].stem}.png" for k in (2, 5)], "gray", "u1")
    assert got.shape == (2, 180, 320) and set(np.unique(got)) == {0, 255}  # Brush's polarity: 0 is not learned from
    reach = movers.band(320, dataset.MASK_GROW)
    for mask, k in zip(got, (2, 5), strict=True):
        assert ((mask == 0) == movers.grow(moving[k], reach)).all()  # the movers grown by the named constant
    share = float((got == 0).sum()) / (18 * 180 * 320)  # over every training picture, the ones without a mask too
    assert report["masks"] == {"pictures": 2, "share": round(share, 4)} and 0 < share < 0.02
    shutil.rmtree(capture / "movers")
    again = dataset.build(capture, tmp_path / "again", target=100, long_side=320, say=lambda _: None)
    assert again["masks"] is None and not (tmp_path / "again" / dataset.MASKS).exists()  # no movers, no masks


def test_a_mask_is_a_png_of_its_pictures_own_size_that_ffmpeg_reads_back(tmp_path: Path) -> None:
    left_out = np.zeros((7, 13), bool)  # an odd size: no row is padded
    left_out[2:5, 3:11] = True
    dataset.write_mask(tmp_path / "00003.png", left_out)
    assert dataset.png_size(tmp_path / "00003.png") == (13, 7)
    decoded = dataset.read_maps([tmp_path / "00003.png"], "gray", "u1")[0]
    assert (decoded == np.where(left_out, 0, 255)).all()


def test_a_depth_models_capture_is_trained_from_its_first_frame_to_its_reach(tmp_path: Path) -> None:
    capture = make_model_capture(tmp_path / "walk")
    lines: list[str] = []
    report = dataset.build(capture, tmp_path / "train", target=100, long_side=320, say=lines.append)
    assert report["size"] == [320, 180] and report["frames"] == MODEL_FRAMES  # every keyframe, at the video's aspect
    assert f"Fusing depth from {MODEL_FRAMES} frames" in lines and not any("LiDAR" in line for line in lines)
    assert report["check"]["ok"] is True and report["check"]["depth_error"] < 0.01
    transforms = json.loads((tmp_path / "train" / "transforms.json").read_text())
    assert transforms["frames"][0]["frame"] == 0  # no half second of ARKit settling to skip
    # Points are kept to the reach, 8.5 m, past a scanner's 5.5: some lie farther than that ahead of
    # the last camera, which no earlier camera is nearer to. There is no far tier.
    points = export.read_ply(tmp_path / "train" / "lidar.ply")
    ahead = np.array(transforms["frames"][-1]["transform_matrix"])[2, 3] - points["z"]
    assert (ahead > 5.6).sum() > 100 and ahead.max() < MODEL_REACH_M + 0.05 and report["init"]["far_points"] == 0
    assert len(cameras(capture, 640, 360)["t"]) == MODEL_FRAMES  # a sparse capture keeps every camera

    # Without its capture.json the same files are a scanner's: the first second is skipped, and
    # what the LiDAR could not reach is a far tier.
    (capture / "capture.json").unlink()
    lines.clear()
    scanner = dataset.build(capture, tmp_path / "again", target=100, long_side=320, say=lines.append)
    assert json.loads((tmp_path / "again" / "transforms.json").read_text())["frames"][0]["frame"] == 1
    assert scanner["frames"] == MODEL_FRAMES - 1 and scanner["init"]["far_points"] > 0
    assert f"Fusing LiDAR depth from {MODEL_FRAMES - 1} frames" in lines
    assert any(line.startswith("Starting cloud:") and " LiDAR points from " in line for line in lines)


def test_a_short_depth_model_capture_passes_the_pose_check_on_every_pair_of_keyframes(tmp_path: Path) -> None:
    """The check needs 5 pairs of kept frames; a scanner's every third would give 8 keyframes 3."""
    capture = make_model_capture(tmp_path / "walk", frames=8)
    report = dataset.build(capture, tmp_path / "train", target=100, long_side=320, say=lambda _: None)
    assert report["check"]["pairs"] == 7 and report["check"]["ok"] is True


def test_a_depth_models_depth_may_differ_by_5_percent_between_frames_where_a_scanners_may_not(tmp_path: Path) -> None:
    """A model's scale is not the same in every frame (here 1.00 and 1.05 in turn); the check reads
    that as depth error. A uniform scale would not show: the frames agree with each other."""
    capture = make_model_capture(tmp_path / "walk", depth_scales=(1.0, 1.05))
    model = dataset.build(capture, tmp_path / "train", target=100, long_side=320, say=lambda _: None)["check"]
    assert model["ok"] is True and model["depth_error"] == pytest.approx(0.05, abs=0.01)
    (capture / "capture.json").unlink()  # the same maps from a LiDAR would be wrong, by its 3%, and only in depth
    scanner = dataset.build(capture, tmp_path / "again", target=100, long_side=320, say=lambda _: None)["check"]
    assert scanner["ok"] is False and scanner["depth_error"] > 0.03
    assert scanner["colour_error"] < 0.85 * scanner["mirrored_colour_error"]


def test_the_check_still_refuses_a_depth_models_poses_in_the_wrong_convention(tmp_path: Path) -> None:
    capture = make_model_capture(tmp_path / "walk", frames=8)
    look_backwards(capture)
    report = dataset.build(capture, tmp_path / "train", target=100, long_side=320, say=lambda _: None)
    assert report["check"]["ok"] is False


def test_a_capture_whose_depth_maps_do_not_have_its_videos_aspect_is_refused(tmp_path: Path) -> None:
    capture = make_model_capture(tmp_path / "walk", frames=3, maps_size=(256, 192))  # 4:3 maps for a 16:9 video
    with pytest.raises(ValueError, match=r"depth maps are 256x192 \(aspect 1.333\) but its video is 640x360"):
        dataset.build(capture, tmp_path / "train", say=lambda _: None)
    # A model's 504 x 284 is 0.2% off 16:9, within the 2% allowed; a header is all that is read.
    header = tmp_path / "depth" / "000000.png"
    header.parent.mkdir()
    header.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 504, 284))
    assert dataset.depth_size({0: header}, 1920, 1080) == (504, 284)
    with pytest.raises(ValueError, match="must agree to within 2%"):
        dataset.depth_size({0: header}, 640, 480)


def test_every_third_map_of_a_scanner_is_fused_and_a_keyframe_capture_fuses_all_but_the_held() -> None:
    usable = list(range(15, 90))  # a scanner's 30 a second, from half a second in
    fused, held = mesh._split(np.arange(90) / 30, usable)
    assert fused.tolist() == usable[::3]
    assert held.tolist() == [i for k, i in enumerate(usable) if k % 3 == 1][::4]  # as it always was
    usable = list(range(40))  # keyframes a second apart
    fused, held = mesh._split(np.arange(40.0), usable)
    assert held.tolist() == list(range(4, 40, 5))
    assert sorted([*fused.tolist(), *held.tolist()]) == usable  # the check's maps are the only ones left out


def test_a_depth_models_voxels_keep_their_size_to_18_m_of_reach_and_grow_with_it_beyond() -> None:
    assert mesh._voxel(0.04, 8.5) == mesh._voxel(0.04, 17.9) == mesh._voxel(0.04, 18.0) == 0.04
    assert mesh._voxel(0.04, 36.0) == pytest.approx(0.08)  # the grid holds what it does at 18 m
    assert mesh._voxel(0.04, 27.0) == pytest.approx(0.06)


def test_a_depth_models_capture_is_fused_to_a_mesh_to_its_reach(tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    capture = make_model_capture(tmp_path / "walk")
    lines: list[str] = []
    made = mesh.build(capture, tmp_path / "scene.glb", say=lines.append)
    voxel = 0.04  # its reach is under 18 m: the scanner's voxels
    held = len(range(4, MODEL_FRAMES, 5))
    assert made["voxel_m"] == pytest.approx(voxel, abs=1e-4)
    assert made["fused_frames"] == MODEL_FRAMES - held and made["check"]["frames"] == held
    assert made["triangles"] > 1000 and made["check"]["median_m"] < 2 * voxel
    assert any(" held-out points lie a median " in line for line in lines) and not any(
        "LiDAR" in line for line in lines
    )
    assert made["ground"]["height"] == pytest.approx(GROUND_Y, abs=voxel / 2)  # a model's mesh has its ground plane
    assert sum(line.startswith("Ground: ") for line in lines) == 1  # ... (test_ground.py has the rest)


def read_picture(path: Path, size: tuple[int, int]) -> np.ndarray:
    """A picture's pixels, RGB, (rows, columns, 3); it must be ``size`` (width, height)."""
    assert dataset._video_size(path)[:2] == size
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3)


def project_to_picture(frame: dict, point: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """A world point's (column, row) in the picture of an ``index.json`` frame and its camera Z, by
    the formulas the index is documented with (X right, Y up, Z back; ``v`` down from the top)."""
    position, forward, up = (np.array(frame[k]) for k in ("position", "forward", "up"))
    along = point - position
    x, y, z = along @ np.cross(forward, up), along @ up, -(along @ forward)
    u, v = frame["cx"] + frame["fx"] * x / -z, frame["cy"] - frame["fy"] * y / -z
    return np.array([u * size[0] - 0.5, v * size[1] - 0.5]), float(z)  # a pixel's centre is half in from its edge


def test_a_depth_models_capture_writes_every_keyframe_and_where_it_was_taken_from(tmp_path: Path) -> None:
    capture = make_model_capture(tmp_path / "walk")
    folder = tmp_path / "mesh" / "frames"
    lines: list[str] = []
    made = mesh_frames.write(capture, capture / "rgb.mp4", folder, say=lines.append)
    index = json.loads((folder / "index.json").read_text())
    size = (640, 360)  # the video's: never larger, though 960 would be allowed
    assert made == {"index": "frames/index.json", "count": MODEL_FRAMES, "size": [640, 360],
                    "bytes": sum(p.stat().st_size for p in folder.iterdir())}  # fmt: skip
    assert index["size"] == [640, 360] and not any("sharpness" in line for line in lines)  # keyframes are not scored
    assert [f["file"] for f in index["frames"]] == [f"{k:06d}.jpg" for k in range(MODEL_FRAMES)]
    assert [f["t"] for f in index["frames"]] == [float(k) for k in range(MODEL_FRAMES)]  # all of them, no settling
    assert index["frames"][0] == {"file": "000000.jpg", "t": 0.0, "position": [0, 0, 0], "forward": [0, 0, -1],
                                  "up": [0, 1, 0], "fx": 0.78125, "fy": 1.388889, "cx": 0.500781, "cy": 0.501389}  # fmt: skip
    pictures = [read_picture(folder / f["file"], size) for f in index["frames"]]

    for k in (2, 9, 16):
        frame, (position, R) = index["frames"][k], _pose(k, fps=1.0)
        # The point a pixel of the video sees projects back onto that pixel (the principal point counts
        # from the first pixel's centre: half a pixel is the difference).
        points = _cast(position, R, *size, size)[1]
        for column, row in ((120, 300), (330, 250), (560, 320)):
            pixel, z_cam = project_to_picture(frame, points[row, column], size)
            assert z_cam < 0 and np.abs(pixel - [column, row]).max() < 0.25
        # The ground's checker has lines every 0.25 m, red 60 on one side and 210 on the other. About
        # 4.3 m ahead 0.08 m is 3 px: a point projected more than 2 px off would be on the wrong side.
        line = np.floor((position[2] - 4.2) * 4) / 4
        for dz in (0.08, -0.08):
            point = np.array([0.125, GROUND_Y, line + dz])
            red = int(_texture(np.ones((1, 1)), point[None, None])[0, 0, 0])
            column, row = np.round(project_to_picture(frame, point, size)[0]).astype(int)
            assert abs(int(pictures[k][row, column, 0]) - red) < 30
        assert project_to_picture(frame, position - 2 * np.array(frame["forward"]), size)[1] > 0  # behind: Z > 0


def test_picture_sizes_are_even_never_above_the_video_or_the_long_side() -> None:
    size = mesh_frames.picture_size
    assert size(640, 360, 960) == (640, 360) and size(1920, 1080, 960) == (960, 540)
    assert size(1080, 1920, 960) == (540, 960) and size(641, 361, 960) == (640, 360)
    assert size(1000, 750, 999) == (998, 748)


def test_a_scanners_capture_writes_a_frame_a_second_the_sharpest_of_each_stretch(tmp_path: Path) -> None:
    capture = make_capture(tmp_path / "scan", frames=120)  # 4 s at 30 a second
    video = capture / "rgb.mp4"
    made = mesh_frames.write(capture, video, tmp_path / "frames", say=lambda _: None)
    index = json.loads((tmp_path / "frames" / "index.json").read_text())
    assert made["count"] == len(index["frames"]) == 4 and made["size"] == [W, H]  # not `most`, 120
    t = np.array([f["t"] for f in index["frames"]])
    assert (t >= dataset.SETTLE_S).all() and (np.diff(t) > 0).all()  # none from the first half second
    scores = dataset.sharpness(video, W, H)
    usable = np.arange(len(scores)) / 30 >= dataset.SETTLE_S
    assert np.round(t * 30).astype(int).tolist() == dataset.choose(scores, 4, usable).tolist()
    assert mesh_frames.write(capture, video, tmp_path / "few", most=2, say=lambda _: None)["count"] == 2


def test_a_frame_is_usable_with_a_pose_and_past_the_settling_period() -> None:
    odo = dataset.Odometry(np.arange(6), np.arange(6) * 0.25, np.tile(np.eye(4), (6, 1, 1)), np.zeros((6, 4)))
    odo.c2w[1] = np.nan
    scanner, model = dataset.Source(0.5, None, 0.03), dataset.Source(0.0, 8.5, 0.1)
    assert dataset.usable_frames(odo, 6, scanner).tolist() == [False, False, True, True, True, True]
    assert dataset.usable_frames(odo, 4, model).tolist() == [True, False, True, True]  # the first n only


def test_a_scans_mesh_comes_with_the_frames_that_saw_it(vault: Vault, tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    from ingest.phone.importer import import_phone

    import_phone(vault, [make_capture(tmp_path / "drop" / "scan")], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    folder = moment / "mesh" / "frames"
    entry = mesh_moment(vault, moment.parent.parent.name, moment.name, say=lambda _: None)
    saw = entry["frames"]
    assert read_json(moment / "scene.json")["mesh"]["frames"] == saw
    assert saw["index"] == "mesh/frames/index.json" and saw["count"] == 3  # a 3 s walk, its first half second settling
    assert saw["size"] == [W, H] and (moment / saw["index"]).is_file()
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["000000.jpg", "000001.jpg", "000002.jpg", "index.json"]
    assert saw["bytes"] == sum(p.stat().st_size for p in folder.iterdir())
    assert [f["file"] for f in json.loads((moment / saw["index"]).read_text())["frames"]] == files[:3]

    (folder / "000099.jpg").write_bytes(b"left by an earlier run")
    again = mesh_moment(vault, moment.parent.parent.name, moment.name, say=lambda _: None)
    assert sorted(p.name for p in folder.iterdir()) == files and again["frames"]["count"] == 3


def test_frames_that_cannot_be_written_do_not_lose_the_mesh(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingest.phone.importer import import_phone

    def made_mesh(capture: Path, target: Path, *, video: Path, say: object) -> dict:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic mesh")
        return {"triangles": 1, "vertices": 1, "fused_frames": 1, "voxel_m": 0.04, "bounds": None, "check": {},
                "ground": None, "seconds": 0.0, "bytes": 14}  # fmt: skip

    def refused(*_: object, **__: object) -> dict:
        raise RuntimeError("ffmpeg could not extract frames")

    import_phone(vault, [make_capture(tmp_path / "drop" / "scan")], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    day = moment.parent.parent.name
    monkeypatch.setattr(mesh, "build", made_mesh)
    assert mesh_moment(vault, day, moment.name, say=lambda _: None)["frames"]["count"] == 3
    monkeypatch.setattr(mesh_frames, "write", refused)
    lines: list[str] = []
    entry = mesh_moment(vault, day, moment.name, say=lines.append)
    assert "frames" not in entry and "frames" not in read_json(moment / "scene.json")["mesh"]
    assert entry["status"] == "made" and (moment / "mesh" / "scene.glb").is_file()
    assert any("ffmpeg could not extract frames" in line for line in lines)
    assert not (moment / "mesh" / "frames").exists()  # no pictures the entry does not list


def test_the_scan_heading_is_the_way_the_camera_looks(tmp_path: Path) -> None:
    capture = make_capture(tmp_path / "scan", frames=30)
    scan = stray.read({"video": capture / "rgb.mp4", "odometry": capture / "odometry.csv"})
    scan.fit = {"rotation_deg": 0.0, "offset_s": 0, "rmse_m": 0.1}  # ARKit -z is north
    assert np.allclose(stray.heading(scan), 0.0, atol=0.5) or np.allclose(stray.heading(scan), 360.0, atol=0.5)
    scan.rotation = np.array([_quat(_pose(0, yaw_deg=90)[1])] * len(scan.t))  # turned to face west
    assert np.allclose(stray.heading(scan), 270.0, atol=0.5)


def test_splats_for_the_viewer(tmp_path: Path) -> None:
    n = 5
    fields = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
              "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{k}" for k in range(9)]  # fmt: skip
    data = np.zeros(n, dtype=[(f, "<f4") for f in fields])
    data["x"] = np.arange(n)
    data["scale_0"] = data["scale_1"] = data["scale_2"] = np.log([0.01, 0.02, 0.03, 0.04, 0.05])
    data["opacity"] = [5.0, 5.0, 5.0, 5.0, -10.0]  # the last is all but invisible
    data["rot_0"] = 2.0  # w, unnormalized
    data["f_dc_0"] = (1.0 - 0.5) / export.SH_C0  # red 1.0
    ply = tmp_path / "splat.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 5\n"
        + "".join(f"property float {f}\n" for f in fields)
        + "end_header\n"
    )
    ply.write_bytes(header.encode() + data.tobytes())
    info = export.splat_from_gaussians(ply, tmp_path / "scene.splat")
    records = np.frombuffer((tmp_path / "scene.splat").read_bytes(), export.RECORD)
    assert info["splats"] == 4 and len(records) == 4 and info["bytes"] == 4 * 32
    assert list(records["position"][:, 0]) == [3, 2, 1, 0]  # biggest first
    assert records["scale"][0] == pytest.approx([0.04] * 3)
    assert list(records["rgba"][0]) == [255, 128, 128, 253]
    assert list(records["rotation"][0]) == [255, 128, 128, 128]  # w=1 normalized


def test_splats_covering_the_walked_path_are_left_out(tmp_path: Path) -> None:
    path = np.array([[0, 0, 0], [0, 0, -10.0]])
    position = np.array([[0, 0, -5.0], [2, 0, -5.0], [1.5, 0, -5.0], [0.1, 0.1, -20.0]], np.float32)
    scale = np.array([[0.02] * 3, [0.05] * 3, [1.0] * 3, [0.02] * 3], np.float32)
    # on the path; 2 m beside it and small; 1.5 m beside it but 1 m across (2 sigma reaches); past its end
    assert export.covering(position, scale, path).tolist() == [True, False, True, False]


def fake_brush(folder: Path) -> Path:
    """A stand-in for Brush that logs like it and exports a two-splat PLY."""
    script = folder / "fake_brush.py"
    script.write_text(
        "import sys, pathlib, numpy as np\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--export-path') + 1]) / args[args.index('--export-name') + 1]\n"
        "steps = int(args[args.index('--total-steps') + 1])\n"
        "print('Loaded dataset with 29 training, 1 eval views', flush=True)\n"
        "for s in range(0, steps + 1, steps // 4): print(f'{s}/{steps}', end='\\r', flush=True)\n"
        "print('Refine iter 200, 12345 splats', flush=True)\n"
        "print(f'Eval iter {steps}: PSNR 27.5, ssim 0.91', flush=True)\n"
        "f = ['x','y','z','scale_0','scale_1','scale_2','opacity','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2']\n"
        "d = np.zeros(2, dtype=[(k, '<f4') for k in f]); d['rot_0'] = 1; d['opacity'] = 3; d['x'] = 3\n"
        "for k in ('scale_0', 'scale_1', 'scale_2'): d[k] = -4  # 2 cm, beside the walk\n"
        "h = 'ply\\nformat binary_little_endian 1.0\\nelement vertex 2\\n' + ''.join(f'property float {k}\\n' for k in f) + 'end_header\\n'\n"
        "out.write_bytes(h.encode() + d.tobytes())\n"
    )
    launcher = folder / ("fake_brush.cmd" if os.name == "nt" else "fake_brush")
    if os.name == "nt":
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    return launcher


def test_a_scan_moment_gets_its_lidar_preview_then_its_trained_splat(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingest.phone.importer import import_phone

    capture = make_capture(tmp_path / "drop" / "scan")
    import_phone(vault, [capture], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    day = moment.parent.parent
    scene = read_json(moment / "scene.json")
    assert scene["capture"]["depth_frames"] == FRAMES  # the importer keeps depth and poses
    assert find_capture(vault, moment) == moment / "capture"

    monkeypatch.setenv("DAYCUBE_BRUSH", str(fake_brush(tmp_path)))
    lines: list[str] = []
    splat = splat_moment(vault, day.name, moment.name, steps=400, frames=30, say=lines.append)
    assert splat["status"] == "trained" and splat["trained"] == "splat/scene.splat"
    assert splat["training"]["psnr_db"] == 27.5 and splat["training"]["trainer"] == f"Brush {brush.VERSION}"
    assert (moment / "splat" / "lidar.splat").stat().st_size == 32 * splat["points"]
    assert splat["points"] == splat["dataset"]["init"]["points"] + splat["dataset"]["init"]["far_points"]
    assert (moment / "splat" / "scene.splat").stat().st_size == 32 * 2
    cams = json.loads((moment / "splat" / "cameras.json").read_text())
    assert len(cams["t"]) == math.ceil(FRAMES / 3) and cams["forward"][0] == pytest.approx([0, 0, -1], abs=1e-3)
    assert read_json(moment / "scene.json")["splat"]["status"] == "trained"
    assert any("Poses agree with the LiDAR" in line for line in lines)

    # Importing the same capture again keeps what the GPU made.
    import_phone(vault, [capture], transcribe=False, say=lambda _: None)
    assert (moment / "splat" / "scene.splat").is_file()
    assert read_json(moment / "scene.json")["splat"]["status"] == "trained"


def test_a_failed_training_keeps_the_preview_and_says_why(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingest.phone.importer import import_phone

    capture = make_capture(tmp_path / "drop" / "scan")
    import_phone(vault, [capture], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    day = moment.parent.parent
    broken = tmp_path / ("broken.cmd" if os.name == "nt" else "broken")
    broken.write_text(
        "@echo out of memory\n@exit /b 3\n" if os.name == "nt" else "#!/bin/sh\necho out of memory\nexit 3\n"
    )
    broken.chmod(broken.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(broken))
    with pytest.raises(RuntimeError, match="out of memory"):
        splat_moment(vault, day.name, moment.name, steps=100, frames=30, say=lambda _: None)
    splat = read_json(moment / "scene.json")["splat"]
    assert splat["status"] == "failed" and "out of memory" in splat["error"]
    assert (moment / "splat" / "lidar.splat").is_file()
    with pytest.raises(SplatError, match="not a scan"):
        audio = moment.parent / "mo_voice_x"
        audio.mkdir()
        (audio / "scene.json").write_text('{"kind": "audio"}')
        splat_moment(vault, day.name, "mo_voice_x", say=lambda _: None)


def test_brush_progress_is_read_from_its_log() -> None:
    p = brush.Progress(total=30000)
    for line in ["Loaded dataset with 400 training, 16 eval views", "  1200/30000 [00:30]", "Refine iter 1200, 815433 splats",
                 "Eval iter 3000: PSNR 23.41, ssim 0.712", "15000/30000"]:  # fmt: skip
        p.read(line)
    assert (p.step, p.splats, p.psnr, p.ssim) == (15000, 815433, [(3000, 23.41)], 0.712)

    # Brush 0.3.0 headless (the RTX 5070, 2026-10-25): no progress bar, only its log
    p = brush.Progress(total=30000)
    for line in ["[2026-10-25T15:37:31Z INFO  brush_cli] Loaded dataset with 403 training, 17 eval views",
                 "[2026-10-25T15:38:59Z INFO  brush_cli] Refine iter 1801, 2154157 splats."]:  # fmt: skip
        p.read(line)
    assert (p.step, p.splats) == (1800, 2154157)


def test_new_scans_get_their_preview_then_train_when_the_pc_is_free(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from ingest.jobs import stages, worker
    from ingest.jobs.stages import discover
    from ingest.jobs.store import Jobs
    from ingest.jobs.worker import run_next
    from ingest.phone.importer import import_phone

    capture = make_capture(tmp_path / "drop" / "scan")
    import_phone(vault, [capture], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    monkeypatch.delenv("DAYCUBE_BRUSH", raising=False)
    monkeypatch.delenv("DAYCUBE_SPLAT_TRAIN", raising=False)
    monkeypatch.setenv("DAYCUBE_TOOLS", str(tmp_path / "no-tools"))  # no Brush installed
    jobs = Jobs.of(vault.root)
    day, night = datetime(2026, 10, 25, 14, 0), datetime(2026, 10, 25, 3, 0)
    quiet = {"say": lambda _: None}

    def fake_mesh(owner: Vault, inputs: dict, say: object) -> dict:
        # Scheduling is model-free; metric mesh reconstruction has its own optional tests.
        folder = owner.day_path(inputs["date"]) / "moments" / inputs["moment"]
        (folder / "mesh").mkdir()
        (folder / "mesh" / "scene.glb").write_bytes(b"synthetic mesh scheduling fixture")
        scene = read_json(folder / "scene.json")
        scene["mesh"] = {"status": "made", "file": "mesh/scene.glb"}
        owner.write_json(folder / "scene.json", scene)
        return {"triangles": 1, "median_m": 0.0}

    table = dict(stages.STAGES)
    table["scan_mesh"] = replace(table["scan_mesh"], ready=lambda: False, run=fake_mesh)
    table["scan_items"] = replace(table["scan_items"], ready=lambda: False)  # its own test: test_items.py
    monkeypatch.setattr(stages, "STAGES", table)
    monkeypatch.setattr(worker, "STAGES", table)

    assert len(discover(vault, jobs)) == 3 and discover(vault, jobs) == []  # mesh, items and preview, queued once
    assert run_next(vault, jobs, "cpu", "cpu", **quiet)["stage"] == "splat_preview"
    assert run_next(vault, jobs, "cpu", "cpu", **quiet) is None
    assert jobs.status()["stages"]["scan_mesh"]["queued"] == 1  # optional tool unavailable
    table["scan_mesh"] = replace(table["scan_mesh"], ready=lambda: True)
    assert run_next(vault, jobs, "cpu", "cpu", **quiet)["stage"] == "scan_mesh"
    assert read_json(moment / "scene.json")["splat"]["status"] == "lidar"
    assert read_json(moment / "scene.json")["mesh"]["status"] == "made" and (moment / "mesh" / "scene.glb").is_file()
    assert jobs.status()["stages"]["splat_train"]["queued"] == 1  # the preview leads to training
    # Without Brush it never trains, idle or not: installing it is your call (daycube splat).
    assert run_next(vault, jobs, "gpu", "gpu", idle_s=3600, now=day, **quiet) is None
    monkeypatch.setenv("DAYCUBE_BRUSH", str(fake_brush(tmp_path)))
    assert run_next(vault, jobs, "gpu", "gpu", idle_s=60, now=day, **quiet) is None  # you are at the PC
    result = run_next(vault, jobs, "gpu", "gpu", idle_s=60, now=night, **quiet)
    assert result["did"] == "done" and result["outputs"]["psnr_db"] == 27.5
    assert read_json(moment / "scene.json")["splat"]["status"] == "trained"
    assert discover(vault, jobs) == [] and run_next(vault, jobs, "gpu", "gpu", idle_s=3600, now=day, **quiet) is None


def test_one_scan_is_made_by_one_process_at_a_time(tmp_path: Path) -> None:
    from ingest.splat.run import Busy, exclusive

    with exclusive(tmp_path / "work"), pytest.raises(Busy), exclusive(tmp_path / "work"):
        pass
    with exclusive(tmp_path / "work"):  # released
        pass
