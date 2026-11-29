"""A box room as a finished scan moment, for the tests of ``ingest.imagined``.

An 8 x 3 x 8 m room, open at the top (a ray that goes up meets nothing), with its floor and four walls as the mesh.
The phone walks along +z at eye height, looking along +z, from z = -2 at t = 0 to z = 2 at t = 10 s; three keyframes
are cut from it, each a picture of one flat colour, so what colours a pixel can be read off it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

LOW, HIGH = (-4.0, 0.0, -4.0), (4.0, 3.0, 4.0)  # the room's corners, metres
EYE_M = 1.5
WALK_S = 10.0
KEYFRAMES = ((2.0, (200, 40, 40)), (5.2, (40, 200, 40)), (8.0, (40, 40, 200)))  # seconds, the picture's colour
PICTURE = (160, 90)  # px, width and height of a keyframe
FOCAL = 0.5  # a keyframe's focal length in pictures: it sees slopes up to 0.96 either side (its edge is 0.02 in)
VOXEL_M = 0.04


def walk_z(seconds: float) -> float:
    return -2.0 + 4.0 * seconds / WALK_S


def make_moment(moment: Path) -> None:
    """``moment`` (a folder) holding ``scene.json``, ``splat/cameras.json``, ``mesh/scene.glb`` and ``mesh/frames/``."""
    o3d = pytest.importorskip("open3d")  # the mesh extra's: a test that needs the room is skipped without it
    (moment / "splat").mkdir(parents=True)
    (moment / "mesh" / "frames").mkdir(parents=True)
    (x0, y0, z0), (x1, y1, z1) = LOW, HIGH
    corners = np.array([[x, y, z] for y in (y0, y1) for z in (z0, z1) for x in (x0, x1)], float)  # 0-3 floor, 4-7 top
    quads = [(0, 1, 3, 2), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]  # floor and four walls
    triangles = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners), o3d.utility.Vector3iVector(triangles))
    assert o3d.io.write_triangle_mesh(str(moment / "mesh" / "scene.glb"), mesh)
    times = np.arange(0.0, WALK_S + 1)
    forward, up = [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]
    cameras = {
        "t": times.tolist(), "position": [[0.0, EYE_M, walk_z(t)] for t in times], "forward": [forward] * len(times),
        "up": [up] * len(times), "fov_long_deg": 60.0, "fov_short_deg": 40.0,
    }  # fmt: skip
    (moment / "splat" / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
    frames = []
    for k, (seconds, colour) in enumerate(KEYFRAMES):
        Image.new("RGB", PICTURE, colour).save(moment / "mesh" / "frames" / f"{k:06d}.jpg", quality=95)
        frames.append({
            "file": f"{k:06d}.jpg", "t": seconds, "position": [0.0, EYE_M, walk_z(seconds)], "forward": forward,
            "up": up, "fx": FOCAL, "fy": FOCAL, "cx": 0.5, "cy": 0.5,
        })  # fmt: skip
    (moment / "mesh" / "frames" / "index.json").write_text(
        json.dumps({"size": list(PICTURE), "frames": frames}), encoding="utf-8"
    )
    scene = {
        "kind": "camera-path",
        "splat": {"status": "lidar", "cameras": "splat/cameras.json"},
        "mesh": {
            "status": "made", "file": "mesh/scene.glb", "voxel_m": VOXEL_M, "bounds": {"min": list(LOW), "max": list(HIGH)},
            "frames": {"index": "mesh/frames/index.json", "count": len(frames), "size": list(PICTURE), "bytes": 0},
        },
    }  # fmt: skip
    (moment / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
