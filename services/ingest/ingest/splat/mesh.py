"""A scan's surfaces as a coloured mesh: the LiDAR's depth maps fused into a truncated signed
distance field at ARKit's poses (Open3D ``ScalableTSDFVolume``, the ``mesh`` extra), coloured from
the video at the depth maps' resolution, then cleaned and simplified for the viewer.

The splat shows how the walk looked; the mesh is where its surfaces are, metric and with no
training: the ground under the follow camera, and geometry for the world-model data.

About ``FUSE_PER_S`` depth maps a second are fused (medium or high confidence, within the depth's
reach: ``max_depth_m`` for a scanner, ``reach_m`` of a depth model's capture, see
``dataset.read_source``, and not where the capture's ``movers/`` say something moved: a walker is not a surface);
others are kept back to check the result: the median distance from their points to the mesh, which leaves out
the movers too.

A depth model's capture also gets a level ground plane where its frames saw ground that the fusion could
not confirm (``ground``), and that plane's texture, made from all the frames' own pixels (``groundtex``); a
scanner's ground is measured and its mesh is left as fused.
"""

from __future__ import annotations

import importlib.util
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import dataset, ground, groundtex

if TYPE_CHECKING:
    import open3d as o3d

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
LIDAR_M = 5.0  # the LiDAR's reliable range for fusing
# The reach at which a depth model's capture was measured to fit 4 cm voxels in the grid and build in 11 s
# (one reaching 17.9 m); beyond it the voxels grow with the reach, so the grid holds no more than it did there.
FINE_REACH_M = 18.0
LIDAR_WEIGHT = 3.0  # maps that must see a voxel to keep it: a LiDAR's come 10 a second, and noise is seen once
MODEL_WEIGHT = 1.0  # a depth model's maps, about 1 a second, are each the agreement of neighbouring views
FUSE_PER_S = 10  # depth maps fused a second: every third of a scanner's 30
HOLD_EVERY = 5  # a capture that fuses every map holds back one usable map in this many for the check


def available() -> bool:
    """Whether Open3D is installed, without importing it: the receiver's job thread asks every
    minute, and importing Open3D costs it about 150 MB for as long as it runs."""
    return importlib.util.find_spec("open3d") is not None


def _split(t: np.ndarray, usable: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The frames to fuse and the frames held back to check the mesh against, among the ``usable``
    ones (frame times ``t``, seconds). Every ``every``-th is fused, ``every`` giving about
    ``FUSE_PER_S`` a second (3 at a scanner's 30), and every fourth of those half-way between two
    fused ones is held. A capture too sparse to skip any fuses all but every ``HOLD_EVERY``-th frame,
    which is held: the check's frames are never fused."""
    every = max(1, round(dataset.frame_rate(t[usable]) / FUSE_PER_S))
    if every == 1:
        held = usable[HOLD_EVERY - 1 :: HOLD_EVERY]
        return np.array([i for k, i in enumerate(usable) if (k + 1) % HOLD_EVERY]), np.array(held)
    held = [i for k, i in enumerate(usable) if k % every == every // 2][::4]
    return np.array(usable[::every]), np.array(held)


def _voxel(voxel_m: float, reach_m: float) -> float:
    """The voxel size for a depth model's capture reaching ``reach_m``: ``voxel_m`` up to
    ``FINE_REACH_M``, in proportion to the reach beyond it."""
    return voxel_m * max(1.0, reach_m / FINE_REACH_M)


def build(
    capture: Path,
    target: Path,
    *,
    video: Path | None = None,
    voxel_m: float = 0.04,
    max_depth_m: float = LIDAR_M,
    min_confidence: int = 1,
    max_triangles: int = 600_000,
    min_component: int = 400,
    say: Callable[[str], None] = print,
) -> dict:
    """Write the mesh to ``target`` (``.glb``); returns its counts and the check. A depth model's
    capture is fused to its ``reach_m`` in place of ``max_depth_m``, with ``voxel_m`` kept up to a reach
    of ``FINE_REACH_M`` and growing in proportion to the reach beyond it, and has its ground plane
    (``ground``, ``_add_ground``) appended after the cleanup, so that neither removes nor simplifies it;
    the check measures against the whole mesh. ``ground`` in the result: what the plane is, or None; its
    ``texture`` (``groundtex``, written beside the mesh) when the frames could paint it."""
    import open3d as o3d

    started = time.monotonic()
    video = video or capture / "rgb.mp4"
    width, height, count = dataset._video_size(video)
    odo = dataset.read_odometry(capture, width, height)
    n = min(count, len(odo.frame))
    depth_of = {int(p.stem): p for p in (capture / "depth").glob("*.png")}
    dw, dh = dataset.depth_size(depth_of, width, height)
    source = dataset.read_source(capture)
    reach_m = max_depth_m if source.reach_m is None else source.reach_m
    weight = LIDAR_WEIGHT if source.reach_m is None else MODEL_WEIGHT
    lidar = "LiDAR " if source.reach_m is None else ""  # what the log calls a scanner's depth
    voxel = voxel_m if source.reach_m is None else _voxel(voxel_m, reach_m)
    usable = [
        i
        for i in range(n)
        if int(odo.frame[i]) in depth_of and np.isfinite(odo.c2w[i, 0, 0]) and odo.t[i] >= source.settle_s
    ]
    fused, held = _split(odo.t, usable)
    say(f"Fusing {len(fused)} depth maps into a mesh ({voxel * 100:.0f} cm voxels)")
    colours, decoded = dataset.frames_at(video, fused, (dw, dh))
    fused, colours = fused[decoded], colours[decoded]
    depths = dataset.read_maps([depth_of[int(odo.frame[i])] for i in fused], "gray16le", "<u2")
    conf_dir = capture / "confidence"
    conf_paths = [conf_dir / f"{int(odo.frame[i]):06d}.png" for i in fused]
    confs = dataset.read_maps(conf_paths, "gray", "u1") if all(p.is_file() for p in conf_paths) else None
    moving = dataset.read_movers(capture, [int(odo.frame[i]) for i in fused], depths.shape[1:])
    if moving is not None:
        depths = np.where(moving, 0, depths).astype(
            depths.dtype
        )  # no depth: not fused, and no frame vouches for ground there
    s = dw / width

    # Open3D's tensor TSDF (VoxelBlockGrid): its legacy ScalableTSDFVolume fused nothing at all
    # in the 0.20 Linux wheel, even from one frame with an identity pose (2026-10-25).
    cpu = o3d.core.Device("CPU:0")
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=voxel,
        block_resolution=8,
        block_count=60_000,
        device=cpu,
    )
    for k, i in enumerate(fused):
        fx, fy, cx, cy = odo.K[i]
        K = o3d.core.Tensor(
            [[fx * s, 0, (cx + 0.5) * s - 0.5], [0, fy * s, (cy + 0.5) * s - 0.5], [0, 0, 1]], o3d.core.float64
        )
        extrinsic = o3d.core.Tensor(np.linalg.inv(odo.c2w[i] @ GL_TO_CV), o3d.core.float64)
        depth_np = depths[k].copy()
        if confs is not None:
            depth_np[confs[k] < min_confidence] = 0
        if np.count_nonzero((depth_np > 200) & (depth_np < reach_m * 1000)) < 200:
            continue  # nothing near enough to fuse (the sky, the reach passed)
        depth = o3d.t.geometry.Image(np.ascontiguousarray(depth_np)).to(cpu)
        colour = o3d.t.geometry.Image(np.ascontiguousarray(colours[k])).to(cpu)
        blocks = grid.compute_unique_block_coordinates(depth, K, extrinsic, 1000.0, reach_m, trunc_voxel_multiplier=4.0)
        grid.integrate(blocks, depth, colour, K, extrinsic, 1000.0, reach_m, trunc_voxel_multiplier=4.0)
    mesh = grid.extract_triangle_mesh(weight_threshold=weight).to_legacy()
    raw = len(mesh.triangles)
    # Small islands are noise (a leaf, a hand, a passer-by fused once).
    clusters, sizes, _ = mesh.cluster_connected_triangles()
    clusters, sizes = np.asarray(clusters), np.asarray(sizes)
    mesh.remove_triangles_by_mask(sizes[clusters] < min_component)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(max_triangles)
    added = None
    if source.reach_m is not None:
        views = ground.Views(odo.c2w[fused], odo.K[fused], depths, colours, s)
        added = _add_ground(mesh, views, voxel, reach_m, source.depth_bound, say)
        if added:  # its texture, from the frames' own pixels (``groundtex``), beside the mesh
            texture = groundtex.make(views, added["height"], target.parent, reach_m=reach_m,
                                     depth_bound=source.depth_bound, movers=moving, say=say)  # fmt: skip
            if texture:
                added["texture"] = texture
        else:
            groundtex.clear(target.parent)  # none that this mesh's entry does not list
    mesh.compute_vertex_normals()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(target), mesh, write_ascii=False, compressed=False):
        raise RuntimeError(f"could not write {target}")
    check = _check(mesh, capture, odo, held, depth_of, reach_m, min_confidence, s)
    vertices = np.asarray(mesh.vertices)
    lo, hi = (
        (np.percentile(vertices, 2, axis=0), np.percentile(vertices, 98, axis=0)) if len(vertices) else (None, None)
    )
    say(f"Mesh: {len(mesh.triangles):,} triangles (from {raw:,}); held-out {lidar}points lie a median "
        f"{check['median_m'] * 100:.1f} cm from it" if check.get("median_m") is not None else "Mesh written")  # fmt: skip
    return {
        "triangles": len(mesh.triangles),
        "vertices": len(vertices),
        "raw_triangles": raw,
        "fused_frames": len(fused),
        "voxel_m": round(voxel, 4),
        "bytes": target.stat().st_size,
        "bounds": None
        if lo is None
        else {"min": [round(float(v), 3) for v in lo], "max": [round(float(v), 3) for v in hi]},
        "check": check,
        "ground": added,
        "seconds": round(time.monotonic() - started, 1),
    }


def _add_ground(
    mesh: o3d.geometry.TriangleMesh,
    views: ground.Views,
    voxel: float,
    reach_m: float,
    depth_bound: float,
    say: Callable[[str], None],
) -> dict | None:
    """Append the ground plane (``ground.sheet``) to ``mesh`` and say so; ``{"height", "cells",
    "area_m2"}`` for what was added, None when the mesh has no level ground to stand a plane on or the
    frames saw none that it lacks."""
    import open3d as o3d

    vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    height = ground.level(vertices, triangles, views.c2w[:, 1, 3], voxel)
    if height is None:
        say("Ground: no level ground in the mesh to stand a plane on")
        return None
    corners, quads, shade = ground.sheet(
        vertices, triangles, height, views, voxel=voxel, reach_m=reach_m, depth_bound=depth_bound
    )
    if not len(quads):
        say(f"Ground: the mesh has all the level ground the frames saw (at {height:.2f} m)")
        return None
    plane = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners.astype(np.float64)),
                                      o3d.utility.Vector3iVector(quads))  # fmt: skip
    plane.vertex_colors = o3d.utility.Vector3dVector(shade / 255.0)
    mesh += plane
    cells = len(quads) // 2  # two triangles each
    area = cells * ground.cell_m(voxel) ** 2
    say(f"Ground: {area:.0f} m2 of level ground the frames saw but the fusion could not confirm, "
        f"added as a plane at {height:.2f} m")  # fmt: skip
    return {"height": round(height, 3), "cells": cells, "area_m2": round(area, 1)}


def _check(
    mesh: o3d.geometry.TriangleMesh,
    capture: Path,
    odo: dataset.Odometry,
    held: np.ndarray,
    depth_of: dict,
    reach_m: float,
    min_confidence: int,
    s: float,
) -> dict:
    """Distance from the points of depth maps that were not fused to the mesh. They are read at
    their own size (``dataset.read_maps``); ``s`` is their width over the video's."""
    import open3d as o3d

    if not len(held) or not len(mesh.triangles):
        return {"points": 0, "median_m": None, "p90_m": None}
    depths = dataset.read_maps([depth_of[int(odo.frame[i])] for i in held], "gray16le", "<u2")
    conf_paths = [capture / "confidence" / f"{int(odo.frame[i]):06d}.png" for i in held]
    confs = dataset.read_maps(conf_paths, "gray", "u1") if all(p.is_file() for p in conf_paths) else None
    moving = dataset.read_movers(
        capture, [int(odo.frame[i]) for i in held], depths.shape[1:]
    )  # not the mesh's to match
    rng = np.random.default_rng(0)
    points = []
    for k, i in enumerate(held):
        d = depths[k].astype(np.float32) / 1000.0
        mask = (d > 0.2) & (d < reach_m)
        if confs is not None:
            mask &= confs[k] >= max(min_confidence, 2)
        if moving is not None:
            mask &= ~moving[k]
        pts = dataset.back_project(d, odo.K[i], odo.c2w[i], mask, s)
        if len(pts):
            points.append(pts[rng.choice(len(pts), min(400, len(pts)), replace=False)])
    if not points:
        return {"points": 0, "median_m": None, "p90_m": None}
    xyz = np.concatenate(points).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    distance = scene.compute_distance(o3d.core.Tensor(xyz)).numpy()
    return {"points": int(len(xyz)), "frames": int(len(held)), "median_m": round(float(np.median(distance)), 4),
            "p90_m": round(float(np.quantile(distance, 0.9)), 4)}  # fmt: skip
