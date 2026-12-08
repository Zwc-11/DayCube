"""The ground plane of a depth model's mesh (``ingest.splat.ground``): the height it stands at (``level``),
the cells that a frame vouches for where the fusion left a hole (``sheet``), and what ``mesh.build`` and
``mesh_moment`` make of it. Synthetic captures only: a textured ground and a wall, as ``test_splat`` ray-casts
them, walked 18 keyframes along -z with the camera 1.4 m over the ground."""

from __future__ import annotations

import base64
import json
import shutil
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ingest.phone.importer import import_phone
from ingest.splat import dataset, ground, mesh
from ingest.splat.run import mesh_moment
from ingest.vault import Vault, read_json
from test_splat import (
    GROUND_Y,
    MODEL_FRAMES,
    MODEL_REACH_M,
    WALL_X,
    F,
    _cast,
    _pose,
    _texture,
    make_capture,
    make_model_capture,
)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

VOXEL = 0.04  # a model capture reaching under 18 m is fused at the scanner's voxel
CELL = ground.cell_m(VOXEL)
BOUND = dataset.MODEL_DEPTH_BOUND
EYES = np.array([0.0, 0.5])  # heights of the cameras of the ``level`` tests: their lowest is 0
MAPS, VIDEO = (320, 180), (640, 360)  # a model capture's depth maps and video
BOX = ((-1.4, GROUND_Y, -15.2), (-0.2, -0.4, -13.0))  # 1.2 m wide, 2.2 m deep (z -13 is its near face), 1 m high


def band(points: np.ndarray) -> np.ndarray:
    """The pixels of a depth map whose points are ground 12 to 16 m along the walk: the wall's are not."""
    return (points[..., 2] < -12.0) & (points[..., 2] > -16.0) & (np.abs(points[..., 1] - GROUND_Y) < 1e-3)


def whole_band(points: np.ndarray) -> np.ndarray:
    """The pixels that see anything but the wall 12 to 16 m along the walk: the ground and a box on it."""
    return (points[..., 2] < -12.0) & (points[..., 2] > -16.0) & (points[..., 0] < WALL_X - 0.1)


def snap(metres: float) -> float:
    """The nearest multiple of a cell: the plane's cells lie on a grid of their size from the origin, so a
    region on these lines holds a whole number of them."""
    return round(metres / CELL) * CELL


HOLE = ((snap(-1.9), snap(1.4)), (snap(-15.5), snap(-12.5)))  # (x, z) inside the band 12 to 16 m along the walk


def read_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and triangles (m, 3) of the ``.glb`` that Open3D writes, whose buffer is a data URI in the
    JSON chunk (Open3D's own reader, ASSIMP, refuses it)."""
    raw = path.read_bytes()
    doc = json.loads(raw[20 : 20 + struct.unpack("<I", raw[12:16])[0]])
    binary = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])

    def accessor(index: int, dtype: str, width: int) -> np.ndarray:
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        return np.frombuffer(binary, dtype, a["count"] * width, view.get("byteOffset", 0) + a.get("byteOffset", 0))

    return accessor(1, "<f4", 3).reshape(-1, 3), accessor(0, "<u4", 1).reshape(-1, 3)


def parts(made: dict, glb: Path) -> tuple[np.ndarray, np.ndarray]:
    """The corners (n, 3, 3) of the triangles the fusion made and of the plane's, which ``mesh.build`` appends
    last: ``2 * ground.cells`` of them. Every triangle of the file is one of the two."""
    vertices, triangles = read_glb(glb)
    corners = vertices[triangles].astype(np.float64)
    assert len(corners) == made["triangles"] and len(vertices) == made["vertices"]  # the entry counts the whole mesh
    plane = 2 * made["ground"]["cells"] if made["ground"] else 0
    return corners[: len(corners) - plane], corners[len(corners) - plane :]


def area(corners: np.ndarray) -> float:
    """The area of triangles (n, 3, 3), square metres."""
    return float(
        np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
    )


def within(corners: np.ndarray, x: tuple[float, float], z: tuple[float, float]) -> np.ndarray:
    """Which triangles' middles lie over the box ``x`` by ``z``."""
    c = corners.mean(1)
    return (c[:, 0] >= x[0]) & (c[:, 0] < x[1]) & (c[:, 2] >= z[0]) & (c[:, 2] < z[1])


def size(x: tuple[float, float], z: tuple[float, float]) -> float:
    return (x[1] - x[0]) * (z[1] - z[0])


def floor_only(corners: np.ndarray) -> np.ndarray:
    """The triangles at the ground's height (not the wall, not a box's top)."""
    return corners[np.abs(corners.mean(1)[:, 1] - GROUND_Y) < 0.06]


def over_floor(fused: np.ndarray, xz: np.ndarray) -> np.ndarray:
    """Which of the points ``xz`` (n, 2) have the fusion's floor under them, found by a ray straight down."""
    import open3d as o3d

    floor = floor_only(fused).reshape(-1, 3).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(floor), o3d.core.Tensor(np.arange(len(floor), dtype=np.uint32).reshape(-1, 3)))
    rays = np.zeros((len(xz), 6), np.float32)
    rays[:, [0, 2]], rays[:, 4] = xz, -1.0
    return np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())


def spread(x: tuple[float, float], z: tuple[float, float]) -> np.ndarray:
    """Points (n, 2) 4 cm apart over ``x`` by ``z``, off the lines the mesh's vertices and the plane's cells are on."""
    return np.stack(
        np.meshgrid(np.arange(x[0], x[1], 0.04) + 0.0137, np.arange(z[0], z[1], 0.04) + 0.0137), -1
    ).reshape(-1, 2)


def cell_index(xz: np.ndarray) -> np.ndarray:
    """The (column, row) of the plane's cell that holds each point ``xz`` (n, 2)."""
    return np.floor(xz / CELL).astype(np.int64)


def doubled(fused: np.ndarray, plane: np.ndarray) -> int:
    """How many of the plane's cells lie whole over the fusion's floor: every point of them (``spread``) has it."""
    cells = np.unique(cell_index(plane.mean(1)[:, [0, 2]]), axis=0)
    points = ((cells * CELL)[:, None, :] + spread((0, CELL), (0, CELL))[None]).reshape(-1, 2)
    return int(over_floor(fused, points).reshape(len(cells), -1).all(1).sum())


def drawn(fused: np.ndarray, plane: np.ndarray, xz: np.ndarray) -> np.ndarray:
    """Which of the points ``xz`` have the fusion's floor under them or one of the plane's cells."""
    cells = {tuple(c) for c in cell_index(plane.mean(1)[:, [0, 2]])}
    return over_floor(fused, xz) | np.array([tuple(c) in cells for c in cell_index(xz)])


# --- the ground's height (``level``), on meshes made by hand ---------------------------------------------


def surface(
    x: tuple[float, float],
    z: tuple[float, float],
    y: float | Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    up: bool = True,
    noise: float = 0.0,
    step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """A grid of triangles over ``x`` by ``z`` at height ``y`` (a number, or a function of x and z), wound so
    that their normals point up, or down; each vertex's height is off by ``noise`` (a standard deviation)."""
    xs, zs = np.arange(x[0], x[1] + step / 2, step), np.arange(z[0], z[1] + step / 2, step)
    gx, gz = np.meshgrid(xs, zs)
    gy = y(gx, gz) if callable(y) else np.full(gx.shape, float(y))
    gy = gy + np.random.default_rng(0).normal(0.0, noise, gx.shape) if noise else gy
    n = len(xs)
    a = (np.arange(len(zs) - 1)[:, None] * n + np.arange(n - 1)).reshape(-1)  # each cell's near left corner
    triangles = np.concatenate([np.stack([a, a + n, a + 1], 1), np.stack([a + 1, a + n, a + n + 1], 1)])
    return np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32), (triangles if up else triangles[:, ::-1])


def joined(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Meshes as one, ``(vertices, triangles)``."""
    offsets = np.cumsum([0, *(len(v) for v, _ in meshes[:-1])])
    return np.concatenate([v for v, _ in meshes]), np.concatenate(
        [t + o for (_, t), o in zip(meshes, offsets, strict=True)]
    )


def test_the_level_is_the_height_most_upward_area_lies_at_and_a_table_above_the_cameras_is_ignored() -> None:
    floor = surface((-5, 5), (-20, 0), GROUND_Y, noise=0.01)  # 200 m2, a centimetre of noise
    mezzanine = surface((-20, 20), (-40, 20), 0.32)  # 2,400 m2 over the lowest camera: more area than the floor
    vertices, triangles = joined(floor, mezzanine)
    assert ground.level(vertices, triangles, EYES, VOXEL) == pytest.approx(GROUND_Y, abs=VOXEL / 2)
    assert ground.level(*floor, EYES, VOXEL) == pytest.approx(GROUND_Y, abs=VOXEL / 2)
    # Below every camera it is a floor like any other: the same mesh seen from over the mezzanine.
    assert ground.level(vertices, triangles, np.array([0.6, 0.8]), VOXEL) == pytest.approx(0.32)

    # A slope within 18 degrees is level ground (the floor's noise tilts its triangles a few); steeper is not.
    def slope(degrees: float) -> tuple[np.ndarray, np.ndarray]:
        return surface((-20, 0), (-20, 0), lambda x, z: GROUND_Y + np.tan(np.radians(degrees)) * (x + 20))

    assert ground.level(*slope(10), EYES, VOXEL) is not None
    assert ground.level(*slope(30), EYES, VOXEL) is None


def test_there_is_no_level_without_upward_area_below_the_cameras() -> None:
    ceiling = surface((-5, 5), (-20, 0), GROUND_Y, up=False)  # faces down
    table = surface((-5, 5), (-20, 0), 0.32)  # faces up, above the lowest camera
    wall = surface((-5, 5), (-20, 0), lambda x, z: GROUND_Y + 10 * x)  # an 84 degree slope
    for vertices, triangles in (ceiling, table, wall, joined(ceiling, table, wall)):
        assert ground.level(vertices, triangles, EYES, VOXEL) is None


# --- the cells of a plane ---------------------------------------------------------------------------------


def walk_views(frames: Sequence[int], *, limit_m: float = 9.0, **scene: Any) -> ground.Views:
    """The frames' depth maps and colours of the test scene, ray-cast as ``make_capture`` does, with no video:
    ``frames`` of the walk, the model's keyframes, a second apart."""
    poses = [_pose(k, fps=1.0) for k in frames]
    cast = [_cast(p, R, *MAPS, VIDEO, limit_m, **scene) for p, R in poses]
    c2w = np.tile(np.eye(4), (len(poses), 1, 1))
    for k, (position, R) in enumerate(poses):
        c2w[k, :3, :3] = R @ np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes to OpenGL's, as ``read_odometry``
        c2w[k, :3, 3] = position
    K = np.tile([F, F, VIDEO[0] / 2, VIDEO[1] / 2], (len(poses), 1))
    return ground.Views(c2w, K, np.stack([np.round(z * 1000).astype("<u2") for z, _ in cast]),
                        np.stack([_texture(z, points) for z, points in cast]), MAPS[0] / VIDEO[0])  # fmt: skip


def test_a_floor_the_mesh_has_gets_no_second_layer() -> None:
    pytest.importorskip("open3d")
    views = walk_views(range(MODEL_FRAMES))
    kwargs = {"voxel": VOXEL, "reach_m": MODEL_REACH_M, "depth_bound": BOUND}
    floor = surface((-40, 40), (-40, 10), GROUND_Y, step=1.0)  # all the ground the frames saw
    assert len(ground.sheet(*floor, GROUND_Y, views, **kwargs)[1]) == 0
    # A floor 2 voxels under the plane is the ground there too: the mesh counts 3 voxels either way.
    low = surface((-40, 40), (-40, 10), GROUND_Y - 2 * VOXEL, step=1.0)
    assert len(ground.sheet(*low, GROUND_Y, views, **kwargs)[1]) == 0
    # The same frames over a mesh with nothing of the ground in it (a far scrap) are cells where they saw it.
    scrap = surface((100, 101), (100, 101), GROUND_Y)
    vertices, triangles, colours = ground.sheet(*scrap, GROUND_Y, views, **kwargs)
    assert len(triangles) > 10_000 and len(colours) == len(vertices)


def test_ground_behind_a_surface_of_the_mesh_is_not_vouched_for_by_a_frame_before_it() -> None:
    """A stale blob of the mesh (here a panel across the walk that the frames' depth never saw) stands between
    the frames before it and the ground behind it, whose depth they give as ground all the same."""
    pytest.importorskip("open3d")
    views = walk_views(range(MODEL_FRAMES))
    kwargs = {"voxel": VOXEL, "reach_m": MODEL_REACH_M, "depth_bound": BOUND}
    floor = joined(surface((-40, 40), (-40, -18), GROUND_Y, step=1.0), surface((-40, 40), (-6, 10), GROUND_Y, step=1.0))
    panel_vertices, panel_triangles = surface((-3, 3), (-1.5, 0.5), -12.0)  # x by y, z -12 in place of the height
    panel = (panel_vertices[:, [0, 2, 1]], panel_triangles)

    def cells(*mesh_parts: tuple[np.ndarray, np.ndarray], z: tuple[float, float]) -> int:
        vertices, triangles, _ = ground.sheet(*joined(*mesh_parts), GROUND_Y, views, **kwargs)
        return int(within(vertices[triangles], (-1.5, 1.5), z).sum() // 2)

    behind, before = (-15.5, -12.5), (-11.5, -8.0)  # the ground 0.5 m or more behind the panel, and before it
    assert cells(floor, z=behind) > 100 and cells(floor, z=before) > 100  # open, the hole's ground is cells ...
    assert cells(floor, panel, z=behind) == 0 and cells(floor, panel, z=before) > 100  # ... but not behind it


def test_ground_seen_only_from_far_away_is_not_added(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("open3d")
    views = walk_views([0], limit_m=30.0)  # one camera 1.4 m up, depth to 30 m: the far ground is seen at under 0.1
    scrap = surface((100, 101), (100, 101), GROUND_Y)  # a mesh with nothing of the ground in it

    def reach(grazing: float) -> tuple[float, int]:
        """How far from the camera the plane's triangles reach, and how many cells there are."""
        monkeypatch.setattr(ground, "GROUND_GRAZE", grazing)
        vertices, triangles, _ = ground.sheet(*scrap, GROUND_Y, views, voxel=VOXEL, reach_m=30.0, depth_bound=BOUND)
        middles = vertices[triangles].mean(1)
        return float(np.linalg.norm(middles - views.c2w[0, :3, 3], axis=1).max()), len(triangles) // 2

    graze = ground.GROUND_GRAZE
    steep, cells = reach(graze)
    shallow, more = reach(0.0)
    assert cells > 0 and steep <= -GROUND_Y / graze + CELL  # 1.4 m up: a sine of 0.1 is 14 m away
    assert shallow > 20 and more > 2 * cells  # with no limit the cells go on to the depth's reach


def as_open3d(vertices: np.ndarray, triangles: np.ndarray) -> Any:
    import open3d as o3d

    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                                     o3d.utility.Vector3iVector(triangles.astype(np.int32)))  # fmt: skip


def test_a_mesh_with_no_level_ground_is_given_no_plane_and_says_so() -> None:
    pytest.importorskip("open3d")
    views = walk_views(range(MODEL_FRAMES))
    lines: list[str] = []
    ceiling = as_open3d(*surface((-5, 5), (-20, 0), GROUND_Y, up=False))
    assert mesh._add_ground(ceiling, views, VOXEL, MODEL_REACH_M, BOUND, lines.append) is None
    assert lines == ["Ground: no level ground in the mesh to stand a plane on"]
    lines.clear()
    floor = as_open3d(*surface((-40, 40), (-40, 10), GROUND_Y, step=1.0))
    assert mesh._add_ground(floor, views, VOXEL, MODEL_REACH_M, BOUND, lines.append) is None
    assert lines == [f"Ground: the mesh has all the level ground the frames saw (at {GROUND_Y:.2f} m)"]


# --- through the mesh -------------------------------------------------------------------------------------


@needs_ffmpeg
def test_ground_the_fusion_could_not_confirm_is_filled_and_the_floor_it_has_is_not_doubled(tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    capture = make_model_capture(tmp_path / "walk", unsure=band)  # the model is unsure of the floor 12 to 16 m along
    made = mesh.build(capture, tmp_path / "scene.glb", say=lambda _: None)
    fused, plane = parts(made, tmp_path / "scene.glb")
    assert made["ground"]["height"] == pytest.approx(GROUND_Y, abs=VOXEL / 2)
    assert np.abs(plane[..., 1] - made["ground"]["height"]).max() < 1e-5  # a plane, wound so that its normals point up
    normals = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
    assert (normals[:, 1] > 0).all() and np.allclose(normals[:, [0, 2]], 0)
    assert not within(floor_only(fused), *HOLE).any()  # the fusion has the hole ...
    assert area(plane[within(plane, *HOLE)]) == pytest.approx(size(*HOLE), rel=0.1)  # ... and the plane fills it
    # The hole is the whole band, 4 m, on cell lines. The fusion's floor ends within a cell of its ends, and a cell
    # it covers only half is kept: the plane is one cell longer at each end, 3.36 m wide x (4 m + 2 x 0.16 m).
    whole = (HOLE[0], (snap(-16.0) - CELL, snap(-12.0) + CELL))
    assert size(*whole) == pytest.approx(3.36 * 4.32)
    assert area(plane[within(plane, *whole)]) == pytest.approx(size(*whole), rel=0.1)
    # Before the band and after it the fusion has most of the floor, with gaps; with the plane, nowhere that the
    # frames saw is left open (4 cm apart, no point is bare), and none of its cells lies whole over the floor.
    for x, z in (((-2.0, 1.4), (-27.0, -17.0)), ((-2.0, 1.4), (-11.5, -6.0)), whole):
        points = spread(x, z)
        assert over_floor(fused, points).mean() < 1 and drawn(fused, plane, points).mean() > 0.995
    assert doubled(fused, plane) == 0


@needs_ffmpeg
@pytest.mark.parametrize("box_is_unsure", [False, True], ids=["box confirmed", "box unconfirmed"])
def test_a_box_standing_in_such_ground_is_not_paved_over(tmp_path: Path, box_is_unsure: bool) -> None:
    """With the box confirmed, it is in the mesh and hides what is under it; unconfirmed it is not, and the
    frames' own depth, which stops at its near face, keeps the plane from its footprint."""
    pytest.importorskip("open3d")
    capture = make_model_capture(tmp_path / "walk", box=BOX, unsure=whole_band if box_is_unsure else band)
    made = mesh.build(capture, tmp_path / "scene.glb", say=lambda _: None)
    _, plane = parts(made, tmp_path / "scene.glb")
    beside = ((snap(0.6), snap(1.4)), HOLE[1])
    assert area(plane[within(plane, *beside)]) == pytest.approx(size(*beside), rel=0.1)  # the open ground is paved
    (x0, _, z0), (x1, _, z1) = BOX
    footprint = plane[within(plane, (x0, x1), (z0, z1))]
    # A frame's depth at the box is its near face's, which passes for the plane's only within the bound of the
    # distance: under the box beyond that (at most BOUND * reach, past the near face) nothing is paved.
    behind = z1 - footprint.mean(1)[:, 2]
    assert behind.max() < BOUND * MODEL_REACH_M + CELL
    assert area(footprint) < 0.5 * size((x0, x1), (z0, z1))


@needs_ffmpeg
def test_ground_the_model_gave_no_depth_for_is_not_invented(tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    capture = make_model_capture(tmp_path / "walk", blind=band)  # no depth at all for the floor 12 to 16 m along
    made = mesh.build(capture, tmp_path / "scene.glb", say=lambda _: None)
    fused, plane = parts(made, tmp_path / "scene.glb")
    assert made["ground"]["cells"] > 0  # the rest of the frames' ground is still there to fill ...
    assert not within(floor_only(fused), *HOLE).any() and not within(plane, *HOLE).any()  # ... but not this


@needs_ffmpeg
def test_the_ground_is_in_the_scene_entry_and_the_log(vault: Vault, tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    import_phone(
        vault, [make_model_capture(tmp_path / "drop" / "walk", unsure=band)], transcribe=False, say=lambda _: None
    )
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    lines: list[str] = []
    entry = mesh_moment(vault, moment.parent.parent.name, moment.name, say=lines.append)
    made = entry["ground"]
    assert set(made) == {"height", "cells", "area_m2", "texture"} and made["cells"] > 0  # the texture: ``groundtex``
    assert made["area_m2"] == pytest.approx(made["cells"] * CELL**2, abs=0.05)
    assert read_json(moment / "scene.json")["mesh"]["ground"] == made
    said = f"Ground: {made['cells'] * CELL**2:.0f} m2 of level ground the frames saw but the fusion could not confirm"
    assert f"{said}, added as a plane at {made['height']:.2f} m" in lines
    assert sum(line.startswith("Ground") for line in lines) == 1
    assert entry["triangles"] == len(read_glb(moment / "mesh" / "scene.glb")[1])  # the whole mesh is counted


@needs_ffmpeg
def test_a_scanners_mesh_is_left_as_fused(vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A scanner's ground is measured: the plane is never looked for, and its entry says none was added."""
    pytest.importorskip("open3d")

    def never(*_: object, **__: object) -> None:
        raise AssertionError("a scanner's mesh gets no ground plane")

    monkeypatch.setattr(ground, "level", never)
    monkeypatch.setattr(ground, "sheet", never)
    import_phone(vault, [make_capture(tmp_path / "drop" / "scan")], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    lines: list[str] = []
    entry = mesh_moment(vault, moment.parent.parent.name, moment.name, say=lines.append)
    assert entry["ground"] is None and read_json(moment / "scene.json")["mesh"]["ground"] is None
    assert not any(line.startswith("Ground") for line in lines)
    vertices, triangles = read_glb(moment / "mesh" / "scene.glb")
    assert entry["triangles"] == len(triangles) > 1000  # as fused: nothing appended
    assert entry["vertices"] == len(vertices)
