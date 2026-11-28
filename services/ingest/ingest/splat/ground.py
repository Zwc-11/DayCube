"""The ground under a depth model's scan, as a plane where the fusion left holes.

A depth model sees the ground at grazing angles from few keyframes, and their depths do not confirm
each other, so the fusion drops much of it (``mesh.build`` keeps a surface only where maps agree).
From the camera's own place that hardly shows; from behind or above the phone it is the largest hole
in the picture. The frames did see the ground, though, and their depth maps put it where a level
plane would be. ``level`` finds that plane in the mesh and ``sheet`` lays it down where a frame
vouches for it and the mesh lacks ground in it.

Measured on a simulated walk with true views from behind and above (38 each; ``eval/videoscan/town.py``
renders it and ``eval/videoscan/behind.py`` scores it), the plane takes the drawn share of the
picture from 44.3% to 59.7% behind and 36.4% to 59.6% above, with PSNR on the drawn pixels 16.83 to
17.38 dB and 18.15 to 18.67 dB; the plane's own pixels are
97.5% and 98.5% truly ground, at 20.09 and 19.84 dB. On two real video scans, with held-out frames at
their recorded poses, nothing got worse (the same PSNR, 1 to 2% more drawn).

The plane is a prior, not a measurement: nothing in it is known beyond that a frame's depth put the
ground there. A scanner's mesh is not given one, its ground being measured.

The scene is in metres with +Y up (a depth model's scans are made upright, a scanner's are gravity
aligned), as ``dataset`` has it, and cameras are OpenGL's (``dataset.Odometry``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import dataset

if TYPE_CHECKING:
    import open3d as o3d

# How steeply a frame must look at the ground to vouch for it: the sine of the angle between its ray and the
# plane. Swept on the simulated walk of the module's docstring (behind view), as the extra picture drawn and the
# share of the plane's pixels that were truly ground: 0 gave +26.9 points and 78.8%; 0.05, +24.3 and 83.3%; 0.1,
# +15.5 and 97.5%; 0.15, +8.6 and 98.3%. 0.1 is the first where nearly all of the plane is the ground.
GROUND_GRAZE = 0.1
# A cell is this many voxels wide. The sheet is flat, so the size only sets how finely its edge follows what
# the frames saw and how many triangles it costs (16 cm cells at 4 cm voxels: 140k cells over a 60 m square).
GROUND_CELL_VOXELS = 4
# A triangle is level ground when its normal is within this many degrees of up: the simulation's test, a
# normal's Y over its length above 0.95 (cos 18.2 degrees).
FLAT_DEG = 18.0
# A frame vouches for no cell within this share of its picture's edge, where its pose and lens are least trusted
# (the viewer fades a picture out over its outer tenth): the simulation's 2%.
EDGE = 0.02
# A mesh surface this many voxels nearer a frame than a cell hides the cell from it. The simulation's 8 cm
# tolerance between two frames' views of one surface, in voxels (its 4 cm) so it follows the voxel size.
HIDDEN_VOXELS = 2
# The mesh has ground at a point of a cell when a ray straight down from PROBE_ABOVE_VOXELS over the plane meets it
# within PROBE_REACH_VOXELS: the plane's height 3 voxels either way. Chosen, not swept: the level is good to a voxel
# (its bins) and the fused floor lies about that near it (1.2 cm under it on the synthetic test's floor). The
# simulation drew its plane over mesh points 6 voxels (24 cm at 4 cm) or more below it, seen through a hole.
PROBE_ABOVE_VOXELS = 3
PROBE_REACH_VOXELS = 6
# A cell is probed at its middle and at four points this many voxels in from its corners. Its corners are on the
# voxel grid, where the mesh's vertices are, and a ray through a vertex exactly can pass between its triangles: on
# the synthetic test's band, 22 of 5,466 cells that the fusion covered whole were kept for it with the corners
# themselves, 3 at 0.1 and none at 0.25 (tried, not swept finer).
PROBE_INSET_VOXELS = 0.25


@dataclass(frozen=True)
class Views:
    """The frames a mesh was fused from, as ``mesh.build`` holds them."""

    c2w: np.ndarray  # (n, 4, 4) camera to world
    K: np.ndarray  # (n, 4) fx, fy, cx, cy at the video's resolution
    depth: np.ndarray  # (n, h, w) uint16 millimetres as the model gave them: confidence is not applied
    colour: np.ndarray  # (n, h, w, 3) uint8 RGB at the depth maps' size
    scale: float  # the depth maps' width over the video's (``dataset.project``'s ``s``)


def cell_m(voxel: float) -> float:
    """The side of a sheet's cells, metres, for a mesh of ``voxel`` metre voxels."""
    return GROUND_CELL_VOXELS * voxel


def level(vertices: np.ndarray, triangles: np.ndarray, cameras_y: np.ndarray, voxel: float) -> float | None:
    """The ground's height: the one that most of the mesh's upward-facing area lies at, below every camera.

    Triangles whose normal is within ``FLAT_DEG`` of +Y and whose middle is under the lowest of
    ``cameras_y`` count by their area, in bins one ``voxel`` high. The winner is the bin with the most
    area over itself and its two neighbours (a floor's noise spreads over two or three bins), the one
    with the most of its own among equals; its height is returned. A table top is above the camera that
    held the phone over it, and a ceiling faces down. None when no such area exists."""
    a, b, c = (vertices[triangles[:, k]].astype(np.float64) for k in range(3))
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1)  # twice a triangle's area
    y = (a[:, 1] + b[:, 1] + c[:, 1]) / 3
    flat = (twice > 0) & (normal[:, 1] >= np.cos(np.radians(FLAT_DEG)) * twice) & (y < np.min(cameras_y))
    if not flat.any():
        return None
    bins = np.round(y[flat] / voxel).astype(np.int64)
    low = bins.min()
    own = np.bincount(bins - low, weights=twice[flat])
    near = np.convolve(np.pad(own, 1), np.ones(3), "valid")  # each bin with its neighbours; the same length as ``own``
    return float((np.lexsort((own, near))[-1] + low) * voxel)  # most area near, then in the bin itself


def sheet(
    vertices: np.ndarray,
    triangles: np.ndarray,
    height: float,
    views: Views,
    *,
    voxel: float,
    reach_m: float,
    depth_bound: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square cells on the plane ``y = height`` where some frame vouches for the ground and the mesh
    (``vertices``, ``triangles``) lacks it somewhere in the cell, as vertices (float32), triangles
    (int32, normals up) and vertex colours (uint8). Empty when no cell is kept.

    The cells lie on a grid of ``cell_m(voxel)`` from the origin, over the box that the cameras reach
    (``reach_m`` beyond their positions). A frame vouches for a cell when:

    1. the cell's middle is in the frame's picture, in front of it and within ``reach_m``;
    2. the frame looks at it steeply enough, ``GROUND_GRAZE``;
    3. the frame's own depth there is not zero and agrees with the plane's distance along the frame's
       forward to within ``depth_bound`` (the source's, ``dataset.Source``). Confidence is not asked
       for: ground nobody confirmed is what the plane is for. A box standing on the ground puts its own,
       nearer depth where the plane would be, so its footprint is not paved over (but for the strip
       behind its near face that lies within the bound of the distance, which is not told from ground);
    4. nothing of the mesh stands between the camera and the cell (``HIDDEN_VOXELS``).

    A cell is kept when some frame vouches and the mesh lacks ground at its middle or near any of its four
    corners (``PROBE_ABOVE_VOXELS``, ``PROBE_REACH_VOXELS``, ``PROBE_INSET_VOXELS``): where the mesh's
    floor covers the whole cell it gets no second layer. A cell the floor covers only in part is kept, so that no sliver of ground is
    left open along the floor's edge; its two layers lie within a few centimetres of each other and carry
    the same pictures. Each corner is coloured by the mean of the cells that share it, each cell by the
    vouching frame that looks at it most steeply, where it saw its middle."""
    import open3d as o3d

    cell = cell_m(voxel)
    eyes = views.c2w[:, :3, 3]
    # The box that the cameras reach, in cells from the origin: its corner's index (x, z) and its size.
    first = np.floor((eyes[:, [0, 2]].min(0) - reach_m) / cell).astype(np.int64)
    cols, rows = np.ceil((eyes[:, [0, 2]].max(0) + reach_m) / cell).astype(np.int64) - first
    steepest = np.full((rows, cols), -1.0, np.float32)  # the sine of the steepest vouching look at each cell
    seen = np.zeros((rows, cols, 3), np.uint8)  # what that frame saw at its middle
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(triangles, np.uint32)))  # fmt: skip

    for k, eye in enumerate(eyes):
        # Only the cells within reach of this camera are looked at: the rest of the box is for other frames.
        x0, z0 = np.clip(np.floor((eye[[0, 2]] - reach_m) / cell).astype(np.int64) - first, 0, [cols, rows])
        x1, z1 = np.clip(np.ceil((eye[[0, 2]] + reach_m) / cell).astype(np.int64) - first, 0, [cols, rows])
        if x1 <= x0 or z1 <= z0:
            continue
        gx, gz = np.meshgrid(np.arange(x0, x1), np.arange(z0, z1))
        middles = _middles(gx.ravel(), gz.ravel(), first, cell, height)
        which, sine, rgb = _vouch(scene, views, k, middles, voxel, reach_m, depth_bound)
        r, c = np.divmod(which, x1 - x0)
        r, c = r + z0, c + x0
        better = sine > steepest[r, c]
        steepest[r[better], c[better]] = sine[better]
        seen[r[better], c[better]] = rgb[better]

    r, c = np.nonzero(steepest >= GROUND_GRAZE)
    bare = _bare(scene, _middles(c, r, first, cell, height), voxel)
    r, c = r[bare], c[bare]
    return _quads(r, c, seen[r, c], first, cols, cell, height)


def _middles(c: np.ndarray, r: np.ndarray, first: np.ndarray, cell: float, height: float) -> np.ndarray:
    """The middles (n, 3) of the cells at columns ``c`` and rows ``r`` of the grid whose first cell is
    ``first`` (x, z) cells from the origin."""
    return np.stack([(c + first[0] + 0.5) * cell, np.full(len(c), height), (r + first[1] + 0.5) * cell], -1)


def _vouch(
    scene: o3d.t.geometry.RaycastingScene,
    views: Views,
    k: int,
    middles: np.ndarray,
    voxel: float,
    reach_m: float,
    depth_bound: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of the cells' ``middles`` frame ``k`` vouches for (rules 1 to 4 of ``sheet``): their indices,
    the sine of the angle at which the frame looks at each, and the frame's colour there."""
    c2w, depth = views.c2w[k], views.depth[k]
    eye = c2w[:3, 3]
    ray = middles - eye
    away = np.linalg.norm(ray, axis=1)
    sine = -ray[:, 1] / away
    along = ray @ -c2w[:3, 2]  # OpenGL cameras look along their -z
    u, v, inside = dataset.project(middles, views.K[k], c2w, views.scale, depth.shape)
    rows, cols = depth.shape
    picture = (np.abs((u + 0.5) / cols - 0.5) <= 0.5 - EDGE) & (np.abs((v + 0.5) / rows - 0.5) <= 0.5 - EDGE)
    which = np.flatnonzero(inside & picture & (along < reach_m) & (sine >= GROUND_GRAZE))
    col, row = np.round(u[which]).astype(np.int64), np.round(v[which]).astype(np.int64)
    own = depth[row, col] / 1000.0  # the frame's own depth, metres
    agree = (own > 0) & (np.abs(own - along[which]) < depth_bound * along[which])
    which, col, row = which[agree], col[agree], row[agree]
    clear = _cast(scene, np.broadcast_to(eye, (len(which), 3)), ray[which] / away[which, None]) >= (
        away[which] - HIDDEN_VOXELS * voxel
    )
    which, col, row = which[clear], col[clear], row[clear]
    return which, sine[which], views.colour[k][row, col]


def _bare(scene: o3d.t.geometry.RaycastingScene, middles: np.ndarray, voxel: float) -> np.ndarray:
    """Whether the mesh lacks ground somewhere in each cell, given the cells' ``middles``: at the middle or
    near any of the four corners (``PROBE_INSET_VOXELS`` in from them), a ray straight down from
    ``PROBE_ABOVE_VOXELS`` over the plane meets nothing within ``PROBE_REACH_VOXELS``."""
    corner = cell_m(voxel) / 2 - PROBE_INSET_VOXELS * voxel  # from the middle, along x and z
    probes = np.array([[0, 0], [-corner, -corner], [corner, -corner], [-corner, corner], [corner, corner]])  # (x, z)
    start = np.repeat(middles[None], len(probes), 0)
    start[..., [0, 2]] += probes[:, None]
    start[..., 1] += PROBE_ABOVE_VOXELS * voxel
    start = start.reshape(-1, 3)
    free = _cast(scene, start, np.broadcast_to([0.0, -1.0, 0.0], start.shape)) > PROBE_REACH_VOXELS * voxel
    return free.reshape(len(probes), -1).any(0)


def _cast(scene: o3d.t.geometry.RaycastingScene, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Where each ray (a unit ``directions`` from ``origins``) first meets the mesh, as the distance along
    it; infinity where it meets nothing."""
    import open3d as o3d

    if not len(origins):
        return np.empty(0, np.float32)  # Open3D refuses an empty batch
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()


def _quads(
    r: np.ndarray, c: np.ndarray, rgb: np.ndarray, first: np.ndarray, cols: int, cell: float, height: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two triangles for each cell (row ``r``, column ``c`` of the grid that starts at ``first``, ``cols``
    wide), sharing corner vertices, wound so that their normals point up (+Y). A corner takes the mean of
    the colours ``rgb`` of the cells that share it."""
    lattice = cols + 1  # corners across: one more than cells
    a = r * lattice + c  # a cell's corners, numbered along x then z: near, right (+x), far (+z), far right
    b, d, e = a + 1, a + lattice, a + lattice + 1
    used, inverse = np.unique(np.concatenate([a, b, d, e]), return_inverse=True)
    a, b, d, e = np.split(inverse.astype(np.int32), 4)
    triangles = np.concatenate([np.stack([a, d, b], 1), np.stack([b, d, e], 1)])
    x, z = used % lattice + first[0], used // lattice + first[1]
    vertices = np.stack([x * cell, np.full(len(used), height), z * cell], 1).astype(np.float32)
    total = np.stack([np.bincount(inverse, np.tile(rgb[:, k].astype(np.float64), 4), len(used)) for k in range(3)], 1)
    count = np.bincount(inverse, minlength=len(used))
    return vertices, triangles, np.clip(np.round(total / count[:, None]), 0, 255).astype(np.uint8)
