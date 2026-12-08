"""The ground drawn from the frames' own pixels (``ingest.splat.groundtex``), scored two ways.

``sim``: a video scan of the simulated walk (``town.py``, scored by ``behind.py``) drawn from the true cameras behind
and above the walker, with the mesh alone (as the viewer draws it: the fusion and ``ground``'s plane, coloured from
the frames) and with the texture laid on the plane as one quad, against what those cameras really saw. The truth
knows which pixels are ground (the true surface is on the simulator's ground, z = 0), so:

- ``covered``: the share of the true ground pixels that are drawn;
- ``psnr``: dB between the drawn ground pixels and the truth's; ``psnr_all``: over every ground pixel, the undrawn
  ones counting as the grey 128 that the view fills them with; ``psnr_both``: over the pixels drawn both ways;
- ``leak``: the share of the texture's visible pixels that are not ground in the truth (it shows through a hole in
  the mesh's wall, or lies where something stands).

    uv run python eval/videoscan/groundtex.py sim OUT MOMENT [--views behind,above] [--pictures DIR] [--sweep]

``capture``: the texture of a real scan's capture (a moment of the vault), written to a folder with a top-down picture
of it, the texels no frame saw in magenta, and the numbers that say whether the walkers' holes close and what the
median of the frames does against a walker that the masks miss:

    uv run python eval/videoscan/groundtex.py capture MOMENT OUT

``MOMENT`` is the scan's folder in the vault (``mesh/``, ``capture/``, ``scene.json``). One JSON object is printed.
The depth models are not run: the capture's depth and the video's pictures are read as ``mesh.build`` reads them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import behind  # noqa: E402
from ingest.splat import dataset, ground, groundtex, mesh  # noqa: E402
from ingest.splat.anyview import Scan, directions, grid, read_glb, unit  # noqa: E402
from ingest.vault import read_json  # noqa: E402

SIM_GROUND_Z = 0.0  # the simulated town's ground is its z = 0 (``town.py``: the ground box's top)
GROUND_TOL_M = 0.03  # a true surface point within this of the ground is ground: the render's depth is float32 and its edges antialiased
# The viewer draws the texture's quad this far over the plane, against z-fighting with the mesh's own floor
# (S23b chooses its own; the score assumes this, and ``--lift`` sets another).
LIFT_M = 0.02
MIN_GROUND_PX = 500  # px of ground a view must have to be scored: ``behind.MIN_DRAWN``'s
PAIR_EVERY = behind.PAIR_EVERY  # one view in this many is written out with ``--pictures``
MAGENTA = (255, 0, 255)  # the texels no frame saw, in the top-down picture
WALKER_TOP_M = 2.2  # a mover's depth point this high or lower over the plane is a walker's: a tall adult's 1.9 m with a raised hand
SHOWN_OPACITY = 0.5  # a quad at least this opaque (alpha / 255) counts as drawing the pixel: what the scores' coverage and leak count
BIG_CHANGE = 16  # levels (of 255) a colour must move to count as changed: S19f's (apps/viewer/e2e) threshold


def load_views(
    moment: Path, *, zero_movers: bool = False
) -> tuple[ground.Views, np.ndarray | None, dataset.Source, dict]:
    """The views of ``mesh.build`` for a scan's moment (its fused keyframes, depth maps and the video's pictures at their
    size), the capture's mover masks for them (None for none), the capture's source and ``scene.json``. With
    ``zero_movers`` the movers' depth is made zero in the views, as the fusion has it; without, the masks are the
    caller's to pass."""
    scene = read_json(moment / "scene.json")
    capture, video = moment / "capture", moment / scene["video"]
    width, height, count = dataset._video_size(video)
    odo = dataset.read_odometry(capture, width, height)
    n = min(count, len(odo.frame))
    depth_of = {int(p.stem): p for p in (capture / "depth").glob("*.png")}
    dw, dh = dataset.depth_size(depth_of, width, height)
    source = dataset.read_source(capture)
    usable = [
        i
        for i in range(n)
        if int(odo.frame[i]) in depth_of and np.isfinite(odo.c2w[i, 0, 0]) and odo.t[i] >= source.settle_s
    ]
    fused, _ = mesh._split(odo.t, usable)
    colours, decoded = dataset.frames_at(video, fused, (dw, dh))
    fused, colours = fused[decoded], colours[decoded]
    depths = dataset.read_maps([depth_of[int(odo.frame[i])] for i in fused], "gray16le", "<u2")
    moving = dataset.read_movers(capture, [int(odo.frame[i]) for i in fused], depths.shape[1:])
    if moving is not None and zero_movers:
        depths = np.where(moving, 0, depths).astype(depths.dtype)
    views = ground.Views(odo.c2w[fused], odo.K[fused], depths, colours, dw / width)
    return views, moving, source, scene


def make_texture(moment: Path, **options: Any) -> tuple[groundtex.Texture | None, float, dict]:
    """The texture of the moment's ground as ``mesh.build`` makes it (movers' depth zero), and the plane's height."""
    views, moving, source, scene = load_views(moment, zero_movers=True)
    height = float(scene["mesh"]["ground"]["height"])
    assert source.reach_m is not None, "a scanner's mesh has no ground plane"
    tex = groundtex.texture(
        views, height, reach_m=source.reach_m, depth_bound=source.depth_bound, movers=moving, **options
    )
    return tex, height, {"views": len(views.depth), "movers": moving is not None}


# --- the simulated walk ---------------------------------------------------------------------------------------


@dataclass
class Case:
    """One true camera's view of the walk: what the mesh draws from it, and what the truth is there."""

    name: str
    k: int
    eye: np.ndarray  # in the scan's world
    forward: np.ndarray
    up: np.ndarray
    vfov: float
    picture: np.ndarray  # (h, w, 3) uint8 the mesh's, grey 128 where undrawn
    drawn: np.ndarray  # (h, w) bool
    mesh_t: np.ndarray  # (h, w) float32 distance along the pixel's ray to the mesh, inf where it meets none
    truth: np.ndarray  # (h, w, 3) the true picture
    ground: np.ndarray  # (h, w) bool: the true surface there is the ground


def cases(out: Path, moment: Path, names: Sequence[str]) -> tuple[list[Case], float]:
    """Each true camera of the sets ``names``, drawn from the scan (``behind.view_block``'s fit and drawing), with the
    truth's ground mask. Also the fit's scale."""
    poses = json.loads((out / "poses.json").read_text())
    scan = Scan.load(moment)
    walk = np.stack([behind.thumbnail(Image.open(p)) for p in sorted((out / "phone").glob("*.png"))])
    src = behind.match_frames(walk, scan.pictures)
    own = behind.read_own_depths(moment, scan)
    true, twins = behind.seen_points(out, poses, src, scan, own)
    (s, R, t), _ = behind.fit_seen(true, twins)
    found = []
    for name in names:
        lens = poses[name]
        w, h = lens["size"]
        vfov = behind.vfov(lens)
        for k, row in enumerate(lens["frames"]):
            eye = s * R @ np.array(row["position"]) + t
            forward, up = R @ np.array(row["forward"]), R @ np.array(row["up"])
            view = scan.render(eye, forward, up, vfov, w, h)
            rays = _rays(forward, up, vfov, w, h)
            along = np.where(np.isfinite(view.points[..., 0]), ((view.points - eye) * rays).sum(-1), np.inf)
            truth_z = np.load(out / name / f"{k:04d}.npy")
            sim_rays = directions(*grid(w, h), *_camera(row, behind.intrinsics(lens["hfov"], lens["size"])))
            point = np.array(row["position"]) + truth_z[..., None] * sim_rays
            on_ground = (truth_z > 0) & (np.abs(point[..., 2] - SIM_GROUND_Z) < GROUND_TOL_M)
            found.append(Case(name, k, eye, forward, up, vfov, view.picture, view.drawn, along.astype(np.float32),
                              np.asarray(Image.open(out / name / f"{k:04d}.png").convert("RGB")), on_ground))  # fmt: skip
    return found, float(s)


def _camera(row: dict, lens: Sequence[float]) -> tuple[Any, ...]:
    forward, up = np.array(row["forward"]), np.array(row["up"])
    return forward, np.cross(forward, up), up, lens


def _rays(forward: np.ndarray, up: np.ndarray, vfov: float, w: int, h: int) -> np.ndarray:
    """The unit rays of ``Scan.render``'s pixels."""
    forward = unit(np.asarray(forward, float))
    right = unit(np.cross(forward, up))
    up = np.cross(right, forward)
    fy = 0.5 / np.tan(vfov / 2)
    return unit(directions(*grid(w, h), forward, right, up, (fy * h / w, fy, 0.5, 0.5)))


def composite(
    case: Case, tex: groundtex.Texture, lift: float = LIFT_M
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The case's view with the texture's quad drawn over the plane (``lift`` above it), in front of whatever the mesh
    has nearer: the picture, what is drawn, where the texture shows (``SHOWN_OPACITY``) and the quad's opacity."""
    h, w = case.drawn.shape
    rays = _rays(case.forward, case.up, case.vfov, w, h)
    plane = tex.height + lift
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where((rays[..., 1] < 0) & (case.eye[1] > plane), (plane - case.eye[1]) / rays[..., 1], np.inf)
    x, z = case.eye[0] + t * rays[..., 0], case.eye[2] + t * rays[..., 2]
    x, z = np.where(np.isfinite(t), x, 0.0), np.where(np.isfinite(t), z, 0.0)  # no plane hit: any texel, masked below
    col = np.floor((x - tex.origin[0]) / tex.texel_m).astype(np.int64)
    row = np.floor((z - tex.origin[2]) / tex.texel_m).astype(np.int64)
    width, rows = tex.size
    inside = np.isfinite(t) & (col >= 0) & (col < width) & (row >= 0) & (row < rows)
    opacity = np.zeros((h, w))
    opacity[inside] = tex.alpha[row[inside], col[inside]] / 255.0  # the viewer multiplies the quad's opacity by alpha
    opacity[~(t < case.mesh_t)] = 0.0  # the mesh nearer than the quad hides it
    over = np.zeros((h, w, 3))
    over[inside] = tex.colour[row[inside], col[inside]]
    picture = case.picture.copy()
    # Over the mesh's picture the colour blends by the opacity; over nothing it is drawn when opaque enough.
    mix = np.where(case.drawn, opacity, (opacity >= SHOWN_OPACITY) * 1.0)[..., None]
    picture = np.rint(picture * (1 - mix) + over * mix).astype(np.uint8)
    shown = opacity >= SHOWN_OPACITY
    return picture, case.drawn | shown, shown, opacity


def _mse(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    return float(((a.astype(float) - b) ** 2).mean(-1)[where].mean())


def _detail(picture: np.ndarray, truth: np.ndarray, where: np.ndarray) -> float:
    """The picture's mean image gradient over the truth's, on the pixels of ``where`` whose neighbours are in it too:
    1 is as sharp as the truth, below it blurred (S19f's measure of the viewer's frame mix)."""
    inner = where.copy()
    for axis in (0, 1):
        inner &= np.roll(where, 1, axis) & np.roll(where, -1, axis)
    if inner.sum() < 100:
        return float("nan")

    def gradient(image: np.ndarray) -> float:
        grey = image.astype(float).mean(-1)
        dy, dx = np.gradient(grey)
        return float(np.hypot(dx, dy)[inner].mean())

    return gradient(picture) / max(gradient(truth), 1e-9)


def _db(mse: float) -> float:
    return float(10 * np.log10(255**2 / max(mse, 1e-9)))


def score(found: Sequence[Case], tex: groundtex.Texture, lift: float = LIFT_M, pictures: Path | None = None) -> dict:
    """The mean over each set's views of the ground's coverage and dB, mesh alone and with the texture."""
    rows: dict[str, dict[str, list[float]]] = {}
    for case in found:
        if case.ground.sum() < MIN_GROUND_PX:
            continue
        picture, drawn, shown, opacity = composite(case, tex, lift)
        g = case.ground
        both = g & case.drawn & drawn
        row = rows.setdefault(case.name, {})
        for key, value in {
            "ground_share": g.mean(),
            "covered_mesh": (case.drawn & g).sum() / g.sum(),
            "covered_texture": (drawn & g).sum() / g.sum(),
            "psnr_mesh": _db(_mse(case.picture, case.truth, case.drawn & g)) if (case.drawn & g).any() else np.nan,
            "psnr_texture": _db(_mse(picture, case.truth, drawn & g)),
            "psnr_all_mesh": _db(_mse(case.picture, case.truth, g)),
            "psnr_all_texture": _db(_mse(picture, case.truth, g)),
            "psnr_both_mesh": _db(_mse(case.picture, case.truth, both)) if both.sum() > 100 else np.nan,
            "psnr_both_texture": _db(_mse(picture, case.truth, both)) if both.sum() > 100 else np.nan,
            "psnr_of_texture": _db(_mse(picture, case.truth, shown & g)) if (shown & g).sum() > 100 else np.nan,
            "leak": (shown & ~g).sum() / max(shown.sum(), 1),
            "leak_opacity": (opacity * ~g).sum()
            / max(opacity.sum(), 1e-9),  # the share of the quad's opacity off the ground
            "detail": _detail(picture, case.truth, shown & g),
        }.items():
            row.setdefault(key, []).append(float(value))
        if pictures and case.k % PAIR_EVERY == 0:
            Image.fromarray(np.concatenate([case.truth, case.picture, picture], 1)).save(
                pictures / f"{case.name}_{case.k:02d}.jpg", quality=88
            )
    return {
        name: {"views": len(next(iter(row.values()))), **{k: round(float(np.nanmean(v)), 3 if "psnr" not in k else 2)
                                                           for k, v in row.items()}}
        for name, row in rows.items()
    }  # fmt: skip


def topdown(tex: groundtex.Texture) -> np.ndarray:
    """The texture seen from above, +X to the right and +Z down, the texels no frame saw in magenta."""
    return np.where((tex.alpha > 0)[..., None], tex.colour, np.array(MAGENTA, np.uint8))


SWEEP = {  # what the sweeps vary: the keywords of ``groundtex.texture``
    "default": {},
    "power 0.5": {"power": 0.5},
    "power 2": {"power": 2.0},
    "power 4": {"power": 4.0},
    "power 8": {"power": 8.0},
    "winner": {"power": float("inf")},
    "binary alpha": {"full_views": 0},
    "full 0.25": {"full_views": 0.25},
    "full 0.5": {"full_views": 0.5},
    "full 2": {"full_views": 2.0},
    "full 4": {"full_views": 4.0},
    "full 8": {"full_views": 8.0},
    "full 16": {"full_views": 16.0},
    "full 32": {"full_views": 32.0},
    "full 64": {"full_views": 64.0},
    "nearest": {"bilinear": False},
    "stretch 2": {"stretch": 2.0},
    "stretch 4": {"stretch": 4.0},
    "stretch 8": {"stretch": 8.0},
    "stretch 16": {"stretch": 16.0},
    "stretch 32": {"stretch": 32.0},
    "no edges": {"edges": False},
    "slots 4": {"slots": 4},
    "slots 16": {"slots": 16},
    "no median": {"agree": False},
    "tolerance 0.1": {"tolerance": 0.1},
    "tolerance 0.2": {"tolerance": 0.2},
    "tolerance 0.3": {"tolerance": 0.3},
    "tolerance 0.5": {"tolerance": 0.5},
    "tolerance 0.7": {"tolerance": 0.7},
    "texel 0.01": {"texel_m": 0.01},
    "texel 0.02": {"texel_m": 0.02},
    "texel 0.04": {"texel_m": 0.04},
}


def sim(
    out: Path,
    moment: Path,
    names: Sequence[str],
    pictures: Path | None,
    lift: float,
    sweep: bool,
    only: Sequence[str] = (),
) -> dict:
    found, _ = cases(out, moment, names)
    started = time.monotonic()
    views, moving, source, scene = load_views(moment, zero_movers=True)
    loaded = time.monotonic() - started
    height = float(scene["mesh"]["ground"]["height"])
    kw = {"reach_m": source.reach_m, "depth_bound": source.depth_bound, "movers": moving}
    tex = groundtex.texture(views, height, **kw)
    assert tex is not None
    if pictures:
        pictures.mkdir(parents=True, exist_ok=True)
        Image.fromarray(topdown(tex)).save(pictures / "sim_topdown.png")
    report = {
        "scan": {"keyframes": len(views.depth), "height": round(height, 3), "load_s": round(loaded, 2)},
        "texture": {k: v for k, v in tex.stats.items()}
        | {"texel_cm": round(tex.texel_m * 100, 2), "size": list(tex.size)},
        "score": score(found, tex, lift, pictures),
    }
    if sweep:
        report["sweep"] = {}
        for label, options in SWEEP.items():
            if only and label not in only:
                continue
            other = groundtex.texture(views, height, **(kw | options))
            assert other is not None
            report["sweep"][label] = {"texel_cm": round(other.texel_m * 100, 2), "seconds": other.stats["seconds"],
                                      "seen_m2": other.stats["seen_m2"], "score": score(found, other, lift)}  # fmt: skip
    return report


# --- a real capture ------------------------------------------------------------------------------------------


def hidden_by_movers(views: ground.Views, movers: np.ndarray, tex: groundtex.Texture, *, reach_m: float) -> np.ndarray:
    """Which texels of ``tex`` (rows, columns) some frame's mover mask hides: a mover pixel's ray meets the plane at
    a texel that the mover stands in front of in that frame, so that frame cannot see it."""
    count = np.zeros(tex.alpha.shape, np.int32)
    h, w = movers.shape[1:]
    for k in range(len(movers)):
        j, i = np.nonzero(movers[k])
        if not len(j):
            continue
        eye = views.c2w[k, :3, 3]
        ray = groundtex._rays(views, k, i, j)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(ray[1] < 0, (tex.height - eye[1]) / ray[1], np.inf)
            sine = -ray[1] / np.linalg.norm(ray, axis=0)
        near = np.isfinite(a) & (a < reach_m) & (sine >= ground.GROUND_GRAZE)
        col = np.floor((eye[0] + a[near] * ray[0][near] - tex.origin[0]) / tex.texel_m).astype(np.int64)
        row = np.floor((eye[2] + a[near] * ray[2][near] - tex.origin[2]) / tex.texel_m).astype(np.int64)
        ok = (col >= 0) & (col < tex.alpha.shape[1]) & (row >= 0) & (row < tex.alpha.shape[0])
        mine = np.zeros(tex.alpha.shape, bool)
        mine[row[ok], col[ok]] = True
        count += mine
    return count > 0


def under_movers(views: ground.Views, movers: np.ndarray, tex: groundtex.Texture, *, reach_m: float) -> np.ndarray:
    """Which texels of ``tex`` (rows, columns) a walker stood on in some frame: the plane under the depth points of
    that frame's mover pixels, those between the plane and ``WALKER_TOP_M`` over it. This is where the fusion, with the
    walkers taken out, has the black holes."""
    stood = np.zeros(tex.alpha.shape, bool)
    for k in range(len(movers)):
        j, i = np.nonzero(movers[k] & (views.depth[k] > 0))
        if not len(j):
            continue
        z = views.depth[k][j, i] / 1000.0
        near = z < reach_m
        point = dataset.unproject(i[near], j[near], z[near], views.K[k], views.c2w[k], views.scale)
        up = point[:, 1] - tex.height
        point = point[(up > 0) & (up < WALKER_TOP_M)]
        col = np.floor((point[:, 0] - tex.origin[0]) / tex.texel_m).astype(np.int64)
        row = np.floor((point[:, 2] - tex.origin[2]) / tex.texel_m).astype(np.int64)
        ok = (col >= 0) & (col < tex.alpha.shape[1]) & (row >= 0) & (row < tex.alpha.shape[0])
        stood[row[ok], col[ok]] = True
    return stood


def widened(tex: groundtex.Texture, reach_m: float) -> groundtex.Texture:
    """``tex`` on a grid ``reach_m`` wider on every side (the texture is cropped to what was seen, and the places that
    a walker stood include ground that no frame saw outside it)."""
    pad = int(np.ceil(reach_m / tex.texel_m)) + 1
    alpha = np.pad(tex.alpha, pad)
    colour = np.pad(tex.colour, ((pad, pad), (pad, pad), (0, 0)))
    origin = tex.origin - np.array([pad * tex.texel_m, 0.0, pad * tex.texel_m])
    return groundtex.Texture(colour, alpha, origin, tex.texel_m, tex.height, tex.stats)


def mesh_has_ground(moment: Path, tex: groundtex.Texture, texels: np.ndarray, voxel: float) -> np.ndarray:
    """Whether the moment's mesh (the fusion and ``ground``'s plane) has ground under the middle of each texel
    ``texels`` (rows, columns) of ``tex``: ``ground._bare``'s probe, a ray straight down from ``PROBE_ABOVE_VOXELS`` over
    the plane meeting the mesh within ``PROBE_REACH_VOXELS``."""
    import open3d as o3d

    vertices, triangles = read_glb(moment / "mesh/scene.glb")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(triangles, np.uint32)))  # fmt: skip
    row, col = np.nonzero(texels)
    start = np.stack([tex.origin[0] + (col + 0.5) * tex.texel_m,
                      np.full(len(col), tex.height + ground.PROBE_ABOVE_VOXELS * voxel),
                      tex.origin[2] + (row + 0.5) * tex.texel_m], 1)  # fmt: skip
    hit = ground._cast(scene, start, np.broadcast_to([0.0, -1.0, 0.0], start.shape))
    out = np.zeros(texels.shape, bool)
    out[row, col] = hit <= ground.PROBE_REACH_VOXELS * voxel
    return out


def capture(moment: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    views, moving, source, scene = load_views(moment)  # the movers' depth is kept: the masks are passed as masks
    height = float(scene["mesh"]["ground"]["height"])
    kw = {"reach_m": source.reach_m, "depth_bound": source.depth_bound}
    started = time.monotonic()
    tex = groundtex.texture(views, height, movers=moving, **kw)
    assert tex is not None
    entry = groundtex.write(tex, out)
    elapsed = time.monotonic() - started
    Image.fromarray(topdown(tex)).save(out / "topdown_magenta.png")
    sizes = {name: (out / name).stat().st_size for name in (groundtex.COLOUR_FILE, groundtex.ALPHA_FILE)}
    report: dict[str, Any] = {
        "views": len(views.depth),
        "movers_share": None if moving is None else round(float(moving.mean()), 4),
        "texture": tex.stats | {"texel_cm": round(tex.texel_m * 100, 2), "size": list(tex.size), "entry": entry},
        "seconds_texture_and_files": round(elapsed, 2),
        "bytes": sizes,
    }
    if moving is not None:
        hidden = hidden_by_movers(views, moving, tex, reach_m=source.reach_m)
        wide = widened(tex, source.reach_m)
        stood = under_movers(views, moving, wide, reach_m=source.reach_m)
        voxel = float(scene["mesh"]["voxel_m"])
        seen = wide.alpha > 0
        has = mesh_has_ground(moment, wide, stood, voxel)
        bare = stood & ~has
        report["walkers"] = {
            "stood_on_texels": int(stood.sum()),
            "stood_on_m2": round(float(stood.sum() * tex.texel_m**2), 1),
            "mesh_has_ground": round(float(has[stood].mean()), 4),
            "texture_seen": round(float(seen[stood].mean()), 4),
            "holes_in_mesh_texels": int(bare.sum()),
            "holes_in_mesh_m2": round(float(bare.sum() * tex.texel_m**2), 1),
            "holes_seen_by_texture": round(float(seen[bare].mean()), 4) if bare.any() else None,
            "hidden_behind_walkers_texels": int(hidden.sum()),
        }
        rows, cols = np.flatnonzero((seen | stood).any(1)), np.flatnonzero((seen | stood).any(0))
        marked = _marked(wide, stood, bare)[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        Image.fromarray(marked).save(out / "topdown_walkers.png")
        report["median"] = _median_rows(views, moving, height, kw, tex, hidden)
    return report


def _marked(tex: groundtex.Texture, stood: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """The top-down picture with the texels that a walker stood on in some frame tinted cyan, those of them where the
    mesh has no ground (the black holes) tinted yellow where the texture painted them and black where it did not;
    the other texels no frame saw are magenta."""
    base = topdown(tex).astype(np.float32)
    seen = tex.alpha > 0
    for mask, colour in ((stood & seen, (0, 255, 255)), (bare & seen, (255, 230, 0))):
        base[mask] = 0.45 * base[mask] + 0.55 * np.array(colour, np.float32)
    base[bare & ~seen] = 0
    return base.astype(np.uint8)


def _median_rows(views: ground.Views, moving: np.ndarray, height: float, kw: dict, reference: groundtex.Texture,
                 hidden: np.ndarray) -> dict:  # fmt: skip
    """What the median of the frames does against walkers: the texture with the masks (``reference``) against the
    texture with no masks given (the masks' pixels still have their depth, so it is the depth rule and the median
    alone), with the median off and at each tolerance, and the one with the masks but the median off. Over the texels
    that a walker hid from some frame and both have: the mean absolute colour difference to the reference and the
    share that differ by ``BIG_CHANGE`` levels or more."""
    rows = {}
    variants = {"masks, median off": (moving, {"agree": False}), "no masks, median off": (None, {"agree": False})}
    for tolerance in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1):
        variants[f"masks, median {tolerance}"] = (moving, {"tolerance": tolerance})
        variants[f"no masks, median {tolerance}"] = (None, {"tolerance": tolerance})
    variants["no masks, median 0.5, 3 votes"] = (None, {"tolerance": 0.5, "min_votes": 3})
    variants["no masks, median 0.5, 6 votes"] = (None, {"tolerance": 0.5, "min_votes": 6})
    for label, (masks, options) in variants.items():
        other = groundtex.texture(views, height, movers=masks, texel_m=reference.texel_m, **kw, **options)
        assert other is not None
        colour, seen = _on_grid(reference, other)
        both = hidden & (reference.alpha > 0) & seen
        diff = np.abs(reference.colour.astype(float) - colour).mean(-1)
        rows[label] = {
            "hidden_texels_compared": int(both.sum()),
            "mean_abs_diff": round(float(diff[both].mean()), 2),
            "share_changed": round(float((diff[both] >= BIG_CHANGE).mean()), 4),
            "dropped_share": round(other.stats["samples_dropped"] / max(other.stats["frames_voted"], 1), 4),
            "seen_m2": other.stats["seen_m2"],
        }
    return rows


def _on_grid(reference: groundtex.Texture, other: groundtex.Texture) -> tuple[np.ndarray, np.ndarray]:
    """``other``'s colours and seen texels on ``reference``'s grid: both are made at the one texel and each is cropped to
    what it saw, so their origins differ by whole texels."""
    r = round((other.origin[2] - reference.origin[2]) / reference.texel_m)
    c = round((other.origin[0] - reference.origin[0]) / reference.texel_m)
    colour = np.zeros(reference.colour.shape, np.uint8)
    seen = np.zeros(reference.alpha.shape, bool)
    h, w = other.alpha.shape
    top, left = max(r, 0), max(c, 0)
    bottom, right = min(r + h, seen.shape[0]), min(c + w, seen.shape[1])
    colour[top:bottom, left:right] = other.colour[top - r : bottom - r, left - c : right - c]
    seen[top:bottom, left:right] = other.alpha[top - r : bottom - r, left - c : right - c] > 0
    return colour, seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("sim", help="score a scan of the simulated walk")
    a.add_argument("out", type=Path, help="town.py's output folder")
    a.add_argument("moment", type=Path)
    a.add_argument("--views", default="behind,above")
    a.add_argument(
        "--pictures", type=Path, help="a folder for the top-down texture and [true | mesh | mesh + texture] views"
    )
    a.add_argument("--lift", type=float, default=LIFT_M, help="metres the texture's quad is drawn over the plane")
    a.add_argument("--sweep", action="store_true", help="also score the variants of SWEEP")
    a.add_argument("--only", default="", help="with --sweep, only these variants of SWEEP (comma-separated labels)")
    b = sub.add_parser("capture", help="the texture of a real scan's capture")
    b.add_argument("moment", type=Path)
    b.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "sim":
        report = sim(
            args.out,
            args.moment,
            args.views.split(","),
            args.pictures,
            args.lift,
            args.sweep,
            [v for v in args.only.split(",") if v],
        )
    else:
        report = capture(args.moment, args.out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
