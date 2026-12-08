"""The ground drawn from the frames' own pixels (``ingest.splat.groundtex``): a plane seen by a few cameras with a known
texture comes back as that texture; a walker the masks name, a walker they miss (the median of the frames), a wall in
front (the frames' own depth) and ground no frame saw do not paint it; and ``mesh_moment`` writes the files and the
``texture`` entry of ``scene.json``'s ``mesh.ground`` in the frame of the scene.

The planes are rendered here, analytically: depth along each camera's forward and a colour for every ground point, at
the depth maps' size, with OpenGL cameras (``dataset.Odometry``'s convention)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from ingest.phone.importer import import_phone
from ingest.splat import dataset, groundtex
from ingest.splat.ground import Views
from ingest.splat.run import mesh_moment
from ingest.vault import Vault, read_json
from PIL import Image
from test_ground import band, make_model_capture
from test_splat import GROUND_Y, _texture

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

LENS = (300.0, 300.0, 160.0, 90.0)  # fx, fy, cx, cy at the video's 320 x 180
VIDEO, MAPS = (320, 180), (160, 90)
REACH_M, BOUND = 12.0, dataset.MODEL_DEPTH_BOUND
SKY = (140, 180, 230)
EDGE_SHARE = 0.2  # a texel is clear of the checker's edge when it is this share of a 25 cm square (5 cm) from it
MEDIAN_MISS = 15  # levels of the checker's red (60 or 210) that the median texel may be off: measured below


def look(eye: np.ndarray, target: np.ndarray, up: tuple[float, ...] = (0, 1, 0)) -> np.ndarray:
    """An OpenGL camera-to-world matrix: at ``eye``, looking at ``target``."""
    forward = np.asarray(target, float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, np.cross(right, forward), -forward, eye
    return c2w


def smooth(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """A ground colour that changes slowly with x and z (no pattern finer than the pictures' pixels)."""
    return np.stack(
        [128 + 100 * np.sin(0.7 * x + 0.3), 128 + 100 * np.sin(0.5 * z - 0.2), 100 + 20 * np.sin(0.4 * (x + z))], -1
    )


def render(c2w: np.ndarray, colour: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Depth (metres along the camera's forward, 0 where the ray misses the plane y = 0) and colour (uint8) of the plane
    from a camera, at ``MAPS``."""
    scale = MAPS[0] / VIDEO[0]
    j, i = np.mgrid[0 : MAPS[1], 0 : MAPS[0]]
    fx, fy, cx, cy = LENS
    x, y = ((i + 0.5) / scale - 0.5 - cx) / fx, ((j + 0.5) / scale - 0.5 - cy) / fy
    ray = np.einsum("ab,bhw->ahw", c2w[:3, :3], np.stack([x, -y, -np.ones_like(x)]))
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(ray[1] < -1e-6, -c2w[1, 3] / ray[1], 0.0)
    depth = np.where(depth < 60, depth, 0.0)
    point = c2w[:3, 3, None, None] + depth * ray
    rgb = colour(point[0], point[2])
    rgb[depth == 0] = SKY
    return depth, np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def ring(frames: int = 8) -> list[np.ndarray]:
    """One camera 1.2 m over the middle looking straight down (the nearest and steepest view of what is under it) and
    the rest on a ring 3 m out and 2.5 m up, looking at the middle."""
    cams = [look(np.array([0.2, 1.2, 0.2]), np.array([0.2, 0.0, 0.2 - 1e-3]), up=(0, 0, -1))]
    for k in range(frames - 1):
        a = 2 * np.pi * k / (frames - 1)
        cams.append(look(np.array([3 * np.cos(a), 2.5, 3 * np.sin(a)]), np.zeros(3)))
    return cams


def plane_views(cams: list[np.ndarray], colour: Callable[[np.ndarray, np.ndarray], np.ndarray] = smooth) -> Views:
    made = [render(c, colour) for c in cams]
    return Views(np.stack(cams), np.tile(LENS, (len(cams), 1)), np.stack([np.round(d * 1000).astype("<u2") for d, _ in made]),
                 np.stack([c for _, c in made]), MAPS[0] / VIDEO[0])  # fmt: skip


def make(views: Views, **options: object) -> groundtex.Texture:
    tex = groundtex.texture(views, 0.0, reach_m=REACH_M, depth_bound=BOUND, **options)  # type: ignore[arg-type]
    assert tex is not None
    return tex


def world(tex: groundtex.Texture) -> tuple[np.ndarray, np.ndarray]:
    """The x and z (rows, columns) of every texel's middle, from the texture's origin and texel."""
    width, rows = tex.size
    x = tex.origin[0] + (np.arange(width) + 0.5) * tex.texel_m
    z = tex.origin[2] + (np.arange(rows) + 0.5) * tex.texel_m
    return np.meshgrid(x, z)


def error(tex: groundtex.Texture, where: np.ndarray | None = None) -> np.ndarray:
    """The mean absolute difference over the channels, per seen texel (of ``where``), to the colour the plane has there."""
    x, z = world(tex)
    keep = tex.alpha > 0 if where is None else (tex.alpha > 0) & where
    return np.abs(tex.colour.astype(float) - smooth(x, z)).mean(-1)[keep]


def pixels_over(views: Views, k: int, x: tuple[float, float], z: tuple[float, float]) -> tuple[slice, slice]:
    """The rows and columns of frame ``k``'s depth map that the square ``x`` by ``z`` of the plane lies in."""
    corners = np.array([[a, 0.0, b] for a in x for b in z])
    u, v, _ = dataset.project(corners, views.K[k], views.c2w[k], views.scale, views.depth.shape[1:])
    h, w = views.depth.shape[1:]
    return (slice(max(int(np.floor(v.min())), 0), min(int(np.ceil(v.max())) + 1, h)),
            slice(max(int(np.floor(u.min())), 0), min(int(np.ceil(u.max())) + 1, w)))  # fmt: skip


SPOT = ((0.0, 0.4), (0.0, 0.4))  # a 40 cm square of the plane under the nearest camera, which all the cameras see


def spot(tex: groundtex.Texture) -> np.ndarray:
    x, z = world(tex)
    return (x > SPOT[0][0]) & (x < SPOT[0][1]) & (z > SPOT[1][0]) & (z < SPOT[1][1])


# --- the texture of a plane ----------------------------------------------------------------------------------


def test_a_plane_seen_by_cameras_comes_back_as_its_texture() -> None:
    """Measured on this walk-round: mean 0.26 levels (of 255) from the plane's colour over the seen texels, 99% within
    0.5; the bound leaves room for another BLAS's rounding."""
    tex = make(plane_views(ring()))
    err = error(tex)
    assert err.mean() < 1.0 and np.quantile(err, 0.99) < 2.0
    assert (tex.alpha > 0).mean() > 0.5  # the ring sees most of its box
    assert tex.alpha.max() == 255  # where several frames look from close by, the texel is fully drawn


def test_alpha_is_the_evidence_so_one_far_look_is_fainter_than_many_near_ones() -> None:
    cams = ring()
    many, one = (make(plane_views(c), full_views=8) for c in (cams, cams[1:2]))  # asking for 8 views' worth
    assert one.alpha[one.alpha > 0].mean() < 0.9 * many.alpha[many.alpha > 0].mean()
    part = (one.alpha > 0) & (one.alpha < 255)
    assert (
        part.sum() > 0.5 * (one.alpha > 0).sum()
    )  # most of what one frame saw from afar is part drawn, not all or nothing
    assert set(np.unique(make(plane_views(cams), full_views=0).alpha)) <= {0, 255}  # 0 views: the old 0 / 255


def test_the_blocks_work_is_cut_into_change_nothing_but_the_time(monkeypatch: pytest.MonkeyPatch) -> None:
    views = plane_views(ring())
    whole = make(views)
    monkeypatch.setattr(groundtex, "BLOCK", 16)
    cut = make(views)
    assert cut.size == whole.size and (cut.alpha == whole.alpha).all() and (cut.colour == whole.colour).all()


def test_a_winner_mix_takes_the_best_frames_colour_and_a_high_power_is_nearly_that() -> None:
    weights = np.array([[0.4, 0.1, 0.0], [0.2, 0.2, 0.2]], np.float32)
    assert np.allclose(groundtex._mix(weights, np.inf), [[1, 0, 0], [1 / 3, 1 / 3, 1 / 3]])
    assert groundtex._mix(weights, 8.0)[0, 0] > 0.99 and np.allclose(groundtex._mix(weights, 1.0).sum(1), 1)


def test_the_texel_is_one_pictures_pixel_at_the_median_ground_distance() -> None:
    """A camera straight over the plane at 3 m sees all of it at 3 m along its forward, whatever the pixel: a pixel is
    3 m / (focal length in the depth map's pixels, 300 * 0.5) = 2 cm."""
    views = plane_views([look(np.array([0.0, 3.0, 0.0]), np.array([0.0, 0.0, -1e-3]), up=(0, 0, -1))])
    tex = make(views)
    assert tex.texel_m == pytest.approx(3.0 / (LENS[0] * views.scale), abs=1e-4)
    assert tex.texel_m == pytest.approx(groundtex.GROUND_TEXEL_M, abs=1e-4)  # the first value tried
    assert make(views, texel_m=0.05).texel_m == 0.05
    assert error(tex).mean() < 1.0


def test_a_grid_that_would_be_too_wide_for_a_texture_gets_a_larger_texel() -> None:
    views = plane_views(ring())
    tex = make(views, texel_m=0.0005)  # 60 m across at half a millimetre
    assert max(tex.size) <= groundtex.MAX_SIDE
    assert tex.texel_m > 0.0005


def test_the_texture_is_in_the_planes_frame_whatever_its_orientation() -> None:
    """The colour at a texel's middle is the plane's colour at the world point that ``origin`` and ``texel_m`` give: a
    texture made from cameras that look along other directions agrees with the first."""
    a, b = make(plane_views(ring())), make(plane_views(ring()[::-1]))
    assert error(a).mean() < 1.0 and error(b).mean() < 1.0
    assert a.texel_m == pytest.approx(b.texel_m, rel=0.05)
    assert a.origin[1] == 0.0 and b.origin[1] == 0.0  # the plane's height


# --- what does not paint ----------------------------------------------------------------------------------------


def test_a_person_shaped_mover_patch_in_one_frame_does_not_paint_the_floor() -> None:
    """Frame 0 is the nearest and steepest view of the spot, so without anything against it its colour is the spot's. It
    sees a red walker there (the pictures' red, the depth the plane's: the walker's feet), and the masks name him."""
    views = plane_views(ring())
    rows, cols = pixels_over(views, 0, *SPOT)
    red = views.colour.copy()
    red[0][rows, cols] = (255, 0, 0)
    painted = Views(views.c2w, views.K, views.depth, red, views.scale)
    mask = np.zeros(views.depth.shape, bool)
    mask[0][rows, cols] = True
    on = spot(make(views))
    unmasked = make(painted, agree=False)  # nothing but the pictures against the walker: the spot is red
    assert error(unmasked, on).mean() > 20 and unmasked.stats["samples_dropped"] == 0
    masked = make(painted, movers=mask)
    assert error(masked, spot(masked)).mean() < 1.0  # named, he paints nothing; the other seven frames' colour stays


def test_a_walker_the_masks_miss_is_the_minority_among_the_frames_and_the_median_drops_him() -> None:
    """The same walker with no mask: the frames that see the spot disagree, and he is one of eight."""
    views = plane_views(ring())
    rows, cols = pixels_over(views, 0, *SPOT)
    red = views.colour.copy()
    red[0][rows, cols] = (255, 0, 0)
    painted = Views(views.c2w, views.K, views.depth, red, views.scale)
    without = make(painted, agree=False)
    with_median = make(painted)
    assert error(without, spot(without)).mean() > 20  # the nearest, steepest frame dominates the mix
    assert error(with_median, spot(with_median)).mean() < 1.0
    assert with_median.stats["samples_dropped"] > 0


def test_a_wall_in_front_does_not_paint_the_floor_behind_it() -> None:
    """The frame's own depth there is the wall's, 40% nearer than the plane: it does not vouch, with or without the
    median, and ground that only it saw stays transparent."""
    views = plane_views(ring())
    rows, cols = pixels_over(views, 0, *SPOT)
    red, depth = views.colour.copy(), views.depth.copy()
    red[0][rows, cols] = (255, 0, 0)
    depth[0][rows, cols] = (depth[0][rows, cols] * 0.6).astype(depth.dtype)
    walled = Views(views.c2w, views.K, depth, red, views.scale)
    tex = make(walled, agree=False)
    assert error(tex, spot(tex)).mean() < 1.0  # the other frames' floor
    alone = plane_views([look(np.array([0.0, 3.0, 0.0]), np.array([0.0, 0.0, -1e-3]), up=(0, 0, -1))])
    rows, cols = pixels_over(alone, 0, *SPOT)
    depth = alone.depth.copy()
    depth[0][rows, cols] = (depth[0][rows, cols] * 0.6).astype(depth.dtype)
    lone = make(Views(alone.c2w, alone.K, depth, alone.colour, alone.scale), texel_m=0.02)
    assert not (lone.alpha[spot(lone)] > 0).any()
    assert (lone.alpha > 0).mean() > 0.5  # and the rest of it is painted


def test_ground_no_frame_saw_stays_transparent_in_the_texture_and_its_files(tmp_path: Path) -> None:
    views = plane_views(ring())
    depth = views.depth.copy()
    for k in range(len(depth)):  # the model gave no depth for the spot, in any frame
        rows, cols = pixels_over(views, k, *SPOT)
        depth[k][rows, cols] = 0
    tex = make(Views(views.c2w, views.K, depth, views.colour, views.scale))
    hole = spot(tex)
    assert hole.sum() > 100 and not (tex.alpha[hole] > 0).any() and not tex.colour[hole].any()
    assert (tex.alpha > 0).sum() > 20 * hole.sum()  # and the ground around it is there
    groundtex.write(tex, tmp_path / "mesh")
    alpha = np.asarray(Image.open(tmp_path / "mesh" / groundtex.ALPHA_FILE))
    assert alpha.shape == tex.alpha.shape and (alpha == tex.alpha).all()
    assert Image.open(tmp_path / "mesh" / groundtex.COLOUR_FILE).size == tex.size


def test_the_colour_is_carried_past_the_seen_ground_only_a_few_texels_and_never_into_it() -> None:
    colour = np.zeros((20, 30, 3), np.uint8)
    seen = np.zeros((20, 30), bool)
    seen[8:12, 10:20] = True
    colour[seen] = (200, 100, 50)
    padded = groundtex.pad(colour, seen, 3)
    assert (padded[seen] == (200, 100, 50)).all()  # the seen texels are as they were
    reached = padded.any(-1)
    assert (
        reached[5:15, 7:23].all() and not reached[4].any() and not reached[:, 6].any()
    )  # 3 texels out, along a row or column
    assert not (reached & ~seen)[:5].any() and not reached[16:].any()


# --- the rule of the median ---------------------------------------------------------------------------------------


def slots(colours: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """One texel's ``SLOTS`` for the given frames (equal weight)."""
    rgb = np.zeros((1, groundtex.SLOTS, 3), np.uint8)
    rgb[0, : len(colours)] = colours
    weights = np.zeros((1, groundtex.SLOTS), np.float32)
    weights[0, : len(colours)] = 1
    return weights, rgb


def test_of_five_frames_three_floor_and_two_dark_the_dark_ones_are_dropped() -> None:
    floor, dark = (180, 175, 170), (10, 10, 12)
    weights, rgb = slots([floor, dark, floor, floor, dark])
    out, dropped = groundtex.agreeing(weights, rgb)
    assert list(out[0, :5]) == [1, 0, 1, 1, 0] and dropped[0] == 2
    assert list(out[0, 5:]) == [0, 0, 0]  # a free slot stays free


def test_all_different_leaves_the_frame_nearest_the_median() -> None:
    weights, rgb = slots([(250, 0, 0), (0, 250, 0), (0, 0, 250), (128, 128, 128)])
    out, _ = groundtex.agreeing(weights, rgb, tolerance=0.05)
    assert list(out[0, :4]) == [0, 0, 0, 1]  # grey is between them: one is always left


def test_a_red_frame_among_floor_frames_is_beyond_the_tolerance() -> None:
    """The case of the walkers above, as numbers: a mid floor and pure red are 0.66 apart in the square root of linear
    light, so a tolerance of ``AGREE_TOLERANCE`` drops it only if it is below that."""
    floor = (171, 118, 105)
    weights, rgb = slots([floor, (255, 0, 0), floor, floor, floor])
    out, _ = groundtex.agreeing(weights, rgb, groundtex.AGREE_TOLERANCE)
    assert out[0, 1] == 0 and (out[0, [0, 2, 3, 4]] == 1).all()


# --- the files and the scene entry ---------------------------------------------------------------------------------


def test_a_texture_that_cannot_be_made_or_written_leaves_nothing_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "mesh"
    views = plane_views(ring())
    lines: list[str] = []
    entry = groundtex.make(views, 0.0, folder, reach_m=REACH_M, depth_bound=BOUND, say=lines.append)
    assert (
        entry is not None and (folder / groundtex.COLOUR_FILE).is_file() and (folder / groundtex.ALPHA_FILE).is_file()
    )
    assert lines[-1].startswith("Texture for the ground:") and not any(line.startswith("Ground") for line in lines)
    nothing = Views(views.c2w, views.K, np.zeros_like(views.depth), views.colour, views.scale)  # no frame has depth
    assert groundtex.make(nothing, 0.0, folder, reach_m=REACH_M, depth_bound=BOUND, say=lines.append) is None
    assert (
        not list(folder.iterdir()) and "no frame vouched" in lines[-1]
    )  # the old files are gone: the entry would not list them

    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(groundtex, "write", broken)
    assert groundtex.make(views, 0.0, folder, reach_m=REACH_M, depth_bound=BOUND, say=lines.append) is None
    assert "boom" in lines[-1] and not list(folder.iterdir())


@needs_ffmpeg
def test_the_scene_entry_has_the_texture_in_the_scenes_frame(vault: Vault, tmp_path: Path) -> None:
    """Through ``mesh_moment``: the texture's fields, files and sizes; and the colour at a texel's middle, found from
    ``origin`` and ``texel_m`` alone, is the walk's ground colour at that world point (the checker's red channel, 60
    or 210, away from its edges)."""
    pytest.importorskip("open3d")
    import_phone(
        vault, [make_model_capture(tmp_path / "drop" / "walk", unsure=band)], transcribe=False, say=lambda _: None
    )
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    lines: list[str] = []
    entry = mesh_moment(vault, moment.parent.parent.name, moment.name, say=lines.append)
    texture = entry["ground"]["texture"]
    assert read_json(moment / "scene.json")["mesh"]["ground"] == entry["ground"]
    assert set(texture) == {"colour", "alpha", "origin", "u", "v", "texel_m", "width", "height"}
    assert (texture["colour"], texture["alpha"]) == ("mesh/ground.jpg", "mesh/ground_alpha.png")
    assert texture["u"] == [1.0, 0.0, 0.0] and texture["v"] == [0.0, 0.0, 1.0]
    assert texture["origin"][1] == pytest.approx(entry["ground"]["height"], abs=1e-3) and texture["texel_m"] > 0
    colour, alpha = Image.open(moment / texture["colour"]), Image.open(moment / texture["alpha"])
    assert colour.size == alpha.size == (texture["width"], texture["height"]) and colour.mode == "RGB"
    assert max(colour.size) <= groundtex.MAX_SIDE and (moment / "mesh" / "scene.glb").is_file()
    seen = np.asarray(alpha) > 0
    assert 0.2 < seen.mean() < 1 and any(line.startswith("Texture for the ground:") for line in lines)
    # The frame: the red channel of the walk's ground at the texel's middle (``test_splat._texture``'s 25 cm checker).
    rows, cols = np.nonzero(seen)
    pick = np.random.default_rng(1).choice(len(rows), 4000, replace=False)
    r, c = rows[pick], cols[pick]
    x = texture["origin"][0] + (c + 0.5) * texture["texel_m"]
    z = texture["origin"][2] + (r + 0.5) * texture["texel_m"]
    truth = _texture(np.ones(len(x)), np.stack([x, np.full(len(x), GROUND_Y), z], -1))[:, 0].astype(float)
    inside = (np.minimum((x * 4) % 1, 1 - (x * 4) % 1) > EDGE_SHARE) & (
        np.minimum((z * 4) % 1, 1 - (z * 4) % 1) > EDGE_SHARE
    )
    miss = np.abs(np.asarray(colour)[r, c, 0].astype(float) - truth)[inside]
    assert inside.sum() > 1000 and np.median(miss) < MEDIAN_MISS and (miss < 60).mean() > 0.9
