"""``videoscan.movers`` (the free-space test for what moved) and the memory layer made without it: a hall with a walker
crossing it and a box that stays (``moving_room``), the capture ``run.convert`` makes of it with the depth models'
stand-ins, and the scan pipeline (``splat``) on a capture with and without ``movers/``."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
from ingest.splat import dataset, export, mesh
from ingest.videoscan import capture, movers, run, settle, track
from ingest.videoscan.join import EDGE, edges
from ingest.videoscan.live import LIVE_DEPTH_W
from test_splat import FRAMES, GROUND_Y, make_capture, make_model_capture

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

RECALL = 0.75  # of the walker's pixels, the share found (measured: 0.78 on the hall's 12 keyframes; 0.97 before S18e)
FALSE_INTERIOR = 0.04  # of the pixels far from a silhouette, the share wrongly marked (measured: 0.0; 0.021 before)
FALSE_STILL = 0.06  # the same, of the box that stays, its silhouette's halo left out (measured: 0.0; 0.03 before)
HALO_PX = 3  # a silhouette's halo: the grown mask, and a pixel of depth that a pose's error moves it by
STAYS = (np.array([-0.25, 0.0, -7.2]), np.array([0.25, 1.7, -6.8]))  # a person who stands in the hall the whole clip


@dataclass
class Hall:
    room: hall.Room
    models: hall.Models
    folder: Path
    meta: dict
    world: track.World
    keys: np.ndarray  # the keyframes' frame numbers of the walk, at 10 a second


@pytest.fixture(scope="module")
def walked(tmp_path_factory: pytest.TempPathFactory) -> Hall:
    folder = tmp_path_factory.mktemp("hall")
    room = hall.make_room()
    hall.encode(room.frames, folder / "walk.mp4")
    models = hall.Models(room)
    meta = run.convert(
        folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None
    )
    world = track.read_world(folder / "capture")
    return Hall(room, models, folder, meta, world, np.rint(world.t * hall.FPS).astype(int))


def silhouettes(depth: np.ndarray) -> np.ndarray:
    """Where a picture's true depth steps by more than 8% from a neighbour's, and ``HALO_PX`` around it."""
    steps = np.maximum(
        np.abs(np.diff(depth, axis=0, prepend=depth[:1])), np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
    )
    return movers.grow(steps / depth > 0.08, HALO_PX)


def rates(found: np.ndarray, what: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    """For masks ``found`` (n, h, w) of pictures that see ``what`` (``hall.WALKER`` and the like) at the true depths
    ``truth``: the share of the walker's pixels found, the share of the others found among those at least ``HALO_PX``
    from a silhouette, and the same among the box that stays alone."""
    near = np.stack([silhouettes(d) for d in truth])
    walker, still = what == hall.WALKER, what == hall.STILL
    other = ~walker & ~near
    return (
        float((found & walker).sum() / max(1, walker.sum())),
        float((found & other).sum() / max(1, other.sum())),
        float((found & still & ~near).sum() / max(1, (still & ~near).sum())),
    )


def test_a_walker_who_crosses_the_hall_is_found_and_what_stays_in_it_is_not(walked: Hall) -> None:
    found = np.stack(walked.world.moving)
    recall, false, false_still = rates(found, walked.room.what[walked.keys], walked.room.depth[walked.keys])
    assert recall >= RECALL and false < FALSE_INTERIOR and false_still < FALSE_STILL, (recall, false, false_still)
    # Only the keyframes that the walker is in have much to find: before and after, the places they walk through are
    # looked into by views that saw them while they were there, which is a nearer surface and not a view through.
    walker_in = (walked.world.t > hall.WALKS[0]) & (walked.world.t < hall.WALKS[1])
    assert found[walker_in].mean() > 2 * found[~walker_in].mean()


def test_the_capture_keeps_each_keyframes_mask_and_their_share(walked: Hall) -> None:
    out = walked.folder / "capture"
    names = sorted(p.name for p in (out / "movers").iterdir())
    assert names == [p.name for p in sorted((out / "depth").iterdir())]  # a mask a keyframe, named as its depth
    assert dataset.read_maps(sorted((out / "movers").glob("*.png")), "gray", "u1").max() == 255
    assert np.unique(dataset.read_maps(sorted((out / "movers").glob("*.png")), "gray", "u1")).tolist() == [0, 255]
    again = dataset.read_movers(out, list(range(len(names))), walked.world.depth.shape[1:])
    assert again is not None and (again == walked.world.moving).all()
    assert walked.meta["movers_share"] == pytest.approx(movers.share(list(walked.world.moving)), abs=1e-4)
    assert 0 < walked.meta["movers_share"] < 0.1
    assert list(walked.meta)[-4:] == ["movers_share", "people_share", "people", "seconds"]
    assert walked.meta["people"] is None and walked.meta["people_share"] is None  # made without a person model


def test_a_person_who_stands_where_they_are_the_whole_clip_is_not_a_mover(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = np.arange(5, 80, 10)  # eight views, a second apart
    rng = np.random.default_rng(5)

    def found_on_them(walker: object) -> tuple[float, float]:
        """The share of the walker's pixels found, and of all the pixels."""
        monkeypatch.setattr(hall, "walker_at", walker)
        room = hall.make_room()
        depth = room.depth[keys] * (1 + hall.NOISE * rng.standard_normal(room.depth[keys].shape))
        scene = {"depth": depth, "K": np.tile(room.K, (len(keys), 1, 1)), "c2w": room.c2w[keys]}
        masks = np.stack(movers.movers(scene, keys / hall.FPS))
        person = room.what[keys] == hall.WALKER
        return float((masks & person).sum() / person.sum()), movers.share(list(masks))

    crossing, share_crossing = found_on_them(hall.walker_at)
    staying, share_staying = found_on_them(lambda t: np.stack(STAYS))
    assert crossing > 0.4  # (0.50 with eight views, the walker is in three of them; 0.8 before S18e)
    assert staying < 0.02  # they were there in every view: every view agrees (measured: none of their 1870 pixels)
    assert share_staying < 0.005 < share_crossing  # (0.0007 and 0.0093; 0.016 before S18e)


def tiny_scene(times: list[float], hole: tuple[slice, slice] | None = None) -> dict:
    """Three keyframes of a flat wall 6 m away, the camera 0.3 m to the right each time (a 48 x 64 map, a focal length
    of 50 px), and, in the first, a flat plate 3 m away over ``hole``: depth 3 there, or 0 (``hole`` of a pixel with no
    depth is given as ``(rows, columns, 0.0)``)."""
    depth = np.full((3, 48, 64), 6.0)
    if hole is not None:
        depth[0][hole] = 3.0
    c2w = np.tile(np.eye(4), (3, 1, 1))
    c2w[:, 0, 3] = [0.0, 0.3, 0.6]
    K = np.tile(np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]]), (3, 1, 1))
    return {"depth": depth, "K": K, "c2w": c2w, "times": np.array(times)}


PLATE = (slice(16, 28), slice(24, 40))  # 12 rows, 16 columns


def test_a_place_that_views_at_other_times_look_through_is_a_mover() -> None:
    scene = tiny_scene([0.0, 2.0, 4.0], PLATE)
    first, second, third = movers.movers(scene, scene["times"])
    assert first[PLATE].all() and first.sum() <= (12 + 2) * (16 + 2)  # the plate, and the grown rim of it
    assert second.sum() == third.sum() == 0  # the wall is where every view puts it


def test_views_that_are_less_than_the_gap_away_in_time_are_not_asked() -> None:
    near = [0.0, 0.4 * movers.MOVER_GAP_S, 0.8 * movers.MOVER_GAP_S]
    scene = tiny_scene(near, PLATE)
    assert sum(m.sum() for m in movers.movers(scene, scene["times"])) == 0  # a slow walker is still where they were
    scene = tiny_scene([0.0, movers.MOVER_GAP_S, 2 * movers.MOVER_GAP_S], PLATE)
    assert movers.movers(scene, scene["times"])[0][PLATE].all()  # at the gap itself, they are


def test_one_view_that_looks_through_is_not_enough() -> None:
    scene = tiny_scene([0.0, 2.0, 0.5], PLATE)  # only the second is far enough in time from the first
    assert movers.MOVER_MIN_VIEWS == 2
    assert movers.movers(scene, scene["times"])[0].sum() == 0


def test_a_pixel_with_no_depth_is_nothing_to_look_through() -> None:
    scene = tiny_scene([0.0, 2.0, 4.0], PLATE)
    scene["depth"][0][PLATE] = 0.0
    assert movers.movers(scene, scene["times"])[0].sum() == 0


def test_a_picture_between_the_keyframes_is_asked_against_them(walked: Hall) -> None:
    """The true camera of the picture, carried into the capture's world (it is one frame of the true one's, turned and
    moved), and the true depth with the models' noise."""
    keys, world, room = walked.keys, walked.world, walked.room
    a, b = room.c2w[keys][:, :3, 3], world.c2w[:, :3, 3]
    U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    into = np.eye(4)
    into[:3, :3], into[:3, 3] = R, b.mean(0) - R @ a.mean(0)
    rng = np.random.default_rng(3)
    smooth = settle.smooth_maps(world.scene())
    for n, walker_there in ((15, False), (33, True), (40, True), (47, True), (62, False)):
        truth = room.depth[n]
        depth = truth * (1 + hall.NOISE * rng.standard_normal(truth.shape))
        found = movers.mover_mask(
            depth, room.K, into @ room.c2w[n], n / hall.FPS, world.scene(), world.t, smooth=smooth
        )
        assert found.shape == truth.shape and found.dtype == bool  # at the track's grid: this map is under its width
        recall, false, _ = rates(found[None], room.what[n][None], truth[None])
        assert false < FALSE_INTERIOR, (n, false)
        if walker_there:
            assert recall >= RECALL, (n, recall)
        else:
            assert (room.what[n] != hall.WALKER).all() and found.mean() < 0.01


def test_the_rim_is_in_proportion_to_the_maps_width_and_a_share_is_of_all_the_pixels() -> None:
    assert movers.band(LIVE_DEPTH_W) == movers.MOVER_GROW  # the rim is MOVER_GROW pixels at LIVE_DEPTH_W columns ...
    assert movers.band(2 * LIVE_DEPTH_W) == 2 * movers.MOVER_GROW  # ... and in proportion to a wider map
    assert movers.band(1) == 1  # never none
    mask = np.zeros((9, 11), bool)
    mask[4, 5] = True
    grown = movers.grow(mask, 2)
    assert grown.sum() == 25 and grown[2:7, 3:8].all()  # a square's reach
    assert movers.grow(mask, 20).all() and mask.sum() == 1  # past the edge: the whole picture, and the mask itself kept
    assert movers.share([np.ones((2, 2), bool), np.zeros((2, 2), bool)]) == 0.5 and movers.share([]) == 0.0


def test_the_constants_say_where_they_come_from() -> None:
    source = Path(movers.__file__).read_text(encoding="utf-8")
    names = ("MOVER_GAP_S", "MOVER_SHARE", "MOVER_MIN_VIEWS", "MOVER_GROW", "MOVER_VIEWS", "MOVER_BEHIND")
    for name in (*names, "MOVER_BEHIND_M", "MOVER_REACH_M", "MOVER_OPEN", "STATIC_FALSE_MAX"):
        before = source.split(f"\n{name} = ")[0].splitlines()[-1]
        assert before.startswith("#"), name  # a comment on the lines above it
    assert 0 < movers.MOVER_SHARE <= 1 and movers.MOVER_GAP_S * 1.4 > 0.45  # a walker clears their own width in the gap


# The free-space test on a static scene (S18e): the first version marked 11.6 to 14.9 % of three static captures.

DA3_SIGMA = (0.015, 0.065)  # a pair's spread of rel, median over pairs: measured 0.019 to 0.054, less and more 20%
DA3_WITHIN = (
    0.70,
    0.90,
)  # the share of a pair's places within ``tol``: measured 0.77 to 0.80, the stand-in's seed spread
DA3_NEG_MIN = 0.05  # the share of places that a view puts further than ``tol`` behind: measured 0.051 to 0.058
SHIPPED = {  # the constants as they were before S18e
    "MOVER_VIEWS": 16, "MOVER_BEHIND": 1.0, "MOVER_BEHIND_M": 0.0, "MOVER_REACH_M": float("inf"),
}  # fmt: skip


@pytest.fixture(scope="module")
def still(tmp_path_factory: pytest.TempPathFactory) -> Hall:
    """The hall without its walker, through ``run.convert`` with depth that disagrees between views as DA3's does."""
    folder = tmp_path_factory.mktemp("still")
    saved, hall.WALKS = hall.WALKS, (100.0, 101.0)  # a walk that starts after the clip ends
    try:
        room = hall.make_room()
    finally:
        hall.WALKS = saved
    hall.encode(room.frames, folder / "walk.mp4")
    models = hall.Models(room, **hall.DA3)
    meta = run.convert(
        folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric, say=lambda _: None
    )
    world = track.read_world(folder / "capture")
    return Hall(room, models, folder, meta, world, np.rint(world.t * hall.FPS).astype(int))


def pair_spread(scene: dict, times: np.ndarray) -> tuple[float, float, float]:
    """What ``settle.sight`` sees between each keyframe and its nearest views at least ``MOVER_GAP_S`` away: the median
    of the pairs' spread (1.4826 x the median absolute deviation of ``rel``), and the shares of the places that are
    within ``tol`` and that are further than ``tol`` behind."""
    smooth = settle.smooth_maps(scene)
    sigma, within, behind, seen = [], [], [], []
    for i, t in enumerate(times):
        use = np.flatnonzero(np.abs(times - t) >= movers.MOVER_GAP_S)
        c2w = scene["c2w"][i]
        P = movers.lift(scene["depth"][i], scene["K"][i], c2w).reshape(-1, 3)
        for j in settle.nearest(scene, c2w[:3, 3], c2w[:3, 2], use, 16):
            s = settle.sight(P, scene, j, smooth)
            if s is not None and s.seen.sum() > 50:
                rel = s.rel[s.seen]
                sigma.append(1.4826 * np.median(np.abs(rel - np.median(rel))))
                within.append(np.mean(np.abs(rel) <= s.tol))
                behind.append(np.mean(rel < -s.tol))
                seen.append(len(rel))
    return float(np.median(sigma)), float(np.average(within, weights=seen)), float(np.average(behind, weights=seen))


def test_the_stand_in_disagrees_between_views_as_the_depth_model_does(still: Hall) -> None:
    sigma, within, behind = pair_spread(still.world.scene(), still.world.t)
    assert DA3_SIGMA[0] <= sigma <= DA3_SIGMA[1], sigma  # (0.016 to 0.044, by the seed)
    assert DA3_WITHIN[0] <= within <= DA3_WITHIN[1], within  # (0.84: a Gaussian's 3 sigma would be 0.997)
    assert behind >= DA3_NEG_MIN, behind  # (0.07: as many places look through as the real ones do, or more)


def test_a_static_scene_is_marked_for_at_most_the_share_the_memory_may_lose(still: Hall) -> None:
    masks = movers.movers(still.world.scene(), still.world.t)
    assert movers.share(masks) <= movers.STATIC_FALSE_MAX  # (0.007; nothing in this scene moves)
    assert still.meta["movers_share"] <= movers.STATIC_FALSE_MAX
    assert (still.room.what[still.keys] != hall.WALKER).all()


def test_the_first_version_of_the_test_marked_more_than_that_of_the_same_scene(
    still: Hall, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test that would have caught it: the constants of before S18e fail the bound on this scene."""
    for name, value in SHIPPED.items():
        monkeypatch.setattr(movers, name, value)
    monkeypatch.setattr(movers, "opened", lambda mask: mask)
    assert movers.share(movers.movers(still.world.scene(), still.world.t)) > movers.STATIC_FALSE_MAX  # (0.047)


def test_the_stand_in_without_its_errors_is_as_it_was(walked: Hall) -> None:
    models = hall.Models(walked.room)
    assert (models.scale_sd, models.patch_p) == (
        0.0,
        0.0,
    )  # off by default: the noise stream of the other tests is as before


# The memory layer: a capture made with the movers marked, and without.

BOX = ((-1.4, GROUND_Y, -15.2), (-0.2, -0.4, -13.0))  # a box on the ground the camera passes (``test_ground.BOX``)


def mark_box(folder: Path) -> list[np.ndarray]:
    """Write ``movers/`` into the model-made capture ``folder``: the pixels each keyframe has the box in (those that
    are not what the same walk sees without the box)."""
    with_box = dataset.read_maps(sorted((folder / "depth").glob("*.png")), "gray16le", "<u2")
    without = make_model_capture(folder.parent / "same-without-box")
    free = dataset.read_maps(sorted((without / "depth").glob("*.png")), "gray16le", "<u2")
    masks = list(with_box != free)
    capture.write_maps(folder / "movers", np.stack(masks).astype(np.uint8) * 255, "gray")
    return masks


def on_box(xyz: np.ndarray) -> np.ndarray:
    """Which points are on the box's sides or top (5 cm of room around them), not on the ground it stands on."""
    low, high = np.array(BOX[0]) - 0.05, np.array(BOX[1]) + 0.05
    low[1] = GROUND_Y + 0.1
    return ((xyz >= low) & (xyz <= high)).all(1)


def points_of(path: Path) -> np.ndarray:
    cloud = export.read_ply(path)
    return np.stack([cloud["x"], cloud["y"], cloud["z"]], 1).astype(float)


def test_the_training_points_leave_out_the_movers_and_a_capture_without_them_is_as_before(tmp_path: Path) -> None:
    unmarked = make_model_capture(tmp_path / "walk", box=BOX)
    assert dataset.read_movers(unmarked, [0, 1, 2], (180, 320)) is None  # no folder: no movers
    dataset.build(unmarked, tmp_path / "plain", say=lambda _: None)
    seen = on_box(points_of(tmp_path / "plain" / "lidar.ply"))
    assert seen.sum() > 100  # the box is in the points

    masks = mark_box(unmarked)
    assert sum(int(m.sum()) for m in masks) > 1000
    report = dataset.build(unmarked, tmp_path / "marked", say=lambda _: None)
    assert not on_box(points_of(tmp_path / "marked" / "lidar.ply")).any()  # no mover is a point of the memory
    assert report["check"]["ok"] is True  # and the check of the poses does not count them against it

    # Every mask empty is a capture with none: the same points, byte for byte (the LiDAR of a phone has no folder).
    capture.write_maps(unmarked / "movers", np.zeros((len(masks), 180, 320), np.uint8), "gray")
    dataset.build(unmarked, tmp_path / "empty", say=lambda _: None)
    assert (tmp_path / "empty" / "lidar.ply").read_bytes() == (tmp_path / "plain" / "lidar.ply").read_bytes()
    assert (tmp_path / "empty" / "init.ply").read_bytes() == (tmp_path / "plain" / "init.ply").read_bytes()


def test_a_scanners_far_points_leave_out_the_flying_pixels_at_depth_edges_and_its_lidar_points_are_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walk = make_capture(tmp_path / "walk")  # a scanner's: the far tier is a scanner's, a depth model's has none
    kept = dataset.build(walk, tmp_path / "with", say=lambda _: None)["init"]["far_points"]
    # No folder of movers is the same as one that says nothing moved: a phone's scan is not changed by there being a layer.
    capture.write_maps(walk / "movers", np.zeros((FRAMES, dataset.DEPTH_H, dataset.DEPTH_W), np.uint8), "gray")
    dataset.build(walk, tmp_path / "still", say=lambda _: None)
    for name in ("lidar.ply", "far.ply"):
        assert (tmp_path / "still" / name).read_bytes() == (tmp_path / "with" / name).read_bytes()
    monkeypatch.setattr(dataset, "edges", lambda depth: np.zeros(depth.shape))  # as it was: every pixel
    every = dataset.build(walk, tmp_path / "without", say=lambda _: None)["init"]["far_points"]
    assert 0 < kept < every and kept > 0.5 * every  # the recess's edges are a few pixels of the many
    assert (tmp_path / "without" / "lidar.ply").read_bytes() == (
        tmp_path / "with" / "lidar.ply"
    ).read_bytes()  # only far
    assert EDGE > 0 and edges(np.full((8, 8), 3.0)).max() == 0  # a flat surface has none


def test_the_mesh_leaves_out_the_movers_and_the_check_does_not_count_them(tmp_path: Path) -> None:
    pytest.importorskip("open3d")
    assert mesh.available()
    walk = make_model_capture(tmp_path / "walk", box=BOX)
    plain = mesh.build(walk, tmp_path / "plain.ply", say=lambda _: None)  # a PLY: Open3D reads it back
    mark_box(walk)
    marked = mesh.build(walk, tmp_path / "marked.ply", say=lambda _: None)
    assert marked["triangles"] < plain["triangles"] and marked["check"]["median_m"] < 0.08
    import open3d as o3d

    inside = lambda path: on_box(np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices)).sum()  # noqa: E731
    assert inside(tmp_path / "plain.ply") > 50 and inside(tmp_path / "marked.ply") == 0


def test_a_mesh_frame_that_saw_a_mover_has_its_mask_and_one_that_did_not_has_none(tmp_path: Path) -> None:
    from ingest.splat import frames

    walk = make_model_capture(tmp_path / "walk", box=BOX)
    plain = frames.write(walk, walk / "rgb.mp4", tmp_path / "plain", say=lambda _: None)
    assert not list((tmp_path / "plain").glob("*.mover.png"))
    assert all("mover" not in f for f in json.loads((tmp_path / "plain" / "index.json").read_text())["frames"])

    masks = mark_box(walk)
    made = frames.write(walk, walk / "rgb.mp4", tmp_path / "marked", say=lambda _: None)
    assert made["count"] == plain["count"]
    listed = json.loads((tmp_path / "marked" / "index.json").read_text())["frames"]
    with_mask = [f for f in listed if "mover" in f]
    assert 0 < len(with_mask) < len(listed)  # only the frames that saw the box
    files = sorted(p.name for p in (tmp_path / "marked").glob("*.mover.png"))
    assert files == [f["mover"] for f in with_mask]
    for k, f in enumerate(listed):
        assert f["file"] == f"{k:06d}.jpg" and (f["mover"] == f"{k:06d}.mover.png" if "mover" in f else True)
        number = round(f["t"])  # keyframes a second apart: the capture's frame number
        if "mover" in f:
            got = dataset.read_maps([tmp_path / "marked" / f["mover"]], "gray", "u1")[0]
            assert got.shape == masks[number].shape == (180, 320)  # the mover map's size, not the picture's
            assert (got == masks[number] * 255).all()
        else:
            assert not masks[number].any()
