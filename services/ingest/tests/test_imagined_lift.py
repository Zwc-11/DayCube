"""What the model painted written back into the moment (``ingest.imagined.lift``): the painted pixels whose ray met the
mesh become points, one a voxel, and those whose ray met none are placed by the depth models; real pixels do not. The
painted frames are kept as views for the training. The painter's output is made by hand (the painted colours are the
request's own source pictures with a mark) and the depth models are a stand-in that answers the room's true depth, so no
model runs."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import imagined_room as room
import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.imagined import anchors, lift, request
from ingest.splat import dataset
from ingest.vault import Vault, read_json

SMALL, FEW = (96, 54), 3
PAINT = (250, 120, 20)  # the colour the stand-in painter gives every pixel it paints
VOXEL_M = 0.25  # coarse, so that many pixels share a voxel


@pytest.fixture
def moment(vault: Vault) -> Path:
    """The box room as a scan moment of the vault."""
    path = vault.root / DAY / "moments" / "mo_room"
    room.make_moment(path)
    return path


@pytest.fixture
def asked(moment: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A request folder of the box room, painted: ``painted.npy`` is ``src.npy`` with ``PAINT`` where the mask is,
    and ``run.json`` and ``filled.mp4`` are what the painter leaves."""
    monkeypatch.setattr(request, "SIZE", SMALL)
    monkeypatch.setattr(request, "FRAMES", FEW)
    folder = tmp_path / "request"
    request.make(moment, folder)  # with its cameras (contract C1), which the views keep and the lift reads
    src, mask = np.load(folder / "src.npy"), np.load(folder / "mask.npy")
    painted = np.where(mask[..., None], np.array(PAINT, np.uint8), src)
    np.save(folder / "painted.npy", painted)
    (folder / "run.json").write_text(
        json.dumps({"model": "tiny", "steps": 30, "seconds": 12.5, "painted_share": round(float(mask.mean()), 3)})
    )
    (folder / "filled.mp4").write_bytes(b"not a video, a stand-in")
    return folder


def voxels(points: np.ndarray) -> set[tuple[int, int, int]]:
    return {tuple(cell) for cell in np.floor(points / VOXEL_M).astype(int).tolist()}


def test_a_record_is_sixteen_bytes_little_endian() -> None:
    assert lift.RECORD.itemsize == 16
    one = np.zeros(1, lift.RECORD)
    one["xyz"], one["rgb"] = [1.5, -2.0, 3.25], [10, 20, 30]
    raw = one.tobytes()
    assert (
        raw[:12] == np.array([1.5, -2.0, 3.25], "<f4").tobytes() and raw[12:15] == bytes([10, 20, 30]) and raw[15] == 0
    )
    assert "little-endian" in lift.LAYOUT and "16 bytes" in lift.LAYOUT


def test_pixels_in_one_voxel_merge_into_their_mean_and_the_others_stay_apart() -> None:
    points = np.array([[0.01, 0.02, 0.03], [0.03, 0.04, 0.05], [0.9, 0.9, 0.9], [-0.3, 0.1, 0.1]], np.float32)
    colours = np.array([[10, 20, 30], [11, 21, 32], [200, 0, 0], [5, 5, 5]], np.uint8)
    records, counts = lift.merge(points, colours, 0.1)
    assert len(records) == 3 and sorted(counts.tolist()) == [1, 1, 2]
    pair = records[counts == 2][0]
    assert np.allclose(pair["xyz"], [0.02, 0.03, 0.04]) and pair["rgb"].tolist() == [10, 20, 31]  # 10.5 rounds to even
    assert records["pad"].tolist() == [0, 0, 0]
    for alone in ([0.9, 0.9, 0.9], [-0.3, 0.1, 0.1]):
        assert np.isclose(records["xyz"], alone, atol=1e-6).all(1).sum() == 1


def test_a_voxel_is_the_floor_of_the_position_so_negative_places_do_not_share_with_positive_ones() -> None:
    points = np.array([[-0.01, 0, 0], [0.01, 0, 0]], np.float32)
    records, counts = lift.merge(points, np.zeros((2, 3), np.uint8), 0.1)
    assert len(records) == 2 and counts.tolist() == [1, 1]


def test_the_painted_points_are_the_masked_pixels_whose_ray_met_the_mesh(asked: Path) -> None:
    points, colours = lift.painted_points(asked)
    mask, hits = np.load(asked / "mask.npy"), np.load(asked / "hits.npy")
    met = mask & ~np.isnan(hits).any(-1)
    assert met.any() and (mask & ~met).any() and (~mask).any()  # the box room has all three kinds of pixel
    assert len(points) == len(colours) == int(met.sum())
    assert np.isfinite(points).all()
    assert (colours == PAINT).all()
    assert np.array_equal(points, hits[met])


def test_nothing_real_becomes_a_point_and_a_ray_that_met_nothing_makes_none(
    asked: Path, moment: Path, vault: Vault
) -> None:
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    records = np.frombuffer((moment / "imagined" / "points.bin").read_bytes(), lift.RECORD)
    mask, hits = np.load(asked / "mask.npy"), np.load(asked / "hits.npy")
    hit = ~np.isnan(hits).any(-1)
    painted, real = voxels(hits[mask & hit]), voxels(hits[~mask & hit])
    cells = voxels(records["xyz"])
    assert len(records) == info["points"] == len(cells)  # one point a voxel
    assert (records["rgb"] == PAINT).all()
    assert not (real - painted) & cells  # a voxel only real pixels met has no point: real wins
    assert cells == painted  # and every voxel a painted pixel met has one (a mean stays inside its voxel)
    assert info["pixels"] == int((mask & hit).sum())
    assert (~hit).any() and info["pixels"] < int(mask.sum())  # the pixels that met nothing are in the clip alone


def test_a_point_lies_on_the_room(asked: Path, moment: Path, vault: Vault) -> None:
    lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    xyz = np.frombuffer((moment / "imagined" / "points.bin").read_bytes(), lift.RECORD)["xyz"]
    assert (xyz >= np.array(room.LOW) - VOXEL_M).all() and (xyz <= np.array(room.HIGH) + VOXEL_M).all()


def test_the_moment_gets_the_points_the_clip_and_what_was_made(asked: Path, moment: Path, vault: Vault) -> None:
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M, preempted=2)
    made = sorted(p.name for p in (moment / "imagined").iterdir())
    assert made == ["chase.mp4", "imagined.json", "points.bin", lift.VIEWS]
    assert (moment / "imagined" / "chase.mp4").read_bytes() == (asked / "filled.mp4").read_bytes()
    assert (moment / "imagined" / "points.bin").stat().st_size == 16 * info["points"]
    assert json.loads((moment / "imagined" / "imagined.json").read_text()) == info
    assert info["model"] == "tiny" and info["steps"] == 30 and info["seconds"] == 12.5 and info["voxel_m"] == VOXEL_M
    assert info["real_share"] == pytest.approx(json.loads((asked / "request.json").read_text())["real_share"])
    assert info["painted_share"] == pytest.approx(1 - info["real_share"], abs=2e-3)
    assert info["preempted"] == 2 and info["layout"] == lift.LAYOUT
    assert info["views"] == FEW and info["lifted"]["not"] == "the depth models are not ready"  # the cameras are read
    scene = json.loads((moment / "scene.json").read_text())
    assert scene["imagined"] == {
        "points": "imagined/points.bin",
        "chase": "imagined/chase.mp4",
        "painted_share": info["painted_share"],
    }
    assert scene["mesh"]["status"] == "made" and scene["splat"]["status"] == "lidar"  # the rest is as it was


def test_a_painting_that_was_not_stopped_says_nothing_of_it(asked: Path, moment: Path, vault: Vault) -> None:
    assert "preempted" not in lift.write(vault, moment, asked, voxel_m=VOXEL_M)


def test_a_second_painting_replaces_the_first_and_leaves_nothing_behind(
    asked: Path, moment: Path, vault: Vault
) -> None:
    (moment / "imagined").mkdir()
    (moment / "imagined" / "old.txt").write_text("from a painting before")
    (moment / ".imagined.new").mkdir()
    (moment / ".imagined.new" / "half.bin").write_bytes(b"from a run that was killed")
    lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    assert not (moment / "imagined" / "old.txt").exists() and not (moment / ".imagined.new").exists()
    assert (moment / "imagined" / "points.bin").exists()


def test_a_clip_with_nothing_the_mesh_met_is_kept_with_no_points(asked: Path, moment: Path, vault: Vault) -> None:
    np.save(asked / "hits.npy", np.full_like(np.load(asked / "hits.npy"), np.nan))
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    assert info["points"] == 0 and info["pixels"] == 0
    assert (moment / "imagined" / "points.bin").read_bytes() == b""
    assert (moment / "imagined" / "chase.mp4").exists()
    assert json.loads((moment / "scene.json").read_text())["imagined"]["points"] == "imagined/points.bin"


def test_the_moment_endpoint_gives_the_viewer_the_points_and_the_clip_or_null(
    asked: Path, moment: Path, vault: Vault, client: TestClient
) -> None:
    for name in ("meta.json", "transcript.json"):  # what a moment is opened with besides its scene
        shutil.copyfile(moment.parent / "mo_001" / name, moment / name)

    def opened() -> dict:
        response = client.get(f"/moment/{moment.name}?date={DAY}")
        assert response.status_code == 200, response.text
        return response.json()

    assert opened()["imagined"] is None  # a moment nothing was painted for
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    seen = opened()["imagined"]
    assert seen == {
        "points": "imagined/points.bin", "count": info["points"], "voxel_m": VOXEL_M, "chase": "imagined/chase.mp4",
        "painted_share": info["painted_share"], "made": info["made"],
    }  # fmt: skip
    # The names are in the moment's folder, as ``scene.json`` has them: the client makes each the URL of the vault's file,
    # which serves it with the media headers the vault's other files have.
    base = f"/vault/{DAY}/moments/{moment.name}"
    points, clip = client.get(f"{base}/{seen['points']}"), client.get(f"{base}/{seen['chase']}")
    assert (points.status_code, points.headers["content-type"]) == (200, "application/octet-stream")
    assert len(points.content) == 16 * seen["count"] > 0
    assert np.frombuffer(points.content, lift.RECORD)["rgb"].tolist()[0] == list(PAINT)
    assert (clip.status_code, clip.headers["content-type"]) == (200, "video/mp4")
    assert clip.content == b"not a video, a stand-in"
    # A scene that lists files that are not there, or an imagined.json that does not parse, leaves the moment openable.
    (moment / "imagined" / "imagined.json").write_text("{torn")
    assert opened()["imagined"] is None
    (moment / "imagined" / "imagined.json").unlink()
    assert opened()["imagined"] is None


def test_a_moment_forgotten_or_imported_again_treats_the_painting_like_the_rest_of_what_was_made_from_it() -> None:
    from ingest import forget
    from ingest.phone import importer

    assert "imagined" in forget.DERIVED  # vault/derived/imagined/<date>/<moment> goes with the recording
    assert "imagined" in importer.KEPT_FILES and "imagined" in importer.KEPT_SCENE


def test_the_files_of_a_painting_are_written_from_arrays_alone(tmp_path: Path, vault: Vault) -> None:
    """The layout of ``imagined/`` from a hand-made request, so that it is checked without Open3D."""
    moment, folder = tmp_path / "mo", tmp_path / "request"
    moment.mkdir()
    folder.mkdir()
    (moment / "scene.json").write_text(json.dumps({"kind": "camera-path"}))
    mask = np.zeros((1, 2, 2), bool)
    mask[0, 0] = True  # two painted pixels, in one voxel
    hits = np.full((1, 2, 2, 3), np.nan, np.float32)
    hits[0, 0] = [[0.01, 0.01, 0.01], [0.03, 0.03, 0.03]]
    np.save(folder / "mask.npy", mask)
    np.save(folder / "hits.npy", hits)
    np.save(folder / "painted.npy", np.full((1, 2, 2, 3), PAINT, np.uint8))
    (folder / "request.json").write_text(json.dumps({"real_share": 0.5}))
    (folder / "run.json").write_text(json.dumps({"model": "m", "steps": 1, "seconds": 1.0, "painted_share": 0.5}))
    (folder / "filled.mp4").write_bytes(b"clip")
    info = lift.write(vault, moment, folder, voxel_m=0.25)
    records = np.frombuffer((moment / "imagined" / "points.bin").read_bytes(), lift.RECORD)
    assert (info["points"], info["pixels"], len(records)) == (1, 2, 1)
    # a request with no cameras (made before they were written): no views to train on, nothing placed by the models
    assert info["views"] == 0 and not (moment / "imagined" / "views").exists() and info["lifted"]["not"]
    assert np.allclose(records["xyz"][0], 0.02) and records["rgb"][0].tolist() == list(PAINT)
    assert json.loads((moment / "scene.json").read_text())["imagined"]["chase"] == "imagined/chase.mp4"


# The views kept for the training.


def test_the_painted_frames_are_kept_unbadged_with_their_masks_and_cameras_for_the_training(
    asked: Path, moment: Path, vault: Vault
) -> None:
    lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    views = moment / "imagined" / lift.VIEWS
    expected = ["cameras.json"] + [f"{k:05d}.{e}" for k in range(FEW) for e in ("jpg", "png")]
    assert sorted(p.name for p in views.iterdir()) == sorted(expected)
    assert read_json(views / "cameras.json") == read_json(asked / "request.json")["cameras"]
    painted, mask = np.load(asked / "painted.npy"), np.load(asked / "mask.npy")
    w, h = SMALL
    masks = dataset.read_maps([views / f"{k:05d}.png" for k in range(FEW)], "gray", "u1")
    assert (masks == np.where(mask, 255, 0)).all()  # Brush's polarity: 255 is learned, the painted pixels alone
    pictures = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(views / "%05d.jpg"), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    got = np.frombuffer(pictures, np.uint8).reshape(FEW, h, w, 3).astype(int)
    assert np.median(np.abs(got - painted)) <= 3  # the painted frames as JPEG (no badge drawn on them)


# The painted pixels that met no mesh, placed by the depth models.

CEILING_M = room.HIGH[1]  # the room is open at the top; the stand-in's depth sees a ceiling there
SCALE = 0.5  # the stand-in's depth is the true depth times this: the lift does not know it


def true_depth(cameras: dict, k: int, fine: int) -> np.ndarray:
    """The room's depth along camera ``k``'s look, with a ceiling, at ``fine`` times the picture's size (a model's map is finer
    than the tests' 96 x 54 picture, and its silhouettes are found at its own size): each pixel's ray to the first wall it
    leaves the box by. An odd ``fine`` puts a pixel's centre on the centre of the picture's pixel that holds it."""
    (w, h), K = cameras["size"], np.array(cameras["K"]) * [[fine], [fine], [1]]
    c2w = dataset.imagined_cameras(cameras)[k] @ dataset.MIRROR  # OpenCV's
    u, v = np.meshgrid(np.arange(w * fine) + 0.5, np.arange(h * fine) + 0.5)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ c2w[:3, :3].T
    eye, low, high = c2w[:3, 3], np.array(room.LOW), np.array(room.HIGH)
    with np.errstate(divide="ignore"):
        leave = np.where(rays > 0, (high - eye) / rays, np.where(rays < 0, (low - eye) / rays, np.inf))
    return leave.min(-1)


class Models:
    """The depth worker's metric model, as a stand-in: for a painted frame it answers the room's true depth (``true_depth``)
    times ``SCALE``, at ``fine`` times the picture's size, with ``sky`` as given; ``fails`` raises as a stopped worker does."""

    def __init__(self, asked: Path, *, sky: float = 0.0, fine: int = 5, fails: bool = False) -> None:
        self.cameras = json.loads((asked / "request.json").read_text())["cameras"]
        self.frames = {frame.tobytes(): k for k, frame in enumerate(np.load(asked / "painted.npy"))}
        self.sky, self.fine, self.fails, self.asked = sky, fine, fails, 0

    def status(self) -> dict:
        return {"state": "ready", "device": "Stand-in GPU"}

    def metric(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        self.asked += 1
        if self.fails:
            raise RuntimeError("The depth models stopped")
        depth = true_depth(self.cameras, self.frames[pictures[0].tobytes()], self.fine) * SCALE
        return {"depth": depth[None].astype(np.float32), "sky": np.full((1, *depth.shape), self.sky, np.float32)}


def unmet(asked: Path) -> np.ndarray:
    return np.load(asked / "mask.npy") & np.isnan(np.load(asked / "hits.npy")).any(-1)


def test_a_painted_pixel_that_met_no_mesh_is_placed_by_the_depth_scaled_to_the_mesh(asked: Path, moment: Path) -> None:
    models = Models(asked)
    points, colours, done = lift.depth_lift(asked, models, dataset.FAR_DEPTH_M, lambda: False)
    assert unmet(asked).any() and done["frames"] == models.asked == FEW and done["skipped"] == 0
    assert len(points) == done["pixels"] > 0.9 * unmet(asked).sum()  # the ceiling is near, and none of it is sky
    assert np.abs(points[:, 1] - CEILING_M).max() < 1e-3  # on the ceiling: the scale the mesh gave was the stand-in's
    assert (colours == PAINT).all()
    coarse = lift.depth_lift(asked, Models(asked, fine=2), dataset.FAR_DEPTH_M, lambda: False)[0]  # pixels out of line
    assert np.median(np.abs(coarse[:, 1] - CEILING_M)) < 0.05


def test_the_lifted_points_join_the_points_of_the_mesh(asked: Path, moment: Path, vault: Vault) -> None:
    alone = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    both = lift.write(vault, moment, asked, voxel_m=VOXEL_M, depth=Models(asked))  # type: ignore[arg-type]
    assert both["lifted"]["pixels"] > 0.9 * unmet(asked).sum()
    assert both["pixels"] == alone["pixels"] + both["lifted"]["pixels"] and both["points"] > alone["points"]
    xyz = np.frombuffer((moment / "imagined" / "points.bin").read_bytes(), lift.RECORD)["xyz"]
    assert (xyz[:, 1] > CEILING_M - VOXEL_M).any()  # points at the ceiling, which the mesh does not have


def test_sky_far_haze_and_a_frame_that_sees_too_little_of_the_mesh_are_not_lifted(
    asked: Path, moment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lifted(**options: Any) -> dict:
        return lift.depth_lift(asked, Models(asked, **options), dataset.FAR_DEPTH_M, lambda: False)[2]

    assert lifted(sky=1.0)["pixels"] == 0  # the model's sky
    points, _, done = lift.depth_lift(asked, Models(asked), 3.0, lambda: False)  # none past 3 m along a camera's look
    cameras = json.loads((asked / "request.json").read_text())["cameras"]
    eyes = dataset.imagined_cameras(cameras)[:, :3, 3]
    assert 0 < done["pixels"] < 0.9 * unmet(asked).sum() and done["reach_m"] == 3.0
    corner = math.hypot(1, *(np.array(request.SIZE) / 2 / cameras["K"][1][1]))  # a corner's ray, a metre deep
    assert np.linalg.norm(points[:, None] - eyes[None], axis=-1).min(1).max() <= 3.0 * corner
    monkeypatch.setattr(lift, "MIN_HIT_SHARE", 1.01)  # more of the frame than there is
    assert lifted() == {"frames": 0, "skipped": FEW, "pixels": 0, "reach_m": dataset.FAR_DEPTH_M}


def test_a_drop_or_models_that_stop_end_the_lift_and_keep_the_painting(asked: Path, moment: Path, vault: Vault) -> None:
    stops = iter([False, True])  # a video is dropped after the first frame
    _, _, done = lift.depth_lift(asked, Models(asked), dataset.FAR_DEPTH_M, lambda: next(stops, True))
    assert done["frames"] == 1 and done["stopped"] is True
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M, depth=Models(asked, fails=True))  # type: ignore[arg-type]
    assert info["lifted"]["error"] == "The depth models stopped" and info["points"] > 0 and info["views"] == FEW


def test_the_points_are_merged_coarser_where_they_are_too_many(
    asked: Path, moment: Path, vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    fine = lift.write(vault, moment, asked, voxel_m=0.05)
    monkeypatch.setattr(lift, "MOST_POINTS", fine["points"] // 4)
    coarse = lift.write(vault, moment, asked, voxel_m=0.05)
    assert coarse["points"] <= fine["points"] // 4 and coarse["voxel_m"] > 0.05 and coarse["pixels"] == fine["pixels"]


def test_cameras_in_another_convention_keep_the_views_and_lift_nothing(asked: Path, moment: Path, vault: Vault) -> None:
    asked_json = json.loads((asked / "request.json").read_text())
    asked_json["cameras"]["convention"] = "opengl"
    (asked / "request.json").write_text(json.dumps(asked_json))
    info = lift.write(vault, moment, asked, voxel_m=VOXEL_M, depth=Models(asked))  # type: ignore[arg-type]
    assert info["views"] == FEW and info["lifted"] == {"frames": 0, "pixels": 0,
                                                       "not": "the painted views' cameras.convention is 'opengl', not 'opencv'"}  # fmt: skip


def test_the_views_near_a_photograph_are_left_out_so_that_one_lens_is_every_views(
    moment: Path, vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clip with anchors has views with a lens of their own: ``views/cameras.json`` keeps contract C1 (one ``K``) with the
    others alone, and the depth models' points are lifted through each view's own lens."""
    monkeypatch.setattr(request, "SIZE", SMALL)
    monkeypatch.setattr(request, "FRAMES", 5)
    monkeypatch.setattr(anchors, "EASE", 2)
    folder = tmp_path / "anchored"
    asked = request.make(moment, folder, repair=request.Repair(anchors=True))["cameras"]
    src, mask = np.load(folder / "src.npy"), np.load(folder / "mask.npy")
    painted = np.where(mask[..., None], np.array(PAINT, np.uint8), src)
    np.save(folder / "painted.npy", painted)
    (folder / "run.json").write_text(json.dumps({"model": "tiny", "steps": 4, "seconds": 1.0, "painted_share": 0.5}))
    (folder / "filled.mp4").write_bytes(b"a stand-in")
    assert lift.write(vault, moment, folder, voxel_m=VOXEL_M)["views"] == 1  # of five, two ease at either end
    views = moment / "imagined" / lift.VIEWS
    kept = read_json(views / "cameras.json")
    assert "focal" not in kept and kept["K"] == asked["K"] and kept["c2w"] == [asked["c2w"][2]]
    assert kept["t"] == [asked["t"][2]] and sorted(p.name for p in views.iterdir()) == [
        "00000.jpg",
        "00000.png",
        "cameras.json",
    ]
    assert np.array_equal(dataset.imagined_cameras(kept) @ dataset.MIRROR, np.array([asked["c2w"][2]]))
    lenses = lift.lenses(asked)
    assert lenses[:, 0, 0].tolist() == asked["focal"] and np.allclose(lenses[2], asked["K"])


def test_a_real_pixel_that_was_painted_again_is_neither_a_point_nor_learned(
    asked: Path, moment: Path, vault: Vault
) -> None:
    """The painter repaints real pixels it does not trust (``request.Repair.keep``); real wins here all the same: they are not in
    the mask, so they make no point and their pixel of the training's mask is 0."""
    before = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    painted, mask = np.load(asked / "painted.npy"), np.load(asked / "mask.npy")
    painted[~mask] = (1, 2, 3)  # every real pixel painted again
    np.save(asked / "painted.npy", painted)
    after = lift.write(vault, moment, asked, voxel_m=VOXEL_M)
    assert after["points"] == before["points"]
    records = np.frombuffer((moment / "imagined" / "points.bin").read_bytes(), lift.RECORD)
    assert (records["rgb"] == PAINT).all()
