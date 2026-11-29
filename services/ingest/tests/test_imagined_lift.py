"""What the model painted written back into the moment (``ingest.imagined.lift``): the painted pixels whose ray met the
mesh become points, one a voxel; real pixels and pixels that met nothing do not. The painter's output is made by hand
(the painted colours are the request's own source pictures with a mark), so no model runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import imagined_room as room
import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.imagined import lift, request
from ingest.vault import Vault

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
    request.make(moment, folder)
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
    assert sorted(p.name for p in (moment / "imagined").iterdir()) == ["chase.mp4", "imagined.json", "points.bin"]
    assert (moment / "imagined" / "chase.mp4").read_bytes() == (asked / "filled.mp4").read_bytes()
    assert (moment / "imagined" / "points.bin").stat().st_size == 16 * info["points"]
    assert json.loads((moment / "imagined" / "imagined.json").read_text()) == info
    assert info["model"] == "tiny" and info["steps"] == 30 and info["seconds"] == 12.5 and info["voxel_m"] == VOXEL_M
    assert info["real_share"] == pytest.approx(json.loads((asked / "request.json").read_text())["real_share"])
    assert info["painted_share"] == pytest.approx(1 - info["real_share"], abs=2e-3)
    assert info["preempted"] == 2 and info["layout"] == lift.LAYOUT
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
    assert np.allclose(records["xyz"][0], 0.02) and records["rgb"][0].tolist() == list(PAINT)
    assert json.loads((moment / "scene.json").read_text())["imagined"]["chase"] == "imagined/chase.mp4"
