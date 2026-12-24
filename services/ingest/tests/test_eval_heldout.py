"""``eval/videoscan/heldout.py``: the splat it draws on the processor against pictures worked out by hand and by a plain loop over
Brush's rule, its similarity against the number in Brush's own test, and what it reads of a training set and a trainer's splat."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from ingest.splat import dataset, export

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval" / "videoscan"))

import heldout  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("gcc") and shutil.which("ffmpeg")), reason="needs gcc and FFmpeg")
SIZE = (64, 48)
LENS = (60.0, 55.0, 30.0, 25.0)  # not the same both ways, nor centred
AHEAD = heldout.Camera(np.eye(4), LENS, SIZE)  # at the origin, looking along +z


def splats(centre: list, scale: list, opacity: list, colour: list, rotation: list | None = None) -> heldout.Splats:
    n = len(centre)
    base = (np.array(colour, np.float32)[:, None] - 0.5) / export.SH_C0
    turned = np.tile([1.0, 0, 0, 0], (n, 1)) if rotation is None else np.array(rotation)
    arrays = (centre, scale, turned, opacity, base)
    return heldout.Splats(*(np.ascontiguousarray(a, np.float32) for a in arrays))


def harmonics(d: np.ndarray) -> np.ndarray:
    """The nine real spherical harmonics of degree 0 to 2 along the unit ``d``, in the 3D Gaussian splatting authors' signs."""
    x, y, z = d
    one, two = 0.4886025119, 1.0925484306
    return np.array([0.2820947918, -one * y, one * z, -one * x, two * x * y, -two * y * z, 0.3153915653 * (3 * z * z - 1),
                     -two * x * z, two / 2 * (x * x - y * y)])  # fmt: skip


def by_hand(s: heldout.Splats, camera: heldout.Camera) -> tuple[np.ndarray, np.ndarray]:
    """The picture by a plain loop over the splats, nearest first, in double precision: each splat's covariance through the
    perspective's derivative, 0.3 added along the axes, its opacity cut under 1/255."""
    (w, h), (fx, fy, cx, cy) = camera.size, camera.lens
    w2c = np.linalg.inv(camera.c2w)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rgb, light = np.zeros((h, w, 3)), np.ones((h, w))
    cam = s.centre.astype(float) @ w2c[:3, :3].T + w2c[:3, 3]
    for i in np.argsort(cam[:, 2]):
        x, y, z = cam[i]
        if z < 0.01:
            continue
        a, b, c, d = s.rotation[i].astype(float) / np.linalg.norm(s.rotation[i].astype(float))
        R = np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
                      [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                      [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])  # fmt: skip
        p = np.clip(
            [x / z, y / z], [(-0.15 * w - cx) / fx, (-0.15 * h - cy) / fy], [(1.15 * w - cx) / fx, (1.15 * h - cy) / fy]
        )
        J = np.array([[fx / z, 0, -fx / z * p[0]], [0, fy / z, -fy / z * p[1]]]) @ w2c[:3, :3] @ R @ np.diag(s.scale[i])
        inverse = np.linalg.inv(J @ J.T + 0.3 * np.eye(2))
        off = np.stack([u - (fx * x / z + cx), v - (fy * y / z + cy)], -1)
        alpha = np.minimum(s.opacity[i] * np.exp(-0.5 * np.einsum("...i,ij,...j", off, inverse, off)), 0.999)
        alpha[alpha < 1 / 255] = 0
        way = s.centre[i] - camera.c2w[:3, 3]
        colour = 0.5 + harmonics(way / np.linalg.norm(way))[: s.harmonics.shape[1]] @ s.harmonics[i]
        rgb += np.maximum(colour, 0) * (alpha * light)[..., None]
        light *= 1 - alpha
    return np.clip(rgb, 0, 1), 1 - light


def test_one_round_splat_is_a_gaussian_where_it_should_be_and_as_wide_as_it_should_be() -> None:
    drawn, alpha = heldout.draw(splats([[0.0, 0.0, 2.0]], [[0.1] * 3], [0.8], [[1.0, 0.5, 0.0]]), AHEAD)
    across, down = (60 * 0.1 / 2) ** 2 + 0.3, (55 * 0.1 / 2) ** 2 + 0.3  # px squared
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5 - 30, np.arange(SIZE[1]) + 0.5 - 25)
    expected = 0.8 * np.exp(-0.5 * (u**2 / across + v**2 / down))
    expected[expected < 1 / 255] = 0
    assert np.abs(alpha - expected).max() < 1e-5
    assert np.abs(drawn - expected[..., None] * [1.0, 0.5, 0.0]).max() < 1e-5


def test_the_nearer_splat_hides_the_further_whatever_their_order_in_the_file() -> None:
    red, blue = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    for z in ([1.0, 3.0], [3.0, 1.0]):
        two = splats([[0, 0, z[0]], [0, 0, z[1]]], [[0.5] * 3] * 2, [0.9, 0.9], [red, blue])
        middle = heldout.draw(two, AHEAD)[0][25, 30]
        near, far = (0, 2) if z[0] < z[1] else (2, 0)
        assert middle[near] == pytest.approx(0.9, abs=2e-3) and middle[far] == pytest.approx(0.09, abs=2e-3)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_a_crowd_of_splats_is_drawn_as_a_plain_loop_over_the_rule_draws_it(degree: int) -> None:
    rng = np.random.default_rng(degree)
    n, count, a = 80, (degree + 1) ** 2, 0.3
    c2w = np.eye(4)
    c2w[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    c2w[:3, 3] = [2.0, -1.0, 1.5]
    z = rng.uniform(0.5, 6, n)
    before = np.stack([rng.uniform(-0.6, 0.6, n) * z, rng.uniform(-0.5, 0.5, n) * z, z], 1)  # the camera
    crowd = heldout.Splats(before @ c2w[:3, :3].T + c2w[:3, 3], np.exp(rng.uniform(-4, -1, (n, 3))), rng.standard_normal((n, 4)),
                           rng.uniform(0.05, 0.98, n), rng.normal(0, 0.4, (n, count, 3)))  # fmt: skip
    camera = heldout.Camera(c2w, LENS, SIZE)
    (drawn, alpha), (true, taken) = heldout.draw(crowd, camera), by_hand(crowd, camera)
    assert alpha.mean() > 0.3  # there is something to see
    assert np.abs(alpha - taken).max() < 2e-3 and np.abs(drawn - true).max() < 5e-3


def test_what_a_splat_gives_a_picture_is_its_most_light_and_unseen_ones_are_unsupported() -> None:
    row = splats(
        [[0, 0, 1], [0, 0, 3], [0, 0, -2]], [[2.0] * 3, [0.1] * 3, [0.1] * 3], [0.99, 0.9, 0.9], [[1, 1, 1]] * 3
    )
    weight = np.zeros(3, np.float32)
    heldout.draw(row, AHEAD, weight)
    assert weight[0] == pytest.approx(0.99, abs=1e-3) and weight[1] < 0.02 and weight[2] == 0
    frame = {"transform_matrix": dataset.MIRROR.tolist(), "fl_x": 60, "fl_y": 55, "cx": 30, "cy": 25, "w": 64, "h": 48}
    assert heldout.camera_of(frame).c2w.tolist() == np.eye(4).tolist()
    assert heldout.supported(row, [frame, frame], 2).tolist() == [True, False, False]


def test_the_similarity_is_the_one_brushs_own_test_expects() -> None:
    wave = lambda s, o: ((np.sin(np.arange(30 * 50 * 3) * s + o) + 1) / 2).reshape(30, 50, 3)  # noqa: E731
    found = heldout.ssim(wave(0.12, 0.5), wave(0.53, 2.0)).mean()
    assert found == pytest.approx(0.078679755, abs=1e-6)  # crates/brush-train/src/ssim.rs, ``test_ssim``
    same = wave(0.12, 0.5)
    assert heldout.ssim(same, same).min() > 1 - 1e-9


def test_a_trainers_ply_is_read_with_its_harmonics_and_the_viewers_splat_with_its_base_colour(tmp_path: Path) -> None:
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1",
             "f_dc_2", *(f"f_rest_{k}" for k in range(9))]  # fmt: skip
    data = np.zeros(2, [(n, "<f4") for n in names])
    data["z"], data["rot_0"], data["scale_0"], data["scale_1"], data["scale_2"] = [2, 3], 1, -2, -2, -2
    data["f_dc_0"] = 1.0
    data["f_rest_4"] = 0.7  # the second of green's three
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n" + "".join(
        f"property float {n}\n" for n in names
    )
    (tmp_path / "splat.ply").write_bytes((header + "end_header\n").encode() + data.tobytes())
    read = heldout.read_splats(tmp_path / "splat.ply")
    assert read.degree == 1 and read.harmonics[0, 2].tolist() == pytest.approx([0, 0.7, 0])
    assert read.opacity.tolist() == [0.5, 0.5] and read.scale[0].tolist() == pytest.approx([np.exp(-2)] * 3)
    export.splat_from_gaussians(tmp_path / "splat.ply", tmp_path / "scene.splat")
    shown = heldout.read_splats(tmp_path / "scene.splat")
    assert shown.degree == 0 and shown.opacity.tolist() == pytest.approx([0.5, 0.5], abs=0.01)
    base = heldout.Splats(read.centre, read.scale, read.rotation, read.opacity, read.harmonics[:, :1])
    assert np.abs(heldout.draw(shown, AHEAD)[0] - heldout.draw(base, AHEAD)[0]).max() < 0.02


def test_a_sets_held_out_pictures_are_scored_whole_and_without_what_their_masks_leave_out(tmp_path: Path) -> None:
    from PIL import Image

    folder = tmp_path / "set"
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir()
    wall = splats([[0, 0, 5]], [[50.0, 50.0, 0.01]], [0.9999], [[0.5, 0.5, 0.5]])
    drawn = np.round(heldout.draw(wall, AHEAD)[0] * 255).astype(np.uint8)
    picture = drawn.copy()
    picture[:, :16] = 255  # a person in a quarter of it, whom the mask leaves out
    left_out = np.zeros(picture.shape[:2], bool)
    left_out[:, :16] = True
    frames = []
    for k in range(6):
        Image.fromarray(picture).save(folder / "images" / f"{k:05d}.jpg", quality=100, subsampling=0)
        dataset.write_mask(folder / "masks" / f"{k:05d}.png", left_out)
        frames.append({"file_path": f"images/{k:05d}.jpg", "transform_matrix": dataset.MIRROR.tolist(), "w": 64, "h": 48,
                       "fl_x": 60, "fl_y": 55, "cx": 30, "cy": 25, "t": float(k)})  # fmt: skip
    (folder / "transforms.json").write_text(json.dumps({"frames": frames}))
    trained, held = heldout.split(folder, 5)
    assert [f["t"] for f in held] == [0, 5] and [f["t"] for f in trained] == [1, 2, 3, 4]
    found = heldout.held_out(wall, folder, held)
    assert found["psnr"] < 13 and found["psnr_people_free"] > 35 and found["views"] == 2
    (folder / dataset.HELD_OUT).write_text(json.dumps({"frames": frames[:1]}))
    assert [len(x) for x in heldout.split(folder, 5)] == [
        6,
        1,
    ]  # Brush's rule: that file's frames, and all of the set's
