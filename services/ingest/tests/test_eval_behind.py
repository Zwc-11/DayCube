"""The scorer of the simulated walk (``eval/videoscan/behind.py``) and the drawing it uses (``ingest.splat.anyview``), on
what runs without Blender, a depth model or a rendered walk. Not covered: ``town.py`` itself."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from ingest.splat import anyview
from PIL import Image

sys.path.insert(0, str(PROJECT_ROOT / "eval/videoscan"))

import behind  # noqa: E402


def rotation_about(axis: list[float], degrees: float) -> np.ndarray:
    """Rodrigues' formula."""
    k = np.array(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * cross @ cross


def test_seen_fit_recovers_a_scale_a_turn_and_a_shift_through_outliers() -> None:
    rng = np.random.default_rng(3)
    true = rng.normal(size=(600, 3)) * 5
    R, s, t = rotation_about([1, 2, 3], 40), 1.3, np.array([3.0, -2.0, 5.0])
    twins = s * true @ R.T + t + rng.normal(size=true.shape) * 0.01
    far = rng.choice(len(true), 90, replace=False)  # a depth edge or the far background: 15% of the points
    twins[far] += rng.normal(size=(90, 3)) * 3

    (got_s, got_R, got_t), keep = behind.fit_seen(true, twins)

    assert got_s == pytest.approx(s, abs=1e-3)
    assert np.abs(got_R - R).max() < 1e-3
    assert got_t == pytest.approx(t, abs=2e-2)
    assert not keep[far].any()


def picture(rng: np.random.Generator) -> Image.Image:
    """A smooth random 640 x 360 picture: each is far from the others at the matching's size."""
    small = rng.integers(0, 255, (9, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((640, 360), Image.Resampling.BICUBIC)


def coded(image: Image.Image) -> np.ndarray:
    """The picture as a video's coding would return it: blurred by compression."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=40)
    return np.asarray(Image.open(buffer).convert("RGB"))


def test_match_frames_finds_the_picture_each_keyframe_was_cut_from() -> None:
    rng = np.random.default_rng(5)
    walk = [picture(rng) for _ in range(12)]
    thumbnails = np.stack([behind.thumbnail(p) for p in walk])
    keyframes = [1, 4, 5, 9, 11]

    assert behind.match_frames(thumbnails, [coded(walk[k]) for k in keyframes]) == keyframes
    with pytest.raises(ValueError, match="in order"):
        behind.match_frames(thumbnails, [coded(walk[k]) for k in reversed(keyframes)])
    with pytest.raises(ValueError, match="in order"):  # two keyframes cannot be one picture
        behind.match_frames(thumbnails, [coded(walk[4]), coded(walk[4])])


def test_read_own_depths_takes_the_map_of_the_row_at_each_frames_camera(tmp_path: Path) -> None:
    capture = tmp_path / "capture"
    (capture / "depth").mkdir(parents=True)
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw"]
    for frame, x in enumerate([0.0, 1.0, 2.0, 3.0]):
        rows.append(f"{frame * 0.5}, {frame * 3}, {x}, 0.0, 0.0, 0, 0, 0, 1")
        depth = np.full((4, 6), 1000 * (frame + 1), np.uint16)  # millimetres
        Image.fromarray(depth).save(capture / "depth" / f"{frame * 3:06d}.png")
    (capture / "odometry.csv").write_text("\n".join(rows))

    scan = SimpleNamespace(eyes=np.array([[3.0004, 0.0, 0.0], [1.0, 0.0, 0.0]]))  # index.json rounds to a millimetre
    depths = behind.read_own_depths(tmp_path, scan)

    assert [float(d[0, 0]) for d in depths] == [4.0, 2.0]
    assert depths[0].dtype == np.float32
    with pytest.raises(ValueError, match="keyframes"):
        behind.read_own_depths(tmp_path, SimpleNamespace(eyes=np.array([[1.5, 0.0, 0.0]])))


def test_score_view_counts_a_pixel_drawn_over_sky_as_wrong() -> None:
    true = np.broadcast_to((np.arange(20) * 8).astype(np.uint8)[None, :, None], (10, 20, 3)).copy()  # a ramp
    true_z = np.full((10, 20), 5.0)
    true_z[:, 15:] = 0  # sky on the right quarter
    view = anyview.View(
        true + 5, np.ones((10, 20), bool), true_z * 1.2, np.zeros((10, 20, 3), np.float32)
    )  # 5 levels off; a metre of 1.2 true ones

    got = behind.score_view(view, true, true_z, 1.2)

    assert got["psnr"] == pytest.approx(10 * np.log10(255**2 / 25))
    assert got["surface_right"] == pytest.approx(0.75)  # the sky quarter is drawn, so it is wrong
    assert got["surface_error"] == 0.0
    assert got["detail"] == pytest.approx(1.0)


# ---- the drawing, on a floor and one frame ------------------------------------------------------------------------

FLOOR_Y = -1.5
SIZE = (64, 36)  # the frame's picture: w, h
LENS = (1.0 * 36 / 64, 1.0, 0.5, 0.5)  # fx, fy, cx, cy: a vertical field of view of 53 degrees
SLANT = np.sqrt(0.5)
FORWARD, UP = (
    np.array([0.0, -SLANT, -SLANT]),
    np.array([0.0, SLANT, -SLANT]),
)  # looking 45 degrees down, from the origin
RIGHT = np.array([1.0, 0.0, 0.0])


def floor_colour(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The floor's texture: smooth, and different at every place the frame sees."""
    channels = [np.sin(0.7 * x), np.sin(0.5 * z), np.sin(0.3 * (x + z))]
    return (127.5 + 100 * np.stack(channels, -1)).astype(np.uint8)


def floor_hits() -> np.ndarray:
    """Where on the floor each pixel of the frame looks (h, w, 3): the camera's own convention, written out."""
    w, h = SIZE
    u, v = anyview.grid(w, h)
    ray = FORWARD + ((u - 0.5) / LENS[0])[..., None] * RIGHT - ((v - 0.5) / LENS[1])[..., None] * UP
    return ray * (FLOOR_Y / ray[..., 1:2])


def floor_scan() -> anyview.Scan:
    """A floor 1.5 m below the origin and the picture a camera there, looking 45 degrees down, took of it: each
    pixel given the texture of the floor it looks at."""
    vertices = np.array([[-30, FLOOR_Y, -30], [30, FLOOR_Y, -30], [30, FLOOR_Y, 10], [-30, FLOOR_Y, 10]], np.float32)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    hit = floor_hits()
    frame = {
        "position": [0, 0, 0],
        "forward": FORWARD,
        "up": UP,
        **dict(zip(("fx", "fy", "cx", "cy"), LENS, strict=True)),
    }
    # The frame is 64 x 36 where a real one is ten times that: a pixel's slice of floor is ten times as deep, so a
    # frame agrees with the mesh within ten times as much.
    return anyview.Scan(vertices, triangles, [frame], [floor_colour(hit[..., 0], hit[..., 2])], agree=0.5)


def test_a_frames_own_pose_draws_its_picture_back() -> None:
    pytest.importorskip("open3d")
    scan = floor_scan()

    view = scan.render([0, 0, 0], FORWARD, UP, 2 * np.arctan(0.5 / LENS[1]), *SIZE)

    assert view.drawn.mean() > 0.5
    assert np.abs(view.picture.astype(int) - scan.pictures[0])[view.drawn].max() <= 2
    assert np.allclose(view.depth[view.drawn], (floor_hits() @ FORWARD)[view.drawn], atol=1e-3)


def test_a_pixel_no_frame_saw_is_not_drawn() -> None:
    pytest.importorskip("open3d")
    scan = floor_scan()
    eye = np.array([0.0, 6.0, -3.0])  # 7.5 m over the floor, looking straight down: much more floor than the frame saw

    view = scan.render(eye, [0, -1, 0], [0, 0, -1], np.radians(60), *SIZE)

    # Where each view pixel's floor is (straight down: right is +x, the picture's top is -z), and whether the frame
    # looked there: in front of it and inside its picture, away from the edge.
    w, h = SIZE
    u, v = anyview.grid(w, h)
    fy = 0.5 / np.tan(np.radians(30))
    x = eye[0] + (eye[1] - FLOOR_Y) * (u - 0.5) / (fy * h / w)
    z = eye[2] + (eye[1] - FLOOR_Y) * (v - 0.5) / fy
    q = np.stack([x, np.full_like(x, FLOOR_Y), z], -1)
    ahead = q @ FORWARD
    seen_u = 0.5 + LENS[0] * (q @ RIGHT) / ahead
    seen_v = 0.5 - LENS[1] * (q @ UP) / ahead
    framed = (ahead > 0.1) & (seen_u > 0.02) & (seen_u < 0.98) & (seen_v > 0.02) & (seen_v < 0.98)

    assert (~framed).sum() > h * w / 2  # most of the view is floor the frame never saw
    assert not view.drawn[~framed].any()
    assert view.drawn.sum() > 100
    assert np.allclose(view.depth[view.drawn], eye[1] - FLOOR_Y, atol=1e-3)  # metres along the view's forward
    assert np.abs(view.picture.astype(int) - floor_colour(x, z))[view.drawn].mean() < 8
    assert (view.picture[~view.drawn] == 128).all()  # grey where nothing is drawn
