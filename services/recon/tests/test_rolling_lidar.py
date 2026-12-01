from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
from rolling_lidar_preview import chase_pose, measured_cloud  # noqa: E402


def test_range_confidence_units_and_phone_pose(tmp_path: Path) -> None:
    depth = np.full((4, 4), 1000, dtype=np.uint16)
    depth[2, 2] = 6500
    conf = np.ones((4, 4), np.uint8)
    conf[0, 2] = 0
    pose = np.eye(4)
    pose[:3, 3] = [1, 3, -8]
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[0, 0] = [12, 34, 56]
    for name, values in [("depth", depth), ("confidence", conf)]:
        directory = tmp_path / name
        directory.mkdir()
        Image.fromarray(values).save(directory / "000007.png")
    k = np.array([1, 1, 0, 0])
    cloud = measured_cloud(tmp_path, 7, rgb, k, pose, 1)
    np.testing.assert_allclose(cloud.xyz, [[1, 3, -9], [1, 1, -9]])
    assert cloud.rgb[0].tolist() == [12, 34, 56]
    (tmp_path / "confidence/000007.png").unlink()
    with pytest.raises(FileNotFoundError, match="000007.png"):
        measured_cloud(tmp_path, 7, rgb, k, pose, 1)


def test_chase_camera_sees_phone_from_above_and_behind() -> None:
    phone = np.eye(4)
    camera = chase_pose(phone)
    rotation = camera[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
    assert np.linalg.det(rotation) == pytest.approx(1)
    assert camera[1, 3] > 0 and camera[2, 3] > 0
    assert ((phone[:3, 3] - camera[:3, 3]) @ rotation)[2] > 0
