from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from odometry import VisualOdometry, estimate_ground_y  # noqa: E402


class _SyntheticBackend:
    """Deterministic feature backend returning controlled static + dynamic pixel tracks."""

    def __init__(self, frames_pts: list[np.ndarray]) -> None:
        self._frames_pts = frames_pts
        self._i = 0

    def detect(self, rgb: np.ndarray) -> np.ndarray:
        pts = self._frames_pts[min(self._i, len(self._frames_pts) - 1)]
        self._i += 1
        return pts

    def pixels(self, found: object) -> np.ndarray:
        return np.asarray(found, dtype=np.float64)

    def match(self, prev: object, curr: object) -> np.ndarray:
        n = min(len(np.asarray(prev)), len(np.asarray(curr)))
        idx = np.arange(n, dtype=np.uint32)
        return np.column_stack([idx, idx])


def test_stationary_deadband_ignores_crossing_traffic() -> None:
    h, w = 80, 120
    # 30 static background points + 20 rapidly moving points inside the dynamic mask.
    rng = np.random.default_rng(7)
    static_pts = np.column_stack([rng.uniform(5, 115, 30), rng.uniform(5, 35, 30)])
    dyn_pts_0 = np.column_stack([rng.uniform(30, 60, 20), rng.uniform(45, 70, 20)])
    dyn_pts_1 = dyn_pts_0 + np.array([18.0, 0.0])  # fast crossing scooter!

    backend = _SyntheticBackend(
        [
            np.vstack([static_pts, dyn_pts_0]),
            np.vstack([static_pts + 0.2, dyn_pts_1]),
        ]
    )
    vo = VisualOdometry(backend=backend)
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 10.0, dtype=np.float32)
    mask0 = np.zeros((h, w), dtype=bool)
    mask0[40:75, 25:65] = True
    mask1 = np.zeros((h, w), dtype=bool)
    mask1[40:75, 43:83] = True

    u0 = vo.step(rgb, depth, mask0, hfov_deg=75.0, media_time_s=0.0)
    assert u0.motion_state == "init"
    u1 = vo.step(rgb, depth, mask1, hfov_deg=75.0, media_time_s=0.1)
    assert u1.motion_state == "stationary"
    assert u1.reset is False
    np.testing.assert_allclose(u1.c2w_gl[:3, 3], [0.0, 0.0, 0.0], atol=1e-6)


def test_visual_odometry_recovers_forward_motion_and_scene_cut() -> None:
    h, w = 80, 120
    hfov = 75.0
    focal = w / (2.0 * math.tan(math.radians(hfov) / 2.0))
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    # Smooth tilted wall surface z(x, y) = 10 + 0.4 * x so depth_edges stay smooth everywhere.
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    wall_x0 = (xs - cx) / focal
    depth0 = (10.0 / (1.0 - 0.15 * wall_x0)).astype(np.float32)
    # Sample 40 well-spread keypoints on that continuous wall.
    rng = np.random.default_rng(42)
    u0 = rng.uniform(12.0, w - 12.0, 40)
    v0 = rng.uniform(10.0, h - 10.0, 40)
    z0 = np.array([float(depth0[int(round(vv)), int(round(uu))]) for uu, vv in zip(u0, v0, strict=True)])
    p3 = np.column_stack([(u0 - cx) * z0 / focal, (v0 - cy) * z0 / focal, z0])
    # Frame 1 camera moved forward by +1.2 m along +Z_cv (-1.2 m in Three.js Z).
    p3_1 = p3 - np.array([0.0, 0.0, 1.2])
    uv0 = np.column_stack([u0, v0])
    uv1 = np.column_stack([p3_1[:, 0] / p3_1[:, 2] * focal + cx, p3_1[:, 1] / p3_1[:, 2] * focal + cy])
    inside = (uv1[:, 0] > 3) & (uv1[:, 0] < w - 3) & (uv1[:, 1] > 3) & (uv1[:, 1] < h - 3)
    uv0, uv1 = uv0[inside], uv1[inside]
    depth1 = np.maximum(1.0, depth0 - 1.2).astype(np.float32)

    # Textured synthetic frame so correlation is well-defined; third frame is an inverted hard scene cut.
    rgb_scene = np.stack([((xs * 2) % 255), ((ys * 3) % 255), np.full((h, w), 180)], axis=-1).astype(np.uint8)
    rgb_cut = (255 - rgb_scene // 3).astype(np.uint8)

    backend = _SyntheticBackend([uv0, uv1, uv1])
    vo = VisualOdometry(backend=backend)
    no_dyn = np.zeros((h, w), dtype=bool)
    vo.step(rgb_scene, depth0, no_dyn, hfov_deg=hfov, media_time_s=0.0)
    u1 = vo.step(rgb_scene, depth1, no_dyn, hfov_deg=hfov, media_time_s=0.1)
    assert u1.motion_state == "moving"
    assert u1.inliers >= 16
    # Three.js forward is -Z: moving 1.2 m forward puts ego near z = -1.2 m.
    assert -1.45 < u1.c2w_gl[2, 3] < -0.95

    # Hard cut resets pose back to origin without calling feature detection twice.
    u_cut = vo.step(rgb_cut, depth1, no_dyn, hfov_deg=hfov, media_time_s=0.2)
    assert u_cut.motion_state == "cut"
    assert u_cut.reset is True
    assert backend._i == 3
    np.testing.assert_allclose(u_cut.c2w_gl[:3, 3], [0.0, 0.0, 0.0], atol=1e-6)

    # Rewind (time moves backwards) resets cleanly with a single detect call.
    u_rewind = vo.step(rgb_scene, depth0, no_dyn, hfov_deg=hfov, media_time_s=0.05)
    assert u_rewind.motion_state == "init"
    assert u_rewind.reset is True
    assert backend._i == 4


def test_estimate_ground_y_recovers_flat_road_plane() -> None:
    h, w = 80, 120
    hfov = 75.0
    focal = w / (2.0 * math.tan(math.radians(hfov) / 2.0))
    cy = (h - 1) * 0.5
    true_ground_y = -1.65
    depth = np.full((h, w), 30.0, dtype=np.float32)
    for row in range(int(h * 0.55), h):
        # cam_y = (cy - row) * z / focal = true_ground_y -> z = true_ground_y * focal / (cy - row)
        z = true_ground_y * focal / (cy - row)
        if 1.0 < z < 35.0:
            depth[row, :] = z
    est = estimate_ground_y(depth, np.zeros((h, w), dtype=bool), hfov, np.eye(4))
    assert est is not None
    assert abs(est - true_ground_y) < 0.05


def test_bad_pnp_holds_pose_and_flags_degraded_tracking() -> None:
    """When feature matches are severely corrupted during motion, odometry holds pose and sets tracking_ok=False."""
    h, w = 80, 120
    rng = np.random.default_rng(123)
    uv0 = np.column_stack([rng.uniform(10, w - 10, 30), rng.uniform(10, h - 10, 30)])
    # Scrambled matches produce huge reprojection errors so PnP must reject and hold pose.
    uv1 = np.column_stack([rng.uniform(10, w - 10, 30), rng.uniform(10, h - 10, 30)])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rgb = np.stack([((xs * 3) % 255), ((ys * 4) % 255), np.full((h, w), 140)], axis=-1).astype(np.uint8)
    depth = np.full((h, w), 10.0, dtype=np.float32)
    no_dyn = np.zeros((h, w), dtype=bool)

    vo = VisualOdometry(backend=_SyntheticBackend([uv0, uv1]))
    u0 = vo.step(rgb, depth, no_dyn, hfov_deg=75.0, media_time_s=0.0)
    assert u0.tracking_ok is True
    u1 = vo.step(rgb, depth, no_dyn, hfov_deg=75.0, media_time_s=0.1)
    assert u1.reset is False
    assert u1.tracking_ok is False
    assert u1.pose_quality == 0.0
    np.testing.assert_allclose(u1.c2w_gl[:3, 3], [0.0, 0.0, 0.0], atol=1e-6)


def test_residual_motion_mask_catches_unsegmented_mover() -> None:
    """Unmasked moving object in a stationary scene is caught by residual motion without flagging static background."""
    h, w = 80, 120
    rng = np.random.default_rng(9)
    static_pts = np.column_stack([rng.uniform(4, 30, 24), rng.uniform(4, 30, 24)])
    vo = VisualOdometry(backend=_SyntheticBackend([static_pts, static_pts + 0.1]))
    rgb0 = np.full((h, w, 3), 90, dtype=np.uint8)
    rgb1 = rgb0.copy()
    rgb1[36:56, 60:84] = (235, 235, 235)  # unmasked bright mover entering static scene
    depth = np.full((h, w), 9.0, dtype=np.float32)
    no_dyn = np.zeros((h, w), dtype=bool)

    vo.step(rgb0, depth, no_dyn, hfov_deg=75.0, media_time_s=0.0)
    u1 = vo.step(rgb1, depth, no_dyn, hfov_deg=75.0, media_time_s=0.1)
    assert u1.tracking_ok is True
    assert u1.residual_motion_mask is not None
    assert int(u1.residual_motion_mask[40:52, 64:80].sum()) > 100
    assert int(u1.residual_motion_mask[0:25, 0:40].sum()) == 0
