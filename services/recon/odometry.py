"""Masked real-time visual odometry, scene-cut detection, depth-scale stabilization, and ground fitting.

Estimates camera-to-world ego poses from consecutive RGB + depth frames while explicitly
ignoring dynamic road users so crossing traffic cannot pull the stationary camera off place.
World coordinates use Three.js right-handed Y-up axes (+X right, +Y up, -Z forward at t=0).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

# Conjugation between OpenCV camera axes (+X right, +Y down, +Z forward) and Three.js/OpenGL
# camera axes (+X right, +Y up, -Z forward). Pure 180° rotation about X (det = +1).
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

_PYCOLMAP: Any | None = None
_PYCOLMAP_CHECKED = False


def preload_pnp() -> bool:
    """Import pycolmap once up front so the first moving frame after startup or a cut never stalls."""
    global _PYCOLMAP, _PYCOLMAP_CHECKED
    if not _PYCOLMAP_CHECKED:
        _PYCOLMAP_CHECKED = True
        try:
            import pycolmap  # type: ignore[import-not-found]

            _PYCOLMAP = pycolmap
        except ImportError:
            _PYCOLMAP = None
    return _PYCOLMAP is not None


def warm_pnp() -> tuple[bool, float]:
    """Preload pycolmap and run one tiny synthetic PnP call to warm native RANSAC code paths."""
    started = time.perf_counter()
    if not preload_pnp():
        return False, round((time.perf_counter() - started) * 1000.0, 2)
    w, h = 160, 90
    focal = 104.0
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    rng = np.random.default_rng(0)
    u = rng.uniform(16.0, w - 16.0, 20)
    v = rng.uniform(12.0, h - 12.0, 20)
    z = rng.uniform(6.0, 18.0, 20)
    pts3 = np.column_stack([(u - cx) * z / focal, (v - cy) * z / focal, z])
    pts2 = np.column_stack([u, v])
    _solve_pnp(pts2, pts3, focal, w, h)
    return True, round((time.perf_counter() - started) * 1000.0, 2)


class FeatureBackend(Protocol):
    """Minimal keypoint detection & matching interface (implemented by ALIKED+LightGlue or test fakes)."""

    def detect(self, rgb: np.ndarray) -> object: ...

    def pixels(self, found: object) -> np.ndarray: ...

    def match(self, prev: object, curr: object) -> np.ndarray: ...


class LearnedFeatureBackend:
    """GPU ALIKED + LightGlue backend backed by cached Kornia weights."""

    def __init__(self, max_keypoints: int = 512, device: object = None) -> None:
        from ingest.recon.learned import Features

        self._features = Features(max_keypoints=max_keypoints, device=device)

    def detect(self, rgb: np.ndarray) -> object:
        return self._features.detect(rgb)

    def pixels(self, found: object) -> np.ndarray:
        return self._features.pixels(found)

    def match(self, prev: object, curr: object) -> np.ndarray:
        return self._features.match(prev, curr)


@dataclass(frozen=True)
class OdometryUpdate:
    """Estimated ego pose and world frame health for one accepted frame."""

    c2w_gl: np.ndarray  # (4, 4) float64 Three.js camera-to-world
    velocity_gl: np.ndarray  # (3,) float64 world m/s
    speed_mps: float
    yaw_rate_rps: float
    motion_state: str  # "init" | "stationary" | "moving" | "cut"
    inliers: int
    depth_scale: float
    ground_y: float
    reset: bool
    reproj_error_px: float = 0.0
    pose_quality: float = 1.0
    tracking_ok: bool = True
    residual_motion_mask: np.ndarray | None = None


def depth_edges(depth: np.ndarray) -> np.ndarray:
    """Relative log-depth gradient magnitude; large at object silhouettes."""
    lg = np.log(np.maximum(np.where(np.isfinite(depth) & (depth > 0.05), depth, 0.05), 0.05))
    gx = np.abs(np.diff(lg, axis=1, append=lg[:, -1:]))
    gy = np.abs(np.diff(lg, axis=0, append=lg[-1:, :]))
    return np.maximum(np.maximum(gx, np.roll(gx, 1, axis=1)), np.maximum(gy, np.roll(gy, 1, axis=0)))


def _gray_thumb(rgb: np.ndarray) -> np.ndarray:
    """Tiny 16x16 luma descriptor for cheap scene-cut detection."""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ys = np.linspace(0, gray.shape[0] - 1, 16).astype(int)
    xs = np.linspace(0, gray.shape[1] - 1, 16).astype(int)
    return gray[np.ix_(ys, xs)].astype(np.float32)


def _thumb_correlation(a: np.ndarray, b: np.ndarray) -> float:
    da = a - a.mean()
    db = b - b.mean()
    denom = float(np.linalg.norm(da) * np.linalg.norm(db))
    if denom < 1e-6:
        return 1.0 if float(np.abs(a.mean() - b.mean())) < 15.0 else 0.0
    return float(np.dot(da.ravel(), db.ravel()) / denom)


def estimate_ground_y(
    depth: np.ndarray,
    dynamic_mask: np.ndarray,
    hfov_deg: float,
    c2w_gl: np.ndarray,
    default_y: float = -1.55,
) -> float | None:
    """Estimate road plane height (world Y) from lower-half static pixels with upward normals."""
    h, w = depth.shape
    focal = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    row_start = int(h * 0.52)
    z = depth[row_start::2, ::2]
    dyn = dynamic_mask[row_start::2, ::2]
    ok = (~dyn) & np.isfinite(z) & (z >= 1.5) & (z <= 28.0)
    if ok.sum() < 40:
        return None
    ys = np.arange(row_start, h, 2, dtype=np.float64)[:, None]
    xs = np.arange(0, w, 2, dtype=np.float64)[None, :]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    # OpenGL camera coordinates: x right, y up, z backward (-depth)
    cam_x = (xs - cx) * z / focal
    cam_y = (cy - ys) * z / focal
    cam_z = -z
    pts = np.stack([cam_x, cam_y, cam_z], axis=-1)
    # Surface normals on 2x2 patches
    du = pts[:-1, 1:] - pts[:-1, :-1]
    dv = pts[1:, :-1] - pts[:-1, :-1]
    normals = np.cross(dv, du)
    norm_len = np.linalg.norm(normals, axis=-1)
    flat_ok = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & (norm_len > 1e-6)
    if flat_ok.sum() < 25:
        return None
    n_cam = normals[flat_ok] / norm_len[flat_ok, None]
    # Transform normals & points to world Y-up frame
    n_world = n_cam @ c2w_gl[:3, :3].T
    p_world = pts[:-1, :-1][flat_ok] @ c2w_gl[:3, :3].T + c2w_gl[:3, 3]
    # Keep surfaces facing upward (within ~25 deg of +Y) and below camera height.
    road = (np.abs(n_world[:, 1]) > 0.90) & (p_world[:, 1] < c2w_gl[1, 3] - 0.5) & (p_world[:, 1] > c2w_gl[1, 3] - 3.5)
    if road.sum() < 20:
        return None
    val = float(np.median(p_world[road, 1]))
    if not np.isfinite(val):
        return default_y
    return val


def _solve_pnp(
    pts2: np.ndarray, pts3: np.ndarray, focal: float, width: int, height: int
) -> tuple[np.ndarray | None, int, float]:
    """LO-RANSAC PnP returning relative pose ``curr_from_prev`` (4x4 OpenCV), inlier count, and median reprojection px."""
    if len(pts2) < 12 or not preload_pnp():
        return None, 0, 0.0
    pycolmap = _PYCOLMAP
    assert pycolmap is not None
    camera = pycolmap.Camera(
        model="PINHOLE",
        width=width,
        height=height,
        params=[focal, focal, width * 0.5, height * 0.5],
    )
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = 4.0
    result = pycolmap.estimate_and_refine_absolute_pose(
        pts2.astype(np.float64) + 0.5,
        pts3.astype(np.float64),
        camera,
        options,
    )
    if result is None:
        return None, 0, 0.0
    curr_from_prev = np.eye(4, dtype=np.float64)
    curr_from_prev[:3, :4] = np.asarray(result["cam_from_world"].matrix(), dtype=np.float64)
    inliers = int(result["num_inliers"])
    p_proj = pts3.astype(np.float64) @ curr_from_prev[:3, :3].T + curr_from_prev[:3, 3]
    z_proj = np.maximum(p_proj[:, 2], 1e-4)
    u_pred = p_proj[:, 0] * focal / z_proj + (width * 0.5 - 0.5)
    v_pred = p_proj[:, 1] * focal / z_proj + (height * 0.5 - 0.5)
    err = np.hypot(u_pred - pts2[:, 0], v_pred - pts2[:, 1])
    inlier_mask = result.get("inliers")
    if inlier_mask is not None and len(inlier_mask) == len(err) and np.any(inlier_mask):
        reproj_px = float(np.median(err[np.asarray(inlier_mask, dtype=bool)]))
    else:
        good = err[err <= 4.0]
        reproj_px = float(np.median(good)) if good.size else float(np.median(err))
    return curr_from_prev, inliers, reproj_px


def compute_residual_motion_mask(
    prev_gray_half: np.ndarray,
    curr_gray_half: np.ndarray,
    prev_depth: np.ndarray,
    curr_depth: np.ndarray,
    prev_from_curr_cv: np.ndarray,
    dynamic_mask: np.ndarray,
    prev_mask: np.ndarray,
    hfov_deg: float,
    *,
    stationary: bool,
    diff_thresh: float = 38.0,
) -> np.ndarray:
    """Detect unmasked moving objects via camera-motion-compensated photometric residual (half-res NumPy)."""
    h, w = curr_depth.shape
    out = np.zeros((h, w), dtype=bool)
    sh, sw = curr_gray_half.shape
    if prev_gray_half.shape != (sh, sw) or sh < 8 or sw < 8:
        return out

    s = 2 if min(h, w) >= 64 else 1
    z_cur = curr_depth[::s, ::s].astype(np.float32)
    z_prv = prev_depth[::s, ::s].astype(np.float32)
    dyn_c = dynamic_mask[::s, ::s]
    dyn_p = prev_mask[::s, ::s]
    edges_c = depth_edges(z_cur)

    if stationary:
        valid = (~dyn_c) & (~dyn_p) & (edges_c < 0.08) & np.isfinite(z_cur) & (z_cur >= 0.4) & (z_cur <= 45.0)
        if valid.sum() < 40:
            return out
        delta = curr_gray_half - prev_gray_half
        shift = float(np.median(delta[valid]))
        raw = valid & (np.abs(delta - shift) > diff_thresh)
    else:
        focal = sw / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        cx, cy = (sw - 1) * 0.5, (sh - 1) * 0.5
        ys = np.arange(sh, dtype=np.float32)[:, None]
        xs = np.arange(sw, dtype=np.float32)[None, :]
        valid_c = (~dyn_c) & (edges_c < 0.08) & np.isfinite(z_cur) & (z_cur >= 0.5) & (z_cur <= 40.0)
        if valid_c.sum() < 40:
            return out
        rot = prev_from_curr_cv[:3, :3].astype(np.float32)
        trans = prev_from_curr_cv[:3, 3].astype(np.float32)
        px = (xs - cx) * z_cur / focal
        py = (ys - cy) * z_cur / focal
        pz = z_cur
        qx = rot[0, 0] * px + rot[0, 1] * py + rot[0, 2] * pz + trans[0]
        qy = rot[1, 0] * px + rot[1, 1] * py + rot[1, 2] * pz + trans[1]
        qz = rot[2, 0] * px + rot[2, 1] * py + rot[2, 2] * pz + trans[2]
        in_front = valid_c & (qz > 0.4)
        u0 = np.rint(qx * focal / np.maximum(qz, 1e-4) + cx).astype(np.int32)
        v0 = np.rint(qy * focal / np.maximum(qz, 1e-4) + cy).astype(np.int32)
        inside = in_front & (u0 >= 1) & (u0 < sw - 1) & (v0 >= 1) & (v0 < sh - 1)
        if inside.sum() < 40:
            return out
        u0_c = np.clip(u0, 0, sw - 1)
        v0_c = np.clip(v0, 0, sh - 1)
        sampled_gray = prev_gray_half[v0_c, u0_c]
        sampled_dyn = dyn_p[v0_c, u0_c]
        sampled_z = z_prv[v0_c, u0_c]
        # Exclude disoccluded static background where current point is strictly behind previous surface.
        not_disoccluded = (~np.isfinite(sampled_z)) | (qz <= sampled_z + np.maximum(0.45, 0.16 * sampled_z))
        usable = inside & (~sampled_dyn) & not_disoccluded
        if usable.sum() < 40:
            return out
        delta = curr_gray_half - sampled_gray
        shift = float(np.median(delta[usable]))
        # Require stronger photometric residual on moving cameras to avoid parallax/edge false positives.
        raw = usable & (np.abs(delta - shift) > (diff_thresh + 6.0))

    if not raw.any():
        return out
    # 3x3 morphological consensus (>= 5 of 9 neighbors) eliminates isolated noise and thin edge aliasing.
    r_i = raw.astype(np.uint8)
    acc = np.zeros_like(r_i)
    acc[1:-1, 1:-1] = (
        r_i[:-2, :-2]
        + r_i[:-2, 1:-1]
        + r_i[:-2, 2:]
        + r_i[1:-1, :-2]
        + r_i[1:-1, 1:-1]
        + r_i[1:-1, 2:]
        + r_i[2:, :-2]
        + r_i[2:, 1:-1]
        + r_i[2:, 2:]
    )
    clean = acc >= 5
    # Cap residual mask at 30% of pixels so a sudden lighting glitch never wipes out the whole static frame.
    if not clean.any() or float(np.mean(clean)) > 0.30:
        return out
    if s == 1:
        return clean
    up = np.repeat(np.repeat(clean, s, axis=0), s, axis=1)
    out[: min(h, up.shape[0]), : min(w, up.shape[1])] = up[:h, :w]
    return out


class VisualOdometry:
    """Stateful masked RGB-D visual odometry with static deadband, scene-cut reset, and scale lock."""

    def __init__(
        self,
        backend: FeatureBackend | None = None,
        *,
        stationary_px: float = 1.25,
        cut_corr_thresh: float = 0.52,
        min_inliers: int = 16,
        max_reproj_px: float = 3.5,
        max_step_mps: float = 35.0,
        max_turn_deg_s: float = 100.0,
    ) -> None:
        self._backend = backend
        self._stationary_px = stationary_px
        self._cut_corr_thresh = cut_corr_thresh
        self._min_inliers = min_inliers
        self._max_reproj_px = max_reproj_px
        self._max_step_mps = max_step_mps
        self._max_turn_deg_s = max_turn_deg_s
        self.reset()

    def reset(self) -> None:
        self._c2w_cv = np.eye(4, dtype=np.float64)
        self._velocity_gl = np.zeros(3, dtype=np.float64)
        self._yaw_rate_rps = 0.0
        self._depth_scale = 1.0
        self._ground_y = -1.55
        self._prev_found: object | None = None
        self._prev_depth: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._prev_gray_half: np.ndarray | None = None
        self._prev_thumb: np.ndarray | None = None
        self._prev_time: float | None = None
        self._low_match_streak = 0
        self._bad_pose_streak = 0
        self._initialized = False

    def _c2w_gl(self) -> np.ndarray:
        return CV_TO_GL @ self._c2w_cv @ CV_TO_GL

    @staticmethod
    def _half_gray(rgb: np.ndarray) -> np.ndarray:
        s = 2 if min(rgb.shape[:2]) >= 64 else 1
        sub = rgb[::s, ::s]
        return (0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]).astype(np.float32)

    def _init_from_frame(
        self,
        rgb: np.ndarray,
        raw_depth: np.ndarray,
        dynamic_mask: np.ndarray,
        hfov_deg: float,
        media_time_s: float,
        thumb: np.ndarray,
        found: object | None,
        *,
        motion_state: str,
    ) -> OdometryUpdate:
        """Initialize odometry anchor on the current frame without running feature detection a second time."""
        self._initialized = True
        self._c2w_cv = np.eye(4, dtype=np.float64)
        self._velocity_gl = np.zeros(3, dtype=np.float64)
        self._yaw_rate_rps = 0.0
        self._depth_scale = 1.0
        self._low_match_streak = 0
        self._bad_pose_streak = 0
        c2w_gl = self._c2w_gl()
        g_y = estimate_ground_y(raw_depth, dynamic_mask, hfov_deg, c2w_gl)
        self._ground_y = g_y if g_y is not None else -1.55
        self._prev_found = found
        self._prev_depth = raw_depth.copy()
        self._prev_mask = dynamic_mask.copy()
        self._prev_gray_half = self._half_gray(rgb)
        self._prev_thumb = thumb
        self._prev_time = media_time_s
        return OdometryUpdate(
            c2w_gl=c2w_gl,
            velocity_gl=self._velocity_gl.copy(),
            speed_mps=0.0,
            yaw_rate_rps=0.0,
            motion_state=motion_state,
            inliers=0,
            depth_scale=self._depth_scale,
            ground_y=self._ground_y,
            reset=True,
            reproj_error_px=0.0,
            pose_quality=1.0,
            tracking_ok=True,
            residual_motion_mask=None,
        )

    def step(
        self,
        rgb: np.ndarray,
        raw_depth: np.ndarray,
        dynamic_mask: np.ndarray,
        hfov_deg: float,
        media_time_s: float,
    ) -> OdometryUpdate:
        """Estimate ego motion for one frame and return stabilized depth scale, pose quality, and residual motion."""
        h, w = raw_depth.shape
        focal = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        thumb = _gray_thumb(rgb)
        curr_gray_half = self._half_gray(rgb)

        if not self._initialized or self._prev_depth is None or self._prev_thumb is None:
            found = self._backend.detect(rgb) if self._backend is not None else None
            return self._init_from_frame(
                rgb, raw_depth, dynamic_mask, hfov_deg, media_time_s, thumb, found, motion_state="init"
            )

        dt = media_time_s - (self._prev_time if self._prev_time is not None else media_time_s)
        # Rewind / loop jump triggers a clean world reset without running feature detection twice.
        if dt < -0.05 or dt > 2.5:
            self.reset()
            found = self._backend.detect(rgb) if self._backend is not None else None
            return self._init_from_frame(
                rgb, raw_depth, dynamic_mask, hfov_deg, media_time_s, thumb, found, motion_state="init"
            )
        dt = max(dt, 1.0 / 30.0)

        corr = _thumb_correlation(self._prev_thumb, thumb)
        luma_jump = abs(float(thumb.mean() - self._prev_thumb.mean()))
        # Only declare an immediate thumbnail-only cut on extreme photometric inversion/discontinuity;
        # milder correlation drops (e.g., a close pedestrian or fast pan) are verified with feature matches first.
        if corr < 0.25 and luma_jump > 18.0:
            self.reset()
            found = self._backend.detect(rgb) if self._backend is not None else None
            return self._init_from_frame(
                rgb, raw_depth, dynamic_mask, hfov_deg, media_time_s, thumb, found, motion_state="cut"
            )

        found = self._backend.detect(rgb) if self._backend is not None else None
        motion_state = "stationary"
        inliers = 0
        reproj_error_px = 0.0
        pose_quality = 1.0 if self._backend is None else 0.0
        tracking_ok = self._backend is None
        delta_cv = np.eye(4, dtype=np.float64)

        if self._backend is not None and self._prev_found is not None and found is not None:
            idx = self._backend.match(self._prev_found, found)
            prev_pts = self._backend.pixels(self._prev_found)
            curr_pts = self._backend.pixels(found)
            static_count = 0
            static_ok = np.zeros(0, dtype=bool)
            p0 = np.empty((0, 2), dtype=np.float64)
            p1 = np.empty((0, 2), dtype=np.float64)
            z0_raw = np.empty(0, dtype=np.float32)
            z1_raw = np.empty(0, dtype=np.float32)
            if len(idx) >= 8:
                p0 = prev_pts[idx[:, 0]]
                p1 = curr_pts[idx[:, 1]]
                u0 = np.clip(np.round(p0[:, 0]).astype(int), 0, w - 1)
                v0 = np.clip(np.round(p0[:, 1]).astype(int), 0, h - 1)
                u1 = np.clip(np.round(p1[:, 0]).astype(int), 0, w - 1)
                v1 = np.clip(np.round(p1[:, 1]).astype(int), 0, h - 1)
                assert self._prev_mask is not None
                prev_edges = depth_edges(self._prev_depth)
                z0_raw = self._prev_depth[v0, u0]
                z1_raw = raw_depth[v1, u1]
                static_ok = (
                    (~self._prev_mask[v0, u0])
                    & (~dynamic_mask[v1, u1])
                    & (prev_edges[v0, u0] < 0.09)
                    & np.isfinite(z0_raw)
                    & (z0_raw >= 0.4)
                    & (z0_raw <= 55.0)
                    & np.isfinite(z1_raw)
                    & (z1_raw >= 0.4)
                    & (z1_raw <= 55.0)
                )
                static_count = int(static_ok.sum())

            hard_cut = (
                (corr < self._cut_corr_thresh and luma_jump > 14.0 and static_count < 8)
                or (static_count < 4 and corr < 0.48)
                or (static_count < 8 and corr < 0.62 and self._low_match_streak >= 1)
            )
            if hard_cut:
                self.reset()
                return self._init_from_frame(
                    rgb, raw_depth, dynamic_mask, hfov_deg, media_time_s, thumb, found, motion_state="cut"
                )

            if static_count < 12:
                self._low_match_streak += 1
                self._bad_pose_streak += 1
                tracking_ok = False
                pose_quality = 0.0
            else:
                self._low_match_streak = 0
                sp0 = p0[static_ok]
                sp1 = p1[static_ok]
                flow_px = np.linalg.norm(sp1 - sp0, axis=1)
                med_flow = float(np.median(flow_px))
                z0 = z0_raw[static_ok] * self._depth_scale
                z1_r = z1_raw[static_ok]

                if med_flow < self._stationary_px:
                    # Ego camera is stationary: hold pose exact and align depth scale directly.
                    motion_state = "stationary"
                    inliers = static_count
                    reproj_error_px = 0.0
                    tracking_ok = True
                    pose_quality = float(np.clip(static_count / 36.0, 0.45, 1.0))
                    self._bad_pose_streak = 0
                    ratio = float(np.exp(np.median(np.log(z0 / np.maximum(z1_r, 1e-3)))))
                    ratio = float(np.clip(ratio, self._depth_scale * 0.90, self._depth_scale * 1.10))
                    self._depth_scale = float(np.clip(0.75 * self._depth_scale + 0.25 * ratio, 0.35, 3.0))
                else:
                    pts3 = np.stack(
                        [
                            (sp0[:, 0] - cx) * z0 / focal,
                            (sp0[:, 1] - cy) * z0 / focal,
                            z0,
                        ],
                        axis=1,
                    )
                    curr_from_prev, inliers, reproj_error_px = _solve_pnp(sp1, pts3, focal, w, h)
                    inlier_ratio = inliers / max(1, len(sp0))
                    if (
                        curr_from_prev is not None
                        and inliers >= self._min_inliers
                        and reproj_error_px <= self._max_reproj_px
                        and (inlier_ratio >= 0.22 or inliers >= 32)
                    ):
                        prev_from_curr = np.linalg.inv(curr_from_prev)
                        step_m = float(np.linalg.norm(prev_from_curr[:3, 3]))
                        rot_trace = float(np.clip((np.trace(prev_from_curr[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
                        turn_deg = math.degrees(math.acos(rot_trace))
                        if step_m <= self._max_step_mps * dt and turn_deg <= self._max_turn_deg_s * dt:
                            delta_cv = prev_from_curr
                            motion_state = "moving"
                            tracking_ok = True
                            self._bad_pose_streak = 0
                            inlier_score = min(1.0, inliers / 48.0)
                            reproj_score = max(0.2, 1.0 - reproj_error_px / 5.0)
                            pose_quality = float(np.clip(inlier_score * reproj_score, 0.25, 1.0))
                            # Stabilize new frame's raw depth against PnP-reprojected depths.
                            p_in_curr = pts3 @ curr_from_prev[:3, :3].T + curr_from_prev[:3, 3]
                            z_expected = p_in_curr[:, 2]
                            good_z = (z_expected > 0.4) & (z_expected < 55.0)
                            if good_z.sum() >= 10:
                                ratio = float(
                                    np.exp(np.median(np.log(z_expected[good_z] / np.maximum(z1_r[good_z], 1e-3))))
                                )
                                ratio = float(np.clip(ratio, self._depth_scale * 0.88, self._depth_scale * 1.12))
                                self._depth_scale = float(np.clip(0.72 * self._depth_scale + 0.28 * ratio, 0.35, 3.0))
                        else:
                            self._bad_pose_streak += 1
                            tracking_ok = False
                            pose_quality = 0.0
                    else:
                        self._bad_pose_streak += 1
                        tracking_ok = False
                        pose_quality = 0.0

            if not tracking_ok and self._bad_pose_streak >= 5 and corr < 0.58:
                # Prolonged tracking loss with low scene overlap -> reacquire cleanly.
                self.reset()
                return self._init_from_frame(
                    rgb, raw_depth, dynamic_mask, hfov_deg, media_time_s, thumb, found, motion_state="cut"
                )

        prev_gl = self._c2w_gl()
        prev_pos_gl = prev_gl[:3, 3]
        prev_yaw = math.atan2(float(prev_gl[0, 2]), float(prev_gl[2, 2]))
        self._c2w_cv = self._c2w_cv @ delta_cv
        if motion_state == "moving":
            # Gently suppress monocular vertical/roll/pitch drift on level driving while keeping
            # full horizontal XZ translation and yaw heading free.
            c2w_tmp = self._c2w_gl()
            fwd = -c2w_tmp[:3, 2]
            horiz_fwd = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
            hn = float(np.linalg.norm(horiz_fwd))
            if hn > 1e-6:
                horiz_fwd /= hn
                up_cur = c2w_tmp[:3, 1]
                up_lvl = 0.75 * up_cur + 0.25 * np.array([0.0, 1.0, 0.0], dtype=np.float64)
                up_lvl /= max(float(np.linalg.norm(up_lvl)), 1e-6)
                right_lvl = np.cross(horiz_fwd, up_lvl)
                right_lvl /= max(float(np.linalg.norm(right_lvl)), 1e-6)
                up_lvl = np.cross(right_lvl, horiz_fwd)
                c2w_tmp[:3, 0] = right_lvl
                c2w_tmp[:3, 1] = up_lvl
                c2w_tmp[:3, 2] = -horiz_fwd
            c2w_tmp[1, 3] *= 0.82
            self._c2w_cv = CV_TO_GL @ c2w_tmp @ CV_TO_GL
        c2w_gl = self._c2w_gl()
        curr_yaw = math.atan2(float(c2w_gl[0, 2]), float(c2w_gl[2, 2]))
        dyaw = (curr_yaw - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi
        inst_vel = (c2w_gl[:3, 3] - prev_pos_gl) / dt
        if not tracking_ok:
            # Reduce camera displacement smoothly when tracking degrades instead of jumping.
            self._velocity_gl *= 0.35
            self._yaw_rate_rps *= 0.35
        elif motion_state == "stationary":
            self._velocity_gl *= 0.25
            self._yaw_rate_rps *= 0.25
        else:
            self._velocity_gl = 0.55 * self._velocity_gl + 0.45 * inst_vel
            self._yaw_rate_rps = float(np.clip(0.60 * self._yaw_rate_rps + 0.40 * (dyaw / dt), -1.2, 1.2))

        scaled_depth = raw_depth * self._depth_scale
        if tracking_ok:
            g_y = estimate_ground_y(scaled_depth, dynamic_mask, hfov_deg, c2w_gl, default_y=self._ground_y)
            if g_y is not None:
                self._ground_y = 0.80 * self._ground_y + 0.20 * g_y

        residual_mask: np.ndarray | None = None
        if (
            tracking_ok
            and self._prev_gray_half is not None
            and self._prev_depth is not None
            and self._prev_mask is not None
        ):
            residual_mask = compute_residual_motion_mask(
                self._prev_gray_half,
                curr_gray_half,
                self._prev_depth * self._depth_scale,
                scaled_depth,
                delta_cv,
                dynamic_mask,
                self._prev_mask,
                hfov_deg,
                stationary=(motion_state == "stationary"),
            )

        # Keep the last well-anchored keyframe across a single dropped frame so quick occlusions reacquire cleanly.
        if tracking_ok or self._bad_pose_streak >= 2:
            self._prev_found = found
            self._prev_depth = raw_depth.copy()
            self._prev_mask = (dynamic_mask | residual_mask) if residual_mask is not None else dynamic_mask.copy()
            self._prev_gray_half = curr_gray_half
            self._prev_thumb = thumb
            self._prev_time = media_time_s
        return OdometryUpdate(
            c2w_gl=c2w_gl,
            velocity_gl=self._velocity_gl.copy(),
            speed_mps=float(np.linalg.norm(self._velocity_gl)),
            yaw_rate_rps=self._yaw_rate_rps,
            motion_state=motion_state,
            inliers=inliers,
            depth_scale=self._depth_scale,
            ground_y=self._ground_y,
            reset=False,
            reproj_error_px=round(reproj_error_px, 3),
            pose_quality=round(pose_quality, 3),
            tracking_ok=tracking_ok,
            residual_motion_mask=residual_mask,
        )
