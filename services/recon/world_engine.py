"""Live 4D world engine: coordinates depth, object masking, visual odometry, rolling surfels, and tracking."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from actor_tracker import ActorTracker
from lora import load_and_merge_adapter
from odometry import FeatureBackend, VisualOdometry, depth_edges
from rolling_world import RollingStaticWorld, pack_world_delta
from street_objects import RawDetection, extract_observations, rescale_observations

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEPTH_ADAPTER = ROOT / ".cache" / "finetuned" / "dav2-metric-lora.pt"


def resolve_depth_adapter(explicit: Path | None = None) -> Path | None:
    """Locate a finetuned Depth Anything V2 LoRA+head adapter if present on disk."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_path = os.environ.get("DAYCUBE_DEPTH_ADAPTER")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(DEFAULT_DEPTH_ADAPTER)
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_fast_depth_model(
    device: object,
    *,
    adapter_path: Path | None = None,
    use_adapter: bool = True,
) -> Callable[[np.ndarray], np.ndarray]:
    """Load Depth Anything V2 Metric Outdoor Large with BF16 autocast and optional merged LoRA+head adapter."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    merged_adapter: str | None = None
    if use_adapter:
        resolved = resolve_depth_adapter(adapter_path)
        if resolved is not None:
            info = load_and_merge_adapter(model, resolved)
            merged_adapter = resolved.name
            print(
                f"Merged finetuned Depth Anything V2 adapter {resolved.name} "
                f"({info['merged_lora_layers']} LoRA layers + {info['loaded_extra_params']} head params; zero runtime overhead)",
                flush=True,
            )

    use_bf16 = getattr(device, "type", "") == "cuda"

    def run(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        inputs = processor(images=np.ascontiguousarray(rgb), return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**inputs).predicted_depth
        raw = out.float()
        if raw.dim() == 2:
            raw = raw[None]
        resized = torch.nn.functional.interpolate(raw[:, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        return resized.cpu().numpy()

    run.adapter_name = merged_adapter  # type: ignore[attr-defined]
    return run


class LiveWorldEngine:
    """Stateful real-time 4D world reconstructor for a single active preview session."""

    def __init__(
        self,
        predict_depth: Callable[[np.ndarray], np.ndarray],
        detect_raw: Callable[[np.ndarray], RawDetection],
        feature_backend: FeatureBackend | None = None,
        *,
        max_surfels: int = 36_000,
    ) -> None:
        self._predict_depth = predict_depth
        self._detect_raw = detect_raw
        self._odometry = VisualOdometry(backend=feature_backend)
        self._world = RollingStaticWorld(max_surfels=max_surfels, bev_cell_m=0.15)
        self._tracker = ActorTracker()
        self._seq = 0
        self._prev_time: float | None = None
        self._last_scale = 1.0
        self._last_hfov = 75.0
        self._last_shape: tuple[int, int] | None = None
        self._last_ego_xz: tuple[float, float] = (0.0, 0.0)
        self._latest_live_mesh: tuple[dict, bytes] | None = None

    def reset(self) -> None:
        self._odometry.reset()
        self._world.reset()
        self._tracker.reset()
        self._seq = 0
        self._prev_time = None
        self._last_shape = None
        self._last_ego_xz = (0.0, 0.0)
        self._latest_live_mesh = None

    def latest_live_mesh(self) -> tuple[dict, bytes] | None:
        """Return the latest static-masked half-res centimetre depth grid + camera pose for photographic 3D projection."""
        return self._latest_live_mesh

    @staticmethod
    def _build_live_mesh(
        rgb: np.ndarray,
        depth: np.ndarray,
        dynamic_mask: np.ndarray,
        c2w_gl: np.ndarray,
        hfov_deg: float,
        ground_y: float,
        seq: int,
    ) -> tuple[dict, bytes]:
        """Pack a compact static-masked half-res uint16 cm depth map (movers, sky, hood, overhang zeroed)."""
        s = 2 if min(depth.shape) >= 96 else 1
        z = depth[::s, ::s].astype(np.float32, copy=True)
        c = rgb[::s, ::s]
        dyn = dynamic_mask[::s, ::s]
        mh, mw = z.shape
        edges = depth_edges(z)

        luma = (0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]).astype(np.float32)
        chroma = np.max(c, axis=-1).astype(np.float32) - np.min(c, axis=-1).astype(np.float32)
        gx_l = np.abs(np.diff(luma, axis=1, append=luma[:, -1:]))
        gy_l = np.abs(np.diff(luma, axis=0, append=luma[-1:, :]))
        luma_grad = np.maximum(gx_l, gy_l)
        ys = np.arange(mh, dtype=np.float32)[:, None]
        xs = np.arange(mw, dtype=np.float32)[None, :]

        focal = mw / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        cx, cy = (mw - 1) * 0.5, (mh - 1) * 0.5
        cam_x = (xs - cx) * z / focal
        cam_y = (cy - ys) * z / focal
        rot = c2w_gl[:3, :3].astype(np.float32)
        eye = c2w_gl[:3, 3].astype(np.float32)
        world_y = rot[1, 0] * cam_x + rot[1, 1] * cam_y - rot[1, 2] * z + eye[1]

        hood = ((ys >= mh * 0.77) & (luma < 56.0) & (luma_grad < 12.0)) | ((ys >= mh * 0.86) & (z < 12.0))
        sky = (
            ((ys < mh * 0.50) & (luma_grad < 10.5) & (chroma < 30.0))
            | ((ys < mh * 0.48) & (z >= 13.0) & (luma_grad < 7.0))
            | ((ys < mh * 0.18) & (z >= 5.5) & (luma_grad < 18.0))
        )
        # Keep the central driving corridor completely unobstructed and let the 0.15 m/cell rolling BEV own
        # flat asphalt (prevents overlapping paper walls and Z-fighting over the road while preserving sharp
        # photographic roadside facades, curbs, trees, signs, and barriers).
        road_surface = world_y < ground_y + 0.14
        lane_curtain = (world_y > ground_y + 0.85) & (np.abs(cam_x) < 4.4)
        too_high = world_y > ground_y + 5.6
        keep = (
            np.isfinite(z)
            & (z >= 0.6)
            & (z <= 44.0)
            & (~dyn)
            & (~hood)
            & (~sky)
            & (~road_surface)
            & (~lane_curtain)
            & (~too_high)
            & (edges < 0.09)
        )
        cm = np.where(keep, np.clip(np.rint(z * 100.0), 1, 65000), 0).astype("<u2")
        mesh_meta = {
            "seq": int(seq),
            "width": int(mw),
            "height": int(mh),
            "hfov_deg": round(float(hfov_deg), 3),
            "ground_y": round(float(ground_y), 3),
            "c2w": [round(float(v), 5) for v in c2w_gl[:3, :4].ravel()],
        }
        return mesh_meta, cm.tobytes()

    def bev_snapshot(
        self,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, tuple[float, float], tuple[int, int]] | None:
        """Return a thread-safe snapshot of the current observed BEV ground grid for async diffusion."""
        obs = self._world._bev_weight > 0.0
        if not obs.any():
            return None
        cell = self._world.bev_cell_m
        ox = round(self._world._bev_origin_gx * cell, 3)
        oz = round(self._world._bev_origin_gz * cell, 3)
        ex, ez = self._last_ego_xz
        ego_gx = int(round(ex / cell)) - self._world._bev_origin_gx
        ego_gz = int(round(ez / cell)) - self._world._bev_origin_gz
        return (self._world._bev_rgb.copy(), obs.copy(), ox, oz, cell, (ex, ez), (ego_gx, ego_gz))

    def process_frame(
        self,
        rgb: np.ndarray,
        *,
        media_time_s: float = 0.0,
        hfov_deg: float = 75.0,
        user_scale: float = 1.0,
        force_reset: bool = False,
    ) -> tuple[dict, bytes]:
        """Run one causal live-world step and return ``(validated_metadata_dict, DCW1_delta_bytes)``."""
        started = time.perf_counter()
        shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        scale_changed = abs(user_scale - self._last_scale) / max(self._last_scale, 1e-6) > 0.02
        hfov_changed = abs(hfov_deg - self._last_hfov) > 0.25
        shape_changed = self._last_shape is not None and self._last_shape != shape
        need_reset = force_reset or scale_changed or hfov_changed or shape_changed
        if need_reset:
            self.reset()
        self._last_scale = user_scale
        self._last_hfov = hfov_deg
        self._last_shape = shape

        # 1. Inference: metric depth + road object detection.
        raw_depth = self._predict_depth(rgb)
        if raw_depth.shape != rgb.shape[:2]:
            raise RuntimeError("Depth size differs from the source frame.")
        raw_det = self._detect_raw(rgb)

        # 2. Extract foreground dynamic mask and lifted observations once on calibrated depth.
        cal_depth = raw_depth.astype(np.float32) * float(user_scale)
        prelim_obs, dynamic_mask = extract_observations(raw_det, rgb, cal_depth, hfov_deg)

        # 3. Masked visual odometry + temporal depth-scale lock + scene-cut detection.
        odom = self._odometry.step(rgb, cal_depth, dynamic_mask, hfov_deg, media_time_s)
        if odom.reset:
            self._world.reset()
            self._tracker.reset()
            self._seq = 0
            self._prev_time = None
            need_reset = True

        # Apply stabilized scale so consecutive frames agree metrically without depth breathing.
        depth_scale = float(odom.depth_scale)
        stable_depth = cal_depth if abs(depth_scale - 1.0) <= 1e-4 else cal_depth * depth_scale

        # 4. Rescale lifted 3D observations by the stabilized depth scale without repeating pixel clustering.
        observations = rescale_observations(prelim_obs, depth_scale, shape[1], shape[0], hfov_deg)

        # 5. Carve stale static ghosts, fuse static surfels, evict far-behind window, sample live dynamic pts.
        delta = self._world.integrate(
            rgb=rgb,
            depth=stable_depth,
            dynamic_mask=dynamic_mask,
            c2w_gl=odom.c2w_gl,
            hfov_deg=hfov_deg,
            ground_y=odom.ground_y,
        )

        # 6. Update world-space 3D Kalman object tracks & 2.5 s world-model trajectory rollouts.
        dt = (media_time_s - self._prev_time) if self._prev_time is not None else 0.1
        if dt <= 0.0:
            dt = 0.1
        actors = self._tracker.update(
            observations,
            odom.c2w_gl,
            odom.ground_y,
            dt,
            ego_speed_mps=odom.speed_mps,
            ego_yaw_rate_rps=odom.yaw_rate_rps,
        )

        self._prev_time = media_time_s
        self._last_ego_xz = (float(odom.c2w_gl[0, 3]), float(odom.c2w_gl[2, 3]))
        seq = self._seq
        self._seq += 1
        self._latest_live_mesh = self._build_live_mesh(
            rgb, stable_depth, dynamic_mask, odom.c2w_gl, hfov_deg, odom.ground_y, seq
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        meta = {
            "seq": seq,
            "media_time_s": round(max(0.0, float(media_time_s)), 4),
            "reset": bool(need_reset),
            "ego": {
                "position": [round(float(v), 4) for v in odom.c2w_gl[:3, 3]],
                "rotation": [round(float(v), 5) for v in odom.c2w_gl[:3, :3].ravel()],
                "velocity": [round(float(v), 3) for v in odom.velocity_gl],
                "speed_mps": round(float(odom.speed_mps), 3),
                "yaw_rate_rps": round(float(odom.yaw_rate_rps), 4),
                "motion_state": odom.motion_state,
                "inliers": int(odom.inliers),
                "depth_scale": round(float(odom.depth_scale), 4),
                "ground_y": round(float(odom.ground_y), 3),
            },
            "bev": {
                "size": delta.bev.size,
                "cell_m": delta.bev.cell_m,
                "origin_x": delta.bev.origin_x,
                "origin_z": delta.bev.origin_z,
                "shift_x": delta.bev.shift_x,
                "shift_z": delta.bev.shift_z,
            },
            "actors": actors,
            "stats": {
                "active_surfels": int(delta.active_surfels),
                "upserted_surfels": int(len(delta.upserts)),
                "carved_surfels": int(delta.carved_count),
                "window_evicted_surfels": int(delta.window_evicted_count),
                "total_carved": int(delta.total_carved),
                "bev_cells": int(delta.bev.active_cells),
                "dynamic_pixels_gated": int(delta.dynamic_pixels_gated),
                "inference_ms": round(elapsed_ms, 2),
            },
        }
        return meta, pack_world_delta(delta)
