"""Live 4D world engine: coordinates depth, object masking, visual odometry, rolling surfels, and tracking."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from actor_tracker import ActorTracker
from lora import load_and_merge_adapter
from odometry import FeatureBackend, VisualOdometry, depth_edges, warm_pnp
from rolling_world import RollingStaticWorld, pack_world_delta, pack_world_frame_packet
from scipy import ndimage
from street_objects import RawDetection, extract_observations, rescale_observations

ROOT = Path(__file__).resolve().parents[2]
# The live world's depth, and what its licence allows. The authors license Depth Anything V2 Small under Apache-2.0 and Base, Large and Giant
# under CC BY-NC 4.0 (github.com/DepthAnything/Depth-Anything-V2, "LICENSE"). Large's own model card says Apache-2.0; the authors' page is
# the one followed. So Small is what the live world runs, and Large is loaded, and downloaded, only when it is asked for, for an evaluation.
DEPTH_MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}
DEFAULT_DEPTH_MODEL = "small"
ADAPTED_DEPTH_MODEL = "large"  # the one ``eval/finetune_depth_v2.py`` trains its adapter on: it fits no other
EVALUATION_ONLY = "Depth Anything V2 Large is CC BY-NC 4.0: for evaluation only, not for use in a product."
DEFAULT_DEPTH_ADAPTER = ROOT / ".cache" / "finetuned" / "dav2-metric-lora.pt"
WORLD_SCHEMA_VERSION = 2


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
    depth_model: str = DEFAULT_DEPTH_MODEL,
    adapter_path: Path | None = None,
    use_adapter: bool = True,
) -> Callable[[np.ndarray], np.ndarray]:
    """Load Depth Anything V2 Metric Outdoor (``DEPTH_MODELS``) with BF16 autocast. The Large one takes the finetuned
    LoRA+head adapter where there is one; an adapter given for another model is a ValueError."""
    if depth_model != ADAPTED_DEPTH_MODEL:
        if adapter_path is not None:
            raise ValueError(f"The depth adapter was trained on the {ADAPTED_DEPTH_MODEL} model, not {depth_model!r}")
        use_adapter = False
    else:
        print(EVALUATION_ONLY, flush=True)
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = DEPTH_MODELS[depth_model]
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
        self._generation = 1
        self._seq = 0
        self._has_frame = False
        self._source_frame_counter = 0
        self._prev_time: float | None = None
        self._last_scale = 1.0
        self._last_hfov = 75.0
        self._last_shape: tuple[int, int] | None = None
        self._last_ego_xz: tuple[float, float] = (0.0, 0.0)
        self._last_session_id = "local"
        self._last_source_id = "default"
        self._last_camera_id = "default"
        self._last_calibration_rev = 0
        self._last_media_time_s = 0.0
        self._last_target_time_s = 0.0
        self._scene_type = "street"
        self._scene_votes: dict[str, int] = {"street": 0, "indoor": 0, "general": 0}
        self._latest_live_mesh: tuple[dict[str, Any], bytes] | None = None
        self._warmup_report: dict[str, Any] | None = None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def last_accepted_seq(self) -> int | None:
        return (self._seq - 1) if self._has_frame and self._seq > 0 else None

    @property
    def warmup_report(self) -> dict[str, Any] | None:
        return dict(self._warmup_report) if self._warmup_report is not None else None

    def identity_snapshot(self) -> dict[str, Any]:
        """Current server-owned map identity for binding async overlays (e.g. BEV diffusion)."""
        return {
            "session_id": self._last_session_id,
            "generation": self._generation,
            "world_seq": self.last_accepted_seq,
            "source_id": self._last_source_id,
            "camera_id": self._last_camera_id,
            "calibration_rev": self._last_calibration_rev,
            "media_time_s": self._last_media_time_s,
            "target_time_s": self._last_target_time_s,
        }

    def reset(self, *, reason: str = "client") -> int:
        """Reset odometry, static map, and tracks into a fresh server-owned generation."""
        _ = reason
        self._odometry.reset()
        self._world.reset()
        self._tracker.reset()
        self._generation += 1
        self._seq = 0
        self._has_frame = False
        self._prev_time = None
        self._last_shape = None
        self._last_ego_xz = (0.0, 0.0)
        self._scene_type = "street"
        self._scene_votes = {"street": 0, "indoor": 0, "general": 0}
        self._latest_live_mesh = None
        return self._generation

    def warmup(self, width: int = 384, height: int = 216) -> dict[str, Any]:
        """Preload PnP and warm GPU kernels with clearly synthetic frames, then clear the temporary map."""
        started = time.perf_counter()
        pnp_ok, pnp_ms = warm_pnp()
        ys, xs = np.mgrid[0:height, 0:width]
        synth0 = np.stack(
            [
                ((xs * 3 + ys * 2) % 256).astype(np.uint8),
                ((xs * 5 + 40) % 256).astype(np.uint8),
                ((ys * 4 + 90) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        synth1 = np.roll(synth0, shift=-6, axis=1)
        meta0, _ = self.process_frame(
            synth0,
            media_time_s=0.0,
            hfov_deg=75.0,
            user_scale=1.0,
            force_reset=True,
            session_id="synthetic-warmup",
            source_id="synthetic-warmup",
            source_frame_id=0,
            camera_id="synthetic",
            calibration_rev=0,
            synthetic=True,
            reset_reason_override="session",
        )
        meta1, _ = self.process_frame(
            synth1,
            media_time_s=0.1,
            hfov_deg=75.0,
            user_scale=1.0,
            force_reset=False,
            session_id="synthetic-warmup",
            source_id="synthetic-warmup",
            source_frame_id=1,
            camera_id="synthetic",
            calibration_rev=0,
            synthetic=True,
        )
        # Clear every synthetic surfel, BEV texel, mesh, and track before admitting real frames.
        self.reset(reason="session")
        self._source_frame_counter = 0
        report = {
            "completed": True,
            "synthetic": True,
            "size": [width, height],
            "pnp_available": pnp_ok,
            "pnp_warmup_ms": pnp_ms,
            "frame0_ms": meta0["stats"]["inference_ms"],
            "frame1_ms": meta1["stats"]["inference_ms"],
            "stages_frame0_ms": {
                k: meta0["stats"][k]
                for k in ("depth_ms", "detect_ms", "odometry_ms", "integrate_ms", "track_ms", "mesh_ms", "pack_ms")
            },
            "stages_frame1_ms": {
                k: meta1["stats"][k]
                for k in ("depth_ms", "detect_ms", "odometry_ms", "integrate_ms", "track_ms", "mesh_ms", "pack_ms")
            },
            "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
        self._warmup_report = report
        return dict(report)

    def latest_live_mesh(self) -> tuple[dict[str, Any], bytes] | None:
        """Return the latest static-masked half-res centimetre depth grid + identity/pose metadata."""
        return self._latest_live_mesh

    def latest_live_mesh_for(
        self,
        *,
        session_id: str | None = None,
        generation: int | None = None,
        seq: int | None = None,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Return the latest live mesh only when its identity matches any requested constraints."""
        latest = self._latest_live_mesh
        if latest is None:
            return None
        meta, payload = latest
        if session_id is not None and meta.get("session_id") != session_id:
            return None
        if generation is not None and meta.get("generation") != generation:
            return None
        if seq is not None and meta.get("seq") != seq:
            return None
        return meta, payload

    def _classify_scene_type(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        observations: list[Any],
    ) -> str:
        """Causally classify street vs indoor/general scene with hysteresis inside the current generation."""
        # Black fade-outs / blank end-cards must not misclassify a scene as indoor.
        if float(np.mean(rgb)) < 12.0:
            return self._scene_type
        street_labels = {"car", "truck", "bus", "motorcycle", "traffic light"}
        has_street_actor = any(getattr(o, "label", "") in street_labels for o in observations)
        valid_z = depth[np.isfinite(depth) & (depth >= 0.3) & (depth <= 80.0)]
        p80 = float(np.percentile(valid_z, 80)) if valid_z.size >= 32 else 12.0
        h, w = depth.shape
        if has_street_actor or (p80 >= 15.0 and w >= h):
            vote = "street"
        elif p80 <= 11.0 and not has_street_actor:
            vote = "indoor"
        else:
            vote = "general"
        self._scene_votes[vote] = self._scene_votes.get(vote, 0) + 1
        if vote == "street" and has_street_actor:
            # Explicit vehicle/traffic-light evidence immediately anchors street mode.
            self._scene_votes["street"] += 1
        # Choose the highest-voted scene type inside the current generation (ties prefer street).
        best = max(("street", "indoor", "general"), key=lambda k: (self._scene_votes.get(k, 0), k == "street"))
        self._scene_type = best
        return best

    @staticmethod
    def _build_live_mesh(
        rgb: np.ndarray,
        depth: np.ndarray,
        dynamic_mask: np.ndarray,
        c2w_gl: np.ndarray,
        hfov_deg: float,
        ground_y: float,
        seq: int,
        *,
        session_id: str = "local",
        generation: int = 1,
        scene_type: str = "street",
    ) -> tuple[dict[str, Any], bytes]:
        """Pack a compact static-masked half-res uint16 cm depth grid (movers masked; indoor walls/floors preserved)."""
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

        if scene_type == "indoor":
            # Preserve indoor walls, railings, floors, and ceilings (up to 4.5 m above floor).
            hood = np.zeros((mh, mw), dtype=bool)
            sky = np.zeros((mh, mw), dtype=bool)
            road_surface = np.zeros((mh, mw), dtype=bool)
            sky_canopy = np.zeros((mh, mw), dtype=bool)
            too_high = (world_y > ground_y + 4.5) | (world_y < ground_y - 0.65)
            max_z = 26.0
        elif scene_type == "general":
            hood = np.zeros((mh, mw), dtype=bool)
            sky = ((ys < mh * 0.44) & (z >= 14.0) & (luma_grad < 8.5) & (chroma < 28.0)) | (
                (ys < mh * 0.18) & (z >= 7.0) & (luma_grad < 14.0)
            )
            road_surface = np.zeros((mh, mw), dtype=bool)
            sky_canopy = np.zeros((mh, mw), dtype=bool)
            too_high = world_y > ground_y + 9.0
            max_z = 42.0
        else:
            # Street scenes: remove only top-border-connected smooth sky (prevents overcast monocular sky
            # curtains without erasing multi-story buildings, trees, streetlamps, or crisp photographic road).
            hood = (ys >= mh * 0.84) & (luma < 48.0) & (luma_grad < 10.0)
            smooth_upper = (ys < mh * 0.56) & (
                ((luma_grad < 4.8) & (z >= 7.5)) | ((ys < mh * 0.16) & (luma_grad < 7.5) & (z >= 4.5))
            )
            if smooth_upper.any():
                lbl, _ = ndimage.label(smooth_upper)
                top_labels = np.unique(lbl[: min(5, mh), :])
                top_labels = top_labels[top_labels > 0]
                sky = np.isin(lbl, top_labels)
                if sky.any():
                    sky = ndimage.binary_dilation(sky, iterations=1) & (ys < mh * 0.58)
            else:
                sky = np.zeros((mh, mw), dtype=bool)
            road_surface = np.zeros((mh, mw), dtype=bool)
            sky_canopy = np.zeros((mh, mw), dtype=bool)
            too_high = world_y > ground_y + 38.0
            max_z = 145.0

        max_edge = 0.15 if scene_type == "street" else 0.09
        keep = (
            np.isfinite(z)
            & (z >= 0.45)
            & (z <= max_z)
            & (~dyn)
            & (~hood)
            & (~sky)
            & (~road_surface)
            & (~sky_canopy)
            & (~too_high)
            & (edges < max_edge)
        )
        sharpness = float(np.mean(luma_grad[keep])) if keep.any() else 0.0
        cm = np.where(keep, np.clip(np.rint(z * 100.0), 1, 65000), 0).astype("<u2")
        payload = cm.tobytes()
        mesh_meta = {
            "session_id": session_id,
            "generation": int(generation),
            "seq": int(seq),
            "width": int(mw),
            "height": int(mh),
            "encoding": "uint16-le",
            "units": "cm",
            "zero_means": "unknown",
            "byte_length": len(payload),
            "hfov_deg": round(float(hfov_deg), 3),
            "ground_y": round(float(ground_y), 3),
            "c2w": [round(float(v), 5) for v in c2w_gl[:3, :4].ravel()],
            "sharpness": round(sharpness, 3),
            "scene_type": scene_type,
        }
        return mesh_meta, payload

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
        session_id: str = "local",
        source_id: str = "default",
        source_frame_id: int | None = None,
        camera_id: str = "default",
        calibration_rev: int = 0,
        target_time_s: float | None = None,
        synthetic: bool = False,
        reset_reason_override: str | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        """Run one causal live-world step and return ``(validated_metadata_dict, DCW2_delta_bytes)``."""
        started = time.perf_counter()
        shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        h, w = shape
        if source_frame_id is None:
            frame_id = self._source_frame_counter
            self._source_frame_counter += 1
        else:
            frame_id = max(0, int(source_frame_id))
            self._source_frame_counter = max(self._source_frame_counter, frame_id + 1)

        scale_changed = self._has_frame and abs(user_scale - self._last_scale) / max(self._last_scale, 1e-6) > 0.02
        hfov_changed = self._has_frame and abs(hfov_deg - self._last_hfov) > 0.25
        shape_changed = self._last_shape is not None and self._last_shape != shape

        reset_reason = "none"
        explicit_reset = force_reset or scale_changed or hfov_changed or shape_changed
        if force_reset:
            reset_reason = reset_reason_override or "client"
        elif shape_changed:
            reset_reason = "shape"
        elif scale_changed or hfov_changed:
            reset_reason = "calibration"
        elif not self._has_frame:
            reset_reason = "init"

        need_reset = explicit_reset or not self._has_frame
        if explicit_reset:
            self.reset(reason=reset_reason)
        self._last_scale = user_scale
        self._last_hfov = hfov_deg
        self._last_shape = shape

        # 1. Inference: metric depth + road object detection.
        t_depth = time.perf_counter()
        raw_depth = self._predict_depth(rgb)
        depth_ms = (time.perf_counter() - t_depth) * 1000.0
        if raw_depth.shape != rgb.shape[:2]:
            raise RuntimeError("Depth size differs from the source frame.")

        t_detect = time.perf_counter()
        raw_det = self._detect_raw(rgb)
        cal_depth = raw_depth.astype(np.float32) * float(user_scale)
        prelim_obs, dynamic_mask = extract_observations(raw_det, rgb, cal_depth, hfov_deg)
        detect_ms = (time.perf_counter() - t_detect) * 1000.0

        # 2. Masked visual odometry + temporal depth-scale lock + scene-cut detection.
        t_odom = time.perf_counter()
        odom = self._odometry.step(rgb, cal_depth, dynamic_mask, hfov_deg, media_time_s)
        odometry_ms = (time.perf_counter() - t_odom) * 1000.0
        if odom.reset:
            if not need_reset:
                self._generation += 1
            self._world.reset()
            self._tracker.reset()
            self._seq = 0
            self._prev_time = None
            self._scene_type = "street"
            self._scene_votes = {"street": 0, "indoor": 0, "general": 0}
            need_reset = True
            if odom.motion_state == "cut":
                reset_reason = "cut"
            elif reset_reason == "none":
                reset_reason = "init"

        # Apply stabilized scale so consecutive frames agree metrically without depth breathing.
        depth_scale = float(odom.depth_scale)
        stable_depth = cal_depth if abs(depth_scale - 1.0) <= 1e-4 else cal_depth * depth_scale

        # 3. Rescale lifted 3D observations by the stabilized depth scale without repeating pixel clustering.
        observations = rescale_observations(prelim_obs, depth_scale, w, h, hfov_deg)
        scene_type = self._classify_scene_type(rgb, stable_depth, observations)

        # Merge detector dynamic mask with camera-motion-compensated residual motion mask.
        residual_mask = odom.residual_motion_mask
        residual_motion_pixels = int(np.count_nonzero(residual_mask)) if residual_mask is not None else 0
        combined_dynamic = (dynamic_mask | residual_mask) if residual_motion_pixels > 0 else dynamic_mask
        map_frozen = not bool(odom.tracking_ok) and not need_reset

        # 4. Carve stale static ghosts, fuse static surfels, evict far-behind window, sample live dynamic pts.
        t_int = time.perf_counter()
        delta = self._world.integrate(
            rgb=rgb,
            depth=stable_depth,
            dynamic_mask=combined_dynamic,
            c2w_gl=odom.c2w_gl,
            hfov_deg=hfov_deg,
            ground_y=odom.ground_y,
            freeze_static=map_frozen,
            scene_type=scene_type,
        )
        integrate_ms = (time.perf_counter() - t_int) * 1000.0

        # 5. Update world-space 3D Kalman object tracks & 2.5 s world-model trajectory rollouts.
        t_track = time.perf_counter()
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
        track_ms = (time.perf_counter() - t_track) * 1000.0

        generation = self._generation
        seq = self._seq
        base_seq: int | None = None if need_reset else (seq - 1)
        self._seq += 1
        self._has_frame = True
        self._prev_time = media_time_s
        self._last_ego_xz = (float(odom.c2w_gl[0, 3]), float(odom.c2w_gl[2, 3]))
        safe_media_s = round(max(0.0, float(media_time_s)), 4)
        safe_target_s = round(max(0.0, float(media_time_s if target_time_s is None else target_time_s)), 4)
        self._last_session_id = session_id
        self._last_source_id = source_id
        self._last_camera_id = camera_id
        self._last_calibration_rev = int(calibration_rev)
        self._last_media_time_s = safe_media_s
        self._last_target_time_s = safe_target_s

        t_mesh = time.perf_counter()
        mesh_full_meta, mesh_bytes = self._build_live_mesh(
            rgb,
            stable_depth,
            combined_dynamic,
            odom.c2w_gl,
            hfov_deg,
            odom.ground_y,
            seq,
            session_id=session_id,
            generation=generation,
            scene_type=scene_type,
        )
        mesh_ms = (time.perf_counter() - t_mesh) * 1000.0
        self._latest_live_mesh = (mesh_full_meta, mesh_bytes)

        t_pack = time.perf_counter()
        delta_bytes = pack_world_delta(delta)
        pack_ms = (time.perf_counter() - t_pack) * 1000.0
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        focal = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        meta: dict[str, Any] = {
            "schema_version": WORLD_SCHEMA_VERSION,
            "session_id": session_id,
            "generation": int(generation),
            "seq": int(seq),
            "base_seq": base_seq,
            "source_id": source_id,
            "source_frame_id": frame_id,
            "camera_id": camera_id,
            "calibration_rev": int(calibration_rev),
            "media_time_s": safe_media_s,
            "target_time_s": safe_target_s,
            "time_unit": "s",
            "reset": bool(need_reset),
            "reset_reason": reset_reason,
            "synthetic": bool(synthetic),
            "intrinsics": {
                "width": w,
                "height": h,
                "hfov_deg": round(float(hfov_deg), 3),
                "fx": round(float(focal), 3),
                "fy": round(float(focal), 3),
                "cx": round((w - 1) * 0.5, 3),
                "cy": round((h - 1) * 0.5, 3),
                "user_scale": round(float(user_scale), 5),
            },
            "mesh": {
                "width": mesh_full_meta["width"],
                "height": mesh_full_meta["height"],
                "encoding": mesh_full_meta["encoding"],
                "units": mesh_full_meta["units"],
                "zero_means": mesh_full_meta["zero_means"],
                "byte_length": mesh_full_meta["byte_length"],
                "hfov_deg": mesh_full_meta["hfov_deg"],
                "ground_y": mesh_full_meta["ground_y"],
                "c2w": mesh_full_meta["c2w"],
                "sharpness": mesh_full_meta["sharpness"],
                "scene_type": mesh_full_meta["scene_type"],
            },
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
                "tracking_ok": bool(odom.tracking_ok),
                "pose_quality": round(float(odom.pose_quality), 3),
                "reproj_error_px": round(float(odom.reproj_error_px), 3),
                "scene_type": scene_type,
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
                "depth_ms": round(depth_ms, 2),
                "detect_ms": round(detect_ms, 2),
                "odometry_ms": round(odometry_ms, 2),
                "integrate_ms": round(integrate_ms, 2),
                "track_ms": round(track_ms, 2),
                "mesh_ms": round(mesh_ms, 2),
                "pack_ms": round(pack_ms, 2),
                "residual_motion_pixels": residual_motion_pixels,
                "map_frozen": map_frozen,
            },
        }
        return meta, delta_bytes

    def process_frame_packet(
        self,
        rgb: np.ndarray,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], bytes]:
        """Run one live-world step and return ``(meta, atomic_DCW3_packet_bytes)`` binding delta + mesh."""
        meta, delta_bytes = self.process_frame(rgb, **kwargs)
        latest_mesh = self._latest_live_mesh
        if latest_mesh is None:
            raise RuntimeError("Live mesh was not produced alongside world frame.")
        mesh_meta, mesh_bytes = latest_mesh
        if mesh_meta["generation"] != meta["generation"] or mesh_meta["seq"] != meta["seq"]:
            raise RuntimeError("Live mesh identity diverged from world frame identity.")
        return meta, pack_world_frame_packet(meta["generation"], meta["seq"], delta_bytes, mesh_bytes)
