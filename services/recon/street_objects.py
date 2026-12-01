"""Road-class detections, depth-clustered foreground masks, and sampled appearance per frame."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ROAD_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"}
DYNAMIC_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

# Illustrative physical dimensions [width, height, length] in metres used as priors when
# single-view monocular boxes only observe one projected cross-section.
CLASS_PRIORS_WHL: dict[str, tuple[float, float, float]] = {
    "car": (1.85, 1.48, 4.35),
    "truck": (2.45, 3.25, 7.6),
    "bus": (2.55, 3.15, 9.6),
    "motorcycle": (0.85, 1.48, 2.05),
    "bicycle": (0.72, 1.50, 1.75),
    "person": (0.58, 1.68, 0.52),
    "traffic light": (0.42, 0.95, 0.42),
}

# Surface-to-center depth offset (metres) along the horizontal viewing ray: monocular depth
# measures the visible near face (bumper/side), whereas 3D actor boxes are anchored at center.
CLASS_CENTER_OFFSET_M: dict[str, float] = {
    "car": 1.45,
    "truck": 2.40,
    "bus": 3.20,
    "motorcycle": 0.60,
    "bicycle": 0.50,
    "person": 0.22,
    "traffic light": 0.0,
}


@dataclass(frozen=True)
class RawDetection:
    """Raw 2D detector output (plus optional pixel-exact instance masks from Mask R-CNN)."""

    boxes: np.ndarray  # (N, 4) pixel coordinates [x0, y0, x1, y1]
    scores: np.ndarray  # (N,) confidence in [0, 1]
    labels: list[str]
    masks: np.ndarray | None = None  # optional (N, H, W) bool instance silhouettes


@dataclass(frozen=True)
class ObjectObservation:
    """One road object lifted to camera-local 3D (Three.js right-handed Y-up, forward -Z)."""

    label: str
    dynamic: bool
    confidence: float
    box: tuple[float, float, float, float]  # normalized [x0, y0, x1, y1]
    depth_m: float | None
    cam_xyz: tuple[float, float, float] | None
    size_whl: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    brake: float


def describe_boxes(boxes: np.ndarray, scores: np.ndarray, labels: list[str], depth: np.ndarray) -> list[dict]:
    """Legacy /depth?traffic=true payload matching preview_detections.schema.json."""
    height, width = depth.shape
    objects = []
    for box, score, label in zip(boxes, scores, labels, strict=True):
        if label not in ROAD_CLASSES or score < 0.65:
            continue
        x0, y0, x1, y1 = np.clip(box / [width, height, width, height], 0, 1)
        if not (x1 > x0 and y1 > y0):
            continue
        dx, dy = (x1 - x0) / 3, (y1 - y0) / 3
        patch = depth[
            int((y0 + dy) * height) : int(np.ceil((y1 - dy) * height)),
            int((x0 + dx) * width) : int(np.ceil((x1 - dx) * width)),
        ]
        valid = patch[np.isfinite(patch) & (patch >= 0.1) & (patch <= 80)]
        objects.append(
            {
                "label": label,
                "confidence": float(score),
                "box": [float(v) for v in (x0, y0, x1, y1)],
                "depth_m": float(np.median(valid)) if valid.size else None,
            }
        )
        if len(objects) == 16:
            break
    return objects


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable square dilation using pure NumPy shifts (identical to 2D box dilation)."""
    if radius <= 0 or not mask.any():
        return mask
    horiz = mask.copy()
    w = mask.shape[1]
    for dx in range(1, radius + 1):
        horiz[:, dx:] |= mask[:, : w - dx]
        horiz[:, : w - dx] |= mask[:, dx:]
    out = horiz.copy()
    h = mask.shape[0]
    for dy in range(1, radius + 1):
        out[dy:, :] |= horiz[: h - dy, :]
        out[: h - dy, :] |= horiz[dy:, :]
    return out


def rescale_observations(
    observations: list[ObjectObservation],
    depth_scale: float,
    width: int,
    height: int,
    hfov_deg: float,
) -> list[ObjectObservation]:
    """Scale lifted 3D positions and sizes in place of re-running pixel clustering when temporal depth scale updates."""
    if abs(depth_scale - 1.0) <= 1e-4 or not observations:
        return observations
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    scaled: list[ObjectObservation] = []
    for obs in observations:
        if obs.depth_m is None or obs.cam_xyz is None:
            scaled.append(obs)
            continue
        new_depth = obs.depth_m * depth_scale
        cx, cy, cz = obs.cam_xyz
        x0, y0, x1, y1 = obs.box
        prior_w, prior_h, prior_l = CLASS_PRIORS_WHL[obs.label]
        obs_w = (x1 - x0) * width * new_depth / focal
        obs_h = (y1 - y0) * height * new_depth / focal
        w_m = float(np.clip(0.35 * obs_w + 0.65 * prior_w, prior_w * 0.72, prior_w * 1.45))
        h_m = float(np.clip(0.35 * obs_h + 0.65 * prior_h, prior_h * 0.75, prior_h * 1.35))
        scaled.append(
            ObjectObservation(
                label=obs.label,
                dynamic=obs.dynamic,
                confidence=obs.confidence,
                box=obs.box,
                depth_m=float(new_depth),
                cam_xyz=(float(cx * depth_scale), float(cy * depth_scale), float(cz * depth_scale)),
                size_whl=(w_m, h_m, prior_l),
                color_rgb=obs.color_rgb,
                brake=obs.brake,
            )
        )
    return scaled


def _sample_color_and_brake(
    rgb_crop: np.ndarray,
    fg_mask: np.ndarray,
    label: str,
) -> tuple[tuple[int, int, int], float]:
    """Estimate dominant body sRGB color and heuristic rear brake/signal glow in [0, 1]."""
    pixels = rgb_crop[fg_mask] if fg_mask.any() else rgb_crop.reshape(-1, 3)
    if pixels.size == 0:
        return (175, 190, 188), 0.0
    if label == "traffic light":
        # Pick the brightest saturated lens pixels so red/green signals show cleanly.
        r = pixels[:, 0].astype(np.float32)
        g = pixels[:, 1].astype(np.float32)
        b = pixels[:, 2].astype(np.float32)
        lum = 0.3 * r + 0.59 * g + 0.11 * b
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        score = lum + 1.4 * sat
        top = pixels[score >= np.percentile(score, 85)]
        med = np.median(top, axis=0) if len(top) else np.median(pixels, axis=0)
        color = tuple(int(np.clip(round(v), 0, 255)) for v in med)
        glow = float(np.clip((float(np.max(med)) - 80.0) / 150.0, 0.0, 1.0))
        return color, glow
    # Vehicle / person body: trim top/bottom luminance extremes (windshield speculars & wheel wells).
    lum = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    lo, hi = np.percentile(lum, [18, 86])
    mid = pixels[(lum >= lo) & (lum <= hi)]
    chosen = mid if len(mid) >= 8 else pixels
    med = np.median(chosen, axis=0)
    color = tuple(int(np.clip(round(v), 0, 255)) for v in med)
    brake = 0.0
    if label in {"car", "truck", "bus", "motorcycle"} and rgb_crop.shape[0] >= 4:
        # Taillights sit in the middle-lower band of the vehicle crop; measure red dominance.
        h = rgb_crop.shape[0]
        band = rgb_crop[int(h * 0.35) : int(math.ceil(h * 0.80))]
        band_fg = fg_mask[int(h * 0.35) : int(math.ceil(h * 0.80))]
        bp = band[band_fg] if band_fg.any() else band.reshape(-1, 3)
        if len(bp):
            r = bp[:, 0].astype(np.float32)
            gb = np.maximum(bp[:, 1], bp[:, 2]).astype(np.float32)
            red_excess = (r - gb) * (r > 135)
            hot = float(np.mean(red_excess > 55.0))
            peak = float(np.percentile(red_excess, 96)) / 140.0
            brake = float(np.clip(min(peak, hot * 8.0 + 0.25 * peak), 0.0, 1.0))
    return color, brake


def extract_observations(
    raw: RawDetection,
    rgb: np.ndarray,
    depth: np.ndarray,
    hfov_deg: float,
    *,
    score_thresh: float = 0.55,
    max_objects: int = 24,
    mask_dilate_px: int = 4,
) -> tuple[list[ObjectObservation], np.ndarray]:
    """Lift raw 2D detections to 3D camera-space observations and build a dynamic exclusion mask.

    Depth-clustered foreground gating inside each dynamic bounding box separates the moving
    road user from deeper background pixels (road, buildings) visible inside the box corners.
    """
    height, width = depth.shape
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    dynamic_mask = np.zeros((height, width), dtype=bool)
    observations: list[ObjectObservation] = []

    order = np.argsort(-raw.scores)
    for idx in order:
        score = float(raw.scores[idx])
        label = raw.labels[int(idx)]
        if label not in ROAD_CLASSES or score < score_thresh:
            continue
        x0, y0, x1, y1 = np.clip(raw.boxes[idx] / [width, height, width, height], 0.0, 1.0)
        if not (x1 > x0 and y1 > y0):
            continue
        px0 = int(math.floor(x0 * width))
        py0 = int(math.floor(y0 * height))
        px1 = min(width, int(math.ceil(x1 * width)))
        py1 = min(height, int(math.ceil(y1 * height)))
        if px1 <= px0 or py1 <= py0:
            continue

        depth_crop = depth[py0:py1, px0:px1]
        rgb_crop = rgb[py0:py1, px0:px1]
        is_dynamic = label in DYNAMIC_CLASSES
        prior_w, prior_h, prior_l = CLASS_PRIORS_WHL[label]

        # Prefer pixel-exact Mask R-CNN silhouette when available; fall back to central-third depth sampling.
        inst_mask: np.ndarray | None = None
        if raw.masks is not None and int(idx) < len(raw.masks):
            candidate = raw.masks[int(idx)][py0:py1, px0:px1]
            if candidate.shape == depth_crop.shape and int(np.count_nonzero(candidate)) >= 12:
                inst_mask = candidate

        if inst_mask is not None:
            masked_z = depth_crop[inst_mask]
            valid_z = masked_z[np.isfinite(masked_z) & (masked_z >= 0.1) & (masked_z <= 80.0)]
            depth_m = float(np.percentile(valid_z, 42)) if valid_z.size else None
        else:
            dx, dy = (x1 - x0) / 3.0, (y1 - y0) / 3.0
            cx0 = max(px0, int((x0 + dx) * width))
            cy0 = max(py0, int((y0 + dy) * height))
            cx1 = min(px1, max(cx0 + 1, int(math.ceil((x1 - dx) * width))))
            cy1 = min(py1, max(cy0 + 1, int(math.ceil((y1 - dy) * height))))
            center_patch = depth[cy0:cy1, cx0:cx1]
            valid_center = center_patch[np.isfinite(center_patch) & (center_patch >= 0.1) & (center_patch <= 80.0)]
            depth_m = float(np.median(valid_center)) if valid_center.size else None

        if depth_m is not None:
            valid_crop = np.isfinite(depth_crop) & (depth_crop >= 0.1) & (depth_crop <= 80.0)
            if inst_mask is not None:
                fg_mask = inst_mask
                if is_dynamic:
                    dynamic_mask[py0:py1, px0:px1] |= inst_mask
            else:
                # Depth-clustered foreground band around the object median when only 2D boxes exist.
                band = max(1.2, 0.22 * depth_m, prior_l * 0.55)
                fg_mask = valid_crop & (depth_crop <= depth_m + band) & (depth_crop >= max(0.1, depth_m - band))
                if is_dynamic:
                    dx, dy = (x1 - x0) / 3.0, (y1 - y0) / 3.0
                    cx0 = max(px0, int((x0 + dx) * width))
                    cy0 = max(py0, int((y0 + dy) * height))
                    cx1 = min(px1, max(cx0 + 1, int(math.ceil((x1 - dx) * width))))
                    cy1 = min(py1, max(cy0 + 1, int(math.ceil((y1 - dy) * height))))
                    dynamic_mask[py0:py1, px0:px1] |= fg_mask
                    dynamic_mask[cy0:cy1, cx0:cx1] = True

            # Shift horizontal XZ from visible near surface (bumper/side) back to estimated 3D center
            # while keeping Y anchored at the observed wheel/ground contact depth so vehicles never sink.
            surface_depth = depth_m
            offset_m = CLASS_CENTER_OFFSET_M[label] * min(1.0, surface_depth / 5.0)
            center_depth = surface_depth + offset_m
            u_mid = 0.5 * (x0 + x1) * width
            v_bot = y1 * height if is_dynamic else 0.5 * (y0 + y1) * height
            cam_x = ((u_mid - width * 0.5) * center_depth) / focal
            cam_y = ((height * 0.5 - v_bot) * surface_depth) / focal
            cam_z = -center_depth
            cam_xyz: tuple[float, float, float] | None = (float(cam_x), float(cam_y), float(cam_z))
            obs_w = (x1 - x0) * width * center_depth / focal
            obs_h = (y1 - y0) * height * surface_depth / focal
            w_m = float(np.clip(0.35 * obs_w + 0.65 * prior_w, prior_w * 0.72, prior_w * 1.45))
            h_m = float(np.clip(0.35 * obs_h + 0.65 * prior_h, prior_h * 0.75, prior_h * 1.35))
            size_whl = (w_m, h_m, prior_l)
            depth_m = center_depth
        else:
            fg_mask = inst_mask if inst_mask is not None else np.ones(depth_crop.shape, dtype=bool)
            if is_dynamic:
                dynamic_mask[py0:py1, px0:px1] |= fg_mask
            cam_xyz = None
            size_whl = (prior_w, prior_h, prior_l)

        color_rgb, brake = _sample_color_and_brake(rgb_crop, fg_mask, label)
        observations.append(
            ObjectObservation(
                label=label,
                dynamic=is_dynamic,
                confidence=score,
                box=(float(x0), float(y0), float(x1), float(y1)),
                depth_m=depth_m,
                cam_xyz=cam_xyz,
                size_whl=size_whl,
                color_rgb=color_rgb,
                brake=brake,
            )
        )
        if len(observations) == max_objects:
            break

    if mask_dilate_px > 0 and dynamic_mask.any():
        dynamic_mask = _dilate_mask(dynamic_mask, mask_dilate_px)
    return observations, dynamic_mask


def load_raw_detector(
    device: object,
    *,
    prefer_masks: bool = True,
) -> Callable[[np.ndarray], RawDetection]:
    """Load Mask R-CNN v2 (pixel-exact silhouettes) with graceful Faster R-CNN v2 fallback under BF16 CUDA."""
    import torch
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        MaskRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
        maskrcnn_resnet50_fpn_v2,
    )

    use_masks = False
    model = None
    categories: list[str] = []
    if prefer_masks:
        try:
            m_weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            model = (
                maskrcnn_resnet50_fpn_v2(
                    weights=m_weights,
                    min_size=384,
                    max_size=864,
                    box_detections_per_img=36,
                    box_score_thresh=0.55,
                )
                .to(device)
                .eval()
            )
            categories = m_weights.meta["categories"]
            use_masks = True
        except Exception as exc:
            print(f"Mask R-CNN unavailable ({exc}); falling back to Faster R-CNN v2.", flush=True)

    if model is None:
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        model = (
            fasterrcnn_resnet50_fpn_v2(
                weights=weights, min_size=384, max_size=864, box_detections_per_img=40, box_score_thresh=0.55
            )
            .to(device)
            .eval()
        )
        categories = weights.meta["categories"]

    use_bf16 = getattr(device, "type", "") == "cuda"

    def run(rgb: np.ndarray) -> RawDetection:
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).float().div_(255)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            found = model([image])[0]
        masks_np: np.ndarray | None = None
        if use_masks and "masks" in found and len(found["masks"]):
            masks_np = (found["masks"][:, 0] >= 0.45).cpu().numpy()
        return RawDetection(
            boxes=found["boxes"].float().cpu().numpy(),
            scores=found["scores"].float().cpu().numpy(),
            labels=[categories[i] for i in found["labels"].tolist()],
            masks=masks_np,
        )

    run.detector_name = "maskrcnn_resnet50_fpn_v2" if use_masks else "fasterrcnn_resnet50_fpn_v2"  # type: ignore[attr-defined]
    return run


def load_detector(device: object) -> Callable[[np.ndarray, np.ndarray], list[dict]]:
    """Legacy wrapper for /depth?traffic=true."""
    raw_run = load_raw_detector(device)

    def run(rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        found = raw_run(rgb)
        return describe_boxes(found.boxes, found.scores, found.labels, depth)

    return run
