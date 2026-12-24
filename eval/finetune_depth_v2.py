"""Finetune Depth-Anything-V2-Metric-Outdoor-Large with LoRA + DPT head on DAYCUBE's metric depth data.

Enforces a strict temporal train/held-out split aligned with ``eval/preview_depth_accuracy.py``:
- Train: early prefix of the October 24 iPhone LiDAR trail (frame indices < 940) + early prefix of the
  rendered town (indices 0..23), regularized with a scale-invariant relative-structure teacher anchor
  on early ``front-camera.mp4`` frames so unseen dashcams keep crisp geometry.
- Held-out evaluation (never touched during training): the exact 36 late trail frames + 36 late town
  frames from ``eval/preview_depth_accuracy.py``, plus zero-shot structure/ground-height checks on
  unseen late frames of ``front-camera.mp4``.

Saves a compact mergeable adapter to ``.cache/finetuned/dav2-metric-lora.pt`` (zero inference overhead
once merged into base weights) and writes before/after metrics to JSON.

For evaluation only: the authors license the Large model under CC BY-NC 4.0, and an adapter trained on it with it. The live world runs
the Small model (Apache-2.0) unless it is started with ``--depth-model large``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "recon"))
from ingest.moments.media import probe  # noqa: E402
from ingest.splat import dataset  # noqa: E402
from lora import inject_lora, save_adapter  # noqa: E402

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
DEFAULT_SIM_ZIP = ROOT / "test-results" / "claude-bundle" / "2026-11-27-scan-video" / "sim-benchmark.zip"
DEFAULT_DASHCAM = ROOT / "exports" / "street-view" / "front-camera.mp4"
DEFAULT_OUT = ROOT / ".cache" / "finetuned" / "dav2-metric-lora.pt"
DEFAULT_REPORT = ROOT / "exports" / "street-view" / "finetune-dav2-report.json"


def _resize_depth(depth: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(depth).resize(size, Image.Resampling.NEAREST))


def load_trail_split(
    capture: Path, max_train: int = 160
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Return strictly disjoint (train_early, eval_late_36) RGB/LiDAR pairs matching preview_depth_accuracy.py."""
    video = capture / "rgb.mp4"
    stream = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    w, h = stream["width"], stream["height"]
    odom = dataset.read_odometry(capture, w, h)
    size = (384, round(384 * h / w))

    # Exact 48 eval indices used by eval/preview_depth_accuracy.py; final 36 are strictly held out!
    eval48 = np.linspace(30, len(odom.t) - 2, 48, dtype=int)
    cutoff = int(eval48[11])  # last calibration-prefix index; held-out starts at eval48[12]
    eval_indices = eval48[12:]
    assert int(eval_indices[0]) > cutoff + 20, "Temporal gap check failed for trail split"

    train_candidates = np.linspace(30, cutoff, min(max_train, cutoff - 30 + 1), dtype=int)
    train_candidates = np.unique(train_candidates)

    def _fetch(indices: np.ndarray, min_valid: int) -> list[tuple[np.ndarray, np.ndarray]]:
        rgbs, found = dataset.frames_at(video, indices, size)
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, ok, rgb in zip(indices, found, rgbs, strict=True):
            if not ok:
                continue
            name = f"{odom.frame[idx]:06d}.png"
            dpath = capture / "depth" / name
            cpath = capture / "confidence" / name
            if not dpath.is_file() or not cpath.is_file():
                continue
            with Image.open(dpath) as im, Image.open(cpath) as conf:
                z = np.array(im, dtype=np.float32) * 0.001
                z[(np.asarray(conf) != 2) | (z < 0.2) | (z > 5.5)] = 0.0
            zr = _resize_depth(z, size)
            if int(np.count_nonzero(zr > 0.0)) >= min_valid:
                pairs.append((rgb, zr))
        return pairs

    train_pairs = _fetch(train_candidates, min_valid=512)
    eval_pairs = _fetch(eval_indices, min_valid=128)
    return train_pairs, eval_pairs


def load_town_split(archive: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Return strictly disjoint (train_0_23, eval_late_36) RGB/metric-depth pairs matching preview_depth_accuracy.py."""
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "walk.mp4"
        video.write_bytes(z.read("truth/walk.mp4"))
        source = json.loads(z.read("truth/poses.json"))["phone"]
        n_total = len(source["frames"])
        size = (384, 216)

        eval48 = np.linspace(0, n_total - 1, 48, dtype=int)
        cutoff = int(eval48[11])
        eval_indices = eval48[12:]
        train_indices = np.arange(0, cutoff + 1, dtype=int)
        assert int(eval_indices[0]) > int(train_indices[-1]), "Temporal gap check failed for town split"

        all_idx = np.unique(np.concatenate([train_indices, eval_indices]))
        rgbs, found = dataset.frames_at(video, all_idx, size)
        rgb_map = {int(i): rgb for i, ok, rgb in zip(all_idx, found, rgbs, strict=True) if ok}

        def _load(indices: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for i in indices.tolist():
                if i not in rgb_map:
                    continue
                with Image.open(io.BytesIO(z.read(f"truth/depth/phone/{i:04d}.png"))) as im:
                    truth = np.array(im, dtype=np.float32) * 0.002
                truth[(truth < 0.2) | (truth > 50.0)] = 0.0
                out.append((rgb_map[i], _resize_depth(truth, size)))
            return out

        return _load(train_indices), _load(eval_indices)


def load_dashcam_frames(video: Path, timestamps_s: list[float], long_side: int = 384) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for t_s in timestamps_s:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{t_s:.2f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
        )
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            nh = int(round(h * long_side / w))
            frames.append(np.asarray(rgb.resize((long_side, nh), Image.Resampling.BILINEAR)))
    return frames


def _preprocess_batch(
    rgbs: list[np.ndarray],
    processor: Any,
    device: torch.device,
) -> torch.Tensor:
    inputs = processor(images=[np.ascontiguousarray(r) for r in rgbs], return_tensors="pt")
    return inputs["pixel_values"].to(device)


@torch.inference_mode()
def predict_depth_np(model: torch.nn.Module, processor: Any, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = rgb.shape[:2]
    pv = _preprocess_batch([rgb], processor, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(pixel_values=pv).predicted_depth
    raw = out.float()
    if raw.dim() == 2:
        raw = raw[None]
    resized = F.interpolate(raw[:, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return resized.cpu().numpy()


def evaluate_pairs(
    model: torch.nn.Module,
    processor: Any,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out raw & median-scaled AbsRel, p90 AbsRel, SiLog, and delta<1.25 accuracy."""
    raw_meds: list[float] = []
    raw_p90s: list[float] = []
    cal_meds: list[float] = []
    cal_p90s: list[float] = []
    d1_raw: list[float] = []
    d1_cal: list[float] = []
    silogs: list[float] = []
    scales: list[float] = []

    for rgb, truth in pairs:
        pred = predict_depth_np(model, processor, rgb, device)
        mask = (truth > 0.0) & np.isfinite(pred) & (pred > 0.05)
        if int(mask.sum()) < 128:
            continue
        p = pred[mask].astype(np.float64)
        t = truth[mask].astype(np.float64)

        rel_raw = np.abs(p - t) / t
        raw_meds.append(float(np.median(rel_raw)))
        raw_p90s.append(float(np.percentile(rel_raw, 90)))
        d1_raw.append(float(np.mean(np.maximum(p / t, t / p) < 1.25)))

        scale = float(np.median(t / p))
        scales.append(scale)
        ps = p * scale
        rel_cal = np.abs(ps - t) / t
        cal_meds.append(float(np.median(rel_cal)))
        cal_p90s.append(float(np.percentile(rel_cal, 90)))
        d1_cal.append(float(np.mean(np.maximum(ps / t, t / ps) < 1.25)))

        log_diff = np.log(np.maximum(p, 1e-3)) - np.log(np.maximum(t, 1e-3))
        silogs.append(float(np.sqrt(max(0.0, np.mean(log_diff**2) - np.mean(log_diff) ** 2))))

    return {
        "frames": len(raw_meds),
        "raw_absrel_med_pct": round(100.0 * float(np.median(raw_meds)), 2),
        "raw_absrel_p90_pct": round(100.0 * float(np.median(raw_p90s)), 2),
        "raw_delta1_pct": round(100.0 * float(np.mean(d1_raw)), 2),
        "cal_absrel_med_pct": round(100.0 * float(np.median(cal_meds)), 2),
        "cal_absrel_p90_pct": round(100.0 * float(np.median(cal_p90s)), 2),
        "cal_delta1_pct": round(100.0 * float(np.mean(d1_cal)), 2),
        "silog": round(float(np.mean(silogs)), 4),
        "median_scale_ratio": round(float(np.median(scales)), 3),
    }


def evaluate_dashcam_zeroshot(
    model: torch.nn.Module,
    processor: Any,
    frames: list[np.ndarray],
    teacher_depths: list[np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    """Verify zero-shot dashcam preserves relative structure while improving metric road height."""
    from odometry import estimate_ground_y

    corrs: list[float] = []
    ground_ys: list[float] = []
    eye = np.eye(4, dtype=np.float64)
    for rgb, t_depth in zip(frames, teacher_depths, strict=True):
        pred = predict_depth_np(model, processor, rgb, device)
        ok = np.isfinite(pred) & (pred > 0.2) & (t_depth > 0.2)
        lp = np.log(pred[ok].astype(np.float64))
        lt = np.log(t_depth[ok].astype(np.float64))
        corr = float(np.corrcoef(lp, lt)[0, 1])
        corrs.append(corr)
        gy = estimate_ground_y(pred, np.zeros(pred.shape, dtype=bool), 75.0, eye)
        if gy is not None:
            ground_ys.append(float(gy))
    return {
        "frames": len(frames),
        "log_depth_corr_with_base": round(float(np.mean(corrs)), 4),
        "median_ground_y_m": round(float(np.median(ground_ys)), 3) if ground_ys else 0.0,
    }


def depth_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, *, metric_weight: float = 1.0
) -> torch.Tensor:
    """Combined Scale-Invariant Log + Metric Log-L1 + AbsRel + Spatial Gradient Matching loss."""
    p = pred.clamp(min=0.05)
    t = target.clamp(min=0.05)
    diff = torch.log(p) - torch.log(t)
    m_diff = diff[mask]
    if m_diff.numel() < 16:
        return pred.sum() * 0.0

    # Scale-invariant variance + metric log-L1 + relative error.
    silog = torch.sqrt((m_diff**2).mean() - 0.5 * (m_diff.mean() ** 2) + 1e-6)
    metric_l1 = m_diff.abs().mean()
    absrel = ((p[mask] - t[mask]).abs() / t[mask]).clamp(max=4.0).mean()

    # Spatial gradient matching on valid adjacent pixel pairs to keep edges sharp.
    gx_m = mask[:, :, 1:] & mask[:, :, :-1]
    gy_m = mask[:, 1:, :] & mask[:, :-1, :]
    gx = (diff[:, :, 1:] - diff[:, :, :-1]).abs()[gx_m].mean() if gx_m.any() else pred.new_tensor(0.0)
    gy = (diff[:, 1:, :] - diff[:, :-1, :]).abs()[gy_m].mean() if gy_m.any() else pred.new_tensor(0.0)
    grad = 0.5 * (gx + gy)

    if metric_weight <= 0.0:
        # Pure relative structure distillation anchor (scale-invariant).
        return silog + 0.5 * grad
    return 0.45 * silog + metric_weight * (0.45 * metric_l1 + 0.35 * absrel) + 0.25 * grad


def augment_pair(rgb: np.ndarray, depth: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        depth = np.ascontiguousarray(depth[:, ::-1])
    # Mild photometric jitter (never modifies metric depth).
    gain = float(rng.uniform(0.88, 1.12))
    bias = float(rng.uniform(-10.0, 10.0))
    rgb_aug = np.clip(rgb.astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)
    return rgb_aug, depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="The Stray Scanner folder of a LiDAR walk outdoors")
    parser.add_argument("--sim-zip", type=Path, default=DEFAULT_SIM_ZIP)
    parser.add_argument("--dashcam", type=Path, default=DEFAULT_DASHCAM)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading datasets & base {MODEL_ID} on {device} …", flush=True)

    trail_train, trail_eval = load_trail_split(args.capture)
    town_train, town_eval = load_town_split(args.sim_zip)
    dash_anchor_frames = load_dashcam_frames(args.dashcam, [float(t) for t in np.linspace(0.5, 11.5, 20)])
    dash_eval_frames = load_dashcam_frames(args.dashcam, [19.5, 20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5])
    print(
        f"Splits: trail train={len(trail_train)} / eval={len(trail_eval)}; "
        f"town train={len(town_train)} / eval={len(town_eval)}; "
        f"dashcam anchor={len(dash_anchor_frames)} / zeroshot_eval={len(dash_eval_frames)}",
        flush=True,
    )

    processor = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, local_files_only=True).to(device)
    model.eval()

    # Cache frozen teacher predictions on dashcam anchors + zero-shot dashcam eval frames BEFORE training.
    dash_anchor_depths = [predict_depth_np(model, processor, f, device) for f in dash_anchor_frames]
    dash_eval_teacher = [predict_depth_np(model, processor, f, device) for f in dash_eval_frames]

    t_eval0 = time.perf_counter()
    before = {
        "trail_heldout": evaluate_pairs(model, processor, trail_eval, device),
        "town_heldout": evaluate_pairs(model, processor, town_eval, device),
        "dashcam_zeroshot": evaluate_dashcam_zeroshot(model, processor, dash_eval_frames, dash_eval_teacher, device),
    }
    print(f"BEFORE ({time.perf_counter() - t_eval0:.1f}s): {json.dumps(before)}", flush=True)

    # Freeze backbone + neck; inject LoRA on all 96 ViT-Large attention projections + unfreeze DPT head.
    for p in model.parameters():
        p.requires_grad_(False)
    injected = inject_lora(
        model,
        target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"),
        name_filter="backbone.encoder.layer.",
        rank=args.rank,
        alpha=float(args.rank * 2),
        dropout=0.05,
    )
    for name, p in model.named_parameters():
        if name.startswith("head."):
            p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"Injected {len(injected)} LoRA layers (rank={args.rank}) + unfrozen head: "
        f"{n_trainable / 1e6:.2f}M / {n_total / 1e6:.1f}M trainable params",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    warmup = max(10, args.steps // 12)

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train = time.perf_counter()
    losses: list[float] = []

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)

        # Sample balanced multi-domain batch: 2 LiDAR trail + 1 rendered town + 1 dashcam structure anchor.
        tr_idx = rng.integers(0, len(trail_train), size=2)
        tw_idx = int(rng.integers(0, len(town_train)))
        dc_idx = int(rng.integers(0, len(dash_anchor_frames)))

        step_loss = torch.tensor(0.0, device=device)

        # 1. iPhone LiDAR metric supervision (2 frames).
        tr_rgbs, tr_depths = [], []
        for idx in tr_idx:
            r, d = augment_pair(*trail_train[int(idx)], rng)
            tr_rgbs.append(r)
            tr_depths.append(d)
        pv_tr = _preprocess_batch(tr_rgbs, processor, device)
        gt_tr = torch.from_numpy(np.stack(tr_depths)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_tr = model(pixel_values=pv_tr).predicted_depth
        pred_tr = F.interpolate(out_tr.float()[:, None], size=gt_tr.shape[-2:], mode="bilinear", align_corners=False)[
            :, 0
        ]
        loss_tr = depth_loss(pred_tr, gt_tr, gt_tr > 0.0, metric_weight=1.0)
        step_loss = step_loss + 0.45 * loss_tr

        # 2. Rendered town metric supervision (0.2..50 m wide-range outdoor scale!).
        tw_r, tw_d = augment_pair(*town_train[tw_idx], rng)
        pv_tw = _preprocess_batch([tw_r], processor, device)
        gt_tw = torch.from_numpy(tw_d[None]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_tw = model(pixel_values=pv_tw).predicted_depth
        pred_tw = F.interpolate(out_tw.float()[:, None], size=gt_tw.shape[-2:], mode="bilinear", align_corners=False)[
            :, 0
        ]
        loss_tw = depth_loss(pred_tw, gt_tw, gt_tw > 0.0, metric_weight=1.0)
        step_loss = step_loss + 0.40 * loss_tw

        # 3. Dashcam relative-structure distillation anchor (scale-invariant: preserves sharp vehicles/buildings).
        dc_r, dc_d = augment_pair(dash_anchor_frames[dc_idx], dash_anchor_depths[dc_idx], rng)
        pv_dc = _preprocess_batch([dc_r], processor, device)
        gt_dc = torch.from_numpy(dc_d[None]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_dc = model(pixel_values=pv_dc).predicted_depth
        pred_dc = F.interpolate(out_dc.float()[:, None], size=gt_dc.shape[-2:], mode="bilinear", align_corners=False)[
            :, 0
        ]
        loss_dc = depth_loss(pred_dc, gt_dc, gt_dc > 0.2, metric_weight=0.0)
        step_loss = step_loss + 0.50 * loss_dc

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(float(step_loss.detach().cpu()))
        if (step + 1) % 40 == 0 or step == 0:
            print(
                f"  step {step + 1:3d}/{args.steps}  loss={np.mean(losses[-20:]):.4f}  "
                f"tr={float(loss_tr.detach()):.3f} tw={float(loss_tw.detach()):.3f} dc={float(loss_dc.detach()):.3f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    train_s = time.perf_counter() - t_train
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    model.eval()
    after = {
        "trail_heldout": evaluate_pairs(model, processor, trail_eval, device),
        "town_heldout": evaluate_pairs(model, processor, town_eval, device),
        "dashcam_zeroshot": evaluate_dashcam_zeroshot(model, processor, dash_eval_frames, dash_eval_teacher, device),
    }
    print(f"AFTER ({train_s:.1f}s train, peak_vram={peak_vram_gb:.2f} GB): {json.dumps(after)}", flush=True)

    config = {
        "base_model": MODEL_ID,
        "rank": args.rank,
        "alpha": float(args.rank * 2),
        "target_suffixes": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "extra_prefixes": ["head."],
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
    }
    report = {
        "base_model": MODEL_ID,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(train_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "trainable_params": n_trainable,
        "total_params": n_total,
        "splits": {
            "trail_train": len(trail_train),
            "trail_eval_heldout": len(trail_eval),
            "town_train": len(town_train),
            "town_eval_heldout": len(town_eval),
            "dashcam_anchor": len(dash_anchor_frames),
            "dashcam_zeroshot_eval": len(dash_eval_frames),
        },
        "loss_start": round(float(np.mean(losses[:10])), 4),
        "loss_end": round(float(np.mean(losses[-20:])), 4),
        "before": before,
        "after": after,
        "adapter_path": str(args.out),
    }

    save_adapter(args.out, model, config=config, extra_prefixes=("head.",), metrics=after)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved adapter {args.out} ({size_mb:.1f} MiB) and report {args.report}", flush=True)


if __name__ == "__main__":
    main()
