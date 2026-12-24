"""Finetune Wan2.1-VACE-1.3B with pure-PyTorch LoRA for DAYCUBE BEV road & chase street completion.

Constructs a self-supervised masked street completion dataset from local recordings with strict
temporal train/held-out splits:
- Chase / novel-view street frames (512x320, conditioned on live reference frame + cached chase_street prompt):
  early frames from ``front-camera.mp4`` (day & dusk) + ``sim-truth-behind-1/2.zip``; late frames held out.
- Overhead / BEV street frames (320x320, conditioned on cached bev_road prompt):
  early frames from ``sim-truth-above-1/2.zip``; late frames held out.

Pre-encodes all VAE latents & VACE control tensors once, unloads VAE while training LoRA (rank=8 on
``attn1`` Q/K/V/O + VACE ``proj_out``) with exact Wan 2.1 Rectified Flow velocity matching (flow_shift=3.0),
evaluates held-out flow loss AND 8-step masked-region PSNR/MAE before vs. after, and saves a compact
mergeable adapter to ``.cache/finetuned/vace-street-lora.pt``.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "recon"))
from lora import inject_lora, save_adapter  # noqa: E402
from world_diffusion import (  # noqa: E402
    DEFAULT_PROMPT_CACHE,
    prepare_prompt_cache,
    resolve_vace_model_dir,
)

DEFAULT_DASHCAM = ROOT / "exports" / "street-view" / "front-camera.mp4"
DEFAULT_BUNDLE = ROOT / "test-results" / "claude-bundle" / "2026-11-27-scan-video"
DEFAULT_OUT = ROOT / ".cache" / "finetuned" / "vace-street-lora.pt"
DEFAULT_REPORT = ROOT / "exports" / "street-view" / "finetune-vace-report.json"
DEFAULT_COMPARE_DIR = ROOT / "exports" / "street-view" / "diffusion-test"


@dataclass
class MaskedSample:
    name: str
    prompt_key: str  # "chase_street" | "bev_road"
    target_rgb: np.ndarray  # (H, W, 3) uint8 ground-truth full image
    mask_bool: np.ndarray  # (H, W) bool True = masked (paint target)
    ref_rgb: np.ndarray | None  # optional reference camera frame (H, W, 3) uint8
    width: int
    height: int


def _grab_video_frames(
    video: Path,
    timestamps_s: list[float],
    size_wh: tuple[int, int],
    *,
    crop_top_frac: float = 0.0,
    crop_bot_frac: float = 0.0,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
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
            rgb_im = im.convert("RGB")
            if crop_top_frac > 0.0 or crop_bot_frac > 0.0:
                iw, ih = rgb_im.size
                y0 = int(round(ih * crop_top_frac))
                y1 = max(y0 + 16, int(round(ih * (1.0 - crop_bot_frac))))
                rgb_im = rgb_im.crop((0, y0, iw, y1))
            out.append(np.asarray(rgb_im.resize(size_wh, Image.Resampling.BILINEAR)))
    return out


def _load_zip_images(zip_paths: list[Path], size_wh: tuple[int, int]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for zp in zip_paths:
        if not zp.is_file():
            continue
        with zipfile.ZipFile(zp) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg")))
            for name in names:
                with Image.open(io.BytesIO(z.read(name))) as im:
                    out.append(np.asarray(im.convert("RGB").resize(size_wh, Image.Resampling.BILINEAR)))
    return out


def _make_chase_mask(h: int, w: int, variant: int) -> np.ndarray:
    """Create realistic 3D-world chase-view unseen masks (keep center road/horizon wedge, mask sky/sides/foreground)."""
    mask = np.ones((h, w), dtype=bool)
    # Observed camera frustum footprint in chase view: central road + mid-horizon band.
    if variant % 3 == 0:
        mask[int(h * 0.34) : int(h * 0.78), int(w * 0.18) : int(w * 0.82)] = False
    elif variant % 3 == 1:
        # Trapezoidal road wedge + side trees (like real live WebGL2 chase renders).
        yy, xx = np.mgrid[0:h, 0:w]
        y_norm = yy / max(1, h - 1)
        x_abs = np.abs((xx / max(1, w - 1)) - 0.5)
        wedge = (y_norm >= 0.36) & (y_norm <= 0.82) & (x_abs <= 0.16 + 0.36 * (y_norm - 0.30))
        mask[wedge] = False
    else:
        # Left/right + top sky masked, keeping central street corridor + bottom road.
        mask[int(h * 0.38) : int(h * 0.90), int(w * 0.22) : int(w * 0.78)] = False
    return mask


def _make_bev_mask(h: int, w: int, variant: int) -> np.ndarray:
    """Create realistic single-camera BEV blind-spot masks (keep forward cone, mask behind/sides/holes)."""
    mask = np.ones((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    y_norm = yy / max(1, h - 1)
    x_abs = np.abs((xx / max(1, w - 1)) - 0.5)
    if variant % 3 == 0:
        # Forward camera fan (top half visible, bottom/sides blind).
        cone = (y_norm >= 0.08) & (y_norm <= 0.62) & (x_abs <= 0.10 + 0.42 * (0.64 - y_norm))
        mask[cone] = False
    elif variant % 3 == 1:
        # Central road corridor observed, left/right shoulders + rear masked.
        mask[int(h * 0.08) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)] = False
    else:
        # Observed road with scattered occluder cutouts (simulating carved moving cars).
        mask[int(h * 0.12) : int(h * 0.74), int(w * 0.20) : int(w * 0.80)] = False
        mask[int(h * 0.30) : int(h * 0.46), int(w * 0.34) : int(w * 0.52)] = True
        mask[int(h * 0.50) : int(h * 0.64), int(w * 0.54) : int(w * 0.72)] = True
    return mask


def build_datasets(dashcam: Path, bundle_dir: Path) -> tuple[list[MaskedSample], list[MaskedSample]]:
    """Build strictly disjoint (train, heldout_eval) masked samples across chase and overhead street views."""
    train: list[MaskedSample] = []
    val: list[MaskedSample] = []

    # 1. Real street dashcam frames (day 0.5..18s + night moving 19.5..27s), strict temporal split.
    # Crop the top overlay/panel-seam strip and bottom dark dashboard strip so VACE never memorizes watermarks.
    day_ts = [float(t) for t in np.linspace(0.5, 17.5, 16)]
    night_ts = [float(t) for t in np.linspace(19.5, 27.0, 14)]
    day_frames = _grab_video_frames(dashcam, day_ts, (512, 320), crop_top_frac=0.02, crop_bot_frac=0.10)
    night_frames = _grab_video_frames(dashcam, night_ts, (512, 320), crop_top_frac=0.22, crop_bot_frac=0.08)

    for split_name, frames, n_train in [("day", day_frames, 12), ("night", night_frames, 10)]:
        for i, img in enumerate(frames):
            ref = frames[max(0, i - 1)] if i > 0 else frames[min(len(frames) - 1, i + 1)]
            sample = MaskedSample(
                name=f"dash_{split_name}_{i:02d}",
                prompt_key="chase_street",
                target_rgb=img,
                mask_bool=_make_chase_mask(320, 512, i),
                ref_rgb=ref,
                width=512,
                height=320,
            )
            if i < n_train:
                train.append(sample)
            else:
                val.append(sample)

    # 2. Behind-the-camera rendered town chase views (sim-truth-behind-1/2.zip).
    behind_imgs = _load_zip_images(
        [bundle_dir / "sim-truth-behind-1.zip", bundle_dir / "sim-truth-behind-2.zip"], (512, 320)
    )
    n_b_train = max(1, int(len(behind_imgs) * 0.78))
    for i, img in enumerate(behind_imgs):
        ref = behind_imgs[max(0, i - 1)] if i > 0 else img
        sample = MaskedSample(
            name=f"town_behind_{i:02d}",
            prompt_key="chase_street",
            target_rgb=img,
            mask_bool=_make_chase_mask(320, 512, i + 1),
            ref_rgb=ref,
            width=512,
            height=320,
        )
        (train if i < n_b_train else val).append(sample)

    # 3. Overhead / BEV street views (sim-truth-above-1/2.zip, 320x320 exact BEV grid size!).
    above_imgs = _load_zip_images(
        [bundle_dir / "sim-truth-above-1.zip", bundle_dir / "sim-truth-above-2.zip"], (320, 320)
    )
    n_a_train = max(1, int(len(above_imgs) * 0.78))
    for i, img in enumerate(above_imgs):
        sample = MaskedSample(
            name=f"town_bev_{i:02d}",
            prompt_key="bev_road",
            target_rgb=img,
            mask_bool=_make_bev_mask(320, 320, i),
            ref_rgb=None,
            width=320,
            height=320,
        )
        (train if i < n_a_train else val).append(sample)

    return train, val


@torch.no_grad()
def encode_samples(
    pipe: WanVACEPipeline,
    samples: list[MaskedSample],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Pre-encode clean target latents + exact VACE conditioning latents once using Wan VAE."""
    vae = pipe.vae
    vae_dtype = vae.dtype
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(
        1, vae.config.z_dim, 1, 1, 1
    )
    latents_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(
        1, vae.config.z_dim, 1, 1, 1
    )

    encoded: list[dict[str, Any]] = []
    for s in samples:
        cond_arr = np.where(s.mask_bool[..., None], 128, s.target_rgb).astype(np.uint8)
        cond_pil = Image.fromarray(cond_arr)
        msk_pil = Image.fromarray(np.where(s.mask_bool, 255, 0).astype(np.uint8))
        tgt_pil = Image.fromarray(s.target_rgb)
        refs = [Image.fromarray(s.ref_rgb)] if s.ref_rgb is not None else None

        video, mask, ref_pre = pipe.preprocess_conditions(
            [cond_pil], [msk_pil], refs, 1, s.height, s.width, 1, torch.float32, device
        )
        cond_lat = pipe.prepare_video_latents(video, mask, ref_pre, None, device)
        mask_lat = pipe.prepare_masks(mask, ref_pre, None)
        control_lat = torch.cat([cond_lat, mask_lat], dim=1)

        # Encode ground-truth clean target frame to normalized latent space.
        tgt_vid = pipe.video_processor.preprocess_video([tgt_pil], s.height, s.width).to(device=device, dtype=vae_dtype)
        tgt_lat = vae.encode(tgt_vid).latent_dist.mode()
        tgt_lat = ((tgt_lat.float() - latents_mean) * latents_std).to(torch.bfloat16)

        if ref_pre[0]:
            ref_t = ref_pre[0][0].to(device=device, dtype=vae_dtype)[None, :, None, :, :]
            ref_lat = vae.encode(ref_t).latent_dist.mode()
            ref_lat = ((ref_lat.float() - latents_mean) * latents_std).to(torch.bfloat16)
            x0 = torch.cat([ref_lat, tgt_lat], dim=2)
        else:
            x0 = tgt_lat

        # Spatial mask in latent grid (1, 1, 1, H/8, W/8) for emphasizing masked-region reconstruction.
        mask_spatial = F.interpolate(
            torch.from_numpy(s.mask_bool.astype(np.float32))[None, None],
            size=(x0.shape[-2], x0.shape[-1]),
            mode="area",
        )[..., None].permute(0, 1, 4, 2, 3)

        encoded.append(
            {
                "name": s.name,
                "prompt_key": s.prompt_key,
                "x0": x0.cpu(),
                "control": control_lat.to(torch.bfloat16).cpu(),
                "mask_spatial": mask_spatial.to(torch.float32).cpu(),
            }
        )
    return encoded


def _sample_flow_sigma(rng: np.random.Generator, flow_shift: float = 3.0) -> float:
    """Shifted logit-normal timestep sampling matching Wan 2.1 Rectified Flow (flow_shift=3.0)."""
    u = float(1.0 / (1.0 + math.exp(-float(rng.normal(0.0, 1.0)))))
    u = min(0.985, max(0.015, u))
    return (flow_shift * u) / (1.0 + (flow_shift - 1.0) * u)


@torch.inference_mode()
def eval_flow_loss(
    transformer: torch.nn.Module,
    encoded_val: list[dict[str, Any]],
    prompts: dict[str, torch.Tensor],
    conditioning_scale: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Deterministic held-out Rectified Flow velocity loss across fixed sigmas."""
    fixed_sigmas = (0.25, 0.50, 0.75)
    by_key: dict[str, list[float]] = {"chase_street": [], "bev_road": []}
    for idx, item in enumerate(encoded_val):
        x0 = item["x0"].to(device, torch.bfloat16)
        ctrl = item["control"].to(device, torch.bfloat16)
        mw = (1.0 + 1.5 * item["mask_spatial"].to(device)).to(torch.float32)
        emb = prompts[item["prompt_key"]]
        for s_i, sigma in enumerate(fixed_sigmas):
            g = torch.Generator(device=device).manual_seed(10_000 + idx * 17 + s_i)
            eps = torch.randn(x0.shape, generator=g, device=device, dtype=torch.float32)
            x0_f = x0.float()
            xt = ((1.0 - sigma) * x0_f + sigma * eps).to(torch.bfloat16)
            t = torch.tensor([sigma * 1000.0], device=device, dtype=torch.float32)
            v_pred = transformer(
                hidden_states=xt,
                timestep=t,
                encoder_hidden_states=emb,
                control_hidden_states=ctrl,
                control_hidden_states_scale=conditioning_scale,
                return_dict=False,
            )[0].float()
            v_tgt = eps - x0_f
            # Evaluate on the target frame only (last latent frame).
            diff2 = (v_pred[:, :, -1:] - v_tgt[:, :, -1:]) ** 2
            loss = float((diff2 * mw).mean().cpu())
            by_key[item["prompt_key"]].append(loss)
    all_vals = by_key["chase_street"] + by_key["bev_road"]
    return {
        "overall_flow_mse": round(float(np.mean(all_vals)), 5),
        "chase_flow_mse": round(float(np.mean(by_key["chase_street"])), 5) if by_key["chase_street"] else 0.0,
        "bev_flow_mse": round(float(np.mean(by_key["bev_road"])), 5) if by_key["bev_road"] else 0.0,
    }


@torch.inference_mode()
def eval_denoised_samples(
    pipe: WanVACEPipeline,
    samples: list[MaskedSample],
    prompt_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    steps: int = 8,
    guidance: float = 4.5,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Run full 8-step WanVACEPipeline inference on held-out masked samples and measure masked-region PSNR & MAE."""
    maes_chase, psnrs_chase = [], []
    maes_bev, psnrs_bev = [], []
    outputs: dict[str, np.ndarray] = {}

    for i, s in enumerate(samples):
        cond_arr = np.where(s.mask_bool[..., None], 128, s.target_rgb).astype(np.uint8)
        cond_pil = Image.fromarray(cond_arr)
        msk_pil = Image.fromarray(np.where(s.mask_bool, 255, 0).astype(np.uint8))
        refs = [Image.fromarray(s.ref_rgb)] if s.ref_rgb is not None else None
        pos, neg = prompt_pairs[s.prompt_key]
        gen = torch.Generator(device=device).manual_seed(42 + i)
        out = pipe(
            video=[cond_pil],
            mask=[msk_pil],
            reference_images=refs,
            prompt_embeds=pos,
            negative_prompt_embeds=neg,
            height=s.height,
            width=s.width,
            num_frames=1,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
            output_type="np",
        ).frames
        raw = (np.clip(out[0, -1], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        comp = np.where(s.mask_bool[..., None], raw, s.target_rgb)
        outputs[s.name] = comp

        m = s.mask_bool
        err = np.abs(raw[m].astype(np.float32) - s.target_rgb[m].astype(np.float32))
        mae = float(err.mean())
        mse = float((err**2).mean())
        psnr = 20.0 * math.log10(255.0 / max(math.sqrt(mse), 1e-4))
        if s.prompt_key == "chase_street":
            maes_chase.append(mae)
            psnrs_chase.append(psnr)
        else:
            maes_bev.append(mae)
            psnrs_bev.append(psnr)

    metrics = {
        "chase_masked_mae": round(float(np.mean(maes_chase)), 2) if maes_chase else 0.0,
        "chase_masked_psnr_db": round(float(np.mean(psnrs_chase)), 2) if psnrs_chase else 0.0,
        "bev_masked_mae": round(float(np.mean(maes_bev)), 2) if maes_bev else 0.0,
        "bev_masked_psnr_db": round(float(np.mean(psnrs_bev)), 2) if psnrs_bev else 0.0,
    }
    return metrics, outputs


def _save_compare_sheet(
    path: Path,
    sample: MaskedSample,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
) -> None:
    """Save 4-panel horizontal sheet: [Masked Input | Base VACE | Finetuned VACE LoRA | Ground Truth]."""
    masked_in = np.where(sample.mask_bool[..., None], 128, sample.target_rgb).astype(np.uint8)
    sheet = np.concatenate([masked_in, before_rgb, after_rgb, sample.target_rgb], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--dashcam", type=Path, default=DEFAULT_DASHCAM)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    model_dir = resolve_vace_model_dir(args.model)
    if model_dir is None:
        raise SystemExit("Wan2.1-VACE-1.3B-diffusers weights not found locally.")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    train_samples, val_samples = build_datasets(args.dashcam, args.bundle)
    print(
        f"VACE masked datasets: train={len(train_samples)} "
        f"(chase={sum(s.prompt_key == 'chase_street' for s in train_samples)}, "
        f"bev={sum(s.prompt_key == 'bev_road' for s in train_samples)}) | "
        f"held-out val={len(val_samples)}",
        flush=True,
    )

    prompt_files = prepare_prompt_cache(model_dir, DEFAULT_PROMPT_CACHE)
    prompt_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prompt_pos: dict[str, torch.Tensor] = {}
    for k, pf in prompt_files.items():
        pack = torch.load(pf, map_location="cpu", weights_only=True)
        pos = pack["pos"].to(device, dtype)
        neg = pack["neg"].to(device, dtype)
        prompt_pairs[k] = (pos, neg)
        prompt_pos[k] = pos

    print(f"Loading Wan2.1-VACE-1.3B Transformer + VAE on {device} …", flush=True)
    vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", dtype=dtype)
    pipe = WanVACEPipeline.from_pretrained(model_dir, vae=vae, text_encoder=None, tokenizer=None, dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    # Pick 4 representative held-out samples (1 day dash, 1 night dash, 1 town chase, 1 town BEV) for full 8-step eval.
    eval_preview: list[MaskedSample] = []
    for prefix in ("dash_day_", "dash_night_", "town_behind_", "town_bev_"):
        found = next((s for s in val_samples if s.name.startswith(prefix)), None)
        if found is not None:
            eval_preview.append(found)

    print("Pre-encoding train & held-out latents via Wan VAE …", flush=True)
    t_enc = time.perf_counter()
    enc_train = encode_samples(pipe, train_samples, device)
    enc_val = encode_samples(pipe, val_samples, device)
    print(f"Encoded {len(enc_train) + len(enc_val)} samples in {time.perf_counter() - t_enc:.1f}s", flush=True)

    cond_scale = torch.ones(len(pipe.transformer.config.vace_layers), device=device, dtype=dtype)
    before_flow = eval_flow_loss(pipe.transformer, enc_val, prompt_pos, cond_scale, device)
    before_img, before_outs = eval_denoised_samples(pipe, eval_preview, prompt_pairs, device, steps=8)
    print(f"BEFORE flow={before_flow} img={before_img}", flush=True)

    # Offload VAE to CPU during Transformer LoRA training to maximize RTX 5070 VRAM headroom.
    pipe.vae.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    transformer = pipe.transformer
    for p in transformer.parameters():
        p.requires_grad_(False)
    injected_attn = inject_lora(
        transformer,
        target_suffixes=("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"),
        rank=args.rank,
        alpha=float(args.rank * 2),
        dropout=0.05,
    )
    injected_vace = inject_lora(
        transformer,
        target_suffixes=("proj_out",),
        name_filter="vace_blocks.",
        rank=args.rank,
        alpha=float(args.rank * 2),
        dropout=0.05,
    )
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    trainable = [p for p in transformer.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in transformer.parameters())
    print(
        f"Injected {len(injected_attn)} attn1 + {len(injected_vace)} VACE proj_out LoRA layers (rank={args.rank}): "
        f"{n_trainable / 1e6:.2f}M / {n_total / 1e6:.1f}M trainable params",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    warmup = max(8, args.steps // 10)

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    grad_accum = 2

    transformer.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train = time.perf_counter()
    losses: list[float] = []

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            item = enc_train[int(rng.integers(0, len(enc_train)))]
            x0 = item["x0"].to(device, torch.float32)
            ctrl = item["control"].to(device, dtype)
            mw = (1.0 + 1.5 * item["mask_spatial"].to(device)).to(torch.float32)
            emb = prompt_pos[item["prompt_key"]]

            sigma = _sample_flow_sigma(rng, flow_shift=3.0)
            eps = torch.randn_like(x0)
            xt = ((1.0 - sigma) * x0 + sigma * eps).to(dtype)
            t = torch.tensor([sigma * 1000.0], device=device, dtype=torch.float32)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_pred = transformer(
                    hidden_states=xt,
                    timestep=t,
                    encoder_hidden_states=emb,
                    control_hidden_states=ctrl,
                    control_hidden_states_scale=cond_scale,
                    return_dict=False,
                )[0].float()

            v_tgt = eps - x0
            diff2 = (v_pred[:, :, -1:] - v_tgt[:, :, -1:]) ** 2
            loss = (diff2 * mw).mean() / grad_accum
            loss.backward()
            accum_loss += float(loss.detach().cpu())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(accum_loss)
        if (step + 1) % 25 == 0 or step == 0:
            print(
                f"  step {step + 1:3d}/{args.steps}  flow_mse={np.mean(losses[-15:]):.5f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    train_s = time.perf_counter() - t_train
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    # Restore VAE to GPU for final held-out 8-step visual & PSNR evaluation.
    transformer.eval()
    if hasattr(transformer, "disable_gradient_checkpointing"):
        transformer.disable_gradient_checkpointing()
    pipe.vae.to(device)
    after_flow = eval_flow_loss(transformer, enc_val, prompt_pos, cond_scale, device)
    after_img, after_outs = eval_denoised_samples(pipe, eval_preview, prompt_pairs, device, steps=8)
    print(
        f"AFTER ({train_s:.1f}s train, peak_vram={peak_vram_gb:.2f} GB) flow={after_flow} img={after_img}", flush=True
    )

    # Save side-by-side visual comparison sheets for manual visual verification!
    for s in eval_preview:
        _save_compare_sheet(
            DEFAULT_COMPARE_DIR / f"vace-lora-compare-{s.name}.png",
            s,
            before_outs[s.name],
            after_outs[s.name],
        )

    config = {
        "base_model": model_dir.name,
        "rank": args.rank,
        "alpha": float(args.rank * 2),
        "target_suffixes": ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "proj_out"],
        "steps": args.steps,
        "grad_accum": grad_accum,
        "lr": args.lr,
        "seed": args.seed,
    }
    report = {
        "base_model": model_dir.name,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(train_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "trainable_params": n_trainable,
        "total_transformer_params": n_total,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "loss_start": round(float(np.mean(losses[:10])), 5),
        "loss_end": round(float(np.mean(losses[-15:])), 5),
        "before": {**before_flow, **before_img},
        "after": {**after_flow, **after_img},
        "adapter_path": str(args.out),
    }

    save_adapter(args.out, transformer, config=config, metrics=report["after"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved VACE LoRA adapter {args.out} ({size_mb:.1f} MiB) and report {args.report}", flush=True)


if __name__ == "__main__":
    main()
