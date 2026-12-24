"""Real local Wan2.1-VACE-1.3B diffusion completion for the Live 4D World Model.

Supports two complementary generative completion paths without loading the 11.4 GB text encoder at runtime:
1. World-space rolling BEV road-plane completion (320x320, exact 1:1 texel alignment with RollingStaticWorld):
   paints unseen road shoulders, behind-car blind spots, and disocclusion gaps into a separate ``imagined``
   layer while keeping every observed camera pixel untouched.
2. View-space novel-view / future-rollout photoreal diffusion (512x320 / 640x384):
   conditions on the live 3D world render, its exact observed-pixel mask, and the live front-camera
   reference frame to synthesize a coherent street world render with explicit ``imagined_share`` provenance.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lora import load_and_merge_adapter
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VACE_MODEL = ROOT / "test-results" / "claude-bundle" / "models" / "Wan2.1-VACE-1.3B-diffusers"
DEFAULT_PROMPT_CACHE = ROOT / ".cache" / "vace-prompts"
DEFAULT_VACE_LORA = ROOT / ".cache" / "finetuned" / "vace-street-lora.pt"

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

PROMPTS: dict[str, str] = {
    "bev_road": (
        "Clean top-down orthographic bird's-eye view of an urban asphalt city street and intersection, "
        "continuous dark grey paved road surface with crisp white lane markings, zebra crosswalk stripes, "
        "concrete curbs, and smooth matching sidewalks extending naturally from the observed road pixels. "
        "Flat uniform overhead perspective, no floating objects, no text, realistic pavement texture."
    ),
    "chase_street": (
        "Photorealistic third-person elevated chase-camera view behind a vehicle driving on an urban city street, "
        "matching the exact lighting, time of day, weather, asphalt road, painted lane lines, curbs, roadside trees, "
        "buildings, streetlights, and realistic dark horizon atmosphere of the reference camera frame. "
        "Clean seamless street scene, sharp road details, no text overlays, no watermarks."
    ),
}


def resolve_vace_model_dir(explicit: Path | None = None) -> Path | None:
    """Locate local Wan2.1-VACE-1.3B-diffusers weights if installed on disk."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("DAYCUBE_VACE_MODEL")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(DEFAULT_VACE_MODEL)
    for path in candidates:
        if (path / "model_index.json").is_file() and (path / "transformer").is_dir() and (path / "vae").is_dir():
            return path
    return None


def resolve_vace_lora(explicit: Path | None = None) -> Path | None:
    """Locate a finetuned Wan2.1-VACE street LoRA adapter if present on disk."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_path = os.environ.get("DAYCUBE_VACE_LORA")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(DEFAULT_VACE_LORA)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _prompt_cache_file(cache_dir: Path, model_name: str, key: str) -> Path:
    digest = hashlib.sha256(f"{model_name}\0{key}\0{PROMPTS[key]}\0{NEGATIVE_PROMPT}".encode()).hexdigest()[:16]
    return cache_dir / f"{key}-{digest}.pt"


def _diffusers_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("diffusers") is not None


def _dilate_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable binary dilation for 2D BEV completion envelopes."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    h, w = mask.shape
    horiz = mask.copy()
    for dx in range(1, radius + 1):
        horiz[:, dx:] |= mask[:, : w - dx]
        horiz[:, : w - dx] |= mask[:, dx:]
    out = horiz.copy()
    for dy in range(1, radius + 1):
        out[dy:, :] |= horiz[: h - dy, :]
        out[: h - dy, :] |= horiz[dy:, :]
    return out


def _erode_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return ~_dilate_2d(~mask, radius)


def build_bev_paint_mask(
    observed: np.ndarray,
    ego_cell_xz: tuple[int, int] | None = None,
    *,
    halo_cells: int = 34,
    seam_cells: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (paint_mask, envelope_mask, keep_observed) for world-space BEV completion.

    ``paint_mask`` covers all unseen cells (plus a 1-cell seam rim) so the diffuser never sees an
    artificial hard contour inside the frame; ``envelope_mask`` restricts the final feathered RGBA
    output to a natural local road envelope around observed ground and ego.
    """
    h, w = observed.shape
    keep_observed = observed.astype(bool)
    if not keep_observed.any():
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty, keep_observed

    envelope = _dilate_2d(keep_observed, halo_cells)
    if ego_cell_xz is not None:
        ex, ez = ego_cell_xz
        ahead = min(96, max(halo_cells, h // 3))
        behind = min(48, max(halo_cells, h // 6))
        side = min(60, max(halo_cells, w // 5))
        z0, z1 = max(0, ez - ahead), min(h, ez + behind)
        x0, x1 = max(0, ex - side), min(w, ex + side)
        envelope[z0:z1, x0:x1] = True

    eroded = _erode_2d(keep_observed, seam_cells) if seam_cells > 0 else keep_observed
    paint_mask = ~eroded
    return paint_mask, envelope, keep_observed


def prepare_prompt_cache(model_dir: Path, cache_dir: Path = DEFAULT_PROMPT_CACHE) -> dict[str, Path]:
    """Encode street BEV and chase prompts once using UMT5-XXL and save lightweight CPU tensors."""
    import torch
    from diffusers import WanVACEPipeline

    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [k for k in PROMPTS if not _prompt_cache_file(cache_dir, model_dir.name, k).is_file()]
    if not missing:
        return {k: _prompt_cache_file(cache_dir, model_dir.name, k) for k in PROMPTS}

    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    print(f"Encoding {len(missing)} VACE prompt(s) with UMT5-XXL into {cache_dir} …", flush=True)
    words = WanVACEPipeline.from_pretrained(model_dir, transformer=None, vae=None, torch_dtype=dtype)
    if use_cuda:
        size = sum(p.numel() * p.element_size() for p in words.text_encoder.parameters())
        free = torch.cuda.mem_get_info()[0]
        if free > size * 1.15:
            words.to("cuda")
        else:
            words.enable_sequential_cpu_offload()
    with torch.inference_mode():
        for key in missing:
            pos, neg = words.encode_prompt(
                PROMPTS[key],
                NEGATIVE_PROMPT,
                do_classifier_free_guidance=True,
                max_sequence_length=512,
                device=dev,
            )
            out_path = _prompt_cache_file(cache_dir, model_dir.name, key)
            torch.save({"pos": pos.to(torch.bfloat16).cpu(), "neg": neg.to(torch.bfloat16).cpu()}, out_path)
            print(f"  cached {out_path.name}", flush=True)
    del words
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return {k: _prompt_cache_file(cache_dir, model_dir.name, k) for k in PROMPTS}


PROVENANCE_UNAVAILABLE = 0
PROVENANCE_RECORDED = 1
PROVENANCE_REPROJECTED = 2
PROVENANCE_GENERATED = 3
PROVENANCE_PREDICTED = 4


def composite_observed_preserving(
    scene_arr: np.ndarray,
    raw_generated: np.ndarray,
    observed_mask: np.ndarray,
    *,
    seam_px: int = 2,
    preserve_observed_exact: bool = True,
    observed_code: int = PROVENANCE_REPROJECTED,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite generated pixels strictly outside observed pixels and return an explicit status buffer.

    When ``preserve_observed_exact=True`` (the default required by Cycle E), every observed pixel —
    including seam pixels — is copied bit-for-bit identically from ``scene_arr`` before encoding.
    """
    obs_bool = observed_mask.astype(bool)
    imagined_mask = ~obs_bool
    provenance = np.where(obs_bool, np.uint8(observed_code), np.uint8(PROVENANCE_GENERATED))
    if preserve_observed_exact or seam_px <= 0 or not obs_bool.any():
        composited = np.where(imagined_mask[..., None], raw_generated, scene_arr)
        return composited.astype(np.uint8, copy=False), provenance

    obs_pil = Image.fromarray(np.where(obs_bool, 255, 0).astype(np.uint8))
    eroded = np.asarray(obs_pil.filter(ImageFilter.MinFilter(2 * seam_px + 1))) >= 128
    if not eroded.any():
        composited = np.where(imagined_mask[..., None], raw_generated, scene_arr)
        return composited.astype(np.uint8, copy=False), provenance
    keep_alpha = (
        np.asarray(
            Image.fromarray(np.where(eroded, 255, 0).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=float(seam_px))
            )
        ).astype(np.float32)
        / 255.0
    )
    keep_alpha = np.where(eroded, 1.0, np.where(obs_bool, keep_alpha, 0.0))[..., None]
    composited = (
        np.clip(
            scene_arr.astype(np.float32) * keep_alpha + raw_generated.astype(np.float32) * (1.0 - keep_alpha),
            0.0,
            255.0,
        )
        .round()
        .astype(np.uint8)
    )
    return composited, provenance


@dataclass(frozen=True)
class DiffusionViewResult:
    """Output of one novel-view / future-rollout diffusion completion pass."""

    rgb: np.ndarray  # (H, W, 3) uint8 composited (observed pixels preserved, unseen painted)
    raw_generated: np.ndarray  # (H, W, 3) uint8 raw diffusion output before compositing
    imagined_share: float  # fraction of pixels synthesized by diffusion in [0, 1]
    inference_ms: float
    steps: int
    model: str
    width: int
    height: int
    provenance_mask: np.ndarray | None = None  # optional (H, W) uint8 PROVENANCE_* status buffer


@dataclass(frozen=True)
class DiffusionBevResult:
    """Output of one world-space BEV diffusion completion pass."""

    rgba: np.ndarray  # (H, W, 4) uint8 where alpha > 0 only on diffusion-imagined pixels
    imagined_cells: int
    imagined_share: float
    inference_ms: float
    steps: int
    model: str
    origin_x: float
    origin_z: float


class VaceWorldDiffuser:
    """In-process Wan2.1-VACE-1.3B (Transformer + VAE only) diffuser with cached prompt embeddings."""

    def __init__(
        self,
        model_dir: Path | None = None,
        cache_dir: Path = DEFAULT_PROMPT_CACHE,
        *,
        lora_path: Path | None = None,
        use_lora: bool = True,
        device: str = "cuda",
        eager_load: bool = False,
    ) -> None:
        self._model_dir = resolve_vace_model_dir(model_dir)
        self._cache_dir = cache_dir
        self._lora_path = resolve_vace_lora(lora_path) if use_lora else None
        self._lora_merged: str | None = None
        self._device = device
        self._lock = threading.Lock()
        self._pipe: Any = None
        self._prompts: dict[str, tuple[Any, Any]] = {}
        self._loading = False
        self._load_error: str | None = None
        self._last_ms: float | None = None
        self._last_imagined_share: float | None = None
        self._runs = 0
        self._has_diffusers = _diffusers_available()

        if eager_load and self.can_run:
            self.ensure_loaded()

    @property
    def can_run(self) -> bool:
        return self._has_diffusers and self._model_dir is not None

    def unavailable_reason(self) -> str | None:
        if not self._has_diffusers:
            return "diffusers is not installed in services/recon/.venv (install services/recon/diffusion.txt: docs/live-preview.md)."
        if self._model_dir is None:
            return f"Wan2.1-VACE-1.3B weights not found (set DAYCUBE_VACE_MODEL or place in {DEFAULT_VACE_MODEL})."
        if self._load_error is not None:
            return self._load_error
        return None

    def status(self) -> dict[str, Any]:
        prompts_cached = bool(
            self._model_dir is not None
            and all(_prompt_cache_file(self._cache_dir, self._model_dir.name, k).is_file() for k in PROMPTS)
        )
        reason = self.unavailable_reason()
        model_label = self._model_dir.name if self._model_dir is not None else None
        if model_label and self._lora_merged:
            model_label = f"{model_label}+LoRA"
        return {
            "available": self.can_run and self._load_error is None,
            "loaded": self._pipe is not None,
            "loading": self._loading,
            "busy": self._lock.locked(),
            "model": model_label,
            "lora": self._lora_merged,
            "prompts_cached": prompts_cached,
            "runs": self._runs,
            "last_ms": round(self._last_ms, 1) if self._last_ms is not None else None,
            "last_imagined_share": (
                round(self._last_imagined_share, 3) if self._last_imagined_share is not None else None
            ),
            "reason": reason,
        }

    def ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        if not self.can_run or self._model_dir is None:
            raise RuntimeError(self.unavailable_reason() or "Diffusion unavailable.")
        with self._lock:
            if self._pipe is not None:
                return
            self._loading = True
            try:
                import torch
                from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline

                # Ensure cached prompt embeddings exist (only invokes UMT5-XXL on first-ever setup).
                prompt_files = prepare_prompt_cache(self._model_dir, self._cache_dir)
                use_cuda = self._device == "cuda" and torch.cuda.is_available()
                dev = "cuda" if use_cuda else "cpu"
                dtype = torch.bfloat16 if use_cuda else torch.float32

                t0 = time.perf_counter()
                vae = AutoencoderKLWan.from_pretrained(self._model_dir, subfolder="vae", dtype=dtype)
                pipe = WanVACEPipeline.from_pretrained(
                    self._model_dir,
                    vae=vae,
                    text_encoder=None,
                    tokenizer=None,
                    dtype=dtype,
                )
                pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
                if self._lora_path is not None and self._lora_path.is_file():
                    info = load_and_merge_adapter(pipe.transformer, self._lora_path)
                    self._lora_merged = self._lora_path.name
                    print(
                        f"Merged finetuned VACE LoRA {self._lora_path.name} "
                        f"({info['merged_lora_layers']} layers; zero runtime overhead)",
                        flush=True,
                    )
                pipe.to(dev)
                pipe.set_progress_bar_config(disable=True)

                prompts: dict[str, tuple[Any, Any]] = {}
                for key, pfile in prompt_files.items():
                    pack = torch.load(pfile, map_location="cpu", weights_only=True)
                    prompts[key] = (pack["pos"].to(dev, dtype), pack["neg"].to(dev, dtype))

                self._prompts = prompts
                self._pipe = pipe
                self._load_error = None
                print(
                    f"Wan2.1-VACE-1.3B loaded on {dev} in {time.perf_counter() - t0:.1f}s "
                    f"(VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB)"
                    if use_cuda
                    else f"Wan2.1-VACE-1.3B loaded on cpu in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                self._load_error = str(exc)
                raise
            finally:
                self._loading = False

    def diffuse_view(
        self,
        scene_rgb: np.ndarray,
        observed_mask: np.ndarray,
        reference_rgb: np.ndarray | None = None,
        *,
        width: int = 512,
        height: int = 320,
        steps: int = 6,
        guidance: float = 4.5,
        seed: int = 0,
        seam_px: int = 2,
        preserve_observed_exact: bool = True,
    ) -> DiffusionViewResult:
        """Complete unseen areas of a rendered 3D world view while preserving exact observed pixels."""
        self.ensure_loaded()
        import torch

        w = max(64, (int(width) // 16) * 16)
        h = max(64, (int(height) // 16) * 16)
        steps = max(2, min(20, int(steps)))

        scene_pil = Image.fromarray(scene_rgb.astype(np.uint8)).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        obs_pil = Image.fromarray(np.where(observed_mask, 255, 0).astype(np.uint8)).resize(
            (w, h), Image.Resampling.NEAREST
        )
        obs_arr = np.asarray(obs_pil) >= 128

        # Erode a tiny blending rim so the diffusion seam merges smoothly without halo artifacts.
        if seam_px > 0 and obs_arr.any():
            k = 2 * seam_px + 1
            eroded = np.asarray(obs_pil.filter(ImageFilter.MinFilter(k))) >= 128
        else:
            eroded = obs_arr
        paint_mask = ~eroded
        scene_arr = np.asarray(scene_pil)

        cond_frame = Image.fromarray(np.where(paint_mask[..., None], 128, scene_arr).astype(np.uint8))
        mask_frame = Image.fromarray(np.where(paint_mask, 255, 0).astype(np.uint8))
        ref_frames = (
            [Image.fromarray(reference_rgb.astype(np.uint8)).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)]
            if reference_rgb is not None
            else None
        )

        with self._lock:
            t0 = time.perf_counter()
            pos, neg = self._prompts["chase_street"]
            dev = next(self._pipe.transformer.parameters()).device
            gen = torch.Generator(device=dev).manual_seed(int(seed))
            with torch.inference_mode():
                out = self._pipe(
                    video=[cond_frame],
                    mask=[mask_frame],
                    reference_images=ref_frames,
                    prompt_embeds=pos,
                    negative_prompt_embeds=neg if guidance > 1.0 else None,
                    height=h,
                    width=w,
                    num_frames=1,
                    num_inference_steps=steps,
                    guidance_scale=float(guidance),
                    generator=gen,
                    output_type="np",
                ).frames
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_ms = elapsed_ms
            self._runs += 1

        # Output shape is (B, T, H, W, 3) in [0, 1]; take final frame (reference frame if any is stripped by diffusers).
        raw = (np.clip(out[0, -1], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        composited, provenance_mask = composite_observed_preserving(
            scene_arr,
            raw,
            obs_arr,
            seam_px=seam_px,
            preserve_observed_exact=preserve_observed_exact,
        )
        imagined_mask = ~obs_arr
        share = float(imagined_mask.mean())
        self._last_imagined_share = share

        model_name = self._model_dir.name if self._model_dir else "unknown"
        if self._lora_merged:
            model_name = f"{model_name}+LoRA"
        return DiffusionViewResult(
            rgb=composited,
            raw_generated=raw,
            imagined_share=share,
            inference_ms=elapsed_ms,
            steps=steps,
            model=model_name,
            width=w,
            height=h,
            provenance_mask=provenance_mask,
        )

    def diffuse_bev(
        self,
        bev_rgb: np.ndarray,
        bev_observed: np.ndarray,
        origin_x: float,
        origin_z: float,
        ego_cell_xz: tuple[int, int] | None = None,
        *,
        steps: int = 6,
        guidance: float = 4.0,
        seed: int = 0,
    ) -> DiffusionBevResult:
        """Complete unseen world-space BEV road shoulders and blind spots into an explicit imagined RGBA layer."""
        self.ensure_loaded()
        import torch

        h, w = bev_observed.shape
        tw = max(64, int(math.ceil(w / 16) * 16))
        th = max(64, int(math.ceil(h / 16) * 16))
        steps = max(2, min(16, int(steps)))

        paint_mask, envelope, keep_obs = build_bev_paint_mask(bev_observed, ego_cell_xz=ego_cell_xz)
        if not paint_mask.any() or not envelope.any():
            return DiffusionBevResult(
                rgba=np.zeros((h, w, 4), dtype=np.uint8),
                imagined_cells=0,
                imagined_share=0.0,
                inference_ms=0.0,
                steps=steps,
                model=self._model_dir.name if self._model_dir else "unknown",
                origin_x=origin_x,
                origin_z=origin_z,
            )

        rgb_u8 = np.clip(np.rint(bev_rgb), 0, 255).astype(np.uint8)
        # Fill all masked cells uniformly with neutral grey (128) so no synthetic curb ring is introduced.
        cond = np.where(paint_mask[..., None], 128, rgb_u8).astype(np.uint8)
        msk = np.where(paint_mask, 255, 0).astype(np.uint8)

        cond_pil = (
            Image.fromarray(cond).resize((tw, th), Image.Resampling.BILINEAR)
            if (tw != w or th != h)
            else Image.fromarray(cond)
        )
        msk_pil = (
            Image.fromarray(msk).resize((tw, th), Image.Resampling.NEAREST)
            if (tw != w or th != h)
            else Image.fromarray(msk)
        )

        with self._lock:
            t0 = time.perf_counter()
            pos, neg = self._prompts["bev_road"]
            dev = next(self._pipe.transformer.parameters()).device
            gen = torch.Generator(device=dev).manual_seed(int(seed))
            with torch.inference_mode():
                out = self._pipe(
                    video=[cond_pil],
                    mask=[msk_pil],
                    reference_images=None,
                    prompt_embeds=pos,
                    negative_prompt_embeds=neg if guidance > 1.0 else None,
                    height=th,
                    width=tw,
                    num_frames=1,
                    num_inference_steps=steps,
                    guidance_scale=float(guidance),
                    generator=gen,
                    output_type="np",
                ).frames
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_ms = elapsed_ms
            self._runs += 1

        raw = (np.clip(out[0, -1], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if tw != w or th != h:
            raw = np.asarray(Image.fromarray(raw).resize((w, h), Image.Resampling.BILINEAR))

        # Populate ONLY unseen cells inside the local road envelope; observed cells keep alpha=0 so
        # the observed BEV plane always sits unmodified on top.
        imagined_only = envelope & (~keep_obs)

        # Seamless color & exposure transfer: match imagined road shoulders' mean/std RGB softly to observed road
        # pixels so dark twilight/night clips never get a harsh bright-gray diffused cliff across the crosswalk.
        if keep_obs.sum() >= 64 and imagined_only.sum() >= 64:
            obs_f = rgb_u8[keep_obs].astype(np.float32)
            gen_f = raw[imagined_only].astype(np.float32)
            obs_mean = obs_f.mean(axis=0)
            obs_std = np.maximum(obs_f.std(axis=0), 6.0)
            gen_mean = gen_f.mean(axis=0)
            gen_std = np.maximum(gen_f.std(axis=0), 6.0)
            gain = np.clip(obs_std / gen_std, 0.55, 1.35)
            matched = (raw.astype(np.float32) - gen_mean) * gain + obs_mean
            blended = 0.35 * raw.astype(np.float32) + 0.65 * matched
            raw = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

        feather = np.asarray(
            Image.fromarray(np.where(envelope, 255, 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=12.0))
        ).astype(np.float32)
        alpha = np.where(imagined_only, np.clip(feather * 0.90, 0.0, 228.0), 0.0).astype(np.uint8)

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = raw
        rgba[..., 3] = alpha
        imagined_cells = int(np.count_nonzero(alpha > 16))
        total_covered = int(np.count_nonzero(keep_obs)) + imagined_cells
        imagined_share = imagined_cells / max(1, total_covered)
        self._last_imagined_share = imagined_share

        model_name = self._model_dir.name if self._model_dir else "unknown"
        if self._lora_merged:
            model_name = f"{model_name}+LoRA"
        return DiffusionBevResult(
            rgba=rgba,
            imagined_cells=imagined_cells,
            imagined_share=imagined_share,
            inference_ms=elapsed_ms,
            steps=steps,
            model=model_name,
            origin_x=origin_x,
            origin_z=origin_z,
        )


class AsyncBevDiffusionWorker:
    """Single-slot background worker that runs Wan2.1-VACE BEV completion without blocking live /world/frame."""

    def __init__(self, diffuser: VaceWorldDiffuser) -> None:
        self._diffuser = diffuser
        self._lock = threading.Lock()
        self._running = False
        self._generation = 0
        self._seq = 0
        self._latest: DiffusionBevResult | None = None
        self._latest_identity: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._last_trigger_s = 0.0
        self._last_ego_xz: tuple[float, float] | None = None
        self._last_obs_cells = 0

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._latest = None
            self._latest_identity = None
            self._last_error = None
            self._last_ego_xz = None
            self._last_obs_cells = 0
            self._last_trigger_s = 0.0

    def latest(self) -> tuple[int, DiffusionBevResult | None, bool, str | None]:
        with self._lock:
            return self._seq, self._latest, self._running, self._last_error

    def latest_with_identity(self) -> tuple[int, DiffusionBevResult | None, dict[str, Any] | None, bool, str | None]:
        with self._lock:
            ident = dict(self._latest_identity) if self._latest_identity is not None else None
            return self._seq, self._latest, ident, self._running, self._last_error

    def maybe_trigger(
        self,
        bev_rgb: np.ndarray,
        bev_observed: np.ndarray,
        origin_x: float,
        origin_z: float,
        ego_xz: tuple[float, float],
        ego_cell_xz: tuple[int, int],
        *,
        force: bool = False,
        min_interval_s: float = 3.5,
        steps: int = 6,
        identity: dict[str, Any] | None = None,
    ) -> bool:
        """Schedule one background BEV diffusion pass if enough road changed or forced; never blocks caller."""
        if not self._diffuser.can_run:
            return False
        obs_cells = int(np.count_nonzero(bev_observed))
        if obs_cells < 400:
            return False
        now = time.monotonic()
        with self._lock:
            if self._running:
                return False
            if not force:
                if now - self._last_trigger_s < min_interval_s:
                    return False
                moved = (
                    math.hypot(ego_xz[0] - self._last_ego_xz[0], ego_xz[1] - self._last_ego_xz[1])
                    if self._last_ego_xz is not None
                    else 999.0
                )
                grew = abs(obs_cells - self._last_obs_cells)
                if self._latest is not None and moved < 5.0 and grew < 1800:
                    return False
            self._running = True
            self._last_trigger_s = now
            self._last_ego_xz = ego_xz
            self._last_obs_cells = obs_cells
            gen = self._generation

        rgb_copy = bev_rgb.copy()
        obs_copy = bev_observed.copy()
        ident_copy = dict(identity) if identity is not None else None

        def _worker() -> None:
            try:
                res = self._diffuser.diffuse_bev(
                    rgb_copy,
                    obs_copy,
                    origin_x,
                    origin_z,
                    ego_cell_xz=ego_cell_xz,
                    steps=steps,
                )
                with self._lock:
                    if gen == self._generation:
                        self._latest = res
                        self._latest_identity = ident_copy
                        self._seq += 1
                        self._last_error = None
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                with self._lock:
                    self._running = False

        threading.Thread(target=_worker, name="daycube-bev-diffusion", daemon=True).start()
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cached Wan2.1-VACE street prompt embeddings.")
    parser.add_argument("--model", type=Path, default=None, help="Path to Wan2.1-VACE-1.3B-diffusers")
    parser.add_argument("--cache", type=Path, default=DEFAULT_PROMPT_CACHE, help="Output folder for cached embeddings")
    args = parser.parse_args()
    model_dir = resolve_vace_model_dir(args.model)
    if model_dir is None:
        raise SystemExit(f"Wan2.1-VACE-1.3B-diffusers not found (checked {DEFAULT_VACE_MODEL}).")
    paths = prepare_prompt_cache(model_dir, args.cache)
    for k, p in paths.items():
        print(f"Ready: {k} -> {p}")


if __name__ == "__main__":
    main()
