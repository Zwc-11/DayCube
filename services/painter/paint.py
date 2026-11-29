"""Paint what a view's recording never saw, with Wan 2.1 VACE 1.3B (Apache-2.0), in this environment (``services/painter``).

    python paint.py REQUEST MODEL     paint the request's unseen part
    python paint.py --fetch MODEL_ID  download the model into HF_HOME: what the desktop pack's install does once
    python paint.py --tiny OUT        write a pipeline of the real one's classes with random weights, for tests

Run as a file in its own environment, never imported by the core (``ingest.imagined.job`` starts it): the GPU stack
stays out of the receiver. REQUEST is a folder made by ``ingest.imagined.request``: ``request.json`` (``size``,
``frames``, ``fps``, ``steps``, ``guidance``, ``shift``, ``seed``, ``prompt``, ``reference``), ``src.npy`` (frames, h, w,
3: uint8, the real pixels, grey where no frame of the recording saw) and ``mask.npy`` (frames, h, w: bool, True where
the model paints); ``reference.jpg`` is read when ``reference`` is true. MODEL is a folder of the diffusers model or its
Hugging Face id, which is looked up in HF_HOME and never downloaded here: nothing starts a 19 GB download in the
background.

Writes into REQUEST: ``filled.mp4`` (the view with the "Imagined N% of this view" badge), ``painted.npy`` (the same
frames without the badge, which the lift reads: the model's pixels where the mask is True, the real ones exactly as
recorded elsewhere), ``latents.pt`` (kept before decoding), ``run.json`` (settings, seconds, card memory),
``progress.txt`` (``step k/N`` as each denoising step ends) and, if it fails, ``error.txt``."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The negative prompt the model's authors ship as its default (Wan 2.1 ``config.sample_neg_prompt``).
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
PROMPT_TOKENS = 512  # the text model's longest input: the pipeline's own default
TEXT_ROOM = 1.1  # the text model goes whole on the card when this times its size is free; else a layer at a time
CLIP_QUALITY = 9  # of imageio's 0 to 10 for H.264: the experiment's
BADGE_PANEL, BADGE_INK = (20, 20, 24, 200), (255, 214, 102)
PROMPTS = "daycube-prompts"  # beside the models in HF_HOME: what the text model made of a prompt


def say(folder: Path, text: str) -> None:
    """A line for the terminal and for ``progress.txt``."""
    print(text, flush=True)
    with (folder / "progress.txt").open("a", encoding="utf-8") as log:
        log.write(text + "\n")


def prompt_cache() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HOME) / PROMPTS


def read_prompt(model: Path, prompt: str, notes: dict[str, Any]) -> tuple[Any, Any]:
    """The prompt and the negative prompt as the text model reads them (embeddings, float32, on the processor). The
    text model is several times the size of the painter, so it is alone on the card (whole if it fits, else fed
    through a layer at a time) and then let go. What it made of a prompt is kept by a hash of the prompt and the model,
    so a prompt is read once for every request after it."""
    import torch
    from diffusers import WanVACEPipeline

    key = hashlib.sha256("\0".join((model.name, prompt, NEGATIVE)).encode()).hexdigest()[:16]
    kept = prompt_cache() / f"{key}.pt"
    if kept.is_file():
        notes["text_model"] = "not needed: this prompt was read before"
        return torch.load(kept)
    cuda = torch.cuda.is_available()
    words = WanVACEPipeline.from_pretrained(
        model, transformer=None, vae=None, torch_dtype=torch.bfloat16 if cuda else torch.float32
    )
    size = sum(p.numel() * p.element_size() for p in words.text_encoder.parameters())
    notes["text_model_gb"] = round(size / 1e9, 2)
    if cuda:
        free = torch.cuda.mem_get_info()[0]
        whole = free > size * TEXT_ROOM
        notes["text_model"], notes["card_free_gb_at_start"] = (
            "whole on the card" if whole else "a layer at a time",
            round(free / 1e9, 2),
        )
        if whole:
            words.to("cuda")
        else:
            words.enable_sequential_cpu_offload()
    with torch.no_grad():
        said, unsaid = words.encode_prompt(
            prompt, NEGATIVE, do_classifier_free_guidance=True, max_sequence_length=PROMPT_TOKENS,
            device="cuda" if cuda else "cpu",
        )  # fmt: skip
    said, unsaid = said.float().cpu(), unsaid.float().cpu()
    kept.parent.mkdir(parents=True, exist_ok=True)
    torch.save((said, unsaid), kept.with_suffix(".tmp"))
    kept.with_suffix(".tmp").replace(kept)  # a run stopped mid-write leaves no half file under the name
    del words
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return said, unsaid


def load_painter(model: Path, shift: float) -> tuple[Any, Any]:
    """The painter and the picture coder (VAE) with the scheduler's flow shift; on the card, each only while it works."""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline

    cuda = torch.cuda.is_available()
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(
        model, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16 if cuda else torch.float32
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=shift)
    if cuda:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cpu")
    return pipe, vae


def decode(pipe: Any, vae: Any, latents: Any, skip: int) -> np.ndarray:
    """The frames (n, h, w, 3) float in 0..1 of the painter's ``latents``, less the first ``skip`` of them (the
    reference pictures): the pipeline's own last step (diffusers 0.43.0 ``WanVACEPipeline.__call__``), apart so that
    a failure of it keeps the minutes of painting."""
    import torch

    z = latents[:, :, skip:].to(vae.device, vae.dtype)
    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean).view(shape).to(z.device, z.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(shape).to(z.device, z.dtype)
    with torch.no_grad():
        return pipe.video_processor.postprocess_video(
            vae.decode(z / std + mean, return_dict=False)[0], output_type="np"
        )[0]


def badge(frame: np.ndarray, label: str) -> np.ndarray:
    """``frame`` (h, w, 3) uint8 with ``label`` burned into its top left corner."""
    height = frame.shape[0]
    font, pad = ImageFont.load_default(size=max(12, height // 28)), height // 60
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    box = draw.textbbox((0, 0), label, font=font)
    draw.rounded_rectangle((pad, pad, box[2] + 3 * pad, box[3] + 3 * pad), radius=pad, fill=BADGE_PANEL)
    draw.text((2 * pad, 2 * pad), label, font=font, fill=BADGE_INK)
    return np.asarray(image)


def paint(request: Path, model_name: str) -> None:
    import diffusers
    import imageio.v3 as iio
    import torch

    began = time.time()
    model = resolve(model_name)
    (request / "error.txt").unlink(missing_ok=True)
    (request / "progress.txt").write_text("")
    settings = json.loads((request / "request.json").read_text(encoding="utf-8"))
    (width, height), n, steps = settings["size"], settings["frames"], settings["steps"]
    real, paint_here = np.load(request / "src.npy"), np.load(request / "mask.npy")
    assert real.shape == (n, height, width, 3) and paint_here.shape == real.shape[:3], (
        "src.npy, mask.npy and request.json disagree"
    )
    assert (n - 1) % 4 == 0, f"the model takes 4k+1 frames, not {n}"
    cuda = torch.cuda.is_available()
    times: dict[str, float] = {}
    notes: dict[str, Any] = {}

    t = time.time()
    say(request, "reading the prompt")
    said, unsaid = read_prompt(model, settings["prompt"], notes)
    times["prompt_s"] = round(time.time() - t, 1)

    t = time.time()
    say(request, "loading the painter")
    pipe, vae = load_painter(model, settings["shift"])
    times["load_s"] = round(time.time() - t, 1)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    video = [
        Image.fromarray(np.where(m[..., None], 128, f).astype(np.uint8)) for f, m in zip(real, paint_here, strict=True)
    ]  # grey where it paints
    holes = [Image.fromarray(np.where(m, 255, 0).astype(np.uint8)) for m in paint_here]
    reference = (
        [Image.open(request / "reference.jpg").convert("RGB").resize((width, height))]
        if settings["reference"]
        else None
    )
    ticks: list[float] = []

    def tick(_pipe: Any, step: int, _timestep: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        ticks.append(time.time())
        say(request, f"step {step + 1}/{steps}")
        return kwargs

    say(request, f"painting {n} frames at {width}x{height}")
    t = time.time()
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float32
    latents = pipe(
        video=video, mask=holes, reference_images=reference,
        prompt_embeds=said.to(device, dtype), negative_prompt_embeds=unsaid.to(device, dtype),
        height=height, width=width, num_frames=n, num_inference_steps=steps, guidance_scale=settings["guidance"],
        generator=torch.Generator().manual_seed(settings["seed"]), callback_on_step_end=tick, output_type="latent",
    ).frames  # fmt: skip
    times["paint_s"] = round(time.time() - t, 1)
    if len(ticks) > 1:
        times["step_s"] = round((ticks[-1] - ticks[0]) / (len(ticks) - 1), 2)
    torch.save(latents.float().cpu(), request / "latents.pt")  # the minutes of painting survive whatever decoding does

    say(request, "turning the result into frames")
    t = time.time()
    vae.to(device)
    try:
        out = decode(pipe, vae, latents, len(reference or []))
    except torch.OutOfMemoryError:  # not enough card memory for whole frames: in tiles
        gc.collect()
        torch.cuda.empty_cache()
        vae.enable_tiling()
        notes["decoded"] = "in tiles"
        say(request, "out of card memory; decoding in tiles")
        out = decode(pipe, vae, latents, len(reference or []))
    times["decode_s"] = round(time.time() - t, 1)
    generated = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    assert generated.shape == real.shape, f"the model answered {generated.shape}, asked for {real.shape}"

    # Real pixels stay exactly as recorded; the model's are used only where the mask says nothing real is there.
    share = float(paint_here.mean())
    painted = np.where(paint_here[..., None], generated, real)
    np.save(request / "painted.npy", painted)
    label = f"Imagined {share:.0%} of this view"
    iio.imwrite(request / "filled.mp4", np.stack([badge(f, label) for f in painted]), fps=settings["fps"], codec="libx264",
                quality=CLIP_QUALITY, macro_block_size=1)  # fmt: skip

    run = {
        "model": model_name, "prompt": settings["prompt"], "frames": n, "size": [width, height], "fps": settings["fps"],
        "steps": steps, "guidance": settings["guidance"], "shift": settings["shift"], "seed": settings["seed"],
        "reference": reference is not None, "painted_share": round(share, 3), **times, **notes,
        "clip_s": round(n / settings["fps"], 2), "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "peak_card_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "torch": torch.__version__, "diffusers": diffusers.__version__, "seconds": round(time.time() - began, 1),
    }  # fmt: skip
    (request / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    say(request, "done")


def resolve(model: str) -> Path:
    """The model's folder: the folder named, or the Hugging Face id's snapshot in HF_HOME (never downloaded here)."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def fetch(model_id: str) -> None:
    """Download ``model_id`` into HF_HOME, one line on stdout when it is there."""
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    print(f"{model_id}: {snapshot_download(model_id)} ({time.monotonic() - started:.1f} s)", flush=True)


def tiny(out: Path) -> None:
    """A pipeline of the real one's classes and layout with random weights (a few hundred kilobytes, no network), so
    that ``paint`` can be run end to end on a machine with no card. Its pictures mean nothing."""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel

    torch.manual_seed(0)
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}  # every word is unknown: the text model is random anyway
    words = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    text = T5EncoderModel(T5Config(vocab_size=len(vocab), d_model=32, d_kv=8, d_ff=37, num_layers=2, num_heads=4))
    vae = AutoencoderKLWan(
        base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True]
    )
    net = WanVACETransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16, text_dim=32,
        freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=1024,
        vace_layers=[0, 2], vace_in_channels=96,
    )  # fmt: skip
    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=1.0
    )
    WanVACEPipeline(
        tokenizer=tokenizer, text_encoder=text, transformer=net, vae=vae, scheduler=scheduler
    ).save_pretrained(out)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="paint.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--fetch", metavar="MODEL_ID")
    parser.add_argument("--tiny", metavar="OUT", type=Path)
    args = parser.parse_args(argv)
    if args.fetch:
        fetch(args.fetch)
    elif args.tiny:
        tiny(args.tiny)
    elif args.request and args.model:
        try:
            paint(args.request, args.model)
        except BaseException:
            (args.request / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
    else:
        parser.error("give REQUEST and MODEL, or --fetch MODEL_ID, or --tiny OUT")


if __name__ == "__main__":
    main(sys.argv[1:])
