"""Paint what a view's recording never saw, with Wan 2.1 VACE 1.3B (Apache-2.0), in this environment (``services/painter``).

    python paint.py REQUEST MODEL     paint the request's unseen part
    python paint.py --fetch MODEL_ID  download the model, and the rCM weights converted beside it: what the desktop
                                      pack's install does once
    python paint.py --tiny OUT        write a pipeline of the real one's classes with random weights, its rCM weights
                                      among them, for tests
    python paint.py --bench REQUEST OUT --settings NAME[,NAME...] [--model MODEL]
                                      paint one request under named settings (``BENCH``), one after another, each into
                                      its own folder of OUT (docs/imagined-server.md, "The benchmark")

Run as a file in its own environment, never imported by the core (``ingest.imagined.job`` starts it): the GPU stack
stays out of the receiver. REQUEST is a folder made by ``ingest.imagined.request``: ``request.json`` (``size``,
``frames``, ``fps``, ``sampler``, ``steps``, ``guidance``, ``shift`` or ``sigma_max``, ``seed``, ``prompt``,
``references``, ``keep``, ``doubtful``, ``holes``), ``src.npy`` (frames, h, w, 3: uint8, the real pixels, grey where no
frame of the recording saw) and ``mask.npy`` (frames, h, w: bool, True where none did). The arrays are the view; ``size`` is
what the model paints at, and a smaller one is painted at that size and scaled up to the view.

What the model is shown past that is the request's repair (``compose``; docs/imagined-server.md, "Repair"), nothing unless it
says so: ``references`` keyframes shown whole (``reference_K.jpg``); with ``keep`` "trusted" only the real pixels that
``trust.npy`` (uint8: 2 kept, 1 doubtful, 0 gone) keeps are kept, and the doubtful ones are painted again, as a "hole" or with
their pixels as a "hint" (``doubtful``); with ``holes`` "fill" what is painted starts from ``fill.npy`` (the view filled
without a model) in place of grey. MODEL is a folder of the diffusers model or its Hugging Face id, which is looked up in HF_HOME and never
downloaded here: nothing starts a 19 GB download in the background.

Two samplers (``sampler``):

- ``rcm``: the network's base is rCM's distillation of Wan 2.1 T2V 1.3B (score-regularized continuous-time
  consistency), sampled in ``steps`` network passes without guidance (``RcmSampler``). The VACE blocks, which read the
  real pixels and the mask, stay VACE's own. Checkpoint: https://huggingface.co/worstcoder/rcm-Wan, licence apache-2.0
  (its model card), base model Wan-AI/Wan2.1-T2V-1.3B; code: https://github.com/NVlabs/rcm, Apache-2.0 (LICENSE.txt),
  and https://github.com/thu-ml/TurboDiffusion, Apache-2.0 (LICENSE), which samples Wan 1.3B with the same loop.
- ``unipc``: the model's own sampler with guidance (two passes a step), as measured in request 67 (LEGACY).

Writes into REQUEST (or, for ``--bench``, the setting's folder): ``filled.mp4`` (the view with the "Imagined N% of this
view" badge), ``painted.npy`` (the same frames without the badge, which the lift reads: the model's pixels where the
it paints, the real ones exactly as recorded elsewhere), ``latents.pt`` (kept before decoding), ``run.json``
(settings, seconds, card memory, the attention kernel), ``progress.txt`` (a line as each phase starts, so that the job
sees life in every one: ``prompt``, ``load``, ``encode ...``, ``step k/N`` as each step ends, ``decode``, ``done``) and,
if it fails, ``error.txt``. Out of card memory before the first step, the painting is tried once more with model
offload (``run.json`` ``offload_reason``). ``--bench`` adds ``painted.mp4``: the unbadged frames, for the benchmark's
scoring and its sheet, which marks them as imagined."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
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
MODEL_ID = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"  # the pack's model (apps/desktop/src-tauri/src/packs.rs PAINTER_MODEL)

# The rCM checkpoint, at a pinned revision of its repository, checked by its size and the sha256 of its LFS object.
RCM_REPO, RCM_FILE = "worstcoder/rcm-Wan", "rCM_Wan2.1_T2V_1.3B_480p.pt"
RCM_REVISION = "142d77a331f1516fea772607c1bf25a2785a2505"
RCM_BYTES, RCM_SHA256 = 2_838_262_729, "3baa20e8e64c7f1ee6e4a377f5a04b8e4d193e0a1a1241814879a004fd77370a"
RCM_FOLDER = "transformer_rcm"  # beside the model's own ``transformer``: the base part of it, rCM's
RCM_WEIGHTS, RCM_SOURCE = "diffusion_pytorch_model.safetensors", "source.json"
RCM_PREFIX = "net."  # the checkpoint holds the network under this name (the official loader strips it)
# Tallies the training kept with the network: not weights, and not loaded by the official loader either.
RCM_COUNTERS = ("accum_video_sample_counter", "accum_image_sample_counter", "accum_iteration", "accum_train_in_hours")
VACE_PREFIX = "vace_"  # the parts of WanVACETransformer3DModel that are VACE's, which rCM does not replace

# Wan's names to diffusers', applied one after another to each name: diffusers 0.43.0
# ``scripts/convert_wan_to_diffusers.py`` ``TRANSFORMER_KEYS_RENAME_DICT``, the entries a text-to-video Wan has, in its
# order. Wan runs its norms as norm1, norm3, norm2 and diffusers names them in that order, hence the swap.
WAN_RENAMES = (
    ("time_embedding.0", "condition_embedder.time_embedder.linear_1"),
    ("time_embedding.2", "condition_embedder.time_embedder.linear_2"),
    ("text_embedding.0", "condition_embedder.text_embedder.linear_1"),
    ("text_embedding.2", "condition_embedder.text_embedder.linear_2"),
    ("time_projection.1", "condition_embedder.time_proj"),
    ("head.modulation", "scale_shift_table"),
    ("head.head", "proj_out"),
    ("modulation", "scale_shift_table"),
    ("ffn.0", "ffn.net.0.proj"),
    ("ffn.2", "ffn.net.2"),
    ("norm2", "norm__placeholder"),
    ("norm3", "norm2"),
    ("norm__placeholder", "norm3"),
    ("self_attn.q", "attn1.to_q"),
    ("self_attn.k", "attn1.to_k"),
    ("self_attn.v", "attn1.to_v"),
    ("self_attn.o", "attn1.to_out.0"),
    ("self_attn.norm_q", "attn1.norm_q"),
    ("self_attn.norm_k", "attn1.norm_k"),
    ("cross_attn.q", "attn2.to_q"),
    ("cross_attn.k", "attn2.to_k"),
    ("cross_attn.v", "attn2.to_v"),
    ("cross_attn.o", "attn2.to_out.0"),
    ("cross_attn.norm_q", "attn2.norm_q"),
    ("cross_attn.norm_k", "attn2.norm_k"),
)

# rCM's sampler: the official inference script's (NVlabs/rcm ``rcm/inference/wan2pt1_t2v_rcm_infer.py``): the first
# noise level ``--sigma_max`` 80, and the TrigFlow times between it and 0, "for better visual quality" (the first
# release had 1.3, 1.0, 0.6). The script takes 1 to 4 steps: one more than there are times between.
SIGMA_MAX = 80.0
MID_T = (1.5, 1.4, 1.0)
TIME_SCALE = 1000  # the network is given the rectified-flow time t in [0, 1] as 1000 t, as Wan's own sampler does

# What the painter holds on the card while it paints, past its weights (``needs``): the VACE hints (one per VACE
# layer, kept from the first block to the last) with the hidden and control states, and the widest step of a block,
# its feed-forward's two activations. Attention runs in a fused kernel whose memory grows with the tokens, not their
# square. Each is tokens x width x the element size.
HELD_STATES = 2  # the hidden states and the control states, beside the hints
FFN_ACTIVATIONS = 2  # the feed-forward's first projection and its GELU, alive at once
WORK_ROOM = 1.25  # what the caching allocator keeps beyond what is live: a quarter more, for fragmentation

# The card's memory. On Windows the driver's system-memory fallback lets an allocation past the card's physical memory
# spill into the computer's memory and run many times slower instead of failing: on the first RTX 5070 run a painting
# peaked at 12.50 GB with 11.51 GB free, and the old settings' steps slowed from 46 s to 652 s. So PyTorch's allocator
# is held to the memory free when the painter starts, less ``CARD_MARGIN_GB`` (``Card.hold``): past that an allocation
# raises out-of-memory, which the painter answers (model offload, tiles), in every phase.
CARD_MARGIN_GB = 0.5  # not measured, a round half gigabyte: what the process takes outside PyTorch's allocator after
# the start (kernels the libraries load at first use, cuBLAS and cuDNN handles) and what the desktop may add meanwhile
# The VAE's working memory to encode or decode the clip at w x h, a pixel of the frame at a time: calibrated on that run.
# rcm4 at 832 x 480 peaked at 12.50 GB with the network and the VAE on the card (4.31 + 0.25 GB): 7.94 GB left, 19,880
# bytes a pixel. At 640 x 368 the rate predicts 9.24 GB where the run peaked at 8.88 GB (4% high). Which of the encode
# and the decode set the peak is not known; the encoder mirrors the decoder's channels at each resolution, so both are
# taken at this rate.
VAE_BYTES_PER_PIXEL = 19_880

# What is under the mask where the request gives nothing else: VACE's own grey for a part to generate (its guide: 127; 128 here).
GREY = 128
# ``trust.npy``'s levels (``ingest.imagined.trust``; a test checks they agree).
GONE, DOUBTFUL, KEPT = 0, 1, 2
REPAIR = ("keep", "doubtful", "holes", "anchors", "back", "rise")  # the request's repair, told again in ``run.json``

# The benchmark's settings, each applied over the request's (docs/imagined-server.md, "The benchmark"). ``legacy`` and
# ``rcm4`` are ``ingest.imagined.request``'s LEGACY and default (a test checks they agree). ``rcm4-640`` paints at
# 640 x 368: one pass is dominated by attention over the tokens, which grows with their square; this size has 59% of
# 832 x 480's tokens (19,320 of 32,760 at 81 frames), so about 35% of its attention, keeps the aspect within 0.4% and
# both sides multiples of 16 (the VAE's 8 times the patch's 2). The painting is scaled back up to the view, so the
# benchmark sees what the speed costs in sharpness. A request can bring settings of its own (``bench.json``: a name to what it
# changes), which go before these.
OWN_BENCH = "bench.json"
BENCH: dict[str, dict[str, Any]] = {
    "legacy": {"sampler": "unipc", "steps": 30, "guidance": 5.0, "shift": 3.0},
    "rcm4": {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": SIGMA_MAX},
    "rcm2": {"sampler": "rcm", "steps": 2, "guidance": 1.0, "sigma_max": SIGMA_MAX},
    "rcm4-640": {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": SIGMA_MAX, "size": [640, 368]},
}


def say(folder: Path, text: str) -> None:
    """A line for the terminal and for ``progress.txt``."""
    print(text, flush=True)
    with (folder / "progress.txt").open("a", encoding="utf-8") as log:
        log.write(text + "\n")


def prompt_cache() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HOME) / PROMPTS


def read_prompt(model: Path, prompt: str, notes: dict[str, Any], room: int | None = None) -> tuple[Any, Any]:
    """The prompt and the negative prompt as the text model reads them (embeddings, float32, on the processor). The
    text model is several times the size of the painter, so it is alone on the card (whole if it fits, else fed
    through a layer at a time) and then let go. ``room`` is the card's budget in bytes (``Card``), None without a card.
    What it made of a prompt is kept by a hash of the prompt and the model, so a prompt is read once for every request
    after it."""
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
        whole = room is not None and room > size * TEXT_ROOM
        notes["text_model"] = "whole on the card" if whole else "a layer at a time"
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


# ---- rCM: the weights ---------------------------------------------------------------------------------------------


def rcm_to_diffusers(state: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """rCM's checkpoint (``net.``-prefixed names of ``rcm/networks/wan2pt1.py`` ``WanModel``) as the base part of a
    diffusers Wan transformer of ``config``: the names renamed (``WAN_RENAMES``), the training's tallies left out, and
    the patch embedding, which rCM runs as a Linear on patches flattened channel first (``(c kt kh kw)``, its
    ``WanModel.forward``), put back into the Conv3d it is equivalent to (out, channels, kt, kh, kw)."""
    out = {}
    for key, value in state.items():
        name = key.removeprefix(RCM_PREFIX)
        if name in RCM_COUNTERS:
            continue
        for old, new in WAN_RENAMES:
            name = name.replace(old, new)
        if name == "patch_embedding.weight":
            value = value.reshape(value.shape[0], config["in_channels"], *config["patch_size"])
        out[name] = value.contiguous()
    return out


def check_base(weights: Mapping[str, Any], transformer: Any) -> None:
    """Raise unless ``weights`` are exactly the base (non-VACE) part of ``transformer``: every name, no other, and every
    shape the same."""
    base = {k: v.shape for k, v in transformer.state_dict().items() if not k.startswith(VACE_PREFIX)}
    missing, unexpected = sorted(base.keys() - weights.keys()), sorted(weights.keys() - base.keys())
    wrong = sorted(k for k in base.keys() & weights.keys() if tuple(weights[k].shape) != tuple(base[k]))
    if missing or unexpected or wrong:
        raise ValueError(
            f"the rCM weights do not fit the model: missing {missing}, unexpected {unexpected}, shapes {wrong}"
        )


def convert_rcm(checkpoint: Path, model: Path) -> int:
    """Convert the rCM ``checkpoint`` (a ``torch.save`` file, read through a memory map) into ``model``'s
    ``RCM_FOLDER``, checked against the model's own transformer built on the meta device. Returns the tensors written."""
    import torch
    from diffusers import WanVACETransformer3DModel
    from safetensors.torch import save_file

    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    with torch.device("meta"):
        net = WanVACETransformer3DModel.from_config(
            WanVACETransformer3DModel.load_config(model, subfolder="transformer")
        )
    weights = rcm_to_diffusers(state, net.config)
    check_base(weights, net)
    folder = model / RCM_FOLDER
    folder.mkdir(exist_ok=True)
    save_file(weights, folder / f"{RCM_WEIGHTS}.tmp")
    (folder / f"{RCM_WEIGHTS}.tmp").replace(folder / RCM_WEIGHTS)  # a stopped conversion leaves no half file
    source = {"repository": RCM_REPO, "file": RCM_FILE, "revision": RCM_REVISION, "sha256": RCM_SHA256}
    (folder / RCM_SOURCE).write_text(json.dumps({**source, "tensors": len(weights)}, indent=1), encoding="utf-8")
    return len(weights)


def check_file(path: Path, size: int, sha256: str) -> None:
    """Raise unless the file at ``path`` has ``size`` bytes and that sha256."""
    if path.stat().st_size != size:
        raise ValueError(f"{path.name} has {path.stat().st_size} bytes, not {size}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"{path.name} has sha256 {digest}, not {sha256}")


def fetch_rcm(model: Path) -> None:
    """The rCM checkpoint (2.8 GB) downloaded at its pinned revision, checked, converted beside ``model`` and let go.
    Nothing is downloaded when the conversion of this revision is there."""
    from huggingface_hub import constants, hf_hub_download

    done = model / RCM_FOLDER / RCM_SOURCE
    if done.is_file() and json.loads(done.read_text(encoding="utf-8")).get("sha256") == RCM_SHA256:
        print(f"{RCM_REPO}/{RCM_FILE}: converted before, in {done.parent}", flush=True)
        return
    started = time.monotonic()
    staging = Path(constants.HF_HOME) / "daycube-rcm-download"
    try:
        path = Path(hf_hub_download(RCM_REPO, RCM_FILE, revision=RCM_REVISION, local_dir=staging))
        check_file(path, RCM_BYTES, RCM_SHA256)
        tensors = convert_rcm(path, model)
    finally:
        gc.collect()  # the checkpoint's memory map closed first: Windows keeps an open file from being deleted
        shutil.rmtree(staging, ignore_errors=True)  # the converted file is what paints; the download is let go
    print(f"{RCM_REPO}/{RCM_FILE}: {tensors} tensors in {model / RCM_FOLDER} ({time.monotonic() - started:.1f} s)")


def load_rcm(transformer: Any, model: Path) -> None:
    """rCM's base weights (``fetch_rcm``) into ``transformer``, whose VACE blocks stay the model's."""
    from safetensors.torch import load_file

    path = model / RCM_FOLDER / RCM_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"no rCM weights beside the model ({path}): run paint.py --fetch {MODEL_ID}")
    weights = load_file(path)
    check_base(weights, transformer)
    transformer.load_state_dict(weights, strict=False)


def rcm_layout(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """The parameters of rCM's Wan network (``rcm/networks/wan2pt1.py`` ``WanModel``, text to video) for a diffusers
    transformer ``config``, by name and shape: what ``--tiny`` writes as an rCM checkpoint."""
    width, ffn = config["num_attention_heads"] * config["attention_head_dim"], config["ffn_dim"]
    patch = math.prod(config["patch_size"])
    shapes: dict[str, tuple[int, ...]] = {}

    def linear(name: str, inputs: int, outputs: int) -> None:
        shapes[f"{name}.weight"], shapes[f"{name}.bias"] = (outputs, inputs), (outputs,)

    linear("patch_embedding", config["in_channels"] * patch, width)
    linear("text_embedding.0", config["text_dim"], width)
    linear("text_embedding.2", width, width)
    linear("time_embedding.0", config["freq_dim"], width)
    linear("time_embedding.2", width, width)
    linear("time_projection.1", width, 6 * width)
    for b in range(config["num_layers"]):
        shapes[f"blocks.{b}.modulation"] = (1, 6, width)
        for attention in ("self_attn", "cross_attn"):
            for part in "qkvo":
                linear(f"blocks.{b}.{attention}.{part}", width, width)
            shapes[f"blocks.{b}.{attention}.norm_q.weight"] = shapes[f"blocks.{b}.{attention}.norm_k.weight"] = (width,)
        shapes[f"blocks.{b}.norm3.weight"] = shapes[f"blocks.{b}.norm3.bias"] = (width,)
        linear(f"blocks.{b}.ffn.0", width, ffn)
        linear(f"blocks.{b}.ffn.2", ffn, width)
    shapes["head.modulation"] = (1, 2, width)
    linear("head.head", width, patch * config["out_channels"])
    return shapes


# ---- rCM: the sampler ---------------------------------------------------------------------------------------------


def rcm_times(steps: int, sigma_max: float) -> Any:
    """The rectified-flow times of an rCM run of ``steps`` (float64, ``steps + 1`` of them, the last 0): TrigFlow's
    ``atan(sigma_max)``, ``MID_T[: steps - 1]`` and 0, each turned into ``sin t / (cos t + sin t)``."""
    import torch

    if not 1 <= steps <= len(MID_T) + 1:
        raise ValueError(f"rCM samples in 1 to {len(MID_T) + 1} steps, not {steps}")
    trig = torch.tensor([math.atan(sigma_max), *MID_T[: steps - 1], 0.0], dtype=torch.float64)
    return torch.sin(trig) / (torch.cos(trig) + torch.sin(trig))


class RcmSampler:
    """rCM's few-step sampler in the shape of a diffusers scheduler, so that ``WanVACEPipeline`` drives it and builds the
    VACE context as it always does. Copied in behaviour from the official loop (NVlabs/rcm
    ``rcm/inference/wan2pt1_t2v_rcm_infer.py``, the sampling loop of its ``__main__``, lines 132-172; TurboDiffusion's
    ``turbodiffusion/inference/wan2.1_t2v_infer.py`` has the same loop, lines 98-138):

    - the times are ``rcm_times``; the state starts as Gaussian noise times the first (``start``);
    - each step gives the network the time as ``TIME_SCALE`` t in bfloat16 (the official loop casts the time with the
      latents to bfloat16), takes its velocity ``v``, and sets ``x = (1 - t_next) (x - t v) + t_next z``: the clean
      picture ``x - t v`` noised again to the next time with fresh noise ``z``; the last step's ``t_next`` is 0;
    - the state is float64 and the noise float32, from one generator: the start's first, then a draw a step.

    Where it differs from the official loop: ``WanVACEPipeline.prepare_latents`` hands the start on as float32 (the
    first state rounded by at most 6e-8 of its size, far below the network's own bfloat16; the steps' states stay
    float64), and the generator is the processor's where the official one is the card's (the same law, other numbers).
    No guidance: one network pass a step."""

    order = 1  # network passes a step, as the pipeline counts them

    def __init__(self, sigma_max: float, generator: Any) -> None:
        self.sigma_max, self.generator = sigma_max, generator
        self.times: Any = None
        self.timesteps: Any = None
        self.index = 0

    def set_timesteps(self, num_inference_steps: int, device: Any = None) -> None:
        import torch

        self.times, self.index = rcm_times(num_inference_steps, self.sigma_max), 0
        given = (self.times[:-1].float() * TIME_SCALE).to(torch.bfloat16)
        self.timesteps = given.float().to(device)

    def start(self, shape: Sequence[int]) -> Any:
        """The first state: noise of ``shape`` times the first time (float64), drawn before any step's."""
        import torch

        return torch.randn(*shape, dtype=torch.float32, generator=self.generator).double() * self.times[0]

    def step(self, model_output: Any, timestep: Any, sample: Any, return_dict: bool = False) -> tuple[Any]:
        import torch

        now, then = self.times[self.index], self.times[self.index + 1]
        noise = torch.randn(*sample.shape, dtype=torch.float32, generator=self.generator).to(sample.device)
        self.index += 1
        return ((1 - then) * (sample.double() - now * model_output.double()) + then * noise,)


# ---- painting -----------------------------------------------------------------------------------------------------


def load_painter(model: Path, settings: Mapping[str, Any]) -> tuple[Any, Any]:
    """The painter and its picture coder (VAE), both in bfloat16 on a card (float32 on the processor), with the
    request's sampler: rCM's base weights (``RcmSampler`` is made for each try, ``attempt``), or UniPC with the flow
    shift."""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=dtype)
    pipe = WanVACEPipeline.from_pretrained(model, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=dtype)
    if settings["sampler"] == "rcm":
        load_rcm(pipe.transformer, model)
    else:
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=settings["shift"])
    return pipe, vae


def tokens(pipe: Any, frames: int, width: int, height: int, references: int = 0) -> int:
    """The tokens one network pass attends over: the latent frames (the VAE keeps the first and one in four after it, and each
    of the ``references`` is one more) times the patches of a latent frame."""
    _, ph, pw = pipe.transformer.config.patch_size
    spatial, temporal = pipe.vae_scale_factor_spatial, pipe.vae_scale_factor_temporal
    return ((frames - 1) // temporal + 1 + references) * (height // (spatial * ph)) * (width // (spatial * pw))


def weight_bytes(model: Any) -> int:
    """Bytes of ``model``'s weights as they are held (some of diffusers' Wan modules stay in float32)."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def needs(
    pipe: Any, vae: Any, frames: int, width: int, height: int, guided: bool, references: int = 0
) -> dict[str, int]:
    """Bytes the painting needs on the card, by part (``network`` and ``vae`` weights; a network ``pass`` over its
    tokens: ``HELD_STATES``, ``FFN_ACTIVATIONS``, ``WORK_ROOM``, and with guidance the conditional prediction kept
    through the unconditional pass; the VAE's ``coding``, ``VAE_BYTES_PER_PIXEL``), and by phase plan: ``whole`` (the
    network and the VAE on the card through the encoding and the steps), ``offloaded`` (each on the card only while it
    works) and ``decode`` (the VAE alone: the network is let go first)."""
    config = pipe.transformer.config
    count, size = tokens(pipe, frames, width, height, references), pipe.transformer.dtype.itemsize
    width_ = config.num_attention_heads * config.attention_head_dim
    held = (len(config.vace_layers) + HELD_STATES) * count * width_ * size
    widest = FFN_ACTIVATIONS * count * config.ffn_dim * size
    latent = config.in_channels * count * math.prod(config.patch_size) * 4  # one prediction, float32
    network, coder = weight_bytes(pipe.transformer), weight_bytes(vae)
    work = int((held + widest) * WORK_ROOM) + (latent if guided else 0)
    coding = VAE_BYTES_PER_PIXEL * width * height
    return {
        "network": network, "vae": coder, "pass": work, "coding": coding,
        "whole": network + coder + max(work, coding), "offloaded": max(coder + coding, network + work),
        "decode": coder + coding,
    }  # fmt: skip


class Card:
    """The graphics card as the painter plans with it (``torch.cuda``); ``card`` gives one where there is a card, and
    the tests stand a pretend one in its place."""

    def free(self) -> int:
        import torch

        return torch.cuda.mem_get_info()[0]

    def total(self) -> int:
        import torch

        return torch.cuda.mem_get_info()[1]

    def allocated(self) -> int:
        import torch

        return torch.cuda.memory_allocated()

    def hold(self, budget: int) -> None:
        """No more than ``budget`` bytes for PyTorch's allocator: past it an allocation raises out-of-memory."""
        import torch

        torch.cuda.set_per_process_memory_fraction(budget / self.total())

    def clear(self) -> None:
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def card() -> Card | None:
    """The card the painter runs on, or None on the processor."""
    import torch

    return Card() if torch.cuda.is_available() else None


def offload(pipe: Any) -> None:
    """Each of the painter's models on the card only while it works (diffusers' model offload, which first takes the
    pipeline off the card), with what the card held let go."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.enable_model_cpu_offload()


def let_go(pipe: Any) -> None:
    """The network off the card for good (its weights onto the meta device, which holds none), and the pipeline's
    offload hooks removed: the decoder has the card without relying on the pipeline's last reference going."""
    pipe.remove_all_hooks()
    pipe.transformer.to("meta")
    gc.collect()


def place(pipe: Any, vae: Any, device: str, plan: dict[str, int], budget: int | None, notes: dict[str, Any]) -> bool:
    """Put the painter where it runs and say whether it is offloaded: whole when the ``budget`` holds ``plan``'s
    ``whole``, else offloaded; the VAE in tiles from the start when even its own part does not fit (``notes`` gets the
    reasons). Without a card (``budget`` None), as it is."""
    if budget is not None and plan["whole"] > budget:
        notes["offload_reason"] = f"the painting's need, {plan['whole'] / 1e9:.2f} GB, is over the card's budget"
        offload(pipe)
        if plan["decode"] > budget:
            vae.enable_tiling()
            notes["decode"], notes["decode_reason"] = "tiles", "the VAE's need is over the card's budget"
        return True
    pipe.to(device)
    return False


def attention_kernel(device: str, dtype: Any, heads: int, head_dim: int) -> str:
    """The kernel the painter's attention runs: diffusers' default backend (``native``) is PyTorch's scaled dot product
    attention, whose dispatcher picks it from the device, the type and the head size (no mask, no dropout), not the
    sequence's length; another backend chosen by ``DIFFUSERS_ATTN_BACKEND`` is named as it is."""
    import torch
    from torch.nn.attention import SDPBackend

    chosen = os.environ.get("DIFFUSERS_ATTN_BACKEND", "native")
    if chosen != "native":
        return chosen
    probe = torch.zeros(1, heads, 64, head_dim, device=device, dtype=dtype)
    try:
        return SDPBackend(torch._fused_sdp_choice(probe, probe, probe)).name.lower()
    except (AttributeError, RuntimeError, ValueError):  # a private call: a torch without it says nothing
        return "unknown"


def decode(processor: Any, vae: Any, latents: Any, skip: int) -> np.ndarray:
    """The frames (n, h, w, 3) float in 0..1 of the painter's ``latents``, less the first ``skip`` of them (the
    reference pictures): the pipeline's own last step (diffusers 0.43.0 ``WanVACEPipeline.__call__``), apart so that
    a failure of it keeps the minutes of painting."""
    import torch

    z = latents[:, :, skip:].to(vae.device, vae.dtype)
    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean).view(shape).to(z.device, z.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(shape).to(z.device, z.dtype)
    with torch.no_grad():
        frames = vae.decode(z / std + mean, return_dict=False)[0]
        return processor.postprocess_video(frames.float(), output_type="np")[0]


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


def compose(request: Path, settings: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The real pixels of ``request`` (n, h, w, 3), where the model paints (n, h, w) and what it is shown (n, h, w, 3): the real
    pixels where it does not paint, and under the mask grey, the fill or a doubtful pixel, as the settings ask (the module's
    docstring). VACE encodes what is under the mask apart from what is kept ("reactive" and "inactive" frames,
    ``WanVACEPipeline.prepare_video_latents``): it is a hint the model reads, and never part of what is kept."""
    real, holes = np.load(request / "src.npy"), np.load(request / "mask.npy")
    trusted, hint = settings.get("keep", "seen") == "trusted", settings.get("doubtful", "hole") == "hint"
    level = np.load(request / "trust.npy") if trusted else np.where(holes, GONE, KEPT).astype(np.uint8)
    paint_here = level != KEPT
    under = np.load(request / "fill.npy") if settings.get("holes", "grey") == "fill" else np.uint8(GREY)
    real_shown = level >= DOUBTFUL if hint else level == KEPT
    return real, paint_here, np.where(real_shown[..., None], real, under)


def reference_pictures(request: Path, count: int) -> list[Image.Image]:
    """The request's first ``count`` reference pictures, as they are: the pipeline fits each into the clip's frame whole, on
    white, as VACE's own code does (``preprocess_conditions``; ali-vilab/VACE ``wan_vace.py`` ``prepare_source``)."""
    return [Image.open(request / f"reference_{k}.jpg").convert("RGB") for k in range(count)]


def conditions(
    shown: np.ndarray, holes: np.ndarray, size: Sequence[int]
) -> tuple[list[Image.Image], list[Image.Image]]:
    """What VACE is given at the painted ``size``: the frames ``shown`` (``compose``) and the mask. Scaled down, a pixel
    of the mask is painted where any view pixel under it is, so that no hole shrinks shut."""
    width, height = size
    video, masks = [], []
    for frame, hole in zip(shown, holes, strict=True):
        picture = Image.fromarray(frame)
        mask = Image.fromarray(np.where(hole, 255, 0).astype(np.uint8))
        if picture.size != (width, height):
            picture = picture.resize((width, height), Image.Resampling.LANCZOS)
            mask = mask.resize((width, height), Image.Resampling.BOX).point(lambda v: 255 if v else 0)
        video.append(picture)
        masks.append(mask)
    return video, masks


def to_view(frames: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """The painted ``frames`` (n, h, w, 3) uint8 at the view's (h, w) of ``shape``: scaled up when painted smaller."""
    height, width = shape
    if frames.shape[1:3] == (height, width):
        return frames
    resample = Image.Resampling.BICUBIC
    return np.stack([np.asarray(Image.fromarray(f).resize((width, height), resample)) for f in frames])


def paint(request: Path, model_name: str, out: Path | None = None, changes: Mapping[str, Any] | None = None) -> None:
    """Paint ``request`` into ``out`` (the request's own folder unless given), with ``changes`` over its settings."""
    import diffusers
    import imageio.v3 as iio
    import torch

    began = time.time()
    out = out or request
    out.mkdir(parents=True, exist_ok=True)
    model = resolve(model_name)
    (out / "error.txt").unlink(missing_ok=True)
    (out / "progress.txt").write_text("")
    settings = {**json.loads((request / "request.json").read_text(encoding="utf-8")), **(changes or {})}
    (width, height), n, steps = settings["size"], settings["frames"], settings["steps"]
    real, paint_here, shown = compose(request, settings)
    assert len(real) == n and paint_here.shape == real.shape[:3], "src.npy, mask.npy and request.json disagree"
    assert (n - 1) % 4 == 0, f"the model takes 4k+1 frames, not {n}"
    assert settings["sampler"] in ("rcm", "unipc"), f"no sampler {settings['sampler']!r}: rcm or unipc"
    assert settings["sampler"] != "rcm" or settings["guidance"] == 1.0, "rCM samples without guidance (1.0)"
    cuda = torch.cuda.is_available()
    device, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float32)
    times: dict[str, float] = {}
    notes: dict[str, Any] = {}

    gpu = card()
    budget = None
    if gpu:  # held below the free memory before anything is on the card (``CARD_MARGIN_GB``)
        free, total = gpu.free(), gpu.total()
        budget = free - int(CARD_MARGIN_GB * 1e9)
        gpu.hold(budget)
        notes["card_total_gb"], notes["card_free_gb"] = round(total / 1e9, 2), round(free / 1e9, 2)
        notes["card_budget_gb"] = round(budget / 1e9, 2)

    t = time.time()
    say(out, "prompt")
    said, unsaid = read_prompt(model, settings["prompt"], notes, budget)
    times["prompt_s"] = round(time.time() - t, 1)

    t = time.time()
    say(out, "load")
    pipe, vae = load_painter(model, settings)
    guided = settings["guidance"] > 1.0
    references = reference_pictures(request, settings.get("references", 0))
    plan = needs(pipe, vae, n, width, height, guided, len(references))
    notes["need_gb"] = {key: round(value / 1e9, 2) for key, value in plan.items()}
    offloaded = place(pipe, vae, device, plan, budget, notes)
    times["load_s"] = round(time.time() - t, 1)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    video, holes = conditions(shown, paint_here, (width, height))
    del shown
    shape = (
        1, pipe.transformer.config.in_channels,
        (n - 1) // pipe.vae_scale_factor_temporal + 1 + len(references),
        height // pipe.vae_scale_factor_spatial, width // pipe.vae_scale_factor_spatial,
    )  # fmt: skip
    ticks: list[float] = []
    retries: list[dict[str, str]] = []

    def tick(_pipe: Any, step: int, _timestep: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        ticks.append(time.time())
        say(out, f"step {step + 1}/{steps}")
        return kwargs

    def attempt(pipe: Any) -> Any:
        """One painting from the start: an rCM sampler of its own (its generator's first draw is the start's), the
        pipeline's noise from the same seed: a second try paints what the first would have."""
        say(out, f"encode {n} frames at {width}x{height}")  # VACE's context is made first, inside the pipeline
        latents = None
        if settings["sampler"] == "rcm":
            pipe.scheduler = RcmSampler(settings["sigma_max"], torch.Generator().manual_seed(settings["seed"]))
            pipe.scheduler.set_timesteps(steps)
            latents = pipe.scheduler.start(shape)
        return pipe(
            video=video, mask=holes, reference_images=references or None, latents=latents,
            prompt_embeds=said.to(device, dtype), negative_prompt_embeds=unsaid.to(device, dtype) if guided else None,
            height=height, width=width, num_frames=n, num_inference_steps=steps, guidance_scale=settings["guidance"],
            generator=torch.Generator().manual_seed(settings["seed"]), callback_on_step_end=tick, output_type="latent",
        ).frames  # fmt: skip

    t = time.time()
    painted_latents = None
    while painted_latents is None:
        try:
            painted_latents = attempt(pipe)
        except torch.OutOfMemoryError:
            if offloaded:  # offloaded already: nothing smaller to try
                raise
        if painted_latents is None:  # out of the handler: the failed try's tensors are let go with its traceback
            where = f"after step {len(ticks)}" if ticks else "before the first step"
            say(out, f"out of card memory {where}: from the start again, with model offload")
            retries.append({"phase": "paint", "where": where, "then": "model offload, from the start"})
            notes["offload_reason"] = f"out of card memory {where}"
            ticks.clear()
            offload(pipe)
            offloaded = True
    times["paint_s"] = round(time.time() - t, 1)
    if len(ticks) > 1:
        times["step_s"] = round((ticks[-1] - ticks[0]) / (len(ticks) - 1), 2)
    torch.save(painted_latents.float().cpu(), out / "latents.pt")  # the painting survives whatever decoding does
    config = pipe.transformer.config
    kernel = attention_kernel(device, dtype, config.num_attention_heads, config.attention_head_dim)
    processor = pipe.video_processor
    let_go(pipe)  # the network is done: the card is the decoder's
    del pipe
    if gpu:
        gpu.clear()

    say(out, "decode")
    t = time.time()
    vae.to(device)
    if gpu and not vae.use_tiling:
        room = budget - gpu.allocated()
        notes["card_allocated_gb_before_decode"] = round(gpu.allocated() / 1e9, 2)
        if plan["coding"] > room:
            vae.enable_tiling()
            notes["decode"] = "tiles"
            notes["decode_reason"] = f"the decode's {plan['coding'] / 1e9:.2f} GB is over the {room / 1e9:.2f} GB left"
    frames_out = None
    while frames_out is None:
        try:
            frames_out = decode(processor, vae, painted_latents, len(references))
        except torch.OutOfMemoryError:
            if vae.use_tiling:  # in tiles already: nothing smaller to try
                raise
        if frames_out is None:
            say(out, "out of card memory in the decode: in tiles")
            retries.append({"phase": "decode", "where": "whole frames", "then": "tiles"})
            notes["decode"], notes["decode_reason"] = "tiles", "out of card memory decoding whole frames"
            if gpu:
                gpu.clear()
            vae.enable_tiling()
    notes.setdefault("decode", "whole")
    times["decode_s"] = round(time.time() - t, 1)
    generated = to_view((np.clip(frames_out, 0, 1) * 255).round().astype(np.uint8), real.shape[1:3])
    assert generated.shape == real.shape, f"the model answered {generated.shape}, asked for {real.shape}"

    # Real pixels that are kept stay exactly as recorded; the model's are used only where it was to paint.
    share = float(paint_here.mean())
    painted = np.where(paint_here[..., None], generated, real)
    np.save(out / "painted.npy", painted)
    label = f"Imagined {share:.0%} of this view"
    iio.imwrite(out / "filled.mp4", np.stack([badge(f, label) for f in painted]), fps=settings["fps"], codec="libx264",
                quality=CLIP_QUALITY, macro_block_size=1)  # fmt: skip

    own = "sigma_max" if settings["sampler"] == "rcm" else "shift"  # the one setting each sampler has alone
    chosen = {key: settings[key] for key in ("sampler", "steps", "guidance", own)}
    run = {
        "model": model_name, "prompt": settings["prompt"], "frames": n, "size": [width, height],
        "view": [real.shape[2], real.shape[1]], "fps": settings["fps"], **chosen, "seed": settings["seed"],
        "references": len(references), **{key: settings[key] for key in REPAIR if key in settings},
        "painted_share": round(share, 3), **times, **notes,
        "clip_s": round(n / settings["fps"], 2), "offload": offloaded, "retries": retries, "sdpa": kernel,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if cuda else None,
        "torch": torch.__version__, "diffusers": diffusers.__version__, "seconds": round(time.time() - began, 1),
    }  # fmt: skip
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    say(out, "done")


def bench(request: Path, out: Path, names: Sequence[str], model_name: str) -> None:
    """Paint ``request`` under each of the settings ``names`` (its own ``bench.json``'s, else ``BENCH``'s), one after another,
    each into ``out/NAME`` with ``painted.mp4`` (unbadged) beside what a painting leaves. A setting that fails leaves its
    ``error.txt`` and the next one runs."""
    import imageio.v3 as iio
    import torch

    own = request / OWN_BENCH
    settings = {**BENCH, **(json.loads(own.read_text(encoding="utf-8")) if own.is_file() else {})}
    unknown = [name for name in names if name not in settings]
    if unknown:
        raise SystemExit(f"no benchmark setting {unknown}: one of {', '.join(settings)}")
    for name in names:
        folder = out / name
        try:
            paint(request, model_name, folder, settings[name])
            fps = json.loads((folder / "run.json").read_text(encoding="utf-8"))["fps"]
            iio.imwrite(folder / "painted.mp4", np.load(folder / "painted.npy"), fps=fps, codec="libx264",
                        quality=CLIP_QUALITY, macro_block_size=1)  # fmt: skip
        except Exception:
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"{name} failed: {traceback.format_exc().strip().splitlines()[-1]}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the next setting starts with the card as the last one found it


def resolve(model: str) -> Path:
    """The model's folder: the folder named, or the Hugging Face id's snapshot in HF_HOME (never downloaded here)."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def fetch(model_id: str) -> None:
    """Download ``model_id`` into HF_HOME and convert rCM's weights beside it, a line on stdout for each."""
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    folder = Path(snapshot_download(model_id))
    print(f"{model_id}: {folder} ({time.monotonic() - started:.1f} s)", flush=True)
    fetch_rcm(folder)


def tiny(out: Path) -> None:
    """A pipeline of the real one's classes and layout with random weights (a few hundred kilobytes, no network), and
    rCM weights for it made the way ``--fetch`` makes them (a checkpoint in rCM's layout, converted beside it), so
    that ``paint`` can be run end to end with either sampler on a machine with no card. Its pictures mean nothing."""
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
    state = {RCM_PREFIX + k: torch.randn(shape) * 0.02 for k, shape in rcm_layout(net.config).items()}
    state |= {RCM_PREFIX + k: torch.tensor(0) for k in RCM_COUNTERS}  # as the real checkpoint has them
    checkpoint = out / "rcm-tiny.pt"
    torch.save(state, checkpoint)
    convert_rcm(checkpoint, out)
    checkpoint.unlink()


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="paint.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--fetch", metavar="MODEL_ID")
    parser.add_argument("--tiny", metavar="OUT", type=Path)
    parser.add_argument("--bench", nargs=2, metavar=("REQUEST", "OUT"), type=Path)
    parser.add_argument("--settings", help=f"with --bench: names of {', '.join(BENCH)}, comma-separated")
    parser.add_argument(
        "--model", dest="bench_model", default=MODEL_ID, help="with --bench: the model (an id or folder)"
    )
    args = parser.parse_args(argv)
    if args.fetch:
        fetch(args.fetch)
    elif args.tiny:
        tiny(args.tiny)
    elif args.bench:
        if not args.settings:
            parser.error("--bench needs --settings NAME[,NAME...]")
        bench(*args.bench, args.settings.split(","), args.bench_model)
    elif args.request and args.model:
        try:
            paint(args.request, args.model)
        except BaseException:
            (args.request / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
    else:
        parser.error("give REQUEST and MODEL, or --fetch MODEL_ID, or --tiny OUT, or --bench REQUEST OUT --settings")


if __name__ == "__main__":
    main(sys.argv[1:])
