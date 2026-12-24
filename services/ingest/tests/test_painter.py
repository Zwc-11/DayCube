"""``services/painter/paint.py`` end to end, on a pipeline of the real model's classes with random weights (``--tiny``),
with either sampler.

It runs in the painter's own environment (torch, diffusers: gigabytes) as a child process, as the job runs it, so
it is skipped where that environment is not installed (``uv sync --project services/painter``, or
``DAYCUBE_PAINTER_PYTHON``). The pictures the random model paints mean nothing; what is tested is the protocol: the
files it leaves, real pixels exactly as recorded, the badge, the steps it tells, the prompt it keeps, an error it
leaves for a person, a painting at a smaller size, what a repair shows the model, and the benchmark's folders. ``test_painter_rcm.py`` holds the rCM
path to the reference's numbers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT, environment_python
from ingest.imagined import job, trust
from PIL import Image

PYTHON = environment_python("painter", windowless=False)
PAINT = PROJECT_ROOT / "services" / "painter" / "paint.py"
pytestmark = pytest.mark.skipif(
    PYTHON is None, reason="needs the painter environment (uv sync --project services/painter)"
)

SIZE, FRAMES, STEPS = (192, 112), 5, 3  # the tiny model's pictures are a multiple of 16 px: its coder's 8 and patch 2
LEGACY = {"sampler": "unipc", "steps": STEPS, "guidance": 5.0, "shift": 3.0}  # ``request.LEGACY``'s kind, fewer steps
RCM = {"sampler": "rcm", "steps": 2, "guidance": 1.0, "sigma_max": 80.0}
RUN_S = 600  # a run that takes longer than this is stuck (a few seconds on two cores)


@pytest.fixture(scope="module")
def hub(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Where the painter keeps what it reads (HF_HOME), apart from the real one, with no network."""
    return tmp_path_factory.mktemp("hub")


def run(*args: object, hub: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    assert PYTHON is not None
    environment = {**os.environ, "HF_HOME": str(hub), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    done = subprocess.run(
        [str(PYTHON), str(PAINT), *map(str, args)], env=environment, capture_output=True, text=True, timeout=RUN_S
    )
    assert not check or done.returncode == 0, done.stdout + done.stderr
    return done


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory, hub: Path) -> Path:
    folder = tmp_path_factory.mktemp("model") / "tiny-wan"
    run("--tiny", folder, hub=hub)
    return folder


def make_request(
    folder: Path, *, frames: int = FRAMES, prompt: str = "a room, as a photograph", sampler: dict[str, Any] = LEGACY
) -> np.ndarray:
    """A request folder: a flat colour as the real picture, a block in the middle of every frame to paint. Returns the
    mask."""
    width, height = SIZE
    folder.mkdir(parents=True)
    mask = np.zeros((frames, height, width), bool)
    mask[:, 30:80, 50:140] = True
    src = np.full((frames, height, width, 3), 90, np.uint8)
    src[..., 0] += (
        np.arange(width, dtype=np.uint8)[None, None, :] // 8
    )  # a gradient, so that an exact copy says something
    src[mask] = 128
    np.save(folder / "src.npy", src)
    np.save(folder / "mask.npy", mask)
    (folder / "request.json").write_text(
        json.dumps({
            "size": list(SIZE), "frames": frames, "fps": 16, **sampler, "seed": 0, "prompt": prompt, "real_share": 0.7,
        })
    )  # fmt: skip
    return mask


def read_clip(clip: Path) -> np.ndarray:
    """The frames (n, h, w, 3) of an mp4, read in the painter's own environment (the core has no video reader)."""
    assert PYTHON is not None
    out = clip.with_suffix(".frames.npy")
    snippet = "import sys, numpy as np, imageio.v3 as iio; np.save(sys.argv[2], iio.imread(sys.argv[1]))"
    subprocess.run([str(PYTHON), "-c", snippet, str(clip), str(out)], check=True, timeout=RUN_S)
    return np.load(out)


@pytest.fixture(scope="module")
def painted(tmp_path_factory: pytest.TempPathFactory, tiny: Path, hub: Path) -> tuple[Path, np.ndarray]:
    folder = tmp_path_factory.mktemp("request") / "request"
    mask = make_request(folder)
    run(folder, tiny, hub=hub)
    return folder, mask


def test_a_painting_leaves_what_the_job_and_the_lift_read(painted: tuple[Path, np.ndarray]) -> None:
    folder, _ = painted
    for name in ("filled.mp4", "painted.npy", "latents.pt", "run.json", "progress.txt"):
        assert (folder / name).is_file(), name
    assert not (folder / "error.txt").exists()
    run_json = json.loads((folder / "run.json").read_text())
    assert run_json["steps"] == STEPS and run_json["frames"] == FRAMES and run_json["size"] == list(SIZE)
    assert (run_json["sampler"], run_json["guidance"], run_json["shift"]) == ("unipc", 5.0, 3.0)
    assert run_json["model"].endswith("tiny-wan") and run_json["device"] == "cpu" and run_json["prompt"]
    assert 0 < run_json["painted_share"] < 1
    for seconds in ("prompt_s", "load_s", "paint_s", "decode_s", "seconds"):
        assert run_json[seconds] >= 0, seconds
    # The card's words: no card here, so nothing offloaded and no peak; the attention kernel is the processor's.
    assert run_json["offload"] is False and run_json["peak_gb"] is None
    assert run_json["sdpa"] in ("flash_attention", "efficient_attention", "math") and run_json["torch"]
    assert run_json["clip_s"] == pytest.approx(FRAMES / 16, abs=0.01)


def test_the_real_pixels_are_exactly_as_recorded_and_only_the_mask_is_painted(painted: tuple[Path, np.ndarray]) -> None:
    folder, mask = painted
    out, src = np.load(folder / "painted.npy"), np.load(folder / "src.npy")
    assert out.shape == (FRAMES, SIZE[1], SIZE[0], 3) and out.dtype == np.uint8
    assert np.array_equal(out[~mask], src[~mask])  # not one value of a real pixel changed
    assert not np.array_equal(out[mask], src[mask])  # and the model's pixels are in the place of the grey


def test_the_painted_share_is_the_masks_and_the_badge_says_so(painted: tuple[Path, np.ndarray]) -> None:
    folder, mask = painted
    share = float(mask.mean())
    assert json.loads((folder / "run.json").read_text())["painted_share"] == pytest.approx(share, abs=5e-4)
    clip = read_clip(folder / "filled.mp4")
    out = np.load(folder / "painted.npy")
    assert clip.shape == out.shape  # the clip is the view at its own size, a frame each
    # The badge is burned into the top left corner and nowhere else: there the clip differs from the frames; elsewhere
    # (flat colour, so that the codec keeps it) it does not, by more than a codec's rounding.
    gap = np.abs(clip.astype(int) - out.astype(int)).max(-1)
    assert gap[:, :14, :80].max() > 40
    assert gap[:, 90:, :].mean() < 6
    assert (folder / "filled.mp4").read_bytes()[4:8] == b"ftyp"


def test_it_tells_each_phase_as_it_starts_and_each_step_as_it_ends(painted: tuple[Path, np.ndarray]) -> None:
    """The job's stall limit reads the file's life: every phase writes a line, the silent ones too."""
    folder, _ = painted
    lines = (folder / "progress.txt").read_text().splitlines()
    steps = [f"step {k}/{STEPS}" for k in range(1, STEPS + 1)]
    assert lines == ["prompt", "load", f"encode {FRAMES} frames at {SIZE[0]}x{SIZE[1]}", *steps, "decode", "done"]
    assert job.progress(folder) == (STEPS, STEPS)


def test_the_latents_are_kept_before_the_frames_are_made_from_them(painted: tuple[Path, np.ndarray]) -> None:
    folder, _ = painted
    assert (folder / "latents.pt").stat().st_size > 0
    assert (folder / "latents.pt").stat().st_mtime <= (folder / "painted.npy").stat().st_mtime


def test_a_prompt_is_read_once_and_kept_by_what_it_said_and_the_model(
    painted: tuple[Path, np.ndarray], tiny: Path, hub: Path, tmp_path: Path
) -> None:
    kept = sorted((hub / "daycube-prompts").glob("*.pt"))
    assert len(kept) == 1  # the first request in this module read it
    first = json.loads((painted[0] / "run.json").read_text())
    assert "text_model" not in first or "not needed" not in first["text_model"]
    again = tmp_path / "again"
    make_request(again)
    run(again, tiny, hub=hub)
    assert "not needed" in json.loads((again / "run.json").read_text())["text_model"]
    assert sorted((hub / "daycube-prompts").glob("*.pt")) == kept  # the same words and model: the same file
    other = tmp_path / "other"
    make_request(other, prompt="somewhere else, as a photograph")
    run(other, tiny, hub=hub)
    assert len(list((hub / "daycube-prompts").glob("*.pt"))) == 2


def test_a_request_the_model_cannot_take_stops_with_an_error_a_person_can_read(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    bad = tmp_path / "bad"
    make_request(bad, frames=6)  # the model takes 4k + 1 frames
    done = run(bad, tiny, hub=hub, check=False)
    assert done.returncode != 0
    assert "4k+1" in (bad / "error.txt").read_text() and not (bad / "filled.mp4").exists()
    assert job.last_line(bad / "error.txt").startswith("AssertionError")


def test_a_model_that_is_not_downloaded_is_not_downloaded_by_a_painting(hub: Path, tmp_path: Path) -> None:
    request = tmp_path / "request"
    make_request(request)
    done = run(request, "Wan-AI/Not-A-Real-Model-Id", hub=hub, check=False)  # offline, and a painting never fetches
    assert done.returncode != 0 and (request / "error.txt").is_file()


def test_there_is_no_way_to_start_with_nothing_to_do(hub: Path) -> None:
    done = run(hub=hub, check=False)
    assert done.returncode == 2 and "--fetch" in done.stderr


def test_rcm_paints_in_its_steps_with_the_real_pixels_kept(tiny: Path, hub: Path, tmp_path: Path) -> None:
    folder = tmp_path / "rcm"
    mask = make_request(folder, sampler=RCM)
    run(folder, tiny, hub=hub)
    out, src = np.load(folder / "painted.npy"), np.load(folder / "src.npy")
    assert np.array_equal(out[~mask], src[~mask]) and not np.array_equal(out[mask], src[mask])
    steps = [line for line in (folder / "progress.txt").read_text().splitlines() if line.startswith("step ")]
    assert steps == ["step 1/2", "step 2/2"] and job.progress(folder) == (2, 2)
    run_json = json.loads((folder / "run.json").read_text())
    assert (run_json["sampler"], run_json["steps"], run_json["guidance"], run_json["sigma_max"]) == (
        "rcm",
        2,
        1.0,
        80.0,
    )
    assert "shift" not in run_json and (folder / "filled.mp4").is_file()


def test_a_painting_at_a_smaller_size_is_scaled_to_the_view_and_keeps_the_real_pixels(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "small"
    mask = make_request(folder, sampler={**RCM, "size": [96, 64]})
    run(folder, tiny, hub=hub)
    out, src = np.load(folder / "painted.npy"), np.load(folder / "src.npy")
    assert out.shape == src.shape and np.array_equal(out[~mask], src[~mask])
    run_json = json.loads((folder / "run.json").read_text())
    assert run_json["size"] == [96, 64] and run_json["view"] == list(SIZE)
    assert "encode 5 frames at 96x64" in (folder / "progress.txt").read_text().splitlines()


def test_rcm_without_its_converted_weights_says_to_fetch_them(tiny: Path, hub: Path, tmp_path: Path) -> None:
    bare = tmp_path / "bare-wan"
    shutil.copytree(tiny, bare, ignore=shutil.ignore_patterns("transformer_rcm"))
    folder = tmp_path / "request"
    make_request(folder, sampler=RCM)
    assert run(folder, bare, hub=hub, check=False).returncode != 0
    assert "--fetch" in (folder / "error.txt").read_text() and not (folder / "filled.mp4").exists()


def test_the_benchmark_paints_each_setting_into_its_own_folder(tiny: Path, hub: Path, tmp_path: Path) -> None:
    request, out = tmp_path / "request", tmp_path / "results"
    mask = make_request(request, sampler=RCM)
    run("--bench", request, out, "--settings", "rcm2,rcm4-640", "--model", tiny, hub=hub)
    for name, steps, size in (("rcm2", 2, list(SIZE)), ("rcm4-640", 4, [640, 368])):
        run_json = json.loads((out / name / "run.json").read_text())
        assert (run_json["sampler"], run_json["steps"], run_json["size"]) == ("rcm", steps, size), name
        painted = np.load(out / name / "painted.npy")
        assert np.array_equal(painted[~mask], np.load(request / "src.npy")[~mask]), name
        clip = read_clip(out / name / "painted.mp4")  # unbadged: the frames themselves, up to the codec
        assert clip.shape == painted.shape and np.abs(clip.astype(int) - painted.astype(int))[:, :14, :80].max() < 40
    assert not (request / "painted.npy").exists()  # the request folder is only read
    refused = run("--bench", request, out, "--settings", "nope", "--model", tiny, hub=hub, check=False)
    assert refused.returncode != 0 and "rcm4" in refused.stderr + refused.stdout


# Run in the painter's environment: paint.py's own main with, as the test's plan asks, a pretend card (its free, total
# and allocated bytes; the budget it is held to is recorded), the pipeline out of card memory once before any step
# (``first``) or after the first (``later``), the decode out of card memory once, and model offload recorded instead of
# done (it needs a card). Each decode records whether it was in tiles and where the network's weights were.
PRETEND = """
import json
import sys

import torch
from diffusers import WanVACEPipeline

sys.path.insert(0, sys.argv[1])
import paint

plan, seen, pipes = json.loads(sys.argv[2]), {"tries": 0, "offloads": 0, "holds": [], "decodes": []}, []
real_call, real_load, real_decode = WanVACEPipeline.__call__, paint.load_painter, paint.decode
short = torch.OutOfMemoryError("CUDA out of memory (made up by a test)")


class PretendCard:
    def free(self):
        return plan["card"]["free"]

    def total(self):
        return plan["card"]["total"]

    def allocated(self):
        return plan["card"]["allocated"]

    def hold(self, budget):
        seen["holds"].append(budget)

    def clear(self):
        pass


def load(*args):
    pipes.append(real_load(*args))
    return pipes[-1]


def call(self, *args, **kwargs):
    seen["tries"] += 1
    if seen["tries"] == 1 and plan.get("short") == "first":
        raise short
    if seen["tries"] == 1 and plan.get("short") == "later":
        told = kwargs["callback_on_step_end"]

        def then_short(pipe, step, timestep, values):
            told(pipe, step, timestep, values)
            raise short

        kwargs["callback_on_step_end"] = then_short
    return real_call(self, *args, **kwargs)


def decode(processor, vae, latents, skip):
    network = str(next(pipes[0][0].transformer.parameters()).device)
    seen["decodes"].append({"tiles": vae.use_tiling, "network": network})
    if plan.get("decode_short") and len(seen["decodes"]) == 1:
        raise short
    return real_decode(processor, vae, latents, skip)


def offload(pipe):
    seen["offloads"] += 1


WanVACEPipeline.__call__ = call
paint.load_painter, paint.decode, paint.offload = load, decode, offload
if plan.get("card"):
    paint.card = PretendCard
try:
    paint.main(sys.argv[3:])
finally:
    print(json.dumps(seen))
"""
GB = 10**9
ROOMY = {"free": 2 * GB, "total": 3 * GB, "allocated": 0}  # a budget of 1.5 GB holds the tiny painting and its decode
SMALL = {"free": int(0.9 * GB), "total": 3 * GB, "allocated": 0}  # 0.4 GB: under the VAE's 0.43 GB at 192 x 112


def pretend(plan: dict[str, Any], *args: object, hub: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    assert PYTHON is not None
    environment = {**os.environ, "HF_HOME": str(hub), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    command = [str(PYTHON), "-c", PRETEND, str(PAINT.parent), json.dumps(plan), *map(str, args)]
    done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=RUN_S)
    return done, json.loads(done.stdout.strip().splitlines()[-1])


def test_the_card_is_held_below_its_free_memory_and_the_network_is_let_go_before_the_decode(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "roomy"
    make_request(folder, sampler=RCM)
    done, seen = pretend({"card": ROOMY}, folder, tiny, hub=hub)
    assert done.returncode == 0, done.stdout + done.stderr
    assert seen["holds"] == [ROOMY["free"] - 0.5 * GB]  # CARD_MARGIN_GB under the free memory, before anything loads
    assert seen["decodes"] == [{"tiles": False, "network": "meta"}] and seen["offloads"] == 0
    run_json = json.loads((folder / "run.json").read_text())
    assert (run_json["card_budget_gb"], run_json["offload"], run_json["decode"], run_json["retries"]) == (
        1.5,
        False,
        "whole",
        [],
    )
    assert run_json["need_gb"]["coding"] == pytest.approx(19_880 * SIZE[0] * SIZE[1] / GB, abs=0.01)


def test_a_card_too_small_for_both_offloads_and_decodes_in_tiles_from_the_start(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "small"
    mask = make_request(folder, sampler=RCM)
    done, seen = pretend({"card": SMALL}, folder, tiny, hub=hub)
    assert done.returncode == 0, done.stdout + done.stderr
    assert seen["offloads"] == 1 and seen["decodes"] == [{"tiles": True, "network": "meta"}]
    run_json = json.loads((folder / "run.json").read_text())
    assert run_json["offload"] is True and "over the card's budget" in run_json["offload_reason"]
    assert run_json["decode"] == "tiles" and run_json["retries"] == []
    assert np.array_equal(np.load(folder / "painted.npy")[~mask], np.load(folder / "src.npy")[~mask])


def test_tiles_are_chosen_when_what_is_left_after_the_network_cannot_hold_the_decode(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "crowded"
    make_request(folder, sampler=RCM)
    done, seen = pretend({"card": {**ROOMY, "allocated": int(1.2 * GB)}}, folder, tiny, hub=hub)  # 0.3 GB left
    assert done.returncode == 0, done.stdout + done.stderr
    assert seen["offloads"] == 0 and seen["decodes"] == [{"tiles": True, "network": "meta"}]
    run_json = json.loads((folder / "run.json").read_text())
    assert run_json["decode"] == "tiles" and "left" in run_json["decode_reason"]


@pytest.mark.parametrize(("when", "where"), [("first", "before the first step"), ("later", "after step 1")])
def test_out_of_card_memory_in_the_painting_starts_again_offloaded_and_paints_the_same(
    when: str, where: str, tiny: Path, hub: Path, tmp_path: Path
) -> None:
    short, plain = tmp_path / "short", tmp_path / "plain"
    mask = make_request(short, sampler=RCM)
    make_request(plain, sampler=RCM)
    done, seen = pretend({"card": ROOMY, "short": when}, short, tiny, hub=hub)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (seen["tries"], seen["offloads"]) == (2, 1)  # two tries of the pipeline, one offload between them
    run_json = json.loads((short / "run.json").read_text())
    assert run_json["offload"] is True and run_json["offload_reason"] == f"out of card memory {where}"
    assert run_json["retries"] == [{"phase": "paint", "where": where, "then": "model offload, from the start"}]
    lines = (short / "progress.txt").read_text().splitlines()
    again = lines.index(f"out of card memory {where}: from the start again, with model offload")
    assert lines[again + 1].startswith("encode") and lines[-1] == "done"
    assert lines[again + 2 :].count("step 1/2") == 1 and "step_s" in run_json
    # The second try paints from the start: the same sampler, the same noise, the same pixels as one never stopped.
    run(plain, tiny, hub=hub)
    assert np.array_equal(np.load(short / "painted.npy"), np.load(plain / "painted.npy"))
    assert np.array_equal(np.load(short / "painted.npy")[~mask], np.load(short / "src.npy")[~mask])


def test_out_of_card_memory_in_the_decode_decodes_again_in_tiles(tiny: Path, hub: Path, tmp_path: Path) -> None:
    folder = tmp_path / "decode"
    make_request(folder, sampler=RCM)
    done, seen = pretend({"card": ROOMY, "decode_short": True}, folder, tiny, hub=hub)
    assert done.returncode == 0, done.stdout + done.stderr
    assert seen["decodes"] == [{"tiles": False, "network": "meta"}, {"tiles": True, "network": "meta"}]
    run_json = json.loads((folder / "run.json").read_text())
    assert run_json["decode"] == "tiles" and run_json["retries"] == [
        {"phase": "decode", "where": "whole frames", "then": "tiles"}
    ]
    assert "out of card memory in the decode: in tiles" in (folder / "progress.txt").read_text().splitlines()


def test_out_of_card_memory_when_offloaded_already_fails(tiny: Path, hub: Path, tmp_path: Path) -> None:
    folder = tmp_path / "late"
    make_request(folder, sampler=RCM)
    done, seen = pretend({"card": SMALL, "short": "later"}, folder, tiny, hub=hub)
    assert done.returncode != 0 and (seen["tries"], seen["offloads"]) == (1, 1)
    assert "OutOfMemoryError" in (folder / "error.txt").read_text() and not (folder / "run.json").exists()


def test_the_lift_takes_what_a_painting_leaves(painted: tuple[Path, np.ndarray]) -> None:
    """``painted.npy`` is the lift's input: its shape and type are what ``lift.painted_points`` indexes with the mask."""
    from ingest.imagined import lift

    folder, _ = painted
    hits = np.full((FRAMES, SIZE[1], SIZE[0], 3), np.nan, np.float32)
    hits[:, 40:70, 60:100] = np.random.default_rng(0).uniform(0, 4, (FRAMES, 30, 40, 3))
    np.save(folder / "hits.npy", hits)
    points, colours = lift.painted_points(folder)
    assert len(points) == len(colours) == FRAMES * 30 * 40 and colours.dtype == np.uint8


# Run in the painter's environment: what ``compose`` makes of a request, written beside it.
COMPOSE = """
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
import paint

request = Path(sys.argv[2])
for name, settings in json.loads(sys.argv[3]).items():
    real, holes, shown = paint.compose(request, settings)
    np.savez(request / f"{name}.npz", real=real, holes=holes, shown=shown)
print(json.dumps([paint.GONE, paint.DOUBTFUL, paint.KEPT]))
"""


def repaired(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``make_request``'s folder with the layers of a repair: every fourth real column doubtful, the last eight gone, a fill of one
    colour and two references of other shapes than the clip. Returns the mask, the levels and the fill."""
    mask = make_request(folder, sampler=RCM)
    level = np.where(mask, trust.GONE, trust.KEPT).astype(np.uint8)
    level[..., ::4] = np.where(mask[..., ::4], trust.GONE, trust.DOUBTFUL)
    level[..., -8:] = trust.GONE
    fill = np.full((*mask.shape, 3), (10, 200, 30), np.uint8)
    np.save(folder / "trust.npy", level)
    np.save(folder / "fill.npy", fill)
    for k, size in enumerate(((60, 120), (160, 90))):  # a portrait phone's and a landscape one's
        Image.new("RGB", size, (200, 40 * k, 0)).save(folder / f"reference_{k}.jpg")
    return mask, level, fill


def test_the_model_is_shown_what_the_repair_asks_for_under_the_mask(tmp_path: Path) -> None:
    folder = tmp_path / "request"
    mask, level, fill = repaired(folder)
    src = np.load(folder / "src.npy")
    plans = {
        "today": {},
        "backdrop": {"holes": "fill"},
        "hole": {"keep": "trusted"},
        "hint": {"keep": "trusted", "doubtful": "hint", "holes": "fill"},
    }
    done = subprocess.run(
        [str(PYTHON), "-c", COMPOSE, str(PAINT.parent), str(folder), json.dumps(plans)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [trust.GONE, trust.DOUBTFUL, trust.KEPT]  # the two files' levels are the same
    made = {name: np.load(folder / f"{name}.npz") for name in plans}
    kept = level == trust.KEPT
    for name in plans:
        assert np.array_equal(made[name]["real"], src) and made[name]["shown"].dtype == np.uint8, name
    for name, holes, under in (("today", mask, 128), ("backdrop", mask, fill), ("hole", ~kept, 128)):
        assert np.array_equal(made[name]["holes"], holes), name
        assert np.array_equal(made[name]["shown"], np.where(holes[..., None], under, src)), name
    hint = made["hint"]
    assert np.array_equal(hint["holes"], ~kept)  # the doubtful pixels are painted again, but the model sees them
    assert np.array_equal(hint["shown"], np.where((level == trust.GONE)[..., None], fill, src))


def test_a_repaired_painting_keeps_the_trusted_pixels_and_says_what_it_was_shown(
    tiny: Path, hub: Path, tmp_path: Path
) -> None:
    folder, out = tmp_path / "request", tmp_path / "results"
    mask, level, _ = repaired(folder)
    settings = {"all": {"references": 2, "keep": "trusted", "doubtful": "hint", "holes": "fill"}, "rcm2": {"steps": 1}}
    (folder / "bench.json").write_text(json.dumps(settings))
    run("--bench", folder, out, "--settings", "all,rcm2", "--model", tiny, hub=hub)
    painted, src = np.load(out / "all" / "painted.npy"), np.load(folder / "src.npy")
    kept = level == trust.KEPT
    assert np.array_equal(painted[kept], src[kept])
    assert (painted[~mask & ~kept] != src[~mask & ~kept]).any()  # a doubtful real pixel is the model's now
    told = json.loads((out / "all" / "run.json").read_text())
    assert (told["references"], told["keep"], told["doubtful"], told["holes"]) == (2, "trusted", "hint", "fill")
    assert told["painted_share"] == pytest.approx((~kept).mean(), abs=5e-4)  # the badge counts what was painted again
    plain = json.loads((out / "rcm2" / "run.json").read_text())
    assert (plain["steps"], plain["references"]) == (
        1,
        0,
    )  # the request's own setting goes before the painter's of that name
    # Two references are two latent frames more for the network: 2 to 4 for a clip of 5 frames.
    assert told["need_gb"]["pass"] >= plain["need_gb"]["pass"]
