"""``services/painter/paint.py`` end to end, on a pipeline of the real model's classes with random weights (``--tiny``).

It runs in the painter's own environment (torch, diffusers: gigabytes) as a child process, as the job runs it, so
it is skipped where that environment is not installed (``uv sync --project services/painter``, or
``DAYCUBE_PAINTER_PYTHON``). The pictures the random model paints mean nothing; what is tested is the protocol: the
files it leaves, real pixels exactly as recorded, the badge, the steps it tells, the prompt it keeps, and an error it
leaves for a person."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT, environment_python
from ingest.imagined import job

PYTHON = environment_python("painter", windowless=False)
PAINT = PROJECT_ROOT / "services" / "painter" / "paint.py"
pytestmark = pytest.mark.skipif(
    PYTHON is None, reason="needs the painter environment (uv sync --project services/painter)"
)

SIZE, FRAMES, STEPS = (192, 112), 5, 3  # the tiny model's pictures are a multiple of 16 px: its coder's 8 and patch 2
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


def make_request(folder: Path, *, frames: int = FRAMES, prompt: str = "a room, as a photograph") -> np.ndarray:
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
            "size": list(SIZE), "frames": frames, "fps": 16, "steps": STEPS, "guidance": 5.0, "shift": 3.0, "seed": 0,
            "prompt": prompt, "reference": False, "real_share": 0.7,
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
    assert run_json["model"].endswith("tiny-wan") and run_json["device"] == "cpu" and run_json["prompt"]
    assert 0 < run_json["painted_share"] < 1
    for seconds in ("prompt_s", "load_s", "paint_s", "decode_s", "seconds"):
        assert run_json[seconds] >= 0, seconds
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


def test_it_tells_each_step_as_it_ends_and_the_job_reads_them(painted: tuple[Path, np.ndarray]) -> None:
    folder, _ = painted
    lines = (folder / "progress.txt").read_text().splitlines()
    assert [line for line in lines if line.startswith("step ")] == [f"step {k}/{STEPS}" for k in range(1, STEPS + 1)]
    assert lines[0] == "reading the prompt" and lines[-1] == "done"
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


def test_the_lift_takes_what_a_painting_leaves(painted: tuple[Path, np.ndarray]) -> None:
    """``painted.npy`` is the lift's input: its shape and type are what ``lift.painted_points`` indexes with the mask."""
    from ingest.imagined import lift

    folder, _ = painted
    hits = np.full((FRAMES, SIZE[1], SIZE[0], 3), np.nan, np.float32)
    hits[:, 40:70, 60:100] = np.random.default_rng(0).uniform(0, 4, (FRAMES, 30, 40, 3))
    np.save(folder / "hits.npy", hits)
    points, colours = lift.painted_points(folder)
    assert len(points) == len(colours) == FRAMES * 30 * 40 and colours.dtype == np.uint8
