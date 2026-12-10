"""The painting benchmark's scorer (``eval/imagined/score.py``) on a fictional request whose errors are known: exact
paintings, paintings off by a known amount, pixels where the truth is not the place, a frame with no truth, a setting
that failed. Not covered: ``truth.py`` (Blender and the simulated walk) and the benchmark's runs on a card."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from PIL import Image

sys.path.insert(0, str(PROJECT_ROOT / "eval/imagined"))

import score  # noqa: E402

FRAMES, H, W = 3, 32, 48
OFF = 10  # grey levels a painting is off by
TRUTH_FRAMES = (0, 2)  # frame 1 has no truth and is not scored


@pytest.fixture
def request_folder(tmp_path: Path) -> Path:
    """A request whose real pixels are the truth's, with its left half to paint and one person in each truth."""
    rng = np.random.default_rng(0)
    truth = rng.integers(20, 200, (FRAMES, H, W, 3)).astype(np.uint8)  # far from 0 and 255: nothing is clipped
    mask = np.zeros((FRAMES, H, W), bool)
    mask[:, :, : W // 2] = True
    folder = tmp_path / "walk"
    (folder / "truth").mkdir(parents=True)
    np.save(folder / "src.npy", np.where(mask[..., None], score.GREY, truth).astype(np.uint8))
    np.save(folder / "mask.npy", mask)
    np.save(folder / "truth.npy", truth)  # for the test's own sums
    for k in TRUTH_FRAMES:
        valid = np.full((H, W), 255, np.uint8)
        valid[4:12, 6:10] = 0  # a person, in the part that is painted
        Image.fromarray(truth[k]).save(folder / "truth" / f"{k:04d}.png")
        Image.fromarray(valid).save(folder / "truth" / f"{k:04d}.valid.png")
    return folder


def bench(folder: Path, request: Path) -> Path:
    """Three settings: one painted exactly, one off by ``OFF`` where it paints, with nonsense where the person is, and
    one that failed."""
    truth = np.load(request / "truth.npy")
    mask = np.load(request / "mask.npy")
    off = np.where(mask[..., None], truth + OFF, truth).astype(np.uint8)
    off[:, 4:12, 6:10] = 0  # where the truth is not the place: not scored
    for name, painted in (("same", truth), ("off", off)):
        (folder / name).mkdir(parents=True)
        np.save(folder / name / "painted.npy", painted)
        run = {"sampler": "rcm", "steps": 4, "size": [W, H], "paint_s": 1.5, "peak_gb": 7.1, "offload": False}
        (folder / name / "run.json").write_text(json.dumps(run))
    (folder / "broken").mkdir()
    (folder / "broken" / "error.txt").write_text("Traceback ...\ntorch.OutOfMemoryError: CUDA out of memory\n")
    return folder


def test_ssim_is_one_for_the_same_picture_and_less_for_another() -> None:
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 256, (H, W, 3)).astype(np.uint8)
    assert np.allclose(score.ssim_map(picture, picture), 1.0)
    assert score.ssim_map(picture, np.roll(picture, 3, axis=1)).mean() < 0.2
    flat = np.full((H, W, 3), 7.0)
    assert np.allclose(score.blur(flat), 7.0)  # the window sums to 1, the edges reflected


def test_the_score_of_known_paintings(request_folder: Path, tmp_path: Path) -> None:
    results = bench(tmp_path / "results", request_folder)
    report = score.score(request_folder, results, results)
    mask, truth = np.load(request_folder / "mask.npy"), np.load(request_folder / "truth.npy")
    valid = np.ones((H, W), bool)
    valid[4:12, 6:10] = False
    painted_pixels = len(TRUTH_FRAMES) * int((mask[0] & valid).sum())
    assert report["frames"] == len(TRUTH_FRAMES)
    assert report["painted_share"] == pytest.approx(painted_pixels / (len(TRUTH_FRAMES) * valid.sum()), abs=1e-4)
    assert report["render"]["psnr"] == score.PSNR_SAME and report["render"]["pixels"] == len(TRUTH_FRAMES) * H * W // 2
    grey = np.concatenate([truth[k][mask[k] & valid] for k in TRUTH_FRAMES]).astype(float)
    assert report["grey"]["psnr"] == pytest.approx(10 * math.log10(255**2 / ((grey - 128) ** 2).mean()), abs=0.01)
    same, off = report["settings"]["same"], report["settings"]["off"]
    assert (same["psnr"], same["ssim"], same["pixels"]) == (score.PSNR_SAME, 1.0, painted_pixels)
    assert off["psnr"] == pytest.approx(10 * math.log10(255**2 / OFF**2), abs=0.01)  # the person's nonsense left out
    assert off["ssim"] < 1 and (off["sampler"], off["steps"], off["paint_s"], off["peak_gb"]) == ("rcm", 4, 1.5, 7.1)
    assert report["settings"]["broken"] == {"error": "torch.OutOfMemoryError: CUDA out of memory"}
    assert json.loads((results / "score.json").read_text()) == report
    sheet = Image.open(results / "sheet_off.jpg")
    assert sheet.size == (3 * score.SHEET_WIDTH, len(TRUTH_FRAMES) * round(H * score.SHEET_WIDTH / W))
    assert (results / "sheet_same.jpg").is_file() and not (results / "sheet_broken.jpg").exists()


def test_without_paintings_the_real_only_render_is_scored(request_folder: Path) -> None:
    report = score.score(request_folder, None, request_folder / "score")
    assert report["settings"] == {} and report["render"]["psnr"] == score.PSNR_SAME
    assert Image.open(request_folder / "score" / "sheet_render.jpg").size[0] == 2 * score.SHEET_WIDTH


def test_a_request_without_truth_is_refused(request_folder: Path) -> None:
    for path in (request_folder / "truth").iterdir():
        path.unlink()
    with pytest.raises(SystemExit, match="truth.py"):
        score.score(request_folder, None, request_folder / "score")
