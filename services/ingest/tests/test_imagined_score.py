"""The painting benchmark's scorer against the fill without a model (``eval/imagined/score.py``), on a fictional request whose
errors are known. ``test_eval_imagined.py`` has the rest of it. LPIPS is not run here: a stand-in takes its place."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from PIL import Image

sys.path.insert(0, str(PROJECT_ROOT / "eval/imagined"))

import score  # noqa: E402

FRAMES, H, W = 5, 32, 48
OFF = {"fill": 20, "worse": 30, "better": 10}  # grey levels each is off by where no frame saw


@pytest.fixture
def walk(tmp_path: Path) -> Path:
    """A request whose left half no frame saw, with a fill; the truth of every other frame; two paintings."""
    blocks = np.random.default_rng(0).integers(40, 180, (FRAMES, H // 8, W // 8, 3)).astype(np.uint8)
    truth = blocks.repeat(8, 1).repeat(8, 2)
    mask = np.zeros((FRAMES, H, W), bool)
    mask[:, :, : W // 2] = True
    folder = tmp_path / "walk"
    (folder / "truth").mkdir(parents=True)
    np.save(folder / "mask.npy", mask)
    np.save(folder / "src.npy", np.where(mask[..., None], score.GREY, truth).astype(np.uint8))
    np.save(folder / "fill.npy", truth + np.uint8(OFF["fill"]))
    for k in range(0, FRAMES, 2):
        Image.fromarray(truth[k]).save(folder / "truth" / f"{k:04d}.png")
        Image.fromarray(np.full((H, W), 255, np.uint8)).save(folder / "truth" / f"{k:04d}.valid.png")
    for name in ("worse", "better"):
        results = folder / "results" / name
        results.mkdir(parents=True)
        np.save(results / "painted.npy", np.where(mask[..., None], truth + OFF[name], truth).astype(np.uint8))
        (results / "run.json").write_text(json.dumps({"painted_share": 0.6, "references": 2}))
    return folder


def db(off: float) -> float:
    return 20 * np.log10(255 / off)


def test_a_painting_is_held_against_the_fill_without_a_model(walk: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(score, "perceptual", lambda: None)
    report = score.score(walk, walk / "results", walk / "results")
    assert report["fill"]["psnr"] == pytest.approx(db(20), abs=0.01) and report["fill"]["lpips"] is None
    for name in ("worse", "better"):
        entry = report["settings"][name]
        assert entry["psnr"] == pytest.approx(db(OFF[name]), abs=0.01) and entry["references"] == 2
        assert entry["whole"]["psnr"] == pytest.approx(db(OFF[name] / np.sqrt(2)), abs=0.01)  # half of it is exact
        assert entry["whole"]["pixels"] == 2 * entry["pixels"] == 3 * H * W
        assert entry["beats_fill"] is (name == "better")
    assert (
        Image.open(walk / "results" / "sheet_better.jpg").size[0] == 4 * score.SHEET_WIDTH
    )  # truth, real, fill, painting


def test_where_there_is_lpips_a_painting_must_beat_the_fill_on_that_too(
    walk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blind(picture: np.ndarray, truth: np.ndarray) -> np.ndarray:
        """Says the painting ``better`` looks worse than any other."""
        gap = np.abs(picture.astype(int) - truth).max(-1)
        return np.where(gap == OFF["better"], 0.9, gap / 100)

    monkeypatch.setattr(score, "perceptual", lambda: blind)
    report = score.score(walk, walk / "results", walk / "out")
    assert report["fill"]["lpips"] == pytest.approx(0.2) and report["settings"]["better"]["lpips"] == pytest.approx(0.9)
    assert report["settings"]["better"]["beats_fill"] is False


def test_a_painting_can_be_scored_again_from_the_frames_kept_of_it(walk: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(score, "perceptual", lambda: None)
    score.main([str(walk), str(walk / "results"), "--frames"])
    kept = walk / "results" / "better"
    assert [p.name for p in sorted((kept / score.FRAMES).iterdir())] == ["0000.jpg", "0002.jpg", "0004.jpg"]
    (kept / "painted.npy").unlink()
    again = score.score(walk, walk / "results", walk / "again")["settings"]["better"]
    assert again["psnr"] == pytest.approx(db(10), abs=0.3)
