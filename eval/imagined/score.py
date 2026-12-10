"""How close each painting of an imagine request is to what the simulator truly shows there (``truth.py``): the
painting benchmark's score (docs/imagined-server.md, "The benchmark"). numpy and Pillow only, so that it runs in the
painter's own environment on the owner's PC.

    python score.py REQUEST [RESULTS] [--out OUT]

REQUEST is an imagine request with its ``truth/`` (``truth.py``: ``NNNN.png``, ``NNNN.valid.png``); RESULTS a folder
of ``paint.py --bench``, one folder a setting (``painted.npy``, ``run.json``, or ``error.txt``). Without RESULTS the
real-only render alone is scored. Over the frames that have a truth, and only where the truth is the place (its
``valid`` mask; the walk's people are not):

- ``painted_share``: the share of those pixels that no frame saw, which a model paints (the request's ``mask.npy``);
- ``render``: PSNR (dB, over all the pixels and channels at once) and SSIM (``ssim_map``, averaged over the pixels) of
  the real pixels (the request's ``src.npy`` where the mask is false) against the truth: the real-only render's own
  error, which no painting changes;
- ``grey``: the same for the painted pixels left grey (128), as the request hands them over: what a painting must beat;
- ``settings``: for each setting, the same for its painted pixels, with its run's settings, seconds and card memory.

Writes into OUT (RESULTS, else ``REQUEST/score``) ``score.json`` and a contact sheet for each setting
(``sheet_NAME.jpg``; ``sheet_render.jpg`` without RESULTS): ``SHEET_ROWS`` frames, each a row of truth | real-only render
| painting, the painting marked "Imagined"."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PEAK = 255.0  # 8-bit pictures
PSNR_SAME = 100.0  # dB given for pixels that are all exactly right (the formula's infinity, which JSON cannot hold)
# SSIM as its authors define it (Wang, Bovik, Sheikh and Simoncelli 2004): an 11-tap Gaussian window of sigma 1.5 and
# the constants K1 = 0.01, K2 = 0.03 of the peak; computed on each colour channel and averaged.
SSIM_SIGMA, SSIM_RADIUS = 1.5, 5
C1, C2 = (0.01 * PEAK) ** 2, (0.03 * PEAK) ** 2
GREY = 128  # what the request shows where nothing real is (``ingest.imagined.request``)
SHEET_ROWS, SHEET_WIDTH = 5, 416  # frames on a contact sheet, and a panel's width (px): half of 832
INK, PANEL = (255, 214, 102), (20, 20, 24)  # the painter's badge colours (paint.py)
RUN_KEYS = ("sampler", "steps", "guidance", "size", "prompt_s", "load_s", "paint_s", "step_s", "decode_s", "seconds",
            "peak_gb", "offload", "sdpa", "device")  # fmt: skip


def blur(x: np.ndarray) -> np.ndarray:
    """``x`` (h, w, c) float through SSIM's Gaussian window, edges reflected."""
    taps = np.exp(-0.5 * (np.arange(-SSIM_RADIUS, SSIM_RADIUS + 1) / SSIM_SIGMA) ** 2)
    taps /= taps.sum()
    h, w = x.shape[:2]
    padded = np.pad(x, ((SSIM_RADIUS, SSIM_RADIUS), (SSIM_RADIUS, SSIM_RADIUS), (0, 0)), mode="reflect")
    rows = sum(tap * padded[i : i + h] for i, tap in enumerate(taps))
    return sum(tap * rows[:, i : i + w] for i, tap in enumerate(taps))


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM at each pixel (h, w) of two pictures (h, w, 3) uint8, the mean of its three channels'."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    return (((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))).mean(-1)


class Tally:
    """Squared error and SSIM summed over the pixels of a region, frame after frame."""

    def __init__(self) -> None:
        self.squared, self.ssim, self.pixels = 0.0, 0.0, 0

    def add(self, picture: np.ndarray, truth: np.ndarray, where: np.ndarray) -> None:
        if where.any():
            self.squared += float(((picture[where].astype(np.float64) - truth[where]) ** 2).sum())
            self.ssim += float(ssim_map(picture, truth)[where].sum())
            self.pixels += int(where.sum())

    def result(self) -> dict[str, Any]:
        if not self.pixels:
            return {"psnr": None, "ssim": None, "pixels": 0}
        mse = self.squared / (self.pixels * 3)
        psnr = PSNR_SAME if mse == 0 else min(PSNR_SAME, 10 * math.log10(PEAK**2 / mse))
        return {"psnr": round(psnr, 2), "ssim": round(self.ssim / self.pixels, 4), "pixels": self.pixels}


def frames_with_truth(request: Path) -> list[int]:
    """The numbers of the frames ``truth.py`` rendered."""
    return sorted(int(path.stem) for path in (request / "truth").glob("[0-9][0-9][0-9][0-9].png"))


def truth_of(request: Path, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame ``k``'s truth (h, w, 3) and where it is the place (h, w)."""
    path = request / "truth" / f"{k:04d}.png"
    return np.asarray(Image.open(path).convert("RGB")), np.asarray(Image.open(path.with_suffix(".valid.png"))) > 0


def label(picture: np.ndarray, text: str) -> np.ndarray:
    """``picture`` with ``text`` on a dark panel in its top left corner."""
    image = Image.fromarray(np.ascontiguousarray(picture))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, image.height // 18))
    box = draw.textbbox((6, 4), text, font=font)
    draw.rectangle((0, 0, box[2] + 6, box[3] + 4), fill=PANEL)
    draw.text((6, 4), text, font=font, fill=INK)
    return np.asarray(image)


def sheet(rows: Sequence[Sequence[tuple[np.ndarray, str]]], out: Path) -> None:
    """A JPEG of ``rows`` of labelled panels, each scaled to ``SHEET_WIDTH``."""

    def panel(picture: np.ndarray, text: str) -> np.ndarray:
        h, w = picture.shape[:2]
        small = Image.fromarray(picture).resize((SHEET_WIDTH, round(h * SHEET_WIDTH / w)), Image.Resampling.LANCZOS)
        return label(np.asarray(small), text)

    Image.fromarray(np.concatenate([np.concatenate([panel(*p) for p in row], 1) for row in rows], 0)).save(
        out, quality=88
    )


def score(request: Path, results: Path | None, out: Path) -> dict[str, Any]:
    """The score of ``request``'s paintings in ``results`` (see the docstring); the sheets are written into ``out``."""
    src, mask = np.load(request / "src.npy", mmap_mode="r"), np.load(request / "mask.npy", mmap_mode="r")
    folders = sorted(p for p in results.iterdir() if p.is_dir()) if results else []
    failed = [p for p in folders if (p / "error.txt").is_file()]
    done = [p for p in folders if (p / "painted.npy").is_file() and p not in failed]
    paintings = {p.name: np.load(p / "painted.npy", mmap_mode="r") for p in done}
    runs = {p.name: json.loads((p / "run.json").read_text(encoding="utf-8")) for p in done}
    frames = frames_with_truth(request)
    if not frames:
        raise SystemExit(f"no truth in {request / 'truth'}: run truth.py first")
    rows = [frames[round(i * (len(frames) - 1) / max(1, SHEET_ROWS - 1))] for i in range(min(SHEET_ROWS, len(frames)))]
    render, grey, painted = Tally(), Tally(), {name: Tally() for name in paintings}
    kept, place, unseen = {}, 0, 0
    for k in frames:
        truth, valid = truth_of(request, k)
        real, holes = np.asarray(src[k]), np.asarray(mask[k])
        render.add(real, truth, ~holes & valid)
        grey.add(np.where(holes[..., None], GREY, real).astype(np.uint8), truth, holes & valid)
        for name, picture in paintings.items():
            painted[name].add(np.asarray(picture[k]), truth, holes & valid)
        place, unseen = place + int(valid.sum()), unseen + int((holes & valid).sum())
        if k in rows:
            kept[k] = truth
    out.mkdir(parents=True, exist_ok=True)
    share = unseen / place
    for name in [*paintings] or ["render"]:
        panels = []
        for k in rows:
            row = [(kept[k], f"truth {k}"), (np.asarray(src[k]), "real only")]
            if name in paintings:
                row.append((np.asarray(paintings[name][k]), f"Imagined {share:.0%}: {name}"))
            panels.append(row)
        sheet(panels, out / f"sheet_{name}.jpg")
    report: dict[str, Any] = {
        "request": request.name, "frames": len(frames), "painted_share": round(share, 4),
        "render": render.result(), "grey": grey.result(), "settings": {},
    }  # fmt: skip
    for name, run in runs.items():
        report["settings"][name] = {**painted[name].result(), **{key: run.get(key) for key in RUN_KEYS}}
    for p in failed:
        lines = (p / "error.txt").read_text(encoding="utf-8").strip().splitlines()
        report["settings"][p.name] = {"error": lines[-1] if lines else "failed"}
    (out / "score.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("request", type=Path)
    parser.add_argument("results", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, help="where score.json and the sheets go (RESULTS, else REQUEST/score)")
    args = parser.parse_args(argv)
    out = args.out or args.results or args.request / "score"
    print(json.dumps(score(args.request, args.results, out), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
