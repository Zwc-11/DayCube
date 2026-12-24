"""How close each painting of an imagine request is to what the simulator truly shows there (``truth.py``): the
painting benchmark's score (docs/imagined-server.md, "The benchmark"). numpy and Pillow only, so that it runs in the
painter's own environment on the owner's PC; LPIPS too where the ``lpips`` package is installed.

    python score.py REQUEST [RESULTS] [--out OUT] [--frames]

REQUEST is an imagine request with its ``truth/`` (``truth.py``: ``NNNN.png``, ``NNNN.valid.png``); RESULTS a folder
of ``paint.py --bench``, one folder a setting (``run.json`` and ``painted.npy``, or the ``frames/NNNN.jpg`` that
``--frames`` left of it, or ``error.txt``). Without RESULTS the real-only render alone is scored. Over the frames that
have a truth, and only where the truth is the place (its ``valid`` mask; the walk's people are not):

- ``painted_share``: the share of those pixels that no frame saw (the request's ``mask.npy``);
- ``render``: PSNR (dB, over all the pixels and channels at once), SSIM (``ssim_map``, averaged over the pixels) and,
  where it is installed, LPIPS (AlexNet's map, averaged over the pixels; lower is better) of the real pixels (the request's
  ``src.npy`` where the mask is false) against the truth: the real-only render's own error;
- ``grey`` and ``fill``: the same over the pixels no frame saw, left grey (128), and filled without a model (the request's
  ``fill.npy``, where it has one: the pixels it was asked to keep, the video's sky colour and the nearest ground colour).
  ``fill`` is what a painting must beat: it costs nothing;
- ``settings``: for each setting, the same for its painting, with its run's settings, seconds and card memory, and
  ``beats_fill``: whether it is better on PSNR and, where there is LPIPS, on that too.

Each has ``whole``, the same over the whole place, seen or not: a setting that paints real pixels again (``keep``) is judged
there. Writes into OUT (RESULTS, else ``REQUEST/score``) ``score.json`` and a contact sheet for each setting
(``sheet_NAME.jpg``; ``sheet_render.jpg`` without RESULTS): ``SHEET_ROWS`` frames, each a row of truth | real-only render
| fill, where there is one | painting, the painting marked "Imagined"."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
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
FRAMES, FRAME_QUALITY = "frames", 95  # what ``--frames`` keeps of a painting (97 MB a clip): its scored frames as JPEG
SHEET_ROWS, SHEET_WIDTH = 5, 416  # frames on a contact sheet, and a panel's width (px): half of 832
INK, PANEL = (255, 214, 102), (20, 20, 24)  # the painter's badge colours (paint.py)
RUN_KEYS = ("sampler", "steps", "guidance", "size", "references", "keep", "doubtful", "holes", "prompt", "prompt_s", "load_s", "paint_s", "step_s", "decode_s", "seconds",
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


def perceptual() -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
    """LPIPS (Zhang et al. 2018; AlexNet) at each pixel (h, w) of two pictures (h, w, 3) uint8, or None where the ``lpips``
    package is not installed."""
    try:
        import lpips
        import torch
    except ImportError:
        return None
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()

    def measure(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        x, y = (torch.from_numpy(p.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1 for p in (a, b))
        with torch.no_grad():
            return net(x, y)[0, 0].numpy()

    return measure


class Tally:
    """A contender's error summed over the frames: over the pixels of a region (``unseen``) and of the whole place."""

    def __init__(self, lpips_map: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> None:
        self.lpips_map = lpips_map
        self.sums = {"region": np.zeros(4), "whole": np.zeros(4)}  # squared error, SSIM, LPIPS, pixels

    def add(self, picture: np.ndarray, truth: np.ndarray, region: np.ndarray, whole: np.ndarray) -> None:
        maps = [
            ((picture.astype(np.float64) - truth) ** 2).sum(-1),
            ssim_map(picture, truth),
            self.lpips_map(picture, truth) if self.lpips_map else np.zeros(region.shape),
        ]
        for name, where in (("region", region), ("whole", whole)):
            self.sums[name] += [*(float(m[where].sum()) for m in maps), int(where.sum())]

    def of(self, name: str) -> dict[str, Any]:
        squared, ssim, lpips, pixels = (float(x) for x in self.sums[name])
        if not pixels:
            return {"psnr": None, "ssim": None, "lpips": None, "pixels": 0}
        mse = squared / (pixels * 3)
        psnr = PSNR_SAME if mse == 0 else min(PSNR_SAME, 10 * math.log10(PEAK**2 / mse))
        return {"psnr": round(psnr, 2), "ssim": round(ssim / pixels, 4),
                "lpips": round(lpips / pixels, 4) if self.lpips_map else None, "pixels": int(pixels)}  # fmt: skip

    def result(self) -> dict[str, Any]:
        return {**self.of("region"), "whole": self.of("whole")}


def beats(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether ``one`` is closer to the truth than ``other``: more PSNR and, where both have it, less LPIPS."""
    return one["psnr"] > other["psnr"] and (one["lpips"] is None or one["lpips"] < other["lpips"])


def frames_with_truth(request: Path) -> list[int]:
    """The numbers of the frames ``truth.py`` rendered."""
    return sorted(int(path.stem) for path in (request / "truth").glob("[0-9][0-9][0-9][0-9].png"))


def truth_of(request: Path, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame ``k``'s truth (h, w, 3) and where it is the place (h, w)."""
    path = request / "truth" / f"{k:04d}.png"
    return np.asarray(Image.open(path).convert("RGB")), np.asarray(Image.open(path.with_suffix(".valid.png"))) > 0


def painting(folder: Path) -> Callable[[int], np.ndarray]:
    """What gives frame ``k`` (h, w, 3) of the painting in ``folder``: ``painted.npy``, else the frames ``keep_frames`` left."""
    if (folder / "painted.npy").is_file():
        clip = np.load(folder / "painted.npy", mmap_mode="r")
        return lambda k: np.asarray(clip[k])
    return lambda k: np.asarray(Image.open(folder / FRAMES / f"{k:04d}.jpg").convert("RGB"))


def keep_frames(folder: Path, frames: Sequence[int]) -> None:
    """The painting's ``frames`` as JPEG beside it, enough to score it again elsewhere."""
    (folder / FRAMES).mkdir(exist_ok=True)
    frame = painting(folder)
    for k in frames:
        Image.fromarray(frame(k)).save(folder / FRAMES / f"{k:04d}.jpg", quality=FRAME_QUALITY, subsampling=0)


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
    filled = np.load(request / "fill.npy", mmap_mode="r") if (request / "fill.npy").is_file() else None
    folders = sorted(p for p in results.iterdir() if p.is_dir()) if results else []
    failed = [p for p in folders if (p / "error.txt").is_file()]
    done = [p for p in folders if (p / "run.json").is_file() and p not in failed]
    paintings = {p.name: painting(p) for p in done}
    runs = {p.name: json.loads((p / "run.json").read_text(encoding="utf-8")) for p in done}
    frames = frames_with_truth(request)
    if not frames:
        raise SystemExit(f"no truth in {request / 'truth'}: run truth.py first")
    count = min(SHEET_ROWS, len(frames))
    rows = {frames[round(i * (len(frames) - 1) / max(1, count - 1))] for i in range(count)}
    lpips_map = perceptual()
    without = {name: Tally(lpips_map) for name in ("render", "grey", *(["fill"] if filled is not None else []))}
    painted = {name: Tally(lpips_map) for name in paintings}
    panels: dict[str, list[list[tuple[np.ndarray, str]]]] = {name: [] for name in [*paintings] or ["render"]}
    place = unseen = 0
    for k in frames:
        truth, valid = truth_of(request, k)
        real, holes = np.asarray(src[k]), np.asarray(mask[k])
        place, unseen = place + int(valid.sum()), unseen + int((holes & valid).sum())
        shown = {"grey": np.where(holes[..., None], GREY, real).astype(np.uint8)}
        if filled is not None:
            shown["fill"] = np.asarray(filled[k])  # the pixels it was made from are in it
        clips = {name: frame(k) for name, frame in paintings.items()}
        without["render"].add(real, truth, ~holes & valid, ~holes & valid)
        for tallies, pictures in ((without, shown), (painted, clips)):
            for name, picture in pictures.items():
                tallies[name].add(picture, truth, holes & valid, valid)
        if k in rows:
            before = [(truth, f"truth {k}"), (real, "real only")]
            before += [(shown["fill"], "fill, no model")] if filled is not None else []
            for name, sheet_rows in panels.items():
                sheet_rows.append([*before, *([(clips[name], name)] if name in clips else [])])
    out.mkdir(parents=True, exist_ok=True)
    share = unseen / place
    for name, sheet_rows in panels.items():
        if name in paintings:
            marked = f"Imagined {runs[name].get('painted_share', share):.0%}: {name}"
            sheet_rows = [[*row[:-1], (row[-1][0], marked)] for row in sheet_rows]
        sheet(sheet_rows, out / f"sheet_{name}.jpg")
    report: dict[str, Any] = {
        "request": request.name, "frames": len(frames), "painted_share": round(share, 4),
        **{name: tally.result() for name, tally in without.items()}, "settings": {},
    }  # fmt: skip
    for name, run in runs.items():
        entry = {**painted[name].result(), **{key: run.get(key) for key in RUN_KEYS}}
        report["settings"][name] = entry | ({"beats_fill": beats(entry, report["fill"])} if filled is not None else {})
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
    parser.add_argument("--frames", action="store_true", help="keep each painting's scored frames as JPEG beside it")
    args = parser.parse_args(argv)
    out = args.out or args.results or args.request / "score"
    report = score(args.request, args.results, out)
    if args.frames and args.results:
        for name in (name for name, entry in report["settings"].items() if "error" not in entry):
            keep_frames(args.results / name, frames_with_truth(args.request))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
