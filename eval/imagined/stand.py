"""How much of a view is real, and how right, against how far the camera stands from the phone: the sweep of the painter's stand
(docs/imagined-server.md, "Repair").

    uv run python eval/imagined/stand.py SIM MOMENT OUT [--empty]

SIM is ``eval/videoscan/town.py``'s output, MOMENT the scan of its walk. For every stand ``BACKS`` x ``RISES`` (units behind the
phone and over it, ``request.Repair.back`` and ``rise``) ``VIEWS`` views of the clip are drawn from the scan at half the painter's
size and rendered in the simulator from the same cameras (``truth.py``; into ``OUT/truth``, where a picture that exists is not
rendered again: the whole sweep takes about 12 minutes on two processor cores). Writes ``OUT/stand.json`` and prints it: for each
stand the share of the picture some frame saw (``real``; ``first``: of the clip's first view, the emptiest), the PSNR of those
pixels against the truth, and both again for the pixels ``ingest.imagined.trust`` keeps (``kept``, ``kept_psnr``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from ingest.imagined import request, trust
from ingest.splat.anyview import Scan
from ingest.vault import read_json
from score import truth_of
from truth import align, blender, carry

BACKS, RISES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5), (0.1, 0.25, 0.5, 0.75)
VIEWS = 5  # of the clip, evenly from its first to its last
SCALE = 0.5  # of the painter's size: a quarter of the pixels to trace
SIZE = (round(request.SIZE[0] * SCALE), round(request.SIZE[1] * SCALE))


def stands(moment: Path) -> tuple[list[tuple[float, float]], request.Clip]:
    """The stand (back, rise) of every view of the sweep, and the views, at ``SIZE``."""
    cameras = read_json(moment / "splat" / "cameras.json")
    unit_m = request.stand_unit(read_json(moment / "scene.json")["mesh"]["bounds"])
    vfov = math.radians(min(request.FOV_MAX_DEG, cameras["fov_long_deg"]))
    picks = np.linspace(0, request.FRAMES - 1, VIEWS).round().astype(int)
    where, clips = [], []
    for back in BACKS:
        for rise in RISES:
            clips.append(request.clip(cameras, unit_m, vfov, request.Repair(back=back, rise=rise)))
            where += [(back, rise)] * VIEWS
    at, c2w = (np.concatenate([getattr(c, name)[picks] for c in clips]) for name in ("at", "c2w"))
    lens = clips[0].lens * SCALE
    return where, request.Clip(at, c2w, np.full(len(at), lens), lens, ())


def psnr(error: float, pixels: int) -> float | None:
    return round(10 * math.log10(255**2 / (error / pixels / 3)), 2) if pixels else None


def sweep(moment: Path, out: Path, where: list[tuple[float, float]], views: request.Clip) -> list[dict[str, Any]]:
    """The row of each stand, from the scan and the truth in ``out``."""
    scan, movers = Scan.load(moment), trust.mover_masks(moment)
    sums: dict[tuple[float, float], np.ndarray] = {}
    first: dict[tuple[float, float], float] = {}
    for k, (stand, c2w) in enumerate(zip(where, views.c2w, strict=True)):
        eye = c2w[:3, 3]
        view = scan.render(eye, c2w[:3, 2], -c2w[:3, 1], 2 * math.atan(SIZE[1] / 2 / views.lens), *SIZE)
        truth, valid = truth_of(out, k)
        error = ((view.picture.astype(float) - truth) ** 2).sum(-1)
        kept = trust.levels(trust.evidence(scan, movers, view, eye)) == trust.KEPT
        regions = (np.ones_like(valid), view.drawn, kept, view.drawn & valid, kept & valid)
        errors = (error[regions[3]].sum(), error[regions[4]].sum())
        sums[stand] = sums.get(stand, 0) + np.array([*(r.sum() for r in regions), *errors], float)
        first.setdefault(stand, float(view.drawn.mean()))
    rows = []
    for (back, rise), totals in sums.items():
        pixels, real, kept, scored, scored_kept, error, error_kept = totals.tolist()
        rows.append({
            "back": back, "rise": rise, "real": round(real / pixels, 3), "first": round(first[back, rise], 3),
            "psnr": psnr(error, scored), "kept": round(kept / pixels, 3), "kept_psnr": psnr(error_kept, scored_kept),
        })  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim", type=Path)
    parser.add_argument("moment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--empty", action="store_true", help="MOMENT is a scan of the empty square (``truth.py``)")
    args = parser.parse_args()
    truth = args.out / "truth"
    truth.mkdir(parents=True, exist_ok=True)
    where, views = stands(args.moment)
    cameras = request.view_cameras(views.c2w, views.focal, views.at, SIZE, views.lens)
    (truth / "cameras.json").write_text(json.dumps(carry(cameras, *align(args.sim, args.moment))))
    blender(truth, empty=args.empty)
    rows = sweep(args.moment, args.out, where, views)
    (args.out / "stand.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
