"""How right the real pixels of an imagine request are, by what speaks for them: the sweep that ``ingest.imagined.trust``'s
thresholds come from (docs/imagined-server.md, "Repair").

    uv run python eval/imagined/keep.py MOMENT REQUEST

MOMENT is the scan of the simulated walk, REQUEST an imagine request made from it, with its ``truth/`` (``truth.py``). For
every real pixel of the frames that have a truth, where the truth is the place, it takes the evidence (how many frames saw
the surface, how many of the others agree on its colour, whether a mover is there or near, and, which the product does not
ask, how far it is from a silhouette) and its squared error, and prints as JSON the share of the real pixels kept and their PSNR (dB) for each rule alone, for the settings
on the best curve (no other keeps as many pixels at a higher PSNR), that curve's knee (the farthest from the line
between its ends, both axes on 0 to 1: Satopaa et al. 2011, "Kneedle"), and for the thresholds in the code (``now``).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from ingest.imagined import trust
from ingest.splat.anyview import Scan, View
from ingest.videoscan.join import EDGE, edges
from ingest.videoscan.movers import band, grow
from score import frames_with_truth, truth_of

SEERS, AGREE, COLOUR, RIM = (1, 2, 3, 4), (0.0, 0.25, 0.5, 0.75, 1.0), (12, 24, 48), (0, 2, 4, 8, 16)
MOVER = (None, 0, 3, 6, 12)  # px at ``LIVE_DEPTH_W`` columns a mover is grown by; None: movers are not asked about
LEAST_KEPT = 0.2  # the curve ends here: a view with less than a fifth of its real pixels has nothing left to hold it


class Rule(NamedTuple):
    seers: int = 1
    agree: float = 0.0
    colour: int = COLOUR[0]
    rim: int = 0
    mover: int | None = None


NOW = Rule(agree=trust.MIN_AGREE, colour=trust.NEAR_COLOUR, mover=0)


def rim(view: View, most: int = max(RIM)) -> np.ndarray:
    """How many pixels each drawn pixel of ``view`` is from the nearest one that is not drawn or where the depth jumps (a
    silhouette, ``join.EDGE``), counted as a square's reach; ``most`` at most, 0 for those themselves."""
    bad = ~view.drawn | (edges(np.where(view.drawn, view.depth, 1.0)) > EDGE)
    out = np.zeros(bad.shape, np.uint8)
    for _ in range(most):
        out += ~bad
        bad = grow(bad, 1)
    return out


def grown(masks: list[np.ndarray | None], pixels: int) -> list[np.ndarray | None]:
    """The movers' ``masks`` with every pixel within ``pixels`` (``movers.band``) of one also set."""
    return [m if m is None or not pixels else grow(m, band(m.shape[1], pixels)) for m in masks]


def pixels(moment: Path, request: Path) -> dict[Any, np.ndarray]:
    """Every scored real pixel's evidence, one flat array a kind: ``seers``, ``rim``, ``("agree", colour)``, ``("mover", px)`` and
    its squared ``error`` (the sum of its three channels')."""
    cameras = json.loads((request / "request.json").read_text(encoding="utf-8"))["cameras"]
    (width, height), focal = cameras["size"], cameras["K"][0][0]
    lenses = cameras.get("focal", [focal] * len(cameras["c2w"]))
    scan, masks = Scan.load(moment), trust.mover_masks(moment)
    wider = {px: grown(masks, px) for px in MOVER if px is not None}
    out: dict[Any, list[np.ndarray]] = {}
    for k in frames_with_truth(request):
        c2w = np.array(cameras["c2w"][k])
        view = scan.render(c2w[:3, 3], c2w[:3, 2], -c2w[:3, 1], 2 * math.atan(height / 2 / lenses[k]), width, height)
        truth, valid = truth_of(request, k)
        real = view.drawn & valid
        found = {"error": ((view.picture.astype(float) - truth) ** 2).sum(-1), "rim": rim(view)}
        for colour in sorted({NOW.colour, *COLOUR}):
            given = trust.evidence(scan, masks, view, c2w[:3, 3], near_colour=colour)
            found |= {"seers": given.seers, ("agree", colour): given.agree}
        for px, movers in wider.items():
            found["mover", px] = trust.evidence(scan, movers, view, c2w[:3, 3]).mover
        for name, values in found.items():
            out.setdefault(name, []).append(values[real])
    return {name: np.concatenate(parts) for name, parts in out.items()}


def measure(found: dict[Any, np.ndarray], rule: Rule) -> dict[str, Any]:
    """The share of the real pixels ``rule`` keeps and their PSNR."""
    kept = (found["seers"] >= rule.seers) & (found["rim"] >= rule.rim)
    if rule.agree > 0:
        kept &= found["agree", rule.colour] >= rule.agree
    if rule.mover is not None:
        kept &= ~found["mover", rule.mover]
    if not kept.any():
        return {**rule._asdict(), "kept": 0.0, "psnr": None}
    mse = float(found["error"][kept].mean()) / 3
    return {**rule._asdict(), "kept": round(float(kept.mean()), 4), "psnr": round(10 * math.log10(255**2 / mse), 2)}


def best_curve(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows no other beats on both the share kept and the PSNR, by share, most first."""
    curve: list[dict[str, Any]] = []
    for row in sorted((r for r in rows if r["psnr"] is not None and r["kept"] >= LEAST_KEPT), key=lambda r: (-r["kept"], -r["psnr"])):  # fmt: skip
        if not curve or row["psnr"] > curve[-1]["psnr"]:
            curve.append(row)
    return curve


def knee(curve: list[dict[str, Any]]) -> dict[str, Any]:
    """The row of the ``curve`` farthest above the line between its ends, with both axes scaled to 0 to 1."""
    kept, psnr = (np.array([row[key] for row in curve], float) for key in ("kept", "psnr"))
    lost = (kept[0] - kept) / max(kept[0] - kept[-1], 1e-9)
    won = (psnr - psnr[0]) / max(psnr[-1] - psnr[0], 1e-9)
    return curve[int(np.argmax(won - lost))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("moment", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    found = pixels(args.moment, args.request)
    alone = [
        Rule(),
        *(Rule(seers=n) for n in SEERS[1:]),
        *(Rule(rim=n) for n in RIM[1:]),
        *(Rule(mover=n) for n in MOVER[1:]),
    ]
    alone += [Rule(seers=2, agree=a, colour=c) for a, c in itertools.product(AGREE[1:], COLOUR)]
    grid = [Rule(*values) for values in itertools.product(SEERS, AGREE, COLOUR, RIM, MOVER)]
    curve = best_curve([measure(found, rule) for rule in grid])
    print(json.dumps({"pixels": len(found["error"]), "alone": [measure(found, rule) for rule in alone],
                      "curve": curve, "knee": knee(curve), "now": measure(found, NOW)}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
