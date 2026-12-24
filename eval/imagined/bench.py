"""The requests of the repair benchmark, made from a scan: what the launcher on the owner's PC paints (docs/imagined-server.md,
"Repair").

    uv run python eval/imagined/bench.py MOMENT OUT [--sim SIM [--empty]] [--every N] [--back B --rise R]

MOMENT is the scan's folder; with ``--sim`` (``eval/videoscan/town.py``'s output, of whose walk MOMENT is the scan) every
``--every``-th view gets its truth (``truth.py``: Blender, about 13 s a view on two processor cores), without it the paintings are
only looked at. Writes the four clips of ``CLIPS`` as request folders into ``OUT/requests/``, each with every layer a repair can
ask for and ``bench.json``, what each setting painted on it changes, then ``OUT/requests.zip`` with what ``paint.py`` and
``score.py`` read of them. A clip or a view that exists is not made again: remove OUT to start over.

The settings (``SETTINGS``) change one thing at a time from ``today``, the painter as it is, and ``all`` changes them all.
``--back`` and ``--rise`` are the nearer stand of ``near`` and ``all``, in units (``NEAR``: the knee of ``stand.py``'s sweep).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

from ingest.imagined import facts, request
from ingest.imagined.request import Repair
from truth import align, blender, carry

NEAR = (0.5, 0.5)
REFERENCES = 3  # as many as VACE's own guide takes at most (``request.MOST_REFERENCES``)
EVERY = 4  # one view of four has a truth: the 21 of request 82's table
# What each layer needs to be there: the settings below switch off what they do not test.
LAYERS = {"references": REFERENCES, "keep": "trusted", "holes": "fill", "facts": True}
TODAY: dict[str, Any] = {"references": 0, "keep": "seen", "doubtful": "hole", "holes": "grey", "prompt": request.PROMPT}
# clip -> setting -> what it changes from TODAY. ``facts`` stands for the sentence made from the scan.
SETTINGS: dict[str, dict[str, dict[str, Any]]] = {
    "stand": {
        "today": {},
        "references": {"references": REFERENCES},
        "keep-hint": {"keep": "trusted", "doubtful": "hint"},
        "keep-hole": {"keep": "trusted"},
        "prompt": {"prompt": "facts"},
        "backdrop": {"holes": "fill"},
    },
    "anchored": {"anchors": {}},
    "near": {"near": {}},
    "all": {
        "all": {"references": REFERENCES, "keep": "trusted", "doubtful": "hint", "holes": "fill", "prompt": "facts"}
    },
}
# The order they are painted in: a launcher that runs out of time leaves out the last.
ORDER = ("today", "all", "references", "keep-hint", "anchors", "near", "backdrop", "keep-hole", "prompt")
READ = ("request.json", "bench.json", "src.npy", "mask.npy", "trust.npy", "fill.npy", "reference_*.jpg", "truth/*.png")


def clips(near: tuple[float, float]) -> dict[str, Repair]:
    """The clip of each request: the stand of today, the same leaving from a photograph and returning to one, the nearer stand, and
    both at once."""
    back, rise = near
    return {
        "stand": Repair(**LAYERS),
        "anchored": Repair(**LAYERS, anchors=True),
        "near": Repair(**LAYERS, back=back, rise=rise),
        "all": Repair(**LAYERS, anchors=True, back=back, rise=rise),
    }


def settings(clip: str, sentence: str) -> dict[str, dict[str, Any]]:
    """``bench.json`` of the request ``clip``: each setting's name and everything it sets."""
    return {
        name: {**TODAY, **changes, **({"prompt": sentence} if changes.get("prompt") == "facts" else {})}
        for name, changes in SETTINGS[clip].items()
    }


def pack(out: Path) -> Path:
    """``OUT/requests.zip``: each request folder's ``READ`` files, and ``plan.json``, the settings in ``ORDER`` with their clip."""
    clip_of = {name: clip for clip, named in SETTINGS.items() for name in named}
    archive = out / "requests.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_LZMA) as file:
        file.writestr("plan.json", json.dumps([[clip_of[name], name] for name in ORDER]))
        for clip in SETTINGS:
            for pattern in READ:
                for path in sorted((out / "requests" / clip).glob(pattern)):
                    file.write(path, path.relative_to(out / "requests"))
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("moment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sim", type=Path, help="the simulated walk's folder: render the truth")
    parser.add_argument("--empty", action="store_true", help="MOMENT is a scan of the empty square (``truth.py``)")
    parser.add_argument("--every", type=int, default=EVERY, help="one view of so many gets its truth")
    parser.add_argument("--back", type=float, default=NEAR[0], help="the nearer stand, units behind the phone")
    parser.add_argument("--rise", type=float, default=NEAR[1], help="and over it")
    args = parser.parse_args()
    fitted = align(args.sim, args.moment) if args.sim else None
    for clip, repair in clips((args.back, args.rise)).items():
        folder = args.out / "requests" / clip
        if not (folder / "request.json").is_file():
            asked = request.make(args.moment, folder, repair=repair)
            print(
                f"{clip}: {asked['real_share']:.0%} seen, {asked['kept_share']:.0%} kept, {asked['seconds']} s",
                flush=True,
            )
        (folder / "bench.json").write_text(
            json.dumps(settings(clip, facts.prompt(args.moment)), indent=1), encoding="utf-8"
        )
        if fitted is not None:
            truth = folder / "truth"
            truth.mkdir(exist_ok=True)
            cameras = json.loads((folder / "request.json").read_text(encoding="utf-8"))["cameras"]
            (truth / "cameras.json").write_text(json.dumps(carry(cameras, *fitted)))
            blender(truth, frames=f"::{args.every}", empty=args.empty)
    archive = pack(args.out)
    print(f"{archive}: {archive.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
