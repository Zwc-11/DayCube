"""Camera poses and depth for a video's pictures, by Depth Anything 3 (DA3-SMALL, Apache-2.0, unless
another model is named).

Run as a file in its own environment (``services/poses``), not imported: the package needs numpy 1
and OpenCV 4, the rest of DayCube numpy 2 and OpenCV 5. ``python poses.py <folder> [model]`` loads
the model once and then answers each name it reads on its input: ``<folder>/<name>.npy`` holds the
pictures of one shot (N, H, W, 3; RGB bytes), and it writes ``<folder>/<name>.npz`` and the name
back on its output. In the answer is every one of these that the model gives (``answer``): ``w2c``
(N, 3, 4; world to camera, OpenCV axes), ``K`` (N, 3, 3), ``depth`` and ``conf`` (N, h, w) at the
size the model worked at, and ``sky`` (N, h, w), the sky mask of a model that has one. A metric
model gives depth and sky only, no poses. Lengths are in the model's own unit, not metres:
``ingest.items.frames`` sets the scale, and ``ingest.videoscan`` too, with a metric model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

MODEL = "depth-anything/DA3-SMALL"
FIELDS = {"w2c": "extrinsics", "K": "intrinsics", "depth": "depth", "conf": "conf", "sky": "sky"}  # answer: prediction


def answer(prediction: Any) -> dict[str, Any]:
    """What goes back for a prediction: each of ``FIELDS`` it has, none that is None (a metric model
    has no poses or confidence, and only some models give a sky mask)."""
    return {name: value for name, field in FIELDS.items() if (value := getattr(prediction, field)) is not None}


def main(folder: Path, model: str = MODEL) -> None:
    answers, sys.stdout = sys.stdout, sys.stderr  # the package prints as it works; only answers go back
    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for line in sys.stdin:
        file = folder / f"{line.strip()}.npy"
        with torch.inference_mode():
            seen = net.inference(list(np.load(file)))
        np.savez(file.with_suffix(".npz"), **answer(seen))
        print(line.strip(), file=answers, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:3])
