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

``python poses.py --serve <folder> [video model] [--warm <shapes>]`` keeps ``VIDEO_MODEL`` and ``METRIC_MODEL``
loaded, both, on the GPU where there is one (about 3 GB together), for the API's lifetime
(``ingest.videoscan.warm``). ``--warm`` is a comma-separated list of ``<video|metric>:<pictures>:<width>x<height>``
(``video:6:640x360,metric:1:640x360``): after the load, before ``ready``, the model the first word names is run
once on that many blank pictures of that size, in that order, so that the first real call is not the one that
pays for what a first call costs. It prints ``ready <device name> <seconds to load> <seconds to warm>`` when it is
done, then answers each line ``<video|metric> <name>`` as above, with the model that the first word names, and
prints ``<name>`` back or ``error <name> <one-line message>``: a request that fails does not end the server.

``--serve`` asks Hugging Face for nothing when both of its models are in the local cache (``cached``): it sets
``HF_HUB_OFFLINE=1`` before the package is imported, since a load that is not offline makes a request to the hub each
time, with the models on disk, and waits on it. Where a model is missing (the first use) it goes online as it did, and a
load that fails offline is made again online. ``HF_HUB_OFFLINE`` set by whoever starts it is kept as it is.

``python poses.py --fetch`` loads each of ``MODELS`` once, which downloads it into ``HF_HOME``: what the
desktop app's ``poses`` pack does once its environment is built, so that the first scan waits for no download.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MODEL = "depth-anything/DA3-SMALL"  # items: poses for a video's shots
# What a video scan runs (``ingest.videoscan``). DayCube's product path takes Apache and MIT licences only, and
# the authors state DA3-LARGE-1.1's two ways (its Hugging Face card: Apache-2.0; the Depth-Anything-3 README's
# model table: CC BY-NC 4.0). So the default is the largest any-view model both sources call Apache-2.0. Against
# motion capture on an 87 s indoor recording (21.5 m path), this one's path is off by 14.2 cm and its depth by
# 6.4% (a Kinect's); DA3-LARGE-1.1's by 8.3 cm and 5.8%, DA3-SMALL's by 23.0 cm and 12.2%.
VIDEO_MODEL = "depth-anything/DA3-BASE"  # the poses, depth and confidence of each window of keyframes
METRIC_MODEL = "depth-anything/DA3METRIC-LARGE"  # Apache-2.0: depth in metres, for one scale for the whole capture
MODELS = (MODEL, VIDEO_MODEL, METRIC_MODEL)  # every model the app runs
FIELDS = {"w2c": "extrinsics", "K": "intrinsics", "depth": "depth", "conf": "conf", "sky": "sky"}  # answer: prediction


def answer(prediction: Any) -> dict[str, Any]:
    """What goes back for a prediction: each of ``FIELDS`` it has, none that is None (a metric model
    has no poses or confidence, and only some models give a sky mask)."""
    return {name: value for name, field in FIELDS.items() if (value := getattr(prediction, field)) is not None}


def predict(net: Any, pictures: Any) -> Any:
    """The model's prediction for ``pictures`` (N, H, W, 3)."""
    import torch

    with torch.inference_mode():
        return net.inference(list(pictures))


def infer(net: Any, file: Path) -> None:
    """The model's ``answer`` for the pictures in ``file`` (``.npy``), written beside it as ``.npz``."""
    import numpy as np

    np.savez(file.with_suffix(".npz"), **answer(predict(net, np.load(file))))


def shapes(spec: str) -> list[tuple[str, int, int, int]]:
    """``video:6:640x360,metric:1:640x360`` as ``[("video", 6, 640, 360), ("metric", 1, 640, 360)]``: the model,
    how many pictures, their width and height."""
    out = []
    for item in filter(None, spec.split(",")):
        kind, count, size = item.split(":")
        width, height = size.split("x")
        out.append((kind, int(count), int(width), int(height)))
    return out


def main(folder: Path, model: str = MODEL) -> None:
    answers, sys.stdout = sys.stdout, sys.stderr  # the package prints as it works; only answers go back
    import torch
    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for line in sys.stdin:
        infer(net, folder / f"{line.strip()}.npy")
        print(line.strip(), file=answers, flush=True)


WEIGHTS = ("*.safetensors", "*.bin", "*.pt", "*.pth")  # what a model's snapshot holds besides its config


def hub_cache() -> Path:
    """Where Hugging Face keeps downloaded models: ``HF_HUB_CACHE``, else ``HUGGINGFACE_HUB_CACHE``, else ``hub`` in
    ``HF_HOME``, else in ``XDG_CACHE_HOME``'s (or ``~/.cache``'s) ``huggingface`` (the library's own order)."""
    env = os.environ
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(name):
            return Path(env[name])
    home = env.get("HF_HOME") or str(Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface")
    return Path(home) / "hub"


def cached(model: str) -> bool:
    """Whether ``model`` (``owner/name``) is in the local cache whole enough to load: one of its snapshots has its
    ``config.json`` and a weights file. Looks at the disk only; imports nothing, so it can run before the hub library
    is imported."""
    snapshots = hub_cache() / f"models--{model.replace('/', '--')}" / "snapshots"
    return any(
        (s / "config.json").is_file() and any(next(s.glob(w), None) for w in WEIGHTS) for s in snapshots.glob("*")
    )


def load(DepthAnything3: Any, model: str, made_offline: bool, say: Any = print) -> Any:
    """``DepthAnything3.from_pretrained(model)``; when that fails in a process that ``serve`` made offline
    (``made_offline``: the variable was not the caller's) the library is told it is online again and the load is made
    once more: a model whose files the cache check read wrongly, or that wants one the cache lacks, is fetched as it
    was before. A failure of any other load is the caller's."""
    try:
        return DepthAnything3.from_pretrained(model)
    except Exception as error:
        if not made_offline or os.environ.get("HF_HUB_OFFLINE") != "1":
            raise
        say(f"{model}: not loaded from the cache ({type(error).__name__}: {error}); trying the hub")
        os.environ.pop("HF_HUB_OFFLINE")
        with contextlib.suppress(ImportError, AttributeError):  # the library read the variable when it was imported
            import huggingface_hub.constants as constants

            constants.HF_HUB_OFFLINE = False
        return DepthAnything3.from_pretrained(model)


def serve(folder: Path, video_model: str = VIDEO_MODEL, warm: Sequence[tuple[str, int, int, int]] = ()) -> None:
    """Both of a scan's models, loaded once, and run once on each of the ``warm`` shapes (``shapes``); then each
    line ``<video|metric> <name>`` on the input answered with ``<name>``, or ``error <name> <what went wrong, on
    one line>``."""
    answers, sys.stdout = sys.stdout, sys.stderr
    models = (("video", video_model), ("metric", METRIC_MODEL))
    # Before the imports below: the hub library reads the variable once, when it is imported.
    made_offline = "HF_HUB_OFFLINE" not in os.environ and all(cached(name) for _, name in models)
    if made_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        print("both models are in the local cache: not asking the hub", flush=True)
    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3

    started = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {kind: load(DepthAnything3, name, made_offline).to(device).eval() for kind, name in models}
    loaded = time.monotonic()
    for kind, count, width, height in warm:
        predict(nets[kind], np.zeros((count, height, width, 3), np.uint8))
    card = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"ready {card} {loaded - started:.1f} {time.monotonic() - loaded:.1f}", file=answers, flush=True)
    for line in sys.stdin:
        kind, _, name = line.strip().partition(" ")
        try:
            infer(nets[kind], folder / f"{name}.npy")
        except Exception as error:  # a bad request is answered; the models stay loaded for the next
            print(f"error {name} {' '.join(f'{type(error).__name__}: {error}'.split())}", file=answers, flush=True)
        else:
            print(name, file=answers, flush=True)


def fetch() -> None:
    """Load each of ``MODELS`` and let it go, one line each on stdout (the package's own printing goes to
    stderr). Exits 1, with the exception's text on stderr, at the first that fails. No GPU, no inference."""
    from depth_anything_3.api import DepthAnything3

    for name in MODELS:
        started = time.monotonic()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                DepthAnything3.from_pretrained(name)
        except Exception as error:
            print(f"{name}: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print(f"{name}: ready ({time.monotonic() - started:.1f} s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fetch"]:
        fetch()
    elif sys.argv[1:2] == ["--serve"]:
        parser = argparse.ArgumentParser(prog="poses.py --serve")
        parser.add_argument("folder", type=Path)
        parser.add_argument("model", nargs="?", default=VIDEO_MODEL)
        parser.add_argument("--warm", type=shapes, default=[])
        arguments = parser.parse_args(sys.argv[2:])
        serve(arguments.folder, arguments.model, arguments.warm)
    else:
        main(Path(sys.argv[1]), *sys.argv[2:3])
