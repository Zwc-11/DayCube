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

A third request, ``people <name>``, runs the person model (RF-DETR-Seg, ``PEOPLE_MODEL``) on the pictures in ``<folder>/<name>.npy``
and writes ``<folder>/<name>.npz`` with ``masks`` (N, H, W; 1 where a person is, at the pictures' own size), and ``model``,
``version`` and ``score``, the name, the package's version and the score it was asked with. It is loaded by the first such
request, not at the start, and from the weights on disk only: a scan never downloads them (``--fetch`` does), and where they
are missing or the package is, that request is answered with ``error`` and the depth models go on (``ingest.videoscan.people``).

The same answer lists every *instance* the model found, of any class (``instance_arrays``): ``inst_picture`` (M,) the picture's
number in the request, ``inst_class`` (M,) the model's own class name (COCO's), ``inst_score`` (M,), ``inst_masks`` (M, H, ceil(W / 8))
the instance's mask, a bit a pixel (``numpy.packbits`` along the width), and ``inst_size`` (2,) H and W. A person is kept from
``PEOPLE_SCORE``, any other class from ``OBJECT_SCORE``. ``masks`` is the union of the instances of class ``person``, as it was before
instances were listed (``ingest.videoscan.objects`` places the instances in the world).

A fourth, ``refine <name>``, puts the cameras of a scan right (``videoscan/bundle.py``, which is loaded from its file): the pictures in
``<name>.npy`` and, in ``<name>.scene.npz``, the ``c2w``, ``K`` and ``depth`` that the scan has for them and, where it knows, the
``people`` in them, and which cameras are to stay ``still`` (a window of the track's two keyframes). It writes what ``bundle.refine`` answers into ``<name>.npz``. Its models, ALIKED's keypoints and LightGlue's
matches (``MATCHING``), are loaded by the first such request, from the disk only: where they are missing, or an older pack has no
kornia, the request is answered with ``error`` and the scan keeps the cameras it has.

``--serve`` asks Hugging Face for nothing when both of its models are in the local cache (``cached``): it sets
``HF_HUB_OFFLINE=1`` before the package is imported, since a load that is not offline makes a request to the hub each
time, with the models on disk, and waits on it. Where a model is missing (the first use) it goes online as it did, and a
load that fails offline is made again online. ``HF_HUB_OFFLINE`` set by whoever starts it is kept as it is.

``python poses.py --fetch`` loads each of ``MODELS`` once, which downloads it into ``HF_HOME``, and downloads the person
model's weights (``PEOPLE_BYTES``, into ``rf_home``) with the licence notice of the two (``notice``) and the matching models'
(``MATCHING``, into ``torch_home``) with theirs: what the desktop app's ``poses`` pack does once its environment is built, so that
the first scan waits for no download. A person model or a matching model that cannot be fetched is said in a line and does not
fail the fetch: scans go on without it.

The same ``--fetch`` then installs the trainer Brush (``ingest/splat/brush.py``: its pinned release, SHA-256 checked, unpacked into
the tools folder the API looks in), so that no scan's training waits for a download (a scan never downloads it). It is loaded from its
file, since ``ingest`` is not importable in this environment; it fails the fetch no more than the person model does.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

MODEL = "depth-anything/DA3-SMALL"  # items: poses for a video's shots
# What a video scan runs (``ingest.videoscan``). DayCube's product path takes Apache and MIT licences only, and
# the authors state DA3-LARGE-1.1's two ways (its Hugging Face card: Apache-2.0; the Depth-Anything-3 README's
# model table: CC BY-NC 4.0). So the default is the largest any-view model both sources call Apache-2.0. Against
# motion capture on an 87 s indoor recording (21.5 m path), this one's path is off by 14.2 cm and its depth by
# 6.4% (a Kinect's); DA3-LARGE-1.1's by 8.3 cm and 5.8%, DA3-SMALL's by 23.0 cm and 12.2%.
VIDEO_MODEL = "depth-anything/DA3-BASE"  # the poses, depth and confidence of each window of keyframes
METRIC_MODEL = "depth-anything/DA3METRIC-LARGE"  # Apache-2.0: depth in metres, for one scale for the whole capture
MODELS = (MODEL, VIDEO_MODEL, METRIC_MODEL)  # every Depth Anything 3 model the app runs (from Hugging Face)
# The people masks (``ingest.videoscan.people``): RF-DETR-Seg (Roboflow; ``rfdetr`` 1.12.1), instance segmentation. The
# package and every segmentation size's weights are Apache-2.0 (the package's metadata; the benchmark table at
# https://rfdetr.roboflow.com/develop/learn/benchmarks/: "every RF-DETR-Seg size ... Apache 2.0"). The detection-only XL and
# 2XL sizes are under Roboflow's PML 1.0 and are not used. Its backbone, DINOv2 with registers, is Apache-2.0 too
# (facebookresearch/dinov2's README: "code and model weights are released under the Apache License 2.0"); the segmentation
# checkpoints carry the backbone's weights themselves (a patch size of 12, not DINOv2's 14: the package does not fetch DINOv2's).
# Medium, of the three sizes the licence check allowed (Nano, Small, Medium), by measurement on a 23.5 s concourse walk
# (57 keyframes, 480 x 640, 2 CPU threads; docs/live.md): 0.43 s a picture where Small takes 0.32 and Nano 0.23 (a processor
# is not what the product runs on, and a scan makes about a hundred pictures), and it alone finds every frame of the man who
# walks ahead of the camera, head and neck close to the lens included (28 of 28 at the score below; Small and Nano miss 2).
PEOPLE_MODEL = "rf-detr-seg-medium"  # its weights' name in the package's registry (``rfdetr.assets.model_weights``)
# The weights' file as Roboflow's server lists it (136 MiB): what the pack's fetch adds to its 1.8 GB.
PEOPLE_BYTES = 143_024_058
# A person is kept when the model's score for it is at least this. At 0.5 (the package's default) Medium still loses the
# head of the man close to the lens in 1 of 28 frames and a person half out of the picture; between 0.3 and 0.5 the
# model adds 0.1 to 4.5% of a picture, of people who are far, small or cut by the picture's edge on a look at all 57 keyframes.
# A person left out is painted into the floor, a patch wrongly left out is a patch of the memory, so the lower one.
PEOPLE_SCORE = 0.3
# A thing that is not a person is kept (listed as an instance, ``instance_arrays``) when the model's score for it is at least this:
# the package's own default threshold (``RFDETR.predict``'s ``threshold=0.5``), which Roboflow's benchmarks use. It is higher than a
# person's because a person left out is painted into the floor, which a vehicle or a chair that is not found is not: a thing
# listed that is not there is a model in the viewer that is not there. Not measured on a video with cars in it (the walk it
# was measured on had people alone); the town simulation (``eval/videoscan``) scores what it gives.
OBJECT_SCORE = 0.5
# What a scan's cameras are put right by (``ingest.videoscan.bundle``): ALIKED's keypoints (``aliked-n16``) and LightGlue's matches,
# as Kornia runs them (``recon/learned.py``; kornia is Apache-2.0). ALIKED, its weights in its own repository: BSD-3-Clause
# (https://github.com/Shiaoming/ALIKED, and kornia/aliked's card on Hugging Face: "Original license: BSD-3-Clause"). LightGlue:
# "the pretrained weights of LightGlue and the code provided in this repository are released under the Apache-2.0 license"
# (https://github.com/cvg/LightGlue; kornia/lightglue's card says Apache-2.0 too). By the names Kornia keeps them under in torch's
# hub folder, each file's SHA-256, which is checked before a file is opened (``checked_matching``), and the revision it is fetched from:
# Kornia itself fetches from a branch, whose files can change.
MATCHING = {
    "aliked-n16.pth": "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",  # 2.7 MB
    "aliked_lightglue_v0-1_arxiv-pth": "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",  # 47.6 MB
}
MATCHING_FROM = {
    "aliked-n16.pth": "https://huggingface.co/kornia/aliked/resolve/0e6209632e05e1f4e30908b63997870124985e9b/aliked-n16.pth",
    "aliked_lightglue_v0-1_arxiv-pth": "https://huggingface.co/kornia/lightglue/resolve/68c04837a6fe52a082beb1fecded7438a99c8496/aliked_lightglue.pth",
}
MATCHING_NAMES = ("ALIKED-n16", "LightGlue")
# At most this many a picture, of those over ALIKED's own threshold: about 500 on the simulated walk, 440 on a real one. The 2048 strongest however
# weak tied 56 of that walk's 58 keyframes against 49, for eight times the matching, and the cameras were no better: matches that neither had seen
# lay as far off (0.54 px and 0.58, 0.95 and 0.92).
KEYPOINTS = 1024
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


def rf_home() -> Path:
    """Where the person model's weights are kept: ``RF_HOME`` (RF-DETR's own variable), else its alias ``ROBOFLOW_HOME``,
    else ``rfdetr`` beside Hugging Face's ``hub`` folder (in ``HF_HOME``: the one folder the desktop app keeps its models in,
    ``Layout::model_cache``), not in the user's home folder where the package would put them."""
    for name in ("RF_HOME", "ROBOFLOW_HOME"):
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    return hub_cache().parent / "rfdetr"


def people_weights() -> Path:
    """The person model's weights file."""
    return rf_home() / f"{PEOPLE_MODEL}.pt"


PERSON = "person"  # the model's own name of the class whose instances are the ``masks`` (COCO's)


def names_of(found: Any) -> list[str] | None:
    """The class name of each instance of a picture's detections (``supervision.Detections``: its ``data["class_name"]``,
    which the package fills), or None for a detection set that carries none (a person-only model's)."""
    data = getattr(found, "data", None)
    if not data or "class_name" not in data:
        return None
    return [str(name) for name in data["class_name"]]


def instance_arrays(
    per_picture: Sequence[tuple[Sequence[str], Sequence[float], Any]], size: tuple[int, int]
) -> dict[str, Any]:
    """The instances of every picture as the arrays the answer holds (the module's docstring): ``per_picture`` is, for each, the
    class names, the scores and the masks (K, H, W; bool) of the K instances it has; ``size`` is the pictures' (H, W).
    Instances are listed picture by picture, in the order the model gave them."""
    import numpy as np

    height, width = size
    picture, names, scores, masks = [], [], [], []
    for k, (cls, score, mask) in enumerate(per_picture):
        picture += [k] * len(cls)
        names += [str(c) for c in cls]
        scores += [float(x) for x in score]
        if len(cls):
            masks.append(np.packbits(np.asarray(mask, bool).reshape(len(cls), height, width), axis=-1))
    return {
        "inst_picture": np.array(picture, np.int32), "inst_class": np.array(names, "<U32"),
        "inst_score": np.array(scores, np.float32),
        "inst_masks": np.concatenate(masks) if masks else np.zeros((0, height, -(-width // 8)), np.uint8),
        "inst_size": np.array([height, width], np.int32),
    }  # fmt: skip


class Persons:
    """The person model as it is asked: ``net`` is an RF-DETR-Seg model, ``thresholds`` what it keeps (``ClassThresholds``:
    people from ``PEOPLE_SCORE`` up, any other class from ``OBJECT_SCORE`` up)."""

    def __init__(self, net: Any, thresholds: Any) -> None:
        self.net, self.thresholds = net, thresholds

    def detect(self, pictures: Any) -> list[Any]:
        """The model's detections of each of ``pictures`` (N, H, W, 3; RGB bytes), one picture at a time: the model resizes each
        to its own square and its masks come back at the picture's size."""
        return [self.net.predict(p, threshold=self.thresholds, include_source_image=False) for p in pictures]

    @staticmethod
    def instances(found: Any) -> tuple[list[str], list[float], Any]:
        """One picture's detections as (class names, scores, masks (K, H, W)): none for a picture the model found nothing in. A
        detection set without class names is the person model's alone: its instances are people."""
        import numpy as np

        if found.mask is None or not len(found.mask):
            return [], [], np.zeros((0, 0, 0), bool)
        names = names_of(found) or [PERSON] * len(found.mask)
        score = getattr(found, "confidence", None)
        return names, [1.0] * len(names) if score is None else [float(x) for x in score], np.asarray(found.mask, bool)

    def masks(self, pictures: Any) -> Any:
        """Where people are in each of ``pictures`` (N, H, W, 3; RGB bytes): uint8 (N, H, W), 1 inside any person."""
        return self.union(self.detect(pictures), pictures.shape[:3])

    def union(self, detected: list[Any], shape: Any) -> Any:
        """The people of ``detected`` (``detect``'s answer) as uint8 for pictures of ``shape`` (N, H, W): 1 inside any instance
        of class ``person``."""
        import numpy as np

        out = np.zeros(shape, np.uint8)
        for k, found in enumerate(detected):
            names, _, masks = self.instances(found)
            people = [i for i, name in enumerate(names) if name == PERSON]
            if people:
                out[k] = masks[people].any(axis=0)
        return out

    def answer(self, pictures: Any) -> dict[str, Any]:
        """``masks`` (the people's union) and the instances of every class, from one pass of the model over ``pictures``."""
        detected = self.detect(pictures)
        listed = [self.instances(found) for found in detected]
        return {"masks": self.union(detected, pictures.shape[:3]), **instance_arrays(listed, pictures.shape[1:3])}


def load_people(device: str) -> Persons:
    """The person model, on ``device``, from its weights on disk (``people_weights``). Raises FileNotFoundError, worded for a
    person, where they are not there: the package would download them, and a scan must not wait for that or for a network."""
    weights = people_weights()
    if not weights.is_file():
        raise FileNotFoundError(
            f"the person model's weights are not on this PC ({weights}): the 3D from video pack fetches them"
        )
    from rfdetr import ClassThresholds, RFDETRSegMedium

    net = RFDETRSegMedium(pretrain_weights=str(weights), device=device)
    return Persons(net, ClassThresholds({PERSON: PEOPLE_SCORE}, default=OBJECT_SCORE))


def people_answer(model: Persons, file: Path) -> None:
    """The person model's answer for the pictures in ``file`` (``.npy``), written beside it as ``.npz`` (the module's docstring)."""
    import numpy as np

    np.savez(
        file.with_suffix(".npz"), **model.answer(np.load(file)), model=np.array(PEOPLE_MODEL),
        version=np.array(importlib.metadata.version("rfdetr")), score=np.array(PEOPLE_SCORE),
    )  # fmt: skip


NOTICE = """The person model of the 3D from video pack: RF-DETR-Seg {size}, run by DayCube to find the people in a video.

RF-DETR (the code and these weights): Copyright (c) 2025 Roboflow, Inc. Apache License, Version 2.0.
  https://github.com/roboflow/rf-detr
It is built on LW-DETR (Copyright (c) 2024 Baidu), Conditional DETR (Copyright (c) 2021 Microsoft), Deformable DETR
(Copyright (c) 2020 SenseTime) and DETR (Copyright (c) Facebook, Inc. and its affiliates), and carries a copy of Hugging Face
Transformers' DINOv2-with-registers code (Copyright 2024 Meta Inc. and the HuggingFace Inc. team): all Apache License 2.0.
Its backbone is DINOv2 (Meta Platforms, Inc. and affiliates): "DINOv2 code and model weights are released under the Apache
License 2.0" (https://github.com/facebookresearch/dinov2). The weights in this folder hold that backbone, trained further by
Roboflow on COCO.

The Apache License, Version 2.0, as the rfdetr package carries it:

{licence}
"""


def notice() -> str:
    """The licence notice kept beside the person model's weights: who made what, under which licence, with the licence's
    text as the installed ``rfdetr`` package carries it (the licence of all of the above is that one text)."""
    text = importlib.metadata.distribution("rfdetr").read_text("licenses/LICENSE")
    return NOTICE.format(
        size=PEOPLE_MODEL.rsplit("-", 1)[-1].capitalize(),
        licence=(text or "http://www.apache.org/licenses/LICENSE-2.0").strip(),
    )


def torch_home() -> Path:
    """Where torch keeps the matching models: ``TORCH_HOME``, else ``torch`` beside Hugging Face's ``hub`` folder, as ``rf_home``."""
    return Path(os.environ.get("TORCH_HOME") or hub_cache().parent / "torch").expanduser()


def matching_weights() -> list[Path]:
    """The matching models' files (``MATCHING``)."""
    return [torch_home() / "hub" / "checkpoints" / name for name in MATCHING]


class Matching:
    """The keypoint and matching models as ``bundle.refine`` asks them (its ``Matcher``): ``features`` is
    ``recon/learned.py``'s ``Features``."""

    names = MATCHING_NAMES

    def __init__(self, features: Any) -> None:
        self.features = features
        self.now: dict[Any, Any] = {}  # what this request has asked for
        self.last: dict[
            Any, Any
        ] = {}  # and the one before it: a walk with gaps is asked twice, with the same keyframes

    def begin(self) -> None:
        """A new request: what the last one asked for is kept, what only an older one did is let go."""
        self.last, self.now = self.now, {}

    def once(self, key: Any, make: Callable[[], Any]) -> Any:
        """``make()``, or what it gave when it was last asked under this ``key``."""
        if key not in self.now:
            self.now[key] = self.last[key] if key in self.last else make()
        return self.now[key]

    def detect(self, picture: Any, keep: Any) -> tuple[Any, Any]:
        """``bundle.Matcher.detect``: the keypoints where ``keep`` is true, counted from the picture's corner."""
        key = tuple(hashlib.sha256(a.tobytes()).digest() for a in (picture, keep) if a is not None)
        return self.once(key, lambda: self.found(key, picture, keep))

    def found(self, key: Any, picture: Any, keep: Any) -> tuple[Any, Any]:
        found = self.features.detect(picture)
        xy = self.features.pixels(found) + 0.5  # Kornia's are from the middle of the first pixel
        if keep is not None:
            col, row = xy.astype(int).T
            ok = keep[row.clip(0, keep.shape[0] - 1), col.clip(0, keep.shape[1] - 1)]
            xy, found = xy[ok], (found[0][ok], found[1][ok], *found[2:])
        return xy, (key, found)

    def match(self, a: Any, b: Any) -> Any:
        return self.once((a[0], b[0]), lambda: self.features.match(a[1], b[1]))


def checked_matching() -> list[Path]:
    """The matching models' files that are not there, or are not the ones DayCube was tested with (``MATCHING``)."""
    return [
        path
        for path in matching_weights()
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != MATCHING[path.name]
    ]


def matching_models(device: str) -> Matching:
    """The matching models on ``device``, from their files in ``torch_home``, which are to be there (``checked_matching``)."""
    import torch

    torch.hub.set_dir(str(torch_home() / "hub"))
    return Matching(beside("recon", "learned").Features(KEYPOINTS, torch.device(device)))


def load_matching(device: str) -> Matching:
    """``matching_models`` from their files on disk. Raises FileNotFoundError, worded for a person, where they are
    not there or not the right ones: Kornia would download them, and a scan must not wait for that or for a network."""
    missing = checked_matching()
    if missing:
        raise FileNotFoundError(
            f"the matching models are not on this PC ({missing[0]}): the 3D from video pack fetches them"
        )
    return matching_models(device)


def refine_answer(model: Matching, file: Path) -> None:
    """``bundle.refine``'s answer for the pictures in ``file`` (``.npy``) and their scene (``.scene.npz``), written beside them as
    ``.npz``: its arrays, and its ``record`` as JSON."""
    import numpy as np

    with np.load(file.with_suffix(".scene.npz")) as sent:
        scene = dict(sent)
    model.begin()
    bundle = beside("videoscan", "bundle")
    answer = bundle.refine(np.load(file), matcher=model, **bundle.held(scene))
    np.savez(file.with_suffix(".npz"), **{**answer, "record": np.array(json.dumps(answer["record"]))})


def serve(folder: Path, video_model: str = VIDEO_MODEL, warm: Sequence[tuple[str, int, int, int]] = ()) -> None:
    """Both of a scan's models, loaded once, and run once on each of the ``warm`` shapes (``shapes``); then each
    line ``<video|metric|people|refine> <name>`` on the input answered with ``<name>``, or ``error <name> <what went wrong,
    on one line>``. The person model is loaded by the first ``people`` line, the matching models by the first ``refine``."""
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
    # Loaded by the first request for them, and kept; a load that failed is tried again by the next.
    people: Persons | None = None
    matching: Matching | None = None
    for line in sys.stdin:
        kind, _, name = line.strip().partition(" ")
        try:
            if kind == "people":
                people = people or load_people(device)
                people_answer(people, folder / f"{name}.npy")
            elif kind == "refine":
                matching = matching or load_matching(device)
                refine_answer(matching, folder / f"{name}.npy")
            else:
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


def fetch_people() -> None:
    """Download the person model's weights into ``rf_home`` (the package checks them against the MD5 it lists), load them
    once to show that they are whole, and write ``notice`` beside them; one line on stdout. A failure is one line on stderr and
    nothing more: a scan without the person model is a scan with the free-space masks alone, and is not worth a pack that
    does not install. No GPU."""
    started = time.monotonic()
    try:
        os.environ.setdefault("TQDM_DISABLE", "1")  # the package's progress bar would fill the log with its updates
        from rfdetr.assets.model_weights import download_pretrain_weights, validate_pretrain_weights

        weights = people_weights()
        weights.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(sys.stderr):
            download_pretrain_weights(str(weights))
            validate_pretrain_weights(str(weights), strict=True)
            load_people("cpu")
        (weights.parent / "NOTICE.txt").write_text(notice(), encoding="utf-8")
    except Exception as error:
        print(
            f"{PEOPLE_MODEL}: not fetched, scans will find what moves without it ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return
    print(
        f"{PEOPLE_MODEL}: ready ({time.monotonic() - started:.1f} s, {weights.stat().st_size / 1e6:.0f} MB, {weights})",
        flush=True,
    )


MATCHING_NOTICE = """The matching models of the 3D from video pack, run by DayCube to put a video's cameras right.

aliked-n16.pth: ALIKED (https://github.com/Shiaoming/ALIKED). BSD 3-Clause License.
  Copyright (c) 2022, Zhao Xiaoming. All rights reserved.
  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following
  conditions are met: 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
  following disclaimer. 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
  following disclaimer in the documentation and/or other materials provided with the distribution. 3. Neither the name of the
  copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without
  specific prior written permission. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
  IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
  EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
  DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
  POSSIBILITY OF SUCH DAMAGE.

aliked_lightglue: LightGlue (https://github.com/cvg/LightGlue), Lindenberger, Sarlin and Pollefeys, ICCV 2023. Apache License,
  Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""


def download_matching(url: str, path: Path, sha256: str) -> None:
    """The file at ``url`` as ``path``, through a temporary file beside it. Raises RuntimeError, and leaves nothing, where its
    SHA-256 is another."""
    import torch

    torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256, progress=False)


def fetch_matching() -> None:
    """Download the matching models into ``torch_home`` from ``MATCHING_FROM``, load them once and write their licence notice beside
    them; one line on stdout. A file is checked against ``MATCHING`` before it is given its name, and only then opened. A failure is one
    line on stderr and nothing more: scans keep the depth model's own cameras, and that is not worth a pack that does not install. No GPU."""
    started = time.monotonic()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            for path in checked_matching():
                path.parent.mkdir(parents=True, exist_ok=True)
                download_matching(MATCHING_FROM[path.name], path, MATCHING[path.name])
            matching_models("cpu")
        folder = matching_weights()[0].parent
        (folder / "NOTICE-matching.txt").write_text(MATCHING_NOTICE, encoding="utf-8")
    except Exception as error:
        print(
            f"{' and '.join(MATCHING_NAMES)}: not fetched, scans will keep the depth model's cameras "
            f"({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return
    print(f"{' and '.join(MATCHING_NAMES)}: ready ({time.monotonic() - started:.1f} s, {folder})", flush=True)


def beside(package: str, name: str) -> ModuleType:
    """``ingest/<package>/<name>.py``, a module that imports nothing of ``ingest``. This file runs in the poses environment, where
    ``ingest`` is not a package that can be imported, so the module is loaded from its file, two folders up; where ``ingest``
    can be imported (the tests, a checkout's own interpreter) the module that is imported is the one used."""
    try:
        return importlib.import_module(f"ingest.{package}.{name}")
    except ImportError:
        pass
    known = f"daycube_{name}"
    if known in sys.modules:
        return sys.modules[known]
    path = Path(__file__).resolve().parents[1] / package / f"{name}.py"
    spec = importlib.util.spec_from_file_location(known, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[known] = module  # its dataclasses look their module up here
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[known]
        raise
    return module


def load_brush() -> Any:
    """``ingest/splat/brush.py`` (``beside``)."""
    return beside("splat", "brush")


def fetch_brush() -> None:
    """Download and check Brush (``brush.install``) and say so in one line on stdout. A failure is one line on stderr and nothing
    more: a scan without the trainer keeps its point preview, and is not worth a pack that does not install. No GPU."""
    started = time.monotonic()
    try:
        brush = load_brush()
        exe = brush.install(say=lambda line: print(line, file=sys.stderr))
        size = exe.stat().st_size
    except Exception as error:
        print(
            f"brush: not fetched, scans keep their point preview until it is ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return
    print(f"brush {brush.VERSION}: ready ({time.monotonic() - started:.1f} s, {size / 1e6:.0f} MB, {exe})", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fetch"]:
        fetch()
        fetch_people()
        fetch_matching()
        fetch_brush()
    elif sys.argv[1:2] == ["--serve"]:
        parser = argparse.ArgumentParser(prog="poses.py --serve")
        parser.add_argument("folder", type=Path)
        parser.add_argument("model", nargs="?", default=VIDEO_MODEL)
        parser.add_argument("--warm", type=shapes, default=[])
        arguments = parser.parse_args(sys.argv[2:])
        serve(arguments.folder, arguments.model, arguments.warm)
    else:
        main(Path(sys.argv[1]), *sys.argv[2:3])
