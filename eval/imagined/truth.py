"""What the simulator truly shows from each camera of an imagine request made from the simulated walk's scan: the
answer key of the painting benchmark (docs/imagined-server.md, "The benchmark").

    uv run python eval/imagined/truth.py SIM MOMENT REQUEST [--samples N] [--frames A:B:STEP] [--empty]

SIM is ``eval/videoscan/town.py``'s output (``poses.json``, ``phone/``), MOMENT the scan of its walk (``mesh/``,
``capture/``), REQUEST the imagine request made from that scan (``ingest.imagined.request``: ``request.json`` with its
``cameras``). The scan's world is carried onto the simulator's as ``behind.py`` carries it (the similarity fitted on
what the cameras saw, ``behind.fit_seen``), each request camera is carried back through it, and Blender renders
``town.py``'s square from there, its people posed at that moment of the walk. Writes ``REQUEST/truth/``:

- ``cameras.json``: the fit (``scale``, ``turn``, ``shift``: simulator to scan, as ``tum.align``), ``offset_s`` (the
  walk's time at the video's 0, from the keyframes matched to the walk's pictures), the pictures' ``size``, and each camera
  in the simulator's world (``position``; ``rotation``, OpenCV axes as columns) with its lens (``hfov``);
- ``NNNN.png``: the picture (sRGB) and ``NNNN.valid.png``: 255 where the truth is the place, 0 where one of the walk's
  people stands. A scan is made without its people (their pixels are masked), so what is painted is the place alone.

The rendering runs in Blender's own environment, started from here (``--render TRUTH``, with ``town.py``'s
dependencies: Blender as a Python module, OpenEXR). At 16 samples a view of 832 x 480 takes about 13 s on two processor
cores (``town.py``), so the 81 views of a request about 18 minutes and every fourth (``--frames ::4``) about 5; a view whose
picture exists is not rendered again. ``--empty`` is for a scan of the square without its people and parked cars (``town.py
--empty``, ``fixtures/video-walk``): SIM is the same, since both walks have the same cameras.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

VIDEOSCAN = Path(__file__).resolve().parent.parent / "videoscan"
BLENDER = ["uv", "run", "--no-project", "--python", "3.11", "--with", "bpy==5.0.1", "--with", "numpy",
           "--with", "OpenEXR>=3.3", "--with", "pillow", "python"]  # town.py's dependencies  # fmt: skip
WALKER_INDEX = 1  # the object index the walk's people are rendered with: their pixels are not the place
SAMPLES = 16  # town.py's default: then denoised


def align(sim: Path, moment: Path) -> tuple[tuple[float, np.ndarray, np.ndarray], float]:
    """The similarity carrying the simulator's world onto the scan's (``behind.measure``'s second fit) and the walk's
    time at the video's time 0 (s)."""
    sys.path.insert(0, str(VIDEOSCAN))
    import behind
    from ingest.splat.anyview import Scan
    from PIL import Image
    from walkers import RATE

    poses = json.loads((sim / "poses.json").read_text())
    scan = Scan.load(moment)
    walk = np.stack([behind.thumbnail(Image.open(p)) for p in sorted((sim / "phone").glob("*.png"))])
    src = behind.match_frames(walk, scan.pictures)
    true, twins = behind.seen_points(sim, poses, src, scan, behind.read_own_depths(moment, scan))
    fit, _ = behind.fit_seen(true, twins)
    frames = json.loads((moment / "mesh" / "frames" / "index.json").read_text())["frames"]
    return fit, float(np.median([k / RATE - f["t"] for k, f in zip(src, frames, strict=True)]))


def carry(cameras: dict[str, Any], fit: tuple[float, np.ndarray, np.ndarray], offset_s: float) -> dict[str, Any]:
    """``cameras.json``: the request's cameras (``request.json`` ``cameras``) in the simulator's world."""
    s, R, t = fit
    width, height = cameras["size"]
    lenses = cameras.get("focal", [cameras["K"][0][0]] * len(cameras["t"]))  # a view's own, near a photograph
    views = []
    for c2w, time_s, focal in zip(np.array(cameras["c2w"]), cameras["t"], lenses, strict=True):
        position, rotation = R.T @ (c2w[:3, 3] - t) / s, R.T @ c2w[:3, :3]
        views.append({"t": time_s + offset_s, "position": position.tolist(), "rotation": rotation.tolist(),
                      "hfov": 2 * math.atan(width / 2 / focal)})  # fmt: skip
    fitted = {"scale": float(s), "turn": R.tolist(), "shift": t.tolist()}
    return {"fit": fitted, "offset_s": offset_s, "size": [width, height], "views": views}


def convert(exr: Path) -> None:
    """The EXR file as ``.valid.png`` (the object index pass: 0 on the walk's people, 255 elsewhere) and ``.png`` (the
    picture), then removed. The picture is written last: where it exists, the view is whole."""
    import OpenEXR
    from PIL import Image

    sys.path.insert(0, str(VIDEOSCAN))
    from town import srgb

    passes = {}
    with OpenEXR.File(str(exr)) as file:
        for part in file.parts:
            passes[part.name()] = np.array(next(iter(part.channels.values())).pixels)
    colour = next(v for k, v in passes.items() if k.endswith("Combined"))
    index = next(v for k, v in passes.items() if k.endswith("Object Index"))
    index = index[..., 0] if index.ndim == 3 else index
    Image.fromarray(np.where(np.round(index) == WALKER_INDEX, 0, 255).astype(np.uint8)).save(
        exr.with_suffix(".valid.png")
    )
    Image.fromarray((srgb(colour[..., :3]) * 255).round().astype(np.uint8)).save(exr.with_suffix(".png"))
    exr.unlink()


def render(truth: Path, samples: int, frames: str | None, empty: bool = False) -> None:
    """Blender's side: ``town.py``'s square, or the ``empty`` one, from each camera of ``truth/cameras.json``."""
    sys.path.insert(0, str(VIDEOSCAN))
    import bpy
    import town
    from mathutils import Matrix

    meta = json.loads((truth / "cameras.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    figures = town.build_scene(not empty)
    for _, boxes in figures.bodies if figures else ():
        for part in boxes:
            part.pass_index = WALKER_INDEX
    town.film(scene, samples)
    bpy.context.view_layer.use_pass_object_index = True
    scene.render.resolution_x, scene.render.resolution_y = meta["size"]
    for k in town.frame_slice(frames, len(meta["views"])):
        target = truth / f"{k:04d}"
        if target.with_suffix(".png").exists():
            continue
        view = meta["views"][k]
        if figures:
            figures.pose(view["t"])
        scene.camera.data.lens = 18.0 / math.tan(view["hfov"] / 2)  # on town.py's 36 mm sensor, fitted horizontally
        axes, eye = np.array(view["rotation"]), view["position"]
        right, up, back = (
            axes[:, 0],
            -axes[:, 1],
            -axes[:, 2],
        )  # OpenCV's x right, y down, z ahead; Blender's y up, z back
        scene.camera.matrix_world = Matrix(
            [[*(float(a[i]) for a in (right, up, back)), eye[i]] for i in range(3)] + [[0, 0, 0, 1]]
        )
        town.render(scene, target.with_suffix(".exr"))
        convert(target.with_suffix(".exr"))
        print(f"truth {k} of {len(meta['views'])}", flush=True)


def blender(truth: Path, samples: int = SAMPLES, frames: str | None = None, empty: bool = False) -> None:
    """Render ``truth/cameras.json`` in Blender's own environment."""
    more = ["--samples", str(samples)] + ([f"--frames={frames}"] if frames else [])
    more += ["--empty"] if empty else []
    subprocess.run([*BLENDER, str(Path(__file__).resolve()), "--render", str(truth), *more], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="SIM MOMENT REQUEST")
    parser.add_argument("--render", type=Path, metavar="TRUTH", help="Blender's side: render TRUTH/cameras.json")
    parser.add_argument("--samples", type=int, default=SAMPLES, help="path tracer samples a pixel")
    parser.add_argument("--frames", help="A:B or A:B:STEP, a slice of the views")
    parser.add_argument("--empty", action="store_true", help="the square without its people and parked cars")
    args = parser.parse_args()
    if args.render:
        render(args.render, args.samples, args.frames, args.empty)
        return
    if len(args.paths) != 3:
        parser.error("give SIM MOMENT REQUEST")
    sim, moment, request = args.paths
    fit, offset_s = align(sim, moment)
    truth = request / "truth"
    truth.mkdir(exist_ok=True)
    cameras = json.loads((request / "request.json").read_text())["cameras"]
    (truth / "cameras.json").write_text(json.dumps(carry(cameras, fit, offset_s)))
    print(f"fit: scale {fit[0]:.3f}, walk time at video 0: {offset_s:+.2f} s", flush=True)
    blender(truth, args.samples, args.frames, args.empty)


if __name__ == "__main__":
    main()
