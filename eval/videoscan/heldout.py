"""How good a trained splat is where it was not trained: at the pictures its training held out, and at the Live stand's cameras,
against what the simulated walk (``town.py``) truly shows there. No GPU: the splat is drawn on the processor by ``raster.c``, Brush
0.3.0's own drawing rule in C, compiled with ``gcc`` as the script starts.

    uv run python eval/videoscan/heldout.py SETS RESULTS --sim SIM [--live REQUEST] [--every N] [--support N] [--pictures DIR]

``SETS`` holds the training sets (``splat.dataset.build``, ``splat.dense.add``), one folder each: ``transforms.json``, the held-out
frames (``transforms_val.json``, or every ``eval_every``-th of the set's), ``images/`` and ``masks/``; and beside each folder a
``<name>.json``: ``eval_every`` and, for a scan of the simulated walk, ``truth`` (``carry``: how the simulator's world lies on the
scan's). ``RESULTS`` holds what was trained on them, in folders of the same names: ``splat.ply`` (Brush's export) or
``scene.splat`` (the viewer's), ``metrics.json`` where the trainer left its own score and ``eval_<step>/`` its own renders of the
held-out pictures. ``SIM``
is ``town.py``'s output and ``REQUEST`` an imagine request of its walk with its truth rendered (``eval/imagined/truth.py``): the 81
cameras of the Live stand, behind and above the phone. One JSON object is printed, a block for each result:

- ``trainer``: its own ``psnr`` and ``ssim`` (``metrics.json``), and ``psnr_people_free`` of its own renders
  (``splat.dataset.people_free_psnr``): what is left of the score where the splat itself is not there, and what to check this
  script's by. ``splats``: how many.
- ``held_out``: the held-out pictures of the training set, each at the camera the scan gave it: what the trainer scores. ``psnr``
  and ``ssim`` count every pixel, the people in the pictures too, who are error against a place trained without them;
  ``psnr_people_free`` leaves out what the set's masks do.
- ``held_out_truth``: the same views against the simulator's own render of that moment (not the compressed video), without the
  pixels where its people truly stand (``present.people_seen``).
- ``live``: the ``--live`` cameras carried from the simulator into the scan's world, against the truth without its people: ``psnr``
  and ``ssim`` of the whole view, ``psnr_seen`` over the pixels that the request drew from real frames and ``psnr_unseen`` over the
  rest (the request's ``mask.npy``), ``covered`` the share of the view the splat fills by more than half.

PSNRs of ``held_out*`` are the mean over the views of each view's, as the splatting papers and Brush have it; those of ``live`` are of
all the views' pixels as one, as request 82 measured the painter's. ``--support N`` scores each splat a second time (``name+support``)
without the splats that fewer than N of the training pictures show (``SHOWN``): whether leaving them out of the export would help.
``--every N`` takes every N-th Live view of those whose truth is there. ``--pictures DIR`` writes each view drawn (``<name>/live_0000.png``), beside
``truth_0000.png`` and ``valid_0000.png`` once, for a score that needs a network (LPIPS).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "services/ingest"))

from ingest.splat import dataset, export  # noqa: E402

SHOWN = (
    0.05  # a training picture shows a splat that gives some pixel at least this much of its light. Chosen, not measured
)
HALF = 0.5  # a pixel is covered where the splat takes more than this of the light
MOST_DEGREE = 3  # ``raster.c``'s spherical harmonics
SSIM_WINDOW, SSIM_SIGMA = 11, 1.5  # as Brush's (``crates/brush-train/src/ssim.rs``) and the SSIM paper's
C1, C2 = 0.01**2, 0.03**2
LOOK_M = 5.0  # how far from a camera its turn is weighed against its place: about where the walk's surfaces are. Chosen, not measured
ROUNDS = 20  # of the similarity's fit, whose own scale is in what it fits; it stands still after a few


@dataclass(frozen=True)
class Splats:
    centre: np.ndarray  # (n, 3) world metres
    scale: np.ndarray  # (n, 3) linear
    rotation: np.ndarray  # (n, 4) w x y z
    opacity: np.ndarray  # (n,) 0 to 1
    harmonics: np.ndarray  # (n, (degree + 1) ** 2, 3)

    def __len__(self) -> int:
        return len(self.centre)

    @property
    def degree(self) -> int:
        return round(self.harmonics.shape[1] ** 0.5) - 1

    def only(self, keep: np.ndarray) -> Splats:
        return Splats(*(getattr(self, k)[keep] for k in ("centre", "scale", "rotation", "opacity", "harmonics")))


class Camera(NamedTuple):
    c2w: np.ndarray  # (4, 4) camera to world, OpenCV axes: x right, y down, z ahead
    lens: tuple[float, float, float, float]  # fx, fy, cx, cy in px, the centre counted from the picture's corner
    size: tuple[int, int]  # width, height


def read_splats(path: Path) -> Splats:
    """A trained splat: Brush's PLY (all its harmonics) or the viewer's ``.splat`` (its base colour)."""
    if path.suffix == ".splat":
        r = np.frombuffer(path.read_bytes(), export.RECORD)
        base = (r["rgba"][:, None, :3] / 255.0 - 0.5) / export.SH_C0
        found = (
            r["position"],
            r["scale"],
            (r["rotation"].astype(np.float32) - 128) / 128,
            r["rgba"][:, 3] / 255.0,
            base,
        )
    else:
        v = export.read_ply(path)
        columns = lambda *names: np.stack([v[k] for k in names], 1)  # noqa: E731
        rest = sum(name.startswith("f_rest_") for name in v.dtype.names)
        harmonics = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
        if rest:  # channel by channel, as the 3D Gaussian splatting authors' own files are
            more = columns(*(f"f_rest_{k}" for k in range(rest))).reshape(len(v), 3, rest // 3).transpose(0, 2, 1)
            harmonics = np.concatenate([harmonics, more], 1)
        found = (columns("x", "y", "z"), np.exp(columns("scale_0", "scale_1", "scale_2")),
                 columns("rot_0", "rot_1", "rot_2", "rot_3"), 1 / (1 + np.exp(-v["opacity"].astype(np.float64))), harmonics)  # fmt: skip
    splats = Splats(*(np.ascontiguousarray(a, np.float32) for a in found))
    if not 0 <= splats.degree <= MOST_DEGREE or splats.harmonics.shape[1] != (splats.degree + 1) ** 2:
        raise ValueError(
            f"{path.name}: {splats.harmonics.shape[1]} coefficients a colour are no degree up to {MOST_DEGREE}"
        )
    return splats


@cache
def rasteriser() -> ctypes.CDLL:
    """``raster.c``, compiled for this machine into a folder that goes with the process."""
    folder = tempfile.TemporaryDirectory()
    target = Path(folder.name) / "raster.so"
    flags = ["-O3", "-march=native", "-fno-math-errno", "-shared", "-fPIC"]
    subprocess.run(["gcc", *flags, "-o", str(target), str(HERE / "raster.c"), "-lm"], check=True)
    library = ctypes.CDLL(str(target))
    library.folder = folder  # type: ignore[attr-defined]  # kept as long as the library is
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    library.draw.argtypes = [ctypes.c_long, floats, floats, floats, floats, floats, ctypes.c_int, floats, floats, ctypes.c_int,
                             ctypes.c_int, floats, floats, ctypes.c_void_p]  # fmt: skip
    library.draw.restype = ctypes.c_long
    return library


def draw(splats: Splats, camera: Camera, weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The picture of ``splats`` from ``camera`` over black (h, w, 3; 0 to 1) and how much of the light they take (h, w).
    ``weight`` (n, float32), where given, is raised to the most each splat gives a pixel."""
    w, h = camera.size
    rgb, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    w2c = np.ascontiguousarray(np.linalg.inv(camera.c2w)[:3], np.float32)
    arrays = (splats.centre, splats.scale, splats.rotation, splats.opacity, splats.harmonics)
    done = rasteriser().draw(
        len(splats), *(np.ascontiguousarray(a, np.float32) for a in arrays), splats.degree, w2c,
        np.array(camera.lens, np.float32), w, h, rgb, alpha, None if weight is None else weight.ctypes.data,
    )  # fmt: skip
    if done < 0:
        raise MemoryError("no room to draw the splats")
    return np.clip(rgb, 0, 1), alpha


def camera_of(frame: dict) -> Camera:
    """The camera of a frame of ``transforms.json`` as Brush reads it."""
    lens = (frame["fl_x"], frame["fl_y"], frame["cx"], frame["cy"])
    return Camera(np.array(frame["transform_matrix"], np.float64) @ dataset.MIRROR, lens, (frame["w"], frame["h"]))


def split(folder: Path, eval_every: int) -> tuple[list[dict], list[dict]]:
    """The frames of the training set ``folder`` that Brush trains on, and those it holds out."""
    frames = dataset.trained_frames(folder)
    if (folder / dataset.HELD_OUT).is_file():
        return frames, json.loads((folder / dataset.HELD_OUT).read_text(encoding="utf-8"))["frames"]
    return [f for k, f in enumerate(frames) if k % eval_every], frames[::eval_every]


# Scores.


def psnr(error: float) -> float:
    return float(10 * np.log10(1 / max(error, 1e-12)))


def squared(drawn: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Each pixel's squared error (h, w), the mean of its three colours."""
    return ((drawn.astype(np.float64) - true) ** 2).mean(-1)


def ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The structural similarity of two pictures (h, w, 3; 0 to 1) at each pixel, the mean of its colours, by Brush's own rule."""
    k = np.exp(-((np.arange(SSIM_WINDOW) - SSIM_WINDOW // 2) ** 2) / (2 * SSIM_SIGMA**2))
    k /= k.sum()

    def blur(x: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            pad = [(SSIM_WINDOW // 2,) * 2 if i == axis else (0, 0) for i in range(3)]
            grown = np.pad(x, pad)
            x = sum(k[i] * np.take(grown, np.arange(i, i + x.shape[axis]), axis) for i in range(SSIM_WINDOW))
        return x

    a, b = a.astype(np.float64), b.astype(np.float64)
    ma, mb = blur(a), blur(b)
    va, vb, both = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    found = ((2 * ma * mb + C1) * (2 * both + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))
    return found.mean(-1)


def ssim_over(drawn: np.ndarray, true: np.ndarray, where: np.ndarray) -> float:
    """The mean similarity over the pixels ``where``; what lies outside them is the same in both pictures."""
    return float(ssim(np.where(where[..., None], drawn, true), true)[where].mean())


def picture(path: Path, size: tuple[int, int]) -> np.ndarray:
    return dataset.read_picture(path, size) / 255.0


def held_out(splats: Splats, folder: Path, frames: list[dict]) -> dict[str, float]:
    """The held-out pictures of the training set ``folder``, as the trainer scores them (the module's docstring)."""
    whole, free, alike = [], [], []
    for frame in frames:
        camera = camera_of(frame)
        true = picture(folder / frame["file_path"], camera.size)
        drawn = np.round(draw(splats, camera)[0] * 255) / 255  # Brush scores what 8 bits hold
        error = squared(drawn, true)
        mask = folder / dataset.MASKS / f"{Path(frame['file_path']).stem}.png"
        seen = picture(mask, camera.size)[..., 0] > HALF if mask.is_file() else np.ones(error.shape, bool)
        whole.append(psnr(error.mean()))
        free.append(psnr(error[seen].mean()))
        alike.append(float(ssim(drawn, true).mean()))
    return {"views": len(frames), "psnr": mean(whole), "psnr_people_free": mean(free), "ssim": mean(alike, 3)}


def held_out_truth(splats: Splats, frames: list[dict], sim: Path, first_s: float) -> dict[str, float]:
    """The same views against the simulator's own pictures, its people left out. ``first_s``: the walk's second at the set's 0."""
    sys.path.insert(0, str(HERE))
    from present import people_seen, render_frame

    poses = json.loads((sim / "poses.json").read_text())["phone"]["frames"]
    found, alike = [], []
    for frame in frames:
        camera = camera_of(frame)
        i = render_frame(frame["t"] + first_s, poses)
        true = picture(sim / "phone" / f"{i:04d}.png", camera.size)
        place = people_seen(sim, poses, i, camera.size) == 0
        drawn = draw(splats, camera)[0]
        found.append(psnr(squared(drawn, true)[place].mean()))
        alike.append(ssim_over(drawn, true, place))
    return {"views": len(frames), "psnr": mean(found), "ssim": mean(alike, 3)}


def live_cameras(request: Path, truth: dict) -> list[Camera]:
    """The cameras whose truth ``eval/imagined/truth.py`` rendered for ``request``, in the world of the scan that ``truth``
    (``carry``) carries the simulator's onto."""
    listed = json.loads((request / "truth" / "cameras.json").read_text())
    s, R, t = truth["scale"], np.array(truth["turn"]), np.array(truth["shift"])
    w, h = listed["size"]
    cameras = []
    for view in listed["views"]:
        focal = w / 2 / np.tan(view["hfov"] / 2)
        c2w = np.eye(4)
        c2w[:3, :3] = R @ np.array(view["rotation"])
        c2w[:3, 3] = s * R @ np.array(view["position"]) + t
        cameras.append(Camera(c2w, (focal, focal, w / 2, h / 2), (w, h)))
    return cameras


def live(splats: Splats, request: Path, truth: dict, every: int, pictures: Path | None, name: str) -> dict[str, float]:
    """The Live stand's views against their truth (the module's docstring)."""
    filled = np.load(request / "mask.npy", mmap_mode="r")
    sums = {"psnr": [0.0, 0], "psnr_seen": [0.0, 0], "psnr_unseen": [0.0, 0]}
    alike, covered = [], []
    cameras = enumerate(live_cameras(request, truth))
    views = [(k, camera) for k, camera in cameras if (request / "truth" / f"{k:04d}.png").is_file()][::every]
    for k, camera in views:
        paths = {"truth": request / "truth" / f"{k:04d}.png", "valid": request / "truth" / f"{k:04d}.valid.png"}
        true, place = picture(paths["truth"], camera.size), picture(paths["valid"], camera.size)[..., 0] > HALF
        drawn, alpha = draw(splats, camera)
        error = squared(drawn, true)
        hole = np.asarray(filled[k]) > 0
        for key, where in (("psnr", place), ("psnr_seen", place & ~hole), ("psnr_unseen", place & hole)):
            sums[key][0] += float(error[where].sum())
            sums[key][1] += int(where.sum())
        alike.append(ssim_over(drawn, true, place))
        covered.append(float((alpha > HALF).mean()))
        if pictures is not None:
            save(pictures / name / f"live_{k:04d}.png", drawn)
            for kind, path in paths.items():
                (pictures / f"{kind}_{k:04d}.png").write_bytes(path.read_bytes())
    scores = {key: round(psnr(total / max(count, 1)), 2) for key, (total, count) in sums.items()}
    return {"views": len(views), **scores, "ssim": mean(alike, 3), "covered": mean(covered, 3)}


def mean(values: list[float], digits: int = 2) -> float:
    return round(float(np.mean(values)), digits)


def save(path: Path, drawn: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(drawn * 255).astype(np.uint8)).save(path)


def supported(splats: Splats, frames: list[dict], least: int) -> np.ndarray:
    """Which splats at least ``least`` of the training pictures ``frames`` show (``SHOWN``)."""
    count = np.zeros(len(splats), int)
    for frame in frames:
        weight = np.zeros(len(splats), np.float32)
        draw(splats, camera_of(frame), weight)
        count += weight >= SHOWN
    return count >= least


# The simulator's world on the scan's.


def carry(sim: Path, moment: Path) -> dict:
    """The ``truth`` of a training set made from the scan ``moment`` of the walk ``sim``: the similarity that carries the simulator's
    world onto the scan's (``scale``, ``turn``, ``shift``) and ``first_s``, the walk's second at the set's 0 (its first keyframe's).

    The similarity is the one that best lays the true cameras on the scan's keyframes, where each stands and which way it looks (a point
    ``LOOK_M`` along each of its axes): a trained splat stands where its cameras say. ``behind.py`` fits the depth maps' points
    instead, which is right for a mesh made of them; on the refined scan of the walk that fit is 4 px off for every camera."""
    sys.path[:0] = [str(HERE), str(HERE.parent / "imagined")]
    from place_true import true_camera
    from truth import align as laid
    from tum import align
    from walkers import RATE

    _, first_s = laid(
        sim, moment
    )  # the walk's second at the 0 of the mesh's frames, their first keyframe, as the set's
    capture = moment / "capture"
    odo = dataset.read_odometry(capture, *json.loads((capture / "capture.json").read_text())["video"])
    frames = json.loads((sim / "poses.json").read_text())["phone"]["frames"]
    true = np.stack([true_camera(frames[round((t + first_s) * RATE)]) for t in odo.t.tolist()])
    found = odo.c2w @ dataset.MIRROR

    def stood(c2w: np.ndarray, metre: float) -> np.ndarray:
        eyes = c2w[:, :3, 3]
        return np.concatenate([eyes, *(eyes + LOOK_M * metre * c2w[:, :3, k] for k in range(3))])

    s = 1.0
    for _ in range(ROUNDS):
        s, R, t = align(stood(true, 1.0), stood(found, s), scale=True)
    return {"scale": float(s), "turn": R.tolist(), "shift": t.tolist(), "first_s": first_s}


# All of it.


def trainers(folder: Path, result: Path) -> dict[str, float | None]:
    """The trainer's own score of the set ``folder``, from what it left in ``result`` (the module's docstring)."""
    note = result / "metrics.json"
    said = json.loads(note.read_text(encoding="utf-8-sig")) if note.is_file() else {}
    renders = max(result.glob("eval_*"), key=lambda p: int(p.name[5:]), default=None)
    free = dataset.people_free_psnr(folder, renders) if renders is not None else None
    return {k: said.get(k) for k in ("psnr", "ssim", "seconds", "steps")} | {"psnr_people_free": free}


def measure(splats: Splats, folder: Path, about: dict, args: argparse.Namespace, name: str) -> dict[str, dict | int]:
    """One splat's blocks (the module's docstring), but the trainer's own. ``about``: the set's ``<name>.json``."""
    _, held = split(folder, about["eval_every"])
    out: dict[str, dict | int] = {"splats": len(splats), "held_out": held_out(splats, folder, held)}
    if args.sim is not None and "truth" in about:
        out["held_out_truth"] = held_out_truth(splats, held, args.sim, about["truth"]["first_s"])
        if args.live is not None:
            out["live"] = live(splats, args.live, about["truth"], args.every, args.pictures, name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", type=Path, help="the training sets, a folder each")
    parser.add_argument("results", type=Path, help="what was trained on them, in folders of the same names")
    parser.add_argument("--sim", type=Path, help="town.py's output: phone/, poses.json")
    parser.add_argument("--live", type=Path, metavar="REQUEST", help="an imagine request of the walk, with its truth/")
    parser.add_argument("--every", type=int, default=1, help="take every N-th Live view")
    parser.add_argument("--support", type=int, metavar="N", help="also score without the splats under N pictures show")
    parser.add_argument("--pictures", type=Path, help="write the Live views drawn, the truth and where it is the place")
    args = parser.parse_args()
    report = {}
    for result in sorted(p for p in args.results.iterdir() if (args.sets / p.name).is_dir()):
        name, folder = result.name, args.sets / result.name
        about = json.loads((args.sets / f"{name}.json").read_text(encoding="utf-8"))
        report[name] = {"trainer": trainers(folder, result)}
        path = next((result / file for file in ("splat.ply", "scene.splat") if (result / file).is_file()), None)
        if path is not None:
            splats = read_splats(path)
            report[name] |= measure(splats, folder, about, args, name)
            if args.support:
                kept = splats.only(supported(splats, split(folder, about["eval_every"])[0], args.support))
                report[f"{name}+support"] = measure(kept, folder, about, args, f"{name}+support")
        print(f"{name}: {json.dumps(report[name])}", file=sys.stderr, flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
