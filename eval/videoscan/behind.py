"""A video scan (``daycube scan-video``, docs/splat.md) of a simulated walk, against what the simulator knows:
where its cameras were, the depth of its pictures, and what a camera behind and one above the walker really
saw. The first two say whether the scan's cameras and depth are right; the views say what the scan is worth
to look at from where nobody filmed it.

The recording is ``town.py``'s: a 20 s walk through a rendered square, filmed at 5 frames a second by a phone
held at 1.5 m (``OUT/walk.mp4``), with every camera's pose and every picture's true depth in metres. Beside the
phone, two cameras look at the same moments, 38 each: one 3 m behind the walker and 2 m above the phone, one 6 m
above it looking down. Run the scan, mesh it (Open3D, from the ``mesh`` extra: ``uv sync --extra mesh``), and
score the moment it made (``MOMENT`` is its folder in the vault: ``mesh/`` and ``capture/``):

    uv run --script eval/videoscan/town.py OUT          # about 30 minutes
    uv run daycube scan-video OUT/walk.mp4
    uv run daycube mesh --date DAY
    uv run python eval/videoscan/behind.py OUT MOMENT [--views behind,above] [--pictures DIR]

``--pictures DIR`` writes, for every sixth view, the true picture beside the scan's (``behind_06.jpg``...)
and ``views.json``: the true cameras carried into the scan's world, for drawing the same views elsewhere (the
viewer). One JSON object is printed. Each keyframe is first matched to the phone picture it was cut from, by
the nearest 64 x 36 grey picture.

Two similarities carry the simulator's world onto the scan's (a scale, a turn and a shift). The path's error is
measured the usual way (``tum.py``), by the one that best carries the true camera positions onto the scan's. A
walk's positions lie nearly on a line, though, which leaves the roll about it open, and views drawn through
such a fit sit rolled. So the views, ``direction_error_deg_median`` and ``up_error_deg`` use a second fit, on
what the cameras saw: every keyframe's pixels placed in space by the true depth and camera, and by the scan's
own depth and camera, refitted three times without the worst fifth (depth edges, the far background).

``path``, from the keyframes:

- ``keyframes``: how many. ``walked_m``: the length of the true path through them.
- ``error_cm_rms`` and ``error_share_of_path``: the RMS distance of a scan camera from the true one after the
  first fit, in true metres, and as a share of ``walked_m``.
- ``metres_error``: the first fit's scale less 1 (+0.05: every distance in the scan is 5% longer than true).
- ``direction_error_deg_median``: the median angle between a camera's forward in the scan and the true one
  carried over by the second fit. ``up_error_deg``: the angle between the scan's up (+y) and the true up.
- ``surface_fit``: the second fit's ``metres_error``, the ``points`` it kept, and ``miss_cm_median``, the
  median distance in true metres between a point and its twin.

``depth``, the depth model's maps against the true ones, over the pixels where both have depth (the truth
within 50 m): the median over keyframes of each one's median of |depth - true| / true, ``error_median_as_given``
as the scan has it and ``error_median_after_one_scale`` after dividing by the second fit's scale.

One block for each of the ``--views``, the scan drawn through the second fit from each true camera of the set,
each number the mean over views; all but ``views``, ``drawn`` and ``truth_not_sky`` are over the views that draw
500 pixels or more:

- ``views``: how many were drawn. ``drawn``: the share of the picture the scan draws; ``truth_not_sky``: the
  share that is not sky in the truth, which is the most it could draw.
- ``psnr``: dB between the drawn pixels and the true picture's. ``detail``: the drawn pixels' sharpness (the
  mean change between neighbouring pixels) over the true picture's at the same pixels; 1 is as sharp.
- ``surface_error``: the median relative error of the depth of the drawn pixels, a pixel drawn where the true
  picture is sky counting 1; ``surface_right``: the share of them within 5%.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ingest.splat.anyview import Scan, View, directions
from PIL import Image
from tum import align, distances, read_odometry

Fit = tuple[float, np.ndarray, np.ndarray]  # as tum.align: s * points @ R.T + t

THUMB = (64, 36)  # px: the size at which a keyframe's picture is matched to the walk's
SAME_M = 1e-3  # a frame of the scan is a keyframe of the capture when its camera is this close (index.json's rounding)
FIT_STEP = 6  # px: the depth maps are sampled every this many pixels for the second fit
FIT_M = 30  # true depth beyond this is background, kept out of the second fit
TRIMS = 3  # refits of the second fit, each without the worst fifth of the points
DEPTH_M = 50  # depth is scored where the truth is nearer than this
MIN_DRAWN = 500  # px a view must draw to be scored
PAIR_EVERY = 6  # one view in this many is written out with --pictures
RIGHT = 0.05  # a drawn pixel's depth is right within this share


def thumbnail(picture: Image.Image) -> np.ndarray:
    """``picture`` in grey at ``THUMB``."""
    return np.asarray(picture.convert("L").resize(THUMB, Image.Resampling.BILINEAR), np.float32)


def match_frames(walk: np.ndarray, pictures: Sequence[np.ndarray]) -> list[int]:
    """For each keyframe picture ((h, w, 3) uint8), the number of the walk's picture it was cut from: the nearest
    by squared difference among ``walk``'s thumbnails (n, 36, 64). The video's coding blurs a picture and does not
    change what it shows; the keyframes are in time order, and so are their frames."""
    src = [int(np.argmin(((walk - thumbnail(Image.fromarray(p))) ** 2).mean((1, 2)))) for p in pictures]
    if any(b <= a for a, b in zip(src, src[1:], strict=False)):
        raise ValueError("the scan's keyframes do not map onto the walk's pictures in order")
    return src


def read_own_depths(moment: Path, scan: Scan) -> list[np.ndarray]:
    """Each of the scan's frames' depth map as the depth model gave it, metres along its forward: the capture's
    map of the odometry row the frame's camera is at."""
    odo = read_odometry(moment / "capture")
    cameras = np.stack([odo["x"], odo["y"], odo["z"]], 1)
    rows = [int(np.argmin(np.linalg.norm(cameras - eye, axis=1))) for eye in scan.eyes]
    if any(np.linalg.norm(cameras[k] - eye) > SAME_M for k, eye in zip(rows, scan.eyes, strict=True)):
        raise ValueError("the scan's frames are not the capture's keyframes")
    names = [moment / "capture/depth" / f"{int(odo['frame'][k]):06d}.png" for k in rows]
    return [np.asarray(Image.open(name), np.float32) / 1000.0 for name in names]


def intrinsics(hfov: float, size: Sequence[int]) -> tuple[float, float, float, float]:
    """fx, fy, cx, cy as shares of the picture, of a camera with horizontal field of view ``hfov``."""
    w, h = size
    fx = 0.5 / np.tan(hfov / 2)
    return fx, fx * w / h, 0.5, 0.5


def seen_points(
    out: Path, poses: dict, src: Sequence[int], scan: Scan, own: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """The keyframes' pixels (every ``FIT_STEP``-th, where the truth is within ``FIT_M`` and the model has depth)
    placed in space twice: by the true depth and camera, in the simulator's world, and by the model's depth and
    camera, in the scan's. Row i of one is row i of the other."""
    phone = poses["phone"]
    lens = intrinsics(phone["hfov"], phone["size"])
    in_truth, in_scan = [], []
    for j, k in enumerate(src):
        h, w = own[j].shape
        u, v = np.meshgrid((np.arange(0, w, FIT_STEP) + 0.5) / w, (np.arange(0, h, FIT_STEP) + 0.5) / h)
        true = np.load(out / "phone" / f"{k:04d}.npy")
        true_z = true[(v * true.shape[0]).astype(int), (u * true.shape[1]).astype(int)]
        own_z = own[j][(v * h).astype(int), (u * w).astype(int)]
        ok = (true_z > 0) & (true_z < FIT_M) & (own_z > 0)
        row = phone["frames"][k]
        eye, forward, up = (np.array(row[key]) for key in ("position", "forward", "up"))
        rays = directions(u, v, forward, np.cross(forward, up), up, lens)
        in_truth.append((eye + true_z[..., None] * rays)[ok])
        in_scan.append((scan.eyes[j] + own_z[..., None] * directions(u, v, *scan.camera(j)))[ok])
    return np.concatenate(in_truth), np.concatenate(in_scan)


def fit_seen(true: np.ndarray, scan: np.ndarray) -> tuple[Fit, np.ndarray]:
    """The similarity carrying the points ``true`` onto their twins ``scan``, refitted ``TRIMS`` times on the
    best four fifths, and which points that last fit used."""
    fit = align(true, scan, scale=True)
    for _ in range(TRIMS):
        miss = distances(true, scan, fit)
        keep = miss < np.percentile(miss, 80)
        fit = align(true[keep], scan[keep], scale=True)
    return fit, keep


def path_block(true_eyes: np.ndarray, true_forwards: np.ndarray, scan: Scan, fit: Fit) -> dict[str, float]:
    """The scan's cameras against the true ones: positions by their own fit, directions through ``fit``."""
    by_position = align(true_eyes, scan.eyes, scale=True)
    gap = distances(true_eyes, scan.eyes, by_position) / by_position[0]  # in true metres
    walked = float(np.linalg.norm(np.diff(true_eyes, axis=0), axis=1).sum())
    _, R, _ = fit
    turn = np.degrees(np.arccos(np.clip(((true_forwards @ R.T) * scan.forwards).sum(1), -1, 1)))
    rms = float(np.sqrt((gap**2).mean()))
    return {
        "keyframes": len(scan),
        "walked_m": round(walked, 2),
        "error_cm_rms": round(rms * 100, 1),
        "error_share_of_path": round(rms / walked, 4),
        "metres_error": round(by_position[0] - 1, 3),
        "direction_error_deg_median": round(float(np.median(turn)), 2),
        "up_error_deg": round(float(np.degrees(np.arccos(np.clip(R[1, 2], -1, 1)))), 2),
    }


def surface_block(true: np.ndarray, scan: np.ndarray, fit: Fit, keep: np.ndarray) -> dict[str, float]:
    """``fit_seen``'s fit: its scale, the points it used and how far they land from their twins."""
    miss = distances(true[keep], scan[keep], fit)
    return {
        "metres_error": round(fit[0] - 1, 3),
        "points": int(keep.sum()),
        "miss_cm_median": round(float(np.median(miss) / fit[0] * 100), 1),
    }


def depth_block(out: Path, src: Sequence[int], own: Sequence[np.ndarray], scale: float) -> dict[str, float]:
    """The depth model's maps against the true ones, which are resampled to the model's size at its pixel centres."""
    given, rescaled = [], []
    for k, depth in zip(src, own, strict=True):
        true = np.load(out / "phone" / f"{k:04d}.npy")
        rows = ((np.arange(depth.shape[0]) + 0.5) / depth.shape[0] * true.shape[0]).astype(int)
        cols = ((np.arange(depth.shape[1]) + 0.5) / depth.shape[1] * true.shape[1]).astype(int)
        true = true[rows][:, cols]
        ok = (true > 0) & (true < DEPTH_M) & (depth > 0)
        given.append(np.median(np.abs(depth[ok] - true[ok]) / true[ok]))
        rescaled.append(np.median(np.abs(depth[ok] / scale - true[ok]) / true[ok]))
    return {
        "error_median_as_given": round(float(np.median(given)), 3),
        "error_median_after_one_scale": round(float(np.median(rescaled)), 3),
        "within_m": DEPTH_M,
    }


def detail(picture: np.ndarray) -> np.ndarray:
    """How much the grey changes from a pixel to its right and below it (h - 1, w - 1): a picture's sharpness."""
    grey = picture.astype(float).mean(-1)
    return np.hypot(np.diff(grey, axis=0)[:, :-1], np.diff(grey, axis=1)[:-1])


def score_view(view: View, true: np.ndarray, true_z: np.ndarray, scale: float) -> dict[str, float]:
    """The drawn pixels of ``view`` against the true picture ``true`` (h, w, 3) and its depth ``true_z`` in metres;
    ``scale`` is the scan's metres to the truth's."""
    drawn = view.drawn
    error = ((view.picture.astype(float) - true) ** 2).mean(-1)
    inner = drawn[:-1, :-1] & drawn[1:, :-1] & drawn[:-1, 1:]
    both = drawn & (true_z > 0)
    wrong = np.ones(drawn.shape)  # a pixel drawn where the truth is sky is wrong
    wrong[both] = np.abs(view.depth / scale - true_z)[both] / true_z[both]
    return {
        "psnr": float(10 * np.log10(255**2 / error[drawn].mean())),
        "detail": float(detail(view.picture)[inner].mean() / max(detail(true)[inner].mean(), 1e-9)),
        "surface_error": float(np.median(wrong[drawn])),
        "surface_right": float((wrong[drawn] < RIGHT).mean()),
    }


def vfov(lens: dict) -> float:
    """The vertical field of view (radians) of a ``poses.json`` camera set."""
    w, h = lens["size"]
    return float(2 * np.arctan(np.tan(lens["hfov"] / 2) * h / w))


def view_block(out: Path, poses: dict, name: str, scan: Scan, fit: Fit, pictures: Path | None) -> dict[str, float]:
    """The scan drawn from each true camera of set ``name`` (carried through ``fit``), against what it rendered."""
    s, R, t = fit
    lens = poses[name]
    w, h = lens["size"]
    rows: dict[str, list[float]] = {
        key: [] for key in ("drawn", "truth_not_sky", "psnr", "detail", "surface_error", "surface_right")
    }
    for k, row in enumerate(lens["frames"]):
        eye = s * R @ np.array(row["position"]) + t
        view = scan.render(eye, R @ np.array(row["forward"]), R @ np.array(row["up"]), vfov(lens), w, h)
        true = np.asarray(Image.open(out / name / f"{k:04d}.png").convert("RGB"))
        true_z = np.load(out / name / f"{k:04d}.npy")
        rows["drawn"].append(float(view.drawn.mean()))
        rows["truth_not_sky"].append(float((true_z > 0).mean()))
        if view.drawn.sum() < MIN_DRAWN:
            continue
        for key, value in score_view(view, true, true_z, s).items():
            rows[key].append(value)
        if pictures and k % PAIR_EVERY == 0:
            pair = np.concatenate([true, view.picture], 1)
            Image.fromarray(pair).save(pictures / f"{name}_{k:02d}.jpg", quality=88)
    means = {key: round(float(np.mean(v)), 2 if key == "psnr" else 3) for key, v in rows.items() if v}
    return {"views": len(rows["drawn"]), **means}


def carried_views(poses: dict, fit: Fit) -> dict:
    """The true cameras of both view sets in the scan's world, with the fit's scale."""
    s, R, t = fit
    sets = {
        name: {
            "size": poses[name]["size"],
            "vfov_deg": float(np.degrees(vfov(poses[name]))),
            "views": [
                {
                    "position": (s * R @ np.array(v["position"]) + t).tolist(),
                    "forward": (R @ np.array(v["forward"])).tolist(),
                    "up": (R @ np.array(v["up"])).tolist(),
                }
                for v in poses[name]["frames"]
            ],
        }
        for name in ("behind", "above")
        if name in poses
    }
    return {"scale": float(s), **sets}


def measure(out: Path, moment: Path, views: Sequence[str], pictures: Path | None = None) -> dict[str, dict]:
    """The scan of ``moment`` against ``town.py``'s ``out`` (see the docstring)."""
    poses = json.loads((out / "poses.json").read_text())
    scan = Scan.load(moment)
    walk = np.stack([thumbnail(Image.open(p)) for p in sorted((out / "phone").glob("*.png"))])
    src = match_frames(walk, scan.pictures)
    own = read_own_depths(moment, scan)
    cameras = [poses["phone"]["frames"][k] for k in src]
    true_eyes = np.array([c["position"] for c in cameras])
    true_forwards = np.array([c["forward"] for c in cameras])
    true, twins = seen_points(out, poses, src, scan, own)
    fit, keep = fit_seen(true, twins)
    path = {**path_block(true_eyes, true_forwards, scan, fit), "surface_fit": surface_block(true, twins, fit, keep)}
    report = {"path": path, "depth": depth_block(out, src, own, fit[0])}
    if pictures:
        pictures.mkdir(parents=True, exist_ok=True)
        (pictures / "views.json").write_text(json.dumps(carried_views(poses, fit)))
    for name in views:
        report[name] = view_block(out, poses, name, scan, fit, pictures)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="town.py's output folder (pictures, depth, poses.json)")
    parser.add_argument("moment", type=Path, help="the scan's moment folder in the vault (mesh/, capture/)")
    parser.add_argument("--views", default="behind,above", help="the true camera sets to draw, comma-separated")
    parser.add_argument("--pictures", type=Path, help="a folder for the true and drawn pairs and views.json")
    args = parser.parse_args()
    print(json.dumps(measure(args.out, args.moment, args.views.split(","), args.pictures), indent=1))


if __name__ == "__main__":
    main()
