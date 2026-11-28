"""A video scan (``daycube scan-video``, docs/splat.md) against a recording whose camera path and depth
were measured, in metres: nothing is scaled to fit unless the name says so.

The recording is the TUM RGB-D benchmark's ``freiburg3_long_office_household`` (Sturm et al., IROS 2012;
CC BY 4.0): a hand-held Kinect carried around two office desks for 87 s, with the camera's path from a
motion capture system and a depth map from the Kinect (16-bit PNGs, 5000 units a metre). Not in the
repository (``curl -LO https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz``).
The video is its colour pictures at 30 frames a second, so frame n of the video is line n of ``rgb.txt``;
run in the sequence's folder (the glob sorts by name, which is by time):

    ffmpeg -framerate 30 -pattern_type glob -i 'rgb/*.png' -c:v libx264 -crf 14 -pix_fmt yuv420p tum.mp4
    uv run daycube scan-video tum.mp4
    uv run python eval/videoscan/tum.py CAPTURE TUM_SEQUENCE_DIR

``CAPTURE`` is the scan's ``moments/<id>/capture`` folder in the vault (``odometry.csv``, ``depth/`` and
``confidence/``). One JSON object is printed, from the capture's keyframes:

- ``path_m``: the length of the motion capture's path through them.
- ``metres_scale_error_pct``: how far off the capture's metre is, from the scale a similarity fit of its
  camera positions onto the motion capture's finds (+10: every distance in the capture is 10% longer than the
  true one).
- ``ate_rmse_m_scale_fitted``: the camera positions' RMS distance from the motion capture's after that
  similarity fit (the shape of the path); ``ate_rmse_m_own_metres`` and ``ate_max_m_own_metres`` after a
  rotation and a shift only (the path in the capture's own metres).
- ``up_error_deg``: the angle between the capture's up (+y) and the motion capture's (+z).
- ``rot_median_deg``: the median angle between each camera's orientation, carried into the motion
  capture's frame by that fit's rotation, and the motion capture's.
- ``depth_bias_pct``, ``depth_absrel_pct``, ``depth_within_5pct``: the capture's depth against the Kinect's,
  in metres and unscaled, over the pixels both have and the capture trusts (confidence 1 or 2): the median
  of (capture - Kinect) / Kinect, the mean of its absolute value, and the share of pixels within 5%.
- ``focal_px``: the median focal length in the capture, at the video's 640 px width (the benchmark's
  calibration of the colour camera: 535.4).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "services/ingest"))

from ingest.splat.dataset import read_maps, rotation  # noqa: E402

FRAME_RATE = 30  # the video's frames a second
DEPTH_PER_M = 5000.0  # the Kinect's PNGs
PAIR_S = 0.03  # a Kinect map further in time than this from a keyframe's picture is not its depth


def table(path: Path) -> tuple[np.ndarray, list[list[str]]]:
    """A benchmark file's lines, split, without its ``#`` comments, and their first column: the time."""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return np.array([float(r[0]) for r in rows]), rows


def nearest(times: np.ndarray, at: np.ndarray) -> np.ndarray:
    """For each time in ``at``, the index of the nearest of the ascending ``times``."""
    i = np.searchsorted(times, at).clip(1, len(times) - 1)
    return np.where(np.abs(times[i - 1] - at) < np.abs(times[i] - at), i - 1, i)


def read_odometry(capture: Path) -> dict[str, np.ndarray]:
    """``odometry.csv``'s columns by their names (``timestamp``, ``frame``, ``x``, ..., ``fx``...)."""
    with (capture / "odometry.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    return dict(
        zip((name.strip() for name in rows[0]), np.array([r for r in rows[1:] if r], np.float64).T, strict=True)
    )


def align(src: np.ndarray, dst: np.ndarray, *, scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama's fit: s, R, t with ``s * src @ R.T + t`` nearest ``dst`` (points as rows); s is 1 without
    ``scale``, the fit of a rotation and a shift alone."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a**2).sum(1).mean()) if scale else 1.0
    return s, R, md - s * R @ ms


def distances(src: np.ndarray, dst: np.ndarray, fit: tuple[float, np.ndarray, np.ndarray]) -> np.ndarray:
    """How far each of ``src``'s points lands from the matching one of ``dst`` after ``fit``."""
    s, R, t = fit
    return np.linalg.norm(s * src @ R.T + t - dst, axis=1)


def resized(maps: np.ndarray, h: int, w: int) -> np.ndarray:
    """``maps`` (n, H, W) at (n, h, w) by nearest neighbour: output pixel i is source pixel floor(i * H / h)."""
    return maps[:, np.arange(h) * maps.shape[1] // h][:, :, np.arange(w) * maps.shape[2] // w]


def depth_errors(capture: Path, sequence: Path, odo: dict[str, np.ndarray], when: np.ndarray) -> np.ndarray:
    """(capture - Kinect) / Kinect, in metres, for every pixel of every keyframe that has a Kinect map
    (within ``PAIR_S`` of the picture's time ``when``) where both have depth and the capture trusts it."""
    dep_t, dep_rows = table(sequence / "depth.txt")
    pair = nearest(dep_t, when)
    keep = np.flatnonzero(np.abs(dep_t[pair] - when) <= PAIR_S)
    if not len(keep):
        raise ValueError(f"no keyframe has a Kinect depth map within {PAIR_S} s of its picture")
    names = [f"{int(odo['frame'][k]):06d}.png" for k in keep]  # the capture's maps are named by frame
    mine = read_maps([capture / "depth" / n for n in names], "gray16le", "<u2")  # millimetres
    sure = read_maps([capture / "confidence" / n for n in names], "gray", "u1")
    kinect = read_maps([sequence / dep_rows[pair[k]][1] for k in keep], "gray16le", "<u2")
    kinect = resized(kinect, *mine.shape[1:])
    ok = (kinect > 0) & (mine > 0) & (sure >= 1)
    truth = kinect[ok] / DEPTH_PER_M
    return (mine[ok] / 1000.0 - truth) / truth


def measure(capture: Path, sequence: Path) -> dict[str, float]:
    """The capture's cameras and depth against the sequence's motion capture and Kinect (see the docstring)."""
    odo = read_odometry(capture)
    frames = np.round(odo["timestamp"] * FRAME_RATE).astype(int)
    rgb_t, _ = table(sequence / "rgb.txt")
    gt_t, gt_rows = table(sequence / "groundtruth.txt")
    when = rgb_t[frames]
    truth = np.array([[float(x) for x in gt_rows[i][1:8]] for i in nearest(gt_t, when)])  # x y z, qx qy qz qw
    cameras = np.stack([odo["x"], odo["y"], odo["z"]], 1)
    scaled = align(cameras, truth[:, :3], scale=True)
    s, R, _ = scaled
    own = align(cameras, truth[:, :3], scale=False)
    fitted, rigid = distances(cameras, truth[:, :3], scaled), distances(cameras, truth[:, :3], own)
    turned = (R @ rotation(np.stack([odo[q] for q in ("qx", "qy", "qz", "qw")], 1))).transpose(0, 2, 1)
    d = turned @ rotation(truth[:, 3:7])
    rot = np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    up = np.degrees(np.arccos(np.clip((R @ np.array([0.0, 1.0, 0.0]))[2], -1, 1)))
    rel = depth_errors(capture, sequence, odo, when)
    return {
        "frames": len(frames),
        "path_m": round(float(np.linalg.norm(np.diff(truth[:, :3], axis=0), axis=1).sum()), 2),
        "metres_scale_error_pct": round(100 * (1 / s - 1), 1),
        "ate_rmse_m_scale_fitted": round(float(np.sqrt((fitted**2).mean())), 4),
        "ate_rmse_m_own_metres": round(float(np.sqrt((rigid**2).mean())), 4),
        "ate_max_m_own_metres": round(float(rigid.max()), 3),
        "up_error_deg": round(float(up), 1),
        "rot_median_deg": round(float(np.median(rot)), 2),
        "depth_bias_pct": round(float(100 * np.median(rel)), 1),
        "depth_absrel_pct": round(float(100 * np.abs(rel).mean()), 1),
        "depth_within_5pct": round(float((np.abs(rel) < 0.05).mean()), 3),
        "focal_px": round(float(np.median(odo["fx"])), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="the scan's capture folder")
    parser.add_argument(
        "sequence", type=Path, help="the TUM RGB-D sequence's folder (rgb.txt, groundtruth.txt, depth/)"
    )
    args = parser.parse_args()
    print(json.dumps(measure(args.capture, args.sequence)))


if __name__ == "__main__":
    main()
