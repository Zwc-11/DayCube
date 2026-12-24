"""How well a video scan's cameras and depth agree, on the simulated walk (``town.py``): against the truth, keyframe by keyframe, and in
pixels at the viewer's Live stand, where a camera a degree out shows most.

    uv run --script eval/videoscan/town.py OUT          # about 30 minutes
    uv run daycube scan-video OUT/walk.mp4
    uv run python eval/videoscan/poses.py OUT MOMENT [--views behind,above]

``OUT`` and ``MOMENT`` are ``behind.py``'s, and so are the two similarities that carry the simulator's world onto the scan's: one by the
camera positions, for the path, and one by the surfaces the cameras saw, for all that is seen (``behind.fit_seen``). One JSON object is
printed:

- ``refined``: the capture's own record of how its cameras were put right (``ingest.videoscan.bundle``), or null.
- ``path``: over every keyframe of the capture, ``walked_m``, the RMS and the largest distance of a camera from the true one after the
  first fit (``error_cm_rms``, ``error_cm_max``, in true metres; ``error_share_of_path``), and the angle its whole orientation is out by after
  the second (``turn_deg_median``, ``turn_deg_max``: pitch, yaw and roll together).
- ``focal_error``: the keyframes' median focal length over the true one, less 1.
- ``depth``: ``behind.depth_block``, the settled maps as the capture has them.
- ``stand``: the scan's mesh drawn from the 81 views of the Live stand (``ingest.imagined.request``: 6 m behind the phone and 3 m over it
  when the scan is 32 m long or more). A pixel of such a view is coloured by a pixel of a keyframe (``anyview``). The simulator knows
  which place in the square that keyframe's pixel truly shows, and the stand's camera, carried into the square by the second fit, says where in the
  view that place belongs. A pixel that truly shows one of the walk's people is left out: they are not the place. ``px_median``, ``px_p75`` and ``px_p90`` are how far off, in pixels of the 832 x 480 view, over every
  ``STAND_STEP``-th pixel that is drawn; ``by_view``, the median of each view.
- with ``--views``, ``behind.py``'s block for each set of true views (dB of the drawn pixels among others).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import behind
import numpy as np
from ingest.imagined import request
from ingest.splat.anyview import Scan, directions
from ingest.splat.dataset import rotation
from tum import align, distances, read_odometry
from walkers import RATE

STAND_STEP = 4  # px: every this many pixels of a stand's view is scored, each way
NEAR_M = 0.1  # a place nearer the stand's camera than this is not in its view
PERSON_M = 0.65  # a person's pixels lie within this of their foot (an adult's stride and swinging arms), over GROUND_M
GROUND_M = 0.03


class Truth(NamedTuple):
    """The phone's camera at some of the simulator's moments."""

    eye: np.ndarray  # (n, 3) metres
    axes: np.ndarray  # (n, 3, 3) right, down and forward as columns: OpenCV's axes
    number: np.ndarray  # (n,) which of the phone's pictures


def truth_at(poses: dict, number: np.ndarray) -> Truth:
    rows = [poses["phone"]["frames"][int(k)] for k in number]
    forward, up = (np.array([r[key] for r in rows]) for key in ("forward", "up"))
    return Truth(
        np.array([r["position"] for r in rows]), np.stack([np.cross(forward, up), -up, forward], 2), np.asarray(number)
    )


def path_block(capture: Path, poses: dict, fit: behind.Fit) -> dict[str, float]:
    """Every keyframe's camera against the true one: its place by the best fit of the places, its turn through ``fit``."""
    odo = read_odometry(capture)
    true = truth_at(poses, np.rint(odo["timestamp"] * RATE))
    eyes = np.stack([odo["x"], odo["y"], odo["z"]], 1)
    by_place = align(true.eye, eyes, scale=True)
    gap = distances(true.eye, eyes, by_place) / by_place[0]
    walked = float(np.linalg.norm(np.diff(true.eye, axis=0), axis=1).sum())
    turned = rotation(np.stack([odo[q] for q in ("qx", "qy", "qz", "qw")], 1))
    cosine = (np.einsum("nij,nij->n", fit[1] @ true.axes, turned) - 1) / 2
    turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    rms = float(np.sqrt((gap**2).mean()))
    return {
        "keyframes": len(eyes),
        "walked_m": round(walked, 2),
        "error_cm_rms": round(rms * 100, 1),
        "error_cm_max": round(float(gap.max()) * 100, 1),
        "error_share_of_path": round(rms / walked, 4),
        "turn_deg_median": round(float(np.median(turn)), 2),
        "turn_deg_max": round(float(turn.max()), 2),
    }


def numbers(capture: Path, scan: Scan) -> list[int]:
    """Which of the phone's pictures each of the scan's frames is, by the time of the capture's keyframe whose camera it has
    (``behind.match_frames`` compares pictures, and takes no video that differs from the simulator's)."""
    odo = read_odometry(capture)
    cameras = np.stack([odo["x"], odo["y"], odo["z"]], 1)
    rows = [int(np.argmin(np.linalg.norm(cameras - eye, axis=1))) for eye in scan.eyes]
    return [int(round(odo["timestamp"][k] * RATE)) for k in rows]


def coordinates(scan: Scan) -> list[list[np.ndarray]]:
    """Two sets of pictures for ``scan`` in which a pixel is not a colour but says which one it is: the frame's number, then its
    column (the first set) or its row (the second) in two bytes. Drawn like the scan's own, they tell what each pixel of a view is
    made of."""
    out: list[list[np.ndarray]] = [[], []]
    for j, picture in enumerate(scan.pictures):
        h, w = picture.shape[:2]
        for number, held in zip(np.meshgrid(np.arange(w), np.arange(h)), out, strict=True):
            held.append(np.stack([np.full((h, w), j), number // 256, number % 256], -1).astype(np.uint8))
    return out


def on_people(places: np.ndarray, moment: dict) -> np.ndarray:
    """Which of the ``places`` (n, 3; the simulator's metres) are on one of the people that stand or walk in the square at ``moment``
    (``walkers.json``'s): they are not the place, and a scan is made without them."""
    out = np.zeros(len(places), bool)
    for person in (thing for thing in moment["things"] if thing["kind"] == "person"):
        foot, height = np.array(person["foot"]), person["height"]
        near = np.hypot(*(places[:, :2] - foot[:2]).T) < PERSON_M
        out |= near & (places[:, 2] < height + GROUND_M) & (places[:, 2] > GROUND_M)
    return out


class Shown(NamedTuple):
    """What the keyframes truly show: their cameras, their depth and the people in them."""

    camera: Truth
    depth: np.ndarray  # (n, h, w) metres along the camera's forward, 0 where there is only sky
    lens: tuple[float, float, float, float]  # fx, fy, cx, cy as shares of the picture
    people: list[dict]  # ``walkers.json``'s frame of each


def misses(scan: Scan, sets: list[list[np.ndarray]], shown: Shown, fit: behind.Fit, eye: np.ndarray, target: np.ndarray,
           vfov: float, size: tuple[int, int]) -> np.ndarray:  # fmt: skip
    """How far (px of a view of ``size``) each ``STAND_STEP``-th pixel that ``scan`` draws from ``eye`` toward ``target`` lies from where
    the place it shows belongs. ``sets`` is ``coordinates(scan)``."""
    s, R, t = fit
    width, height = size
    own, parts = scan.pictures, []
    for scan.pictures in sets:
        parts.append(scan.render(eye, target - eye, request.UP, vfov, width // STAND_STEP, height // STAND_STEP))
    scan.pictures = own
    drawn = parts[0].drawn
    frame = parts[0].picture[drawn][:, 0].astype(int)
    col, row = (p.picture[drawn][:, 1].astype(int) * 256 + p.picture[drawn][:, 2] for p in parts)
    (ph, pw), (dh, dw) = own[0].shape[:2], shown.depth.shape[1:]
    u, v = (col + 0.5) / pw, (row + 0.5) / ph
    z = shown.depth[frame, (v * dh).astype(int), (u * dw).astype(int)]
    axes = shown.camera.axes[frame]
    place = shown.camera.eye[frame] + z[:, None] * directions(
        u, v, axes[..., 2], axes[..., 0], -axes[..., 1], shown.lens
    )
    ok = z > 0
    for j, moment in enumerate(shown.people):
        ok[frame == j] &= ~on_people(place[frame == j], moment)
    seen = s * place @ R.T + t - eye  # in the scan's world, from the stand
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, request.UP) / np.linalg.norm(np.cross(forward, request.UP))
    ahead = seen @ forward
    ok &= ahead > NEAR_M
    focal = 0.5 * height / math.tan(vfov / 2)
    x = width / 2 + focal * (seen @ right)[ok] / ahead[ok]
    y = height / 2 - focal * (seen @ np.cross(right, forward))[ok] / ahead[ok]
    rows, cols = np.nonzero(drawn)
    return np.hypot(x - (cols[ok] + 0.5) * STAND_STEP, y - (rows[ok] + 0.5) * STAND_STEP)


def stand_block(moment: Path, scan: Scan, shown: Shown, fit: behind.Fit) -> dict:
    """The scan from the Live stand, against where each pixel it is made of belongs (the module's docstring)."""
    cameras = json.loads((moment / "splat" / "cameras.json").read_text())
    unit_m = request.stand_unit(json.loads((moment / "scene.json").read_text())["mesh"]["bounds"])
    vfov = math.radians(min(request.FOV_MAX_DEG, cameras["fov_long_deg"]))
    sets = coordinates(scan)
    views = [
        misses(scan, sets, shown, fit, eye, target, vfov, request.SIZE)
        for eye, target in zip(*request.stands(cameras, unit_m), strict=True)
    ]
    px = np.concatenate(views)
    return {
        "views": len(views),
        "unit_m": round(unit_m, 2),
        "pixels": len(px),
        **{
            name: round(float(np.percentile(px, q)), 2)
            for name, q in (("px_median", 50), ("px_p75", 75), ("px_p90", 90))
        },
        "by_view": [round(float(np.median(m)), 1) if len(m) else None for m in views],
    }


def measure(out: Path, moment: Path, views: list[str]) -> dict:
    """The scan of ``moment`` against ``town.py``'s ``out`` (see the docstring)."""
    poses = json.loads((out / "poses.json").read_text())
    scan = Scan.load(moment)
    src, own = numbers(moment / "capture", scan), behind.read_own_depths(moment, scan)
    fit, _ = behind.fit_seen(*behind.seen_points(out, poses, src, scan, own))
    lens = behind.intrinsics(poses["phone"]["hfov"], poses["phone"]["size"])
    people = json.loads((out / "walkers.json").read_text())["frames"]
    depth = np.stack([np.load(out / "phone" / f"{k:04d}.npy") for k in src])
    shown = Shown(truth_at(poses, np.array(src)), depth, lens, [people[k] for k in src])
    made = json.loads((moment / "capture" / "capture.json").read_text())
    return {
        "refined": made.get("refined"),
        "path": path_block(moment / "capture", poses, fit),
        "focal_error": round(float(np.median(scan.intrinsics[:, 0]) / lens[0] - 1), 4),
        "depth": behind.depth_block(out, src, own, fit[0]),
        "mesh_triangles": json.loads((moment / "scene.json").read_text())["mesh"].get("triangles"),
        "stand": stand_block(moment, scan, shown, fit),
        **{name: behind.view_block(out, poses, name, scan, fit, None) for name in views},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="town.py's output folder (pictures, depth, poses.json)")
    parser.add_argument("moment", type=Path, help="the scan's moment folder in the vault (mesh/, capture/, splat/)")
    parser.add_argument("--views", default="", help="behind.py's sets to draw too, comma-separated: behind,above")
    args = parser.parse_args()
    print(json.dumps(measure(args.out, args.moment, [v for v in args.views.split(",") if v])))


if __name__ == "__main__":
    main()
