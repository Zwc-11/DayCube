"""A video scan (``daycube scan-video``, docs/splat.md) against the cameras COLMAP found for the pictures
the video was made from. COLMAP has no metres, so a similarity (rotation, shift and scale) is fitted to the
capture's camera positions before they are compared: this measures the shape of the path and the turn of
the cameras, not the capture's metres or its depth.

The video is the image folder's pictures, sorted by name, at 10 frames a second (the Tanks and Temples
Truck's 251 photos make a 25 s video), so frame n of the video is the n-th name in the folder. The encoder
needs an even size, which the scale makes of a picture with an odd one (979 x 546 becomes 978 x 546). Run
in the folder that holds ``images/``:

    ffmpeg -framerate 10 -pattern_type glob -i 'images/*.jpg' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' \\
        -c:v libx264 -crf 14 -pix_fmt yuv420p truck.mp4
    uv run daycube scan-video truck.mp4
    uv run python eval/videoscan/colmap.py CAPTURE SPARSE_DIR IMAGES_DIR 10

``CAPTURE`` is the scan's ``moments/<id>/capture`` folder in the vault; ``SPARSE_DIR`` holds COLMAP's
``cameras.bin`` and ``images.bin``; ``IMAGES_DIR`` holds only the pictures; the last argument is the
video's frames a second. One JSON object is printed, from the keyframes COLMAP registered:

- ``frames``: how many.
- ``ate_rmse_pct_of_path`` and ``ate_max_pct_of_path``: the RMS and the largest distance of a camera
  position from COLMAP's after the fit, as a percentage of the length of COLMAP's path through them.
- ``rotation_error_deg_mean`` and ``rotation_error_deg_max``: the angle between a camera's orientation,
  carried into COLMAP's frame by the fit's rotation, and COLMAP's.
- ``path_m_by_capture``: the path's length in the capture's metres.
- ``focal_px_at_video_width`` and ``focal_true_px``: the capture's median focal length and COLMAP's first
  camera's, both at the video's width.
- ``reach_m``: the depth the capture trusts, from its ``capture.json``.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "services/ingest"))

from ingest.splat.dataset import rotation  # noqa: E402
from tum import align, distances, read_odometry  # noqa: E402

# COLMAP's camera models by id (SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, OPENCV_FISHEYE,
# FULL_OPENCV, FOV, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE, THIN_PRISM_FISHEYE, RAD_TAN_THIN_PRISM_FISHEYE,
# SIMPLE_DIVISION, DIVISION, SIMPLE_FISHEYE, FISHEYE, EUCM, EQUIRECTANGULAR): how many parameters each has.
CAMERA_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 16, 12: 4, 13: 5, 14: 3,
                 15: 4, 16: 6, 17: 2}  # fmt: skip


def read_cameras(path: Path) -> dict[int, tuple[int, float]]:
    """``cameras.bin``: camera id -> (width in px, first parameter). Every model's first parameter is
    its focal length (fx, where there are two)."""
    data = path.read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    at, cameras = 8, {}
    for _ in range(count):
        camera, model, width, _height = struct.unpack_from("<iiQQ", data, at)
        at += 24
        cameras[camera] = (width, struct.unpack_from("<d", data, at)[0])
        at += 8 * CAMERA_PARAMS[model]
    return cameras


def read_images(path: Path) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """``images.bin``: the registered pictures' names (to their row) and, per row, the camera-to-world
    rotation and the camera's centre. Each record is the image id, the world-to-camera rotation (a
    quaternion, w first) and shift, the camera id, the name ending in a zero byte, and its 2D points (24
    bytes each, skipped)."""
    data = path.read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    at, names, quats, shifts = 8, {}, [], []
    for row in range(count):
        _image, qw, qx, qy, qz, tx, ty, tz, _camera = struct.unpack_from("<i7di", data, at)
        at += 64
        end = data.index(b"\0", at)
        names[data[at:end].decode()] = row
        (points,) = struct.unpack_from("<Q", data, end + 1)
        at = end + 9 + 24 * points
        quats.append((qx, qy, qz, qw))
        shifts.append((tx, ty, tz))
    to_world = rotation(np.array(quats)).transpose(0, 2, 1)
    return names, to_world, -np.einsum("nij,nj->ni", to_world, np.array(shifts))


def measure(capture: Path, sparse: Path, images: Path, fps: float) -> dict[str, float]:
    """The capture's cameras against COLMAP's (see the docstring)."""
    odo = read_odometry(capture)
    pictures = sorted(p.name for p in images.iterdir())
    named = [pictures[f] for f in np.round(odo["timestamp"] * fps).astype(int)]
    rows, to_world, centres = read_images(sparse / "images.bin")
    keep = [k for k, name in enumerate(named) if name in rows]
    mine = np.array([rows[named[k]] for k in keep])
    gt_R, gt_c = to_world[mine], centres[mine]
    est_c = np.stack([odo["x"], odo["y"], odo["z"]], 1)[keep]
    est_R = rotation(np.stack([odo[q] for q in ("qx", "qy", "qz", "qw")], 1)[keep])
    scaled = align(est_c, gt_c, scale=True)
    s, R, _ = scaled
    err = distances(est_c, gt_c, scaled)
    path = float(np.linalg.norm(np.diff(gt_c, axis=0), axis=1).sum())
    d = gt_R.transpose(0, 2, 1) @ (R @ est_R)
    rot = np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    meta = json.loads((capture / "capture.json").read_text())
    width, focal = next(iter(read_cameras(sparse / "cameras.bin").values()))
    return {
        "frames": len(keep),
        "ate_rmse_pct_of_path": round(100 * float(np.sqrt((err**2).mean())) / path, 2),
        "ate_max_pct_of_path": round(100 * float(err.max()) / path, 2),
        "rotation_error_deg_mean": round(float(rot.mean()), 2),
        "rotation_error_deg_max": round(float(rot.max()), 2),
        "path_m_by_capture": round(path / s, 2),
        "focal_px_at_video_width": round(float(np.median(odo["fx"])), 1),
        "focal_true_px": round(focal * meta["video"][0] / width, 1),
        "reach_m": meta["reach_m"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="the scan's capture folder")
    parser.add_argument("sparse", type=Path, help="COLMAP's model folder (cameras.bin, images.bin)")
    parser.add_argument("images", type=Path, help="the pictures the video was made from")
    parser.add_argument("fps", type=float, help="the video's frames a second")
    args = parser.parse_args()
    print(json.dumps(measure(args.capture, args.sparse, args.images, args.fps)))


if __name__ == "__main__":
    main()
