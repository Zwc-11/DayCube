"""A scan moment's splats: the LiDAR preview at once, then the trained splat.

``splat_moment`` builds the training set in ``vault/derived/splat/<date>/<moment>/`` (frames,
poses, starting points), refuses to go on if the poses disagree with the LiDAR, writes
``moments/<id>/splat/lidar.splat`` (the LiDAR's returns as dots, viewable before any training) and
``cameras.json`` (where the camera was, for the viewer to follow the walk), then trains with Brush
and writes ``splat/scene.splat``. ``scene.json`` says what there is (``splat``) at every stage, so
the viewer shows the best available and a failed training leaves the preview in place.

The capture's depth comes from the moment's ``capture/`` folder (kept by the importer since
2026-10-25), else from the phone inbox's ``imported/`` copy of the same capture (same video name and
size), else from ``--capture``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..training import Run
from ..vault import Vault, read_json
from . import brush, dataset, export

CAMERA_EVERY = 3  # frames between camera poses kept for the viewer ...
CAMERA_DENSE_PER_S = 10  # ... of a capture with at least this many frames a second; a sparser one keeps every frame


class Busy(RuntimeError):
    """Another process is making this scan's 3D right now."""


@contextmanager
def exclusive(work: Path) -> Iterator[None]:
    """Hold the scan's lock (``work/.lock``) while making its 3D. The operating system releases it
    when the process ends, so a crash leaves no stale lock."""
    work.mkdir(parents=True, exist_ok=True)
    handle = (work / ".lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise Busy(f"{work.name}: its 3D is being made by another process") from error
    try:
        yield
    finally:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        handle.close()


class SplatError(RuntimeError):
    pass


def find_capture(vault: Vault, moment: Path) -> Path | None:
    """Where the moment's capture, with its depth, still is."""
    own = moment / "capture"
    if (own / "odometry.csv").is_file() and (own / "depth").is_dir():
        return own
    source = (read_json(moment / "scene.json") or {}).get("source") or {}
    name, size = source.get("name"), source.get("bytes")
    imported = vault.root / "inbox" / "phone" / "imported"
    if not name or not imported.is_dir():
        return None
    for video in sorted(imported.glob(f"*/*/{name}"), reverse=True):
        folder = video.parent
        if video.stat().st_size == size and (folder / "odometry.csv").is_file() and (folder / "depth").is_dir():
            return folder
    return None


def camera_poses(c2w: np.ndarray) -> dict:
    """Where cameras were and the way each looked, from their camera-to-world matrices (n, 4, 4;
    OpenGL, world metres, y up): ``position``, ``forward`` and ``up``, rounded as ``cameras.json``
    and the mesh's frames (``frames.write``) both write them."""
    return {
        "position": [[round(float(v), 3) for v in p] for p in c2w[:, :3, 3]],
        "forward": [[round(float(v), 4) for v in f] for f in -c2w[:, :3, 2]],  # OpenGL cameras look along -z
        "up": [[round(float(v), 4) for v in u] for u in c2w[:, :3, 1]],
    }


def cameras(capture: Path, width: int, height: int) -> dict:
    """The camera's position and the way it looked (world metres, y up), every few frames; every
    frame of a capture with only a few a second (a depth model's keyframes)."""
    odo = dataset.read_odometry(capture, width, height)
    dense = dataset.frame_rate(odo.t) >= CAMERA_DENSE_PER_S
    keep = np.arange(0, len(odo.t), CAMERA_EVERY if dense else 1)
    fy = float(np.median(odo.K[:, 1]))
    return {
        "t": [round(float(v), 3) for v in odo.t[keep]],
        **camera_poses(odo.c2w[keep]),
        # The video is landscape; held upright the phone saw the long side vertically.
        "fov_long_deg": round(float(np.degrees(2 * np.arctan(max(width, height) / 2 / fy))), 2),
        "fov_short_deg": round(float(np.degrees(2 * np.arctan(min(width, height) / 2 / fy))), 2),
    }


def depth_by(capture: Path) -> dict:
    """``{"depth_by": "model"}`` for the capture of a depth model (``dataset.read_source``: it has a
    reach), for the scene entries to say so; nothing for a scanner's, whose depth is measured."""
    return {"depth_by": "model"} if dataset.read_source(capture).reach_m is not None else {}


def write_scene(vault: Vault, moment: Path, entry: dict, key: str = "splat") -> None:
    """The moment's ``scene.json`` with its ``key`` entry (``splat``, ``mesh``, ``imagined``) set to ``entry``."""
    with vault.lock:
        scene = read_json(moment / "scene.json")
        scene[key] = entry
        vault.write_json(moment / "scene.json", scene)


def _mesh_frames(capture: Path, video: Path, mesh_dir: Path, say: Callable[[str], None]) -> dict:
    """``{"frames": ...}`` for a mesh entry: the pictures that saw the mesh and where each was taken
    from, written beside it by ``frames.write``, with the index's path from the moment. Empty when
    they cannot be written: the mesh is already made, and nothing about them may lose it."""
    from . import frames

    folder = mesh_dir / "frames"
    try:
        written = frames.write(capture, video, folder, say=say)
    except Exception as error:
        shutil.rmtree(folder, ignore_errors=True)  # no pictures that the entry does not list
        say(f"No frames written for the mesh ({error}); the mesh is kept")
        return {}
    return {"frames": written | {"index": f"{mesh_dir.name}/{written['index']}"}}


def mesh_moment(vault: Vault, date: str, moment_id: str, *, capture: Path | None = None,
                say: Callable[[str], None] = print) -> dict:  # fmt: skip
    """The scan's surfaces as ``moments/<id>/mesh/scene.glb`` (``ingest.splat.mesh``) and the frames
    that saw them in ``mesh/frames/`` (``_mesh_frames``), and its ``scene.json`` ``mesh`` entry. The entry's
    ``ground`` says what level ground plane a depth model's mesh was given (``mesh.build``), None for none."""
    from . import mesh

    moment = vault.day_path(date) / "moments" / moment_id
    if not (moment / "scene.json").is_file():
        raise SplatError(f"No moment {moment_id} on {date}")
    scene = read_json(moment / "scene.json")
    if scene.get("kind") != "camera-path":
        raise SplatError(f"{moment_id} is not a scan")
    capture = capture or find_capture(vault, moment)
    if capture is None:
        raise SplatError(f"{moment_id}: the capture's depth folder is not in the vault; give it with --capture")
    video = moment / scene["video"] if (moment / str(scene.get("video"))).is_file() else capture / "rgb.mp4"
    with exclusive(vault.root / "derived" / "mesh" / date / moment_id):
        try:
            made = mesh.build(capture, moment / "mesh" / "scene.glb", video=video, say=say)
        except ValueError as error:  # a capture whose depth the reader refuses: trying again cannot fix it
            raise SplatError(str(error)) from error
        saw = _mesh_frames(capture, video, moment / "mesh", say)
    entry = (
        {"status": "made", "file": "mesh/scene.glb"}
        | {
            k: made[k]
            for k in (
                "triangles",
                "vertices",
                "fused_frames",
                "voxel_m",
                "bounds",
                "check",
                "ground",
                "seconds",
                "bytes",
            )
        }
        | depth_by(capture)
        | saw
    )
    write_scene(vault, moment, entry, "mesh")
    return entry


def splat_moment(
    vault: Vault,
    date: str,
    moment_id: str,
    *,
    capture: Path | None = None,
    steps: int = 30_000,
    frames: int = 1260,
    train: bool = True,
    say: Callable[[str], None] = print,
) -> dict:
    moment = vault.day_path(date) / "moments" / moment_id
    if not (moment / "scene.json").is_file():
        raise SplatError(f"No moment {moment_id} on {date}")
    scene = read_json(moment / "scene.json")
    if scene.get("kind") != "camera-path":
        raise SplatError(f"{moment_id} is not a scan")
    capture = capture or find_capture(vault, moment)
    if capture is None:
        raise SplatError(f"{moment_id}: the capture's depth folder is not in the vault; give it with --capture")
    video = moment / scene["video"] if (moment / str(scene.get("video"))).is_file() else capture / "rgb.mp4"
    work = vault.root / "derived" / "splat" / date / moment_id
    with exclusive(work):
        return _make(vault, moment, scene, capture, video, work, date, steps=steps, frames=frames, train=train, say=say)


def _make(vault: Vault, moment: Path, scene: dict, capture: Path, video: Path, work: Path, date: str, *, steps: int,
          frames: int, train: bool, say: Callable[[str], None]) -> dict:  # fmt: skip
    train_dir = work / "train"
    if train_dir.exists():
        shutil.rmtree(train_dir)
    train_dir.mkdir(parents=True)
    started = time.monotonic()
    try:
        report = dataset.build(capture, train_dir, target=frames, video=video, say=say)
    except ValueError as error:  # a capture whose depth the reader refuses: trying again cannot fix it
        raise SplatError(str(error)) from error
    (work / "dataset.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if not report["check"].get("ok"):
        raise SplatError(f"The scan's poses disagree with its depth ({report['check']}); not training")
    by = depth_by(capture)  # a depth model's capture says so, in its lines as in its scene entry
    say(f"Poses agree with the {'depth' if by else 'LiDAR'}: depth off by {report['check']['depth_error'] * 100:.1f}% "
        f"(at a wrong pose: {report['check']['wrong_pose_error'] * 100:.1f}%)")  # fmt: skip
    out = moment / "splat"
    out.mkdir(exist_ok=True)
    width, height = scene.get("size") or [1920, 1440]
    (out / "cameras.json").write_text(json.dumps(cameras(capture, width, height)), encoding="utf-8")
    init = report["init"]
    lidar = export.splat_from_points(
        [(train_dir / "lidar.ply", init["voxel_m"] * 1.2), (train_dir / "far.ply", init.get("far_voxel_m", 0.1) * 1.2)],
        out / "lidar.splat",
    )
    splat = {
        "status": "lidar",
        "lidar": "splat/lidar.splat",
        "cameras": "splat/cameras.json",
        "points": lidar["splats"],
        "bounds": lidar["bounds"],
        "dataset": {k: report[k] for k in ("frames", "size", "path_m", "extent_m", "init", "check")},
        "prepared_s": round(time.monotonic() - started, 1),
    } | by
    previous = scene.get("splat") or {}
    if previous.get("trained") and (moment / previous["trained"]).is_file():
        splat |= {k: previous[k] for k in ("trained", "training", "splats") if k in previous} | {"status": "trained"}
    write_scene(vault, moment, splat)
    say(f"{'Point' if by else 'LiDAR'} preview: {lidar['splats']:,} points in {out / 'lidar.splat'}")
    if not train:
        return splat

    splat["status"] = "training"
    write_scene(vault, moment, splat)

    # The Training page follows it: each held-out evaluation and the splat count as it grows.
    run = Run(vault.root, "splat", f"3D of {moment.name}, {date}", steps_total=steps, source=f"{date}/{moment.name}",
              device=f"GPU (Brush {brush.VERSION})", metrics={"psnr_db": ("dB", "higher"), "splats": ("splats", None)})  # fmt: skip
    progress = training_progress(run, say)
    try:
        with run:
            result = brush.train(train_dir, work / "export", steps=steps, max_resolution=max(report["size"]),
                                 log=work / "brush.log", on_progress=progress)  # fmt: skip
            progress(result)  # the evaluations after the last report
            run.result.update(psnr_db=result.psnr[-1][1] if result.psnr else None, ssim=result.ssim,
                              minutes=round(result.seconds / 60, 1))  # fmt: skip
    except Exception as error:
        splat["status"] = "failed"
        splat["error"] = str(error)[:2000]
        write_scene(vault, moment, splat)
        raise
    path = np.array(
        [
            np.array(f["transform_matrix"])[:3, 3]
            for f in json.loads((train_dir / "transforms.json").read_text())["frames"]
        ]
    )
    reach = float(np.linalg.norm(path - path.mean(0), axis=1).max()) + 20.0  # the walk and what it saw, not the sky
    walked = np.array(cameras(capture, width, height)["position"])
    trained = export.splat_from_gaussians(work / "export" / "splat.ply", out / "scene.splat", near=(path.mean(0), reach),
                                          free=walked)  # fmt: skip
    splat |= {
        "status": "trained",
        "trained": "splat/scene.splat",
        "splats": trained["splats"],
        "on_path": trained["on_path"],  # left out: they covered the walked path
        "bounds": trained["bounds"] or splat["bounds"],
        "training": {
            "trainer": f"Brush {brush.VERSION}",
            "steps": steps,
            "minutes": round(result.seconds / 60, 1),
            "psnr_db": result.psnr[-1][1] if result.psnr else None,
            "ssim": result.ssim,
            "held_out_frames": report["frames"] // 25,
        },
    }
    splat.pop("error", None)
    write_scene(vault, moment, splat)
    # The frames can be made again from the video; the trained PLY (with view-dependent colour) stays.
    shutil.rmtree(train_dir / "images", ignore_errors=True)
    say(f"Trained: {trained['splats']:,} splats in {result.seconds / 60:.0f} min"
        + (f", PSNR {result.psnr[-1][1]:.1f} dB on held-out frames" if result.psnr else ""))  # fmt: skip
    return splat


def training_progress(run: Run, say: Callable[[str], None]) -> Callable[[brush.Progress], None]:
    """What each progress report of Brush does: every held-out evaluation once and the splat count
    into ``run``, and a line for ``say``."""
    logged = 0  # evaluations already written

    def progress(p: brush.Progress) -> None:
        nonlocal logged
        for step, value in p.psnr[logged:]:
            run.log(step, psnr_db=value)
        logged = len(p.psnr)
        run.log(p.step, splats=p.splats)
        psnr = f", PSNR {p.psnr[-1][1]:.1f} dB" if p.psnr else ""
        say(f"Training {p.step:,}/{p.total:,} steps, {p.splats:,} splats, {p.seconds / 60:.0f} min{psnr}")

    return progress


def scans(vault: Vault, date: str) -> list[str]:
    """The day's scan moments."""
    folder = vault.day_path(date) / "moments"
    return sorted(p.parent.name for p in folder.glob("mo_scan_*/scene.json")) if folder.is_dir() else []
