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

A dropped video's scan is trained as a job in the API (``train_video``, queued by ``api.videos``): Brush is told what
``video_tuning`` says, sized for the keyframes of a phone video and for a card that the depth models share; it gives way to
a video that is dropped (``Preempted``) and starts again after it, since Brush has nothing to resume from.

**The video's own frames.** Where the moment has its track (``videoscan.trackjob``: made before the training), the training set has
the sharpest of the track's frames beside the keyframes, 100 to 200 pictures in all (``dense.add``); ``training`` says
``track_frames``. A set Brush fails on early is trained again on the keyframes alone. A splat trained on the keyframes alone
whose track is there now is ``sparse`` and trained again, once.

**A place without people.** The training set masks the capture's movers (``dataset.write_masks``), so the trained splat is the
place with no person in it; ``training`` says ``masked`` and ``masked_share``. A masked set that Brush fails on early is trained
once more without its masks (``people_free``). Brush exports into ``export.next`` (``FRESH``), which takes the place of the last
training's ``export`` only once it is complete, and ``scene.splat`` is replaced whole, waiting while Windows refuses to replace a
file a viewer is reading (``export.swap``): a splat trained again stays as it was until the new one is there. A splat trained before
the masks whose capture has movers is ``stale``; the API trains it again on its own, once (``train_again``,
``api.videos.retrain_later``; a try that fails is recorded, ``tried``).

**What was imagined.** Painted views are not trained on unless ``TRAIN_ON_IMAGINED``. With it, where the moment has painted views
(``ingest.imagined``: its imagine job runs before its training), they are trained on beside the real frames (``dataset.add_imagined``), with the real frames alone held out, where some real frame has a
depth map to tell real from imagined; the splats no real frame saw are written apart, as ``splat/imagined.splat`` (``export.real``),
with ``scene.json``'s ``splat.imagined``, where there are any; ``training`` says ``imagined_views``. A set that Brush fails on early is trained again without its masks and without the painted views
(``people_free``). A splat trained before the views were kept, whose moment has them now, is ``unimagined`` and trained again
once, by the same rule as a stale one.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from ..holds import held
from ..imagined import Preempted
from ..training import Run
from ..vault import Vault, read_json
from . import brush, dataset, dense, export

log = logging.getLogger("daycube.splat")
CAMERA_EVERY = 3  # frames between camera poses kept for the viewer ...
CAMERA_DENSE_PER_S = 10  # ... of a capture with at least this many frames a second; a sparser one keeps every frame

# What Brush is told for a depth model's scan of a plain video: 6 to 120 keyframes (``videoscan.run.FEWEST``, ``MOST``) of a
# 20 to 60 s phone video, 100 to 200 pictures with its track's frames (``dense``), trained on the RTX 5070's 12 GB
# while the depth models keep about 3 GB of it (``imagined.job``; measured before the matching models, 50 MB of weights, were beside them).
# The LiDAR scans' own settings (``brush.train``'s defaults: 30,000 steps, 1440 px, SH degree 3, 4 M splats, every 25th frame held out) were
# measured on 420 and 1,260 frames of a 165 m forest track (docs/splat.md); a video scan has a tenth of the frames. What these settings give
# is in docs/splat.md ("Is it better?"): on the simulated walk the held-out PSNR, people counted, was 15.28 dB at step 4,500 and 15.30 at 15,000.
# Steps, at least: half of Brush's 30,000. The 3D Gaussian splatting paper trains scenes of 100 to 330 images for 30,000 steps,
# 90 to 300 passes over each image; 15,000 steps over 57 to 120 keyframes is 260 to 125 passes, the same range. The forest
# run's held-out PSNR was highest at step 9,000 of its 30,000 and fell after it (the frames were learned by heart), and a
# scan with fewer frames overfits sooner.
VIDEO_STEPS = 15_000
# ... and with the track's frames, as many passes over each picture as 15,000 steps make over the most keyframes a scan has: 125, inside
# the paper's range. 120 pictures: 15,000 steps; 200: 25,000. The paper's own scenes gain 1.6 to 1.9 dB from step 7,000 to 30,000
# (its table 1), so a set that is not learned by heart is worth the steps; not measured on a video scan.
VIDEO_PASSES = 125
VIDEO_MOST_STEPS = 30_000  # Brush's own default, the paper's
# Splats stop growing at this share of the steps: Brush's own default is step 15,000 of its 30,000 (``--growth-stop-iter``), and
# the rest of the run refines the splats it has.
VIDEO_GROWTH_STOP = 0.5
# The long side of the frames Brush trains on, at most: that of a portrait phone video (720 x 960) and of a 1280 x 720 one
# at three quarters. A 1080p video's frames (1440 x 810 in the training set, ``dataset.build``) are trained at 960 x 540. A
# step renders about 0.44 of the pixels the 1440 px setting does, so a step is cheaper, and the splats it needs are fewer.
VIDEO_MAX_RESOLUTION = 960
# SH degree 1: four coefficients a colour channel, 12 numbers a splat where degree 3 has 48 (23 numbers in all against 59). The
# viewer's ``.splat`` keeps only the base colour (``export``), so what higher degrees fit is not shown, yet it is what Brush's
# held-out PSNR counts; and 57 views hold too little to fit them. The track's frames do not change that: they are the same walk, seen
# from the same places in more pictures, not from more directions.
VIDEO_SH_DEGREE = 1
# At most 2 M splats, half of the LiDAR setting's 4 M. A splat's parameters (23 numbers at degree 1), their gradients and
# Adam's two moments are 23 x 4 x 4 = 368 bytes: 0.75 GB at 2 M, beside the render buffers, inside the 9 GB the depth models
# leave. 57 to 120 keyframes at up to 0.7 MP are 39 to 83 MP of training pixels: 20 to 40 pixels a splat; 200 pictures, 70. The viewer's
# ``.splat`` takes 3 M at most (``export.splat_from_gaussians``). The number of pictures does not change what the card holds: Brush
# keeps the decoded ones in the PC's memory, 6 GB at most, and one at a time on the card
# (``crates/brush-dataset/src/scene_loader.rs:26``); 200 at 0.5 MP and 4 bytes a pixel are 0.4 GB.
VIDEO_MAX_SPLATS = 2_000_000
# Held-out frames, by Brush's ``--eval-split-every n``: the frames whose index is a multiple of n, the first among them.
EVAL_VIEWS = 5  # at least this many are held out of a scan of 21 keyframes or more (a 57-keyframe scan holds out 6) ...
# ... and never more than every fifth frame (``ceil(frames / 5)``): a scan of 6 keyframes trains on 4
EVAL_LEAST_EVERY = 5
FRESH = (
    "export.next"  # in the scan's derived folder: what Brush exports to, until it is complete and becomes ``export``
)
# Whether painted views are trained on. Off: on the simulated walk what the painter draws where the video saw nothing is 9.58 dB from
# the truth (LPIPS 0.674), where the video's own sky colour over its nearest ground colour is 14.21 dB (0.657), so training on it
# teaches the place worse colours than no model has (request 82).
TRAIN_ON_IMAGINED = False
IMAGINED = "splat/imagined.splat"  # in the moment: the splats no real frame saw, of a training with painted views
LAYER = "imagined"  # the moment's imagined layer (``ingest.imagined.lift.FOLDER``), whose ``views/`` are trained on
TRACK = "track"  # the moment's track (``videoscan.trackjob.FOLDER``)


def eval_every(frames: int) -> int:
    """Brush's ``--eval-split-every`` for a scan of ``frames`` keyframes: ``EVAL_VIEWS`` of them held out, at most one in
    ``EVAL_LEAST_EVERY``. 57 keyframes: every 11th, 6 held out; 120: every 24th, 5."""
    return max(EVAL_LEAST_EVERY, frames // EVAL_VIEWS)


@dataclass(frozen=True)
class Tuning:
    """What Brush is told (``brush.train``'s keywords), for a scan of ``frames`` frames of at most ``size`` px on the long side."""

    steps: int
    max_resolution: int
    sh_degree: int
    max_splats: int
    eval_every_n_frames: int
    growth_stop_iter: int | None = None

    def keywords(self) -> dict[str, int | None]:
        return asdict(self)


def video_steps(pictures: int) -> int:
    """How many steps a video scan's set of ``pictures`` is trained for: ``VIDEO_PASSES`` over each, within the two bounds."""
    return min(max(VIDEO_STEPS, VIDEO_PASSES * pictures), VIDEO_MOST_STEPS)


def video_tuning(frames: int, size: int, pictures: int | None = None) -> Tuning:
    """The settings for a depth model's scan of ``frames`` keyframes whose training frames are ``size`` px on the long side.
    ``pictures``: how many it is trained on where the track's frames are among them (``dense.add``); the keyframes held out are the
    same with them and without."""
    steps = video_steps(pictures or frames)
    return Tuning(steps=steps, max_resolution=min(size, VIDEO_MAX_RESOLUTION), sh_degree=VIDEO_SH_DEGREE,
                  max_splats=VIDEO_MAX_SPLATS, eval_every_n_frames=eval_every(frames),
                  growth_stop_iter=round(steps * VIDEO_GROWTH_STOP))  # fmt: skip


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


@held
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


@held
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
    tuning: Callable[..., Tuning] | None = None,
    stopped: Callable[[], bool] | None = None,
    told: Callable[[brush.Progress], None] | None = None,
) -> dict:
    """The scan's preview and, with ``train``, its trained splat. ``steps`` and the other settings are a LiDAR scan's
    (``brush.train``'s); ``tuning(frames, size)``, and ``tuning(frames, size, pictures)`` with the track's frames, gives them instead
    (``video_tuning``: a depth model's scan, in the job).
    ``stopped()`` ends the training when it says so (``brush.Stopped``, the scan's status as it was); ``told(progress)``
    hears Brush's progress."""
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
        return _make(vault, moment, scene, capture, video, work, date, steps=steps, frames=frames, train=train, say=say,
                     tuning=tuning, stopped=stopped, told=told)  # fmt: skip


def _make(vault: Vault, moment: Path, scene: dict, capture: Path, video: Path, work: Path, date: str, *, steps: int,
          frames: int, train: bool, say: Callable[[str], None], tuning: Callable[..., Tuning] | None = None,
          stopped: Callable[[], bool] | None = None,
          told: Callable[[brush.Progress], None] | None = None) -> dict:  # fmt: skip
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
        carried = ("trained", "training", "splats", "imagined")  # shown until this training's take their place
        splat |= {k: previous[k] for k in carried if k in previous} | {"status": "trained"}
    write_scene(vault, moment, splat)
    say(f"{'Point' if by else 'LiDAR'} preview: {lidar['splats']:,} points in {out / 'lidar.splat'}")
    if not train:
        return splat

    splat["status"] = "training"
    write_scene(vault, moment, splat)

    # A depth model's scan is trained as ``tuning`` says, and as ``video_tuning`` where the caller gave none (the CLI, a scan with
    # ``--train``, the job alike); a LiDAR scan's as ``steps`` and Brush's own defaults.
    if tuning is None and depth_model_capture(capture, moment):
        tuning = video_tuning
    plan = tuning(report["frames"], max(report["size"])) if tuning else None
    asked = plan.keywords() if plan else {"steps": steps, "max_resolution": max(report["size"])}
    every = int(asked.get("eval_every_n_frames") or 25)  # ``brush.train``'s own default
    keyframes_only = asked  # what a set that Brush fails on early is trained with again (``attempt``)
    masks = report.get("masks") or {"pictures": 0, "share": 0.0}
    tracked = add_track(moment, capture, train_dir, every, say) if tuning else None
    if tuning and tracked:
        asked = tuning(report["frames"], max(report["size"]), tracked["trained"]).keywords()
        (work / "dataset.json").write_text(json.dumps(report | {"track": tracked}, indent=1), encoding="utf-8")
    steps = int(asked["steps"] or steps)
    # The Training page follows it: each held-out evaluation and the splat count as it grows.
    run = Run(vault.root, "splat", f"3D of {moment.name}, {date}", steps_total=steps, source=f"{date}/{moment.name}",
              device=f"GPU (Brush {brush.VERSION})", metrics={"psnr_db": ("dB", "higher"), "splats": ("splats", None)})  # fmt: skip
    both = all_masks(masks, report["frames"], tracked)
    if both["pictures"]:
        say(f"Masks: the movers of {both['pictures']} of {both['of']} pictures, {both['share']:.1%} of their pixels, "
            "are not learned from")  # fmt: skip
    # The moment's painted views, where its painting completed (it runs before the training): only real frames are held out. Only
    # where some real frame has a depth map: without one no splat can be told real (``export.real``), and nothing imagined may
    # sit in ``scene.splat`` without the badge.
    added = None
    if TRAIN_ON_IMAGINED and has_views(moment):
        if export.measured(train_dir, capture):
            added = dataset.add_imagined(train_dir, moment / LAYER, every, say=say)
        else:
            say("The painted views are not trained on: no real frame has a depth map to tell what is real")
    fresh = work / FRESH  # Brush writes here; it takes the place of ``export`` only once it is complete
    shutil.rmtree(fresh, ignore_errors=True)

    def attempt() -> brush.Progress:
        nonlocal tracked, asked, steps, both
        progress = training_progress(run, say, told)
        try:
            result = brush.train(train_dir, fresh, log=work / "brush.log", on_progress=progress, stopped=stopped,
                                 save_renders=plan is not None, **asked)  # fmt: skip
        except brush.Failed as error:
            if not tracked or error.progress.psnr:
                raise
            # The set with the track's frames may be what it failed on: the keyframes alone, as before there was a track.
            log.warning("%s: Brush failed on the track's frames at step %d; training on the keyframes alone", work.name,
                        error.progress.step)  # fmt: skip
            say("Brush stopped on the track's frames before its first evaluation; trained again on the keyframes alone")
            with suppress(OSError):
                (work / "brush.log").replace(work / "brush-track.log")
            dataset.drop_imagined(train_dir)
            dense.drop(train_dir)
            tracked, asked, both = None, keyframes_only, masks
            steps = int(asked["steps"])
            return attempt()
        progress(result)  # the evaluations after the last report
        return result

    path = np.array([np.array(f["transform_matrix"])[:3, 3] for f in dataset.real_frames(train_dir)])
    reach = float(np.linalg.norm(path - path.mean(0), axis=1).max()) + 20.0  # the walk and what it saw, not the sky
    walked = np.array(cameras(capture, width, height)["position"])
    try:
        with run:
            painted = bool(added and added["views"])
            result, masked = people_free(attempt, train_dir, work, both["pictures"] > 0 or painted, say)
            run.result.update(psnr_db=result.psnr[-1][1] if result.psnr else None, ssim=result.ssim,
                              minutes=round(result.seconds / 60, 1))  # fmt: skip
        # none, where it was trained again without them (``attempt``, ``people_free``)
        views = sum(bool(f.get("imagined")) for f in dataset.trained_frames(train_dir)) if added else 0
        masked = masked and both["pictures"] > 0  # the movers were left out of what Brush learned
        nearest = heldout_nearest_s(train_dir, every)
        # not where the masks were taken away (``people_free``): there is nothing left to say which pixels are the people's
        scored = plan is not None and (masked or not both["pictures"])
        people_free_db = people_free_score(train_dir, brush.renders(fresh, steps), say) if scored else None
        shutil.rmtree(work / "export", ignore_errors=True)  # the last training's, kept until this one was complete
        fresh.rename(work / "export")
        # Which splats a real frame saw (``export.real``), at the capture's own depth bound: the rest are imagined.
        seen = export.real_frames(train_dir, capture, masked=masked) if views else []
        if views and tracked:
            seen += dense.seen_by(
                train_dir, moment / TRACK, dense.map_size(capture), dataset.reach(capture), masked=masked
            )
        real = partial(export.real, frames=seen, tolerance=dataset.read_source(capture).depth_bound)
        split = {"imagined": moment / IMAGINED, "real": real} if views else {}
        # the viewer's file, swapped whole: a refusal past ``export.SWAP_WAIT_S`` is a failed training, the last splat kept
        trained = export.splat_from_gaussians(work / "export" / "splat.ply", out / "scene.splat",
                                              near=(path.mean(0), reach), free=walked, **split)  # fmt: skip
    except brush.Stopped:
        # as it was before: the preview, or the last training
        splat["status"] = "trained" if splat.get("trained") else "lidar"
        write_scene(vault, moment, splat)
        raise
    except Exception as error:
        splat["status"] = "failed"
        splat["error"] = str(error)[:2000]
        write_scene(vault, moment, splat)
        raise
    # Brush's last evaluation, at its last step: the held-out frames' mean
    psnr = result.psnr[-1][1] if result.psnr else None
    splat |= {
        "status": "trained",
        "trained": "splat/scene.splat",
        "splats": trained["splats"],
        "psnr_db": psnr,  # on the frames it never saw (``training.held_out_frames`` of them)
        "seconds": round(result.seconds, 1),  # of Brush's run
        "on_path": trained["on_path"],  # left out: they covered the walked path
        "bounds": trained["bounds"] or splat["bounds"],
        "training": {
            "trainer": f"Brush {brush.VERSION}",
            "steps": steps,
            "minutes": round(result.seconds / 60, 1),
            "psnr_db": psnr,
            "ssim": result.ssim,
            # what Brush says it read, else what ``--eval-split-every`` makes of the frames: ceil(frames / n)
            "held_out_frames": result.eval_views
            if result.eval_views is not None
            else math.ceil(report["frames"] / every),
            "eval_every": every,
            # the PSNR of the held-out pictures over the pixels no mask leaves out (``dataset.people_free_psnr``): ``psnr_db`` counts
            # the people in them as error; None for a LiDAR scan's and where Brush left no renders
            "psnr_people_free_db": people_free_db,
            # how many of the track's frames it trained on beside the keyframes (``dense.add``), 0 without; no such frame is within
            # ``heldout_gap_s`` of a held-out picture (None without them), and ``heldout_nearest_s`` is the median time from a
            # held-out picture to the nearest one trained on, whichever it is
            "track_frames": tracked["frames"] if tracked else 0,
            "track_tried": bool(tuning) and has_track(moment),
            "heldout_gap_s": tracked["heldout_gap_s"] if tracked else None,
            "heldout_nearest_s": nearest,
            # whether the movers were left out of what Brush learned from (``dataset.write_masks``), and the mean share of the
            # training pictures' pixels that were: false and 0 for a capture without movers and for a set trained again without
            # its masks (``people_free``)
            "masked": masked,
            "masked_share": both["share"] if masked else 0.0,
            # how many painted views it trained on (``dataset.add_imagined``): 0 without
            "imagined_views": views,
        }
        | {k: asked[k] for k in ("max_resolution", "sh_degree", "max_splats") if k in asked},
    }
    splat.pop("error", None)
    splat.pop("imagined", None)  # the last training's, which this one replaces
    if "imagined" in trained:
        splat["imagined"] = imagined_entry(moment, trained["imagined"]["splats"], views)
    else:
        with suppress(OSError):  # a viewer on Windows may hold it: nothing names it from here on
            (moment / IMAGINED).unlink(missing_ok=True)
    write_scene(vault, moment, splat)
    # The frames can be made again from the video; the trained PLY (with view-dependent colour) stays.
    shutil.rmtree(train_dir / "images", ignore_errors=True)
    say(f"Trained: {trained['splats']:,} splats in {result.seconds / 60:.0f} min"
        + (f", PSNR {psnr:.1f} dB on held-out frames" if psnr is not None else ""))  # fmt: skip
    return splat


def has_track(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` has a finished track that can be trained on: with the video it was made from, and
    some frame whose camera was put right (``dense.put_right``)."""
    from ..videoscan import original, trackjob  # ``trackjob`` imports this module

    try:
        found = trackjob.has_track(moment) and original.find(moment) is not None
        return found and bool(dense.put_right(dense.read(moment / TRACK)).any())
    except (OSError, ValueError, KeyError):  # a track that cannot be read
        return False


def add_track(moment: Path, capture: Path, train_dir: Path, every: int, say: Callable[[str], None]) -> dict | None:
    """The moment's track in the training set (``dense.add``'s answer); None, with the set as ``dataset.build`` wrote it, where
    there is no track or it cannot be used, which is said and fails nothing."""
    from ..videoscan import original

    if not has_track(moment):
        return None
    video = original.find(moment)
    assert video is not None
    try:
        return dense.add(train_dir, capture, video, moment / TRACK, every, say)
    except Exception as error:  # a training never fails because of the track
        log.warning("%s: its track is not trained on: %s", moment.name, error)
        say(f"The track is not trained on ({type(error).__name__}: {error}): the keyframes alone")
        dense.drop(train_dir)
        return None


def all_masks(masks: dict, frames: int, tracked: dict | None) -> dict:
    """``dataset.write_masks``' answers for the ``frames`` keyframes (``masks``) and for the track's frames as one: ``pictures``
    with a mask, ``of`` how many, and the mean ``share`` of their pixels left out."""
    if not tracked:
        return masks | {"of": frames}
    more, count = tracked["masks"], tracked["frames"]
    share = (masks["share"] * frames + more["share"] * count) / (frames + count)
    return {"pictures": masks["pictures"] + more["pictures"], "of": frames + count, "share": round(share, 4)}


def heldout_nearest_s(train_dir: Path, every: int) -> float | None:
    """The median, over the held-out pictures of the training set, of the time to the nearest real picture that is trained on (s)."""
    trained = [f for f in dataset.trained_frames(train_dir) if not f.get("imagined")]
    if (train_dir / dataset.HELD_OUT).is_file():
        held = [f for f in json.loads((train_dir / dataset.HELD_OUT).read_text(encoding="utf-8"))["frames"]]
    else:
        held, trained = trained[::every], [f for k, f in enumerate(trained) if k % every]
    if not held or not trained:
        return None
    gaps = np.abs(np.array([f["t"] for f in held])[:, None] - np.array([f["t"] for f in trained])[None])
    return round(float(np.median(gaps.min(1))), 3)


def people_free_score(train_dir: Path, renders: Path, say: Callable[[str], None]) -> float | None:
    """``dataset.people_free_psnr``; None, said, where it cannot be made: the training is done and does not fail for its score."""
    try:
        return dataset.people_free_psnr(train_dir, renders)
    except Exception as error:
        say(f"The held-out pictures could not be scored without their people ({type(error).__name__}: {error})")
        return None


def people_free(attempt: Callable[[], brush.Progress], train_dir: Path, work: Path, masked: bool,
                say: Callable[[str], None]) -> tuple[brush.Progress, bool]:  # fmt: skip
    """``attempt()`` (Brush on the training set ``train_dir``, in the scan's folder ``work``) and whether it was trained with the
    masks (``masked``: the set has them, its movers' or its painted views'). Where Brush fails on a masked set before its first
    held-out evaluation, the masks are taken away, and with them the painted views (``dataset.drop_imagined``: a painted view
    without its mask would teach the mesh's colours as well as the model's), and it is trained once more without them (said in
    the log, Brush's own log of the first try kept as ``brush-masked.log``): before that evaluation Brush has read every training
    picture with its mask (a picture a step, at most ``videoscan.run.MOST`` of them and as many painted views, in its first
    passes) and the first evaluation is at step 1,000 at the earliest (``brush.train``'s ``--eval-every``), so a failure before it
    may be the masks', and a scan is never left without a splat because of them. A failure after it, or on a set without masks,
    is raised (``brush.Failed``)."""
    try:
        return attempt(), masked
    except brush.Failed as error:
        if not masked or error.progress.psnr:
            raise
        why = next((line for line in reversed(error.progress.lines) if line.strip()), str(error).splitlines()[0])
        log.warning("%s: Brush failed on the masked pictures at step %d (%s); training again without the masks", work.name,
                    error.progress.step, why)  # fmt: skip
        say(
            f"Brush stopped on the masked pictures before its first evaluation ({why[:200]}); trained again without them"
        )
        dataset.drop_imagined(train_dir)
        shutil.rmtree(train_dir / dataset.MASKS, ignore_errors=True)
        with suppress(OSError):
            (work / "brush.log").replace(work / "brush-masked.log")
        return attempt(), False


def training_progress(run: Run, say: Callable[[str], None],
                      told: Callable[[brush.Progress], None] | None = None) -> Callable[[brush.Progress], None]:  # fmt: skip
    """What each progress report of Brush does: every held-out evaluation once and the splat count
    into ``run``, a line for ``say``, and the report itself for ``told``."""
    logged = 0  # evaluations already written

    def progress(p: brush.Progress) -> None:
        nonlocal logged
        for step, value in p.psnr[logged:]:
            run.log(step, psnr_db=value)
        logged = len(p.psnr)
        run.log(p.step, splats=p.splats)
        psnr = f", PSNR {p.psnr[-1][1]:.1f} dB" if p.psnr else ""
        say(f"Training {p.step:,}/{p.total:,} steps, {p.splats:,} splats, {p.seconds / 60:.0f} min{psnr}")
        if told is not None:
            told(p)

    return progress


# The job (``api.jobs``, ``api.videos``): a dropped video's scan trained in the background, on the card the depth models run on.
PREPARING = "Preparing the pictures for training"
TRAINING = "Training the photographic 3D, step"  # the job's message is "<TRAINING> k of N" (``Jobs.tell``): Brush's steps done of all
FAILED = "The photographic 3D could not be trained; Brush's own messages are in brush.log in the vault's derived/splat folder"


def wanted(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` can be trained as a video's: a depth model's capture is kept in it (the
    track's ``trackjob.wanted`` asks the same, and for the video) and its preview is made (``scene.json`` has a ``splat``)."""
    try:
        info = read_json(moment / "capture" / "capture.json")
        scene = read_json(moment / "scene.json")
    except (OSError, ValueError):
        return False
    return (
        isinstance(info, dict)
        and info.get("by") == "depth model"
        and (moment / "capture" / "odometry.csv").is_file()
        and (moment / "capture" / "depth").is_dir()
        and isinstance(scene, dict)
        and isinstance(scene.get("splat"), dict)
    )


def depth_model_capture(capture: Path, moment: Path) -> bool:
    """Whether the capture ``capture`` of the scan in the folder ``moment`` was made by a depth model (a phone video's world)
    and not by a LiDAR: its ``capture.json`` says ``by``, beside the capture or, for one kept in the moment, in it."""
    for folder in (capture, moment / "capture"):
        try:
            info = read_json(folder / "capture.json")
        except (OSError, ValueError):
            continue
        if isinstance(info, dict):
            return info.get("by") == "depth model"
    return False


def has_trained(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` has its trained splat: ``scene.json`` says ``trained`` and the file is there."""
    try:
        entry = read_json(moment / "scene.json").get("splat")
    except (OSError, ValueError, AttributeError):
        return False
    return (
        isinstance(entry, dict) and entry.get("status") == "trained" and (moment / str(entry.get("trained"))).is_file()
    )


def has_movers(capture: Path) -> bool:
    """Whether some pixels of the capture's keyframes moved: its ``capture.json`` says a ``movers_share`` over 0
    (``videoscan.capture.write``, rounded to 4 places: a capture whose movers are under 0.005% of its pixels reads none). A LiDAR
    phone's capture, and one made before the movers were found, has none."""
    try:
        share = read_json(capture / "capture.json").get("movers_share")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(share, int | float) and share > 0


def stale(moment: Path) -> bool:
    """Whether the trained splat of the scan in the folder ``moment`` holds the people its capture has movers for: the file is
    there and its ``training`` has no ``masked`` (it was trained before the masks, ``dataset.write_masks``), whatever the scan's
    status (it is shown until another takes its place). A splat trained again without its masks (``people_free``) says
    ``masked: false`` and is not stale. ``GET /moment/{id}`` says it (``splat_stale``)."""
    try:
        entry = read_json(moment / "scene.json").get("splat")
    except (OSError, ValueError, AttributeError):
        return False
    return (
        isinstance(entry, dict)
        and (moment / str(entry.get("trained"))).is_file()
        and "masked" not in (entry.get("training") or {})
        and wanted(moment)
        and has_movers(moment / "capture")
    )


def has_views(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` has painted views to train on: its imagined layer keeps them (``views/`` with
    its ``cameras.json``, ``ingest.imagined.lift``). A layer painted before they were kept has none."""
    return (moment / LAYER / dataset.VIEWS / "cameras.json").is_file()


def unimagined(moment: Path) -> bool:
    """Whether the trained splat of the scan in the folder ``moment`` was trained without the painted views its moment has now, where
    painted views are trained on (``TRAIN_ON_IMAGINED``): the file is there, its ``training`` has no ``imagined_views`` (it was trained before they were kept) and ``has_views``. A
    splat trained since says ``imagined_views``, 0 where it had none, and is not trained again for them."""
    try:
        entry = read_json(moment / "scene.json").get("splat")
    except (OSError, ValueError, AttributeError):
        return False
    return (
        TRAIN_ON_IMAGINED
        and isinstance(entry, dict)
        and (moment / str(entry.get("trained"))).is_file()
        and "imagined_views" not in (entry.get("training") or {})
        and wanted(moment)
        and has_views(moment)
    )


def sparse(moment: Path) -> bool:
    """Whether the trained splat of the scan in the folder ``moment`` was trained on its keyframes alone and the moment has its track
    now: the file is there, its ``training`` has no ``track_tried`` (it was trained before the track's frames were, or before the
    track was made) and ``has_track``. A training that had the track says ``track_tried``, whether it could use it or not, and is
    not trained again for it."""
    try:
        entry = read_json(moment / "scene.json").get("splat")
    except (OSError, ValueError, AttributeError):
        return False
    return (
        isinstance(entry, dict)
        and (moment / str(entry.get("trained"))).is_file()
        and not (entry.get("training") or {}).get("track_tried")
        and wanted(moment)
        and has_track(moment)
    )


def imagined_entry(moment: Path, splats: int, views: int) -> dict:
    """``scene.json``'s ``splat.imagined`` for a training on ``views`` painted views whose imagined splats are ``splats``: the
    file, the painted ``share`` of the clip and the painter's ``sampler`` and ``steps``, from the layer's ``imagined.json``."""
    info = read_json(moment / LAYER / "imagined.json")
    return {"file": IMAGINED, "splats": splats, "share": info["painted_share"], "views": views,
            "painter": {"sampler": info.get("sampler"), "steps": info["steps"]}}  # fmt: skip


def train_again(moment: Path) -> bool:
    """Whether the API trains the scan in the folder ``moment`` again on its own (``api.videos.retrain_later``): it ``has_trained``
    and is ``stale`` (its people in it), ``unimagined`` (its painted views not in it) or ``sparse`` (its track not in it). A training again that fails leaves it
    ``failed``, not trained, so it is not queued again at the next start; a person can still ask for it
    (``POST /moment/{id}/splat``)."""
    return has_trained(moment) and (stale(moment) or unimagined(moment) or sparse(moment))


def tried(vault: Vault, moment: Path, error: BaseException) -> None:
    """A training again of the scan in the folder ``moment`` that failed before it wrote the scene (its capture refused, its poses
    disagreeing with its depth, another process at work on it: ``Busy``): ``scene.json``'s ``splat`` says ``failed`` and why, its
    last splat still named (``trained``) and shown, so that the next start does not queue it again (``train_again``) and a person
    can ask for it (``POST /moment/{id}/splat``), as after a failure of Brush's, which ``_make`` has written already and which
    this leaves as it is."""
    with vault.lock:
        scene = read_json(moment / "scene.json")
        entry = scene.get("splat")
        if isinstance(entry, dict) and entry.get("status") == "trained":
            scene["splat"] = entry | {"status": "failed", "error": str(error)[:2000]}
            vault.write_json(moment / "scene.json", scene)
    log.warning("%s: the training again failed and is not tried again at a start: %s", moment.name, error)


def train_video(vault: Vault, date: str, moment_id: str, *, step: Callable[[str, int, int], None],
                stopped: Callable[[], bool], say: Callable[[str], None] = log.info) -> dict:  # fmt: skip
    """Train the splat of the video scan ``moment_id`` of ``date`` as ``video_tuning`` says, and write it into the moment
    (``scene.json``'s ``splat``): the job's work. ``step`` is told ``PREPARING``, then ``TRAINING`` with Brush's steps done of
    all; ``stopped()`` turns true while a video waits, and Brush is ended and this raises ``Preempted``: the job starts again
    from the frames (Brush 0.3.0 has no way to go on from where it was: its ``--start-iter`` restarts the counter, not the
    optimizer). Returns ``splats``, ``psnr_db`` (on the held-out frames), ``seconds`` (of Brush's run) and ``steps``. A
    RuntimeError worded for a person where it cannot be trained (``SplatError``, ``Busy``, and ``FAILED`` for Brush's). A training
    again (``train_again``) that fails is a try that was made: ``tried``."""
    step(PREPARING, 0, 0)
    again = train_again(vault.day_path(date) / "moments" / moment_id)
    try:
        splat = splat_moment(vault, date, moment_id, train=True, say=say, tuning=video_tuning, stopped=stopped,
                             told=lambda p: step(TRAINING, p.step, p.total))  # fmt: skip
    except brush.Stopped:
        raise Preempted from None
    except Exception as error:
        if again:
            tried(vault, vault.day_path(date) / "moments" / moment_id, error)
        if isinstance(error, SplatError | Busy):
            raise
        # Brush's own failure (its tail is in ``scene.json`` and ``brush.log``), or the disk's
        log.warning("%s: training failed: %s", moment_id, error)
        raise RuntimeError(FAILED) from error
    return {"day": date, "moment": moment_id, "splats": splat["splats"], "psnr_db": splat["psnr_db"],
            "seconds": splat["seconds"], "steps": splat["training"]["steps"]}  # fmt: skip


def scans(vault: Vault, date: str) -> list[str]:
    """The day's scan moments."""
    folder = vault.day_path(date) / "moments"
    return sorted(p.parent.name for p in folder.glob("mo_scan_*/scene.json")) if folder.is_dir() else []
