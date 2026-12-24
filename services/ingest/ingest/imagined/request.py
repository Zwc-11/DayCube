"""The view a model paints the rest of: a scan seen from the viewer's Live stand, with what no frame saw left blank.

``make`` turns a finished scan moment (``mesh/scene.glb``, ``mesh/frames/``, ``splat/cameras.json``) into the request
folder that ``services/painter/paint.py`` reads, and the lift (``ingest.imagined.lift``) reads back:

- ``src.npy`` (frames, h, w, 3) uint8: each pixel is the colour of the frame that saw that surface
  (``anyview.Scan.colour``: the frame's own depth of the mesh must agree within ``AGREE_M``), grey 128 where none did;
- ``mask.npy`` (frames, h, w) bool: True where nothing real is, the part the model paints;
- ``hits.npy`` (frames, h, w, 3) float32: the mesh point each pixel's ray meets, NaN where it meets none;
- ``request.json``: the painter's settings (``SETTINGS``), the rate, the prompt, ``real_share`` (the share of the
  clip's pixels that some frame saw), what the camera did, and ``cameras``: each view's camera, so that a painted
  frame can be a training view (docs/imagined-server.md, "What is painted").

Past that a request can ask for a repair (``Repair``, each part alone; docs/imagined-server.md, "Repair"), which adds what
it needs: ``reference_K.jpg`` (keyframes shown whole), ``trust.npy`` (frames, h, w; uint8: ``trust.levels``, which real
pixels are kept) and ``fill.npy`` (frames, h, w, 3; uint8: ``fill.fill``, what stands where nothing is kept without a model).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..splat.anyview import Scan
from ..vault import read_json
from . import Preempted, anchors, facts, fill, trust

# What Wan 2.1 VACE 1.3B is run at: 480p, 4k+1 frames at 16 a second (about 5 s).
SIZE = (832, 480)  # px, width and height
FRAMES, FPS = 81, 16
CLIPS = 1  # one clip of FRAMES views spread over the whole walk: one painting a scan (more clips, as many paintings)
SEED = 0  # any fixed number: the same request paints the same way
# The sampler's settings (``paint.py``): rCM's distillation of the model's base, 4 network passes without guidance,
# from noise level 80 (the official rCM inference script's default steps and ``--sigma_max``). LEGACY is what request
# 67 measured on the RTX 5070 (docs/imagined-server.md): UniPC, 30 steps with guidance 5.0 (two passes a step) and
# flow shift 3.0, the model documentation's settings for 480p. Both paint ``SIZE`` and ``FRAMES`` from ``SEED``.
SETTINGS: dict[str, Any] = {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": 80.0}
LEGACY: dict[str, Any] = {"sampler": "unipc", "steps": 30, "guidance": 5.0, "shift": 3.0}
# Names nothing: the scan's own pixels already say what is there, and a noun that is wrong would be painted into them.
# It asks only that what is missing continue them, in the same light and as a photograph. Not measured against other
# wordings: the one clip painted so far (the Truck, 66% painted) used a sentence written by hand for that place.
PROMPT = facts.SENTENCE.format(where="", things="")

# Where the camera stands: the viewer's Live stand, the one the Splat view's Live and the day view follow, which is
# the view the owner watches (``LIVE_STAND`` in ``apps/viewer/src/lib/trackPlayer.ts``), with that stand's offsets in
# ``apps/viewer/src/lib/meshStand.ts``; both read from those files and checked against them by a test. Distances are
# in units, the scan's longest side over ``SIDE_PER_UNIT_M`` kept between ``UNIT_MIN_M`` and ``UNIT_MAX_M`` metres
# (``standUnit``); the camera stands ``BACK`` units behind the phone's heading and ``RISE`` over it, and looks at the
# point ``AHEAD`` units ahead of the phone at its own height (``OFFSETS``). The heading is the phone's level forward
# averaged over ``HEADING_SMOOTH_S`` seconds either side (``smoothedHeading``), and the heading before any is known is
# ``FIRST_HEADING`` (x, z).
LIVE_STAND = "behind"
BACK, RISE, AHEAD = 1.5, 0.75, 2.0
SIDE_PER_UNIT_M, UNIT_MIN_M, UNIT_MAX_M = 8.0, 0.6, 4.0
HEADING_SMOOTH_S, MIN_HEADING_RUN = 1.0, 0.1
FIRST_HEADING = (0.0, -1.0)
UP = np.array([0.0, 1.0, 0.0])
# The lens: the viewer's for a scan with a camera path (``SplatView.tsx``, ``MeshView.tsx``): a vertical field of view
# of the recording's long side (``cameras.json`` ``fov_long_deg``), at most ``FOV_MAX_DEG``.
FOV_MAX_DEG = 80.0
# VACE's own guide takes no more than three pictures for "Reference Anything" (ali-vilab/VACE, UserGuide.md); a fourth is let
# through because a picture here is a place and not a subject. Each adds one latent frame to the clip's 21.
MOST_REFERENCES = 4


class Repair(NamedTuple):
    """What the painter is shown and told past the clip and its mask, each part alone (docs/imagined-server.md, "Repair"). The
    defaults are what a scan has been painted with since request 79; ``eval/imagined/bench.py`` measures each against them.

    - ``references``: how many keyframes are shown whole beside the clip (``reference_K.jpg``), at most ``MOST_REFERENCES``;
    - ``anchors``: the clip starts and ends on a real photograph (``anchors``);
    - ``keep``: the real pixels kept: every one a frame has ``seen``, or the ``trusted`` ones alone (``trust.levels``);
    - ``doubtful``: a real pixel that is not trusted is a ``hole`` like the others, or shown as a ``hint`` and painted again;
    - ``holes``: what the painter sees where it paints: ``grey``, or the ``fill`` made without a model (``fill``);
    - ``facts``: the prompt says what the scan knows of the place (``facts.prompt``);
    - ``back`` and ``rise``: the stand, in units behind the phone and over it."""

    references: int = 0
    anchors: bool = False
    keep: str = "seen"
    doubtful: str = "hole"
    holes: str = "grey"
    facts: bool = False
    back: float = BACK
    rise: float = RISE


PLAIN = Repair()

# The cameras' convention (``cameras.convention``, a token the training reads and checks): OpenCV's, as a track's
# ``frames.json`` (``ingest.videoscan.live``) has it; ``cameras.axes`` says it in words.
CONVENTION = "opencv"
AXES = (
    "c2w: camera axes x right, y down, z forward, to the world of mesh/scene.glb and the capture's poses "
    "(metres, +y up); K: pixels, the centre of pixel (i, j) at (i + 0.5, j + 0.5)"
)


def stand_unit(bounds: dict[str, list[float]]) -> float:
    """The scale of the stands in metres, from the mesh's ``bounds`` (``min`` and ``max``): ``standUnit``."""
    side = max(hi - lo for lo, hi in zip(bounds["min"], bounds["max"], strict=True))
    return min(max(side / SIDE_PER_UNIT_M, UNIT_MIN_M), UNIT_MAX_M)


def headings(t: np.ndarray, forward: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The unit heading (x, z) the stand takes at each time of ``at``, taken in order (``smoothedHeading``): the mean
    of the phone's level forward (``forward[k]`` at ``t[k]``, ascending) over the samples within ``HEADING_SMOOTH_S`` of
    the time, made unit. The time is held to the path's own span. When the mean is shorter than ``MIN_HEADING_RUN`` (no
    sample looks level, or they cancel) it is the heading before."""
    out, last = np.empty((len(at), 2)), np.array(FIRST_HEADING)
    run = np.hypot(forward[:, 0], forward[:, 2])
    level = np.where(run[:, None] > MIN_HEADING_RUN, forward[:, [0, 2]] / np.maximum(run, 1e-12)[:, None], 0.0)
    for i, time_s in enumerate(at):
        centre = min(max(time_s, t[0]), t[-1])
        near = (np.abs(t - centre) <= HEADING_SMOOTH_S) & (run > MIN_HEADING_RUN)
        total = level[near].sum(0)
        length = math.hypot(*total)
        if near.any() and length / near.sum() >= MIN_HEADING_RUN:
            last = total / length
        out[i] = last
    return out


def clip_times(cameras: dict[str, Any]) -> np.ndarray:
    """The video times (s) of the clip's ``FRAMES`` views: spread evenly over the whole walk."""
    return np.linspace(cameras["t"][0], cameras["t"][-1], FRAMES)


def stands(
    cameras: dict[str, Any], unit_m: float, at: np.ndarray | None = None, back: float = BACK, rise: float = RISE
) -> tuple[np.ndarray, np.ndarray]:
    """The camera's position and the point it looks at (each (n, 3)) at the times ``at`` (``clip_times`` unless given), ``back``
    and ``rise`` units from the phone's pose then (linear between ``cameras``' samples, as ``poseAt``)."""
    t, position = np.array(cameras["t"]), np.array(cameras["position"])
    at = clip_times(cameras) if at is None else at
    phone = np.stack([np.interp(at, t, position[:, k]) for k in range(3)], 1)
    ahead = headings(t, np.array(cameras["forward"]), at)
    flat = np.stack([ahead[:, 0], np.zeros(len(at)), ahead[:, 1]], 1)
    return phone - flat * back * unit_m + UP * rise * unit_m, phone + flat * AHEAD * unit_m


def view_cameras(
    c2w: np.ndarray, focal: np.ndarray, at: np.ndarray, size: tuple[int, int], lens: float
) -> dict[str, Any]:
    """``request.json``'s ``cameras``: the views as ``anyview.Scan.render`` draws them (square pixels, the centre of the picture
    on the axis), in ``CONVENTION`` (``AXES``), with ``K`` of the focal length ``lens`` (px). Where a view's own ``focal``
    (n,) differs (``anchors``), ``focal`` lists every view's: it takes the place of ``K``'s two."""
    width, height = size
    K = [[round(lens, 4), 0.0, width / 2], [0.0, round(lens, 4), height / 2], [0.0, 0.0, 1.0]]
    out = {
        "size": [width, height], "K": K, "c2w": np.round(c2w, 6).tolist(), "t": [round(float(s), 4) for s in at],
        "convention": CONVENTION, "axes": AXES,
    }  # fmt: skip
    return out if (focal == lens).all() else {**out, "focal": [round(float(f), 4) for f in focal]}


def layer(out: Path, name: str, kind: Any, *more: int) -> np.ndarray:
    """The clip's array ``name`` of ``out``, to be written view by view: (``FRAMES``, h, w, ``more``) of ``kind``."""
    return np.lib.format.open_memmap(out / f"{name}.npy", "w+", kind, (FRAMES, SIZE[1], SIZE[0], *more))


class Clip(NamedTuple):
    """The views of a request: the video's time ``at`` each (n,), its camera ``c2w`` (n, 4, 4; ``CONVENTION``'s axes) and its
    ``focal`` length (n,; px), which is the stand's ``lens`` but near a photograph. ``ends``: the parts of the two
    photographs that the first and the last view are (``anchors``), none without them."""

    at: np.ndarray
    c2w: np.ndarray
    focal: np.ndarray
    lens: float
    ends: tuple[anchors.Lens, ...]


def clip(
    cameras: dict[str, Any], unit_m: float, vfov: float, repair: Repair, photographs: Sequence[dict[str, Any]] = ()
) -> Clip:
    """The views to paint: the walk of ``cameras`` seen from ``repair``'s stand through a lens of ``vfov`` radians; with two
    ``photographs`` (keyframes, ``index.json``'s entries) from the time of the one to the other's, leaving from the first and
    returning to the last."""
    lens = 0.5 * SIZE[1] / math.tan(vfov / 2)
    at = np.linspace(photographs[0]["t"], photographs[1]["t"], FRAMES) if photographs else clip_times(cameras)
    eyes, targets = stands(cameras, unit_m, at, repair.back, repair.rise)
    c2w = np.stack([anchors.pose(eye, target - eye, UP) for eye, target in zip(eyes, targets, strict=True)])
    if not photographs:
        return Clip(at, c2w, np.full(FRAMES, lens), lens, ())
    ends = tuple(anchors.lens(f, SIZE) for f in photographs)
    phones = [anchors.pose(*(np.array(f[k]) for k in ("position", "forward", "up"))) for f in photographs]
    c2w, focal = anchors.leave_and_return(c2w, lens, (phones[0], ends[0].focal), (phones[1], ends[1].focal))
    return Clip(at, c2w, focal, lens, ends)


def photograph(picture: np.ndarray, moving: np.ndarray | None, end: anchors.Lens) -> tuple[np.ndarray, np.ndarray]:
    """A keyframe as a view: the part ``end`` of its ``picture`` (h, w, 3), and what of it is trusted (``trust.levels``): all, but
    where it shows a mover (``moving``)."""
    level = np.full((SIZE[1], SIZE[0]), trust.KEPT, np.uint8)
    if moving is not None:
        level[anchors.photograph(moving.astype(np.uint8) * 255, end.box, SIZE) > 0] = trust.GONE
    return anchors.photograph(picture, end.box, SIZE), level


def make(
    moment: Path, out: Path, *, stopped: Callable[[], bool] = lambda: False, repair: Repair = PLAIN
) -> dict[str, Any]:
    """The request folder ``out`` of the scan moment's folder ``moment``, as ``repair`` asks; returns its ``request.json``.
    ``stopped`` is asked before each view, and raises ``Preempted`` when it says so. The moment must have its mesh, the mesh's
    frames and its camera path (``ingest.imagined.job.wanted`` asks)."""
    began = time.monotonic()
    scene, cameras = read_json(moment / "scene.json"), read_json(moment / "splat" / "cameras.json")
    frames = read_json(moment / "mesh" / "frames" / "index.json")["frames"]
    unit_m = stand_unit(scene["mesh"]["bounds"])
    vfov = math.radians(min(FOV_MAX_DEG, cameras["fov_long_deg"]))
    scan, movers = Scan.load(moment), trust.mover_masks(moment)
    ends = anchors.ends(np.array([f["t"] for f in frames]), trust.crowds(movers)) if repair.anchors else ()
    views = clip(cameras, unit_m, vfov, repair, [frames[k] for k in ends])
    photographs = {0: ends[0], FRAMES - 1: ends[1]} if ends else {}  # the view, and the keyframe it is
    trusted, filled = repair.keep == "trusted", repair.holes == "fill"
    sky = fill.sky_colour(scan) if filled and facts.outdoors(moment) is not False else None
    out.mkdir(parents=True, exist_ok=True)
    src, mask, hits = layer(out, "src", np.uint8, 3), layer(out, "mask", np.bool_), layer(out, "hits", np.float32, 3)
    levels = layer(out, "trust", np.uint8) if trusted else None
    fills = layer(out, "fill", np.uint8, 3) if filled else None
    seen = kept_share = 0.0
    for i, (c2w, focal) in enumerate(zip(views.c2w, views.focal, strict=True)):
        if stopped():
            raise Preempted
        view = scan.render(c2w[:3, 3], c2w[:3, 2], -c2w[:3, 1], 2 * math.atan(SIZE[1] / 2 / focal), *SIZE)
        src[i], mask[i], hits[i] = view.picture, ~view.drawn, view.points
        level = trust.levels(trust.evidence(scan, movers, view, c2w[:3, 3])) if trusted else None
        if i in photographs:  # all of it real, but where it shows a mover
            k = photographs[i]
            (src[i], level), mask[i] = photograph(scan.pictures[k], movers[k], views.ends[min(i, 1)]), False
        kept = ~mask[i]
        if levels is not None and level is not None:
            levels[i], kept = level, level == trust.KEPT
        if fills is not None:
            fills[i] = fill.fill(src[i], kept, fill.rises(c2w, focal, SIZE), sky)
        seen, kept_share = seen + float((~mask[i]).mean()), kept_share + float(kept.mean())
    for array in (src, mask, hits, levels, fills):
        if array is not None:
            array.flush()
    most = min(repair.references, MOST_REFERENCES)
    shown = trust.references(scan, movers, hits, views.c2w[:, :3, 3], most) if most else []
    for k, j in enumerate(shown):
        shutil.copyfile(moment / "mesh" / "frames" / frames[j]["file"], out / f"reference_{k}.jpg")
    request = {
        **SETTINGS, "size": list(SIZE), "frames": FRAMES, "seed": SEED, "fps": FPS, "clips": CLIPS,
        "prompt": facts.prompt(moment) if repair.facts else PROMPT,
        **{key: getattr(repair, key) for key in ("anchors", "keep", "doubtful", "holes", "facts", "back", "rise")},
        "references": len(shown), "reference_t": [frames[j]["t"] for j in shown],
        "real_share": round(seen / FRAMES, 3), "kept_share": round(kept_share / FRAMES, 3), "stand": LIVE_STAND,
        "unit_m": round(unit_m, 3), "fov_deg": round(math.degrees(vfov), 2), "agree_m": scan.agree,
        "video_time_s": [cameras["t"][0], cameras["t"][-1]],
        "cameras": view_cameras(views.c2w, views.focal, views.at, SIZE, views.lens),
        "seconds": round(time.monotonic() - began, 1),
    }  # fmt: skip
    (out / "request.json").write_text(json.dumps(request, indent=1), encoding="utf-8")
    return request
