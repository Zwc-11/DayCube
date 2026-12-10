"""Two numbers for the present-only replay (docs/splat.md "A place without people", docs/live.md "Object ids"), on the simulated
square's walk with its walkers, from files only: no model runs.

    uv run python eval/videoscan/present.py MOMENT SIM [--objects NAME] [--grow N ...] [--json FILE]

``MOMENT`` is the moment folder of a scan (``daycube scan-video``) of the walk ``town.py`` renders: its ``capture/`` (``odometry.csv``,
``capture.json``, ``movers/``) and its ``track/`` (``frames.json`` and the things file ``NAME``, by default ``objects.json``; a scan of the
box figures has its people only in ``objects_truemask.json``, which ``place_true.py`` writes, as the person model does not see them).
``SIM`` is the render (``phone/NNNN.png`` and ``.npy``, ``poses.json``, ``walkers.json``).

1. **Mask leak and waste** (``masks``): each keyframe's training mask, made as the training set's is (``splat.dataset.training_mask``: the
   capture's movers grown by ``MASK_GROW``, at the training picture's size, the video's here), against the figures cast at the render's
   true camera for that keyframe's time (``walker_town.cast``, a figure's pixel kept where the render's own things do not hide it:
   ``place_true.VISIBLE_M``). ``leak``: of the people's pixels, the share the mask leaves in, for the people who walk then (faster than
   ``WALKING_MPS``) and for those who stand; ``waste``: of every other pixel (the ground, the sky, the square's things, the parked
   cars), the share it throws out. ``--grow`` sweeps the growth.
2. **Motion compensation** (``motion``): a followed thing's place at ``t_k + dt`` told as ``p_k + v_k dt`` against the truth there, beside
   the error of holding ``p_k``, for ``dt`` of a half and a whole half interval of the track on either side of a frame (the frame is the
   one drawn from half an interval before its time to half an interval after). ``p_k`` is a seen sample's foot, ``v_k`` the viewer's
   velocity (a central difference of the track's samples, one-sided at its ends, 0 where the sample's speed is 0), and the truth is the
   matched figure's foot (``objects.keep_frame``, as the scorer pairs them) at the render's own time of the frame's picture
   (``place_true.frames_of``) plus ``dt``. Distances are on the ground, in true metres after the scorer's similarity fit (``objects.fit_world``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services/ingest/tests"))
sys.path.insert(0, str(Path(__file__).parent))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py: the scorer)
import place_true  # noqa: E402
import walker_town as wt  # noqa: E402
import walkers  # noqa: E402
from ingest.splat import dataset  # noqa: E402

WALKERS = {wt.WALKER_ID + k: w.name for k, w in enumerate(walkers.WALKERS)}  # a cast's label -> the person's name
STEPS = (-1.0, -0.5, 0.5, 1.0)  # the dt asked, in half intervals of the track


def render_frame(t: float, poses: list[dict[str, Any]]) -> int:
    """The render frame whose time is nearest ``t`` (a keyframe's: the scan's keyframes are frames of the video, the render's
    pictures at ``place_true.FRAME_FPS``)."""
    return int(np.argmin([abs(float(p["t"]) - t) for p in poses]))


def people_seen(sim: Path, poses: list[dict[str, Any]], i: int, size: tuple[int, int]) -> np.ndarray:
    """The label of the person each pixel of render frame ``i`` shows at ``size`` (width, height), 0 elsewhere: the figures cast at the
    frame's true camera, kept where the render's own depth does not hide them (as ``place_true.TrueMasks`` keeps them)."""
    w, h = size
    pose = poses[i]
    z, label, _ = wt.cast(place_true.true_camera(pose), w, h, float(pose["t"]))
    drawn = np.load(sim / "phone" / f"{i:04d}.npy")
    if drawn.shape != (h, w):
        drawn = np.asarray(Image.fromarray(drawn).resize((w, h), Image.NEAREST))
    seen = (z > 0) & ((drawn <= 0) | (z <= drawn + place_true.VISIBLE_M))
    return np.where(seen & np.isin(label, list(WALKERS)), label, 0)


def leak_waste(left_out: np.ndarray, person: np.ndarray, walking: set[int]) -> dict[str, int]:
    """Pixel counts of one picture: the people who walk and stand (``person`` is their labels, ``walking`` those of them who walk) and
    how many of each the mask ``left_out`` leaves in, and every other pixel and how many of those it throws out."""
    walks = np.isin(person, list(walking)) & (person > 0)
    stands = (person > 0) & ~walks
    other = person == 0
    return {"walking": int(walks.sum()), "walking_in": int((walks & ~left_out).sum()), "standing": int(stands.sum()),
            "standing_in": int((stands & ~left_out).sum()), "other": int(other.sum()),
            "other_out": int((other & left_out).sum())}  # fmt: skip


def shares(counts: dict[str, int]) -> dict[str, float | None]:
    """``leak_walking``, ``leak_standing`` and ``waste`` from summed ``leak_waste`` counts (None where there is nothing to share)."""
    share = lambda a, b: round(counts[a] / counts[b], 4) if counts[b] else None  # noqa: E731
    return {"leak_walking": share("walking_in", "walking"), "leak_standing": share("standing_in", "standing"),
            "waste": share("other_out", "other"), **counts}  # fmt: skip


def masks(moment: Path, sim: Path, grow: int = dataset.MASK_GROW) -> dict[str, Any]:
    """The mask leak and waste over the keyframes of the scan in ``moment`` (the module's docstring, 1)."""
    capture = moment / "capture"
    info = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    size, (mw, mh) = tuple(info["video"]), info["depth"]
    rows = np.loadtxt(capture / "odometry.csv", delimiter=",", skiprows=1, usecols=(0, 1), ndmin=2)
    moving = dataset.read_movers(capture, [int(f) for f in rows[:, 1]], (mh, mw))
    if moving is None:
        raise ValueError(f"{capture}: no movers/ to make masks of")
    poses = json.loads((sim / "poses.json").read_text())["phone"]["frames"]
    truth = scoring.Truth.file(sim / "walkers.json")
    total: dict[str, int] = {}
    for k, t in enumerate(rows[:, 0]):
        i = render_frame(float(t), poses)
        now = {x["name"]: float(x["speed"]) for x in truth.at(float(poses[i]["t"]))["things"]}
        walking = {lab for lab, name in WALKERS.items() if now.get(name, 0.0) > walkers.WALKING_MPS}
        got = leak_waste(dataset.training_mask(moving[k], size, grow), people_seen(sim, poses, i, size), walking)
        total = {key: total.get(key, 0) + v for key, v in got.items()}
    return {"grow": grow, "keyframes": len(rows), "size": list(size), **shares(total)}


def velocities(samples: list[dict[str, Any]]) -> np.ndarray:
    """The viewer's velocity at each of a track's ``samples`` (scan metres a second): a central difference of their feet, one-sided at
    the ends, 0 where the sample says its speed is 0 and for a track of one sample."""
    feet = np.array([s["foot"] for s in samples], float)
    t = np.array([float(s["t"]) for s in samples])
    if len(samples) < 2:
        return np.zeros_like(feet)
    out = np.zeros_like(feet)
    for k in range(len(samples)):
        a, b = max(0, k - 1), min(len(samples) - 1, k + 1)
        out[k] = (feet[b] - feet[a]) / (t[b] - t[a])
    out[[float(s["speed"]) == 0.0 for s in samples]] = 0.0
    return out


def compensation(doc: dict[str, Any], frames: dict[str, Any], truth: scoring.Truth) -> dict[str, Any]:
    """The motion compensation of the things in ``doc`` (``objects.json``, its times the pictures' own) against ``truth`` (the module's
    docstring, 2), over every matched seen sample: for each ``dt``, and pooled over them all and over the samples of people walking
    then, the ground distance in cm from the truth's place of the held place (``hold``) and of the moved one (``move``) in ``place_cm``;
    and in ``motion_cm`` the same for the step alone, the truth's own step from the frame's time (``hold``: holding moves nothing) and
    the step ``v_k dt`` against it (``move``), which leaves out the error the place had at the frame's own time."""
    fit = scoring.fit_world(frames, truth)
    half = 0.5 / float(frames.get("fps") or doc["fps"])
    things = [o for o in doc["objects"] if not o["ego"]]
    moved = {int(o["id"]): velocities(o["samples"]) for o in things}
    by_time: dict[float, list[tuple[int, str, np.ndarray, int]]] = {}
    for o in things:
        for k, s in enumerate(o["samples"]):
            if s["seen"]:
                key = round(float(s["t"]), 6)
                by_time.setdefault(key, []).append((int(o["id"]), str(o["kind"]), np.array(s["foot"], float), k))
    errors: dict[tuple[str, str, float | str], list[float]] = {}  # (place|motion, hold|move, dt or "walking") -> cm

    def add(what: str, hold: float, move: float, keys: tuple[float | str, ...]) -> None:
        for key in keys:
            errors.setdefault((what, "hold", key), []).append(hold)
            errors.setdefault((what, "move", key), []).append(move)

    holds: dict[int, str] = {}
    for t in sorted(by_time):
        seen = by_time[t]
        pairs = scoring.keep_frame(
            [(i, kind, scoring.carry(fit, p)) for i, kind, p, _ in seen], truth.at(t)["things"], holds
        )
        for i, _, p, k in seen:
            if i not in pairs:
                continue
            name = pairs[i][0]
            at = np.array(next(x for x in truth.at(t)["things"] if x["name"] == name)["foot"], float)[:2]
            here = scoring.carry(fit, p)[:2]
            for step in STEPS:
                dt = step * half
                there = next(x for x in truth.at(t + dt)["things"] if x["name"] == name)
                foot = np.array(there["foot"], float)[:2]
                went = scoring.carry(fit, p + moved[i][k] * dt)[:2] - here
                keys: tuple[float | str, ...] = (
                    (step, "all", "walking") if float(there["speed"]) > walkers.WALKING_MPS else (step, "all")
                )
                add(
                    "place",
                    100 * float(np.linalg.norm(here - foot)),
                    100 * float(np.linalg.norm(here + went - foot)),
                    keys,
                )
                add(
                    "motion",
                    100 * float(np.linalg.norm(foot - at)),
                    100 * float(np.linalg.norm(went - (foot - at))),
                    keys,
                )

    def row(key: float | str) -> dict[str, Any]:
        return {f"{what}_cm": {how: scoring.spread(errors.get((what, how, key), [])) for how in ("hold", "move")}
                for what in ("place", "motion")}  # fmt: skip

    return {"half_interval_s": round(half, 4), "by_dt": [{"dt_s": round(step * half, 4), **row(step)} for step in STEPS],
            "all": row("all"), "walking": row("walking")}  # fmt: skip


def motion(moment: Path, sim: Path, name: str = "objects.json") -> dict[str, Any]:
    """The motion compensation of the scan in ``moment``'s track, its things read from ``name``, with each frame's time the render's
    own time of its picture (as ``place_true.run`` does)."""
    track = moment / "track"
    frames = json.loads((track / "frames.json").read_text(encoding="utf-8"))
    doc = json.loads((track / name).read_text(encoding="utf-8"))
    chosen = place_true.frames_of(track, frames, sim)
    poses = json.loads((sim / "poses.json").read_text())["phone"]["frames"]
    true_t = {round(f["t"], 6): float(poses[i]["t"]) for f, i in zip(frames["frames"], chosen, strict=True)}
    for o in doc["objects"]:
        for s in o["samples"]:
            s["t"] = round(true_t[round(float(s["t"]), 6)], 6)
    shifted = {**frames, "frames": [{**f, "t": true_t[round(f["t"], 6)]} for f in frames["frames"]]}
    return compensation(doc, shifted, scoring.Truth.file(sim / "walkers.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("moment", type=Path)
    parser.add_argument("sim", type=Path)
    parser.add_argument("--objects", default="objects.json", help="the things file in the track folder")
    parser.add_argument("--grow", type=int, nargs="*", default=[dataset.MASK_GROW], help="the mask growths to measure")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = {
        "masks": [masks(args.moment, args.sim, g) for g in args.grow],
        "motion": motion(args.moment, args.sim, args.objects),
    }
    for m in result["masks"]:
        print(f"grow {m['grow']}: leak {m['leak_walking']} of the walking people's pixels, {m['leak_standing']} of the standing's; "
              f"waste {m['waste']} of the rest ({m['keyframes']} keyframes at {m['size'][0]}x{m['size'][1]})")  # fmt: skip
    mo = result["motion"]
    for label, part in (("all", mo["all"]), ("people walking", mo["walking"])):
        print(f"motion, {label}, dt to {mo['half_interval_s']} s either side: place held {part['place_cm']['hold']} cm, moved "
              f"{part['place_cm']['move']} cm; step held {part['motion_cm']['hold']} cm, moved {part['motion_cm']['move']} cm")  # fmt: skip
    for r in mo["by_dt"]:
        print(f"  dt {r['dt_s']:+.3f} s: place held {r['place_cm']['hold']['median']} cm, moved {r['place_cm']['move']['median']} cm; "
              f"step held {r['motion_cm']['hold']['median']} cm, moved {r['motion_cm']['move']['median']} cm (medians)")  # fmt: skip
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
