"""The things a video scan finds in a video (``objects.json``, docs/live.md "Things as objects") against the simulated square's truth:
where each person and car stood, how tall it was, which way a walker faced, and whether the scan kept one id for each.

    uv run daycube scan-video OUT/walk.mp4          # the walk ``town.py`` renders, with its people and parked cars
    uv run python eval/videoscan/objects.py MOMENT/track [--truth OUT/walkers.json] [--reach M] [--json FILE]

``MOMENT/track`` is the scan's track folder (``frames.json`` and ``objects.json`` in it). The truth is ``walkers.py``, which
``town.py`` draws and writes as ``walkers.json`` (without ``--truth`` the module is asked, which is the same thing at any second).

The scan has its own world (y up, metres of its own, the first camera over the origin). One similarity (a scale, a turn and a shift)
carries it onto the square's: the scan's camera centres onto the phone's true ones, with a point one metre above each carried onto one
a metre above the true one, because a walk's positions lie nearly in a plane, which leaves the roll about its line open. Everything
is then measured in true metres in the square's own world (+z up).

Each sample of a thing that the scan *saw* (``seen``: there was a mask for it that frame) is matched to the figure of its kind nearest
it (a person to a person, a car, truck or bus to a car, a thing of another kind to none), one to one in each frame, within ``GATE_M``; a pairing that was made is **kept** while the two stay within ``GATE_M`` of each other (a
correspondence is kept from frame to frame while it is valid, and identity is judged over a track's life, as the tracking scores do: when
every track of a crowd is displaced the same way by more than the people's spacing, "the nearest figure in this frame" would call that a
switch, and it is a localisation error, which ``foot_by_range_cm`` shows). A track belongs to the figure
most of its matched samples are matched to; it is false when fewer than ``FALSE_SHARE`` of its seen samples are matched at all.

- ``foot_cm``: the distance on the ground between a matched sample's foot and the figure's, median and 90th percentile (and ``n``),
  for people and for vehicles, split by where the foot was read (``ground``: the ray through the lowest pixels met the plane;
  ``depth``: the mask touched the picture's bottom). A vehicle's foot is its middle.
- ``foot_by_range_cm``: the same errors for people, by how far the figure was from the phone (``RANGE_BANDS_M``), so that an error
  that grows with range shows in the far band.
- ``height_pct``: a track's height against its figure's, in percent, one value for each track (median and 90th percentile); only for
  tracks whose height was measured from a whole mask (``height_from``), not the prior's.
- ``heading_deg``: the angle between a person's heading and the figure's, over the samples where the figure was walking
  (``WALKING_MPS``), median and 90th percentile. A vehicle that does not move has the heading of the rule (``objects``), which is no
  measure: not scored.
- ``speed_ms``: the absolute error of a person track's speed (m/s), over every sample of the track (the predicted ones too),
  against the figure's true speed, median and 90th percentile.
- ``ids``: ``switches``, how many times a figure's matched track changed from one frame it was matched in to the next, summed over the
  figures; and for each figure its ``tracks`` (the ids that hold it).
- ``missed``: figures that were in the picture's field of view within ``EXPECT_RANGE_M`` for at least ``EXPECT_FRAMES`` frames and are
  matched in none; ``false``: the false tracks. ``recall`` is for each figure the share of the frames it was in view that it was matched
  in (something in front of it, or too small a mask, makes it less than 1: nothing here looks for what hides).
- ``ego``: the camera holder against the phone's: ``foot_cm`` (the camera dropped to the ground), ``eye_cm`` (the camera's height above
  the scan's plane, as the file's stature gives it back, against the true height of the phone), ``heading_deg``.
- ``ground_cm``: how far from the true ground the scan's plane lies.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import walkers
from ingest.videoscan import follow
from ingest.videoscan.objects import EYE_TO_STATURE, WALKING_MPS
from tum import align

UP_POINT_M = 1.0  # the virtual point above each camera that fixes the roll: any distance does, a metre of the scan's
GATE_M = {
    "person": 1.5,
    "vehicle": 3.0,
}  # the farthest a sample's foot may be from its figure's to be matched: a body's room (a
# person's foot is read to a few tens of cm); a car's middle is only known to within about half its length (``objects.UNIFORM_SD``)
VEHICLES = frozenset(("car", "truck", "bus"))  # the kinds that are one kind of truth: the model takes one for another
EXPECT_RANGE_M = (
    20.0  # a figure is expected to be found within this far of the camera: a person 20 m away is 39 px tall at 640 px
)
EXPECT_FRAMES = 10  # and when it is in view this many frames (a second at the track's rate): a short pass is not a miss
RANGE_BANDS_M = (
    5.0,
    10.0,
)  # people's foot error is also given for figures nearer than the first, to the second, and farther (chosen: the crowd stand-in is 3 to 14 m away)
FALSE_SHARE = 0.5  # a track is false when fewer than this share of its seen samples match a figure

Fit = tuple[float, np.ndarray, np.ndarray]


@dataclass
class Truth:
    """The answer key as a function of time: ``at(t)`` gives the phone, its holder and the figures (``walkers.snapshot``)."""

    at: Callable[[float], dict[str, Any]]
    hfov_deg: float = walkers.PHONE_HFOV_DEG

    @staticmethod
    def module() -> Truth:
        return Truth(walkers.snapshot)

    @staticmethod
    def file(path: Path) -> Truth:
        """``walkers.json`` as ``town.py`` writes it: the moments it lists, and between them each number's straight line (a heading
        is made a unit vector again)."""
        listed = json.loads(path.read_text(encoding="utf-8"))
        frames = listed["frames"]
        times = np.array([f["t"] for f in frames])

        def at(t: float) -> dict[str, Any]:
            k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(frames) - 2)) if len(frames) > 1 else 0
            a, b = frames[k], frames[min(k + 1, len(frames) - 1)]
            w = 0.0 if b["t"] == a["t"] else float(np.clip((t - a["t"]) / (b["t"] - a["t"]), 0.0, 1.0))
            return blend(a, b, w)

        return Truth(at, float(listed.get("hfov_deg", walkers.PHONE_HFOV_DEG)))


def blend(a: Any, b: Any, w: float) -> Any:
    """``a`` and ``b`` (the same shape of numbers, lists and dicts) a share ``w`` of the way from one to the other; the
    unit vectors named ``heading`` and ``forward`` are made unit again, what is not a number is ``a``'s."""
    if isinstance(a, dict):
        out = {key: blend(a[key], b[key], w) for key in a}
        for key in ("heading", "forward"):
            if key in out:
                out[key] = [float(x) for x in np.array(out[key]) / np.linalg.norm(out[key])]
        return out
    if isinstance(a, list):
        return [blend(x, y, w) for x, y in zip(a, b, strict=True)]
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return (1 - w) * a + w * b
    return a


def read(track: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The track's ``objects.json`` and ``frames.json``."""
    return (
        json.loads((track / "objects.json").read_text(encoding="utf-8")),
        json.loads((track / "frames.json").read_text(encoding="utf-8")),
    )


def fit_world(frames: dict[str, Any], truth: Truth) -> Fit:
    """The similarity ``s, R, t`` with ``s * p @ R.T + t`` carrying a point of the scan's world onto the square's (the module's
    docstring): the cameras' centres, and a point ``UP_POINT_M`` above each."""
    eyes, up_scan, there = [], [], []
    for f in frames["frames"]:
        c2w = np.array(f["c2w"])
        eyes.append(c2w[:3, 3])
        up_scan.append(np.array([0.0, 1.0, 0.0]))
        there.append(np.array(truth.at(float(f["t"]))["phone"]["eye"]))
    eyes, there, up = np.array(eyes), np.array(there), np.array(up_scan)
    scale, _, _ = align(eyes, there, scale=True)
    src = np.concatenate([eyes, eyes + UP_POINT_M * up])
    dst = np.concatenate([there, there + scale * UP_POINT_M * np.array([0.0, 0.0, 1.0])])
    return align(src, dst, scale=True)


def carry(fit: Fit, points: np.ndarray) -> np.ndarray:
    s, R, t = fit
    return s * np.asarray(points) @ R.T + t


def turn(fit: Fit, vectors: np.ndarray) -> np.ndarray:
    """Vectors of the scan's world in the square's (the rotation only)."""
    return np.asarray(vectors) @ fit[1].T


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """The angle in degrees between two vectors along the ground (their first two components)."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 180.0
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def spread(values: Sequence[float]) -> dict[str, float | int | None]:
    """The median and the 90th percentile of ``values`` and how many there are."""
    v = np.asarray(values, float)
    return {"n": int(len(v)), "median": round(float(np.median(v)), 2) if len(v) else None,
            "p90": round(float(np.percentile(v, 90)), 2) if len(v) else None}  # fmt: skip


def group(kind: str) -> str:
    """What a kind is matched against: a person to a person, a car, truck or bus to a car; any other kind (the square has no such
    figure) to none."""
    return "person" if kind == "person" else "vehicle" if kind in VEHICLES else f"other:{kind}"


def match_frame(
    samples: list[tuple[int, str, np.ndarray]], things: list[dict[str, Any]]
) -> dict[int, tuple[str, float]]:
    """One frame's samples ``(track id, kind, foot in the square's world)`` matched one to one to the figures of ``things``, the
    nearest pairs by the best total, within ``GATE_M``: a track id -> (the figure's name, the distance in metres)."""
    if not samples or not things:
        return {}
    cost = np.full((len(samples), len(things)), 1e6)
    for i, (_, kind, foot) in enumerate(samples):
        for j, thing in enumerate(things):
            if group(kind) == group(str(thing["kind"])):
                d = float(np.linalg.norm(np.asarray(foot)[:2] - np.asarray(thing["foot"])[:2]))
                if d <= GATE_M[group(kind)]:
                    cost[i, j] = d
    return {
        samples[i][0]: (str(things[j]["name"]), float(cost[i, j])) for i, j in follow.assign(cost) if cost[i, j] < 1e6
    }


def keep_frame(
    samples: list[tuple[int, str, np.ndarray]], things: list[dict[str, Any]], holds: dict[int, str]
) -> dict[int, tuple[str, float]]:
    """``match_frame`` that keeps what was matched before: a track ``holds`` the figure it was last matched to (``holds`` is
    updated) while that figure is still within ``GATE_M`` of the track's sample and no nearer track of the frame holds it too; the
    rest are matched to the figures left, as ``match_frame`` does."""
    by_name = {str(t["name"]): t for t in things}
    kept: dict[int, tuple[str, float]] = {}
    for i, kind, foot in sorted(samples, key=lambda s: s[0]):
        name = holds.get(i)
        thing = by_name.get(name) if name is not None else None
        if thing is None or group(kind) != group(str(thing["kind"])):
            continue
        d = float(np.linalg.norm(np.asarray(foot)[:2] - np.asarray(thing["foot"])[:2]))
        if d > GATE_M[group(kind)]:
            continue
        rival = next((j for j, (n, dj) in kept.items() if n == name), None)
        if rival is None:
            kept[i] = (str(name), d)
        elif d < kept[rival][1]:
            del kept[rival]
            kept[i] = (str(name), d)
    left = [s for s in samples if s[0] not in kept]
    taken = {n for n, _ in kept.values()}
    kept.update(match_frame(left, [t for t in things if str(t["name"]) not in taken]))
    holds.update({i: n for i, (n, _) in kept.items()})
    return kept


def score(doc: dict[str, Any], frames: dict[str, Any], truth: Truth) -> dict[str, Any]:
    """Everything in the module's docstring, from a scan's ``objects.json`` (``doc``) and ``frames.json`` and the answer key."""
    fit = fit_world(frames, truth)
    ground_z = float(carry(fit, np.array(doc["ground"]["point"]))[2])
    fps = float(doc["fps"])
    times = [round(float(f["t"]), 6) for f in frames["frames"]]
    objects = [o for o in doc["objects"] if not o["ego"]]
    holder = next((o for o in doc["objects"] if o["ego"]), None)
    by_time: dict[float, list[tuple[int, str, np.ndarray, dict[str, Any]]]] = defaultdict(list)
    for o in objects:
        for s in o["samples"]:
            by_time[round(float(s["t"]), 6)].append((int(o["id"]), str(o["kind"]), carry(fit, np.array(s["foot"])), s))

    matched: dict[int, list[tuple[str, float, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    sequence: dict[str, list[int]] = defaultdict(list)
    holds: dict[int, str] = {}
    expected: Counter[str] = Counter()
    found: Counter[str] = Counter()
    for t in times:
        now = truth.at(t)
        things = list(now["things"])
        eye, forward = np.array(now["phone"]["eye"]), np.array(now["phone"]["forward"])
        seen = [(i, k, p) for i, k, p, s in by_time.get(t, []) if s["seen"]]
        pairs = keep_frame(seen, things, holds)
        samples = {i: s for i, _, _, s in by_time.get(t, [])}
        for i, (name, d) in pairs.items():
            thing = next(x for x in things if x["name"] == name)
            matched[i].append(
                (name, d, samples[i], thing, float(np.linalg.norm(np.array(thing["foot"])[:2] - eye[:2])))
            )
            sequence[name].append(i)
            found[name] += 1
        for thing in things:
            middle = np.array(thing["foot"]) + [0.0, 0.0, float(thing["height"]) / 2]
            if walkers.in_view(
                eye, forward, middle, EXPECT_RANGE_M, float(thing.get("length", 2 * walkers.BODY_M)) / 2
            ):
                expected[str(thing["name"])] += 1

    # a track's figure: the one most of its matched samples are matched to; false: too few of its seen samples are matched at all
    owner: dict[int, str] = {}
    false: list[int] = []
    for o in objects:
        i = int(o["id"])
        seen_n = sum(1 for s in o["samples"] if s["seen"])
        if matched[i]:
            owner[i] = Counter(m[0] for m in matched[i]).most_common(1)[0][0]
        if len(matched[i]) < FALSE_SHARE * max(1, seen_n):
            false.append(i)
    errors: dict[str, dict[str, list[float]]] = {g: defaultdict(list) for g in ("person", "vehicle")}
    bands: list[list[float]] = [[] for _ in range(len(RANGE_BANDS_M) + 1)]
    headings: list[float] = []
    speeds: list[float] = []
    for o in objects:
        i = int(o["id"])
        g = group(str(o["kind"]))
        if g == "person" and i in owner and i not in false:  # every sample of the track, the predicted ones too
            for s in o["samples"]:
                mine = next(x for x in truth.at(float(s["t"]))["things"] if x["name"] == owner[i])
                speeds.append(abs(float(s["speed"]) * fit[0] - float(mine["speed"])))
        for name, d, s, thing, far in matched[i]:
            if name != owner.get(i):
                continue
            errors[g]["all"].append(100 * d)
            errors[g][str(s.get("foot_from", "ground"))].append(100 * d)
            if g == "person":
                bands[sum(far >= edge for edge in RANGE_BANDS_M)].append(100 * d)
            if g == "person" and float(thing["speed"]) > WALKING_MPS:
                headings.append(angle_deg(turn(fit, np.array(s["heading"])), np.array(thing["heading"])))
    heights: dict[str, list[float]] = {"person": [], "vehicle": []}
    for o in objects:
        i = int(o["id"])
        if i in owner and i not in false and o.get("height_from", "measured") == "measured":
            truth_h = next(t for t in truth.at(times[0])["things"] if t["name"] == owner[i])["height"]
            heights[group(str(o["kind"]))].append(
                100 * abs(float(o["height_m"]) * fit[0] - float(truth_h)) / float(truth_h)
            )

    switches: dict[str, int] = {}
    tracks: dict[str, list[int]] = {}
    for name, seq in sequence.items():
        switches[name] = sum(1 for a, b in zip(seq, seq[1:], strict=False) if a != b)
        tracks[name] = sorted(set(seq))
    names = [str(t["name"]) for t in truth.at(times[0])["things"]]
    figures = {
        n: {"expected": expected[n], "found": found[n], "recall": round(found[n] / expected[n], 3) if expected[n] else None,
            "tracks": tracks.get(n, []), "switches": switches.get(n, 0)}
        for n in names
    }  # fmt: skip
    missed = [n for n in names if expected[n] >= EXPECT_FRAMES and not found[n]]
    out: dict[str, Any] = {
        "frames": len(times), "fps": fps, "scale": round(fit[0], 4), "ground_cm": round(100 * abs(ground_z), 1),
        "people": {"foot_cm": {k: spread(v) for k, v in errors["person"].items()},
                   "foot_by_range_cm": {label: spread(v) for label, v in zip(band_labels(), bands, strict=True)}, "height_pct": spread(heights["person"]),
                   "heading_deg": spread(headings), "speed_ms": spread(speeds)},
        "vehicles": {"foot_cm": {k: spread(v) for k, v in errors["vehicle"].items()}, "height_pct": spread(heights["vehicle"])},
        "ids": {"switches": sum(switches.values()), "tracks": len([o for o in objects]), "false_tracks": len(false)},
        "missed": missed, "false": false, "figures": figures,
    }  # fmt: skip
    if holder is not None:
        out["ego"] = score_holder(holder, fit, truth)
    return out


def band_labels() -> list[str]:
    """The names of ``RANGE_BANDS_M``'s bands: "<5 m", "5-10 m", ">=10 m"."""
    edges = [f"{e:g}" for e in RANGE_BANDS_M]
    return [f"<{edges[0]} m", *(f"{a}-{b} m" for a, b in zip(edges, edges[1:], strict=False)), f">={edges[-1]} m"]


def score_holder(holder: dict[str, Any], fit: Fit, truth: Truth) -> dict[str, Any]:
    """The camera holder's entry against the phone's own path."""
    foot, heading = [], []
    for s in holder["samples"]:
        now = truth.at(float(s["t"]))["holder"]
        foot.append(100 * float(np.linalg.norm(carry(fit, np.array(s["foot"]))[:2] - np.array(now["foot"])[:2])))
        if float(now["speed"]) > WALKING_MPS:
            heading.append(angle_deg(turn(fit, np.array(s["heading"])), np.array(now["heading"])))
    eye_true = float(np.median([truth.at(float(s["t"]))["holder"]["eye_m"] for s in holder["samples"]]))
    eye_scan = float(holder["height_m"]) * EYE_TO_STATURE * fit[0]
    return {"foot_cm": spread(foot), "heading_deg": spread(heading), "eye_cm": round(100 * abs(eye_scan - eye_true), 1)}


def report(result: dict[str, Any]) -> str:
    """The result as a few lines of text."""
    p, v, ids = result["people"], result["vehicles"], result["ids"]
    lines = [
        f"{result['frames']} frames at {result['fps']:g}/s; scale {result['scale']}; the ground {result['ground_cm']} cm off",
        f"people   foot cm {p['foot_cm'].get('all')}  height % {p['height_pct']}  heading deg {p['heading_deg']}  speed m/s {p['speed_ms']}",
        f"people foot cm by range {p['foot_by_range_cm']}",
        f"vehicles foot cm {v['foot_cm'].get('all')}  height % {v['height_pct']}",
        f"ids: {ids['switches']} switches over {ids['tracks']} tracks, {ids['false_tracks']} false; missed {result['missed']}",
    ]
    lines += [
        f"  {n}: in view {f['expected']}, found {f['found']} (recall {f['recall']}), tracks {f['tracks']}, switches {f['switches']}"
        for n, f in result["figures"].items()
    ]
    if "ego" in result:
        lines.append(f"ego: {result['ego']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("track", type=Path, help="the scan's track folder (frames.json and objects.json)")
    parser.add_argument("--truth", type=Path, help="walkers.json from town.py (the module's own truth without it)")
    parser.add_argument("--json", type=Path, help="write the result here")
    args = parser.parse_args()
    doc, frames = read(args.track)
    result = score(doc, frames, Truth.file(args.truth) if args.truth else Truth.module())
    print(report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
