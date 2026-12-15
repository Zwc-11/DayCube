"""Offline camera-choice experiment using DAYCUBE's motion filter and TakeOne optical poses.

Only per-frame 3D annotations are used. No device connection, images, motor commands,
pose smoothing from future frames or access to the personal vault. See README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "services/ingest"))
from ingest.videoscan import follow  # noqa: E402

BEATS = 8
TICKS = 15
DT = 0.1  # s, uniform query clock. The source pose must already be available.
FRAME_MS = {"vga_25": 40.0, "hd_29_97": 1001 / 30}
ARC = 0.10  # rad, per advance
RADIUS = 0.115  # m, head sphere proxy
LIMIT = math.cos(math.radians(70))
FILE = re.compile(r"hdPose3d_stage1_coco19/body3DScene_(\d{8})\.json")
METHODS = ("tripod", "always_move", "reactive", "forecast", "learned", "hindsight_bound")
VIEWS = ("external", "combined", "coordinated")


@dataclass
class Optics:
    position: np.ndarray  # (time,3), metres, Z up
    axes: np.ndarray  # (time,3,3), columns right/down/forward in world coordinates
    focal: float  # equivalent mm at 36 mm image width


def compile_camera() -> tuple[Optics, dict]:
    """Only TakeOne's offline orbit preview. Discard set-up, keep achieved optical transforms."""
    from scipy.spatial.transform import Rotation
    from takeone.previs.compiler import compile_orbit

    plan = compile_orbit(
        dict(radius_m=2.8, duration_s=DT * TICKS, sweep_rad=ARC, height_m=1.50, focal_mm=35.0, subject_height_m=1.68)
    )
    frames = [f for f in plan["frames"] if f["phase"] == "orbit"]
    clock = np.array([f["time_s"] for f in frames]) - plan["orbit_start_s"]
    indices = np.abs(clock[:, None] - DT * np.arange(TICKS + 1)).argmin(axis=0)
    if not np.allclose(clock[indices], DT * np.arange(TICKS + 1), atol=1e-7):
        raise ValueError("Unexpected camera sampling clock")
    poses = [frames[i]["camera_view"] for i in indices]
    path = Optics(
        np.array([p["pos"] for p in poses]),
        Rotation.from_quat([p["quat"] for p in poses]).as_matrix(),
        frames[0]["focal_mm"],
    )
    for f in frames:
        if not math.isclose(f["focal_mm"], path.focal):
            raise ValueError("Only a fixed equivalent focal length is supported")
    if not np.allclose(rotations(np.array(ARC)) @ path.position[0], path.position[-1], atol=1e-6) or not np.allclose(
        rotations(np.array(ARC)) @ path.axes[0], path.axes[-1], atol=1e-6
    ):
        raise ValueError("Cannot join camera segments without a pose jump")
    return path, {k: plan[k] for k in ("model_hash", "calibration_hashes", "settings", "summary", "notes")}


def rotations(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z = np.zeros_like(c)
    return np.stack([c, -s, z, s, c, z, z, z, z + 1], axis=-1).reshape(c.shape + (3, 3))


def cameras(path: Optics, angle: np.ndarray, move: bool) -> Optics:
    """All views share the same starting pose for a given angle."""
    rot = rotations(np.asarray(angle).reshape(-1, 1))
    steps = slice(1, None) if move else slice(0, 1)
    return Optics((rot @ path.position[steps, ..., None])[..., 0], rot @ path.axes[steps], path.focal)


def head_margins(camera: Optics, people: np.ndarray, wearer: bool = False) -> np.ndarray:
    """Each person's signed, normalized margins. Output shape (actions,ticks,people)."""
    heads = people[None, :, :, :3]
    v = heads - camera.position[:, :, None, :]
    optical = np.einsum("btji,btkj->btki", camera.axes, v)
    slopes = np.array([18, 18 * 9 / 16]) / camera.focal
    margins = (optical[..., 2:] * slopes - np.abs(optical[..., :2])) / np.sqrt(1 + slopes**2) - RADIUS
    fit = margins.min(axis=-1) / RADIUS
    toward = -v[..., :2] / np.maximum(np.linalg.norm(v[..., :2], axis=-1, keepdims=True), 1e-8)
    facing = (toward * people[None, :, :, 3:]).sum(-1)
    # Closest approach of the camera-to-head-centre ray segments to each other head.
    frac = np.einsum("btij,btkj->btik", v, v) / np.maximum((v * v).sum(-1)[..., None], 1e-8)
    delta = v[:, :, None, :, :] - np.clip(frac, 0, 1)[..., None] * v[:, :, :, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    ix = np.arange(people.shape[1])
    distance[..., ix, ix] = np.inf
    if wearer:
        distance[..., 0] = np.inf  # the camera is attached to A's head
    clearance = distance.min(axis=-1) / RADIUS - 1
    return np.minimum(np.minimum((facing - LIMIT) / (1 - LIMIT), fit), clearance)


def wearable(people: np.ndarray) -> np.ndarray:
    """Hypothetical 90-degree horizontal field of view, level, yaw from ears to nose."""
    forward = np.column_stack((people[:, 0, 3:], np.zeros(len(people))))
    up = np.broadcast_to(np.array([0.0, 0.0, 1.0]), forward.shape)
    axes = np.stack((np.cross(forward, up), -up, forward), axis=-1)
    camera = Optics((people[:, 0, :3] + RADIUS * forward)[None], axes[None], 18.0)
    return head_margins(camera, people, wearer=True)


def view(camera: Optics, people: np.ndarray, dual: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A in the TakeOne view. B in that view, or in A's glasses if enabled."""
    margins = head_margins(camera, people)[..., :2]
    if dual:
        margins[..., 1] = np.maximum(margins[..., 1], wearable(people)[..., 1])
    margin = margins.min(axis=-1)
    accepted = margin >= 0
    # Prioritise time in frame. Soft margin breaks ties for the initial studio placement only.
    return accepted, margin


def make_people(raw: np.ndarray) -> np.ndarray | None:
    """Panoptic COCO19 nose, ears, cm (Y down) to TakeOne XYZ metres (Z up)."""
    if raw.shape != (3, 19, 4) or not np.isfinite(raw).all() or np.any(raw[:, [1, 16, 18], 3] < 0.1):
        return None
    xyz = raw[:, :, [0, 2, 1]] * np.array([0.01, 0.01, -0.01])
    ears = xyz[:, [16, 18]].mean(1)
    d = xyz[:, 1, :2] - ears[:, :2]
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(norm < 0.03):
        return None
    return np.column_stack((ears, d / norm))


def sample_indices(stamps_ms: np.ndarray) -> np.ndarray:
    """Most recent measurement at or before each tick, including the starting observation."""
    target = stamps_ms[0] + np.arange(BEATS * TICKS + 1) * round(DT * 1000)
    return np.searchsorted(stamps_ms, target, side="right") - 1


def episodes(archive: Path) -> Iterator[tuple[int, float, str, tuple[int, ...], np.ndarray]]:
    """Read regular JSON members only. No extraction. Reject gaps and reset at changes of cast."""
    run = []
    previous = None
    last_ms = -math.inf
    cast = ()
    clock = ""
    with tarfile.open(archive, "r|") as tf:
        for member in tf:
            m = FILE.fullmatch(member.name)
            if not m or not member.isfile():
                continue
            if member.size > 1_000_000:
                raise ValueError("Unexpectedly large pose member")
            index = int(m[1])
            with tf.extractfile(member) as src:
                entry = json.load(src)
            fps = entry["fpsType"]
            if fps not in FRAME_MS:
                raise ValueError(f"Unsupported clock {fps}")
            stamp = float(entry["univTime"])
            if not math.isfinite(stamp):
                raise ValueError("Non-finite pose timestamp")
            people = sorted(entry["bodies"], key=lambda p: p["id"])
            ids = tuple(p["id"] for p in people)
            frame = None
            if len(people) == len(set(ids)) == 3:
                frame = make_people(np.asarray([p["joints19"] for p in people], float).reshape(3, 19, 4))
            if (
                clock != fps
                or previous != index - 1
                or ids != cast
                or frame is None
                or abs(stamp - last_ms - FRAME_MS[fps]) > 1
            ):
                run.clear()
            previous, last_ms, cast, clock = index, stamp, ids, fps
            if frame is None:
                continue
            run.append((index, stamp, frame))
            if stamp >= run[0][1] + round(BEATS * TICKS * DT * 1000):
                indices = sample_indices(np.array([entry[1] for entry in run]))
                yield run[0][0], run[0][1], fps, ids, np.array([run[n][2] for n in indices])
                run = run[-1:]


class Motion:
    """Forward filter only. Missing people have no Kalman measurement update."""

    def __init__(self, first: np.ndarray) -> None:
        self.state = np.column_stack((first[:, :2], np.zeros_like(first[:, :2])))
        self.cov = np.stack([np.diag([0.02**2] * 2 + [follow.INIT_SPEED_SD**2] * 2) for _ in first])
        self.noise = np.eye(2) * 0.02**2

    def step(self, observed: np.ndarray) -> None:
        for i, person in enumerate(observed):
            x, cov = follow.predict(self.state[i], self.cov[i], DT, 1.5)
            if np.isfinite(person).all():
                x, cov = follow.update(x, cov, person[:2], self.noise)
            self.state[i], self.cov[i] = x, cov


def velocities(data: np.ndarray) -> np.ndarray:
    """The usual backward smoother for recorded footage would leak future motion."""
    result = np.zeros_like(data[..., :2])
    motion = Motion(data[0])
    for t, obs in enumerate(data[1:], start=1):
        motion.step(obs)
        result[t] = motion.state[:, 2:]
    return result


def features(history: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared person-centric features using the prefix only. Rows are people, independent of IDs."""
    now = history[-1]
    forward = now[:, 3:]
    axes = np.stack([forward, forward[:, ::-1] * [-1.0, 1.0]], axis=1)

    def local(x: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj->ni", axes, x)

    columns = [np.ones((3, 1)), local(velocity), local(now[:, :2].mean(0) - now[:, :2])]
    for delay in (2, 5, 10):
        then = history[max(0, len(history) - 1 - delay)]
        columns.extend([local(then[:, :2] - now[:, :2]), then[:, 2:3] - now[:, 2:3], local(then[:, 3:] - forward)])
    return np.column_stack(columns), axes


def fit(archive: Path) -> tuple[np.ndarray, int]:
    """Learn fifteen direct, local pose updates. Fixed L2 penalty, never fit on evaluation sessions."""
    inputs, labels = [], []
    for _, _, _, _, data in episodes(archive):
        speed = velocities(data)
        for k in range(len(data) - TICKS):
            x, axes = features(data[: k + 1], speed[k])
            dy = data[k + 1 : k + 1 + TICKS] - data[k]
            for block in (slice(0, 2), slice(3, 5)):
                dy[:, :, block] = np.einsum("nij,tnj->tni", axes, dy[:, :, block])
            inputs.append(x)
            labels.append(dy.transpose(1, 0, 2).reshape(3, -1))
    if not inputs:
        raise ValueError("No training clips")
    a, y = np.vstack(inputs), np.vstack(labels)
    weights = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y)
    return weights, len(a)


def rollouts(history: np.ndarray, speed: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Hypotheses in the scene frame, before selecting an optical trajectory."""
    current = np.repeat(history[-1:], TICKS, axis=0)
    ballistic = current.copy()
    ballistic[:, :, :2] += (np.arange(1, TICKS + 1) * DT)[:, None, None] * speed
    x, axes = features(history, speed)
    delta = (x @ weights).reshape(3, TICKS, 5).transpose(1, 0, 2)
    for block in (slice(0, 2), slice(3, 5)):
        delta[:, :, block] = np.einsum("nji,tnj->tni", axes, delta[:, :, block])
    predicted = current + delta
    length = np.linalg.norm(predicted[:, :, 3:], axis=-1, keepdims=True)
    predicted[:, :, 3:] = np.where(length > 1e-8, predicted[:, :, 3:] / np.maximum(length, 1e-8), current[:, :, 3:])
    return {"reactive": current, "forecast": ballistic, "learned": predicted}


def plan_step(path: Optics, prediction: np.ndarray, angle: float, dual: bool, probe: bool = False) -> tuple[int, bool]:
    """One action, one horizon. The optional probe only changes a zero vs zero tie."""
    hold, advance = (view(cameras(path, np.array([angle]), move), prediction, dual)[0].sum() for move in (False, True))
    explore = bool(probe and hold == advance == 0)
    return int(explore or advance > hold), explore


def best_possible(counts: np.ndarray) -> int:
    """Retrospective upper bound on the same action tree, never used by the controller."""
    v = np.zeros(len(counts) + 1, dtype=int)
    for b in reversed(range(len(counts))):
        v = np.maximum(counts[b, : b + 1, 0] + v[:-1], counts[b, : b + 1, 1] + v[1:])
    return int(v[0])


def observe(camera: Optics, truth: np.ndarray) -> tuple[int, np.ndarray]:
    """A simulated sensor. A knows its own pose. B/C are masked unless seen by either camera."""
    external = head_margins(camera, truth)[0] >= 0
    visible = external | (wearable(truth)[0] >= 0)
    visible[:, 0] = True
    captured = int(np.count_nonzero(external[:, 0] & visible[:, 1]))
    return captured, np.where(visible[..., None], truth, np.nan)


def partial_trial(path: Optics, data: np.ndarray, ids: list[int], initial: float, weights: np.ndarray) -> dict:
    """Replay one chosen path per policy. Only the simulator has access to the next observations."""
    truth = data[:, ids].copy()
    truth[:, :, :2] -= truth[0, :2, :2].mean(axis=0)
    scores, actions, missing = {}, {}, {}
    probes = []
    for mode in ("reactive", "forecast", "learned", "probe"):
        history = [truth[0]]
        motion = Motion(truth[0])
        total, trace = 0, []
        hidden = np.zeros(3, int)
        lost = probed = False
        for b in range(BEATS):
            angle = initial + sum(trace) * ARC
            world = rollouts(np.array(history), motion.state[:, 2:], weights)["learned" if mode == "probe" else mode]
            act, explore = plan_step(path, world, angle, True, mode == "probe" and lost and not probed)
            if explore:
                probes.append(b)
                probed = True
            trace.append(act)
            camera = cameras(path, np.array([angle]), bool(act))
            score, obs = observe(camera, truth[1 + b * TICKS : 1 + (b + 1) * TICKS])
            total += score
            for frame in obs:
                # Remember the last observed position and heading for each missing person.
                # The motion filter likewise sees no new measurement for that person.
                hidden += np.isnan(frame[:, 0])
                lost = bool(np.isnan(frame[1, 0]))
                if not lost:
                    probed = False
                motion.step(frame)
                history.append(np.where(np.isnan(frame), history[-1], frame))
        scores[mode], actions[mode], missing[mode] = total, trace, hidden.tolist()
    return dict(valid_ticks=scores, action_trace=actions, hidden_ticks=missing, probe_beats=probes)


def trial(
    path: Optics, data: np.ndarray, predictions: list[dict[str, np.ndarray]], ids: list[int], mode_name: str
) -> dict:
    if mode_name not in VIEWS:
        raise ValueError(f"Unknown view configuration {mode_name}")
    dual = mode_name != "external"
    data = data[:, ids].copy()
    origin = data[0, :2, :2].mean(axis=0)
    data[:, :, :2] -= origin
    angles = np.linspace(0, math.tau, 36, endpoint=False)
    # The first two configurations share the same starting view. Only the third
    # can use its knowledge of the wearable for the initial tripod placement.
    _, margin = view(cameras(path, angles, False), data[:1], mode_name == "coordinated")
    initial = float(angles[margin[:, 0].argmax()])
    counts = np.zeros((BEATS, BEATS, 2), int)
    moves = dict.fromkeys(METHODS[:-1], 0)
    scores = dict.fromkeys(moves, 0)
    for b in range(BEATS):
        k = b * TICKS
        options = initial + np.arange(b + 1) * ARC
        decisions = {"tripod": 0, "always_move": 1}
        for mode, world in predictions[b].items():
            prediction = world[:, ids].copy()
            prediction[:, :, :2] -= origin
            decisions[mode], _ = plan_step(path, prediction, options[moves[mode]], dual)
        for act in (0, 1):
            counts[b, : b + 1, act] = view(cameras(path, options, bool(act)), data[k + 1 : k + 1 + TICKS], dual)[0].sum(
                axis=1
            )
        for mode, act in decisions.items():
            scores[mode] += int(counts[b, moves[mode], act])
            moves[mode] += act
    scores["hindsight_bound"] = best_possible(counts)
    return dict(initial_bearing_rad=initial, valid_ticks=scores, advances=moves)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Panoptic HD COCO19 uncompressed tar")
    parser.add_argument("--train", type=Path, required=True, help="A different Panoptic COCO19 archive for fitting")
    args = parser.parse_args()
    sha, train_sha = digest(args.archive), digest(args.train)
    if sha == train_sha:
        raise ValueError("Training and evaluation must be separate archives")
    weights, n = fit(args.train)
    camera, info = compile_camera()
    rows = []
    errors = {m: [] for m in ("reactive", "forecast", "learned")}
    for start, ms, fps, cast, participants in episodes(args.archive):
        speed = velocities(participants)
        predictions = []
        for k in range(0, TICKS * BEATS, TICKS):
            future = rollouts(participants[: k + 1], speed[k], weights)
            predictions.append(future)
            target = participants[k + TICKS]
            for mode, world in future.items():
                err = np.linalg.norm(world[-1, :, :3] - target[:, :3], axis=-1)
                yaw = np.degrees(np.arccos((world[-1, :, 3:] * target[:, 3:]).sum(-1).clip(-1, 1)))
                errors[mode].extend(np.column_stack([err, yaw]))
        for a, b in permutations(range(3), 2):
            ids = [a, b, 3 - a - b]
            runs = {m: trial(camera, participants, predictions, ids, m) for m in VIEWS}
            partial = partial_trial(camera, participants, ids, runs["coordinated"]["initial_bearing_rad"], weights)
            rows.append(
                dict(
                    first_frame=start,
                    univTime_ms=ms,
                    source_clock=fps,
                    actor_ids=[cast[i] for i in ids],
                    **runs,
                    partial=partial,
                )
            )
    if not rows:
        raise ValueError("No contiguous three-person clips of the required duration")
    totals = {mode: {m: sum(r[mode]["valid_ticks"][m] for r in rows) for m in METHODS} for mode in VIEWS}
    totals["partial"] = {
        m: sum(r["partial"]["valid_ticks"][m] for r in rows) for m in rows[0]["partial"]["valid_ticks"]
    }
    result = dict(
        evaluation_code_sha256=digest(Path(__file__)),
        source=args.archive.name,
        train=args.train.name,
        source_sha256=sha,
        train_sha256=train_sha,
        train_rows=n,
        mean_error_at_1_5s={
            m: dict(metres=float(np.mean(e, axis=0)[0]), yaw_deg=float(np.mean(e, axis=0)[1]))
            for m, e in errors.items()
        },
        conditions="Recorded 3D annotations, simulated optics and head visibility only",
        camera=info,
        tick_seconds=DT,
        n_pair_clips=len(rows),
        ticks=len(rows) * BEATS * TICKS,
        counts=totals,
        trials=rows,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
