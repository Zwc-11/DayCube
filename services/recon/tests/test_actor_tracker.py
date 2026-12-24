from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from actor_tracker import ActorTracker, velocity_to_yaw  # noqa: E402
from street_objects import ObjectObservation  # noqa: E402


def _obs(
    x: float,
    z: float,
    *,
    label: str = "car",
    dynamic: bool = True,
    y: float = -1.55,
    color: tuple[int, int, int] = (200, 40, 40),
) -> ObjectObservation:
    u = float(np.clip(0.5 + x / max(abs(z), 1.0) * 0.4, 0.05, 0.90))
    return ObjectObservation(
        label=label,
        dynamic=dynamic,
        confidence=0.92,
        box=(u, 0.4, min(0.98, u + 0.08), 0.7),
        depth_m=abs(z),
        cam_xyz=(x, y, z),
        size_whl=(1.85, 1.48, 4.35),
        color_rgb=color,
        brake=0.0,
    )


def test_velocity_to_yaw_matches_threejs_forward_convention() -> None:
    # Local forward is (0, 0, -1). Rotating by yaw around +Y gives (-sin(yaw), 0, -cos(yaw)).
    for vx, vz in [(0.0, -5.0), (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (3.0, -4.0)]:
        yaw = velocity_to_yaw(vx, vz)
        speed = math.hypot(vx, vz)
        assert math.isclose(-math.sin(yaw), vx / speed, abs_tol=1e-6)
        assert math.isclose(-math.cos(yaw), vz / speed, abs_tol=1e-6)


def test_tracker_preserves_id_converges_heading_and_evicts_gone_car() -> None:
    tracker = ActorTracker(max_missed=2)
    eye = np.eye(4)
    # Car drives rightward (+X) across an intersection at 10 m/s, 12 m ahead (-Z = -12).
    track_id = None
    for step in range(8):
        x = -4.0 + step * 1.0  # 1 m per 0.1 s = 10 m/s
        actors = tracker.update([_obs(x, -12.0)], eye, ground_y=-1.55, dt_s=0.1)
        assert len(actors) == 1
        if track_id is None:
            track_id = actors[0]["id"]
        else:
            assert actors[0]["id"] == track_id

    # Velocity should point strongly along +X, yaw near -pi/2, and future rollout extends along +X.
    last = actors[0]
    assert last["velocity"][0] > 5.0
    assert abs(last["yaw"] - (-math.pi / 2)) < 0.25
    assert last["color"] == [200, 40, 40]
    assert len(last["future"]) == 5
    assert last["future"][-1][0] > last["position"][0] + 8.0

    # Once the car leaves the view, it is evicted cleanly after max_missed frames.
    assert len(tracker.update([], eye, ground_y=-1.55, dt_s=0.1)) == 1
    assert len(tracker.update([], eye, ground_y=-1.55, dt_s=0.1)) == 1
    assert tracker.update([], eye, ground_y=-1.55, dt_s=0.1) == []


def test_world_model_flags_predicted_ego_corridor_conflict() -> None:
    tracker = ActorTracker()
    eye = np.eye(4)
    # Car crosses from right to left right across the ego forward corridor (z = -10 m) while ego drives 5 m/s forward.
    actors = []
    for step in range(6):
        x = 6.0 - step * 0.6  # moving toward x = 0 at -6 m/s
        actors = tracker.update(
            [_obs(x, -10.0)],
            eye,
            ground_y=-1.55,
            dt_s=0.1,
            ego_speed_mps=5.0,
            ego_yaw_rate_rps=0.0,
        )
    assert len(actors) == 1
    assert actors[0]["risk"] > 0.45


def test_static_traffic_light_stays_anchored_with_zero_velocity() -> None:
    tracker = ActorTracker()
    eye = np.eye(4)
    for step in range(5):
        jitter = 0.05 * (1 if step % 2 else -1)
        actors = tracker.update(
            [_obs(2.0 + jitter, -18.0, label="traffic light", dynamic=False, y=3.0, color=(240, 30, 30))],
            eye,
            ground_y=-1.55,
            dt_s=0.1,
        )
    assert len(actors) == 1
    assert actors[0]["dynamic"] is False
    assert actors[0]["velocity"] == [0.0, 0.0, 0.0]


def test_tracker_prevents_vehicle_pileups_and_caps_duplicate_signals() -> None:
    tracker = ActorTracker()
    eye = np.eye(4)
    # Two near-duplicate car detections + one car dangerously inside ego hood + 6 duplicate traffic lights.
    obs = [
        _obs(0.1, -10.0, label="car", dynamic=True),
        _obs(0.8, -11.2, label="car", dynamic=True),
        _obs(0.0, -2.5, label="car", dynamic=True),  # inside ego bumper clearance
        _obs(-3.0, -14.0, label="car", dynamic=True),
        _obs(-2.1, -15.5, label="car", dynamic=True),  # overlapping adjacent car
        _obs(0.0, -15.0, label="traffic light", dynamic=False, y=3.0),
        _obs(1.0, -16.0, label="traffic light", dynamic=False, y=3.0),
        _obs(2.0, -15.5, label="traffic light", dynamic=False, y=3.0),
        _obs(8.0, -16.0, label="traffic light", dynamic=False, y=3.0),
        _obs(-8.0, -16.0, label="traffic light", dynamic=False, y=3.0),
        _obs(0.0, -24.0, label="traffic light", dynamic=False, y=3.0),
        _obs(8.0, -24.0, label="traffic light", dynamic=False, y=3.0),
    ]
    actors = tracker.update(obs, eye, ground_y=-1.55, dt_s=0.1)
    cars = [a for a in actors if a["label"] == "car"]
    signals = [a for a in actors if a["label"] == "traffic light"]
    assert len(signals) <= 4
    # No car may clip inside ego's front bumper envelope.
    for car in cars:
        if abs(car["position"][0]) < 1.55:
            assert -car["position"][2] >= 5.0
    # No two remaining cars may overlap physically.
    for i in range(len(cars)):
        for j in range(i + 1, len(cars)):
            dx = abs(cars[i]["position"][0] - cars[j]["position"][0])
            dz = abs(cars[i]["position"][2] - cars[j]["position"][2])
            assert dx >= 2.0 or dz >= 4.2
