"""World-space 3D multi-object tracker with Kalman kinematics, velocity heading, and fast eviction.

Tracks road users (cars, trucks, buses, motorcycles, bicycles, pedestrians) and static road
landmarks (traffic lights) in world coordinates so actors move smoothly across frames without
leaving ghost history behind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from street_objects import ObjectObservation

# Gate distances (metres) for matching a new 3D detection to an existing track.
CLASS_GATE_M: dict[str, float] = {
    "car": 5.0,
    "truck": 7.0,
    "bus": 7.5,
    "motorcycle": 4.0,
    "bicycle": 3.5,
    "person": 3.0,
    "traffic light": 3.5,
}
# Compatible vehicle groups (e.g. a distant SUV briefly oscillating between car and truck).
CLASS_GROUPS: dict[str, str] = {
    "car": "four_wheel",
    "truck": "four_wheel",
    "bus": "four_wheel",
    "motorcycle": "two_wheel",
    "bicycle": "two_wheel",
    "person": "person",
    "traffic light": "signal",
}


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _blend_angle(current: float, target: float, alpha: float) -> float:
    diff = _wrap_angle(target - current)
    return _wrap_angle(current + alpha * diff)


def velocity_to_yaw(vx: float, vz: float) -> float:
    """Three.js Y-axis heading angle (radians) where yaw=0 faces -Z and local forward is (-sin(yaw), 0, -cos(yaw))."""
    return math.atan2(-vx, -vz)


def ego_forward_yaw(c2w_gl: np.ndarray) -> float:
    """Default world yaw matching the ego camera's forward direction (-Z axis of c2w_gl)."""
    fwd = -c2w_gl[:3, 2]
    return velocity_to_yaw(float(fwd[0]), float(fwd[2]))


def rollout_ego_xz(
    ego_pos: np.ndarray,
    ego_yaw: float,
    speed_mps: float,
    yaw_rate_rps: float,
    horizons_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5),
) -> list[tuple[float, float]]:
    """Bicycle/constant-turn-rate 2D ego trajectory rollout in world XZ."""
    x, z = float(ego_pos[0]), float(ego_pos[2])
    out: list[tuple[float, float]] = []
    if speed_mps < 0.25:
        return [(x, z) for _ in horizons_s]
    for t in horizons_s:
        if abs(yaw_rate_rps) < 1e-3:
            out.append((x - math.sin(ego_yaw) * speed_mps * t, z - math.cos(ego_yaw) * speed_mps * t))
        else:
            r = speed_mps / yaw_rate_rps
            theta = ego_yaw + yaw_rate_rps * t
            # Integrate dx/dt = -v*sin(theta), dz/dt = -v*cos(theta).
            nx = x + r * (math.cos(theta) - math.cos(ego_yaw))
            nz = z - r * (math.sin(theta) - math.sin(ego_yaw))
            out.append((nx, nz))
    return out


def predict_actor_rollout(
    pos: np.ndarray,
    vel: np.ndarray,
    dynamic: bool,
    size_whl: np.ndarray,
    ego_rollout: list[tuple[float, float]],
    horizons_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5),
) -> tuple[list[list[float]], float]:
    """Predict future world [x, z] waypoints and near-horizon ego-conflict risk in [0, 1]."""
    if not dynamic:
        return [], 0.0
    vx, vz = float(vel[0]), float(vel[2])
    speed = math.hypot(vx, vz)
    px, pz = float(pos[0]), float(pos[2])
    future: list[list[float]] = []
    # Mild damping prevents unbounded overshoot on monocular range spikes over 2.5 s.
    min_sep = float("inf")
    safety_r = 0.5 * float(size_whl[0]) + 1.4
    for t, (ex, ez) in zip(horizons_s, ego_rollout, strict=True):
        eff_t = (1.0 - math.exp(-0.22 * t)) / 0.22
        fx = px + vx * eff_t
        fz = pz + vz * eff_t
        if speed >= 0.75:
            future.append([round(fx, 2), round(fz, 2)])
        sep = math.hypot(fx - ex, fz - ez)
        if sep < min_sep:
            min_sep = sep
    # Conflict score rises sharply as predicted minimum separation approaches the vehicle envelope.
    risk = (
        float(np.clip(1.0 - (min_sep - safety_r) / 4.5, 0.0, 1.0)) if speed >= 0.4 or min_sep < safety_r + 2.5 else 0.0
    )
    return future, round(risk, 3)


@dataclass
class _Track:
    track_id: int
    label: str
    dynamic: bool
    confidence: float
    box: tuple[float, float, float, float]
    # 6D Kalman state [x, y, z, vx, vy, vz] in world metres and m/s.
    state: np.ndarray
    cov: np.ndarray
    yaw: float
    has_velocity_yaw: bool
    size_whl: np.ndarray
    color_rgb: np.ndarray
    brake: float
    prev_speed: float
    age: int = 1
    missed: int = 0


class ActorTracker:
    """World-space 3D Kalman tracker with two-stage Hungarian matching and strict eviction."""

    def __init__(
        self,
        *,
        max_tracks: int = 24,
        max_missed: int = 3,
        max_range_m: float = 65.0,
    ) -> None:
        self._max_tracks = max_tracks
        self._max_missed = max_missed
        self._max_range_m = max_range_m
        self._tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _predict_track(self, track: _Track, dt: float) -> None:
        if not track.dynamic:
            track.state[3:] = 0.0
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # Mild velocity damping prevents runaway extrapolation during brief occlusions.
        damp = math.exp(-0.35 * dt)
        F[3, 3] = F[4, 4] = F[5, 5] = damp
        track.state = F @ track.state
        q_pos = (0.35 * dt) ** 2
        q_vel = (2.8 * dt) ** 2
        Q = np.diag([q_pos, q_pos * 0.25, q_pos, q_vel, q_vel * 0.15, q_vel])
        track.cov = F @ track.cov @ F.T + Q

    def _update_track(
        self,
        track: _Track,
        obs: ObjectObservation,
        world_xyz: np.ndarray,
        range_m: float,
        ground_y: float,
        dt: float,
    ) -> None:
        meas = world_xyz.copy()
        if track.dynamic:
            # Ground dynamic road users cleanly near the estimated road plane while preserving height cues.
            meas[1] = 0.72 * ground_y + 0.28 * meas[1]

        # Monocular depth uncertainty scales roughly with range^2 along ray; lateral error scales with range.
        sigma_lat = max(0.28, 0.045 * range_m)
        sigma_rad = max(0.45, 0.09 * range_m)
        R = np.diag([sigma_lat**2, (sigma_lat * 0.6) ** 2, sigma_rad**2])
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0

        y_res = meas - track.state[:3]
        S = H @ track.cov @ H.T + R
        K = track.cov @ H.T @ np.linalg.inv(S)
        track.state = track.state + K @ y_res
        track.cov = (np.eye(6) - K @ H) @ track.cov
        if not track.dynamic:
            track.state[3:] = 0.0
        else:
            # Cap implausible monocular depth-spike velocities (> 35 m/s = 126 km/h).
            speed = float(np.linalg.norm(track.state[3:]))
            if speed > 35.0:
                track.state[3:] *= 35.0 / speed
            track.state[4] = float(np.clip(track.state[4], -1.0, 1.0))

        # Update heading smoothly from ground velocity once the object clearly moves,
        # and gently align stationary/slow vehicles with the road heading so depth jitter never twists cars sideways.
        vx, vz = float(track.state[3]), float(track.state[5])
        horiz_speed = math.hypot(vx, vz)
        if track.dynamic and horiz_speed > 1.85:
            target_yaw = velocity_to_yaw(vx, vz)
            if not track.has_velocity_yaw:
                track.yaw = target_yaw
                track.has_velocity_yaw = True
            else:
                alpha = 0.42 if horiz_speed > 3.5 else 0.16
                track.yaw = _blend_angle(track.yaw, target_yaw, alpha)

        # Combine deceleration heuristic with visual taillight red-glow intensity.
        decel = (track.prev_speed - horiz_speed) / max(dt, 1.0 / 30.0)
        decel_cue = float(np.clip((decel - 1.2) / 3.5, 0.0, 1.0)) if track.dynamic and track.age >= 3 else 0.0
        target_brake = max(obs.brake, decel_cue) if track.dynamic else obs.brake
        track.brake = float(np.clip(0.55 * track.brake + 0.45 * target_brake, 0.0, 1.0))
        track.prev_speed = horiz_speed

        # Smooth label confidence, physical size, and sampled sRGB body color.
        if obs.confidence >= track.confidence - 0.1:
            track.label = obs.label
        track.confidence = 0.55 * track.confidence + 0.45 * obs.confidence
        track.box = obs.box
        track.size_whl = 0.78 * track.size_whl + 0.22 * np.asarray(obs.size_whl, dtype=np.float64)
        track.color_rgb = 0.72 * track.color_rgb + 0.28 * np.asarray(obs.color_rgb, dtype=np.float64)
        track.age += 1
        track.missed = 0

    def _spawn(
        self,
        obs: ObjectObservation,
        world_xyz: np.ndarray,
        default_yaw: float,
        ground_y: float,
    ) -> _Track:
        pos = world_xyz.copy()
        if obs.dynamic:
            pos[1] = 0.75 * ground_y + 0.25 * pos[1]
        state = np.array([pos[0], pos[1], pos[2], 0.0, 0.0, 0.0], dtype=np.float64)
        cov = np.diag([1.2, 0.5, 1.8, 9.0, 1.0, 9.0])
        track = _Track(
            track_id=self._next_id,
            label=obs.label,
            dynamic=obs.dynamic,
            confidence=obs.confidence,
            box=obs.box,
            state=state,
            cov=cov,
            yaw=default_yaw,
            has_velocity_yaw=False,
            size_whl=np.asarray(obs.size_whl, dtype=np.float64),
            color_rgb=np.asarray(obs.color_rgb, dtype=np.float64),
            brake=obs.brake,
            prev_speed=0.0,
        )
        self._next_id += 1
        return track

    def update(
        self,
        observations: list[ObjectObservation],
        c2w_gl: np.ndarray,
        ground_y: float,
        dt_s: float,
        *,
        ego_speed_mps: float = 0.0,
        ego_yaw_rate_rps: float = 0.0,
    ) -> list[dict]:
        """Advance all tracks to the current timestamp, match observations, predict 2.5s rollouts, and evict stale actors."""
        dt = float(np.clip(dt_s, 1.0 / 60.0, 1.0))
        rot = c2w_gl[:3, :3]
        eye = c2w_gl[:3, 3]
        default_yaw = ego_forward_yaw(c2w_gl)
        ego_rollout = rollout_ego_xz(eye, default_yaw, ego_speed_mps, ego_yaw_rate_rps)

        # 1. Predict all active tracks forward to current frame.
        for track in self._tracks:
            self._predict_track(track, dt)

        # 2. Lift valid observations with depth into world coordinates and run 3D NMS deduplication.
        raw_valid: list[tuple[ObjectObservation, np.ndarray, float]] = []
        for obs in observations:
            if obs.cam_xyz is None or obs.depth_m is None or obs.depth_m > self._max_range_m:
                continue
            cam_p = np.asarray(obs.cam_xyz, dtype=np.float64)
            world_p = cam_p @ rot.T + eye
            raw_valid.append((obs, world_p, float(obs.depth_m)))
        raw_valid.sort(key=lambda item: -item[0].confidence)

        ego_fwd = np.array([-math.sin(default_yaw), 0.0, -math.cos(default_yaw)], dtype=np.float64)
        ego_right = np.array([math.cos(default_yaw), 0.0, -math.sin(default_yaw)], dtype=np.float64)

        valid_obs: list[tuple[ObjectObservation, np.ndarray, float]] = []
        for obs, world_p, range_m in raw_valid:
            grp = CLASS_GROUPS.get(obs.label, obs.label)
            dup = False
            for kept_obs, kept_p, _ in valid_obs:
                if CLASS_GROUPS.get(kept_obs.label, kept_obs.label) != grp:
                    continue
                rel = world_p - kept_p
                if grp == "signal":
                    if math.hypot(float(rel[0]), float(rel[2])) < 5.5:
                        dup = True
                        break
                elif grp == "four_wheel":
                    d_lat = abs(float(np.dot(rel, ego_right)))
                    d_fwd = abs(float(np.dot(rel, ego_fwd)))
                    if d_lat < 2.1 and d_fwd < 4.2:
                        dup = True
                        break
            if not dup:
                valid_obs.append((obs, world_p, range_m))

        # 3. Hungarian matching on combined 3D distance + 2D box IoU.
        matched_tracks: set[int] = set()
        matched_obs: set[int] = set()
        if self._tracks and valid_obs:
            large = 1e6
            cost = np.full((len(self._tracks), len(valid_obs)), large, dtype=np.float64)
            for ti, track in enumerate(self._tracks):
                gate = CLASS_GATE_M.get(track.label, 4.5)
                group_t = CLASS_GROUPS.get(track.label, track.label)
                for oi, (obs, world_p, range_m) in enumerate(valid_obs):
                    if CLASS_GROUPS.get(obs.label, obs.label) != group_t:
                        continue
                    dist_xz = math.hypot(
                        float(world_p[0] - track.state[0]),
                        float(world_p[2] - track.state[2]),
                    )
                    iou = _box_iou(track.box, obs.box)
                    # Allow slightly wider 3D gate at longer monocular ranges or strong 2D overlap.
                    eff_gate = max(gate, 0.18 * range_m)
                    if dist_xz <= eff_gate or (iou >= 0.25 and dist_xz <= eff_gate * 1.75):
                        cost[ti, oi] = dist_xz / max(eff_gate, 1.0) - 0.65 * iou
            rows, cols = linear_sum_assignment(cost)
            for ti, oi in zip(rows.tolist(), cols.tolist(), strict=True):
                if cost[ti, oi] < large * 0.5:
                    obs, world_p, range_m = valid_obs[oi]
                    self._update_track(self._tracks[ti], obs, world_p, range_m, ground_y, dt)
                    matched_tracks.add(ti)
                    matched_obs.add(oi)

        # 4. Age out unmatched tracks immediately once max_missed exceeded or out of range.
        survivors: list[_Track] = []
        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.missed += 1
            dist_from_ego = float(np.linalg.norm(track.state[:3] - eye))
            if track.missed <= self._max_missed and dist_from_ego <= self._max_range_m + 5.0:
                survivors.append(track)

        # 5. Spawn new tracks for unmatched high-confidence observations.
        for oi, (obs, world_p, _) in enumerate(valid_obs):
            if oi in matched_obs:
                continue
            min_spawn = 0.72 if obs.label == "person" else 0.60
            if obs.confidence >= min_spawn and len(survivors) < self._max_tracks:
                survivors.append(self._spawn(obs, world_p, default_yaw, ground_y))

        # Rank by recency and confidence, then enforce 3D physical non-overlap, ego clearance, and clean signal cap.
        survivors.sort(key=lambda t: (t.missed, -t.age, -t.confidence))

        clean_tracks: list[_Track] = []
        kept_vehicles: list[_Track] = []
        signal_count = 0
        for track in survivors:
            if len(clean_tracks) >= self._max_tracks:
                break
            grp = CLASS_GROUPS.get(track.label, track.label)
            if grp == "signal":
                if signal_count >= 4:
                    continue
                too_close = any(
                    CLASS_GROUPS.get(other.label, other.label) == "signal"
                    and math.hypot(float(track.state[0] - other.state[0]), float(track.state[2] - other.state[2])) < 5.5
                    for other in clean_tracks
                )
                if too_close:
                    continue
                signal_count += 1
                clean_tracks.append(track)
                continue

            if grp == "four_wheel" and track.dynamic:
                # Pull slow/stationary cars softly toward clean lane alignment (same-direction or oncoming).
                horiz_speed = math.hypot(float(track.state[3]), float(track.state[5]))
                if horiz_speed < 1.35 and not track.has_velocity_yaw:
                    same_diff = abs(_wrap_angle(default_yaw - track.yaw))
                    opp_yaw = _wrap_angle(default_yaw + math.pi)
                    opp_diff = abs(_wrap_angle(opp_yaw - track.yaw))
                    lane_yaw = default_yaw if same_diff <= opp_diff else opp_yaw
                    track.yaw = _blend_angle(track.yaw, lane_yaw, 0.35)

                # Enforce ego bumper clearance so noisy near-range depth never puts a car inside ego's hood.
                rel_ego = track.state[:3] - eye
                lat_e = float(np.dot(rel_ego, ego_right))
                fwd_e = float(np.dot(rel_ego, ego_fwd))
                min_ego_fwd = 0.5 * float(track.size_whl[2]) + 3.2
                if abs(lat_e) < 1.55 and 0.0 < fwd_e < min_ego_fwd:
                    push = min_ego_fwd - fwd_e
                    track.state[0] += ego_fwd[0] * push
                    track.state[2] += ego_fwd[2] * push

                # Deduplicate overlapping ghost tracks and separate close cars to guarantee zero visual clipping.
                suppressed = False
                for other in kept_vehicles:
                    rel = track.state[:3] - other.state[:3]
                    d_lat = float(np.dot(rel, ego_right))
                    d_fwd = float(np.dot(rel, ego_fwd))
                    if math.hypot(d_lat, d_fwd) < 2.05:
                        suppressed = True
                        break
                    min_lat = 0.5 * float(track.size_whl[0] + other.size_whl[0]) + 0.45
                    min_fwd = 0.5 * float(track.size_whl[2] + other.size_whl[2]) + 0.70
                    if abs(d_lat) < min_lat and abs(d_fwd) < min_fwd:
                        pen_lat = min_lat - abs(d_lat)
                        pen_fwd = min_fwd - abs(d_fwd)
                        if pen_lat <= pen_fwd:
                            sign = 1.0 if d_lat >= 0.0 else -1.0
                            track.state[0] += ego_right[0] * sign * pen_lat
                            track.state[2] += ego_right[2] * sign * pen_lat
                        else:
                            sign = 1.0 if d_fwd >= 0.0 else -1.0
                            track.state[0] += ego_fwd[0] * sign * pen_fwd
                            track.state[2] += ego_fwd[2] * sign * pen_fwd

                # Re-check ego bumper clearance after pair separation so no car is pushed into ego's hood.
                rel_ego = track.state[:3] - eye
                lat_e = float(np.dot(rel_ego, ego_right))
                fwd_e = float(np.dot(rel_ego, ego_fwd))
                if abs(lat_e) < 1.55 and 0.0 < fwd_e < min_ego_fwd:
                    # If wedged right between ego and another car straight ahead, suppress the noisy ghost;
                    # otherwise push smoothly forward to safe bumper clearance.
                    blocked_ahead = any(
                        abs(float(np.dot(other.state[:3] - eye, ego_right))) < 1.8
                        and abs(float(np.dot(other.state[:3] - eye, ego_fwd)) - min_ego_fwd)
                        < float(track.size_whl[2]) + 0.8
                        for other in kept_vehicles
                    )
                    if blocked_ahead:
                        suppressed = True
                    else:
                        push = min_ego_fwd - fwd_e
                        track.state[0] += ego_fwd[0] * push
                        track.state[2] += ego_fwd[2] * push

                if suppressed:
                    continue
                kept_vehicles.append(track)

            clean_tracks.append(track)

        self._tracks = clean_tracks

        out: list[dict] = []
        for t in self._tracks:
            future, risk = predict_actor_rollout(t.state[:3], t.state[3:], t.dynamic, t.size_whl, ego_rollout)
            out.append(
                {
                    "id": t.track_id,
                    "label": t.label,
                    "dynamic": t.dynamic,
                    "confidence": round(float(np.clip(t.confidence, 0.0, 1.0)), 4),
                    "box": [round(float(v), 4) for v in t.box],
                    "position": [round(float(v), 3) for v in t.state[:3]],
                    "velocity": [round(float(v), 3) for v in t.state[3:]],
                    "yaw": round(float(t.yaw), 4),
                    "size": [round(float(v), 3) for v in t.size_whl],
                    "color": [int(np.clip(round(v), 0, 255)) for v in t.color_rgb],
                    "brake": round(float(np.clip(t.brake, 0.0, 1.0)), 3),
                    "risk": risk,
                    "future": future,
                    "age": t.age,
                    "missed": t.missed,
                }
            )
        return out
