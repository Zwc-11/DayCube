"""Small synthetic checks. No TakeOne installation, network, recordings or devices."""

from __future__ import annotations

import io
import json
import tarfile
from itertools import product
from pathlib import Path

import numpy as np
import two_shot as shot


def camera() -> shot.Optics:
    # At y=0, facing +Y with +Z up.
    axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    return shot.Optics(np.array([[[0, 0, 1.5]]]), axes[None, None], 35)


def group() -> np.ndarray:
    return np.array([[[-0.35, 2, 1.5, 0, -1], [0.35, 2, 1.5, 0, -1], [3, 5, 1.5, 0, 1]]])


def test_projection_detects_occlusion_frustum_and_back_of_head() -> None:
    people = group()
    assert shot.view(camera(), people)[0].item()
    for index, value in [(2, [-0.175, 1, 1.5, 0, 1]), (1, [2, 2, 1.5, 0, -1]), (1, [0.35, 2, 1.5, 0, 1])]:
        modified = people.copy()
        modified[0, index] = value
        assert not shot.view(camera(), modified)[0].item()


def test_glasses_only_contribute_the_partner() -> None:
    people = group()
    people[0, 0, 0] = 0
    people[0, 1] = [0.35, 0.8, 1.5, 0, 1]
    assert not shot.view(camera(), people)[0].item()
    assert shot.view(camera(), people, dual=True)[0].item()
    people[0, 2] = [0, 1, 1.5, 0, 1]  # Someone blocks the camera's view of the wearer.
    assert not shot.view(camera(), people, dual=True)[0].item()


def test_masked_sensor_reports_only_visible_people_and_self_motion() -> None:
    people = np.repeat(group(), 3, axis=0)
    people[1, 0, 3:] = [0, 1]  # A can still measure its own pose.
    people[2, 1, :2] = [20, 2]  # B leaves both views.
    total, observed = shot.observe(camera(), people)
    assert total == shot.view(camera(), people, dual=True)[0].sum() == 1
    np.testing.assert_array_equal(observed[:, 0], people[:, 0])
    assert np.isnan(observed[2, 1:]).all()
    other = people.copy()
    other[2, 1, 0] = 30
    np.testing.assert_array_equal(shot.observe(camera(), other)[1], observed)


def test_partial_controller_cannot_react_to_future_or_invisible_movement() -> None:
    pose = camera()
    path = shot.Optics(np.repeat([[0, -2, 1.5]], 16, axis=0), np.repeat(pose.axes[0], 16, axis=0), 35)
    base = np.repeat(group(), 121, axis=0)
    x, _ = shot.features(base[:1], np.zeros((3, 2)))
    weights = np.zeros((x.shape[1], shot.TICKS * 5))
    run = shot.partial_trial(path, base, [0, 1, 2], 0.0, weights)
    assert run["valid_ticks"] == {"learned": 120, "reactive": 120, "forecast": 120, "probe": 120}
    assert run["probe_beats"] == []
    assert run["action_trace"]["learned"] == [0] * 8  # Stay still on a tie.
    assert run["hidden_ticks"]["learned"] == [0, 0, 120]
    base[1:, 2, 0] = 30
    assert shot.partial_trial(path, base, [0, 1, 2], 0.0, weights) == run


def test_one_probe_per_uninterrupted_absence() -> None:
    pose = camera()
    path = shot.Optics(np.repeat([[0, -2, 1.5]], 16, axis=0), np.repeat(pose.axes[0], 16, axis=0), 35)
    data = np.repeat(group(), 121, axis=0)
    data[:, 1, 3:] = [0, 1]  # B faces away from both cameras.
    x, _ = shot.features(data[:1], np.zeros((3, 2)))
    weights = np.zeros((x.shape[1], shot.TICKS * 5))
    result = shot.partial_trial(path, data, [0, 1, 2], 0.0, weights)
    assert result["probe_beats"] == [1]
    assert result["action_trace"]["learned"] == [0] * 8
    assert result["action_trace"]["probe"] == [0, 1, 0, 0, 0, 0, 0, 0]


def joints() -> np.ndarray:
    raw = np.zeros((3, 19, 4))
    raw[:, [1, 16, 18], :] = [10, -170, 50, 0.9]
    raw[:, 1, 2] += 10
    return raw


def test_converts_centimetres_and_rejects_missing_or_ambiguous_heading() -> None:
    raw = joints()
    np.testing.assert_allclose(shot.make_people(raw)[0], [0.1, 0.5, 1.7, 0, 1])
    raw[0, 16, 3] = 0
    assert shot.make_people(raw) is None
    raw = joints()
    raw[0, 1] = raw[0, 16]
    assert shot.make_people(raw) is None


def test_sample_is_never_from_the_future_and_respects_offsets() -> None:
    for step in shot.FRAME_MS.values():
        times = 12345.6 + np.arange(400) * step
        used = shot.sample_indices(times)
        tick = times[0] + 100 * np.arange(121)
        assert np.all(times[used] <= tick)
        assert np.all(times[used + 1] > tick)


def test_archive_breaks_on_missing_source_frame_or_changed_cast(tmp_path: Path) -> None:
    archive = tmp_path / "synthetic.tar"
    xyz = joints()[0].ravel().tolist()
    with tarfile.open(archive, "w") as tf:
        for i in [0, *range(2, 304)]:
            ids = [9, 5, 1] if i < 3 else [11, 1, 5]
            record = dict(fpsType="vga_25", univTime=i * 40 + 2.0, bodies=[dict(id=k, joints19=xyz) for k in ids])
            member = tarfile.TarInfo(f"hdPose3d_stage1_coco19/body3DScene_{i:08}.json")
            payload = json.dumps(record).encode()
            member.size = len(payload)
            tf.addfile(member, io.BytesIO(payload))
    [(start, ms, clock, cast, data)] = list(shot.episodes(archive))
    assert (start, ms, clock, cast) == (3, 122.0, "vga_25", (1, 5, 11))
    assert data.shape == (121, 3, 5)
    weights, rows = shot.fit(archive)
    assert rows == 318
    np.testing.assert_allclose(weights, 0)


def test_rollouts_use_only_prefix_and_rotate_local_deltas() -> None:
    observed = np.repeat(group(), 30, axis=0)
    observed[:, 0, 1] += 0.01 * np.arange(len(observed))
    prefix = observed[:14]
    observed[14:, :, 0] += 10
    speed = shot.velocities(prefix)
    np.testing.assert_allclose(shot.velocities(observed)[:14], speed)
    x, _ = shot.features(prefix, speed[-1])
    weights = np.zeros((x.shape[1], shot.TICKS * 5))
    weights[0, 0::5] = 0.2  # Forward in the frame of each actor
    weights[0, 4::5] = 0.5
    worlds = shot.rollouts(prefix, speed[-1], weights)
    np.testing.assert_allclose(worlds["forecast"][-1, :, :2], prefix[-1, :, :2] + 1.5 * speed[-1])
    np.testing.assert_allclose(worlds["learned"][-1, :, :2], prefix[-1, :, :2] + 0.2 * prefix[-1, :, 3:])
    np.testing.assert_allclose(np.linalg.norm(worlds["learned"][:, :, 3:], axis=-1), 1.0)


def test_retrospective_bound_matches_exhaustive_search() -> None:
    counts = np.random.default_rng(4).integers(0, 16, size=(8, 8, 2))
    best = max(
        sum(counts[i, sum(path[:i]), action] for i, action in enumerate(path)) for path in product([0, 1], repeat=8)
    )
    assert shot.best_possible(counts) == best
