"""Temporal corroboration and failure isolation for an optional 3D replay."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ingest.splat.replay import corroborated, corroborated_prefixes, prepare_replay
from ingest.vault import Vault


def test_support_requires_two_distinct_views_with_aligned_colour_and_depth() -> None:
    depth = np.full((3, 2, 6), 3.0)
    confidence = np.full_like(depth, 2)
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    k = np.tile([1.0, 1.0, 0.5, 0.5], (3, 1))
    # First pair agrees. In the third view a nearer occluder abstains, a
    # farther return vetoes, a missing return abstains.
    depth[2, 0, :3] = [1, 5, 0]
    confidence[0, 0, 3] = 0
    rgb[0, 0, 4] = 255
    depth[0, 0, 5] = 0
    keep = corroborated(depth, confidence, rgb, poses, k, np.array([0, 0.5, 1.1]))
    assert keep[0, 0].tolist() == [True, False, True, False, False, False]
    assert keep[0, 1].all()
    assert not corroborated(depth, confidence, rgb, poses, k, np.array([0, 3, 6])).any()


def test_support_uses_camera_translation_and_normalized_intrinsics() -> None:
    depth = np.full((2, 3, 4), 2.0)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = 0.5  # one pixel right at 2 metres and focal length 4 px
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    rgb[0, :, 1::2] = 255
    rgb[1, :, ::2] = 255
    keep = corroborated(depth, np.ones_like(depth), rgb, poses, np.tile([1, 1, 0.5, 0.5], (2, 1)), np.array([0, 1]))
    assert keep[0, 1].tolist() == [False, True, True, True]
    assert keep[1, 1].tolist() == [True, True, True, False]


def test_corroborated_prefixes_match_recomputing_every_prefix_exactly() -> None:
    rng = np.random.default_rng(11)
    n, h, w = 6, 8, 10
    depth = np.full((n, h, w), 4.0, dtype=np.float32)
    confidence = np.full((n, h, w), 2, dtype=np.uint8)
    rgb = np.full((n, h, w, 3), 120, dtype=np.uint8)
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    times = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0], dtype=np.float64)
    intrinsics = np.tile([1.0, 1.0, 0.5, 0.5], (n, 1))
    # Moving foreground object sweeps across columns so later frames contradict earlier positions.
    for i in range(n):
        c0 = min(w - 2, i)
        depth[i, 2:6, c0 : c0 + 2] = 1.6
        rgb[i, 2:6, c0 : c0 + 2] = [230, 40, 40]
        # Occasional missing depth and low confidence
        if i % 2 == 1:
            depth[i, 0, rng.integers(0, w)] = 0.0
            confidence[i, 7, i] = 0

    sup_full, sup_0, sup_1 = corroborated_prefixes(depth, confidence, rgb, poses, intrinsics, times)
    # Full corroboration equals legacy corroborated() bit-for-bit.
    assert np.array_equal(sup_full, corroborated(depth, confidence, rgb, poses, intrinsics, times))
    # Frame 0 never has past voters, so causal support_0[0] must be completely empty.
    assert not sup_0[0].any()

    # For every prefix length m = 1..n, recompute corroborated() with zero future access and verify bit-exact match.
    for m in range(1, n + 1):
        prefix_sup = corroborated(depth[:m], confidence[:m], rgb[:m], poses[:m], intrinsics[:m], times[:m])
        for i in range(m):
            if i == m - 1:
                expected = sup_0[i]
            elif i == m - 2:
                expected = sup_1[i]
            else:
                expected = sup_full[i]
            assert np.array_equal(prefix_sup[i], expected), f"Prefix m={m} frame i={i} mismatch"


def test_bad_replay_never_blocks_video_or_returns_another_moments_assets(vault: Vault, client: TestClient) -> None:
    day, name = "2026-10-20", "mo_001"
    folder = vault.day_path(day) / "moments" / name
    vault.write_json(folder / "scene.json", {"kind": "camera-path", "video": "video.mp4"})
    frame = {
        "frame": 0,
        "t": 0,
        "position": [0, 0, 0],
        "up": [0, 1, 0],
        "forward": [0, 0, -1],
        "fx": 1,
        "fy": 1,
        "cx": 0.5,
        "cy": 0.5,
        "lift_m": 0.4,
    }
    index = {
        "moment": name,
        "revision": "a" * 32,
        "width": 8,
        "height": 6,
        "depth_source": "model",
        "frames": [frame, {**frame, "frame": 1, "t": 0.56}],
    }
    for bad in [{"frames": [frame, frame]}, {"moment": "mo_002"}, {"revision": "../outside"}, {"width": 4096}]:
        vault.write_json(folder / "replay" / "index.json", {**index, **bad})
        result = client.get(f"/moment/{name}?date={day}").json()
        assert result["replay_error"] and "replay" not in result
        assert result["scene"]["video"] == "video.mp4"
    vault.write_json(folder / "replay" / "index.json", index)
    assert client.get(f"/moment/{name}?date={day}").json()["replay"] == index
    with pytest.raises(ValueError, match="moment"):
        prepare_replay(vault, day, "../outside")
