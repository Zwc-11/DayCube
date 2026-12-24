"""What moves in a photograph as pieces (``ingest.splat.pieces``): a person whose depth is torn lies on one plane, two people are two, and the matte
follows the photograph's edge where the scan's mask is coarse and grown past it."""

from __future__ import annotations

import numpy as np
from ingest.splat import pieces

H, W = 126, 95
WALL_M = 6.0


def scene(*people: tuple[slice, float]) -> tuple[np.ndarray, np.ndarray]:
    """The depth of a wall with ``people`` (their columns, how far) before it, and a mask of them grown by 3 samples, as a scan's is."""
    depth, moving = np.full((H, W), WALL_M, np.float32), np.zeros((H, W), bool)
    for columns, far in people:
        depth[30:110, columns] = far
        moving[27:113, max(0, columns.start - 3) : columns.stop + 3] = True
    return depth, moving


def test_a_person_whose_depth_is_torn_lies_on_one_plane() -> None:
    depth, moving = scene((slice(30, 60), 2.0))
    depth[50:70, 30:36] = 1.75  # an arm before the body
    depth[60:64, 45:50] = WALL_M  # a hole that the depth model tore
    flat, _, own, _ = pieces.cut(depth, moving, None)
    person = np.s_[34:106, 34:56]
    assert own[person].all() and np.abs(np.log(flat[person] / 2.0)).max() < 0.1
    assert np.abs(np.diff(np.log(flat[person]), axis=1)).max() < 0.01
    assert not own[:, :27].any() and not own[28, 40]  # the mask's rim, where the depth is the wall's
    assert (flat[26, 34:56] > 0).all() and (flat[:20] == 0).all()  # the plane goes on a little past the mask


def test_a_leaning_surface_keeps_its_lean() -> None:
    depth, moving = scene((slice(20, 70), 2.0))
    lean = 1 / (0.5 + 0.0008 * (np.arange(W) - 45))
    depth[30:110, 20:70] = lean[20:70]
    flat = pieces.cut(depth, moving, None).surface
    assert np.abs(flat[70, 22:68] / lean[22:68] - 1).max() < 0.01


def test_two_people_are_two_pieces_by_their_depth_or_their_names() -> None:
    depth, moving = scene((slice(20, 45), 4.0), (slice(45, 70), 1.5))
    flat, _, own, _ = pieces.cut(depth, moving, None)
    assert (
        np.abs(flat[70, 25:40] - 4.0).max() < 0.2 and np.abs(flat[70, 50:65] - 1.5).max() < 0.1 and own[70, 25:65].all()
    )
    depth, moving = scene((slice(20, 45), 2.0), (slice(45, 70), 2.2))  # too near each other for a gap
    ids = np.where(moving, np.where(np.arange(W) < 45, 1, 2), 0).astype(np.uint8)
    flat = pieces.cut(depth, moving, ids).surface
    assert np.abs(flat[70, 25:40] - 2.0).max() < 0.05 and np.abs(flat[70, 50:65] - 2.2).max() < 0.05


def test_what_is_too_small_for_a_plane_or_has_no_depth_is_no_piece() -> None:
    depth, moving = scene((slice(30, 60), 2.0))
    few = np.zeros_like(moving)
    few[50:54, 40:44] = True
    for d, m in ((depth, few), (np.zeros_like(depth), moving), (depth, np.zeros_like(moving))):
        flat, _, own, _ = pieces.cut(d, m, None)
        assert not flat.any() and not own.any()


def test_the_matte_follows_the_photographs_edge() -> None:
    size = 480, 640
    grey = np.full((size[1], size[0]), 0.8, np.float32)
    grey[150:550, 160:300] = 0.2
    grey += np.random.default_rng(0).normal(0, 0.01, grey.shape).astype(np.float32)
    own = np.zeros((252, 189), bool)
    own[59:217, 62:119] = (
        True  # a sample (2.5 px) too wide on the left, and as much too narrow on the right... within its reach
    )
    soft = pieces.matte(grey, own)
    assert soft.shape == grey.shape and soft.min() >= 0 and soft.max() <= 1
    row = soft[350]
    assert row[165:295].min() > 0.95 and row[:150].max() < 0.05 and row[312:].max() < 0.05
    assert abs(float(row[140:180].sum()) - 20) < 3 and abs(float(row[280:320].sum()) - 20) < 3


def walker(n: int, jumps: dict[int, float]) -> tuple[list[pieces.Cut], np.ndarray, np.ndarray]:
    """``n`` frames at 10 a second of somebody who comes from 4 m at 1 m/s and drifts to the side; at the frames ``jumps`` the depth says that times as far."""
    t = np.arange(n) / 10
    true = 4 - t
    cuts = []
    for k in range(n):
        depth, moving = scene((slice(20 + k, 50 + k), float(true[k] * jumps.get(k, 1))))
        cuts.append(pieces.cut(depth, moving, None))
    return cuts, t, true


def test_a_distance_that_jumps_is_steadied_and_a_walk_is_not_slowed() -> None:
    cuts, t, true = walker(25, {12: 0.4, 13: 0.45, 14: 0.4, 20: 1.4})
    assert [len(chain) for chain in pieces.followed(cuts)] == [25]
    steady = pieces.steadied(cuts, t)
    middle = np.array([np.median(s[c.own]) for s, c in zip(steady, cuts, strict=True)])
    assert np.abs(middle / true - 1).max() < 0.06  # its first and last frames too
    assert abs(np.median(cuts[13].surface[cuts[13].own]) / true[13] - 0.45) < 0.05  # as it was


def test_a_piece_that_is_not_the_one_before_has_a_chain_of_its_own() -> None:
    first, second = (pieces.cut(*scene((columns, 2.0)), None) for columns in (slice(8, 40), slice(55, 87)))
    chains = pieces.followed([first, second, first])  # a frame between does not part it from itself
    assert chains == [[(0, 1), (2, 1)], [(1, 1)]] and pieces.followed([]) == []
