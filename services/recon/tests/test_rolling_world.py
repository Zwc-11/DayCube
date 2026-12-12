from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rolling_world import (  # noqa: E402
    BEV_UPSERT_DTYPE,
    DYNAMIC_PT_DTYPE,
    MAGIC,
    UPSERT_DTYPE,
    RollingStaticWorld,
    pack_world_delta,
)


def test_dynamic_mask_gates_movers_from_static_memory() -> None:
    world = RollingStaticWorld(max_surfels=2000, sample_stride=2)
    h, w = 64, 96
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 8.0, dtype=np.float32)
    rgb[20:44, 34:62] = (240, 20, 20)
    depth[20:44, 34:62] = 4.0
    dyn = np.zeros((h, w), dtype=bool)
    dyn[18:46, 32:64] = True

    delta = world.integrate(rgb, depth, dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55)
    assert delta.active_surfels > 0
    assert delta.dynamic_pixels_gated == int(dyn.sum())
    assert np.all(delta.upserts["z"] < -6.5)
    assert len(delta.dynamic_pts) > 0
    assert np.median(delta.dynamic_pts["z"]) == np.float32(-4.0)


def test_free_space_ray_carving_erases_unmasked_ghost() -> None:
    """If an object was accidentally fused statically, later rays seeing the background through it carve it out."""
    world = RollingStaticWorld(max_surfels=2000, sample_stride=2)
    h, w = 64, 96
    rgb_wall = np.full((h, w, 3), 100, dtype=np.uint8)
    depth_ghost = np.full((h, w), 14.0, dtype=np.float32)
    depth_ghost[22:42, 36:60] = 5.0
    rgb_ghost = rgb_wall.copy()
    rgb_ghost[22:42, 36:60] = (230, 50, 50)
    no_dyn = np.zeros((h, w), dtype=bool)

    d1 = world.integrate(rgb_ghost, depth_ghost, no_dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55)
    near_slots_before = int(np.sum(d1.upserts["z"] > -7.0))
    assert near_slots_before > 5

    depth_clear = np.full((h, w), 14.0, dtype=np.float32)
    d2 = world.integrate(rgb_wall, depth_clear, no_dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55)
    d3 = world.integrate(rgb_wall, depth_clear, no_dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55)

    assert d2.carved_count + d3.carved_count >= near_slots_before
    assert d3.total_carved >= near_slots_before
    act = np.flatnonzero(world._active)
    assert not np.any(world._xyz[act, 2] > -7.0)


def test_bev_ground_fuses_road_plane_scrolls_with_ego_and_excludes_movers() -> None:
    world = RollingStaticWorld(max_surfels=500, sample_stride=2, bev_size=128, bev_cell_m=0.25)
    h, w = 80, 120
    hfov = 75.0
    focal = w / (2.0 * math.tan(math.radians(hfov) / 2.0))
    cy = (h - 1) * 0.5
    ground_y = -1.6
    depth = np.full((h, w), 50.0, dtype=np.float32)
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    for row in range(int(h * 0.54), int(h * 0.84)):
        z = ground_y * focal / (cy - row)
        if 2.0 < z < 20.0:
            depth[row, :] = z
            rgb[row, :] = (160, 165, 170)  # asphalt grey
    # Put a bright red moving car inside the dynamic mask so it must NOT stain the BEV road texture.
    dyn = np.zeros((h, w), dtype=bool)
    dyn[48:62, 48:72] = True
    rgb[48:62, 48:72] = (250, 10, 10)

    d1 = world.integrate(rgb, depth, dyn, np.eye(4), hfov_deg=hfov, ground_y=ground_y)
    assert d1.bev.active_cells > 40
    assert len(d1.bev_upserts) > 40
    # No red mover pixels leaked onto the BEV road.
    assert np.all(d1.bev_upserts["r"] < 200)

    # Move ego forward by 2.0 m (-Z): BEV origin shifts by -8 cells along Z.
    pose_fwd = np.eye(4)
    pose_fwd[2, 3] = -2.0
    d2 = world.integrate(rgb, depth, dyn, pose_fwd, hfov_deg=hfov, ground_y=ground_y)
    assert d2.bev.shift_z == -8
    assert d2.bev.active_cells > 40


def test_overhead_canopy_and_high_sky_slabs_are_suppressed() -> None:
    """Horizontal overhead slabs above 2.5 m and sky-level roofs stay out of structural surfels."""
    world = RollingStaticWorld(max_surfels=500, sample_stride=2)
    h, w = 80, 120
    hfov = 75.0
    focal = w / (2.0 * math.tan(math.radians(hfov) / 2.0))
    cy = (h - 1) * 0.5
    ground_y = -1.6
    # Flat horizontal ceiling 4.5 m above the road plane (y = +2.9 m).
    ceiling_y = ground_y + 4.5
    depth = np.full((h, w), 80.0, dtype=np.float32)
    rgb = np.full((h, w, 3), 65, dtype=np.uint8)
    for row in range(2, int(h * 0.38)):
        z = ceiling_y * focal / (cy - row)
        if 4.0 < z < 28.0:
            depth[row, :] = z
            rgb[row, :] = (55 + (row % 5) * 3, 55, 65)
    no_dyn = np.zeros((h, w), dtype=bool)
    delta = world.integrate(rgb, depth, no_dyn, np.eye(4), hfov_deg=hfov, ground_y=ground_y)
    assert delta.active_surfels == 0


def test_sliding_window_and_budget_bound_memory() -> None:
    world = RollingStaticWorld(max_surfels=120, max_radius_m=30.0, behind_evict_m=10.0, sample_stride=2)
    h, w = 48, 64
    rgb = np.full((h, w, 3), 150, dtype=np.uint8)
    depth = np.full((h, w), 6.0, dtype=np.float32)
    no_dyn = np.zeros((h, w), dtype=bool)

    pose = np.eye(4)
    d1 = world.integrate(rgb, depth, no_dyn, pose, hfov_deg=75.0, ground_y=-1.55)
    assert world.active_count <= 120
    assert d1.active_surfels <= 120

    pose_ahead = np.eye(4)
    pose_ahead[2, 3] = -40.0
    d2 = world.integrate(rgb, depth, no_dyn, pose_ahead, hfov_deg=75.0, ground_y=-1.55)
    assert d2.window_evicted_count > 0
    assert world.active_count <= 120
    act = np.flatnonzero(world._active)
    assert np.all(world._xyz[act, 2] < -30.0)


def test_binary_pack_round_trip() -> None:
    world = RollingStaticWorld(max_surfels=500, sample_stride=4)
    h, w = 40, 60
    rgb = np.full((h, w, 3), 80, dtype=np.uint8)
    depth = np.full((h, w), 10.0, dtype=np.float32)
    dyn = np.zeros((h, w), dtype=bool)
    dyn[10:30, 20:40] = True
    delta = world.integrate(rgb, depth, dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55)
    raw = pack_world_delta(delta)
    magic, n_up, n_ev, n_dyn, n_bev = struct.unpack_from("<4sIIII", raw, 0)
    assert magic == MAGIC
    assert n_up == len(delta.upserts)
    assert n_ev == len(delta.evicted)
    assert n_dyn == len(delta.dynamic_pts)
    assert n_bev == len(delta.bev_upserts)
    assert len(raw) == (
        20
        + n_up * UPSERT_DTYPE.itemsize
        + n_ev * 4
        + n_dyn * DYNAMIC_PT_DTYPE.itemsize
        + n_bev * BEV_UPSERT_DTYPE.itemsize
    )


def test_freeze_static_skips_persistent_writes_on_bad_pose() -> None:
    world = RollingStaticWorld(max_surfels=500, sample_stride=2)
    h, w = 64, 96
    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
    depth = np.full((h, w), 8.0, dtype=np.float32)
    dyn = np.zeros((h, w), dtype=bool)
    dyn[20:40, 30:60] = True
    d_frozen = world.integrate(rgb, depth, dyn, np.eye(4), hfov_deg=75.0, ground_y=-1.55, freeze_static=True)
    assert d_frozen.active_surfels == 0
    assert len(d_frozen.upserts) == 0
    assert len(d_frozen.bev_upserts) == 0
    assert len(d_frozen.dynamic_pts) > 0


def test_indoor_scene_preserves_walls_and_skips_street_bev_grid() -> None:
    world = RollingStaticWorld(max_surfels=1000, sample_stride=2)
    h, w = 80, 64  # portrait indoor walk
    rgb = np.full((h, w, 3), 160, dtype=np.uint8)
    depth = np.full((h, w), 4.5, dtype=np.float32)
    no_dyn = np.zeros((h, w), dtype=bool)
    d = world.integrate(rgb, depth, no_dyn, np.eye(4), hfov_deg=65.0, ground_y=-1.35, scene_type="indoor")
    assert d.active_surfels > 20
    assert len(d.bev_upserts) == 0
    assert d.bev.active_cells == 0
