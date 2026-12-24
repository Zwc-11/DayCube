"""Bounded rolling static 3D world: continuous BEV ground-texture plane + carved 3D structural surfels.

Splits static geometry into two clean layers:
1. Rolling Egocentric BEV Ground Map (320 x 320 cells at 0.20 m/cell = 64 m x 64 m): fuses static
   road-plane pixels into a continuous, solid, hole-closed asphalt/crosswalk texture centered on ego.
2. Preallocated Slot-Pooled 3D Surfels (up to 36,000): captures vertical 3D structures above the road
   (buildings, trees, bollards, overpass pillars, curbs) with free-space ray carving and sliding eviction.

Both layers gate out dynamic road users, ego-hood strips, and sky-dome artifacts before fusion.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np
from odometry import depth_edges

MAGIC = b"DCW2"
PACKET_MAGIC = b"DCW3"
PACKET_HEADER_BYTES = 20
KEY_BIAS = 1 << 19  # ±524,288 voxel indices per axis inside 20-bit signed slots

TIER_LIMITS_M = (16.0, 34.0, 58.0)
TIER_VOXELS_M = (0.14, 0.32, 0.65)

UPSERT_DTYPE = np.dtype(
    [
        ("slot", "<u4"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("radius", "<f4"),
        ("nx", "i1"),
        ("ny", "i1"),
        ("nz", "i1"),
        ("flags", "u1"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("alpha", "u1"),
    ],
    align=False,
)
DYNAMIC_PT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("radius", "<f4"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("alpha", "u1"),
    ],
    align=False,
)
BEV_UPSERT_DTYPE = np.dtype(
    [
        ("cell", "<u4"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("a", "u1"),
    ],
    align=False,
)
assert UPSERT_DTYPE.itemsize == 28
assert DYNAMIC_PT_DTYPE.itemsize == 20
assert BEV_UPSERT_DTYPE.itemsize == 8


@dataclass(frozen=True)
class BevState:
    size: int
    cell_m: float
    origin_x: float
    origin_z: float
    shift_x: int
    shift_z: int
    active_cells: int


@dataclass(frozen=True)
class WorldDelta:
    """Incremental 3D surfel delta, BEV ground-plane texel delta, and current-frame dynamic splats."""

    upserts: np.ndarray  # structured array of UPSERT_DTYPE
    evicted: np.ndarray  # uint32 slot indices to clear immediately
    dynamic_pts: np.ndarray  # structured array of DYNAMIC_PT_DTYPE (replaced every frame)
    bev_upserts: np.ndarray  # structured array of BEV_UPSERT_DTYPE
    bev: BevState
    active_surfels: int
    carved_count: int
    window_evicted_count: int
    total_carved: int
    dynamic_pixels_gated: int


def pack_world_delta(delta: WorldDelta) -> bytes:
    """Serialize a ``WorldDelta`` into the ``DCW2`` little-endian binary frame (20-byte header)."""
    header = struct.pack(
        "<4sIIII",
        MAGIC,
        len(delta.upserts),
        len(delta.evicted),
        len(delta.dynamic_pts),
        len(delta.bev_upserts),
    )
    return b"".join(
        (
            header,
            np.ascontiguousarray(delta.upserts, dtype=UPSERT_DTYPE).tobytes(),
            np.ascontiguousarray(delta.evicted, dtype="<u4").tobytes(),
            np.ascontiguousarray(delta.dynamic_pts, dtype=DYNAMIC_PT_DTYPE).tobytes(),
            np.ascontiguousarray(delta.bev_upserts, dtype=BEV_UPSERT_DTYPE).tobytes(),
        )
    )


def pack_world_frame_packet(generation: int, seq: int, delta_bytes: bytes, mesh_bytes: bytes) -> bytes:
    """Wrap an inner DCW2 delta and its matching uint16-le centimetre mesh in one atomic DCW3 packet."""
    if generation < 1 or seq < 0:
        raise ValueError("DCW3 packet requires generation >= 1 and seq >= 0.")
    if not delta_bytes.startswith(MAGIC):
        raise ValueError("DCW3 inner delta payload must start with DCW2 magic.")
    if len(mesh_bytes) % 2 != 0:
        raise ValueError("DCW3 mesh payload must be an even byte length (uint16-le centimetres).")
    header = struct.pack("<4sIIII", PACKET_MAGIC, generation, seq, len(delta_bytes), len(mesh_bytes))
    return b"".join((header, delta_bytes, mesh_bytes))


def _pack_keys(tiers: np.ndarray, gx: np.ndarray, gy: np.ndarray, gz: np.ndarray) -> np.ndarray:
    bx = np.clip(gx + KEY_BIAS, 0, (1 << 20) - 1).astype(np.int64)
    by = np.clip(gy + KEY_BIAS, 0, (1 << 20) - 1).astype(np.int64)
    bz = np.clip(gz + KEY_BIAS, 0, (1 << 20) - 1).astype(np.int64)
    return (tiers.astype(np.int64) << 60) | (bx << 40) | (by << 20) | bz


def _shift_2d(arr: np.ndarray, shift_x: int, shift_z: int) -> np.ndarray:
    """Scroll a 2D (or 3D HxWxC) grid by ``(-shift_z, -shift_x)`` and zero newly exposed border strips."""
    out = np.zeros_like(arr)
    h, w = arr.shape[:2]
    if abs(shift_x) >= w or abs(shift_z) >= h:
        return out
    src_z = slice(max(0, shift_z), h + min(0, shift_z))
    dst_z = slice(max(0, -shift_z), h + min(0, -shift_z))
    src_x = slice(max(0, shift_x), w + min(0, shift_x))
    dst_x = slice(max(0, -shift_x), w + min(0, -shift_x))
    out[dst_z, dst_x] = arr[src_z, src_x]
    return out


class RollingStaticWorld:
    """Rolling BEV ground texture + slot-pooled 3D structural surfels with free-space ray carving."""

    def __init__(
        self,
        *,
        max_surfels: int = 36_000,
        max_radius_m: float = 60.0,
        behind_evict_m: float = 20.0,
        max_dynamic_pts: int = 2_800,
        sample_stride: int = 2,
        bev_size: int = 320,
        bev_cell_m: float = 0.20,
    ) -> None:
        self.max_surfels = max_surfels
        self.max_radius_m = max_radius_m
        self.behind_evict_m = behind_evict_m
        self.max_dynamic_pts = max_dynamic_pts
        self.sample_stride = sample_stride
        self.bev_size = bev_size
        self.bev_cell_m = bev_cell_m

        self._active = np.zeros(max_surfels, dtype=bool)
        self._xyz = np.zeros((max_surfels, 3), dtype=np.float32)
        self._normal = np.zeros((max_surfels, 3), dtype=np.float32)
        self._rgb = np.zeros((max_surfels, 3), dtype=np.float32)
        self._radius = np.zeros(max_surfels, dtype=np.float32)
        self._occupancy = np.zeros(max_surfels, dtype=np.float32)
        self._last_seen = np.zeros(max_surfels, dtype=np.int32)
        self._flags = np.zeros(max_surfels, dtype=np.uint8)
        self._slot_keys = np.full(max_surfels, -1, dtype=np.int64)
        self._key_to_slot: dict[int, int] = {}
        self._free_slots: list[int] = list(range(max_surfels - 1, -1, -1))
        self._seq = 0
        self._total_carved = 0

        # Rolling egocentric BEV road texture buffers (row = Z, col = X).
        self._bev_rgb = np.zeros((bev_size, bev_size, 3), dtype=np.float32)
        self._bev_weight = np.zeros((bev_size, bev_size), dtype=np.float32)
        self._bev_origin_gx = -(bev_size // 2)
        self._bev_origin_gz = -(bev_size // 2)
        self._bev_initialized = False

    @property
    def active_count(self) -> int:
        return len(self._key_to_slot)

    @property
    def total_carved(self) -> int:
        return self._total_carved

    def reset(self) -> None:
        self._active.fill(False)
        self._occupancy.fill(0.0)
        self._slot_keys.fill(-1)
        self._key_to_slot.clear()
        self._free_slots = list(range(self.max_surfels - 1, -1, -1))
        self._seq = 0
        self._total_carved = 0
        self._bev_rgb.fill(0.0)
        self._bev_weight.fill(0.0)
        self._bev_origin_gx = -(self.bev_size // 2)
        self._bev_origin_gz = -(self.bev_size // 2)
        self._bev_initialized = False

    def _evict_slots(self, slots: np.ndarray) -> None:
        if not len(slots):
            return
        self._active[slots] = False
        self._occupancy[slots] = 0.0
        for s in slots.tolist():
            key = int(self._slot_keys[s])
            if key >= 0:
                self._key_to_slot.pop(key, None)
                self._slot_keys[s] = -1
            self._free_slots.append(s)

    def _carve_free_space(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        edges: np.ndarray,
        dynamic_mask: np.ndarray,
        c2w_gl: np.ndarray,
        focal: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Carve stale surfels the live camera sees through, refresh agreeing ones, and mark covered pixels."""
        h, w = depth.shape
        covered = np.zeros((h, w), dtype=bool)
        act = np.flatnonzero(self._active)
        if not len(act):
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32), covered

        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        eye = c2w_gl[:3, 3].astype(np.float32)
        rot = c2w_gl[:3, :3].astype(np.float32)
        cam = (self._xyz[act] - eye) @ rot
        z_s = -cam[:, 2]
        in_range = (z_s > 0.35) & (z_s < 56.0)
        if not in_range.any():
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32), covered

        cand = act[in_range]
        cam_c = cam[in_range]
        z_c = z_s[in_range]
        u = np.round(cam_c[:, 0] * focal / z_c + cx).astype(np.int32)
        v = np.round(cy - cam_c[:, 1] * focal / z_c).astype(np.int32)
        inside = (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2)
        if not inside.any():
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32), covered

        cand = cand[inside]
        u, v, z_c = u[inside], v[inside], z_c[inside]
        z_live = depth[v, u]
        static_live = (~dynamic_mask[v, u]) & np.isfinite(z_live) & (z_live >= 0.35) & (z_live <= 65.0)
        if not static_live.any():
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32), covered

        cand = cand[static_live]
        u, v, z_c, z_live = u[static_live], v[static_live], z_c[static_live], z_live[static_live]
        smooth_live = edges[v, u] < 0.14

        margin = np.maximum(0.32, 0.13 * z_c)
        carved_mask = smooth_live & (z_live > z_c + margin)
        if carved_mask.any():
            carve_slots = cand[carved_mask]
            self._occupancy[carve_slots] -= 1.65

        agree_margin = np.maximum(0.32, 0.13 * z_c)
        agree_mask = np.abs(z_live - z_c) <= agree_margin
        refreshed = np.empty(0, dtype=np.uint32)
        if agree_mask.any():
            hit_slots = cand[agree_mask]
            hu, hv = u[agree_mask], v[agree_mask]
            self._occupancy[hit_slots] = np.minimum(3.5, self._occupancy[hit_slots] + 0.35)
            self._last_seen[hit_slots] = self._seq
            old_rgb = self._rgb[hit_slots].copy()
            live_rgb = rgb[hv, hu].astype(np.float32)
            self._rgb[hit_slots] = 0.72 * old_rgb + 0.28 * live_rgb
            changed = np.max(np.abs(self._rgb[hit_slots] - old_rgb), axis=1) > 6.0
            if changed.any():
                refreshed = np.unique(hit_slots[changed]).astype(np.uint32)
            covered[hv, hu] = True
            covered[np.maximum(0, hv - 1), hu] = True
            covered[np.minimum(h - 1, hv + 1), hu] = True
            covered[hv, np.maximum(0, hu - 1)] = True
            covered[hv, np.minimum(w - 1, hu + 1)] = True

        dead = cand[self._occupancy[cand] <= 0.0]
        if len(dead):
            dead = np.unique(dead).astype(np.uint32)
            self._evict_slots(dead)
            self._total_carved += len(dead)
            return dead, refreshed, covered
        return np.empty(0, dtype=np.uint32), refreshed, covered

    def _evict_window(self, c2w_gl: np.ndarray) -> np.ndarray:
        act = np.flatnonzero(self._active)
        if not len(act):
            return np.empty(0, dtype=np.uint32)
        eye = c2w_gl[:3, 3].astype(np.float32)
        fwd = (-c2w_gl[:3, 2]).astype(np.float32)
        rel = self._xyz[act] - eye
        dist2 = np.sum(rel * rel, axis=1)
        along = rel @ fwd
        drop = (dist2 > self.max_radius_m * self.max_radius_m) | (along < -self.behind_evict_m)
        if not drop.any():
            return np.empty(0, dtype=np.uint32)
        evicted = act[drop].astype(np.uint32)
        self._evict_slots(evicted)
        return evicted

    def _reclaim_budget(self, needed: int, c2w_gl: np.ndarray) -> np.ndarray:
        shortfall = needed - len(self._free_slots)
        if shortfall <= 0:
            return np.empty(0, dtype=np.uint32)
        act = np.flatnonzero(self._active)
        if not len(act):
            return np.empty(0, dtype=np.uint32)
        take = min(len(act), max(shortfall, 512))
        eye = c2w_gl[:3, 3].astype(np.float32)
        dist = np.linalg.norm(self._xyz[act] - eye, axis=1)
        age = (self._seq - self._last_seen[act]).astype(np.float32)
        score = age * 1.5 + dist * 0.6 - self._occupancy[act] * 12.0
        pick = np.argpartition(score, -take)[-take:]
        evicted = act[pick].astype(np.uint32)
        self._evict_slots(evicted)
        return evicted

    def _update_bev_ground(
        self,
        p_world: np.ndarray,
        rgb_st: np.ndarray,
        c2w_gl: np.ndarray,
    ) -> tuple[np.ndarray, BevState]:
        """Scroll the egocentric BEV road grid with ego pose, fuse road pixels, and close 1-cell micro-gaps."""
        size = self.bev_size
        cell = self.bev_cell_m
        ego_x = float(c2w_gl[0, 3])
        ego_z = float(c2w_gl[2, 3])
        # Shift center slightly ahead of ego so more of the upcoming street fits inside the 64 m box.
        fwd = -c2w_gl[:3, 2]
        center_gx = int(math.floor((ego_x + float(fwd[0]) * 10.0) / cell))
        center_gz = int(math.floor((ego_z + float(fwd[2]) * 10.0) / cell))
        target_ox = center_gx - size // 2
        target_oz = center_gz - size // 2

        if not self._bev_initialized:
            self._bev_origin_gx = target_ox
            self._bev_origin_gz = target_oz
            self._bev_initialized = True
            shift_x, shift_z = 0, 0
        else:
            shift_x = target_ox - self._bev_origin_gx
            shift_z = target_oz - self._bev_origin_gz
            if shift_x != 0 or shift_z != 0:
                self._bev_rgb = _shift_2d(self._bev_rgb, shift_x, shift_z)
                self._bev_weight = _shift_2d(self._bev_weight, shift_x, shift_z)
                self._bev_origin_gx = target_ox
                self._bev_origin_gz = target_oz

        changed_mask = np.zeros((size, size), dtype=bool)
        if len(p_world):
            gx = np.floor(p_world[:, 0] / cell).astype(np.int32) - self._bev_origin_gx
            gz = np.floor(p_world[:, 2] / cell).astype(np.int32) - self._bev_origin_gz
            inside = (gx >= 0) & (gx < size) & (gz >= 0) & (gz < size)
            if inside.any():
                gx, gz, rgb_in = gx[inside], gz[inside], rgb_st[inside]
                flat = gz * size + gx
                uniq, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
                inv_c = 1.0 / cnt.astype(np.float32)
                mean_rgb = np.column_stack([np.bincount(inv, rgb_in[:, k], len(uniq)) * inv_c for k in range(3)])
                uz, ux = np.divmod(uniq, size)
                old_w = self._bev_weight[uz, ux]
                old_rgb = self._bev_rgb[uz, ux].copy()
                # New cells initialize immediately; existing cells blend via fast EMA so lighting updates smoothly.
                alpha = np.where(old_w <= 0.0, 1.0, 0.38).astype(np.float32)[:, None]
                self._bev_rgb[uz, ux] = (1.0 - alpha) * old_rgb + alpha * mean_rgb
                self._bev_weight[uz, ux] = np.minimum(4.0, old_w + 1.0)
                vis_diff = (old_w <= 0.0) | (np.max(np.abs(self._bev_rgb[uz, ux] - old_rgb), axis=1) > 4.0)
                if vis_diff.any():
                    changed_mask[uz[vis_diff], ux[vis_diff]] = True

                # Two interior-only micro-gap closing passes: fill empty asphalt gaps strictly between
                # observed road cells (never expanding outside observed curbs), indexing only fill pixels.
                bev_rgb = self._bev_rgb
                bev_w = self._bev_weight
                for allow_bridge in (True, False):
                    obs = bev_w > 0.0
                    # Only interior cells [1:-1, 1:-1] can have opposing or >=3 4-neighbors without padding.
                    n_up = obs[:-2, 1:-1]
                    n_dn = obs[2:, 1:-1]
                    n_lt = obs[1:-1, :-2]
                    n_rt = obs[1:-1, 2:]
                    nbr_cnt = n_up.astype(np.int8) + n_dn.astype(np.int8) + n_lt.astype(np.int8) + n_rt.astype(np.int8)
                    fill_inner = (~obs[1:-1, 1:-1]) & (nbr_cnt >= 3)
                    if allow_bridge:
                        fill_inner |= (~obs[1:-1, 1:-1]) & ((n_up & n_dn) | (n_lt & n_rt))
                    if not fill_inner.any():
                        break
                    iz, ix = np.nonzero(fill_inner)
                    fz_i = iz + 1
                    fx_i = ix + 1
                    w_up = n_up[iz, ix].astype(np.float32)[:, None]
                    w_dn = n_dn[iz, ix].astype(np.float32)[:, None]
                    w_lt = n_lt[iz, ix].astype(np.float32)[:, None]
                    w_rt = n_rt[iz, ix].astype(np.float32)[:, None]
                    denom = nbr_cnt[iz, ix].astype(np.float32)[:, None]
                    bev_rgb[fz_i, fx_i] = (
                        bev_rgb[fz_i - 1, fx_i] * w_up
                        + bev_rgb[fz_i + 1, fx_i] * w_dn
                        + bev_rgb[fz_i, fx_i - 1] * w_lt
                        + bev_rgb[fz_i, fx_i + 1] * w_rt
                    ) / denom
                    bev_w[fz_i, fx_i] = 0.75
                    changed_mask[fz_i, fx_i] = True

        fz, fx = np.nonzero(changed_mask)
        if len(fz):
            bev_upserts = np.empty(len(fz), dtype=BEV_UPSERT_DTYPE)
            bev_upserts["cell"] = (fz * size + fx).astype(np.uint32)
            rgb_u8 = np.clip(np.rint(self._bev_rgb[fz, fx]), 0, 255).astype(np.uint8)
            bev_upserts["r"] = rgb_u8[:, 0]
            bev_upserts["g"] = rgb_u8[:, 1]
            bev_upserts["b"] = rgb_u8[:, 2]
            bev_upserts["a"] = np.clip(np.rint(np.minimum(self._bev_weight[fz, fx], 1.0) * 255.0), 180, 255).astype(
                np.uint8
            )
        else:
            bev_upserts = np.empty(0, dtype=BEV_UPSERT_DTYPE)

        state = BevState(
            size=size,
            cell_m=cell,
            origin_x=round(self._bev_origin_gx * cell, 3),
            origin_z=round(self._bev_origin_gz * cell, 3),
            shift_x=int(shift_x),
            shift_z=int(shift_z),
            active_cells=int(np.count_nonzero(self._bev_weight > 0.0)),
        )
        return bev_upserts, state

    def _build_upserts(self, slots: np.ndarray) -> np.ndarray:
        if not len(slots):
            return np.empty(0, dtype=UPSERT_DTYPE)
        out = np.empty(len(slots), dtype=UPSERT_DTYPE)
        out["slot"] = slots.astype(np.uint32)
        out["x"] = self._xyz[slots, 0]
        out["y"] = self._xyz[slots, 1]
        out["z"] = self._xyz[slots, 2]
        out["radius"] = self._radius[slots]
        n = self._normal[slots]
        n_len = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        nq = np.clip(np.rint(n / n_len * 127.0), -127, 127).astype(np.int8)
        out["nx"] = nq[:, 0]
        out["ny"] = nq[:, 1]
        out["nz"] = nq[:, 2]
        out["flags"] = self._flags[slots]
        rgb = np.clip(np.rint(self._rgb[slots]), 0, 255).astype(np.uint8)
        out["r"] = rgb[:, 0]
        out["g"] = rgb[:, 1]
        out["b"] = rgb[:, 2]
        alpha = np.clip(np.rint(np.minimum(self._occupancy[slots] / 1.5, 1.0) * 255.0), 40, 255).astype(np.uint8)
        out["alpha"] = alpha
        return out

    def integrate(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        dynamic_mask: np.ndarray,
        c2w_gl: np.ndarray,
        hfov_deg: float,
        ground_y: float,
        *,
        freeze_static: bool = False,
        scene_type: str = "street",
    ) -> WorldDelta:
        """Carve stale ghosts, update continuous BEV road plane, fuse 3D structures, and sample dynamic splats."""
        self._seq += 1
        h, w = depth.shape
        focal = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        edges = depth_edges(depth)
        dynamic_pixels_gated = int(np.count_nonzero(dynamic_mask))

        # 1. Free-space ray carving + in-place refresh of agreeing 3D surfels (paused when pose tracking degraded).
        if freeze_static:
            carved = np.empty(0, dtype=np.uint32)
            refreshed = np.empty(0, dtype=np.uint32)
            covered = np.zeros((h, w), dtype=bool)
            win_evicted = np.empty(0, dtype=np.uint32)
        else:
            carved, refreshed, covered = self._carve_free_space(rgb, depth, edges, dynamic_mask, c2w_gl, focal)
            # 2. Sliding spatial window eviction behind / far from ego.
            win_evicted = self._evict_window(c2w_gl)

        # 3. Back-project subsampled grid, compute normals, and reject ego hood & sky dome.
        s = self.sample_stride
        z = depth[::s, ::s].astype(np.float32)
        c_sub = rgb[::s, ::s]
        dyn_sub = dynamic_mask[::s, ::s]
        cov_sub = covered[::s, ::s]
        edge_sub = edges[::s, ::s]
        sh, sw = z.shape
        ys = np.arange(0, h, s, dtype=np.float32)[:, None]
        xs = np.arange(0, w, s, dtype=np.float32)[None, :]

        valid = np.isfinite(z) & (z >= 0.35) & (z <= TIER_LIMITS_M[2])
        cam_x = (xs - cx) * z / focal
        cam_y = (cy - ys) * z / focal
        cam_z = -z
        pts_cam = np.stack([cam_x, cam_y, cam_z], axis=-1)

        du = np.empty_like(pts_cam)
        du[:, :-1] = pts_cam[:, 1:] - pts_cam[:, :-1]
        du[:, -1] = du[:, -2] if sw > 1 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        dv = np.empty_like(pts_cam)
        dv[:-1, :] = pts_cam[1:, :] - pts_cam[:-1, :]
        dv[-1, :] = dv[-2, :] if sh > 1 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        n_cam = np.cross(dv, du)
        n_len = np.linalg.norm(n_cam, axis=-1)
        good_n = n_len > 1e-6
        n_cam = np.where(good_n[..., None], n_cam / np.maximum(n_len[..., None], 1e-6), np.array([0.0, 0.0, 1.0]))
        ray_len = np.maximum(np.linalg.norm(pts_cam, axis=-1), 1e-6)
        view_cos = np.sum(n_cam * (-pts_cam / ray_len[..., None]), axis=-1)
        flip = view_cos < 0
        n_cam[flip] = -n_cam[flip]
        view_cos = np.abs(view_cos)

        rot = c2w_gl[:3, :3].astype(np.float32)
        eye = c2w_gl[:3, 3].astype(np.float32)

        # Ephemeral current-frame dynamic splats (never stored in static map or BEV road).
        dyn_keep = valid & dyn_sub & (edge_sub < 0.16) & (z <= 50.0)
        if dyn_keep.any():
            d_cam = pts_cam[dyn_keep]
            d_z = z[dyn_keep]
            d_rgb = c_sub[dyn_keep]
            if len(d_cam) > self.max_dynamic_pts:
                pick = np.linspace(0, len(d_cam) - 1, self.max_dynamic_pts, dtype=np.int32)
                d_cam, d_z, d_rgb = d_cam[pick], d_z[pick], d_rgb[pick]
            d_world = d_cam @ rot.T + eye
            dynamic_pts = np.empty(len(d_world), dtype=DYNAMIC_PT_DTYPE)
            dynamic_pts["x"] = d_world[:, 0]
            dynamic_pts["y"] = d_world[:, 1]
            dynamic_pts["z"] = d_world[:, 2]
            dynamic_pts["radius"] = np.clip(s * 0.85 * d_z / focal, 0.05, 0.55)
            dynamic_pts["r"] = d_rgb[:, 0]
            dynamic_pts["g"] = d_rgb[:, 1]
            dynamic_pts["b"] = d_rgb[:, 2]
            dynamic_pts["alpha"] = 240
        else:
            dynamic_pts = np.empty(0, dtype=DYNAMIC_PT_DTYPE)

        # Full-resolution lower-half projection for the continuous BEV road plane (street scenes only;
        # indoor/general scenes preserve floors, walls, and ceilings directly without street road-grid overdraw).
        bev_ground_pts = np.empty((0, 3), dtype=np.float32)
        bev_ground_rgb = np.empty((0, 3), dtype=np.float32)
        if not freeze_static and scene_type == "street":
            v0 = int(h * 0.42)
            z_g = depth[v0:, :].astype(np.float32)
            rgb_g = rgb[v0:, :]
            hood_g = np.zeros(z_g.shape, dtype=bool)
            hood_r0 = max(v0, int(math.ceil(h * 0.77)))
            if hood_r0 < h:
                rel0 = hood_r0 - v0
                rgb_h = rgb_g[rel0:]
                luma_h = (0.299 * rgb_h[..., 0] + 0.587 * rgb_h[..., 1] + 0.114 * rgb_h[..., 2]).astype(np.float32)
                gx_h = np.abs(np.diff(luma_h, axis=1, append=luma_h[:, -1:]))
                gy_h = np.abs(np.diff(luma_h, axis=0, append=luma_h[-1:, :]))
                hood_g[rel0:] = (luma_h < 56.0) & (np.maximum(gx_h, gy_h) < 12.0)
            near_r0 = max(v0, int(math.ceil(h * 0.86)))
            if near_r0 < h:
                hood_g[near_r0 - v0 :] |= z_g[near_r0 - v0 :] < 12.0
            road_cand = (
                np.isfinite(z_g)
                & (z_g >= 0.35)
                & (z_g <= 55.0)
                & (~dynamic_mask[v0:, :])
                & (~hood_g)
                & (edges[v0:, :] < 0.12)
            )
            if road_cand.any():
                rv, ru = np.nonzero(road_cand)
                rz = z_g[rv, ru]
                ry_pix = rv.astype(np.float32) + float(v0)
                rx_pix = ru.astype(np.float32)
                inv_f = np.float32(1.0 / focal)
                px = (rx_pix - cx) * rz * inv_f
                py = (cy - ry_pix) * rz * inv_f
                # Evaluate world Y first so non-road pixels skip X/Z transforms and RGB copies.
                wy = rot[1, 0] * px + rot[1, 1] * py - rot[1, 2] * rz + eye[1]
                on_road = (wy >= ground_y - 0.65) & (wy <= ground_y + 0.48)
                if on_road.any():
                    px_r, py_r, rz_r = px[on_road], py[on_road], rz[on_road]
                    wx = rot[0, 0] * px_r + rot[0, 1] * py_r - rot[0, 2] * rz_r + eye[0]
                    wz = rot[2, 0] * px_r + rot[2, 1] * py_r - rot[2, 2] * rz_r + eye[2]
                    bev_ground_pts = np.column_stack([wx, wy[on_road], wz])
                    bev_ground_rgb = rgb_g[rv[on_road], ru[on_road]].astype(np.float32)

        # Suppress vehicle hood/dashboard strip (street only) and smooth distant sky dome while
        # preserving textured buildings, trees, and indoor walls/floors/ceilings.
        luma = (0.299 * c_sub[..., 0] + 0.587 * c_sub[..., 1] + 0.114 * c_sub[..., 2]).astype(np.float32)
        chroma = np.max(c_sub, axis=-1).astype(np.float32) - np.min(c_sub, axis=-1).astype(np.float32)
        gx_l = np.abs(np.diff(luma, axis=1, append=luma[:, -1:]))
        gy_l = np.abs(np.diff(luma, axis=0, append=luma[-1:, :]))
        luma_grad = np.maximum(gx_l, gy_l)

        if scene_type == "indoor":
            hood_mask = np.zeros(z.shape, dtype=bool)
            sky_mask = np.zeros(z.shape, dtype=bool)
        elif scene_type == "general":
            hood_mask = np.zeros(z.shape, dtype=bool)
            sky_mask = (ys < h * 0.36) & (z >= 24.0) & (luma_grad < 7.0) & (chroma < 28.0)
        else:
            hood_mask = ((ys >= h * 0.77) & (luma < 56.0) & (luma_grad < 12.0)) | ((ys >= h * 0.86) & (z < 12.0))
            sky_mask = (
                ((ys < h * 0.48) & (z >= 10.5) & (luma_grad < 7.5) & (chroma < 26.0))
                | ((ys < h * 0.48) & (z >= 14.5) & (luma_grad < 5.5))
                | ((ys < h * 0.16) & (z >= 6.5) & (luma_grad < 15.0))
            )

        # Transform clean static structural pixels to world frame (skip persistent writes when pose is unreliable).
        static_base = valid & (~dyn_sub) & (~hood_mask) & (~sky_mask) & (edge_sub < 0.09)
        budget_evicted = np.empty(0, dtype=np.uint32)
        dirty_slots: list[int] = refreshed.tolist() if len(refreshed) else []

        if (not freeze_static) and static_base.any():
            p_cam_static = pts_cam[static_base]
            p_all = p_cam_static @ rot.T + eye
            n_all = n_cam[static_base] @ rot.T
            z_all = z[static_base]
            rgb_all = c_sub[static_base].astype(np.float32)
            cov_all = cov_sub[static_base]
            vc_all = view_cos[static_base]

            if scene_type == "indoor":
                struct_keep = (
                    (~cov_all) & (vc_all >= 0.14) & (p_all[:, 1] <= ground_y + 4.2) & (p_all[:, 1] >= ground_y - 0.65)
                )
            else:
                near_ground = (
                    (np.abs(n_all[:, 1]) > 0.35) & (p_all[:, 1] >= ground_y - 0.65) & (p_all[:, 1] <= ground_y + 0.45)
                )
                overhead_slab = (p_all[:, 1] > ground_y + 2.5) & (np.abs(n_all[:, 1]) > 0.52)
                corridor_canopy = (p_all[:, 1] > ground_y + 2.3) & (np.abs(p_cam_static[:, 0]) < 5.2)
                struct_keep = (
                    (~near_ground if scene_type == "street" else np.ones(len(p_all), dtype=bool))
                    & (~overhead_slab)
                    & (~corridor_canopy if scene_type == "street" else np.ones(len(p_all), dtype=bool))
                    & (~cov_all)
                    & (vc_all >= 0.16)
                    & (p_all[:, 1] <= ground_y + 4.6)
                    & (p_all[:, 1] >= ground_y - 0.55)
                )
            if struct_keep.any():
                p_world = p_all[struct_keep]
                n_world = n_all[struct_keep]
                z_st = z_all[struct_keep]
                rgb_st = rgb_all[struct_keep]
                rad_st = np.clip(s * 0.85 * z_st / focal, 0.08, 0.62).astype(np.float32)

                tiers = np.where(z_st < TIER_LIMITS_M[0], 0, np.where(z_st < TIER_LIMITS_M[1], 1, 2))
                voxels = np.where(
                    tiers == 0, TIER_VOXELS_M[0], np.where(tiers == 1, TIER_VOXELS_M[1], TIER_VOXELS_M[2])
                )
                gx = np.floor(p_world[:, 0] / voxels).astype(np.int64)
                gy = np.floor(p_world[:, 1] / voxels).astype(np.int64)
                gz = np.floor(p_world[:, 2] / voxels).astype(np.int64)
                keys = _pack_keys(tiers, gx, gy, gz)

                uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
                n_uniq = len(uniq_keys)
                inv_counts = 1.0 / counts.astype(np.float32)

                agg_xyz = np.column_stack([np.bincount(inv, p_world[:, k], n_uniq) * inv_counts for k in range(3)])
                agg_n = np.column_stack([np.bincount(inv, n_world[:, k], n_uniq) * inv_counts for k in range(3)])
                agg_n /= np.maximum(np.linalg.norm(agg_n, axis=1, keepdims=True), 1e-6)
                agg_rgb = np.column_stack([np.bincount(inv, rgb_st[:, k], n_uniq) * inv_counts for k in range(3)])
                agg_rad = (np.bincount(inv, rad_st, n_uniq) * inv_counts).astype(np.float32)
                tier_u = (uniq_keys >> 60).astype(np.int32)
                min_rad = np.where(tier_u == 0, 0.11, np.where(tier_u == 1, 0.20, 0.34)).astype(np.float32)
                agg_rad = np.maximum(agg_rad, min_rad)

                new_indices: list[int] = []
                existing_pairs: list[tuple[int, int]] = []
                key_to_slot = self._key_to_slot
                for idx_u, key_val in enumerate(uniq_keys.tolist()):
                    slot = key_to_slot.get(key_val)
                    if slot is None:
                        new_indices.append(idx_u)
                    else:
                        existing_pairs.append((idx_u, slot))

                if existing_pairs:
                    eu = np.array([p[0] for p in existing_pairs], dtype=np.int32)
                    es = np.array([p[1] for p in existing_pairs], dtype=np.int32)
                    alpha = 0.35
                    old_rgb = self._rgb[es].copy()
                    old_xyz = self._xyz[es].copy()
                    self._xyz[es] = (1.0 - alpha) * self._xyz[es] + alpha * agg_xyz[eu]
                    n_mix = (1.0 - alpha) * self._normal[es] + alpha * agg_n[eu]
                    self._normal[es] = n_mix / np.maximum(np.linalg.norm(n_mix, axis=1, keepdims=True), 1e-6)
                    self._rgb[es] = (1.0 - alpha) * self._rgb[es] + alpha * agg_rgb[eu]
                    self._radius[es] = np.minimum(self._radius[es], agg_rad[eu]) * 0.7 + agg_rad[eu] * 0.3
                    self._occupancy[es] = np.minimum(3.5, self._occupancy[es] + 0.5)
                    self._last_seen[es] = self._seq
                    self._flags[es] = 0
                    rgb_diff = np.max(np.abs(self._rgb[es] - old_rgb), axis=1)
                    pos_diff = np.linalg.norm(self._xyz[es] - old_xyz, axis=1)
                    changed = es[(rgb_diff > 4.0) | (pos_diff > 0.04)]
                    if len(changed):
                        dirty_slots.extend(changed.tolist())

                if new_indices:
                    budget_evicted = self._reclaim_budget(len(new_indices), c2w_gl)
                    cap = min(len(new_indices), len(self._free_slots))
                    if cap > 0:
                        nu = np.array(new_indices[:cap], dtype=np.int32)
                        ns = np.array([self._free_slots.pop() for _ in range(cap)], dtype=np.int32)
                        self._active[ns] = True
                        self._xyz[ns] = agg_xyz[nu]
                        self._normal[ns] = agg_n[nu]
                        self._rgb[ns] = agg_rgb[nu]
                        self._radius[ns] = agg_rad[nu]
                        self._occupancy[ns] = 1.6
                        self._last_seen[ns] = self._seq
                        self._flags[ns] = 0
                        new_keys = uniq_keys[nu]
                        self._slot_keys[ns] = new_keys
                        for k_val, s_val in zip(new_keys.tolist(), ns.tolist(), strict=True):
                            key_to_slot[k_val] = s_val
                        dirty_slots.extend(ns.tolist())

        # 4. Update continuous rolling BEV road-plane texture (paused on bad pose or non-street indoor scenes).
        if freeze_static or scene_type != "street":
            cell = self.bev_cell_m
            bev_upserts = np.empty(0, dtype=BEV_UPSERT_DTYPE)
            bev_state = BevState(
                size=self.bev_size,
                cell_m=cell,
                origin_x=round(self._bev_origin_gx * cell, 3),
                origin_z=round(self._bev_origin_gz * cell, 3),
                shift_x=0,
                shift_z=0,
                active_cells=int(np.count_nonzero(self._bev_weight > 0.0)),
            )
        else:
            bev_upserts, bev_state = self._update_bev_ground(bev_ground_pts, bev_ground_rgb, c2w_gl)

        all_evicted_parts = [arr for arr in (carved, win_evicted, budget_evicted) if len(arr)]
        if all_evicted_parts:
            all_evicted = np.unique(np.concatenate(all_evicted_parts))
            still_dead = all_evicted[~self._active[all_evicted]]
        else:
            still_dead = np.empty(0, dtype=np.uint32)

        upsert_slots = (
            np.unique(np.array(dirty_slots, dtype=np.uint32)) if dirty_slots else np.empty(0, dtype=np.uint32)
        )
        upserts = self._build_upserts(upsert_slots)

        return WorldDelta(
            upserts=upserts,
            evicted=still_dead.astype(np.uint32),
            dynamic_pts=dynamic_pts,
            bev_upserts=bev_upserts,
            bev=bev_state,
            active_surfels=self.active_count,
            carved_count=len(carved),
            window_evicted_count=len(win_evicted) + len(budget_evicted),
            total_carved=self._total_carved,
            dynamic_pixels_gated=dynamic_pixels_gated,
        )
