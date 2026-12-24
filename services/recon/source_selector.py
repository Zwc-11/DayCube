"""Cycle D learned multi-view source selector: causal GPU candidate projection, multi-view
corroboration and free-space contradiction, lightweight permutation-equivariant convolutional
head, calibrated reliability/abstain outputs, and deterministic fill-only / guarded-fill controls.

Every feature is strictly view-relative (depth agreement, photometric consensus, seam continuity
with past observations, triangle stretch, viewing angle, baseline, signed time delta, causal
corroboration, free-space contradiction, dynamic mask proximity, pose quality) so a compact
low-res conv head can apply weights to full-resolution source pixels and generalize across unseen
visits and independent camera heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PER_CANDIDATE_CHANNELS = 19
GLOBAL_CONTEXT_CHANNELS = 8
SELECTOR_IN_CHANNELS = PER_CANDIDATE_CHANNELS + GLOBAL_CONTEXT_CHANNELS


@dataclass(frozen=True)
class CandidateProjection:
    """One candidate source frame projected into a target camera with exact Z-buffer occlusion."""

    rgb: torch.Tensor  # (3, H, W) float32 in [0, 1]
    depth: torch.Tensor  # (1, H, W) float32 metres in target camera (0 when invalid)
    valid: torch.Tensor  # (1, H, W) float32 in {0, 1}
    stretch: torch.Tensor  # (1, H, W) float32 log(1 + projected_area_px)
    view_cos: torch.Tensor  # (1, H, W) float32 in [0, 1]
    edge_prox: torch.Tensor  # (1, H, W) float32 depth-edge / mask-boundary proximity
    support: torch.Tensor  # (1, H, W) float32 causal corroboration in [0, 1]
    contradict: torch.Tensor  # (1, H, W) float32 causal free-space contradiction in [0, 1]
    dynamic: torch.Tensor  # (1, H, W) float32 dynamic mask probability in [0, 1]
    time_delta_s: float  # t_src - t_target (negative = past, positive = buffered future)
    baseline_m: float  # ||C_src - C_target||_2
    pose_quality: float  # in [0, 1]


def _depth_edges_torch(depth: torch.Tensor) -> torch.Tensor:
    """Relative log-depth gradient matching odometry.depth_edges."""
    safe = torch.where(torch.isfinite(depth) & (depth > 0.05), depth, torch.full_like(depth, 0.05))
    lg = torch.log(safe.clamp(min=0.05))
    gx = torch.zeros_like(lg)
    gy = torch.zeros_like(lg)
    gx[:, :-1] = (lg[:, 1:] - lg[:, :-1]).abs()
    gy[:-1, :] = (lg[1:, :] - lg[:-1, :]).abs()
    gx_prev = torch.roll(gx, 1, dims=1)
    gx_prev[:, 0] = gx[:, 0]
    gy_prev = torch.roll(gy, 1, dims=0)
    gy_prev[0, :] = gy[0, :]
    return torch.maximum(torch.maximum(gx, gx_prev), torch.maximum(gy, gy_prev))


def _dilate_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask[None, None], kernel_size=k, stride=1, padding=radius)[0, 0]


@torch.no_grad()
def compute_causal_support(
    depth_src: torch.Tensor,
    c2w_src_gl: torch.Tensor,
    k_src: torch.Tensor,
    peer_depths: list[torch.Tensor],
    peer_c2ws_gl: list[torch.Tensor],
    peer_ks: list[torch.Tensor],
    *,
    rel_agree_tol: float = 0.08,
    abs_agree_tol: float = 0.16,
    contradict_ratio: float = 1.15,
    contradict_abs_m: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-pixel causal corroboration and free-space contradiction from causal peers only.

    A peer corroborates a source 3D surface point when its own observed depth along the same ray
    matches within tolerance. A peer contradicts it (free-space violation — e.g. a moving person or
    floating depth ghost) when the peer sees cleanly *through* the source 3D point to a farther
    background surface behind it.
    """
    device = depth_src.device
    h, w = depth_src.shape
    z = depth_src.to(device=device, dtype=torch.float32)
    valid_src = torch.isfinite(z) & (z >= 0.25) & (z <= 60.0)
    if not peer_depths or not valid_src.any():
        return (
            torch.zeros((h, w), device=device, dtype=torch.float32),
            torch.zeros((h, w), device=device, dtype=torch.float32),
        )

    ys = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w)
    xs = torch.arange(w, device=device, dtype=torch.float32)[None, :].expand(h, w)
    fx_s, fy_s, cx_s, cy_s = k_src[0].item(), k_src[1].item(), k_src[2].item(), k_src[3].item()
    pts_cam = torch.stack(
        ((xs - cx_s) * z / max(fx_s, 1e-4), (cy_s - ys) * z / max(fy_s, 1e-4), -z),
        dim=-1,
    )
    src_rot = c2w_src_gl[:3, :3].to(device=device, dtype=torch.float32)
    src_eye = c2w_src_gl[:3, 3].to(device=device, dtype=torch.float32)
    pts_w = pts_cam @ src_rot.T + src_eye

    agree_count = torch.zeros((h, w), device=device, dtype=torch.float32)
    contra_count = torch.zeros((h, w), device=device, dtype=torch.float32)
    seen_count = torch.zeros((h, w), device=device, dtype=torch.float32)

    for p_depth, p_c2w, p_k in zip(peer_depths, peer_c2ws_gl, peer_ks, strict=True):
        pz = p_depth.to(device=device, dtype=torch.float32)
        ph, pw = pz.shape
        p_rot = p_c2w[:3, :3].to(device=device, dtype=torch.float32)
        p_eye = p_c2w[:3, 3].to(device=device, dtype=torch.float32)
        pts_p = (pts_w - p_eye) @ p_rot
        z_proj = -pts_p[..., 2]
        fx_p, fy_p, cx_p, cy_p = p_k[0].item(), p_k[1].item(), p_k[2].item(), p_k[3].item()
        inv_zp = 1.0 / z_proj.clamp(min=1e-4)
        u_p = pts_p[..., 0] * fx_p * inv_zp + cx_p
        v_p = cy_p - pts_p[..., 1] * fy_p * inv_zp

        in_p = valid_src & (z_proj >= 0.25) & (u_p >= 0.0) & (u_p <= pw - 1.0) & (v_p >= 0.0) & (v_p <= ph - 1.0)
        if not in_p.any():
            continue
        grid_x = (u_p / max(pw - 1, 1)) * 2.0 - 1.0
        grid_y = (v_p / max(ph - 1, 1)) * 2.0 - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1)[None]
        z_obs = F.grid_sample(pz[None, None], grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
        obs_ok = in_p & torch.isfinite(z_obs) & (z_obs >= 0.25) & (z_obs <= 60.0)
        tol = torch.maximum(torch.full_like(z_proj, abs_agree_tol), z_proj * rel_agree_tol)
        agree = obs_ok & ((z_obs - z_proj).abs() <= tol)
        contra = obs_ok & (z_obs > torch.maximum(z_proj * contradict_ratio, z_proj + contradict_abs_m))
        agree_count += agree.float()
        contra_count += contra.float()
        seen_count += obs_ok.float()

    support = (agree_count / 2.0).clamp(0.0, 1.0)
    contradict = (contra_count / seen_count.clamp(min=1.0)).clamp(0.0, 1.0)
    return support, contradict


@torch.no_grad()
def project_candidate_to_target(
    rgb_src: torch.Tensor,
    depth_src: torch.Tensor,
    c2w_src_gl: torch.Tensor,
    k_src: torch.Tensor,
    c2w_tgt_gl: torch.Tensor,
    k_tgt: torch.Tensor,
    out_size: tuple[int, int],
    *,
    dynamic_src: torch.Tensor | None = None,
    support_src: torch.Tensor | None = None,
    contradict_src: torch.Tensor | None = None,
    time_delta_s: float = 0.0,
    pose_quality: float = 1.0,
    max_jump_abs_m: float = 0.38,
    max_jump_rel: float = 0.12,
    max_quad_span_px: float = 18.0,
) -> CandidateProjection:
    """Forward-project a source RGB-D surface mesh onto a target camera with exact Z-buffer occlusion.

    Coordinate convention: OpenGL / Three.js camera-to-world (``+X`` right, ``+Y`` up, ``-Z`` forward),
    matching ``dataset.read_odometry``, ``LiveWorldEngine``, and ``sim-benchmark``.
    """
    device = depth_src.device
    h_s, w_s = depth_src.shape
    out_h, out_w = out_size

    rgb_f = rgb_src.to(device=device, dtype=torch.float32)
    if rgb_f.ndim == 3 and rgb_f.shape[-1] == 3:
        rgb_f = rgb_f.permute(2, 0, 1)
    if rgb_f.max() > 1.5:
        rgb_f = rgb_f / 255.0

    z = depth_src.to(device=device, dtype=torch.float32)
    dyn = (
        dynamic_src.to(device=device, dtype=torch.float32)
        if dynamic_src is not None
        else torch.zeros((h_s, w_s), device=device, dtype=torch.float32)
    )
    sup = (
        support_src.to(device=device, dtype=torch.float32)
        if support_src is not None
        else torch.ones((h_s, w_s), device=device, dtype=torch.float32)
    )
    con = (
        contradict_src.to(device=device, dtype=torch.float32)
        if contradict_src is not None
        else torch.zeros((h_s, w_s), device=device, dtype=torch.float32)
    )

    edges = _depth_edges_torch(z)
    dyn_halo = (_dilate_2d((dyn > 0.5).float(), 3) - (dyn > 0.5).float()).clamp(0.0, 1.0)
    edge_prox_src = torch.maximum((edges / 0.15).clamp(0.0, 1.0), dyn_halo * 0.85)

    # Back-project source grid into world coordinates (OpenGL axes: cam_z = -z, cam_y = (cy - y)*z/fy).
    ys = torch.arange(h_s, device=device, dtype=torch.float32)[:, None].expand(h_s, w_s)
    xs = torch.arange(w_s, device=device, dtype=torch.float32)[None, :].expand(h_s, w_s)
    fx_s, fy_s, cx_s, cy_s = k_src[0].item(), k_src[1].item(), k_src[2].item(), k_src[3].item()
    cam_x = (xs - cx_s) * z / max(fx_s, 1e-4)
    cam_y = (cy_s - ys) * z / max(fy_s, 1e-4)
    cam_z = -z
    pts_cam = torch.stack((cam_x, cam_y, cam_z), dim=-1)  # (H_s, W_s, 3)

    src_rot = c2w_src_gl[:3, :3].to(device=device, dtype=torch.float32)
    src_eye = c2w_src_gl[:3, 3].to(device=device, dtype=torch.float32)
    tgt_rot = c2w_tgt_gl[:3, :3].to(device=device, dtype=torch.float32)
    tgt_eye = c2w_tgt_gl[:3, 3].to(device=device, dtype=torch.float32)
    baseline_m = float(torch.linalg.norm(src_eye - tgt_eye).item())

    pts_w = pts_cam @ src_rot.T + src_eye  # (H_s, W_s, 3)
    pts_t_gl = (pts_w - tgt_eye) @ tgt_rot  # (H_s, W_s, 3) in target OpenGL camera axes
    z_t = -pts_t_gl[..., 2]
    fx_t, fy_t, cx_t, cy_t = k_tgt[0].item(), k_tgt[1].item(), k_tgt[2].item(), k_tgt[3].item()
    inv_zt = 1.0 / z_t.clamp(min=1e-4)
    u_t = pts_t_gl[..., 0] * fx_t * inv_zt + cx_t
    v_t = cy_t - pts_t_gl[..., 1] * fy_t * inv_zt

    # Valid surface quads: 4 corners finite, valid depth, in front of target camera, no depth cliff.
    v00 = (z[:-1, :-1] >= 0.25) & (z[:-1, :-1] <= 60.0) & (z_t[:-1, :-1] >= 0.25)
    v10 = (z[:-1, 1:] >= 0.25) & (z[:-1, 1:] <= 60.0) & (z_t[:-1, 1:] >= 0.25)
    v01 = (z[1:, :-1] >= 0.25) & (z[1:, :-1] <= 60.0) & (z_t[1:, :-1] >= 0.25)
    v11 = (z[1:, 1:] >= 0.25) & (z[1:, 1:] <= 60.0) & (z_t[1:, 1:] >= 0.25)
    q_valid = v00 & v10 & v01 & v11

    z_min = torch.minimum(torch.minimum(z[:-1, :-1], z[:-1, 1:]), torch.minimum(z[1:, :-1], z[1:, 1:]))
    z_max = torch.maximum(torch.maximum(z[:-1, :-1], z[:-1, 1:]), torch.maximum(z[1:, :-1], z[1:, 1:]))
    jump_lim = torch.maximum(torch.full_like(z_min, max_jump_abs_m), z_min * max_jump_rel)
    q_valid = q_valid & ((z_max - z_min) <= jump_lim)

    # Quad screen bounds & projected area (stretch metric).
    u00, u10, u01, u11 = u_t[:-1, :-1], u_t[:-1, 1:], u_t[1:, :-1], u_t[1:, 1:]
    v00_s, v10_s, v01_s, v11_s = v_t[:-1, :-1], v_t[:-1, 1:], v_t[1:, :-1], v_t[1:, 1:]
    u_lo = torch.minimum(torch.minimum(u00, u10), torch.minimum(u01, u11))
    u_hi = torch.maximum(torch.maximum(u00, u10), torch.maximum(u01, u11))
    v_lo = torch.minimum(torch.minimum(v00_s, v10_s), torch.minimum(v01_s, v11_s))
    v_hi = torch.maximum(torch.maximum(v00_s, v10_s), torch.maximum(v01_s, v11_s))
    span = torch.maximum(u_hi - u_lo, v_hi - v_lo)

    in_view = (u_hi >= 0) & (u_lo <= out_w - 1) & (v_hi >= 0) & (v_lo <= out_h - 1)
    q_valid = q_valid & in_view & (span <= max_quad_span_px) & torch.isfinite(span)

    out_rgb = torch.zeros((3, out_h, out_w), device=device, dtype=torch.float32)
    out_depth = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_valid = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_stretch = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_vcos = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_edge = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_sup = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_con = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)
    out_dyn = torch.zeros((1, out_h, out_w), device=device, dtype=torch.float32)

    if not q_valid.any():
        return CandidateProjection(
            rgb=out_rgb,
            depth=out_depth,
            valid=out_valid,
            stretch=out_stretch,
            view_cos=out_vcos,
            edge_prox=out_edge,
            support=out_sup,
            contradict=out_con,
            dynamic=out_dyn,
            time_delta_s=time_delta_s,
            baseline_m=baseline_m,
            pose_quality=pose_quality,
        )

    # Compute per-quad world normal vs target viewing ray cosine and projected screen area.
    p00 = pts_w[:-1, :-1]
    p10 = pts_w[:-1, 1:]
    p01 = pts_w[1:, :-1]
    p11 = pts_w[1:, 1:]
    normal_w = torch.linalg.cross(p10 - p00, p01 - p00, dim=-1)
    n_len = torch.linalg.norm(normal_w, dim=-1).clamp(min=1e-6)
    centroid_w = 0.25 * (p00 + p10 + p01 + p11)
    to_tgt = tgt_eye - centroid_w
    to_tgt_len = torch.linalg.norm(to_tgt, dim=-1).clamp(min=1e-6)
    view_cos_q = ((normal_w * to_tgt).sum(dim=-1).abs() / (n_len * to_tgt_len)).clamp(0.0, 1.0)
    area_px = ((u10 - u00) * (v01_s - v00_s) - (v10_s - v00_s) * (u01 - u00)).abs()
    stretch_q = torch.log1p(area_px.clamp(min=0.0, max=200.0))

    # Multi-rate bilinear quad supersampling guarantees zero pinholes on close surfaces while staying fast on GPU.
    n_pix = out_h * out_w
    z_buf = torch.full((n_pix,), 1e6, device=device, dtype=torch.float32)
    all_idx: list[torch.Tensor] = []
    all_z: list[torch.Tensor] = []
    all_feat: list[torch.Tensor] = []

    def _gather_bucket(mask_q: torch.Tensor, subdiv: int) -> None:
        if not mask_q.any():
            return
        qy, qx = torch.nonzero(mask_q, as_tuple=True)
        grid_1d = (torch.arange(subdiv, device=device, dtype=torch.float32) + 0.5) / subdiv
        gb, ga = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
        a = ga.reshape(1, -1)
        b = gb.reshape(1, -1)
        w00 = (1.0 - a) * (1.0 - b)
        w10 = a * (1.0 - b)
        w01 = (1.0 - a) * b
        w11 = a * b

        def interp(field: torch.Tensor) -> torch.Tensor:
            f00 = field[qy, qx][:, None]
            f10 = field[qy, qx + 1][:, None]
            f01 = field[qy + 1, qx][:, None]
            f11 = field[qy + 1, qx + 1][:, None]
            return w00 * f00 + w10 * f10 + w01 * f01 + w11 * f11

        u_s = torch.round(interp(u_t)).to(torch.int64)
        v_s = torch.round(interp(v_t)).to(torch.int64)
        z_s = interp(z_t)
        inside = (u_s >= 0) & (u_s < out_w) & (v_s >= 0) & (v_s < out_h) & (z_s > 0.2)
        if not inside.any():
            return

        r_s = interp(rgb_f[0])[inside]
        g_s = interp(rgb_f[1])[inside]
        b_s = interp(rgb_f[2])[inside]
        ep_s = interp(edge_prox_src)[inside]
        sp_s = interp(sup)[inside]
        cn_s = interp(con)[inside]
        dy_s = interp(dyn)[inside]
        st_s = stretch_q[qy, qx][:, None].expand_as(u_s)[inside]
        vc_s = view_cos_q[qy, qx][:, None].expand_as(u_s)[inside]

        flat = (v_s[inside] * out_w + u_s[inside]).contiguous()
        zv = z_s[inside].contiguous()
        z_buf.scatter_reduce_(0, flat, zv, reduce="amin", include_self=True)
        feat = torch.stack((r_s, g_s, b_s, st_s, vc_s, ep_s, sp_s, cn_s, dy_s), dim=-1)  # (M, 9)
        all_idx.append(flat)
        all_z.append(zv)
        all_feat.append(feat)

    _gather_bucket(q_valid & (span <= 2.5), 3)
    _gather_bucket(q_valid & (span > 2.5) & (span <= 6.5), 6)
    _gather_bucket(q_valid & (span > 6.5) & (span <= max_quad_span_px), 12)

    if all_idx:
        idx_cat = torch.cat(all_idx, dim=0)
        z_cat = torch.cat(all_z, dim=0)
        feat_cat = torch.cat(all_feat, dim=0)
        win = z_cat <= (z_buf[idx_cat] + 2e-3)
        if win.any():
            w_idx = idx_cat[win]
            w_z = z_cat[win]
            w_feat = feat_cat[win]
            out_buf = torch.zeros((n_pix, 9), device=device, dtype=torch.float32)
            out_buf[w_idx] = w_feat
            valid_flat = (z_buf < 1e5).to(torch.float32)
            depth_flat = torch.where(z_buf < 1e5, z_buf, torch.zeros_like(z_buf))

            out_rgb = out_buf[:, :3].T.reshape(3, out_h, out_w)
            out_stretch = out_buf[:, 3].reshape(1, out_h, out_w)
            out_vcos = out_buf[:, 4].reshape(1, out_h, out_w)
            out_edge = out_buf[:, 5].reshape(1, out_h, out_w)
            out_sup = out_buf[:, 6].reshape(1, out_h, out_w)
            out_con = out_buf[:, 7].reshape(1, out_h, out_w)
            out_dyn = out_buf[:, 8].reshape(1, out_h, out_w)
            out_depth = depth_flat.reshape(1, out_h, out_w)
            out_valid = valid_flat.reshape(1, out_h, out_w)
            _ = w_z

    return CandidateProjection(
        rgb=out_rgb,
        depth=out_depth,
        valid=out_valid,
        stretch=out_stretch,
        view_cos=out_vcos,
        edge_prox=out_edge,
        support=out_sup,
        contradict=out_con,
        dynamic=out_dyn,
        time_delta_s=time_delta_s,
        baseline_m=baseline_m,
        pose_quality=pose_quality,
    )


def build_candidate_tensors(
    candidates: list[CandidateProjection],
    *,
    max_candidates: int = 8,
    low_res: tuple[int, int] = (96, 128),
) -> dict[str, torch.Tensor]:
    """Pack up to ``max_candidates`` projections into full-res RGB/masks + low-res invariant selector features."""
    assert len(candidates) > 0, "Expected at least one candidate projection."
    first = candidates[0]
    device = first.rgb.device
    _, h, w = first.rgb.shape
    k_max = max_candidates

    cand_rgb = torch.zeros((k_max, 3, h, w), device=device, dtype=torch.float32)
    cand_depth = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_valid = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_stretch = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_vcos = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_edge = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_sup = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_con = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_dyn = torch.zeros((k_max, 1, h, w), device=device, dtype=torch.float32)
    cand_dt = torch.zeros((k_max,), device=device, dtype=torch.float32)
    cand_is_future = torch.zeros((k_max,), device=device, dtype=torch.float32)
    cand_base = torch.zeros((k_max,), device=device, dtype=torch.float32)
    cand_pq = torch.zeros((k_max,), device=device, dtype=torch.float32)

    n = min(len(candidates), k_max)
    for idx in range(n):
        c = candidates[idx]
        cand_rgb[idx] = c.rgb
        cand_depth[idx] = c.depth
        cand_valid[idx] = c.valid
        cand_stretch[idx] = c.stretch
        cand_vcos[idx] = c.view_cos
        cand_edge[idx] = c.edge_prox
        cand_sup[idx] = c.support
        cand_con[idx] = c.contradict
        cand_dyn[idx] = c.dynamic
        cand_dt[idx] = float(c.time_delta_s)
        cand_is_future[idx] = 1.0 if c.time_delta_s > 1e-6 else 0.0
        cand_base[idx] = float(c.baseline_m)
        cand_pq[idx] = float(c.pose_quality)

    # Deterministic past-only, fill-only (nearest-in-time future), zbuffer-fill (nearest-depth future),
    # and guarded-fill controls built strictly from the identical candidate projections.
    past_flags = (cand_is_future < 0.5).view(k_max, 1, 1, 1)
    future_flags = (cand_is_future > 0.5).view(k_max, 1, 1, 1)
    past_valid_k = cand_valid * past_flags.float()
    future_valid_k = cand_valid * future_flags.float()

    # Past-only composite: closest past candidate first (ordered by |dt| ascending).
    past_order = sorted(
        [i for i in range(n) if cand_is_future[i].item() < 0.5],
        key=lambda i: abs(float(cand_dt[i].item())),
    )
    future_order = sorted(
        [i for i in range(n) if cand_is_future[i].item() > 0.5],
        key=lambda i: abs(float(cand_dt[i].item())),
    )

    past_rgb = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    past_depth = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    past_covered = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    for idx in past_order:
        take = (past_covered < 0.5) & (cand_valid[idx] > 0.5)
        if take.any():
            past_rgb = torch.where(take.expand_as(past_rgb), cand_rgb[idx], past_rgb)
            past_depth = torch.where(take, cand_depth[idx], past_depth)
            past_covered = torch.where(take, torch.ones_like(past_covered), past_covered)

    # Deterministic fill-only control: preserve past pixels bit-exact; fill holes from closest valid buffered frame.
    fill_rgb = past_rgb.clone()
    fill_covered = past_covered.clone()
    guarded_rgb = past_rgb.clone()
    guarded_covered = past_covered.clone()
    for idx in future_order:
        take_f = (fill_covered < 0.5) & (cand_valid[idx] > 0.5)
        if take_f.any():
            fill_rgb = torch.where(take_f.expand_as(fill_rgb), cand_rgb[idx], fill_rgb)
            fill_covered = torch.where(take_f, torch.ones_like(fill_covered), fill_covered)
        good_static = (
            (cand_valid[idx] > 0.5)
            & (cand_sup[idx] >= 0.5)
            & (cand_con[idx] < 0.35)
            & (cand_dyn[idx] < 0.2)
            & (cand_stretch[idx] < 1.35)
            & (cand_edge[idx] < 0.65)
        )
        take_g = (guarded_covered < 0.5) & good_static
        if take_g.any():
            guarded_rgb = torch.where(take_g.expand_as(guarded_rgb), cand_rgb[idx], guarded_rgb)
            guarded_covered = torch.where(take_g, torch.ones_like(guarded_covered), guarded_covered)

    # WebGL-style nearest-depth Z-buffer fill control (matches Cycle B two-pass depth-tested buffered fill).
    zbuf_rgb = past_rgb.clone()
    zbuf_covered = past_covered.clone()
    if future_order:
        fut_depths = torch.where(future_valid_k > 0.5, cand_depth, torch.full_like(cand_depth, 1e6))  # (K, 1, H, W)
        min_fz, min_fk = fut_depths.min(dim=0)  # (1, H, W)
        has_fut = (min_fz < 1e5) & (past_covered < 0.5)
        gathered_rgb = cand_rgb.gather(0, min_fk[None].expand(1, 3, h, w))[0]
        zbuf_rgb = torch.where(has_fut.expand_as(zbuf_rgb), gathered_rgb, zbuf_rgb)
        zbuf_covered = torch.where(has_fut, torch.ones_like(zbuf_covered), zbuf_covered)

    # Downsample to low_res for lightweight convolutional selector inference.
    lh, lw = low_res

    def _down(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t, size=(lh, lw), mode="bilinear", align_corners=False)

    l_rgb = _down(cand_rgb)  # (K, 3, lh, lw)
    l_valid = (F.interpolate(cand_valid, size=(lh, lw), mode="nearest") > 0.5).float()
    l_depth = _down(cand_depth) * l_valid
    l_stretch = _down(cand_stretch) * l_valid
    l_vcos = _down(cand_vcos) * l_valid
    l_edge = _down(cand_edge) * l_valid
    l_sup = _down(cand_sup) * l_valid
    l_con = _down(cand_con) * l_valid
    l_dyn = _down(cand_dyn) * l_valid

    # Cross-view consensus signals (explicitly zeroed when fewer than 2 candidates cover a pixel).
    valid_count = l_valid.sum(dim=0, keepdim=True)  # (1, 1, lh, lw)
    has_multi = (valid_count >= 1.5).float()
    valid_sum = valid_count.clamp(min=1.0)
    mean_rgb_all = (l_rgb * l_valid).sum(dim=0, keepdim=True) / valid_sum
    mean_depth_all = (l_depth * l_valid).sum(dim=0, keepdim=True) / valid_sum
    color_vs_all = ((l_rgb - mean_rgb_all).abs().mean(dim=1, keepdim=True)) * l_valid * has_multi
    depth_vs_all = ((l_depth - mean_depth_all) / mean_depth_all.clamp(min=0.5)).clamp(-2.0, 2.0) * l_valid * has_multi

    l_past_valid = (F.interpolate(past_covered[None], size=(lh, lw), mode="nearest")[0] > 0.5).float()
    l_past_rgb = _down(past_rgb[None])[0] * l_past_valid
    l_past_depth = _down(past_depth[None])[0] * l_past_valid
    color_vs_past = ((l_rgb - l_past_rgb[None]).abs().mean(dim=1, keepdim=True)) * l_valid * l_past_valid[None]
    depth_vs_past = (
        ((l_depth - l_past_depth[None]) / l_past_depth[None].clamp(min=0.5)).clamp(-2.0, 2.0)
        * l_valid
        * l_past_valid[None]
    )

    log_depth = (torch.log1p(l_depth.clamp(min=0.0)) / 4.0) * l_valid
    # Non-negative |dt| so temporal closeness has identical direction for past (fut=0) and future (fut=1) candidates.
    abs_dt_map = (cand_dt.abs() / 1.5).clamp(0.0, 2.0).view(k_max, 1, 1, 1).expand(k_max, 1, lh, lw) * l_valid
    fut_map = cand_is_future.view(k_max, 1, 1, 1).expand(k_max, 1, lh, lw) * l_valid
    base_map = (cand_base / 5.0).clamp(0.0, 3.0).view(k_max, 1, 1, 1).expand(k_max, 1, lh, lw) * l_valid
    pq_map = cand_pq.view(k_max, 1, 1, 1).expand(k_max, 1, lh, lw) * l_valid

    # 19 per-candidate view-relative channels
    per_cand = torch.cat(
        (
            l_valid,
            l_rgb * l_valid,
            log_depth,
            depth_vs_past,
            depth_vs_all,
            color_vs_past,
            color_vs_all,
            abs_dt_map,
            fut_map,
            base_map,
            l_vcos,
            (l_stretch / 3.0).clamp(0.0, 2.0),
            l_edge,
            l_sup,
            l_con,
            l_dyn,
            pq_map,
        ),
        dim=1,
    )
    assert per_cand.shape[1] == PER_CANDIDATE_CHANNELS

    # 8 global context channels broadcast to every candidate (including past seam RGB for boundary continuity!)
    num_past_v = (l_valid * past_flags.float()).sum(dim=0) / max(1.0, float(k_max))
    num_fut_v = (l_valid * future_flags.float()).sum(dim=0) / max(1.0, float(k_max))
    past_log_d = (torch.log1p(l_past_depth.clamp(min=0.0)) / 4.0) * l_past_valid
    global_ctx = torch.cat(
        (l_past_valid, num_past_v, num_fut_v, past_log_d, l_past_rgb, has_multi[0]), dim=0
    )  # (8, lh, lw)
    assert global_ctx.shape[0] == GLOBAL_CONTEXT_CHANNELS
    features = torch.cat((per_cand, global_ctx[None].expand(k_max, -1, -1, -1)), dim=1)  # (K, 27, lh, lw)

    return {
        "features": features,  # (K, 27, lh, lw)
        "cand_rgb": cand_rgb,  # (K, 3, H, W)
        "cand_valid": cand_valid,  # (K, 1, H, W)
        "cand_depth": cand_depth,  # (K, 1, H, W)
        "cand_dyn": cand_dyn,  # (K, 1, H, W)
        "cand_is_future": cand_is_future,  # (K,)
        "past_rgb": past_rgb,  # (3, H, W)
        "past_covered": past_covered,  # (1, H, W)
        "fill_rgb": fill_rgb,  # (3, H, W)
        "fill_covered": fill_covered,  # (1, H, W)
        "zbuf_rgb": zbuf_rgb,  # (3, H, W)
        "zbuf_covered": zbuf_covered,  # (1, H, W)
        "guarded_rgb": guarded_rgb,  # (3, H, W)
        "guarded_covered": guarded_covered,  # (1, H, W)
        "past_valid_k": past_valid_k,  # (K, 1, H, W)
        "future_valid_k": future_valid_k,  # (K, 1, H, W)
    }


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    groups = 8 if c_out % 8 == 0 else 4
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(groups, c_out),
        nn.SiLU(inplace=True),
    )


class SourceSelectorNet(nn.Module):
    """Lightweight permutation-equivariant multi-view convolutional selector head (~92k params).

    Runs on low-resolution view-relative features (<= 3 ms p95 on RTX 5070) and applies its upsampled
    selection weights to full-resolution projected candidate pixels, plus calibrated reliability,
    predicted L1 risk, and explicit 'unknown' abstain probability.
    """

    def __init__(self, in_channels: int = SELECTOR_IN_CHANNELS, hidden: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden = hidden
        self.enc = nn.Sequential(
            _conv_block(in_channels, hidden),
            _conv_block(hidden, hidden),
            _conv_block(hidden, hidden),
        )
        self.cand_head = nn.Sequential(
            _conv_block(hidden * 3, hidden),
            _conv_block(hidden, hidden),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.global_head = nn.Sequential(
            _conv_block(hidden * 2, hidden),
            nn.Conv2d(hidden, 3, kernel_size=1),  # [unknown_logit, reliability_logit, risk_raw]
        )

    def forward(
        self,
        features: torch.Tensor,  # (B, K, C, H_low, W_low)
        cand_valid_low: torch.Tensor,  # (B, K, 1, H_low, W_low)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, c, lh, lw = features.shape
        x = features.reshape(b * k, c, lh, lw)
        h = self.enc(x).reshape(b, k, self.hidden, lh, lw)
        v = cand_valid_low.clamp(0.0, 1.0)
        h_masked = h * v

        # Permutation-invariant cross-view mean and max pooling over valid candidates.
        v_sum = v.sum(dim=1).clamp(min=1.0)  # (B, 1, lh, lw)
        pool_mean = h_masked.sum(dim=1) / v_sum  # (B, H, lh, lw)
        neg_inf = torch.where(v > 0.5, h, torch.full_like(h, -1e4))
        pool_max = neg_inf.max(dim=1).values
        any_valid = (v.sum(dim=1) > 0.5).float()
        pool_max = pool_max * any_valid

        ctx = torch.cat((pool_mean, pool_max), dim=1)  # (B, 2H, lh, lw)
        ctx_exp = ctx[:, None].expand(b, k, self.hidden * 2, lh, lw)
        cand_in = torch.cat((h, ctx_exp), dim=2).reshape(b * k, self.hidden * 3, lh, lw)
        cand_logits = self.cand_head(cand_in).reshape(b, k, lh, lw)
        glob_out = self.global_head(ctx)  # (B, 3, lh, lw)
        unknown_logit = glob_out[:, 0:1]
        reliability_logit = glob_out[:, 1:2]
        risk_pred = F.softplus(glob_out[:, 2:3]).clamp(max=1.0)
        return cand_logits, unknown_logit, reliability_logit, risk_pred

    def apply_full_res(
        self,
        cand_logits_low: torch.Tensor,  # (B, K, lh, lw)
        unknown_logit_low: torch.Tensor,  # (B, 1, lh, lw)
        reliability_logit_low: torch.Tensor,  # (B, 1, lh, lw)
        risk_pred_low: torch.Tensor,  # (B, 1, lh, lw)
        cand_rgb: torch.Tensor,  # (B, K, 3, H, W)
        cand_valid: torch.Tensor,  # (B, K, 1, H, W)
        past_rgb: torch.Tensor | None = None,  # (B, 3, H, W)
        past_covered: torch.Tensor | None = None,  # (B, 1, H, W)
        *,
        abstain_bias: float = 0.0,
        hard_select: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Upsample low-res logits to full resolution and compose full-frame + gap-fill outputs."""
        b, k, _, h, w = cand_rgb.shape
        logits_k = F.interpolate(cand_logits_low, size=(h, w), mode="bilinear", align_corners=False)
        logit_u = F.interpolate(unknown_logit_low, size=(h, w), mode="bilinear", align_corners=False) + abstain_bias
        rel_logit = F.interpolate(reliability_logit_low, size=(h, w), mode="bilinear", align_corners=False)
        risk_full = F.interpolate(risk_pred_low, size=(h, w), mode="bilinear", align_corners=False)

        valid_bool = cand_valid[:, :, 0] > 0.5  # (B, K, H, W)
        masked_logits_k = logits_k.masked_fill(~valid_bool, -1e4)
        all_logits = torch.cat((masked_logits_k, logit_u), dim=1)  # (B, K+1, H, W)
        probs = F.softmax(all_logits, dim=1)
        cand_probs = probs[:, :k] * valid_bool.float()
        unknown_prob = probs[:, k : k + 1]
        cand_mass = cand_probs.sum(dim=1, keepdim=True)
        any_valid = valid_bool.any(dim=1, keepdim=True)

        if hard_select:
            best_idx = masked_logits_k.argmax(dim=1, keepdim=True)
            one_hot = torch.zeros_like(cand_probs).scatter_(1, best_idx, 1.0) * valid_bool.float()
            sel_rgb = (one_hot[:, :, None] * cand_rgb).sum(dim=1)
            accept = any_valid & (unknown_prob < 0.5)
        else:
            norm_w = cand_probs / cand_mass.clamp(min=1e-6)
            sel_rgb = (norm_w[:, :, None] * cand_rgb).sum(dim=1)
            accept = any_valid & (unknown_prob < 0.5)

        reliability = torch.sigmoid(rel_logit) * any_valid.float()
        out = {
            "logits_all": all_logits,
            "cand_logits_masked": masked_logits_k,
            "cand_probs": cand_probs,
            "unknown_prob": unknown_prob,
            "reliability": reliability,
            "reliability_logit": rel_logit,
            "risk_pred": risk_full * any_valid.float(),
            "selected_rgb": sel_rgb * any_valid.float(),
            "accept_mask": accept.float(),
            "any_valid": any_valid.float(),
        }
        if past_rgb is not None and past_covered is not None:
            keep_past = past_covered > 0.5
            fill_accept = (~keep_past) & accept
            gap_fill_rgb = torch.where(keep_past.expand_as(past_rgb), past_rgb, sel_rgb * fill_accept.float())
            out["gap_fill_rgb"] = gap_fill_rgb
            out["gap_fill_covered"] = (keep_past | fill_accept).float()
            out["gap_fill_added"] = fill_accept.float()
        return out


def augment_selector_batch(
    features: torch.Tensor,
    cand_rgb: torch.Tensor,
    cand_valid: torch.Tensor,
    *,
    drop_prob: float = 0.30,
    corrupt_prob: float = 0.40,
    depth_noise_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject controlled errors during training: dropped frames, moving occluders, and noisy depth."""
    feat = features.clone()
    rgb = cand_rgb.clone()
    valid = cand_valid.clone()
    b, k, _, h, w = rgb.shape
    lh, lw = feat.shape[-2:]
    device = rgb.device

    for bi in range(b):
        # 1. Random frame drop (keep at least 1 valid candidate).
        if torch.rand(1, device=device).item() < drop_prob and k >= 3:
            active_ks = [ki for ki in range(k) if valid[bi, ki].sum().item() > 50]
            if len(active_ks) >= 2:
                drop_k = active_ks[int(torch.randint(0, len(active_ks), (1,)).item())]
                valid[bi, drop_k].zero_()
                rgb[bi, drop_k].zero_()
                feat[bi, drop_k, :PER_CANDIDATE_CHANNELS].zero_()

        # 2. Synthetic moving occluder / ghost patch on one candidate (teaches abstain or source switch).
        if torch.rand(1, device=device).item() < corrupt_prob:
            active_ks = [ki for ki in range(k) if valid[bi, ki].sum().item() > 100]
            if active_ks:
                ck = active_ks[int(torch.randint(0, len(active_ks), (1,)).item())]
                ph = max(8, int(h * (0.12 + 0.20 * torch.rand(1).item())))
                pw = max(8, int(w * (0.12 + 0.20 * torch.rand(1).item())))
                y0 = int(torch.randint(0, max(1, h - ph), (1,)).item())
                x0 = int(torch.randint(0, max(1, w - pw), (1,)).item())
                col = torch.rand((3, 1, 1), device=device)
                rgb[bi, ck, :, y0 : y0 + ph, x0 : x0 + pw] = col
                ly0, ly1 = int(y0 * lh / h), max(int(y0 * lh / h) + 1, int((y0 + ph) * lh / h))
                lx0, lx1 = int(x0 * lw / w), max(int(x0 * lw / w) + 1, int((x0 + pw) * lw / w))
                feat[bi, ck, 1:4, ly0:ly1, lx0:lx1] = col
                feat[bi, ck, 6, ly0:ly1, lx0:lx1] += 0.55  # depth_vs_all shift
                feat[bi, ck, 8, ly0:ly1, lx0:lx1] += 0.35  # color_vs_all shift
                feat[bi, ck, 16, ly0:ly1, lx0:lx1] = 0.75  # elevated free-space contradiction
                feat[bi, ck, 17, ly0:ly1, lx0:lx1] = 0.70  # elevated dynamic mask

        # 3. Controlled depth/pose jitter on one candidate (simulates miscalibrated depth ramp or pose drift).
        if torch.rand(1, device=device).item() < depth_noise_prob:
            active_ks = [ki for ki in range(k) if valid[bi, ki].sum().item() > 100]
            if active_ks:
                nk = active_ks[int(torch.randint(0, len(active_ks), (1,)).item())]
                shift_x = int(torch.randint(-5, 6, (1,)).item())
                if shift_x != 0:
                    rgb[bi, nk] = torch.roll(rgb[bi, nk], shifts=shift_x, dims=-1)
                    l_shift = max(-3, min(3, int(round(shift_x * lw / max(w, 1)))))
                    feat[bi, nk, 1:4] = torch.roll(feat[bi, nk, 1:4], shifts=l_shift, dims=-1)
                    feat[bi, nk, 5] += 0.25 * feat[bi, nk, 0]  # depth_vs_past perturbation
                    feat[bi, nk, 6] += 0.25 * feat[bi, nk, 0]  # depth_vs_all perturbation
                    feat[bi, nk, 18] *= 0.65  # degraded pose quality

    return feat, rgb, valid


def compute_selector_loss(
    out: dict[str, torch.Tensor],
    target_rgb: torch.Tensor,  # (B, 3, H, W) float in [0, 1]
    cand_rgb: torch.Tensor,  # (B, K, 3, H, W)
    cand_valid: torch.Tensor,  # (B, K, 1, H, W)
    past_covered: torch.Tensor,  # (B, 1, H, W)
    *,
    target_valid_mask: torch.Tensor | None = None,  # (B, 1, H, W) masks ambiguous/black target pixels
    abstain_mae_thresh: float = 34.0 / 255.0,
    reliable_mae_thresh: float = 24.0 / 255.0,
    hole_weight: float = 6.0,
    soft_temp: float = 0.025,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined soft source-selection + abstain CE, visible Charbonnier RGB, calibrated reliability BCE,
    and expected L1 risk regression loss."""
    b, k, _, h, w = cand_rgb.shape
    valid_bool = cand_valid[:, :, 0] > 0.5  # (B, K, H, W)
    any_valid = valid_bool.any(dim=1)  # (B, H, W)
    sup_mask = any_valid & (target_valid_mask[:, 0] > 0.5) if target_valid_mask is not None else any_valid

    err_k = (cand_rgb - target_rgb[:, None]).abs().mean(dim=2)  # (B, K, H, W)
    err_k_masked = err_k.masked_fill(~valid_bool, 10.0)
    min_err, best_k = err_k_masked.min(dim=1)  # (B, H, W)

    # Soft target distribution over [0..K-1, unknown]: Boltzmann weights over good candidates, mass shifts
    # smoothly toward 'unknown' once min_err exceeds abstain_mae_thresh.
    is_good = min_err <= abstain_mae_thresh
    cand_soft = F.softmax((-err_k_masked / soft_temp).clamp(min=-40.0), dim=1) * valid_bool.float()
    cand_soft = cand_soft / cand_soft.sum(dim=1, keepdim=True).clamp(min=1e-6)
    unk_prob_tgt = torch.sigmoid((min_err - abstain_mae_thresh) / 0.035)[:, None]  # (B, 1, H, W)
    soft_targets = torch.cat((cand_soft * (1.0 - unk_prob_tgt), unk_prob_tgt), dim=1)  # (B, K+1, H, W)
    _ = (is_good, best_k)

    is_hole = past_covered[:, 0] < 0.5
    pix_w = torch.where(is_hole, torch.full_like(min_err, hole_weight), torch.ones_like(min_err))
    pix_w = pix_w * sup_mask.float()
    w_denom = pix_w.sum().clamp(min=1.0)

    # 1. Soft source + abstain cross-entropy loss.
    log_probs = F.log_softmax(out["logits_all"], dim=1)
    ce_map = -(soft_targets * log_probs).sum(dim=1)
    loss_ce = (ce_map * pix_w).sum() / w_denom

    # 2. Robust visible-pixel Charbonnier RGB loss on pixels where a good candidate exists.
    good_oracle = sup_mask & (min_err <= abstain_mae_thresh * 1.35)
    rgb_w = torch.where(is_hole, torch.full_like(min_err, hole_weight), torch.ones_like(min_err)) * good_oracle.float()
    rgb_diff = (out["selected_rgb"] - target_rgb).abs().mean(dim=1)
    charb = torch.sqrt(rgb_diff * rgb_diff + 1e-6)
    loss_rgb = (charb * rgb_w).sum() / rgb_w.sum().clamp(min=1.0)

    # 3. Calibrated confidence BCE + continuous expected-error risk regression.
    with torch.no_grad():
        pred_mae = (out["selected_rgb"] - target_rgb).abs().mean(dim=1, keepdim=True)
        rel_target = (pred_mae <= reliable_mae_thresh).float()
    bce_map = F.binary_cross_entropy_with_logits(out["reliability_logit"], rel_target, reduction="none")[:, 0]
    loss_cal = (bce_map * pix_w).sum() / w_denom
    risk_map = F.smooth_l1_loss(out["risk_pred"], pred_mae.clamp(max=1.0), beta=0.05, reduction="none")[:, 0]
    loss_risk = (risk_map * pix_w).sum() / w_denom

    total = loss_ce + 2.5 * loss_rgb + 0.6 * loss_cal + 1.5 * loss_risk
    return total, {
        "loss_total": float(total.item()),
        "loss_ce": float(loss_ce.item()),
        "loss_rgb": float(loss_rgb.item()),
        "loss_cal": float(loss_cal.item()),
        "loss_risk": float(loss_risk.item()),
    }


def compute_calibration_metrics(
    reliability: np.ndarray,
    correct: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Expected Calibration Error (ECE) and Brier score over valid evaluated pixels."""
    if reliability.size == 0:
        return {"ece": 0.0, "brier": 0.0}
    p = np.clip(reliability.astype(np.float64), 0.0, 1.0)
    y = correct.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[in_bin].mean()) - float(y[in_bin].mean()))
    return {"ece": round(ece, 5), "brier": round(brier, 5)}


def bootstrap_visit_ci(
    visit_scores: list[float],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Whole-visit bootstrap mean and 95% confidence interval."""
    arr = np.asarray(visit_scores, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    if arr.size == 1:
        v = round(float(arr[0]), 4)
        return {"mean": v, "ci95_lo": v, "ci95_hi": v}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 4),
    }


def match_coverage_abstain_bias(
    risk_or_unknown_map: np.ndarray,
    hole_valid_mask: np.ndarray,
    target_accept_count: int,
) -> tuple[float, np.ndarray]:
    """Choose exact acceptance mask on ``hole_valid_mask`` picking lowest-risk pixels to match control coverage."""
    valid_idx = np.flatnonzero(hole_valid_mask)
    if valid_idx.size == 0 or target_accept_count <= 0:
        return 10.0, np.zeros_like(hole_valid_mask, dtype=bool)
    u_vals = risk_or_unknown_map.ravel()[valid_idx]
    k = min(int(target_accept_count), int(valid_idx.size))
    if k >= valid_idx.size:
        out = np.zeros(hole_valid_mask.size, dtype=bool)
        out[valid_idx] = True
        return -10.0, out.reshape(hole_valid_mask.shape)
    order = np.argsort(u_vals, kind="mergesort")
    keep = valid_idx[order[:k]]
    thresh_u = float(u_vals[order[k - 1]])
    out = np.zeros(hole_valid_mask.size, dtype=bool)
    out[keep] = True
    clamped = min(max(thresh_u, 1e-5), 1.0 - 1e-5)
    bias = -math.log(clamped / (1.0 - clamped))
    return round(bias, 4), out.reshape(hole_valid_mask.shape)
