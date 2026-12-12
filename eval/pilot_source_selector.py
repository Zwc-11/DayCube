"""Cycle D pilot: strict visit-split dataset builder, SourceSelectorNet training, held-out real
visit evaluation, independent raised-camera synthetic evaluation, latency benchmark, and visual
comparison panel generator.

Protocol (exports/world-plan/world-model-plan.md §5):
  1. Deduplicate all local captures by SHA-256 and split strictly by place/visit before extracting
     any frames. Zero frames from held-out visits or synthetic scenes enter training or tuning.
  2. Hide every target photograph strictly: exclude it from candidate projections, causal support
     votes, free-space contradiction, normalization, and features.
  3. Train a compact low-res convolutional selector head (SourceSelectorNet) on view-relative
     features from real training visits only (mixed precision, controlled-error augmentations),
     applying upsampled weights to full-resolution projected candidate pixels.
  4. Evaluate on completely unseen held-out real visits (nov27_concourse incl. 8.8/10.1/14.9 s,
     scan_042911, vlog_mixed) and separately on the explicitly synthetic independent raised/behind
     cameras (sim_town above +6 m and behind +2 m, with both causal DAV2-LoRA depth and true depth).
  5. Compare at exact matched coverage against fill-only, WebGL Z-buffer fill, guarded-fill, and
     nearest-copy controls; verify moving-edge ghosts, ECE/Brier calibration, whole-visit bootstrap
     CIs, RTX 5070 p95 inference latency, and visually inspect worst failures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "recon"))
sys.path.insert(0, str(ROOT / "services" / "ingest"))

from ingest.splat import dataset as splat_dataset  # noqa: E402
from odometry import LearnedFeatureBackend, VisualOdometry, warm_pnp  # noqa: E402
from source_selector import (  # noqa: E402
    SELECTOR_IN_CHANNELS,
    SourceSelectorNet,
    augment_selector_batch,
    bootstrap_visit_ci,
    build_candidate_tensors,
    compute_calibration_metrics,
    compute_causal_support,
    compute_selector_loss,
    match_coverage_abstain_bias,
    project_candidate_to_target,
)
from street_objects import extract_observations, load_raw_detector  # noqa: E402
from world_engine import load_fast_depth_model, resolve_depth_adapter  # noqa: E402

CACHE_DIR = ROOT / ".cache" / "selector-pilot" / "v1"
CKPT_PATH = ROOT / ".cache" / "finetuned" / "source-selector-v1.pt"
REPORT_PATH = ROOT / "exports" / "world-plan" / "cycle-d-selector.json"
SHOTS_DIR = ROOT / "exports" / "world-plan" / "cycle-d-shots"

MAX_CANDIDATES = 8
MAX_PAST_CANDIDATES = 5
MAX_FUTURE_CANDIDATES = 3
RELIABLE_MAE_255 = 24.0


@dataclass
class FrameRecord:
    frame_id: int
    t: float
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 metres
    dynamic: np.ndarray  # (H, W) float32 in [0, 1]
    c2w_gl: np.ndarray  # (4, 4) float32 OpenGL c2w
    k: np.ndarray  # (4,) float32 [fx, fy, cx, cy] at (H, W)
    pose_quality: float = 1.0
    tracking_ok: bool = True
    reset: bool = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def target_size_for_aspect(w: int, h: int, long_side: int = 256) -> tuple[int, int]:
    """Return (out_w, out_h) preserving aspect ratio, both divisible by 8."""
    if w >= h:
        ow = long_side
        oh = max(64, int(round(long_side * h / max(w, 1) / 8.0)) * 8)
    else:
        oh = long_side
        ow = max(64, int(round(long_side * w / max(h, 1) / 8.0)) * 8)
    return ow, oh


def decode_video_frames(
    video: Path,
    frame_indices: list[int] | np.ndarray,
    size: tuple[int, int],
) -> list[np.ndarray]:
    """Decode specific 0-based frame indices from a video via ffmpeg at (w, h)."""
    idxs = np.asarray(frame_indices, dtype=int)
    rgbs, found = splat_dataset.frames_at(video, idxs, size)
    if not found.all():
        missing = idxs[~found].tolist()[:5]
        raise RuntimeError(f"Failed to decode frames {missing} from {video}")
    return [rgbs[i] for i in range(len(idxs))]


def probe_video_meta(video: Path) -> tuple[int, int, float, int]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(video),
        ],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    dur = float(st.get("duration", 0.0))
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / max(den, 1)
    nb = int(st["nb_frames"]) if st.get("nb_frames", "").isdigit() else int(round(dur * fps))
    return w, h, fps, nb


def parse_stray_odometry(
    odom_text: str,
    cam_matrix_text: str | None,
    vid_w: int,
    vid_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Stray/DA3 odometry.csv + camera_matrix.csv into OpenGL c2w and K at (vid_w, vid_h)."""
    reader = csv.reader(io.StringIO(odom_text))
    header = [h.strip() for h in next(reader)]
    rows = [r for r in reader if len(r) >= 9]
    col = {name: header.index(name) for name in header}

    def num(r: list[str], k: str) -> float:
        return float(r[col[k]]) if k in col and r[col[k]].strip() else np.nan

    data = np.array(
        [
            [num(r, k) for k in ("timestamp", "x", "y", "z", "qx", "qy", "qz", "qw", "fx", "fy", "cx", "cy")]
            for r in rows
        ]
    )
    frame = np.array([int(r[col["frame"]]) for r in rows])
    c2w = np.tile(np.eye(4), (len(rows), 1, 1))
    c2w[:, :3, :3] = splat_dataset.rotation(data[:, 4:8])
    c2w[:, :3, 1:3] *= -1  # OpenCV camera axes -> OpenGL (+X right, +Y up, -Z forward)
    c2w[:, :3, 3] = data[:, 1:4]
    k_arr = data[:, 8:12]
    if not np.isfinite(k_arr).all():
        assert cam_matrix_text is not None
        m = np.loadtxt(io.StringIO(cam_matrix_text), delimiter=",")
        k_arr = np.tile([m[0, 0], m[1, 1], m[0, 2], m[1, 2]], (len(rows), 1))
    sx = vid_w / (2.0 * np.median(k_arr[:, 2]))
    sy = vid_h / (2.0 * np.median(k_arr[:, 3]))
    if abs(sx - 1.0) > 0.05 or abs(sy - 1.0) > 0.05:
        k_arr = k_arr * np.array([sx, sy, sx, sy])
    t = data[:, 0] - data[0, 0]
    return frame, t, c2w.astype(np.float32), k_arr.astype(np.float32)


def scale_k(k: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return np.array(
        [
            k[0] * sx,
            k[1] * sy,
            (k[2] + 0.5) * sx - 0.5,
            (k[3] + 0.5) * sy - 0.5,
        ],
        dtype=np.float32,
    )


def sim_pose_to_c2w_gl(entry: dict[str, Any]) -> np.ndarray:
    """Convert sim-benchmark {position, forward, up} into right-handed OpenGL c2w (+X right, +Y up, -Z forward)."""
    pos = np.asarray(entry["position"], dtype=np.float64)
    fwd = np.asarray(entry["forward"], dtype=np.float64)
    up = np.asarray(entry["up"], dtype=np.float64)
    fwd = fwd / max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, up)
    right = right / max(np.linalg.norm(right), 1e-8)
    true_up = np.cross(right, fwd)
    true_up = true_up / max(np.linalg.norm(true_up), 1e-8)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = true_up
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = pos
    return c2w


def compute_dynamic_mask(detect_raw: Any, rgb: np.ndarray, depth: np.ndarray, hfov_deg: float = 70.0) -> np.ndarray:
    raw_det = detect_raw(rgb)
    _, dyn_bool = extract_observations(raw_det, rgb, depth, hfov_deg)
    return dyn_bool.astype(np.float32)


def load_stray_dir_visit(
    capture_dir: Path,
    *,
    detect_raw: Any,
    video_path: Path | None = None,
    indices: np.ndarray | None = None,
    long_side: int = 256,
    max_depth_m: float = 25.0,
) -> tuple[list[FrameRecord], str]:
    video = video_path or (capture_dir / "rgb.mp4")
    if not video.is_file():
        video = capture_dir.parent / "video.mp4"
    sha = sha256_file(capture_dir / "odometry.csv")
    vid_w, vid_h, _, _ = probe_video_meta(video)
    odom_text = (capture_dir / "odometry.csv").read_text(encoding="utf-8-sig")
    cam_path = capture_dir / "camera_matrix.csv"
    cam_text = cam_path.read_text(encoding="utf-8-sig") if cam_path.is_file() else None
    frame_ids, ts, c2ws, ks = parse_stray_odometry(odom_text, cam_text, vid_w, vid_h)

    sel = np.arange(len(frame_ids), dtype=int) if indices is None else np.asarray(indices, dtype=int)

    out_w, out_h = target_size_for_aspect(vid_w, vid_h, long_side=long_side)
    # Match video frame indices carefully: DA3 captures store rgb.mp4 with 1 frame per odometry row.
    rgbs = decode_video_frames(video, sel, (out_w, out_h))
    records: list[FrameRecord] = []
    for pos, idx in enumerate(sel):
        fid = int(frame_ids[idx])
        depth_path = capture_dir / "depth" / f"{fid:06d}.png"
        if not depth_path.is_file():
            continue
        with Image.open(depth_path) as im:
            z = np.asarray(im, dtype=np.float32) * 0.001
        z_rs = np.array(Image.fromarray(z).resize((out_w, out_h), Image.Resampling.NEAREST), dtype=np.float32)
        z_rs[(z_rs < 0.25) | (z_rs > max_depth_m) | (~np.isfinite(z_rs))] = 0.0
        k_scaled = scale_k(ks[idx], vid_w, vid_h, out_w, out_h)
        hfov = float(np.degrees(2.0 * np.arctan(out_w / (2.0 * max(k_scaled[0], 1.0)))))
        dyn = compute_dynamic_mask(detect_raw, rgbs[pos], z_rs, hfov)
        records.append(
            FrameRecord(
                frame_id=fid,
                t=float(ts[idx]),
                rgb=rgbs[pos],
                depth=z_rs,
                dynamic=dyn,
                c2w_gl=c2ws[idx],
                k=k_scaled,
                pose_quality=1.0,
            )
        )
    return records, sha


def load_stray_zip_visit(
    zip_path: Path,
    prefix: str,
    *,
    detect_raw: Any,
    video_member: str | None = None,
    long_side: int = 256,
    max_depth_m: float = 35.0,
) -> tuple[list[FrameRecord], str]:
    with zipfile.ZipFile(zip_path) as zf, tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        odom_bytes = zf.read(f"{prefix}/odometry.csv")
        sha = sha256_bytes(odom_bytes)
        (tmp / "odometry.csv").write_bytes(odom_bytes)
        if f"{prefix}/camera_matrix.csv" in zf.namelist():
            (tmp / "camera_matrix.csv").write_bytes(zf.read(f"{prefix}/camera_matrix.csv"))
        vid_key = video_member or f"{prefix}/rgb.mp4"
        (tmp / "rgb.mp4").write_bytes(zf.read(vid_key))
        depth_dir = tmp / "depth"
        depth_dir.mkdir()
        dpfx = f"{prefix}/depth/"
        for name in zf.namelist():
            if name.startswith(dpfx) and name.endswith(".png"):
                (depth_dir / Path(name).name).write_bytes(zf.read(name))
        records, _ = load_stray_dir_visit(tmp, detect_raw=detect_raw, long_side=long_side, max_depth_m=max_depth_m)
    return records, sha


def load_causal_video_visit(
    video_path: Path,
    *,
    predict_depth: Any,
    detect_raw: Any,
    feature_backend: Any,
    sample_hz: float = 6.0,
    start_s: float = 0.0,
    max_duration_s: float = 45.0,
    hfov_deg: float = 75.0,
    long_side: int = 256,
) -> tuple[list[FrameRecord], str]:
    """Run causal DAV2-LoRA + Mask R-CNN + masked VisualOdometry on a raw video stream."""
    sha = sha256_file(video_path)
    vid_w, vid_h, fps, nb_frames = probe_video_meta(video_path)
    dur = min(max_duration_s, max(0.0, nb_frames / max(fps, 1.0) - start_s))
    n_steps = max(2, int(math.floor(dur * sample_hz)))
    frame_idxs = sorted(
        {min(nb_frames - 1, max(0, int(round((start_s + i / sample_hz) * fps)))) for i in range(n_steps)}
    )
    # Run VO at live-engine resolution (384 long side) for realistic causal poses, then scale to selector size.
    vo_w, vo_h = target_size_for_aspect(vid_w, vid_h, long_side=384)
    out_w, out_h = target_size_for_aspect(vid_w, vid_h, long_side=long_side)
    rgbs_vo = decode_video_frames(video_path, frame_idxs, (vo_w, vo_h))

    vo = VisualOdometry(backend=feature_backend)
    records: list[FrameRecord] = []
    focal_out = out_w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    k_out = np.array([focal_out, focal_out, (out_w - 1) * 0.5, (out_h - 1) * 0.5], dtype=np.float32)

    for fid, rgb_vo in zip(frame_idxs, rgbs_vo, strict=True):
        t_s = float(fid) / max(fps, 1.0)
        raw_depth = predict_depth(rgb_vo).astype(np.float32)
        raw_det = detect_raw(rgb_vo)
        _, dyn_bool = extract_observations(raw_det, rgb_vo, raw_depth, hfov_deg)
        odom = vo.step(rgb_vo, raw_depth, dyn_bool, hfov_deg, t_s)
        depth_scale = float(odom.depth_scale)
        stable_depth = raw_depth * depth_scale
        res_mask = odom.residual_motion_mask
        comb_dyn = (dyn_bool | res_mask) if (res_mask is not None and np.any(res_mask)) else dyn_bool

        rgb_out = np.asarray(Image.fromarray(rgb_vo).resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        d_out = np.array(
            Image.fromarray(stable_depth).resize((out_w, out_h), Image.Resampling.NEAREST), dtype=np.float32
        )
        d_out[(d_out < 0.25) | (d_out > 45.0) | (~np.isfinite(d_out))] = 0.0
        dyn_out = (
            np.asarray(
                Image.fromarray(comb_dyn.astype(np.uint8) * 255).resize((out_w, out_h), Image.Resampling.NEAREST)
            )
            > 127
        ).astype(np.float32)
        records.append(
            FrameRecord(
                frame_id=int(fid),
                t=t_s,
                rgb=rgb_out,
                depth=d_out,
                dynamic=dyn_out,
                c2w_gl=odom.c2w_gl.astype(np.float32),
                k=k_out,
                pose_quality=float(odom.pose_quality),
                tracking_ok=bool(odom.tracking_ok),
                reset=bool(odom.reset),
            )
        )
    return records, sha


def load_sim_town_data(
    *,
    predict_depth: Any,
    detect_raw: Any,
    long_side: int = 288,
) -> dict[str, Any]:
    """Load explicitly synthetic sim-benchmark phone stream + independent behind/above truth views."""
    bundle_dir = ROOT / "test-results" / "claude-bundle" / "2026-11-27-scan-video"
    sim_zip = bundle_dir / "sim-benchmark.zip"
    sha = sha256_file(sim_zip)
    with zipfile.ZipFile(sim_zip) as zf, tempfile.TemporaryDirectory() as tmp_str:
        poses = json.loads(zf.read("truth/poses.json"))
        video = Path(tmp_str) / "walk.mp4"
        video.write_bytes(zf.read("truth/walk.mp4"))

        phone_meta = poses["phone"]
        pw_raw, ph_raw = phone_meta["size"]
        pw, ph = target_size_for_aspect(pw_raw, ph_raw, long_side=long_side)
        phone_frames = phone_meta["frames"]
        idxs = np.arange(len(phone_frames), dtype=int)
        phone_rgbs = decode_video_frames(video, idxs, (pw, ph))
        f_phone = pw / (2.0 * math.tan(phone_meta["hfov"] / 2.0))
        k_phone = np.array([f_phone, f_phone, (pw - 1) * 0.5, (ph - 1) * 0.5], dtype=np.float32)
        hfov_phone = float(math.degrees(phone_meta["hfov"]))

        gt_depths: list[np.ndarray] = []
        raw_dav2_depths: list[np.ndarray] = []
        dyns: list[np.ndarray] = []
        for i, rgb in enumerate(phone_rgbs):
            with Image.open(io.BytesIO(zf.read(f"truth/depth/phone/{i:04d}.png"))) as im:
                gt_d = np.asarray(im, dtype=np.float32) * 0.002
            gt_rs = np.array(Image.fromarray(gt_d).resize((pw, ph), Image.Resampling.NEAREST), dtype=np.float32)
            gt_rs[(gt_rs < 0.25) | (gt_rs > 55.0)] = 0.0
            gt_depths.append(gt_rs)

            pred_d = predict_depth(rgb).astype(np.float32)
            raw_dav2_depths.append(pred_d)
            dyns.append(compute_dynamic_mask(detect_raw, rgb, pred_d, hfov_phone))

        # Strictly causal early-frame median scale fit (frames 0..9 only, never peeking at later frames!).
        ratios = []
        for i in range(min(10, len(gt_depths))):
            m = (gt_depths[i] > 1.0) & (gt_depths[i] < 25.0) & (raw_dav2_depths[i] > 0.25)
            if m.any():
                ratios.append(float(np.median(gt_depths[i][m] / raw_dav2_depths[i][m])))
        causal_scale = float(np.median(ratios)) if ratios else 1.0

        phone_gt: list[FrameRecord] = []
        phone_dav2: list[FrameRecord] = []
        for i, fmeta in enumerate(phone_frames):
            c2w = sim_pose_to_c2w_gl(fmeta)
            d_cal = raw_dav2_depths[i] * causal_scale
            d_cal[(d_cal < 0.25) | (d_cal > 55.0) | (~np.isfinite(d_cal))] = 0.0
            phone_gt.append(
                FrameRecord(
                    frame_id=i,
                    t=float(fmeta["t"]),
                    rgb=phone_rgbs[i],
                    depth=gt_depths[i],
                    dynamic=dyns[i],
                    c2w_gl=c2w,
                    k=k_phone,
                )
            )
            phone_dav2.append(
                FrameRecord(
                    frame_id=i,
                    t=float(fmeta["t"]),
                    rgb=phone_rgbs[i],
                    depth=d_cal,
                    dynamic=dyns[i],
                    c2w_gl=c2w,
                    k=k_phone,
                )
            )

        targets: dict[str, list[FrameRecord]] = {}
        for cam_name, zips in [
            ("behind", ("sim-truth-behind-1.zip", "sim-truth-behind-2.zip")),
            ("above", ("sim-truth-above-1.zip", "sim-truth-above-2.zip")),
        ]:
            cam_meta = poses[cam_name]
            tw_raw, th_raw = cam_meta["size"]
            tw, th = target_size_for_aspect(tw_raw, th_raw, long_side=long_side)
            f_tgt = tw / (2.0 * math.tan(cam_meta["hfov"] / 2.0))
            k_tgt = np.array([f_tgt, f_tgt, (tw - 1) * 0.5, (th - 1) * 0.5], dtype=np.float32)

            rgb_blobs: dict[str, bytes] = {}
            for zn in zips:
                with zipfile.ZipFile(bundle_dir / zn) as tz:
                    for member in tz.namelist():
                        if member.endswith(".png"):
                            rgb_blobs[member] = tz.read(member)

            cam_recs: list[FrameRecord] = []
            for j, fmeta in enumerate(cam_meta["frames"]):
                key = f"{cam_name}/{j:04d}.png"
                with Image.open(io.BytesIO(rgb_blobs[key])) as im:
                    rgb = np.asarray(im.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
                with Image.open(io.BytesIO(zf.read(f"truth/depth/{cam_name}/{j:04d}.png"))) as im:
                    d_t = np.asarray(im, dtype=np.float32) * 0.002
                d_rs = np.array(Image.fromarray(d_t).resize((tw, th), Image.Resampling.NEAREST), dtype=np.float32)
                d_rs[(d_rs < 0.25) | (d_rs > 60.0)] = 0.0
                cam_recs.append(
                    FrameRecord(
                        frame_id=j,
                        t=float(fmeta["t"]),
                        rgb=rgb,
                        depth=d_rs,
                        dynamic=np.zeros((th, tw), dtype=np.float32),
                        c2w_gl=sim_pose_to_c2w_gl(fmeta),
                        k=k_tgt,
                    )
                )
            targets[cam_name] = cam_recs

    return {
        "sha256": sha,
        "synthetic": True,
        "causal_dav2_scale": round(causal_scale, 4),
        "phone_gt": phone_gt,
        "phone_dav2": phone_dav2,
        "behind": targets["behind"],
        "above": targets["above"],
    }


def _select_candidates_for_target(
    frames: list[FrameRecord],
    target_idx: int,
    *,
    lookahead_s: float,
    allow_sparse_future_fallback: bool,
) -> tuple[list[int], list[int]]:
    """Select causal past + buffered future candidate indices strictly excluding target_idx and cut boundaries."""
    q = frames[target_idx]
    # Keep strictly inside the same continuous tracking segment (do not cross VO resets/cuts).
    seg_lo = target_idx
    while seg_lo > 0 and not frames[seg_lo].reset:
        seg_lo -= 1
    seg_hi = target_idx + 1
    while seg_hi < len(frames) and not frames[seg_hi].reset:
        seg_hi += 1

    past_all = [i for i in range(seg_lo, target_idx) if frames[i].t < q.t - 1e-6]
    # Take up to 5 most recent past frames (ordered closest-in-time first).
    past_ids = list(reversed(past_all[-MAX_PAST_CANDIDATES:]))

    fut_in_budget = [
        i for i in range(target_idx + 1, seg_hi) if (q.t + 1e-6) < frames[i].t <= (q.t + lookahead_s + 1e-6)
    ]
    if not fut_in_budget and allow_sparse_future_fallback:
        # Sparse calibrated scans (e.g. office_87s dt=0.8s, scan_042911 dt=1.3s): use up to 2 next keyframes.
        fut_in_budget = [i for i in range(target_idx + 1, min(seg_hi, target_idx + 1 + 2))]
    fut_ids = fut_in_budget[:MAX_FUTURE_CANDIDATES]
    return past_ids, fut_ids


@torch.no_grad()
def build_visit_examples(
    visit_name: str,
    frames: list[FrameRecord],
    *,
    device: torch.device,
    lookahead_s: float = 0.50,
    allow_sparse_future_fallback: bool = False,
    stride: int = 1,
    include_target_times: tuple[float, ...] = (),
) -> list[dict[str, Any]]:
    """Build hidden-target multi-view selector examples strictly excluding every target from geometry/support."""
    n = len(frames)
    chosen_idxs: list[int] = []
    must_idxs: set[int] = set()
    for t_want in include_target_times:
        best_i = min(range(n), key=lambda i: abs(frames[i].t - t_want))
        must_idxs.add(best_i)

    for i in range(2, n - 1):
        if i in must_idxs or (i % stride == 0):
            if not frames[i].tracking_ok or frames[i].reset:
                continue
            chosen_idxs.append(i)

    # Pre-upload frame arrays to GPU for super fast projection & causal support.
    t_rgb = [torch.from_numpy(f.rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0 for f in frames]
    t_depth = [torch.from_numpy(f.depth).to(device=device, dtype=torch.float32) for f in frames]
    t_dyn = [torch.from_numpy(f.dynamic).to(device=device, dtype=torch.float32) for f in frames]
    t_c2w = [torch.from_numpy(f.c2w_gl).to(device=device, dtype=torch.float32) for f in frames]
    t_k = [torch.from_numpy(f.k).to(device=device, dtype=torch.float32) for f in frames]

    examples: list[dict[str, Any]] = []
    for qi in chosen_idxs:
        past_ids, fut_ids = _select_candidates_for_target(
            frames,
            qi,
            lookahead_s=lookahead_s,
            allow_sparse_future_fallback=allow_sparse_future_fallback,
        )
        if not past_ids or not fut_ids:
            continue
        q = frames[qi]
        h, w = q.rgb.shape[:2]
        low_res = (h // 2, w // 2)
        cand_ids = past_ids + fut_ids
        assert qi not in cand_ids, "LEAKAGE: target frame appeared in candidates!"

        # Strictly causal peer set for corroboration/contradiction (never includes hidden target qi!).
        # Past candidates use only past peers <= t_q - eps; future candidates use causal peers <= max_fut_t (excluding qi!).
        past_peers_pool = past_ids
        all_peers_pool = cand_ids

        projections = []
        for ci in cand_ids:
            is_fut = frames[ci].t > q.t
            peer_pool = all_peers_pool if is_fut else past_peers_pool
            peers = [pj for pj in peer_pool if pj != ci]
            sup, con = compute_causal_support(
                t_depth[ci],
                t_c2w[ci],
                t_k[ci],
                [t_depth[pj] for pj in peers],
                [t_c2w[pj] for pj in peers],
                [t_k[pj] for pj in peers],
            )
            proj = project_candidate_to_target(
                t_rgb[ci],
                t_depth[ci],
                t_c2w[ci],
                t_k[ci],
                t_c2w[qi],
                t_k[qi],
                (h, w),
                dynamic_src=t_dyn[ci],
                support_src=sup,
                contradict_src=con,
                time_delta_s=float(frames[ci].t - q.t),
                pose_quality=float(frames[ci].pose_quality),
            )
            projections.append(proj)

        packed = build_candidate_tensors(projections, max_candidates=MAX_CANDIDATES, low_res=low_res)
        # Nearest-in-time non-target photo copy control (within [0, t_q + lookahead]).
        nearest_ci = min(cand_ids, key=lambda ci: abs(frames[ci].t - q.t))
        nearest_copy_rgb = t_rgb[nearest_ci].cpu().to(torch.float16)

        # Target dynamic mask (for moving-edge ghost evaluation only, NEVER fed as an input feature!).
        dyn_target = t_dyn[qi].cpu().to(torch.float16)

        examples.append(
            {
                "visit": visit_name,
                "target_idx": int(qi),
                "frame_id": int(q.frame_id),
                "t": round(float(q.t), 4),
                "max_fut_dt": round(max(frames[ci].t - q.t for ci in fut_ids), 4),
                "n_past": len(past_ids),
                "n_fut": len(fut_ids),
                "features": packed["features"].cpu().to(torch.float16),
                "cand_rgb": packed["cand_rgb"].cpu().to(torch.float16),
                "cand_valid": packed["cand_valid"].cpu().to(torch.bool),
                "cand_dyn": packed["cand_dyn"].cpu().to(torch.float16),
                "cand_is_future": packed["cand_is_future"].cpu(),
                "past_rgb": packed["past_rgb"].cpu().to(torch.float16),
                "past_covered": packed["past_covered"].cpu().to(torch.bool),
                "fill_rgb": packed["fill_rgb"].cpu().to(torch.float16),
                "fill_covered": packed["fill_covered"].cpu().to(torch.bool),
                "zbuf_rgb": packed["zbuf_rgb"].cpu().to(torch.float16),
                "zbuf_covered": packed["zbuf_covered"].cpu().to(torch.bool),
                "guarded_rgb": packed["guarded_rgb"].cpu().to(torch.float16),
                "guarded_covered": packed["guarded_covered"].cpu().to(torch.bool),
                "nearest_copy_rgb": nearest_copy_rgb,
                "target_rgb": t_rgb[qi].cpu().to(torch.float16),
                "target_dyn": dyn_target,
            }
        )
    return examples


@torch.no_grad()
def build_sim_cross_camera_examples(
    visit_name: str,
    phone_frames: list[FrameRecord],
    target_frames: list[FrameRecord],
    *,
    device: torch.device,
    lookahead_s: float = 0.50,
) -> list[dict[str, Any]]:
    """Build independent cross-camera examples: causal phone stream -> held-out behind/above camera."""
    p_rgb = [
        torch.from_numpy(f.rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0 for f in phone_frames
    ]
    p_depth = [torch.from_numpy(f.depth).to(device=device, dtype=torch.float32) for f in phone_frames]
    p_dyn = [torch.from_numpy(f.dynamic).to(device=device, dtype=torch.float32) for f in phone_frames]
    p_c2w = [torch.from_numpy(f.c2w_gl).to(device=device, dtype=torch.float32) for f in phone_frames]
    p_k = [torch.from_numpy(f.k).to(device=device, dtype=torch.float32) for f in phone_frames]

    examples: list[dict[str, Any]] = []
    for qi, q in enumerate(target_frames):
        # Strictly causal Live phone frames (t <= t_q) + Buffered phone frames (t_q < t <= t_q + 0.5s).
        past_all = [i for i, pf in enumerate(phone_frames) if pf.t <= q.t + 1e-6]
        fut_all = [i for i, pf in enumerate(phone_frames) if (q.t + 1e-6) < pf.t <= (q.t + lookahead_s + 1e-6)]
        past_ids = list(reversed(past_all[-MAX_PAST_CANDIDATES:]))
        fut_ids = fut_all[:MAX_FUTURE_CANDIDATES]
        if not past_ids or not fut_ids:
            continue

        h, w = q.rgb.shape[:2]
        low_res = (h // 2, w // 2)
        t_c2w_q = torch.from_numpy(q.c2w_gl).to(device=device, dtype=torch.float32)
        t_k_q = torch.from_numpy(q.k).to(device=device, dtype=torch.float32)
        t_rgb_q = torch.from_numpy(q.rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0

        cand_ids = past_ids + fut_ids
        projections = []
        for ci in cand_ids:
            is_fut = phone_frames[ci].t > q.t + 1e-6
            peer_pool = cand_ids if is_fut else past_ids
            peers = [pj for pj in peer_pool if pj != ci]
            sup, con = compute_causal_support(
                p_depth[ci],
                p_c2w[ci],
                p_k[ci],
                [p_depth[pj] for pj in peers],
                [p_c2w[pj] for pj in peers],
                [p_k[pj] for pj in peers],
            )
            proj = project_candidate_to_target(
                p_rgb[ci],
                p_depth[ci],
                p_c2w[ci],
                p_k[ci],
                t_c2w_q,
                t_k_q,
                (h, w),
                dynamic_src=p_dyn[ci],
                support_src=sup,
                contradict_src=con,
                time_delta_s=float(phone_frames[ci].t - q.t),
                pose_quality=1.0,
            )
            projections.append(proj)

        packed = build_candidate_tensors(projections, max_candidates=MAX_CANDIDATES, low_res=low_res)
        nearest_ci = min(cand_ids, key=lambda ci: abs(phone_frames[ci].t - q.t))
        near_resized = F.interpolate(p_rgb[nearest_ci][None], size=(h, w), mode="bilinear", align_corners=False)[0]

        examples.append(
            {
                "visit": visit_name,
                "target_idx": int(qi),
                "frame_id": int(q.frame_id),
                "t": round(float(q.t), 4),
                "max_fut_dt": round(max(phone_frames[ci].t - q.t for ci in fut_ids), 4),
                "n_past": len(past_ids),
                "n_fut": len(fut_ids),
                "features": packed["features"].cpu().to(torch.float16),
                "cand_rgb": packed["cand_rgb"].cpu().to(torch.float16),
                "cand_valid": packed["cand_valid"].cpu().to(torch.bool),
                "cand_dyn": packed["cand_dyn"].cpu().to(torch.float16),
                "cand_is_future": packed["cand_is_future"].cpu(),
                "past_rgb": packed["past_rgb"].cpu().to(torch.float16),
                "past_covered": packed["past_covered"].cpu().to(torch.bool),
                "fill_rgb": packed["fill_rgb"].cpu().to(torch.float16),
                "fill_covered": packed["fill_covered"].cpu().to(torch.bool),
                "zbuf_rgb": packed["zbuf_rgb"].cpu().to(torch.float16),
                "zbuf_covered": packed["zbuf_covered"].cpu().to(torch.bool),
                "guarded_rgb": packed["guarded_rgb"].cpu().to(torch.float16),
                "guarded_covered": packed["guarded_covered"].cpu().to(torch.bool),
                "nearest_copy_rgb": near_resized.cpu().to(torch.float16),
                "target_rgb": t_rgb_q.cpu().to(torch.float16),
                "target_dyn": torch.zeros((h, w), dtype=torch.float16),
            }
        )
    return examples


def _sanity_summary(examples: list[dict[str, Any]]) -> dict[str, float]:
    """Quick projection alignment check on every prepared visit (catches flipped axes immediately)."""
    if not examples:
        return {"count": 0, "past_cov_pct": 0.0, "past_mae_255": 999.0, "fill_added_pct": 0.0}
    covs, maes, adds = [], [], []
    for ex in examples:
        pc = ex["past_covered"][0].numpy()
        fc = ex["fill_covered"][0].numpy()
        tgt = ex["target_rgb"].float().numpy()
        prgb = ex["past_rgb"].float().numpy()
        covs.append(float(pc.mean()) * 100.0)
        adds.append(float((fc & (~pc)).mean()) * 100.0)
        if pc.any():
            maes.append(float(np.abs(prgb[:, pc] - tgt[:, pc]).mean()) * 255.0)
    return {
        "count": len(examples),
        "past_cov_pct": round(float(np.mean(covs)), 2),
        "past_mae_255": round(float(np.mean(maes)) if maes else 999.0, 2),
        "fill_added_pct": round(float(np.mean(adds)), 2),
    }


def prepare_all_visits(device: torch.device, *, force: bool = False) -> dict[str, Any]:
    """Prepare and cache all deduplicated train, held-out real, and synthetic cross-camera visits."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = CACHE_DIR / "manifest.json"
    if manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all((CACHE_DIR / f"{name}.pt").is_file() for name in manifest["visits"]):
            print(f"Using cached prepared visits in {CACHE_DIR} ({len(manifest['visits'])} visits).", flush=True)
            return manifest

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    warm_pnp()
    predict_depth = load_fast_depth_model(device, use_adapter=True)
    detect_raw = load_raw_detector(device)
    feature_backend = LearnedFeatureBackend(device=device)

    bundle_dir = ROOT / "test-results" / "claude-bundle" / "2026-11-27-scan-video"
    visits_meta: dict[str, dict[str, Any]] = {}
    seen_shas: dict[str, str] = {}

    def save_visit(
        name: str,
        split: str,
        synthetic: bool,
        pose_source: str,
        sha: str,
        examples: list[dict[str, Any]],
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not synthetic and sha in seen_shas:
            raise RuntimeError(f"Duplicate capture SHA {sha[:12]} between {name} and {seen_shas[sha]}!")
        if not synthetic:
            seen_shas[sha] = name
        stats = _sanity_summary(examples)
        torch.save(examples, CACHE_DIR / f"{name}.pt")
        visits_meta[name] = {
            "split": split,
            "synthetic": synthetic,
            "pose_source": pose_source,
            "source_sha256": sha,
            "sanity": stats,
            **(extra or {}),
        }
        print(
            f"[prepare] {name:20s} split={split:10s} n={stats['count']:3d} "
            f"past_cov={stats['past_cov_pct']:5.1f}% past_mae={stats['past_mae_255']:5.1f} "
            f"fill_add={stats['fill_added_pct']:5.2f}%",
            flush=True,
        )

    # --- 1. REAL TRAINING VISITS (4 completely distinct places/sessions) ---
    office_recs, office_sha = load_stray_zip_visit(
        bundle_dir / "captures-and-pictures.zip",
        "capture-office-87s-da3-base",
        detect_raw=detect_raw,
        long_side=256,
    )
    save_visit(
        "office_87s",
        "train",
        False,
        "calibrated_da3",
        office_sha,
        build_visit_examples(
            "office_87s", office_recs, device=device, lookahead_s=0.50, allow_sparse_future_fallback=True, stride=1
        ),
        {"lookahead_policy": "sparse_next_2_keyframes"},
    )

    truck_recs, truck_sha = load_stray_zip_visit(
        bundle_dir / "captures-and-pictures.zip",
        "capture-truck-da3-base",
        detect_raw=detect_raw,
        long_side=256,
    )
    save_visit(
        "truck_walk",
        "train",
        False,
        "calibrated_da3",
        truck_sha,
        build_visit_examples(
            "truck_walk", truck_recs, device=device, lookahead_s=0.50, allow_sparse_future_fallback=False, stride=1
        ),
        {"lookahead_policy": "strict_500ms"},
    )

    # oct24_trail: 3 continuous 16-second 6 Hz segments across early / middle / late of the 128 s LiDAR walk.
    trail_dir = ROOT / "vault" / "inbox" / "phone" / "imported" / "20261025-024851" / "stray-scan"
    trail_examples: list[dict[str, Any]] = []
    trail_sha = ""
    for start_idx in (150, 1500, 2900):
        seg_idxs = np.arange(start_idx, start_idx + 450, 5, dtype=int)  # 90 frames @ 6 Hz (15 s)
        seg_recs, trail_sha = load_stray_dir_visit(
            trail_dir, detect_raw=detect_raw, indices=seg_idxs, long_side=256, max_depth_m=15.0
        )
        trail_examples.extend(
            build_visit_examples(
                "oct24_trail",
                seg_recs,
                device=device,
                lookahead_s=0.50,
                allow_sparse_future_fallback=False,
                stride=2,
            )
        )
    save_visit(
        "oct24_trail",
        "train",
        False,
        "arkit_lidar",
        trail_sha,
        trail_examples,
        {"lookahead_policy": "strict_500ms", "segments": 3},
    )

    front_recs, front_sha = load_causal_video_visit(
        ROOT / "exports" / "street-view" / "front-camera.mp4",
        predict_depth=predict_depth,
        detect_raw=detect_raw,
        feature_backend=feature_backend,
        sample_hz=6.0,
        start_s=0.0,
        max_duration_s=27.5,
        hfov_deg=78.0,
        long_side=256,
    )
    save_visit(
        "front_street",
        "train",
        False,
        "causal_vo_dav2",
        front_sha,
        build_visit_examples(
            "front_street", front_recs, device=device, lookahead_s=0.50, allow_sparse_future_fallback=False, stride=1
        ),
        {"lookahead_policy": "strict_500ms"},
    )

    # --- 2. REAL COMPLETELY UNSEEN HELD-OUT TEST VISITS (ZERO frames in training!) ---
    nov27_recs, nov27_sha = load_stray_dir_visit(
        ROOT / "vault" / "2026-11-27" / "moments" / "mo_scan_20261128_033438" / "capture",
        detect_raw=detect_raw,
        long_side=256,
    )
    save_visit(
        "nov27_concourse",
        "test_real",
        False,
        "calibrated_da3",
        nov27_sha,
        build_visit_examples(
            "nov27_concourse",
            nov27_recs,
            device=device,
            lookahead_s=0.50,
            allow_sparse_future_fallback=False,
            stride=1,
            include_target_times=(8.8, 10.1, 14.9),
        ),
        {"lookahead_policy": "strict_500ms", "review_times_s": [8.8, 10.1, 14.9]},
    )

    # NOTE: scan_042911 (mo_scan_20261127_042911 in test-vault.zip) was caught by visual frame
    # inspection as a 19-second sub-clip of the exact same TUM office room as office_87s
    # (fr3/long_office_household) despite a different SHA-256 hash; excluded to enforce strict
    # place-level separation between train and held-out test visits!

    # Unseen mixed indoor lobby -> revolving door -> city street vlog (two 18 s segments @ 6 Hz).
    vlog_path = ROOT / "vault" / "inbox" / "vlog_2026-11-12.mp4"
    vlog_examples: list[dict[str, Any]] = []
    vlog_sha = ""
    for seg_start in (2.0, 26.0):
        seg_recs, vlog_sha = load_causal_video_visit(
            vlog_path,
            predict_depth=predict_depth,
            detect_raw=detect_raw,
            feature_backend=feature_backend,
            sample_hz=6.0,
            start_s=seg_start,
            max_duration_s=18.0,
            hfov_deg=70.0,
            long_side=256,
        )
        vlog_examples.extend(
            build_visit_examples(
                "vlog_mixed",
                seg_recs,
                device=device,
                lookahead_s=0.50,
                allow_sparse_future_fallback=False,
                stride=2,
            )
        )
    save_visit(
        "vlog_mixed",
        "test_real",
        False,
        "causal_vo_dav2",
        vlog_sha,
        vlog_examples,
        {"lookahead_policy": "strict_500ms", "segments_start_s": [2.0, 26.0]},
    )

    # --- 3. EXPLICITLY SYNTHETIC INDEPENDENT MULTI-CAMERA BENCHMARK (SCORED SEPARATELY) ---
    sim = load_sim_town_data(predict_depth=predict_depth, detect_raw=detect_raw, long_side=288)
    for depth_tag, phone_recs in [("dav2", sim["phone_dav2"]), ("gt", sim["phone_gt"])]:
        for cam_name in ("behind", "above"):
            vname = f"sim_town_{cam_name}_{depth_tag}"
            exs = build_sim_cross_camera_examples(vname, phone_recs, sim[cam_name], device=device, lookahead_s=0.50)
            save_visit(
                vname,
                "test_synthetic",
                True,
                f"sim_truth_pose_{depth_tag}_depth",
                sim["sha256"],
                exs,
                {"camera": cam_name, "depth_source": depth_tag, "causal_dav2_scale": sim["causal_dav2_scale"]},
            )

    adapter = resolve_depth_adapter()
    manifest = {
        "version": "cycle-d-v2",
        "depth_adapter": adapter.name if adapter else None,
        "depth_adapter_sha256": sha256_file(adapter) if adapter else None,
        "detector": getattr(detect_raw, "detector_name", "maskrcnn"),
        "deduplicated_same_place": {
            "scan_042911": "Excluded: visual inspection confirmed same physical room as office_87s (TUM fr3/long_office_household).",
            "mo_scan_20261127_043809": "Excluded: identical SHA-256 to truck_walk.",
            "road-camera-input.mp4": "Excluded: identical SHA-256 to front_street.",
            "sample-walk.mp4": "Excluded: identical to sim_town phone walk.",
        },
        "visits": visits_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_visit_examples(visit_name: str) -> list[dict[str, Any]]:
    """Load cached visit examples and idempotently upgrade legacy signed dt channel 9 to non-negative |dt|/1.5."""
    exs: list[dict[str, Any]] = torch.load(CACHE_DIR / f"{visit_name}.pt", weights_only=False)
    for ex in exs:
        feat = ex["features"]
        if float(feat[:, 9].min().item()) < -1e-4:
            upgraded = feat.clone()
            upgraded[:, 9] = (upgraded[:, 9].float().abs() * (2.0 / 1.5)).clamp(0.0, 2.0).to(upgraded.dtype)
            ex["features"] = upgraded
    return exs


def _collate_examples(batch: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "features": torch.stack([b["features"] for b in batch]).to(device=device, dtype=torch.float32),
        "cand_rgb": torch.stack([b["cand_rgb"] for b in batch]).to(device=device, dtype=torch.float32),
        "cand_valid": torch.stack([b["cand_valid"] for b in batch]).to(device=device, dtype=torch.float32),
        "past_rgb": torch.stack([b["past_rgb"] for b in batch]).to(device=device, dtype=torch.float32),
        "past_covered": torch.stack([b["past_covered"] for b in batch]).to(device=device, dtype=torch.float32),
        "target_rgb": torch.stack([b["target_rgb"] for b in batch]).to(device=device, dtype=torch.float32),
    }


def train_selector(
    manifest: dict[str, Any],
    device: torch.device,
    *,
    train_visits_override: list[str] | None = None,
    ckpt_out: Path | None = None,
    epochs: int = 24,
    batch_size: int = 4,
    lr: float = 1.5e-3,
    hidden: int = 32,
    seed: int = 42,
    max_per_visit: int = 90,
    quiet: bool = False,
) -> tuple[SourceSelectorNet, dict[str, Any]]:
    """Train SourceSelectorNet strictly on specified real training visits with balanced per-visit sampling."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_visits = (
        list(train_visits_override)
        if train_visits_override is not None
        else [name for name, m in manifest["visits"].items() if m["split"] == "train" and not m["synthetic"]]
    )
    assert len(train_visits) >= 3, f"Expected >= 3 real training visits, got {train_visits}"

    # Group examples by visit and spatial shape (H, W) so mini-batches have zero aspect distortion
    # and every place contributes balanced gradient mass each epoch.
    visit_train_items: dict[str, list[dict[str, Any]]] = {}
    val_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    visit_counts: dict[str, int] = {}

    for vname in train_visits:
        exs = _load_visit_examples(vname)
        visit_counts[vname] = len(exs)
        split_at = max(1, int(round(len(exs) * 0.85)))
        visit_train_items[vname] = exs[:split_at]
        for ex in exs[split_at:]:
            shape = tuple(ex["target_rgb"].shape[-2:])
            val_buckets.setdefault(shape, []).append(ex)

    model = SourceSelectorNet(in_channels=SELECTOR_IN_CHANNELS, hidden=hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    use_bf16 = device.type == "cuda"
    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        shape_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for items in visit_train_items.values():
            cap = min(len(items), max_per_visit)
            chosen = rng.choice(len(items), size=cap, replace=False) if cap < len(items) else np.arange(len(items))
            for idx in chosen:
                ex = items[int(idx)]
                shape_buckets.setdefault(tuple(ex["target_rgb"].shape[-2:]), []).append(ex)

        batches: list[list[dict[str, Any]]] = []
        for items in shape_buckets.values():
            perm = rng.permutation(len(items))
            for i in range(0, len(items), batch_size):
                chunk = [items[j] for j in perm[i : i + batch_size]]
                if chunk:
                    batches.append(chunk)
        batch_order = rng.permutation(len(batches))
        ep_loss = 0.0
        ep_steps = 0

        for bi in batch_order:
            b = _collate_examples(batches[int(bi)], device)
            feat, c_rgb, c_val = augment_selector_batch(b["features"], b["cand_rgb"], b["cand_valid"])
            v_low = feat[:, :, 0:1]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lk, lu, lr_l, rk = model(feat, v_low)
                out = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, b["past_rgb"], b["past_covered"])
                loss, _ = compute_selector_loss(out, b["target_rgb"], c_rgb, c_val, b["past_covered"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_steps += 1
        sched.step()

        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.inference_mode():
            for items in val_buckets.values():
                for i in range(0, len(items), batch_size):
                    b = _collate_examples(items[i : i + batch_size], device)
                    v_low = b["features"][:, :, 0:1]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        lk, lu, lr_l, rk = model(b["features"], v_low)
                        out = model.apply_full_res(
                            lk, lu, lr_l, rk, b["cand_rgb"], b["cand_valid"], b["past_rgb"], b["past_covered"]
                        )
                        loss, _ = compute_selector_loss(
                            out, b["target_rgb"], b["cand_rgb"], b["cand_valid"], b["past_covered"]
                        )
                    val_loss += float(loss.item())
                    val_steps += 1

        tr_mean = ep_loss / max(ep_steps, 1)
        va_mean = val_loss / max(val_steps, 1)
        history.append({"epoch": ep, "train_loss": round(tr_mean, 4), "inner_val_loss": round(va_mean, 4)})
        if va_mean < best_val:
            best_val = va_mean
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not quiet and (ep == 1 or ep % 4 == 0 or ep == epochs):
            print(f"[train] ep {ep:02d}/{epochs} train={tr_mean:.4f} inner_val={va_mean:.4f}", flush=True)

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    saved_path = ckpt_out
    ckpt_sha = None
    if saved_path is not None:
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "in_channels": SELECTOR_IN_CHANNELS,
                "hidden": hidden,
                "train_visits": train_visits,
                "visit_counts": visit_counts,
                "epochs": epochs,
                "seed": seed,
                "best_inner_val_loss": round(best_val, 4),
            },
            saved_path,
        )
        ckpt_sha = sha256_file(saved_path)

    train_s = round(time.perf_counter() - t0, 2)
    return model, {
        "checkpoint": str(saved_path.relative_to(ROOT)).replace("\\", "/") if saved_path else None,
        "checkpoint_sha256": ckpt_sha,
        "params": n_params,
        "hidden": hidden,
        "epochs": epochs,
        "train_visits": train_visits,
        "visit_counts": visit_counts,
        "max_per_visit_per_epoch": max_per_visit,
        "best_inner_val_loss": round(best_val, 4),
        "train_seconds": train_s,
        "history_tail": history[-5:],
    }


def _dilate_bool_np(mask: np.ndarray, radius: int = 5) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    out = F.max_pool2d(t, kernel_size=2 * radius + 1, stride=1, padding=radius)[0, 0]
    return out.numpy() > 0.5


def _render_panel_image(
    ex: dict[str, Any],
    sel_at_fill_rgb: np.ndarray,
    sel_native_rgb: np.ndarray,
    sel_native_mask: np.ndarray,
    sel_reliability: np.ndarray,
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    """Save a crisp 2x3 visual inspection panel for manual human & agent review."""
    tgt = (np.clip(ex["target_rgb"].float().numpy().transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    past_m = ex["past_covered"][0].numpy()
    fill_m = ex["fill_covered"][0].numpy()
    past = (np.clip(ex["past_rgb"].float().numpy().transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    fill = (np.clip(ex["fill_rgb"].float().numpy().transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    sel_f = (np.clip(sel_at_fill_rgb.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    sel_n = (np.clip(sel_native_rgb.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)

    # Tint unknown pixels deep magenta-slate so missing / abstained regions are unmistakably visible!
    unknown_col = np.array([42, 20, 56], dtype=np.uint8)
    past_vis = np.where(past_m[..., None], past, unknown_col)
    fill_vis = np.where(fill_m[..., None], fill, unknown_col)
    sel_f_vis = np.where(fill_m[..., None], sel_f, unknown_col)
    sel_n_vis = np.where(sel_native_mask[..., None], sel_n, unknown_col)

    # Error-diff panel strictly on newly filled holes at matched 100% fill coverage:
    # green = selector lower MAE than fill-only, red = selector higher MAE, cyan tint = abstained in native.
    hole = fill_m & (~past_m)
    abstained_hole = hole & (~sel_native_mask)
    err_fill = np.abs(fill.astype(np.float32) - tgt.astype(np.float32)).mean(axis=-1)
    err_sel = np.abs(sel_f.astype(np.float32) - tgt.astype(np.float32)).mean(axis=-1)
    diff = np.zeros_like(tgt)
    gray = (0.3 * tgt[..., 0] + 0.59 * tgt[..., 1] + 0.11 * tgt[..., 2]).astype(np.float32) * 0.35
    diff[..., 0] = gray
    diff[..., 1] = gray
    diff[..., 2] = gray
    imp = (err_fill - err_sel) * 5.0
    diff[hole, 1] = np.clip(gray[hole] + np.maximum(imp[hole], 0.0), 0, 255)
    diff[hole, 0] = np.clip(gray[hole] + np.maximum(-imp[hole], 0.0), 0, 255)
    diff[abstained_hole, 2] = np.clip(gray[abstained_hole] + 150.0, 0, 255)
    _ = sel_reliability

    h, w = tgt.shape[:2]
    scale = 2 if max(h, w) <= 288 else 1
    tw, th = w * scale, h * scale

    def up(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr).resize((tw, th), Image.Resampling.NEAREST)

    tiles = [
        ("1. Hidden Target (GT)", up(tgt)),
        ("2. Past Only (unknown=purple)", up(past_vis)),
        ("3. Deterministic Fill-Only", up(fill_vis)),
        ("4. Selector Fill (same cov as Fill-Only)", up(sel_f_vis)),
        ("5. Selector Native (abstain=purple)", up(sel_n_vis)),
        ("6. Hole Diff (green=sel better, red=worse, blue=abstained)", up(diff)),
    ]

    pad = 8
    header_h = 44
    label_h = 20
    canvas_w = pad * 4 + tw * 3
    canvas_h = header_h + pad * 3 + (th + label_h) * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(240, 244, 250))
    draw.text((pad, 24), subtitle, fill=(175, 190, 210))

    for idx, (lbl, img) in enumerate(tiles):
        row = idx // 3
        col = idx % 3
        x0 = pad + col * (tw + pad)
        y0 = header_h + pad + row * (th + label_h + pad)
        draw.text((x0 + 2, y0 + 2), lbl, fill=(220, 230, 245))
        canvas.paste(img, (x0, y0 + label_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


@torch.no_grad()
def evaluate_visit(
    visit_name: str,
    model: SourceSelectorNet,
    device: torch.device,
    *,
    review_times_s: list[float] | None = None,
    save_shots: bool = True,
) -> dict[str, Any]:
    """Evaluate all controls and SourceSelectorNet on one visit with exact matched-coverage checks."""
    exs = _load_visit_examples(visit_name)
    model.eval()
    use_bf16 = device.type == "cuda"

    # Accumulators across pixels of the entire visit.
    tot_hole_fill_pix = 0
    sum_err_fill_at_fill = 0.0
    sum_err_zbuf_at_fill = 0.0
    sum_err_copy_at_fill = 0.0
    sum_err_sel_at_fill = 0.0
    sum_err_sel_hard_at_fill = 0.0
    sum_err_oracle_at_fill = 0.0
    tot_multi_fut_hole_pix = 0
    sum_err_fill_multi = 0.0
    sum_err_sel_multi = 0.0

    # Matched coverage at deterministic guarded-fill pixel budget.
    tot_guarded_pix = 0
    sum_err_guarded = 0.0
    sum_err_fill_on_guarded = 0.0
    sum_err_copy_on_guarded = 0.0
    sum_err_sel_at_guarded_cov = 0.0
    sum_err_sel_unk_at_guarded_cov = 0.0

    # Native abstain operating point (unknown_prob < 0.5) & matched deterministic heuristic ranking.
    tot_native_pix = 0
    sum_err_sel_native = 0.0
    sum_err_fill_on_native = 0.0
    sum_err_copy_on_native = 0.0
    sum_err_det_ranked_at_native = 0.0

    # Full-frame metrics (past + fill) on all covered & all pixels.
    tot_all_pix = 0
    tot_past_pix = 0
    sum_err_past_common = 0.0
    sum_err_sel_full_common = 0.0
    sum_err_fill_full_cov = 0.0
    sum_err_sel_gap_full_cov = 0.0
    tot_fill_full_cov = 0
    tot_any_valid_pix = 0
    sum_err_sel_full_any = 0.0
    sum_err_fill_any = 0.0
    sum_err_copy_any = 0.0

    # Moving-edge ghost metrics (dilated dynamic object mask on newly filled holes & full frame).
    tot_dyn_hole_pix = 0
    sum_err_fill_dyn_hole = 0.0
    sum_err_copy_dyn_hole = 0.0
    sum_err_sel_dyn_hole = 0.0
    tot_dyn_guarded_pix = 0
    sum_err_guarded_dyn = 0.0
    sum_err_sel_guarded_dyn = 0.0

    # Confidence calibration buffers (subsampled cleanly if huge, exact across frames).
    cal_rel_sel: list[np.ndarray] = []
    cal_cor_sel: list[np.ndarray] = []
    cal_rel_heur: list[np.ndarray] = []
    cal_cor_fill: list[np.ndarray] = []

    preserved_bit_exact = True
    per_frame: list[dict[str, Any]] = []
    cached_renders: dict[int, tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for ex in exs:
        feat = ex["features"][None].to(device=device, dtype=torch.float32)
        c_rgb = ex["cand_rgb"][None].to(device=device, dtype=torch.float32)
        c_val = ex["cand_valid"][None].to(device=device, dtype=torch.float32)
        p_rgb = ex["past_rgb"][None].to(device=device, dtype=torch.float32)
        p_cov = ex["past_covered"][None].to(device=device, dtype=torch.float32)
        v_low = feat[:, :, 0:1]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lk, lu, lr_l, rk = model(feat, v_low)
        lk, lu, lr_l, rk = lk.float(), lu.float(), lr_l.float(), rk.float()
        out_soft = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, p_rgb, p_cov, hard_select=False)
        out_hard = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, p_rgb, p_cov, hard_select=True)

        # Bit-exact past preservation check on gap-fill output!
        pm_t = p_cov[0, 0] > 0.5
        if pm_t.any() and not torch.equal(out_soft["gap_fill_rgb"][0][:, pm_t], p_rgb[0][:, pm_t]):
            preserved_bit_exact = False

        tgt = ex["target_rgb"].float().numpy()  # (3, H, W)
        past_rgb = ex["past_rgb"].float().numpy()
        past_m = ex["past_covered"][0].numpy()
        fill_rgb = ex["fill_rgb"].float().numpy()
        fill_m = ex["fill_covered"][0].numpy()
        zbuf_rgb = ex["zbuf_rgb"].float().numpy()
        guarded_rgb = ex["guarded_rgb"].float().numpy()
        guarded_m = ex["guarded_covered"][0].numpy()
        copy_rgb = ex["nearest_copy_rgb"].float().numpy()

        sel_rgb = out_soft["selected_rgb"][0].cpu().numpy()
        sel_hard_rgb = out_hard["selected_rgb"][0].cpu().numpy()
        sel_unk = out_soft["unknown_prob"][0, 0].cpu().numpy()
        sel_rel = out_soft["reliability"][0, 0].cpu().numpy()
        sel_risk = out_soft["risk_pred"][0, 0].cpu().numpy()
        sel_gap_native_rgb = out_soft["gap_fill_rgb"][0].cpu().numpy()
        sel_gap_native_m = out_soft["gap_fill_covered"][0, 0].cpu().numpy() > 0.5
        any_valid_m = out_soft["any_valid"][0, 0].cpu().numpy() > 0.5

        # Combined risk score for matched-coverage ranking (learned expected error + unknown prob).
        rank_risk = 0.5 * sel_risk + 0.5 * sel_unk

        # Per-pixel MAE maps in [0..255] scale.
        e_past = np.abs(past_rgb - tgt).mean(axis=0) * 255.0
        e_fill = np.abs(fill_rgb - tgt).mean(axis=0) * 255.0
        e_zbuf = np.abs(zbuf_rgb - tgt).mean(axis=0) * 255.0
        e_guarded = np.abs(guarded_rgb - tgt).mean(axis=0) * 255.0
        e_copy = np.abs(copy_rgb - tgt).mean(axis=0) * 255.0
        e_sel = np.abs(sel_rgb - tgt).mean(axis=0) * 255.0
        e_sel_hard = np.abs(sel_hard_rgb - tgt).mean(axis=0) * 255.0

        # Oracle minimum error across valid candidates.
        c_rgb_np = ex["cand_rgb"].float().numpy()
        c_val_np = ex["cand_valid"][:, 0].numpy()
        err_all_k = np.abs(c_rgb_np - tgt[None]).mean(axis=1) * 255.0
        err_all_k = np.where(c_val_np, err_all_k, 1e6)
        e_oracle = err_all_k.min(axis=0)

        # Number of valid future candidates per pixel.
        is_fut_k = ex["cand_is_future"].numpy() > 0.5
        n_fut_valid = (c_val_np & is_fut_k[:, None, None]).sum(axis=0)

        hole_fill = fill_m & (~past_m)
        hole_guarded = guarded_m & (~past_m)
        hole_native = sel_gap_native_m & (~past_m) & hole_fill
        hole_multi = hole_fill & (n_fut_valid >= 2)

        n_hf = int(hole_fill.sum())
        n_hg = int(hole_guarded.sum())
        n_hn = int(hole_native.sum())
        n_hm = int(hole_multi.sum())
        tot_all_pix += int(tgt.shape[1] * tgt.shape[2])

        if n_hf > 0:
            tot_hole_fill_pix += n_hf
            sum_err_fill_at_fill += float(e_fill[hole_fill].sum())
            sum_err_zbuf_at_fill += float(e_zbuf[hole_fill].sum())
            sum_err_copy_at_fill += float(e_copy[hole_fill].sum())
            sum_err_sel_at_fill += float(e_sel[hole_fill].sum())
            sum_err_sel_hard_at_fill += float(e_sel_hard[hole_fill].sum())
            sum_err_oracle_at_fill += float(e_oracle[hole_fill].sum())

        if n_hm > 0:
            tot_multi_fut_hole_pix += n_hm
            sum_err_fill_multi += float(e_fill[hole_multi].sum())
            sum_err_sel_multi += float(e_sel[hole_multi].sum())

        # Exact matched coverage at guarded-fill budget (n_hg pixels).
        _, sel_g_mask = match_coverage_abstain_bias(rank_risk, hole_fill, n_hg)
        _, sel_g_unk_mask = match_coverage_abstain_bias(sel_unk, hole_fill, n_hg)
        if n_hg > 0:
            tot_guarded_pix += n_hg
            sum_err_guarded += float(e_guarded[hole_guarded].sum())
            sum_err_fill_on_guarded += float(e_fill[hole_guarded].sum())
            sum_err_copy_on_guarded += float(e_copy[hole_guarded].sum())
            sum_err_sel_at_guarded_cov += float(e_sel[sel_g_mask].sum())
            sum_err_sel_unk_at_guarded_cov += float(e_sel[sel_g_unk_mask].sum())

        # Heuristic deterministic confidence from low-res features upsampled to full-res for calibration & ranking comparison.
        # Channels: 13=stretch, 14=edge, 15=support, 16=contradict, 17=dynamic on future candidates.
        f_full = F.interpolate(
            ex["features"].float(), size=tgt.shape[1:], mode="bilinear", align_corners=False
        ).numpy()  # (K, C, H, W)
        fut_mask_k = c_val_np & is_fut_k[:, None, None]
        # Deterministic heuristic score of best valid future candidate at each pixel.
        heur_k = np.clip(
            0.55 * f_full[:, 15]
            + 0.25 * (1.0 - f_full[:, 14])
            + 0.20 * (1.0 - f_full[:, 17])
            - 0.45 * f_full[:, 16]
            - 0.20 * np.clip(f_full[:, 13], 0.0, 2.0),
            0.0,
            1.0,
        )
        heur_k = np.where(fut_mask_k, heur_k, -1.0)
        heur_conf = np.clip(heur_k.max(axis=0), 0.0, 1.0)

        if n_hn > 0:
            tot_native_pix += n_hn
            sum_err_sel_native += float(e_sel[hole_native].sum())
            sum_err_fill_on_native += float(e_fill[hole_native].sum())
            sum_err_copy_on_native += float(e_copy[hole_native].sum())
            _, det_nat_mask = match_coverage_abstain_bias(1.0 - heur_conf, hole_fill, n_hn)
            sum_err_det_ranked_at_native += float(e_fill[det_nat_mask].sum())

        # Common past support & full-frame metrics.
        n_p = int(past_m.sum())
        if n_p > 0:
            tot_past_pix += n_p
            sum_err_past_common += float(e_past[past_m].sum())
            sum_err_sel_full_common += float(e_sel[past_m].sum())
        n_fc = int(fill_m.sum())
        if n_fc > 0:
            tot_fill_full_cov += n_fc
            sum_err_fill_full_cov += float(e_fill[fill_m].sum())
            sel_gap_at_fill = np.where(past_m[None], past_rgb, sel_rgb)
            e_sgf = np.abs(sel_gap_at_fill - tgt).mean(axis=0) * 255.0
            sum_err_sel_gap_full_cov += float(e_sgf[fill_m].sum())
        n_av = int(any_valid_m.sum())
        if n_av > 0:
            tot_any_valid_pix += n_av
            sum_err_sel_full_any += float(e_sel[any_valid_m].sum())
            sum_err_fill_any += float(e_fill[any_valid_m].sum())
            sum_err_copy_any += float(e_copy[any_valid_m].sum())

        # Moving-edge ghost regions (dilated dynamic masks from target OR any candidate).
        dyn_any = (ex["target_dyn"].float().numpy() > 0.5) | (
            (ex["cand_dyn"][:, 0].float().numpy() > 0.35) & c_val_np
        ).any(axis=0)
        if dyn_any.any():
            dyn_edge = _dilate_bool_np(dyn_any, radius=5)
            dh = hole_fill & dyn_edge
            if dh.any():
                tot_dyn_hole_pix += int(dh.sum())
                sum_err_fill_dyn_hole += float(e_fill[dh].sum())
                sum_err_copy_dyn_hole += float(e_copy[dh].sum())
                sum_err_sel_dyn_hole += float(e_sel[dh].sum())
            dg = hole_guarded & dyn_edge
            dsg = sel_g_mask & dyn_edge
            if dg.any() and dsg.any():
                tot_dyn_guarded_pix += int(dg.sum())
                sum_err_guarded_dyn += float(e_guarded[dg].sum())
                # Compare mean error on dynamic pixels kept by guarded vs selector at matched total coverage.
                sum_err_sel_guarded_dyn += float(e_sel[dsg].mean()) * int(dg.sum())

        # Calibration samples on newly filled holes (and full valid pixels).
        if n_hf > 0:
            cal_rel_sel.append(sel_rel[hole_fill])
            cal_cor_sel.append((e_sel[hole_fill] <= RELIABLE_MAE_255).astype(np.float32))
            cal_rel_heur.append(heur_conf[hole_fill])
            cal_cor_fill.append((e_fill[hole_fill] <= RELIABLE_MAE_255).astype(np.float32))

        frame_fill_mae = float(e_fill[hole_fill].mean()) if n_hf > 0 else 0.0
        frame_sel_mae = float(e_sel[hole_fill].mean()) if n_hf > 0 else 0.0
        frame_copy_mae = float(e_copy[hole_fill].mean()) if n_hf > 0 else 0.0
        frame_g_mae = float(e_guarded[hole_guarded].mean()) if n_hg > 0 else 0.0
        frame_sel_g_mae = float(e_sel[sel_g_mask].mean()) if n_hg > 0 else 0.0

        per_frame.append(
            {
                "target_idx": ex["target_idx"],
                "frame_id": ex["frame_id"],
                "t": ex["t"],
                "hole_pixels": n_hf,
                "guarded_pixels": n_hg,
                "native_pixels": n_hn,
                "multi_fut_hole_pixels": n_hm,
                "fill_mae_255": round(frame_fill_mae, 2),
                "copy_mae_255": round(frame_copy_mae, 2),
                "selector_at_fill_mae_255": round(frame_sel_mae, 2),
                "guarded_mae_255": round(frame_g_mae, 2),
                "selector_at_guarded_mae_255": round(frame_sel_g_mae, 2),
                "selector_gain_vs_fill_255": round(frame_fill_mae - frame_sel_mae, 2),
            }
        )

        # Keep renders for shot saving (review timestamps, best, worst failure).
        sel_gap_at_fill_rgb = np.where(past_m[None], past_rgb, sel_rgb)
        cached_renders[ex["target_idx"]] = (
            ex,
            sel_gap_at_fill_rgb,
            sel_gap_native_rgb,
            sel_gap_native_m,
            sel_rel,
        )

    def _safe_div(num: float, den: int) -> float:
        return round(num / max(den, 1), 3) if den > 0 else 0.0

    fill_mae = _safe_div(sum_err_fill_at_fill, tot_hole_fill_pix)
    zbuf_mae = _safe_div(sum_err_zbuf_at_fill, tot_hole_fill_pix)
    copy_mae = _safe_div(sum_err_copy_at_fill, tot_hole_fill_pix)
    sel_at_fill_mae = _safe_div(sum_err_sel_at_fill, tot_hole_fill_pix)
    sel_hard_at_fill_mae = _safe_div(sum_err_sel_hard_at_fill, tot_hole_fill_pix)
    oracle_mae = _safe_div(sum_err_oracle_at_fill, tot_hole_fill_pix)

    stronger_fill_ctrl = min(fill_mae, copy_mae) if (fill_mae > 0 and copy_mae > 0) else max(fill_mae, copy_mae)
    pct_vs_stronger_at_fill = (
        round((stronger_fill_ctrl - sel_at_fill_mae) / max(stronger_fill_ctrl, 1e-6) * 100.0, 2)
        if tot_hole_fill_pix > 0
        else 0.0
    )

    guarded_mae = _safe_div(sum_err_guarded, tot_guarded_pix)
    copy_on_g_mae = _safe_div(sum_err_copy_on_guarded, tot_guarded_pix)
    sel_at_g_mae = _safe_div(sum_err_sel_at_guarded_cov, tot_guarded_pix)
    sel_unk_at_g_mae = _safe_div(sum_err_sel_unk_at_guarded_cov, tot_guarded_pix)
    stronger_g_ctrl = (
        min(guarded_mae, copy_on_g_mae) if (guarded_mae > 0 and copy_on_g_mae > 0) else max(guarded_mae, copy_on_g_mae)
    )
    pct_vs_stronger_at_guarded = (
        round((stronger_g_ctrl - sel_at_g_mae) / max(stronger_g_ctrl, 1e-6) * 100.0, 2) if tot_guarded_pix > 0 else 0.0
    )

    sel_native_mae = _safe_div(sum_err_sel_native, tot_native_pix)
    fill_on_nat_mae = _safe_div(sum_err_fill_on_native, tot_native_pix)
    det_ranked_nat_mae = _safe_div(sum_err_det_ranked_at_native, tot_native_pix)
    copy_on_nat_mae = _safe_div(sum_err_copy_on_native, tot_native_pix)
    stronger_nat_ctrl = (
        min(det_ranked_nat_mae, copy_on_nat_mae)
        if (det_ranked_nat_mae > 0 and copy_on_nat_mae > 0)
        else max(det_ranked_nat_mae, copy_on_nat_mae)
    )
    pct_vs_stronger_at_native = (
        round((stronger_nat_ctrl - sel_native_mae) / max(stronger_nat_ctrl, 1e-6) * 100.0, 2)
        if tot_native_pix > 0
        else 0.0
    )

    cal_sel = (
        compute_calibration_metrics(np.concatenate(cal_rel_sel), np.concatenate(cal_cor_sel))
        if cal_rel_sel
        else {"ece": 0.0, "brier": 0.0}
    )
    cal_heur = (
        compute_calibration_metrics(np.concatenate(cal_rel_heur), np.concatenate(cal_cor_fill))
        if cal_rel_heur
        else {"ece": 0.0, "brier": 0.0}
    )

    # Identify worst failures (by selector MAE on frames with substantial holes >= 200 px).
    subst = [f for f in per_frame if f["hole_pixels"] >= 200] or per_frame
    worst_abs = max(subst, key=lambda f: f["selector_at_fill_mae_255"]) if subst else None
    worst_rel = min(subst, key=lambda f: f["selector_gain_vs_fill_255"]) if subst else None
    best_rel = max(subst, key=lambda f: f["selector_gain_vs_fill_255"]) if subst else None

    saved_shots: list[str] = []
    if save_shots and subst:
        to_save: list[tuple[str, dict[str, Any]]] = []
        if review_times_s:
            for rt in review_times_s:
                match_f = min(per_frame, key=lambda f: abs(f["t"] - rt))
                to_save.append((f"t{rt:.1f}s", match_f))
        if best_rel is not None:
            to_save.append(("best", best_rel))
        if worst_abs is not None:
            to_save.append(("worst_mae", worst_abs))
        if worst_rel is not None and (worst_abs is None or worst_rel["target_idx"] != worst_abs["target_idx"]):
            to_save.append(("worst_reg", worst_rel))

        seen_save: set[tuple[str, int]] = set()
        for tag, finfo in to_save:
            key = (tag, finfo["target_idx"])
            if key in seen_save:
                continue
            seen_save.add(key)
            ex, sf_rgb, sn_rgb, sn_m, srel = cached_renders[finfo["target_idx"]]
            fname = f"{visit_name}_{tag}_f{finfo['frame_id']}.png"
            out_p = SHOTS_DIR / fname
            _render_panel_image(
                ex,
                sf_rgb,
                sn_rgb,
                sn_m,
                srel,
                title=f"{visit_name} [{tag}] frame={finfo['frame_id']} t={finfo['t']:.2f}s (holes={finfo['hole_pixels']} px)",
                subtitle=(
                    f"Hole MAE: fill={finfo['fill_mae_255']:.1f} | copy={finfo['copy_mae_255']:.1f} | "
                    f"sel@fill={finfo['selector_at_fill_mae_255']:.1f} | "
                    f"guarded={finfo['guarded_mae_255']:.1f} | sel@guarded={finfo['selector_at_guarded_mae_255']:.1f}"
                ),
                out_path=out_p,
            )
            saved_shots.append(str(out_p.relative_to(ROOT)).replace("\\", "/"))

    return {
        "visit": visit_name,
        "frames_evaluated": len(exs),
        "preserved_past_bit_exact": preserved_bit_exact,
        "coverage": {
            "past_pct": round(tot_past_pix / max(tot_all_pix, 1) * 100.0, 2),
            "fill_added_pct": round(tot_hole_fill_pix / max(tot_all_pix, 1) * 100.0, 2),
            "guarded_added_pct": round(tot_guarded_pix / max(tot_all_pix, 1) * 100.0, 2),
            "selector_native_added_pct": round(tot_native_pix / max(tot_all_pix, 1) * 100.0, 2),
            "multi_fut_share_of_holes_pct": round(tot_multi_fut_hole_pix / max(tot_hole_fill_pix, 1) * 100.0, 2),
        },
        "newly_filled_at_fill_coverage": {
            "pixels": tot_hole_fill_pix,
            "fill_only_mae_255": fill_mae,
            "zbuf_fill_mae_255": zbuf_mae,
            "nearest_copy_mae_255": copy_mae,
            "selector_soft_mae_255": sel_at_fill_mae,
            "selector_hard_mae_255": sel_hard_at_fill_mae,
            "oracle_min_mae_255": oracle_mae,
            "stronger_control_mae_255": stronger_fill_ctrl,
            "selector_reduction_vs_stronger_pct": pct_vs_stronger_at_fill,
        },
        "newly_filled_multi_candidate_subset": {
            "pixels": tot_multi_fut_hole_pix,
            "fill_only_mae_255": _safe_div(sum_err_fill_multi, tot_multi_fut_hole_pix),
            "selector_soft_mae_255": _safe_div(sum_err_sel_multi, tot_multi_fut_hole_pix),
            "selector_reduction_pct": round(
                (
                    _safe_div(sum_err_fill_multi, tot_multi_fut_hole_pix)
                    - _safe_div(sum_err_sel_multi, tot_multi_fut_hole_pix)
                )
                / max(_safe_div(sum_err_fill_multi, tot_multi_fut_hole_pix), 1e-6)
                * 100.0,
                2,
            )
            if tot_multi_fut_hole_pix > 0
            else 0.0,
        },
        "newly_filled_at_guarded_coverage": {
            "pixels": tot_guarded_pix,
            "guarded_fill_mae_255": guarded_mae,
            "fill_only_on_guarded_mask_mae_255": _safe_div(sum_err_fill_on_guarded, tot_guarded_pix),
            "nearest_copy_on_guarded_mask_mae_255": copy_on_g_mae,
            "selector_risk_ranked_mae_255": sel_at_g_mae,
            "selector_unk_ranked_mae_255": sel_unk_at_g_mae,
            "stronger_control_mae_255": stronger_g_ctrl,
            "selector_reduction_vs_stronger_pct": pct_vs_stronger_at_guarded,
        },
        "newly_filled_at_selector_native_coverage": {
            "pixels": tot_native_pix,
            "selector_native_mae_255": sel_native_mae,
            "fill_only_on_same_mask_mae_255": fill_on_nat_mae,
            "det_heuristic_ranked_same_count_mae_255": det_ranked_nat_mae,
            "nearest_copy_on_same_mask_mae_255": copy_on_nat_mae,
            "stronger_control_mae_255": stronger_nat_ctrl,
            "selector_reduction_vs_stronger_pct": pct_vs_stronger_at_native,
        },
        "full_frame_and_common_support": {
            "past_common_mae_255": _safe_div(sum_err_past_common, tot_past_pix),
            "selector_full_on_past_common_mae_255": _safe_div(sum_err_sel_full_common, tot_past_pix),
            "fill_only_covered_mae_255": _safe_div(sum_err_fill_full_cov, tot_fill_full_cov),
            "selector_gap_fill_covered_mae_255": _safe_div(sum_err_sel_gap_full_cov, tot_fill_full_cov),
            "selector_full_all_valid_mae_255": _safe_div(sum_err_sel_full_any, tot_any_valid_pix),
            "fill_only_all_valid_mae_255": _safe_div(sum_err_fill_any, tot_any_valid_pix),
            "nearest_copy_all_valid_mae_255": _safe_div(sum_err_copy_any, tot_any_valid_pix),
        },
        "moving_edge_ghosts": {
            "dyn_hole_pixels": tot_dyn_hole_pix,
            "fill_only_dyn_hole_mae_255": _safe_div(sum_err_fill_dyn_hole, tot_dyn_hole_pix),
            "nearest_copy_dyn_hole_mae_255": _safe_div(sum_err_copy_dyn_hole, tot_dyn_hole_pix),
            "selector_dyn_hole_mae_255": _safe_div(sum_err_sel_dyn_hole, tot_dyn_hole_pix),
            "guarded_dyn_pixels": tot_dyn_guarded_pix,
            "guarded_dyn_mae_255": _safe_div(sum_err_guarded_dyn, tot_dyn_guarded_pix),
            "selector_at_guarded_dyn_mae_255": _safe_div(sum_err_sel_guarded_dyn, tot_dyn_guarded_pix),
        },
        "calibration_newly_filled": {
            "reliable_mae_threshold_255": RELIABLE_MAE_255,
            "selector": cal_sel,
            "deterministic_heuristic": cal_heur,
        },
        "worst_failures": {
            "highest_selector_hole_mae": worst_abs,
            "worst_regression_vs_fill": worst_rel,
            "best_gain_vs_fill": best_rel,
        },
        "review_frames": [min(per_frame, key=lambda f: abs(f["t"] - rt)) for rt in (review_times_s or []) if per_frame],
        "saved_shots": saved_shots,
    }


@torch.no_grad()
def benchmark_selector_latency(
    model: SourceSelectorNet,
    device: torch.device,
    *,
    full_res: tuple[int, int] = (216, 384),
    low_res: tuple[int, int] = (96, 128),
    k: int = MAX_CANDIDATES,
    warmup: int = 30,
    iters: int = 200,
) -> dict[str, Any]:
    """Measure isolated RTX 5070 p50/p95/p99 latency for SourceSelectorNet.forward + apply_full_res."""
    model.eval()
    h, w = full_res
    lh, lw = low_res
    feat = torch.randn((1, k, SELECTOR_IN_CHANNELS, lh, lw), device=device, dtype=torch.float32)
    v_low = (torch.rand((1, k, 1, lh, lw), device=device) > 0.2).float()
    c_rgb = torch.rand((1, k, 3, h, w), device=device, dtype=torch.float32)
    c_val = (torch.rand((1, k, 1, h, w), device=device) > 0.2).float()
    p_rgb = torch.rand((1, 3, h, w), device=device, dtype=torch.float32)
    p_cov = (torch.rand((1, 1, h, w), device=device) > 0.3).float()

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "full_res": list(full_res),
        "low_res": list(low_res),
        "candidates_k": k,
        "warmup_iters": warmup,
        "measured_iters": iters,
    }
    for mode_name, use_bf16 in [("bf16", device.type == "cuda"), ("fp32", False)]:
        times_ms: list[float] = []
        for i in range(warmup + iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lk, lu, lr_l, rk = model(feat, v_low)
                _ = model.apply_full_res(lk, lu, lr_l, rk, c_rgb, c_val, p_rgb, p_cov)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                times_ms.append(dt)
        arr = np.asarray(times_ms, dtype=np.float64)
        results[mode_name] = {
            "p50_ms": round(float(np.quantile(arr, 0.50)), 3),
            "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
            "p99_ms": round(float(np.quantile(arr, 0.99)), 3),
            "mean_ms": round(float(arr.mean()), 3),
        }
    return results


def _aggregate_group(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize across a set of visits with whole-visit bootstrap 95% CIs."""
    fill_reds = [r["newly_filled_at_fill_coverage"]["selector_reduction_vs_stronger_pct"] for r in reports]
    guarded_reds = [r["newly_filled_at_guarded_coverage"]["selector_reduction_vs_stronger_pct"] for r in reports]
    native_reds = [r["newly_filled_at_selector_native_coverage"]["selector_reduction_vs_stronger_pct"] for r in reports]
    multi_reds = [r["newly_filled_multi_candidate_subset"]["selector_reduction_pct"] for r in reports]
    sel_eces = [r["calibration_newly_filled"]["selector"]["ece"] for r in reports]
    heur_eces = [r["calibration_newly_filled"]["deterministic_heuristic"]["ece"] for r in reports]
    sel_briers = [r["calibration_newly_filled"]["selector"]["brier"] for r in reports]
    heur_briers = [r["calibration_newly_filled"]["deterministic_heuristic"]["brier"] for r in reports]

    dyn_reports = [r for r in reports if r["moving_edge_ghosts"]["dyn_hole_pixels"] > 0]
    dyn_fill = [r["moving_edge_ghosts"]["fill_only_dyn_hole_mae_255"] for r in dyn_reports]
    dyn_sel = [r["moving_edge_ghosts"]["selector_dyn_hole_mae_255"] for r in dyn_reports]

    return {
        "visit_count": len(reports),
        "visits": [r["visit"] for r in reports],
        "all_preserved_past_bit_exact": all(r["preserved_past_bit_exact"] for r in reports),
        "at_fill_coverage_reduction_pct_ci": bootstrap_visit_ci(fill_reds, seed=11),
        "at_guarded_coverage_reduction_pct_ci": bootstrap_visit_ci(guarded_reds, seed=12),
        "at_native_coverage_reduction_pct_ci": bootstrap_visit_ci(native_reds, seed=13),
        "multi_candidate_hole_reduction_pct_ci": bootstrap_visit_ci(multi_reds, seed=14),
        "mean_calibration": {
            "selector_ece": round(float(np.mean(sel_eces)), 5) if sel_eces else 0.0,
            "heuristic_ece": round(float(np.mean(heur_eces)), 5) if heur_eces else 0.0,
            "selector_brier": round(float(np.mean(sel_briers)), 5) if sel_briers else 0.0,
            "heuristic_brier": round(float(np.mean(heur_briers)), 5) if heur_briers else 0.0,
        },
        "moving_edge_ghosts": {
            "visits_with_dynamic_holes": len(dyn_reports),
            "mean_fill_only_dyn_mae_255": round(float(np.mean(dyn_fill)), 2) if dyn_fill else 0.0,
            "mean_selector_dyn_mae_255": round(float(np.mean(dyn_sel)), 2) if dyn_sel else 0.0,
        },
    }


def evaluate_all(manifest: dict[str, Any], train_summary: dict[str, Any], device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model = SourceSelectorNet(in_channels=int(ckpt["in_channels"]), hidden=int(ckpt["hidden"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    real_train_reports: list[dict[str, Any]] = []
    real_test_reports: list[dict[str, Any]] = []
    synth_test_reports: list[dict[str, Any]] = []

    for vname, vmeta in manifest["visits"].items():
        if vname == "scan_042911":
            # Explicitly excluded same-place sub-clip of office_87s (TUM fr3/long_office_household).
            continue
        split = vmeta["split"]
        review_ts = vmeta.get("review_times_s", [])
        save_shots = split != "train"
        rep = evaluate_visit(vname, model, device, review_times_s=review_ts, save_shots=save_shots)
        rep["split"] = split
        rep["synthetic"] = bool(vmeta["synthetic"])
        rep["pose_source"] = vmeta["pose_source"]
        rep["source_sha256"] = vmeta["source_sha256"]
        print(
            f"[eval] {vname:22s} ({split:14s}) "
            f"fill={rep['newly_filled_at_fill_coverage']['fill_only_mae_255']:5.1f} "
            f"copy={rep['newly_filled_at_fill_coverage']['nearest_copy_mae_255']:5.1f} "
            f"sel@fill={rep['newly_filled_at_fill_coverage']['selector_soft_mae_255']:5.1f} "
            f"({rep['newly_filled_at_fill_coverage']['selector_reduction_vs_stronger_pct']:+5.1f}%) | "
            f"guarded={rep['newly_filled_at_guarded_coverage']['guarded_fill_mae_255']:5.1f} "
            f"sel@g={rep['newly_filled_at_guarded_coverage']['selector_risk_ranked_mae_255']:5.1f} "
            f"({rep['newly_filled_at_guarded_coverage']['selector_reduction_vs_stronger_pct']:+5.1f}%) | "
            f"ECE {rep['calibration_newly_filled']['selector']['ece']:.3f} vs {rep['calibration_newly_filled']['deterministic_heuristic']['ece']:.3f}",
            flush=True,
        )
        if split == "train":
            real_train_reports.append(rep)
        elif split == "test_real":
            real_test_reports.append(rep)
        else:
            synth_test_reports.append(rep)

    latency = benchmark_selector_latency(model, device)
    real_test_agg = _aggregate_group(real_test_reports)
    real_train_agg = _aggregate_group(real_train_reports)
    synth_agg = _aggregate_group(synth_test_reports)

    # Gate verdict (strictly on completely unseen held-out real visits!).
    at_fill_gain = real_test_agg["at_fill_coverage_reduction_pct_ci"]["mean"]
    at_guarded_gain = real_test_agg["at_guarded_coverage_reduction_pct_ci"]["mean"]
    latency_p95 = latency["bf16"]["p95_ms"] if "bf16" in latency else latency["fp32"]["p95_ms"]
    cal_ok = (
        real_test_agg["mean_calibration"]["selector_ece"] <= real_test_agg["mean_calibration"]["heuristic_ece"] + 0.01
        and real_test_agg["mean_calibration"]["selector_brier"]
        <= real_test_agg["mean_calibration"]["heuristic_brier"] + 0.01
    )
    ghost_ok = (
        real_test_agg["moving_edge_ghosts"]["mean_selector_dyn_mae_255"]
        <= real_test_agg["moving_edge_ghosts"]["mean_fill_only_dyn_mae_255"] + 0.5
    )
    latency_ok = latency_p95 <= 10.0
    passed_10pct_at_fill = at_fill_gain >= 10.0
    passed_10pct_at_guarded = at_guarded_gain >= 10.0

    report = {
        "cycle": "D",
        "protocol": "strict_visit_level_split_zero_heldout_leakage",
        "manifest": manifest,
        "training": train_summary,
        "latency_rtx5070": latency,
        "summary_real_heldout_unseen": real_test_agg,
        "summary_real_train_reference": real_train_agg,
        "summary_synthetic_independent_cameras": {
            "synthetic": True,
            "scored_separately": True,
            **synth_agg,
        },
        "gate_decision": {
            "threshold_mae_reduction_pct": 10.0,
            "threshold_extra_p95_ms": 10.0,
            "heldout_real_at_fill_cov_reduction_pct": at_fill_gain,
            "heldout_real_at_guarded_cov_reduction_pct": at_guarded_gain,
            "passed_10pct_at_fill_coverage": passed_10pct_at_fill,
            "passed_10pct_at_guarded_coverage": passed_10pct_at_guarded,
            "no_moving_edge_ghost_regression": ghost_ok,
            "no_calibration_regression": cal_ok,
            "latency_within_10ms_p95": latency_ok,
            "extra_p95_ms": latency_p95,
            "passed_overall": bool(
                (passed_10pct_at_fill or passed_10pct_at_guarded) and ghost_ok and cal_ok and latency_ok
            ),
            "default_policy_recommendation": (
                "enable_optional_selector_at_guarded_coverage"
                if (passed_10pct_at_guarded and not passed_10pct_at_fill and ghost_ok and cal_ok and latency_ok)
                else (
                    "promote_learned_selector"
                    if (passed_10pct_at_fill and ghost_ok and cal_ok and latency_ok)
                    else "keep_deterministic_fill_only_default"
                )
            ),
        },
        "visits_real_heldout_unseen": real_test_reports,
        "visits_real_train_reference": real_train_reports,
        "visits_synthetic_independent_cameras": synth_test_reports,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote Cycle D report -> {REPORT_PATH}", flush=True)
    print(json.dumps(report["gate_decision"], indent=2), flush=True)
    return report


def run_lovo_unseen_places(
    manifest: dict[str, Any],
    device: torch.device,
    *,
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 1.5e-3,
    hidden: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """5-place Leave-One-Visit-Out unseen-place cross-validation across every distinct moving real place."""
    moving_places = ["office_87s", "truck_walk", "oct24_trail", "nov27_concourse", "vlog_mixed"]
    aux_train = ["front_street"]
    fold_reports: list[dict[str, Any]] = []
    print("\n=== Running 5-Place Leave-One-Visit-Out (LOVO) Unseen-Place Cross-Validation ===", flush=True)
    for fi, held_place in enumerate(moving_places):
        tr_visits = [p for p in moving_places if p != held_place] + aux_train
        model, tinfo = train_selector(
            manifest,
            device,
            train_visits_override=tr_visits,
            ckpt_out=None,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            hidden=hidden,
            seed=seed + fi,
            quiet=True,
        )
        rep = evaluate_visit(held_place, model, device, save_shots=False)
        rep["lovo_train_visits"] = tr_visits
        rep["lovo_train_seconds"] = tinfo["train_seconds"]
        fold_reports.append(rep)
        print(
            f"[LOVO {fi + 1}/5] unseen={held_place:16s} "
            f"fill={rep['newly_filled_at_fill_coverage']['fill_only_mae_255']:5.1f} "
            f"sel@fill={rep['newly_filled_at_fill_coverage']['selector_soft_mae_255']:5.1f} "
            f"({rep['newly_filled_at_fill_coverage']['selector_reduction_vs_stronger_pct']:+5.1f}%) | "
            f"guarded={rep['newly_filled_at_guarded_coverage']['guarded_fill_mae_255']:5.1f} "
            f"sel@g={rep['newly_filled_at_guarded_coverage']['selector_risk_ranked_mae_255']:5.1f} "
            f"({rep['newly_filled_at_guarded_coverage']['selector_reduction_vs_stronger_pct']:+5.1f}%) | "
            f"ECE {rep['calibration_newly_filled']['selector']['ece']:.3f} vs {rep['calibration_newly_filled']['deterministic_heuristic']['ece']:.3f}",
            flush=True,
        )
    return {
        "places": moving_places,
        "aux_train_only": aux_train,
        "summary": _aggregate_group(fold_reports),
        "per_place": fold_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle D learned multi-view source selector pilot.")
    parser.add_argument("--stage", choices=("prepare", "train", "eval", "lovo", "all"), default="all")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--with-lovo", action="store_true")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lovo-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cycle D selector pilot on {device} (stage={args.stage})", flush=True)

    manifest = prepare_all_visits(device, force=args.force_prepare)
    if args.stage == "prepare":
        return

    train_summary: dict[str, Any] = {}
    if args.stage in ("train", "all"):
        _, train_summary = train_selector(
            manifest,
            device,
            ckpt_out=CKPT_PATH,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden=args.hidden,
            seed=args.seed,
        )
    if args.stage == "train":
        print(json.dumps(train_summary, indent=2), flush=True)
        return

    if not train_summary and CKPT_PATH.is_file():
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        train_summary = {
            "checkpoint": str(CKPT_PATH.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": sha256_file(CKPT_PATH),
            "train_visits": ckpt.get("train_visits", []),
            "epochs": ckpt.get("epochs", 0),
        }

    if args.stage == "lovo":
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.is_file() else {}
        report["lovo_5_unseen_real_places"] = run_lovo_unseen_places(
            manifest,
            device,
            epochs=args.lovo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden=args.hidden,
            seed=args.seed,
        )
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["lovo_5_unseen_real_places"]["summary"], indent=2), flush=True)
        return

    report = evaluate_all(manifest, train_summary, device)
    if args.with_lovo:
        report["lovo_5_unseen_real_places"] = run_lovo_unseen_places(
            manifest,
            device,
            epochs=args.lovo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden=args.hidden,
            seed=args.seed,
        )
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\n=== 5-Place LOVO Unseen Real Summary ===", flush=True)
        print(json.dumps(report["lovo_5_unseen_real_places"]["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
