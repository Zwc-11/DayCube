"""Loopback RGB-to-depth, live 4D world model, and Wan2.1-VACE diffusion preview server."""

from __future__ import annotations

import argparse
import io
import json
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from ingest.contracts import validate
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles
from world_diffusion import AsyncBevDiffusionWorker, VaceWorldDiffuser

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 512 * 1024
MAX_DIFFUSION_BYTES = 4 * 1024 * 1024
MAX_SIDE = 448
DIFFUSION_SCHEMA_VERSION = 2
SESSION_STALE_TIMEOUT_S = 15.0
STABLE_LIVE_FRAMES = 8


def decode_frame(payload: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload), formats=["JPEG"]) as im:
            w, h = im.size
            if min(w, h) < 32 or max(w, h) > MAX_SIDE or max(w, h) > 4 * min(w, h):
                raise ValueError("Frame must be 32–448 pixels per side and at most 4:1.")
            return np.array(im.convert("RGB"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a decodable JPEG frame.") from exc


def _decode_image_rgb(payload: bytes, max_side: int = 1280) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload), formats=["PNG", "JPEG"]) as im:
            w, h = im.size
            if min(w, h) < 32 or max(w, h) > max_side:
                raise ValueError(f"Image must be 32–{max_side} pixels per side.")
            return np.array(im.convert("RGB"))
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a decodable PNG or JPEG image.") from exc


def _decode_mask_bool(payload: bytes, max_side: int = 1280) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload), formats=["PNG", "JPEG"]) as im:
            w, h = im.size
            if min(w, h) < 32 or max(w, h) > max_side:
                raise ValueError(f"Mask must be 32–{max_side} pixels per side.")
            return np.array(im.convert("L")) >= 128
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a decodable PNG or JPEG mask.") from exc


def encode_depth(depth: np.ndarray) -> bytes:
    """Little-endian centimetres, row-major at input resolution. Zero means unavailable."""
    valid = np.isfinite(depth) & (depth >= 0.1) & (depth <= 80)
    return np.rint(np.where(valid, depth, 0) * 100).astype("<u2").tobytes()


def _encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _check_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Open the local preview to submit frames.")


async def _read_bounded(request: Request, limit: int) -> bytes:
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            raise HTTPException(413, f"Payload exceeds {limit // 1024} KiB.")
        payload.extend(chunk)
    return bytes(payload)


async def _read_jpeg(request: Request) -> np.ndarray:
    if request.headers.get("content-type") != "image/jpeg":
        raise HTTPException(415, "Expected image/jpeg.")
    payload = await _read_bounded(request, MAX_BYTES)
    try:
        return decode_frame(payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _unpack_diffusion_bundle(payload: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Decode [u32 scene_len][u32 mask_len][u32 ref_len][scene][mask][ref] binary bundle."""
    if len(payload) < 12:
        raise ValueError("Truncated diffusion payload header.")
    scene_len, mask_len, ref_len = struct.unpack_from("<III", payload, 0)
    if 12 + scene_len + mask_len + ref_len != len(payload) or scene_len == 0 or mask_len == 0:
        raise ValueError("Malformed diffusion payload lengths.")
    p1 = 12 + scene_len
    p2 = p1 + mask_len
    scene = _decode_image_rgb(payload[12:p1])
    mask = _decode_mask_bool(payload[p1:p2])
    ref = _decode_image_rgb(payload[p2:]) if ref_len > 0 else None
    return scene, mask, ref


def create_app(
    predict: Callable[[np.ndarray], np.ndarray],
    sample: Path | None = None,
    detect: Callable[[np.ndarray, np.ndarray], list[dict]] | None = None,
    world: Any | None = None,
    diffuser: Any | None = None,
    model_info: dict[str, Any] | None = None,
    *,
    session_timeout_s: float = SESSION_STALE_TIMEOUT_S,
    defer_diffusion_warmup: bool = False,
    stable_live_frames: int = STABLE_LIVE_FRAMES,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    # A single event loop owns admission and active-writer session ownership.
    busy = False
    view_diffusion_busy = False
    bev_worker = AsyncBevDiffusionWorker(diffuser) if diffuser is not None else None
    owner: dict[str, Any] | None = None
    retired_sessions: deque[str] = deque(maxlen=64)
    consecutive_live_frames = 0
    diffusion_warmup_started = False

    def _expire_owner_if_stale() -> None:
        nonlocal owner
        if owner is not None and (time.monotonic() - owner["last_seen"]) > session_timeout_s:
            retired_sessions.append(owner["session_id"])
            owner = None

    def _world_identity(active_session_id: str) -> dict[str, Any]:
        if world is not None and hasattr(world, "identity_snapshot"):
            snap = dict(world.identity_snapshot())
            snap["session_id"] = active_session_id
            return snap
        return {
            "session_id": active_session_id,
            "generation": int(getattr(world, "generation", 1)) if world is not None else 0,
            "world_seq": getattr(world, "last_accepted_seq", None) if world is not None else None,
            "source_id": owner["source_id"] if owner is not None else "default",
            "camera_id": owner["camera_id"] if owner is not None else "default",
            "calibration_rev": 0,
            "media_time_s": None,
            "target_time_s": None,
        }

    def _require_session(request: Request, query_session_id: str | None) -> str:
        _expire_owner_if_stale()
        sid = query_session_id or request.headers.get("x-world-session")
        if owner is not None:
            if sid != owner["session_id"]:
                raise HTTPException(
                    409,
                    f"Another preview session ({owner['session_id']}) currently owns the live world.",
                )
            owner["last_seen"] = time.monotonic()
            return owner["session_id"]
        if sid is not None:
            if sid in retired_sessions:
                raise HTTPException(409, "World session expired or was released; start a new session.")
            raise HTTPException(409, "Unknown world session; claim a session via POST /world/session first.")
        return "local"

    def _maybe_start_deferred_diffusion(*, force: bool = False) -> None:
        nonlocal diffusion_warmup_started
        if diffusion_warmup_started or diffuser is None or not getattr(diffuser, "can_run", False):
            return
        if not force and (not defer_diffusion_warmup or consecutive_live_frames < stable_live_frames):
            return
        diffusion_warmup_started = True

        def _warmup() -> None:
            try:
                diffuser.ensure_loaded()
            except Exception as exc:
                print(f"Wan2.1-VACE deferred warmup failed: {exc}", flush=True)

        threading.Thread(target=_warmup, name="daycube-vace-warmup", daemon=True).start()

    @app.post("/depth")
    async def depth(request: Request, traffic: bool = False) -> Response:
        nonlocal busy
        _check_origin(request)
        if request.headers.get("content-type") != "image/jpeg":
            raise HTTPException(415, "Expected image/jpeg.")
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            rgb = await _read_jpeg(request)
            result = await run_in_threadpool(predict, rgb)
            if result.shape != rgb.shape[:2]:
                raise RuntimeError("Depth size differs from the source frame.")
            headers = {"Cache-Control": "no-store"}
            if traffic:
                if detect is None:
                    raise HTTPException(503, "Traffic detector unavailable.")
                objects = await run_in_threadpool(detect, rgb, result)
                validate("preview_detections", objects)
                headers["X-Detections"] = json.dumps(objects, separators=(",", ":"), allow_nan=False)
            return Response(encode_depth(result), media_type="application/octet-stream", headers=headers)
        finally:
            busy = False

    @app.post("/world/session")
    async def claim_world_session(
        request: Request,
        client_id: str = Query("default", min_length=1, max_length=128),
        source_id: str = Query("default", min_length=1, max_length=128),
        camera_id: str = Query("default", min_length=1, max_length=128),
        takeover: bool = False,
    ) -> dict[str, Any]:
        nonlocal busy, owner, consecutive_live_frames
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        _expire_owner_if_stale()
        if owner is not None and owner["client_id"] != client_id and not takeover:
            raise HTTPException(
                409,
                f"Another preview tab ({owner['session_id']}) owns the live world session.",
            )
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            if owner is not None:
                retired_sessions.append(owner["session_id"])
            session_id = uuid.uuid4().hex[:12]
            new_gen = world.reset(reason="session") if hasattr(world, "reset") else 1
            if bev_worker is not None:
                bev_worker.reset()
            consecutive_live_frames = 0
            owner = {
                "session_id": session_id,
                "client_id": client_id,
                "source_id": source_id,
                "camera_id": camera_id,
                "last_seen": time.monotonic(),
            }
            return {
                "session_id": session_id,
                "generation": int(new_gen if isinstance(new_gen, int) else getattr(world, "generation", 1)),
                "seq": 0,
                "source_id": source_id,
                "camera_id": camera_id,
                "warmup": getattr(world, "warmup_report", None),
            }
        finally:
            busy = False

    @app.post("/world/session/release")
    async def release_world_session(
        request: Request,
        session_id: str | None = Query(None),
    ) -> dict[str, Any]:
        nonlocal busy, owner, consecutive_live_frames
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        _expire_owner_if_stale()
        sid = session_id or request.headers.get("x-world-session")
        if owner is None:
            return {"released": False, "reason": "no_active_session"}
        if sid != owner["session_id"]:
            raise HTTPException(409, "Cannot release a live world session owned by another client.")
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            released_id = owner["session_id"]
            retired_sessions.append(released_id)
            owner = None
            consecutive_live_frames = 0
            world.reset(reason="session")
            if bev_worker is not None:
                bev_worker.reset()
            return {"released": True, "session_id": released_id}
        finally:
            busy = False

    @app.post("/world/frame")
    async def world_frame(
        request: Request,
        hfov: float = Query(75.0, ge=15.0, le=150.0),
        scale: float = Query(1.0, gt=0.05, le=20.0),
        time_s: float = Query(0.0, alias="time", ge=0.0),
        target_time: float | None = Query(None, ge=0.0),
        reset: bool = False,
        diffuse_bev: bool = False,
        session_id: str | None = Query(None),
        source_id: str = Query("default", min_length=1, max_length=128),
        source_frame_id: int | None = Query(None, ge=0),
        camera_id: str = Query("default", min_length=1, max_length=128),
        calibration_rev: int = Query(0, ge=0),
        expected_generation: int | None = Query(None, ge=1),
        expected_seq: int | None = Query(None, ge=0),
        bundle: bool = True,
    ) -> Response:
        nonlocal busy, consecutive_live_frames
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        if request.headers.get("content-type") != "image/jpeg":
            raise HTTPException(415, "Expected image/jpeg.")
        active_sid = _require_session(request, session_id)
        if busy:
            raise HTTPException(
                429,
                "Another frame is being processed.",
                headers={"X-World-Drop-Reason": "busy"},
            )
        if not reset:
            cur_gen = getattr(world, "generation", None)
            cur_last_seq = getattr(world, "last_accepted_seq", None)
            if expected_generation is not None and cur_gen is not None and expected_generation != cur_gen:
                raise HTTPException(
                    409,
                    f"Stale world generation ({expected_generation} != {cur_gen}); reset required.",
                )
            if expected_seq is not None and cur_last_seq is not None and expected_seq != cur_last_seq:
                raise HTTPException(
                    409,
                    f"Missing world predecessor (expected {expected_seq}, server at {cur_last_seq}); reset required.",
                )
        busy = True
        try:
            rgb = await _read_jpeg(request)
            call = (
                world.process_frame_packet
                if (bundle and hasattr(world, "process_frame_packet"))
                else world.process_frame
            )
            meta, payload_bytes = await run_in_threadpool(
                call,
                rgb,
                media_time_s=time_s,
                target_time_s=target_time,
                hfov_deg=hfov,
                user_scale=scale,
                force_reset=reset,
                session_id=active_sid,
                source_id=source_id,
                source_frame_id=source_frame_id,
                camera_id=camera_id,
                calibration_rev=calibration_rev,
            )
            validate("preview_world", meta)
            if owner is not None and owner["session_id"] == active_sid:
                owner["last_seen"] = time.monotonic()
                owner["source_id"] = source_id
                owner["camera_id"] = camera_id
            if meta.get("reset"):
                consecutive_live_frames = 1
            else:
                consecutive_live_frames += 1
            _maybe_start_deferred_diffusion(force=False)
            if bev_worker is not None:
                if meta.get("reset"):
                    bev_worker.reset()
                elif diffuse_bev and diffuser is not None and diffuser.status().get("loaded"):
                    snap = world.bev_snapshot()
                    if snap is not None:
                        bev_rgb, bev_obs, ox, oz, _cell, ego_xz, ego_cell = snap
                        bev_worker.maybe_trigger(
                            bev_rgb,
                            bev_obs,
                            ox,
                            oz,
                            ego_xz,
                            ego_cell,
                            steps=6,
                            identity=_world_identity(active_sid),
                        )
            headers = {
                "Cache-Control": "no-store",
                "X-World": json.dumps(meta, separators=(",", ":"), allow_nan=False),
                "X-World-Format": "DCW3" if (bundle and hasattr(world, "process_frame_packet")) else "DCW2",
                "X-World-Session": active_sid,
                "X-Diffusion-Bev-Seq": str(bev_worker.seq if bev_worker is not None else 0),
            }
            return Response(payload_bytes, media_type="application/octet-stream", headers=headers)
        finally:
            busy = False

    @app.post("/world/reset")
    async def world_reset(
        request: Request,
        session_id: str | None = Query(None),
    ) -> dict[str, Any]:
        nonlocal busy, consecutive_live_frames
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        active_sid = _require_session(request, session_id)
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            new_gen = world.reset()
            if bev_worker is not None:
                bev_worker.reset()
            consecutive_live_frames = 0
            return {
                "reset": True,
                "session_id": active_sid,
                "generation": int(new_gen if isinstance(new_gen, int) else getattr(world, "generation", 1)),
            }
        finally:
            busy = False

    @app.get("/world/live-mesh")
    async def world_live_mesh(
        session_id: str | None = Query(None),
        generation: int | None = Query(None, ge=1),
        seq: int | None = Query(None, ge=0),
    ) -> Response:
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        latest = world.latest_live_mesh()
        if latest is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        if session_id is not None or generation is not None or seq is not None:
            matched = (
                world.latest_live_mesh_for(session_id=session_id, generation=generation, seq=seq)
                if hasattr(world, "latest_live_mesh_for")
                else None
            )
            if matched is None:
                raise HTTPException(409, "Requested live mesh identity does not match latest server state.")
            mesh_meta, payload = matched
        else:
            mesh_meta, payload = latest
        headers = {
            "Cache-Control": "no-store",
            "X-World-Mesh": json.dumps(mesh_meta, separators=(",", ":"), allow_nan=False),
        }
        return Response(payload, media_type="application/octet-stream", headers=headers)

    @app.get("/world/diffusion/status")
    async def diffusion_status() -> dict[str, Any]:
        _expire_owner_if_stale()
        extra = dict(model_info or {})
        extra["session_id"] = owner["session_id"] if owner is not None else None
        extra["generation"] = int(getattr(world, "generation", 0)) if world is not None else 0
        extra["world_seq"] = getattr(world, "last_accepted_seq", None) if world is not None else None
        extra["warmup"] = getattr(world, "warmup_report", None) if world is not None else None
        extra["stable_live_frames"] = consecutive_live_frames
        extra["diffusion_deferred"] = bool(defer_diffusion_warmup and not diffusion_warmup_started)
        if diffuser is None:
            return {
                "available": False,
                "loaded": False,
                "loading": False,
                "busy": False,
                "model": None,
                "lora": None,
                "prompts_cached": False,
                "runs": 0,
                "last_ms": None,
                "last_imagined_share": None,
                "bev_seq": 0,
                "bev_running": False,
                "reason": "Diffusion engine disabled on this server.",
                **extra,
            }
        info = dict(diffuser.status())
        if bev_worker is not None:
            seq, _latest, running, err = bev_worker.latest()
            info["bev_seq"] = seq
            info["bev_running"] = running
            if err and not info.get("reason"):
                info["reason"] = err
        else:
            info["bev_seq"] = 0
            info["bev_running"] = False
        info.update(extra)
        return info

    @app.post("/world/diffusion/bev")
    async def trigger_bev_diffusion(
        request: Request,
        steps: int = Query(6, ge=2, le=16),
        session_id: str | None = Query(None),
    ) -> dict[str, Any]:
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        active_sid = _require_session(request, session_id)
        if diffuser is None or bev_worker is None or not diffuser.can_run:
            reason = diffuser.unavailable_reason() if diffuser is not None else "Diffusion engine unavailable."
            raise HTTPException(503, reason or "Diffusion engine unavailable.")
        _maybe_start_deferred_diffusion(force=True)
        snap = world.bev_snapshot()
        if snap is None:
            raise HTTPException(400, "No observed road surface yet; play a video or camera first.")
        bev_rgb, bev_obs, ox, oz, _cell, ego_xz, ego_cell = snap
        started = bev_worker.maybe_trigger(
            bev_rgb,
            bev_obs,
            ox,
            oz,
            ego_xz,
            ego_cell,
            force=True,
            steps=steps,
            identity=_world_identity(active_sid),
        )
        return {"started": started, "bev_seq": bev_worker.seq, "session_id": active_sid}

    @app.get("/world/diffusion/bev")
    async def get_bev_diffusion(
        session_id: str | None = Query(None),
        generation: int | None = Query(None, ge=0),
    ) -> Response:
        if bev_worker is None:
            raise HTTPException(503, "Diffusion engine unavailable.")
        seq, latest, ident, _running, err = bev_worker.latest_with_identity()
        if err is not None and latest is None:
            raise HTTPException(500, err)
        if latest is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        resolved = ident or _world_identity(owner["session_id"] if owner is not None else "local")
        if session_id is not None and resolved.get("session_id") != session_id:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        if generation is not None and resolved.get("generation") != generation:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        h, w = latest.rgba.shape[:2]
        cell_m = float(world._world.bev_cell_m) if world is not None and hasattr(world, "_world") else 0.2
        meta = {
            "schema_version": DIFFUSION_SCHEMA_VERSION,
            "kind": "bev",
            "session_id": str(resolved.get("session_id") or "local"),
            "generation": int(resolved.get("generation") or 0),
            "world_seq": resolved.get("world_seq"),
            "source_id": resolved.get("source_id"),
            "camera_id": resolved.get("camera_id"),
            "calibration_rev": resolved.get("calibration_rev"),
            "media_time_s": resolved.get("media_time_s"),
            "target_time_s": resolved.get("target_time_s"),
            "view_rev": None,
            "model": latest.model,
            "steps": int(latest.steps),
            "imagined_share": round(float(latest.imagined_share), 3),
            "imagined_cells": int(latest.imagined_cells),
            "inference_ms": round(float(latest.inference_ms), 1),
            "origin_x": round(float(latest.origin_x), 3),
            "origin_z": round(float(latest.origin_z), 3),
            "size": int(w),
            "cell_m": cell_m,
            "rollout_s": 0.0,
            "synthetic": True,
            "provenance": f"{latest.model} BEV diffusion completion; observed road pixels preserved",
        }
        if h != w:
            raise HTTPException(500, "Non-square BEV diffusion output.")
        validate("preview_diffusion", meta)
        headers = {
            "Cache-Control": "no-store",
            "X-Diffusion": json.dumps(meta, separators=(",", ":"), allow_nan=False),
            "X-Diffusion-Seq": str(seq),
        }
        return Response(latest.rgba.tobytes(), media_type="application/octet-stream", headers=headers)

    @app.post("/world/diffusion/view")
    async def diffuse_view(
        request: Request,
        width: int = Query(512, ge=256, le=768),
        height: int = Query(320, ge=192, le=512),
        steps: int = Query(8, ge=2, le=20),
        guidance: float = Query(4.5, ge=1.0, le=9.0),
        rollout_s: float = Query(0.0, ge=0.0, le=3.0),
        seed: int = Query(0, ge=0, le=2_147_483_647),
        session_id: str | None = Query(None),
        generation: int | None = Query(None, ge=0),
        world_seq: int | None = Query(None, ge=0),
        source_id: str | None = Query(None),
        camera_id: str | None = Query(None),
        calibration_rev: int | None = Query(None, ge=0),
        media_time_s: float | None = Query(None, ge=0.0),
        target_time_s: float | None = Query(None, ge=0.0),
        view_rev: int | None = Query(None, ge=0),
        viewport_w: int | None = Query(None, ge=1),
        viewport_h: int | None = Query(None, ge=1),
        format: str = Query("jpeg", pattern="^(jpeg|png)$"),
    ) -> Response:
        nonlocal view_diffusion_busy
        _check_origin(request)
        if diffuser is None or not diffuser.can_run:
            reason = diffuser.unavailable_reason() if diffuser is not None else "Diffusion engine unavailable."
            raise HTTPException(503, reason or "Diffusion engine unavailable.")
        active_sid = _require_session(request, session_id)
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Expected application/octet-stream bundle.")
        if view_diffusion_busy:
            raise HTTPException(429, "Another diffusion render is already running.")
        _maybe_start_deferred_diffusion(force=True)
        view_diffusion_busy = True
        try:
            payload = await _read_bounded(request, MAX_DIFFUSION_BYTES)
            try:
                scene_rgb, obs_mask, ref_rgb = _unpack_diffusion_bundle(payload)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            snap_ident = _world_identity(active_sid)
            res = await run_in_threadpool(
                diffuser.diffuse_view,
                scene_rgb,
                obs_mask,
                ref_rgb,
                width=width,
                height=height,
                steps=steps,
                guidance=guidance,
                seed=seed,
            )
            horizon_note = f" (+{rollout_s:.1f}s rollout)" if rollout_s > 0 else ""
            meta = {
                "schema_version": DIFFUSION_SCHEMA_VERSION,
                "kind": "view",
                "session_id": active_sid,
                "generation": int(generation if generation is not None else snap_ident["generation"]),
                "world_seq": world_seq if world_seq is not None else snap_ident["world_seq"],
                "source_id": source_id if source_id is not None else snap_ident["source_id"],
                "camera_id": camera_id if camera_id is not None else snap_ident["camera_id"],
                "calibration_rev": calibration_rev if calibration_rev is not None else snap_ident["calibration_rev"],
                "media_time_s": media_time_s if media_time_s is not None else snap_ident["media_time_s"],
                "target_time_s": target_time_s if target_time_s is not None else snap_ident["target_time_s"],
                "view_rev": view_rev,
                "viewport": [viewport_w, viewport_h] if (viewport_w is not None and viewport_h is not None) else None,
                "model": res.model,
                "steps": int(res.steps),
                "imagined_share": round(float(res.imagined_share), 3),
                "inference_ms": round(float(res.inference_ms), 1),
                "width": int(res.width),
                "height": int(res.height),
                "rollout_s": round(float(rollout_s), 2),
                "synthetic": True,
                "provenance": f"{res.model} novel-view diffusion{horizon_note}; observed pixels preserved",
            }
            validate("preview_diffusion", meta)
            headers = {
                "Cache-Control": "no-store",
                "X-Diffusion": json.dumps(meta, separators=(",", ":"), allow_nan=False),
            }
            if format == "png":
                return Response(_encode_png(res.rgb), media_type="image/png", headers=headers)
            return Response(_encode_jpeg(res.rgb), media_type="image/jpeg", headers=headers)
        finally:
            view_diffusion_busy = False

    @app.api_route("/sample", methods=["GET", "HEAD"])
    def sample_video() -> FileResponse:
        if sample is None:
            raise HTTPException(404, "Choose a local video or camera.")
        return FileResponse(sample)

    # Expose only the Three.js build and the preview client. Source videos need an explicit path.
    app.mount("/three", StaticFiles(directory=ROOT / "node_modules/three/build"))
    app.mount("/", StaticFiles(directory=ROOT / "apps/live-preview", html=True))
    return app


def main() -> None:
    import uvicorn
    from ingest.recon.single import device
    from odometry import LearnedFeatureBackend
    from street_objects import describe_boxes, load_raw_detector
    from world_engine import (
        ADAPTED_DEPTH_MODEL,
        DEFAULT_DEPTH_MODEL,
        DEPTH_MODELS,
        LiveWorldEngine,
        load_fast_depth_model,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, help="Video to offer via the Example button")
    parser.add_argument("--port", type=int, default=7786)
    parser.add_argument(
        "--depth-model",
        choices=sorted(DEPTH_MODELS),
        default=DEFAULT_DEPTH_MODEL,
        help="Depth Anything V2 Metric Outdoor: small (Apache-2.0), or large (CC BY-NC 4.0, evaluation only)",
    )
    parser.add_argument("--depth-adapter", type=Path, default=None, help="Finetuned LoRA+head .pt path (large only)")
    parser.add_argument("--no-depth-adapter", action="store_true", help="Use base Depth Anything V2 without adapter")
    parser.add_argument("--vace-model", type=Path, default=None, help="Optional path to Wan2.1-VACE-1.3B-diffusers")
    parser.add_argument("--vace-lora", type=Path, default=None, help="Optional finetuned Wan2.1-VACE LoRA .pt path")
    parser.add_argument("--no-vace-lora", action="store_true", help="Use base Wan2.1-VACE without finetuned LoRA")
    parser.add_argument("--no-mask-rcnn", action="store_true", help="Use Faster R-CNN boxes instead of Mask R-CNN")
    parser.add_argument("--no-diffusion", action="store_true", help="Disable local Wan2.1-VACE diffusion engine")
    parser.add_argument(
        "--eager-diffusion",
        action="store_true",
        help="Start loading Wan2.1-VACE immediately on startup instead of waiting for live path stability",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Skip synthetic single-session engine warm-up")
    args = parser.parse_args()
    if args.sample and not args.sample.is_file():
        parser.error(f"Missing sample: {args.sample}")
    if args.depth_adapter and args.depth_model != ADAPTED_DEPTH_MODEL:
        parser.error(f"--depth-adapter needs --depth-model {ADAPTED_DEPTH_MODEL} (evaluation only)")
    dev = device()
    print(f"Loading outdoor depth, traffic detector, and visual odometry on {dev} …", flush=True)
    t_load = time.perf_counter()
    predict_depth = load_fast_depth_model(
        dev, depth_model=args.depth_model, adapter_path=args.depth_adapter, use_adapter=not args.no_depth_adapter
    )
    raw_detector = load_raw_detector(dev, prefer_masks=not args.no_mask_rcnn)
    feature_backend = LearnedFeatureBackend(max_keypoints=512, device=dev)
    engine = LiveWorldEngine(predict_depth, raw_detector, feature_backend)
    model_load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
    if not args.no_warmup:
        warm = engine.warmup()
        print(
            f"Warmed live world engine with synthetic frames in {warm['total_ms']:.1f} ms "
            f"(pnp={warm['pnp_warmup_ms']:.1f} ms, f0={warm['frame0_ms']:.1f} ms, f1={warm['frame1_ms']:.1f} ms); map cleared.",
            flush=True,
        )

    diffuser: VaceWorldDiffuser | None = None
    defer_diffusion = not args.eager_diffusion
    if not args.no_diffusion:
        diffuser = VaceWorldDiffuser(
            model_dir=args.vace_model,
            lora_path=args.vace_lora,
            use_lora=not args.no_vace_lora,
            device=str(dev),
            eager_load=False,
        )
        if diffuser.can_run:
            if args.eager_diffusion:

                def _warmup() -> None:
                    try:
                        diffuser.ensure_loaded()
                    except Exception as exc:
                        print(f"Wan2.1-VACE background warmup failed: {exc}", flush=True)

                threading.Thread(target=_warmup, name="daycube-vace-warmup", daemon=True).start()
            else:
                print(
                    f"Wan2.1-VACE ready on demand (deferred until {STABLE_LIVE_FRAMES} live frames stabilize).",
                    flush=True,
                )
        else:
            print(f"Live diffusion unavailable: {diffuser.unavailable_reason()}", flush=True)

    def legacy_detect(rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        found = raw_detector(rgb)
        return describe_boxes(found.boxes, found.scores, found.labels, depth)

    model_info = {
        "depth_model": args.depth_model,
        "depth_adapter": getattr(predict_depth, "adapter_name", None),
        "detector": getattr(raw_detector, "detector_name", "fasterrcnn_resnet50_fpn_v2"),
        "model_load_ms": model_load_ms,
    }
    app = create_app(
        predict_depth,
        args.sample,
        legacy_detect,
        world=engine,
        diffuser=diffuser,
        model_info=model_info,
        defer_diffusion_warmup=defer_diffusion,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
