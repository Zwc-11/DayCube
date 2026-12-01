"""Loopback RGB-to-depth, live 4D world model, and Wan2.1-VACE diffusion preview server."""

from __future__ import annotations

import argparse
import io
import json
import struct
import threading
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
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    # A single event loop owns admission. The slot stays occupied until inference returns.
    busy = False
    view_diffusion_busy = False
    bev_worker = AsyncBevDiffusionWorker(diffuser) if diffuser is not None else None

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

    @app.post("/world/frame")
    async def world_frame(
        request: Request,
        hfov: float = Query(75.0, ge=15.0, le=150.0),
        scale: float = Query(1.0, gt=0.05, le=20.0),
        time: float = Query(0.0, ge=0.0),
        reset: bool = False,
        diffuse_bev: bool = False,
    ) -> Response:
        nonlocal busy
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        if request.headers.get("content-type") != "image/jpeg":
            raise HTTPException(415, "Expected image/jpeg.")
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            rgb = await _read_jpeg(request)
            meta, delta_bytes = await run_in_threadpool(
                world.process_frame,
                rgb,
                media_time_s=time,
                hfov_deg=hfov,
                user_scale=scale,
                force_reset=reset,
            )
            validate("preview_world", meta)
            if bev_worker is not None:
                if meta.get("reset"):
                    bev_worker.reset()
                elif diffuse_bev and diffuser is not None and diffuser.status().get("loaded"):
                    snap = world.bev_snapshot()
                    if snap is not None:
                        bev_rgb, bev_obs, ox, oz, _cell, ego_xz, ego_cell = snap
                        bev_worker.maybe_trigger(bev_rgb, bev_obs, ox, oz, ego_xz, ego_cell, steps=6)
            headers = {
                "Cache-Control": "no-store",
                "X-World": json.dumps(meta, separators=(",", ":"), allow_nan=False),
                "X-Diffusion-Bev-Seq": str(bev_worker.seq if bev_worker is not None else 0),
            }
            return Response(delta_bytes, media_type="application/octet-stream", headers=headers)
        finally:
            busy = False

    @app.post("/world/reset")
    async def world_reset(request: Request) -> dict[str, bool]:
        nonlocal busy
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        if busy:
            raise HTTPException(429, "Another frame is being processed.")
        busy = True
        try:
            world.reset()
            if bev_worker is not None:
                bev_worker.reset()
            return {"reset": True}
        finally:
            busy = False

    @app.get("/world/live-mesh")
    async def world_live_mesh() -> Response:
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        latest = world.latest_live_mesh()
        if latest is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        mesh_meta, payload = latest
        headers = {
            "Cache-Control": "no-store",
            "X-World-Mesh": json.dumps(mesh_meta, separators=(",", ":"), allow_nan=False),
        }
        return Response(payload, media_type="application/octet-stream", headers=headers)

    @app.get("/world/diffusion/status")
    async def diffusion_status() -> dict[str, Any]:
        extra = dict(model_info or {})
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
    ) -> dict[str, Any]:
        _check_origin(request)
        if world is None:
            raise HTTPException(503, "Live 4D world engine unavailable.")
        if diffuser is None or bev_worker is None or not diffuser.can_run:
            reason = diffuser.unavailable_reason() if diffuser is not None else "Diffusion engine unavailable."
            raise HTTPException(503, reason or "Diffusion engine unavailable.")
        snap = world.bev_snapshot()
        if snap is None:
            raise HTTPException(400, "No observed road surface yet; play a video or camera first.")
        bev_rgb, bev_obs, ox, oz, _cell, ego_xz, ego_cell = snap
        started = bev_worker.maybe_trigger(bev_rgb, bev_obs, ox, oz, ego_xz, ego_cell, force=True, steps=steps)
        return {"started": started, "bev_seq": bev_worker.seq}

    @app.get("/world/diffusion/bev")
    async def get_bev_diffusion() -> Response:
        if bev_worker is None:
            raise HTTPException(503, "Diffusion engine unavailable.")
        seq, latest, _running, err = bev_worker.latest()
        if err is not None and latest is None:
            raise HTTPException(500, err)
        if latest is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        h, w = latest.rgba.shape[:2]
        cell_m = float(world._world.bev_cell_m) if world is not None and hasattr(world, "_world") else 0.2
        meta = {
            "kind": "bev",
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
    ) -> Response:
        nonlocal view_diffusion_busy
        _check_origin(request)
        if diffuser is None or not diffuser.can_run:
            reason = diffuser.unavailable_reason() if diffuser is not None else "Diffusion engine unavailable."
            raise HTTPException(503, reason or "Diffusion engine unavailable.")
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Expected application/octet-stream bundle.")
        if view_diffusion_busy:
            raise HTTPException(429, "Another diffusion render is already running.")
        view_diffusion_busy = True
        try:
            payload = await _read_bounded(request, MAX_DIFFUSION_BYTES)
            try:
                scene_rgb, obs_mask, ref_rgb = _unpack_diffusion_bundle(payload)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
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
                "kind": "view",
                "model": res.model,
                "steps": int(res.steps),
                "imagined_share": round(float(res.imagined_share), 3),
                "inference_ms": round(float(res.inference_ms), 1),
                "width": int(res.width),
                "height": int(res.height),
                "rollout_s": round(float(rollout_s), 2),
                "provenance": f"{res.model} novel-view diffusion{horizon_note}; observed pixels preserved",
            }
            validate("preview_diffusion", meta)
            headers = {
                "Cache-Control": "no-store",
                "X-Diffusion": json.dumps(meta, separators=(",", ":"), allow_nan=False),
            }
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
    from world_engine import LiveWorldEngine, load_fast_depth_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, help="Video to offer via the Example button")
    parser.add_argument("--port", type=int, default=7786)
    parser.add_argument("--depth-adapter", type=Path, default=None, help="Optional finetuned DAV2 LoRA+head .pt path")
    parser.add_argument("--no-depth-adapter", action="store_true", help="Use base Depth Anything V2 without adapter")
    parser.add_argument("--vace-model", type=Path, default=None, help="Optional path to Wan2.1-VACE-1.3B-diffusers")
    parser.add_argument("--vace-lora", type=Path, default=None, help="Optional finetuned Wan2.1-VACE LoRA .pt path")
    parser.add_argument("--no-vace-lora", action="store_true", help="Use base Wan2.1-VACE without finetuned LoRA")
    parser.add_argument("--no-mask-rcnn", action="store_true", help="Use Faster R-CNN boxes instead of Mask R-CNN")
    parser.add_argument("--no-diffusion", action="store_true", help="Disable local Wan2.1-VACE diffusion engine")
    args = parser.parse_args()
    if args.sample and not args.sample.is_file():
        parser.error(f"Missing sample: {args.sample}")
    dev = device()
    print(f"Loading outdoor depth, traffic detector, and visual odometry on {dev} …", flush=True)
    predict_depth = load_fast_depth_model(dev, adapter_path=args.depth_adapter, use_adapter=not args.no_depth_adapter)
    raw_detector = load_raw_detector(dev, prefer_masks=not args.no_mask_rcnn)
    feature_backend = LearnedFeatureBackend(max_keypoints=512, device=dev)
    engine = LiveWorldEngine(predict_depth, raw_detector, feature_backend)

    diffuser: VaceWorldDiffuser | None = None
    if not args.no_diffusion:
        diffuser = VaceWorldDiffuser(
            model_dir=args.vace_model,
            lora_path=args.vace_lora,
            use_lora=not args.no_vace_lora,
            device=str(dev),
            eager_load=False,
        )
        if diffuser.can_run:
            # Warm up Transformer+VAE in a background daemon thread so HTTP starts immediately (~10s).
            def _warmup() -> None:
                try:
                    diffuser.ensure_loaded()
                except Exception as exc:
                    print(f"Wan2.1-VACE background warmup failed: {exc}", flush=True)

            threading.Thread(target=_warmup, name="daycube-vace-warmup", daemon=True).start()
        else:
            print(f"Live diffusion unavailable: {diffuser.unavailable_reason()}", flush=True)

    def legacy_detect(rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        found = raw_detector(rgb)
        return describe_boxes(found.boxes, found.scores, found.labels, depth)

    model_info = {
        "depth_adapter": getattr(predict_depth, "adapter_name", None),
        "detector": getattr(raw_detector, "detector_name", "fasterrcnn_resnet50_fpn_v2"),
    }
    app = create_app(predict_depth, args.sample, legacy_detect, world=engine, diffuser=diffuser, model_info=model_info)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
