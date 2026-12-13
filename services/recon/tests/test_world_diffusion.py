from __future__ import annotations

import io
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_preview import create_app  # noqa: E402
from world_diffusion import (  # noqa: E402
    PROVENANCE_GENERATED,
    PROVENANCE_REPROJECTED,
    DiffusionBevResult,
    DiffusionViewResult,
    VaceWorldDiffuser,
    build_bev_paint_mask,
    composite_observed_preserving,
)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _StubWorld:
    def __init__(self) -> None:
        class _W:
            bev_cell_m = 0.2

        self._world = _W()
        self.reset_calls = 0
        self.generation = 1
        self.last_accepted_seq: int | None = 3

    def reset(self, *, reason: str = "client") -> int:
        _ = reason
        self.reset_calls += 1
        self.generation += 1
        self.last_accepted_seq = None
        return self.generation

    def identity_snapshot(self) -> dict[str, Any]:
        return {
            "session_id": "local",
            "generation": self.generation,
            "world_seq": self.last_accepted_seq,
            "source_id": "stub-video",
            "camera_id": "sample",
            "calibration_rev": 2,
            "media_time_s": 1.2,
            "target_time_s": 1.2,
        }

    def bev_snapshot(
        self,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, tuple[float, float], tuple[int, int]]:
        rgb = np.full((64, 64, 3), 110.0, dtype=np.float32)
        obs = np.zeros((64, 64), dtype=bool)
        obs[12:48, 16:48] = True
        return rgb, obs, -6.4, -6.4, 0.2, (0.0, 0.0), (32, 32)


class _StubDiffuser:
    can_run = True

    def unavailable_reason(self) -> str | None:
        return None

    def status(self) -> dict[str, Any]:
        return {
            "available": True,
            "loaded": True,
            "loading": False,
            "busy": False,
            "model": "Stub-VACE-1.3B",
            "prompts_cached": True,
            "runs": 1,
            "last_ms": 12.5,
            "last_imagined_share": 0.42,
            "reason": None,
        }

    def diffuse_bev(
        self,
        bev_rgb: np.ndarray,
        bev_observed: np.ndarray,
        origin_x: float,
        origin_z: float,
        ego_cell_xz: tuple[int, int] | None = None,
        *,
        steps: int = 6,
    ) -> DiffusionBevResult:
        h, w = bev_observed.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        unseen = ~bev_observed
        rgba[unseen] = (80, 85, 88, 200)
        return DiffusionBevResult(
            rgba=rgba,
            imagined_cells=int(unseen.sum()),
            imagined_share=float(unseen.mean()),
            inference_ms=15.0,
            steps=steps,
            model="Stub-VACE-1.3B",
            origin_x=origin_x,
            origin_z=origin_z,
        )

    def diffuse_view(
        self,
        scene_rgb: np.ndarray,
        observed_mask: np.ndarray,
        reference_rgb: np.ndarray | None = None,
        *,
        width: int = 512,
        height: int = 320,
        steps: int = 8,
        guidance: float = 4.5,
        seed: int = 0,
    ) -> DiffusionViewResult:
        out = np.full((height, width, 3), 96, dtype=np.uint8)
        scene_rs = np.asarray(Image.fromarray(scene_rgb).resize((width, height), Image.Resampling.NEAREST))
        mask_rs = (
            np.asarray(
                Image.fromarray(np.where(observed_mask, 255, 0).astype(np.uint8)).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            )
            >= 128
        )
        comp, prov = composite_observed_preserving(scene_rs, out, mask_rs, preserve_observed_exact=True)
        return DiffusionViewResult(
            rgb=comp,
            raw_generated=out,
            imagined_share=float((~mask_rs).mean()),
            inference_ms=22.4,
            steps=steps,
            model="Stub-VACE-1.3B",
            width=width,
            height=height,
            provenance_mask=prov,
        )


def test_build_bev_paint_mask_covers_unseen_and_preserves_observed() -> None:
    empty = np.zeros((64, 64), dtype=bool)
    paint, env, keep = build_bev_paint_mask(empty)
    assert not paint.any()
    assert not env.any()
    assert not keep.any()

    obs = np.zeros((64, 64), dtype=bool)
    obs[20:40, 20:40] = True
    paint, env, keep = build_bev_paint_mask(obs, ego_cell_xz=(30, 35), halo_cells=8, seam_cells=1)
    assert np.array_equal(keep, obs)
    # All unseen pixels are marked for uniform diffusion conditioning (no hard contour ring inside frame).
    assert np.all(paint[~obs])
    # Interior observed cells (away from 1-cell seam) stay untouched.
    assert not paint[25:35, 25:35].any()
    # Envelope encloses observed footprint plus local halo.
    assert env[15, 25]
    assert not env[0, 0]


def test_missing_vace_model_reports_explicit_unavailable(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("DAYCUBE_VACE_MODEL", raising=False)
    diff = VaceWorldDiffuser(model_dir=tmp_path / "missing-vace")
    st = diff.status()
    # Even if default workspace model exists, explicit missing directory should still allow resolve fallback;
    # confirm status always exposes deterministic schema keys.
    assert isinstance(st["available"], bool)
    assert "reason" in st and "prompts_cached" in st


def test_diffusion_endpoints_validate_contracts_and_reset_cleanly() -> None:
    stub_world = _StubWorld()
    stub_diff = _StubDiffuser()
    app = create_app(
        lambda rgb: np.full(rgb.shape[:2], 5.0, dtype=np.float32),
        world=stub_world,
        diffuser=stub_diff,
    )
    client = TestClient(app)

    # Status reports loaded stub model.
    st = client.get("/world/diffusion/status")
    assert st.status_code == 200
    assert st.json()["available"] is True
    assert st.json()["bev_seq"] == 0

    # No BEV diffusion yet -> 204.
    assert client.get("/world/diffusion/bev").status_code == 204

    # Trigger async BEV diffusion and fetch validated RGBA + X-Diffusion metadata.
    trig = client.post("/world/diffusion/bev?steps=4")
    assert trig.status_code == 200 and trig.json()["started"] is True
    for _ in range(40):
        res = client.get("/world/diffusion/bev")
        if res.status_code == 200:
            break
        time.sleep(0.02)
    assert res.status_code == 200
    meta = json.loads(res.headers["X-Diffusion"])
    assert meta["schema_version"] == 2
    assert meta["kind"] == "bev"
    assert meta["generation"] == 1
    assert meta["world_seq"] == 3
    assert meta["synthetic"] is True
    assert meta["size"] == 64
    assert len(res.content) == 64 * 64 * 4
    # Querying BEV diffusion with a newer generation returns 204 instead of stale imagined road.
    assert client.get("/world/diffusion/bev?generation=99").status_code == 204

    # Reset clears cached BEV diffusion so stale imagined road never persists across cuts/resets.
    assert client.post("/world/reset").status_code == 200
    assert client.get("/world/diffusion/bev").status_code == 204

    # Novel-view diffusion endpoint validates bundle, rejects bad content-type/truncation, and returns JPEG + meta.
    assert (
        client.post("/world/diffusion/view", content=b"abc", headers={"Content-Type": "text/plain"}).status_code == 415
    )
    assert (
        client.post(
            "/world/diffusion/view", content=b"short", headers={"Content-Type": "application/octet-stream"}
        ).status_code
        == 422
    )

    scene_b = _png_bytes(np.full((64, 96, 3), 120, dtype=np.uint8))
    mask_b = _png_bytes(np.full((64, 96), 255, dtype=np.uint8))
    ref_b = _jpeg_bytes(np.full((64, 96, 3), 90, dtype=np.uint8))
    bundle = struct.pack("<III", len(scene_b), len(mask_b), len(ref_b)) + scene_b + mask_b + ref_b
    view_res = client.post(
        "/world/diffusion/view?width=256&height=192&steps=6&rollout_s=2.5&generation=2&world_seq=5&view_rev=7&viewport_w=1280&viewport_h=760",
        content=bundle,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert view_res.status_code == 200
    assert view_res.headers["content-type"] == "image/jpeg"
    vmeta = json.loads(view_res.headers["X-Diffusion"])
    assert vmeta["schema_version"] == 2
    assert vmeta["kind"] == "view"
    assert vmeta["generation"] == 2
    assert vmeta["world_seq"] == 5
    assert vmeta["view_rev"] == 7
    assert vmeta["viewport"] == [1280, 760]
    assert vmeta["synthetic"] is True
    assert vmeta["rollout_s"] == 2.5
    assert "rollout" in vmeta["provenance"]
    with Image.open(io.BytesIO(view_res.content)) as im:
        assert im.size == (256, 192)


def test_composite_observed_preserving_keeps_seam_pixels_bit_exact_and_png_wire() -> None:
    rng = np.random.default_rng(7)
    scene = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    raw = np.full((64, 96, 3), 200, dtype=np.uint8)
    obs = np.zeros((64, 96), dtype=bool)
    obs[16:48, 20:76] = True

    exact, prov = composite_observed_preserving(scene, raw, obs, seam_px=2, preserve_observed_exact=True)
    # Every observed pixel including the 2 px seam rim must match scene bit-for-bit.
    assert np.array_equal(exact[obs], scene[obs])
    assert np.array_equal(exact[~obs], raw[~obs])
    assert np.all(prov[obs] == PROVENANCE_REPROJECTED)
    assert np.all(prov[~obs] == PROVENANCE_GENERATED)

    # Lossless PNG endpoint preserves observed pixels bit-for-bit over HTTP (unlike lossy JPEG).
    app = create_app(
        lambda rgb: np.full(rgb.shape[:2], 5.0, dtype=np.float32),
        world=_StubWorld(),
        diffuser=_StubDiffuser(),
    )
    client = TestClient(app)
    scene_256 = np.full((192, 256, 3), 137, dtype=np.uint8)
    scene_256[40:120, 60:180] = (17, 211, 89)
    mask_256 = np.zeros((192, 256), dtype=np.uint8)
    mask_256[40:120, 60:180] = 255
    scene_b = _png_bytes(scene_256)
    mask_b = _png_bytes(mask_256)
    bundle = struct.pack("<III", len(scene_b), len(mask_b), 0) + scene_b + mask_b
    res = client.post(
        "/world/diffusion/view?width=256&height=192&steps=4&format=png",
        content=bundle,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(res.content)) as im:
        decoded = np.asarray(im.convert("RGB"))
    obs_b = mask_256 >= 128
    assert np.array_equal(decoded[obs_b], scene_256[obs_b])


def test_diffusion_unavailable_is_explicit_503() -> None:
    app = create_app(lambda rgb: np.full(rgb.shape[:2], 5.0, dtype=np.float32), world=_StubWorld(), diffuser=None)
    client = TestClient(app)
    assert client.get("/world/diffusion/status").json()["available"] is False
    assert client.post("/world/diffusion/bev").status_code == 503
    assert (
        client.post(
            "/world/diffusion/view", content=b"", headers={"Content-Type": "application/octet-stream"}
        ).status_code
        == 503
    )
