from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ingest.contracts import validate
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_preview import create_app, encode_depth  # noqa: E402
from rolling_world import BEV_UPSERT_DTYPE, DYNAMIC_PT_DTYPE, MAGIC, PACKET_HEADER_BYTES, PACKET_MAGIC, UPSERT_DTYPE  # noqa: E402
from street_objects import RawDetection, describe_boxes  # noqa: E402
from world_engine import LiveWorldEngine  # noqa: E402


def jpeg(size: tuple[int, int] = (64, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format="JPEG")
    return buf.getvalue()


def test_centimetres_and_unknowns() -> None:
    values = [1.25, np.nan, -1, 0, 0.05, np.inf, 80, 81]
    assert np.frombuffer(encode_depth(np.array(values)), "<u2").tolist() == [125, 0, 0, 0, 0, 0, 8000, 0]


def test_detection_location_and_unavailable_depth() -> None:
    depth = np.ones((32, 64)) * 60
    depth[3:20, 3:20] = 8
    depth[:, 32:] = np.nan
    boxes = np.array([[0, 0, 24, 24], [32, 0, 64, 32], [0, 0, 4, 4], [0, 2, 9, 2]])
    scores = np.array([0.99, 0.8, 0.5, 0.9])
    objects = describe_boxes(boxes, scores, ["car", "person", "truck", "car"], depth)
    validate("preview_detections", objects)
    assert [(obj["label"], obj["confidence"], obj["depth_m"]) for obj in objects] == [
        ("car", 0.99, 8),
        ("person", 0.8, None),
    ]
    assert objects[0]["box"] == [0, 0, 24 / 64, 24 / 32]


def test_admission_and_release_on_failure() -> None:
    entered, release = Event(), Event()

    def predict(rgb: np.ndarray) -> np.ndarray:
        if not entered.is_set():
            entered.set()
            assert release.wait(timeout=10)
            raise RuntimeError("failed inference")
        return np.full(rgb.shape[:2], 2.34)

    headers = {"content-type": "image/jpeg"}
    with TestClient(create_app(predict, detect=lambda rgb, depth: []), raise_server_exceptions=False) as client:
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(client.post, "/depth", headers=headers, content=jpeg())
            try:
                assert entered.wait(timeout=10)
                assert client.post("/depth", headers=headers, content=jpeg()).status_code == 429
            finally:
                release.set()
            assert pending.result().status_code == 500
        response = client.post("/depth?traffic=true", headers=headers, content=jpeg())
        assert response.status_code == 200
        assert json.loads(response.headers["x-detections"]) == []
        assert np.frombuffer(response.content, "<u2").reshape(32, 64).min() == 234
        assert client.get("/sample").status_code == 404


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        (jpeg(), {"content-type": "text/plain"}, 415),
        (jpeg(), {"content-type": "image/jpeg", "origin": "https://somewhere.example"}, 403),
        (b"video", {"content-type": "image/jpeg"}, 422),
        (jpeg((640, 480)), {"content-type": "image/jpeg"}, 422),
        (b"a" * (512 * 1024 + 1), {"content-type": "image/jpeg"}, 413),
    ],
    ids=["type", "origin", "corrupt", "dimensions", "byte-limit"],
)
def test_reject_input(body: bytes, headers: dict[str, str], status: int) -> None:
    def unused(rgb: np.ndarray) -> np.ndarray:
        pytest.fail("Invalid input reached inference")

    with TestClient(create_app(unused)) as client:
        assert client.post("/depth", headers=headers, content=body).status_code == status


def _unpack_dcw3(content: bytes) -> tuple[int, int, bytes, bytes]:
    import struct

    assert len(content) >= PACKET_HEADER_BYTES
    magic, gen, seq, delta_len, mesh_len = struct.unpack_from("<4sIIII", content, 0)
    assert magic == PACKET_MAGIC
    assert len(content) == PACKET_HEADER_BYTES + delta_len + mesh_len
    delta = content[PACKET_HEADER_BYTES : PACKET_HEADER_BYTES + delta_len]
    mesh = content[PACKET_HEADER_BYTES + delta_len :]
    return gen, seq, delta, mesh


def test_world_frame_and_reset_contract() -> None:
    import struct

    def predict(rgb: np.ndarray) -> np.ndarray:
        return np.full(rgb.shape[:2], 12.0, dtype=np.float32)

    def detect(rgb: np.ndarray) -> RawDetection:
        return RawDetection(
            boxes=np.array([[20.0, 8.0, 44.0, 28.0]], dtype=np.float32),
            scores=np.array([0.92], dtype=np.float32),
            labels=["car"],
        )

    engine = LiveWorldEngine(predict, detect, feature_backend=None, max_surfels=1000)
    headers = {"content-type": "image/jpeg"}
    with TestClient(create_app(predict, world=engine)) as client:
        r1 = client.post(
            "/world/frame?hfov=75&scale=1.0&time=0.1&reset=true&source_id=clipA&source_frame_id=4",
            headers=headers,
            content=jpeg((64, 32)),
        )
        assert r1.status_code == 200
        assert r1.headers["x-world-format"] == "DCW3"
        meta1 = json.loads(r1.headers["x-world"])
        validate("preview_world", meta1)
        assert meta1["schema_version"] == 2
        assert meta1["seq"] == 0
        assert meta1["base_seq"] is None
        assert meta1["reset"] is True
        assert meta1["reset_reason"] == "client"
        assert meta1["source_id"] == "clipA"
        assert meta1["source_frame_id"] == 4
        assert meta1["time_unit"] == "s"
        assert meta1["synthetic"] is False
        assert meta1["mesh"]["encoding"] == "uint16-le"
        assert meta1["mesh"]["units"] == "cm"
        assert meta1["mesh"]["zero_means"] == "unknown"
        assert len(meta1["actors"]) == 1
        assert meta1["actors"][0]["label"] == "car"
        assert meta1["stats"]["active_surfels"] > 0
        assert meta1["bev"]["size"] == 320

        gen1, seq1, delta1, mesh1 = _unpack_dcw3(r1.content)
        assert gen1 == meta1["generation"]
        assert seq1 == meta1["seq"] == 0
        assert len(mesh1) == meta1["mesh"]["byte_length"] == meta1["mesh"]["width"] * meta1["mesh"]["height"] * 2
        magic, n_up, n_ev, n_dyn, n_bev = struct.unpack_from("<4sIIII", delta1, 0)
        assert magic == MAGIC
        assert len(delta1) == (
            20
            + n_up * UPSERT_DTYPE.itemsize
            + n_ev * 4
            + n_dyn * DYNAMIC_PT_DTYPE.itemsize
            + n_bev * BEV_UPSERT_DTYPE.itemsize
        )

        # Raw DCW2 mode remains available when bundle=false.
        r2 = client.post(
            f"/world/frame?hfov=75&scale=1.0&time=0.2&reset=false&bundle=false&expected_generation={gen1}&expected_seq=0",
            headers=headers,
            content=jpeg((64, 32)),
        )
        assert r2.status_code == 200
        assert r2.headers["x-world-format"] == "DCW2"
        meta2 = json.loads(r2.headers["x-world"])
        validate("preview_world", meta2)
        assert meta2["generation"] == gen1
        assert meta2["seq"] == 1
        assert meta2["base_seq"] == 0
        assert meta2["reset"] is False
        assert meta2["actors"][0]["id"] == meta1["actors"][0]["id"]

        # Exact live-mesh lookup succeeds for current identity and rejects stale seq/generation with 409.
        rm = client.get(f"/world/live-mesh?generation={gen1}&seq=1")
        assert rm.status_code == 200
        mmeta = json.loads(rm.headers["x-world-mesh"])
        assert mmeta["generation"] == gen1
        assert mmeta["seq"] == 1
        assert mmeta["units"] == "cm"
        assert len(rm.content) == mmeta["width"] * mmeta["height"] * 2
        assert client.get(f"/world/live-mesh?generation={gen1}&seq=0").status_code == 409

        rr = client.post("/world/reset")
        assert rr.status_code == 200
        assert rr.json()["reset"] is True
        assert rr.json()["generation"] == gen1 + 1
        assert client.post("/world/frame", headers={"content-type": "text/plain"}, content=b"x").status_code == 415


def test_single_writer_session_rejects_competing_client_and_stale_session() -> None:
    def predict(rgb: np.ndarray) -> np.ndarray:
        return np.full(rgb.shape[:2], 10.0, dtype=np.float32)

    def detect(rgb: np.ndarray) -> RawDetection:
        return RawDetection(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=[],
        )

    engine = LiveWorldEngine(predict, detect, feature_backend=None, max_surfels=500)
    headers = {"content-type": "image/jpeg"}
    with TestClient(create_app(predict, world=engine)) as client:
        s_a = client.post("/world/session?client_id=tab-a&source_id=clipA&camera_id=cam1")
        assert s_a.status_code == 200
        sid_a = s_a.json()["session_id"]
        gen_a = s_a.json()["generation"]

        # Competing tab B cannot claim, write, reset, or release tab A's session.
        assert client.post("/world/session?client_id=tab-b&source_id=clipB").status_code == 409
        assert (
            client.post("/world/frame?hfov=75&scale=1&time=0.0&reset=true", headers=headers, content=jpeg()).status_code
            == 409
        )
        assert (
            client.post(
                "/world/frame?session_id=forged&hfov=75&scale=1&time=0.0&reset=true",
                headers=headers,
                content=jpeg(),
            ).status_code
            == 409
        )
        assert client.post("/world/reset").status_code == 409
        assert client.post("/world/session/release?session_id=forged").status_code == 409

        # Tab A advances cleanly; competing requests never mutated generation or seq.
        r0 = client.post(
            f"/world/frame?session_id={sid_a}&source_id=clipA&source_frame_id=0&time=0.1&reset=true",
            headers=headers,
            content=jpeg(),
        )
        assert r0.status_code == 200
        meta0 = json.loads(r0.headers["x-world"])
        assert meta0["session_id"] == sid_a
        assert meta0["generation"] == gen_a + 1
        assert meta0["seq"] == 0

        r1 = client.post(
            f"/world/frame?session_id={sid_a}&source_id=clipA&source_frame_id=1&time=0.2&reset=false"
            f"&expected_generation={meta0['generation']}&expected_seq=0",
            headers=headers,
            content=jpeg(),
        )
        assert r1.status_code == 200
        meta1 = json.loads(r1.headers["x-world"])
        assert meta1["generation"] == meta0["generation"]
        assert meta1["seq"] == 1
        assert meta1["base_seq"] == 0

        # Tab A releases its session; stale session ID is now retired and rejected with 409.
        rel = client.post(f"/world/session/release?session_id={sid_a}")
        assert rel.status_code == 200 and rel.json()["released"] is True
        assert (
            client.post(
                f"/world/frame?session_id={sid_a}&time=0.3&reset=false",
                headers=headers,
                content=jpeg(),
            ).status_code
            == 409
        )

        # Tab B can now claim cleanly with a strictly newer generation.
        s_b = client.post("/world/session?client_id=tab-b&source_id=clipB")
        assert s_b.status_code == 200
        assert s_b.json()["generation"] > meta1["generation"]


def test_rewind_cut_and_missing_predecessor_bump_generation_and_guard_map() -> None:
    def predict(rgb: np.ndarray) -> np.ndarray:
        return np.full(rgb.shape[:2], 12.0, dtype=np.float32)

    def detect(rgb: np.ndarray) -> RawDetection:
        return RawDetection(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=[],
        )

    def solid_jpeg(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 32), color=color).save(buf, format="JPEG")
        return buf.getvalue()

    engine = LiveWorldEngine(predict, detect, feature_backend=None, max_surfels=500)
    headers = {"content-type": "image/jpeg"}
    with TestClient(create_app(predict, world=engine)) as client:
        sid = client.post("/world/session?client_id=tab-a&source_id=walk").json()["session_id"]

        f0 = client.post(
            f"/world/frame?session_id={sid}&time=1.0&reset=true", headers=headers, content=solid_jpeg((30, 30, 30))
        )
        m0 = json.loads(f0.headers["x-world"])
        f1 = client.post(
            f"/world/frame?session_id={sid}&time=1.1&reset=false&expected_generation={m0['generation']}&expected_seq=0",
            headers=headers,
            content=solid_jpeg((32, 32, 32)),
        )
        m1 = json.loads(f1.headers["x-world"])
        assert m1["generation"] == m0["generation"] and m1["seq"] == 1

        # Missing predecessor (wrong expected_seq) and stale generation are rejected with 409 before mutating map.
        bad_seq = client.post(
            f"/world/frame?session_id={sid}&time=1.2&reset=false&expected_generation={m0['generation']}&expected_seq=0",
            headers=headers,
            content=solid_jpeg((34, 34, 34)),
        )
        assert bad_seq.status_code == 409
        bad_gen = client.post(
            f"/world/frame?session_id={sid}&time=1.2&reset=false&expected_generation=1&expected_seq=1",
            headers=headers,
            content=solid_jpeg((34, 34, 34)),
        )
        assert bad_gen.status_code == 409
        assert engine.last_accepted_seq == 1

        # Rewind (media time goes backwards) triggers clean reset with strictly newer generation and seq=0.
        rewind = client.post(
            f"/world/frame?session_id={sid}&time=0.2&reset=false&expected_generation={m1['generation']}&expected_seq=1",
            headers=headers,
            content=solid_jpeg((30, 30, 30)),
        )
        assert rewind.status_code == 200
        mr = json.loads(rewind.headers["x-world"])
        assert mr["reset"] is True
        assert mr["seq"] == 0
        assert mr["base_seq"] is None
        assert mr["generation"] == m1["generation"] + 1

        # Scene cut (strong brightness & correlation jump) bumps generation again and sets reset_reason="cut".
        cut = client.post(
            f"/world/frame?session_id={sid}&time=0.3&reset=false&expected_generation={mr['generation']}&expected_seq=0",
            headers=headers,
            content=solid_jpeg((235, 235, 235)),
        )
        assert cut.status_code == 200
        mc = json.loads(cut.headers["x-world"])
        assert mc["reset"] is True
        assert mc["reset_reason"] == "cut"
        assert mc["ego"]["motion_state"] == "cut"
        assert mc["seq"] == 0
        assert mc["base_seq"] is None
        assert mc["generation"] == mr["generation"] + 1


def test_synthetic_warmup_and_deferred_diffusion_stability() -> None:
    def predict(rgb: np.ndarray) -> np.ndarray:
        return np.full(rgb.shape[:2], 10.0, dtype=np.float32)

    def detect(rgb: np.ndarray) -> RawDetection:
        return RawDetection(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=[],
        )

    engine = LiveWorldEngine(predict, detect, feature_backend=None, max_surfels=500)
    warm = engine.warmup(width=64, height=48)
    assert warm["completed"] is True
    assert warm["synthetic"] is True
    assert engine.latest_live_mesh() is None
    assert engine._world.active_count == 0

    loaded_event = Event()

    class _DeferredDiffuser:
        can_run = True

        def ensure_loaded(self) -> None:
            loaded_event.set()

        def unavailable_reason(self) -> str | None:
            return None

        def status(self) -> dict[str, object]:
            return {
                "available": True,
                "loaded": loaded_event.is_set(),
                "loading": False,
                "busy": False,
                "model": "Deferred-Stub",
                "prompts_cached": True,
                "runs": 0,
                "last_ms": None,
                "last_imagined_share": None,
                "reason": None,
            }

    headers = {"content-type": "image/jpeg"}
    with TestClient(
        create_app(
            predict,
            world=engine,
            diffuser=_DeferredDiffuser(),
            defer_diffusion_warmup=True,
            stable_live_frames=3,
        )
    ) as client:
        st0 = client.get("/world/diffusion/status").json()
        assert st0["diffusion_deferred"] is True
        assert st0["warmup"]["synthetic"] is True
        assert not loaded_event.is_set()

        sid = client.post("/world/session?client_id=tab-a&source_id=walk").json()["session_id"]
        client.post(f"/world/frame?session_id={sid}&time=0.0&reset=true", headers=headers, content=jpeg())
        client.post(f"/world/frame?session_id={sid}&time=0.1&reset=false", headers=headers, content=jpeg())
        assert not loaded_event.is_set()
        client.post(f"/world/frame?session_id={sid}&time=0.2&reset=false", headers=headers, content=jpeg())
        assert loaded_event.wait(timeout=3.0)
        assert client.get("/world/diffusion/status").json()["diffusion_deferred"] is False
