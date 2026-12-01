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
from rolling_world import BEV_UPSERT_DTYPE, DYNAMIC_PT_DTYPE, MAGIC, UPSERT_DTYPE  # noqa: E402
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
        r1 = client.post("/world/frame?hfov=75&scale=1.0&time=0.1&reset=true", headers=headers, content=jpeg((64, 32)))
        assert r1.status_code == 200
        meta1 = json.loads(r1.headers["x-world"])
        validate("preview_world", meta1)
        assert meta1["seq"] == 0
        assert meta1["reset"] is True
        assert len(meta1["actors"]) == 1
        assert meta1["actors"][0]["label"] == "car"
        assert meta1["stats"]["active_surfels"] > 0
        assert meta1["bev"]["size"] == 320
        magic, n_up, n_ev, n_dyn, n_bev = struct.unpack_from("<4sIIII", r1.content, 0)
        assert magic == MAGIC
        assert len(r1.content) == (
            20
            + n_up * UPSERT_DTYPE.itemsize
            + n_ev * 4
            + n_dyn * DYNAMIC_PT_DTYPE.itemsize
            + n_bev * BEV_UPSERT_DTYPE.itemsize
        )

        r2 = client.post("/world/frame?hfov=75&scale=1.0&time=0.2&reset=false", headers=headers, content=jpeg((64, 32)))
        assert r2.status_code == 200
        meta2 = json.loads(r2.headers["x-world"])
        validate("preview_world", meta2)
        assert meta2["seq"] == 1
        assert meta2["reset"] is False
        assert meta2["actors"][0]["id"] == meta1["actors"][0]["id"]

        rm = client.get("/world/live-mesh")
        assert rm.status_code == 200
        mmeta = json.loads(rm.headers["x-world-mesh"])
        assert mmeta["seq"] == 1
        assert len(rm.content) == mmeta["width"] * mmeta["height"] * 2

        rr = client.post("/world/reset")
        assert rr.status_code == 200
        assert rr.json() == {"reset": True}
        assert client.post("/world/frame", headers={"content-type": "text/plain"}, content=b"x").status_code == 415
