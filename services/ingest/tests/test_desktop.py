"""The desktop app's one origin (ingest/desktop.py): viewer at /, API at /api, the API's lifespan."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ingest.api import create_app
from ingest.config import Settings
from ingest.desktop import PROBE_BODY_MAX, PROBE_FRAMES_MAX, PROBE_MS_MAX, PROBE_RENDERER_MAX, build
from ingest.vault import Vault

DAY = "2026-10-20"


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><title>DayCube</title>", encoding="utf-8")
    (root / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    (root / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    return root


def desktop(vault: Vault, dist: Path, *, record: bool = False) -> TestClient:
    settings = Settings(vault_root=vault.root, vector_search=False, _env_file=None)
    return TestClient(build(create_app(settings), dist, record=record), base_url="http://127.0.0.1:7701")


def test_viewer_and_api_share_one_origin(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist) as client:
        page = client.get("/")
        assert page.status_code == 200 and "<title>DayCube</title>" in page.text
        assert page.headers["cache-control"] == "no-store"
        asset = client.get("/assets/index-abc123.js")
        assert asset.status_code == 200 and "immutable" in asset.headers["cache-control"]
        assert client.get("/favicon.svg").text == "<svg/>"
        # The API as the viewer calls it through the dev server's proxy.
        assert client.get("/api/health").json()["capabilities"]["ask_mode"] == "extractive"
        assert client.get("/api/days").json()[0]["date"] == DAY


def test_a_revalidated_file_is_304_not_the_page(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist) as client:
        for path in ("/favicon.svg", "/assets/index-abc123.js"):
            etag = client.get(path).headers["etag"]
            again = client.get(path, headers={"If-None-Match": etag})
            assert again.status_code == 304, path


def test_only_loopback_names_are_served(vault: Vault, dist: Path) -> None:
    """A page that rebinds its own name to 127.0.0.1 sends that name as Host: refused."""
    settings = Settings(vault_root=vault.root, vector_search=False, _env_file=None)
    app = build(create_app(settings), dist)
    with TestClient(app, base_url="http://evil.example:7701") as client:
        assert client.get("/api/days").status_code == 400
        assert client.get("/").status_code == 400
    with TestClient(app, base_url="http://localhost:7701") as client:
        assert client.get("/api/days").status_code == 200


def test_viewer_routes_fall_back_to_the_page(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist) as client:
        for path in (f"/{DAY}", "/notes/graph", "/index.html"):
            response = client.get(path)
            assert response.status_code == 200 and "<title>DayCube</title>" in response.text, path
        # A missing hashed asset is a 404, not the page (a stale chunk must fail loudly).
        assert client.get("/assets/index-gone.js").status_code == 404
        # Nothing outside the viewer's folder is reachable.
        assert "DayCube" in client.get("/../vault/.token").text
        assert vault.token not in client.get("/%2e%2e/vault/.token").text


def test_api_token_rules_hold_under_api(vault: Vault, dist: Path) -> None:
    body = {"date": DAY, "question": "demo order"}
    with desktop(vault, dist) as client:
        assert client.post("/api/ask", json=body).status_code == 401
        auth = {"Authorization": f"Bearer {vault.token}"}
        assert client.post("/api/ask", json=body, headers=auth).status_code == 200


def test_api_lifespan_runs_when_mounted(tmp_path: Path, dist: Path) -> None:
    """A fresh vault folder: the API's lifespan initialises it (and makes the token) at startup."""
    root = tmp_path / "fresh"
    settings = Settings(vault_root=root, vector_search=False, _env_file=None)
    with TestClient(build(create_app(settings), dist)):
        assert (root / ".token").is_file()


def test_token_probe(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist) as client:
        assert client.get("/__desktop/token").status_code == 401
        assert client.get("/__desktop/token", headers={"Authorization": "Bearer nope"}).status_code == 401
        good = client.get("/__desktop/token", headers={"Authorization": f"Bearer {vault.token}"})
        assert good.status_code == 204 and good.headers["cache-control"] == "no-store"


def test_selftest_records_only_when_asked(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist) as client:
        assert "<title>" in client.get("/__selftest").text  # the page, no recorder
    with desktop(vault, dist, record=True) as client:
        client.get("/")
        client.get("/api/days", headers={"Authorization": f"Bearer {vault.token}"})
        record = client.get("/__selftest").json()
        seen = record["requests"]
        assert [(r["path"], r["status"], r["bearer"]) for r in seen] == [("/", 200, False), ("/api/days", 200, True)]
        assert record["probe"] is None, "no report until the window's probe posts one"


def test_missing_viewer_is_a_clear_error(vault: Vault, tmp_path: Path) -> None:
    settings = Settings(vault_root=vault.root, vector_search=False, _env_file=None)
    with pytest.raises(FileNotFoundError, match="npm run build"):
        build(create_app(settings), tmp_path / "nowhere")


# What the window's probe posts (selftest.rs, PROBE): the GPU WebGL draws with and the interval between frames.
REPORT = {
    "renderer": "ANGLE (NVIDIA, NVIDIA GeForce RTX 5070 Direct3D11)",
    "frame_ms_median": 16.7,
    "frame_ms_p95": 17.1,
    "frames": 119,
}


def post_probe(client: TestClient, body: object, vault: Vault, *, token: str | None = None) -> object:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    auth = {"Authorization": f"Bearer {vault.token if token is None else token}"}
    return client.post("/__desktop/probe", content=raw, headers={**auth, "Content-Type": "application/json"})


def test_probe_report_is_kept_and_selftest_answers_it(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist, record=True) as client:
        assert client.get("/__selftest").json()["probe"] is None
        good = post_probe(client, REPORT, vault)
        assert good.status_code == 204 and good.headers["cache-control"] == "no-store"
        record = client.get("/__selftest").json()
        assert record["probe"] == REPORT
        # The probe's own request is in the window's record, with its token and its answer.
        assert [(r["method"], r["path"], r["status"], r["bearer"]) for r in record["requests"]] == [
            ("POST", "/__desktop/probe", 204, True)
        ]
        # The last report is the one kept.
        later = {
            **REPORT,
            "renderer": "ANGLE (Intel, Intel(R) UHD Graphics Direct3D11)",
            "frames": 120,
            "frame_ms_p95": 18,
        }
        assert post_probe(client, later, vault).status_code == 204
        assert client.get("/__selftest").json()["probe"] == {**later, "frame_ms_p95": 18.0}


def test_probe_report_without_frames_or_webgl_is_kept_as_null(vault: Vault, dist: Path) -> None:
    """A hidden window's requestAnimationFrame does not run, and a PC may have no WebGL: the fields are null, the rest stays."""
    with desktop(vault, dist, record=True) as client:
        hidden = {"renderer": REPORT["renderer"], "frame_ms_median": None, "frame_ms_p95": None, "frames": 0}
        assert post_probe(client, hidden, vault).status_code == 204
        assert client.get("/__selftest").json()["probe"] == hidden
        no_gl = {"renderer": None, "frame_ms_median": 16.7, "frame_ms_p95": 17.1, "frames": 119}
        assert post_probe(client, no_gl, vault).status_code == 204
        assert client.get("/__selftest").json()["probe"] == no_gl


def test_probe_needs_the_vaults_token(vault: Vault, dist: Path) -> None:
    with desktop(vault, dist, record=True) as client:
        assert client.post("/__desktop/probe", json=REPORT).status_code == 401
        assert post_probe(client, REPORT, vault, token="nope").status_code == 401
        # The token is checked before the body is read: a bad body without a token is 401, not 400.
        assert post_probe(client, b"not json", vault, token="nope").status_code == 401
        assert client.get("/__selftest").json()["probe"] is None


def test_probe_refuses_a_body_that_is_not_the_report(vault: Vault, dist: Path) -> None:
    long_renderer = "x" * (PROBE_RENDERER_MAX + 1)
    bodies: dict[str, object] = {
        "not JSON": b"{renderer",
        "a list": [REPORT],
        "a string": "renderer",
        "no body": b"",
        "a key missing": {k: v for k, v in REPORT.items() if k != "frames"},
        "an extra key": {**REPORT, "extra": 1},
        "renderer a number": {**REPORT, "renderer": 5},
        "renderer too long": {**REPORT, "renderer": long_renderer},
        "median a string": {**REPORT, "frame_ms_median": "16.7"},
        "median true": {**REPORT, "frame_ms_median": True},
        "median negative": {**REPORT, "frame_ms_median": -1},
        "median over the cap": {**REPORT, "frame_ms_median": PROBE_MS_MAX + 1},
        "p95 NaN": b'{"renderer": null, "frame_ms_median": null, "frame_ms_p95": NaN, "frames": 0}',
        "p95 Infinity": b'{"renderer": null, "frame_ms_median": null, "frame_ms_p95": Infinity, "frames": 0}',
        "frames a float": {**REPORT, "frames": 119.5},
        "frames negative": {**REPORT, "frames": -1},
        "frames true": {**REPORT, "frames": True},
        "frames null": {**REPORT, "frames": None},
        "frames over the cap": {**REPORT, "frames": PROBE_FRAMES_MAX + 1},
        "a body over the cap": {**REPORT, "renderer": "x" * PROBE_BODY_MAX},
    }
    with desktop(vault, dist, record=True) as client:
        assert post_probe(client, REPORT, vault).status_code == 204
        for what, body in bodies.items():
            reply = post_probe(client, body, vault)
            assert reply.status_code == 400, what
            assert reply.json()["error"], what
            assert client.get("/__selftest").json()["probe"] == REPORT, f"{what}: the last good report stays"


def test_probe_strings_are_capped_but_the_cap_itself_is_kept(vault: Vault, dist: Path) -> None:
    longest = {**REPORT, "renderer": "x" * PROBE_RENDERER_MAX}
    with desktop(vault, dist, record=True) as client:
        assert post_probe(client, longest, vault).status_code == 204
        assert client.get("/__selftest").json()["probe"] == longest
        # Even with every character escaped (\uXXXX), the longest renderer fits the body's cap.
        escaped = json.dumps({**REPORT, "renderer": "\u00e9" * PROBE_RENDERER_MAX}, ensure_ascii=True).encode()
        assert len(escaped) <= PROBE_BODY_MAX
        assert post_probe(client, escaped, vault).status_code == 204


def test_probe_is_not_there_unless_recording(vault: Vault, dist: Path) -> None:
    """Without --self-test the path is the viewer's (its page), and nothing is kept."""
    with desktop(vault, dist) as client:
        reply = post_probe(client, REPORT, vault)
        assert "<title>DayCube</title>" in reply.text
        assert reply.status_code != 204
