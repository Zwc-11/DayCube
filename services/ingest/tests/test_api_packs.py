"""``GET /packs/{name}`` and ``POST /packs/{name}/install`` (api/packs.py): whether a GPU pack is there, how its install is
going (the two files the desktop app writes in its packs folder), and the install asked of the app. The app is a stand-in
(``pack_app.py``); no pack is installed."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ingest.api import packs
from ingest.config import PROJECT_ROOT
from pack_app import INSTALLED_AT, INSTALLING_AT, WAIT_S, StandInApp

SHAPE = {"name", "installed", "installing", "updating", "failed", "log", "size_gb", "label", "can_install", "checkout"}
UV_FAILED = "uv failed (exit status: 2); see C:\\packs\\poses.log"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StandInApp:
    return StandInApp(tmp_path / "app", monkeypatch)


def get(client: TestClient, name: str = "poses") -> dict:
    response = client.get(f"/packs/{name}")
    assert response.status_code == 200
    return response.json()


def test_a_pack_that_nothing_has_installed_is_none_of_installed_installing_or_failed(
    client: TestClient, app: StandInApp
) -> None:
    found = get(client)
    assert set(found) == SHAPE
    assert found == {"name": "poses", "installed": False, "installing": False, "updating": False, "failed": None, "log": [],
                     "size_gb": 7, "label": "3D from video", "can_install": True, "checkout": packs.NO_POSES_CHECKOUT}  # fmt: skip
    painter = get(client, "painter")
    assert (painter["name"], painter["label"], painter["size_gb"], painter["installed"]) == (
        "painter",
        "Imagined views",
        30,
        False,
    )


def test_the_state_file_says_installing_and_the_interpreter_that_uv_made_first_does_not_make_it_installed(
    client: TestClient, app: StandInApp
) -> None:
    app.state("poses", {"state": "installing", "at": 5})
    app.interpreter("poses")  # uv makes it when it starts, long before torch is in
    found = get(client)
    assert (found["installing"], found["installed"], found["failed"]) == (True, False, None)
    app.state("poses", {"state": "installed", "at": 6})
    assert (get(client)["installing"], get(client)["installed"]) == (False, True)


@pytest.mark.parametrize(
    ("state", "installing", "updating"),
    [
        ({"state": "installing", "at": 5, "updating": True, "lock": "a" * 64}, True, True),
        ({"state": "installing", "at": 5, "lock": "a" * 64}, True, False),  # an install, not an update
        (
            {"state": "installing", "at": 5, "updating": "yes"},
            True,
            False,
        ),  # the app writes true, and nothing else counts
        ({"state": "installing", "at": 5, "updating": False}, True, False),
        (
            {"state": "installed", "at": 6, "updating": True},
            False,
            False,
        ),  # a flag left in a file that is not installing
        ({"state": "failed", "why": "no", "at": 6, "updating": True}, False, False),
        ({"state": "installed", "at": 6, "lock": "b" * 64, "update_failed": "offline"}, False, False),
    ],
)
def test_an_update_is_the_install_that_the_state_file_says_is_an_update_and_nothing_else(
    client: TestClient, app: StandInApp, state: dict, installing: bool, updating: bool
) -> None:
    app.interpreter("poses")
    app.state("poses", state)
    found = get(client)
    assert (found["installing"], found["updating"]) == (installing, updating)
    assert found["installed"] is (state["state"] == "installed")  # an update that failed leaves the pack installed


def test_a_failed_install_says_why_and_is_not_installed_even_with_its_interpreter(
    client: TestClient, app: StandInApp
) -> None:
    app.state("poses", {"state": "failed", "why": UV_FAILED, "at": 7})
    found = get(client)
    assert (found["failed"], found["installing"], found["installed"]) == (UV_FAILED, False, False)
    app.interpreter("poses")  # the models could not be fetched: uv had finished
    assert (get(client)["failed"], get(client)["installed"]) == (UV_FAILED, False)
    app.state("poses", {"state": "failed", "at": 7})  # a file without its reason still says that it failed
    assert get(client)["failed"] == "the install did not finish"


def test_a_pack_with_its_interpreter_and_no_state_file_is_installed(client: TestClient, app: StandInApp) -> None:
    app.interpreter("poses")
    assert get(client)["installed"] is True  # an install from before the state files, or by hand
    assert get(client, "painter")["installed"] is False  # each pack is its own
    app.interpreter("painter")
    app.state("painter", {"state": "installed", "at": 1})
    assert get(client, "painter")["installed"] is True


@pytest.mark.parametrize("body", ["", "not json", "[1, 2]", '"installing"', '{"state": 3}', '{"state": "installing'])
def test_a_state_file_that_is_not_the_apps_is_no_state(client: TestClient, app: StandInApp, body: str) -> None:
    app.state("poses", body)
    found = get(client)
    assert (found["installing"], found["failed"], found["installed"]) == (False, None, False)


def test_without_the_apps_packs_folder_nothing_is_known_of_an_install(
    client: TestClient, app: StandInApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state("poses", {"state": "installing", "at": 5})
    (app.packs / "poses.log").write_text("a line\n", encoding="utf-8")
    monkeypatch.delenv("DAYCUBE_PACKS")
    found = get(client)
    assert (found["installing"], found["log"]) == (False, [])


def test_the_log_is_its_last_lines_with_carriage_returns_ending_a_line_and_empty_lines_gone(
    client: TestClient, app: StandInApp
) -> None:
    log = app.packs / "poses.log"
    log.write_bytes(
        b"Resolved 120 packages\n\n   \nDownloading torch (2.5GiB)\r"
        b"Downloading torch 10%\rDownloading torch 55%\rDownloading torch 100%\r\n"
        b"Installed 118 packages\r\n\r\n"
    )
    assert get(client)["log"] == [
        "Resolved 120 packages", "Downloading torch (2.5GiB)", "Downloading torch 10%", "Downloading torch 55%",
        "Downloading torch 100%", "Installed 118 packages",
    ]  # fmt: skip
    log.write_bytes(b"".join(f"line {k}\n".encode() for k in range(100)) + b"\r\r")
    assert get(client)["log"] == [f"line {k}" for k in range(100 - packs.LOG_LINES, 100)]
    log.write_bytes(b"caf\xc3\xa9 \xff\xfe broken\n")  # a log that is not all UTF-8 is still read
    assert get(client)["log"] == ["café \ufffd\ufffd broken"]
    log.write_bytes(b"")
    assert get(client)["log"] == []
    log.unlink()
    assert get(client)["log"] == []


def test_only_the_end_of_a_long_log_is_read(client: TestClient, app: StandInApp) -> None:
    log = app.packs / "poses.log"
    lines = (f"fetching part {k} of 200000\r" for k in range(200_000))
    log.write_text("".join(lines) + "done\n", encoding="utf-8")
    assert log.stat().st_size > 20 * packs.LOG_TAIL_BYTES
    started = time.monotonic()
    found = get(client)["log"]
    assert found[-1] == "done" and found[-2] == "fetching part 199999 of 200000" and len(found) == packs.LOG_LINES
    assert time.monotonic() - started < WAIT_S


def test_an_unknown_pack_is_a_404_whatever_is_asked(client: TestClient, app: StandInApp, auth: dict[str, str]) -> None:
    for name in ("speech", "recon", "bitcoin", "poses.state", "POSES", "%2e%2e"):
        assert client.get(f"/packs/{name}").status_code == 404, name
        assert client.post(f"/packs/{name}/install", headers=auth).status_code == 404, name
    assert app.calls() == []


def test_a_pack_is_read_with_no_token(client: TestClient, app: StandInApp) -> None:
    assert client.get("/packs/poses").status_code == 200 and client.get("/packs/painter").status_code == 200


@pytest.mark.parametrize(
    ("desktop", "exe_is_file", "can_install"), [(True, True, True), (False, True, False), (True, False, False)]
)
def test_the_install_can_be_asked_only_inside_the_app_that_gave_the_apps_file(
    client: TestClient,
    app: StandInApp,
    monkeypatch: pytest.MonkeyPatch,
    desktop: bool,
    exe_is_file: bool,
    can_install: bool,
) -> None:
    if not desktop:
        monkeypatch.delenv("DAYCUBE_DESKTOP")
    if not exe_is_file:
        monkeypatch.setenv("DAYCUBE_APP_EXE", str(app.folder / "missing" / "DayCube.exe"))
    assert get(client)["can_install"] is can_install
    monkeypatch.delenv("DAYCUBE_APP_EXE")
    assert get(client)["can_install"] is False


def test_the_words_and_sizes_are_the_ones_on_the_tools_page() -> None:
    page = (PROJECT_ROOT / "apps" / "desktop" / "ui" / "tools.html").read_text(encoding="utf-8")
    for pack in packs.PACKS.values():
        row = re.search(rf'<div class="row" data-pack="{pack.name}"[^>]*>(.*?)</div>', page, re.DOTALL)
        assert row, pack.name
        assert f"<b>{pack.label}</b>" in row[1], pack.name
        assert f"about {pack.size_gb} GB" in row[1], pack.name
    assert set(packs.PACKS) == {"poses", "painter"}


def test_a_checkout_is_told_the_command_that_a_scan_that_cannot_start_says() -> None:
    from ingest.videoscan import run

    assert packs.POSES.checkout == run.NO_POSES_CHECKOUT  # one sentence, as the scan says it
    assert packs.POSES.checkout.endswith("uv sync --project services/poses")
    assert packs.PAINTER.checkout.endswith("uv sync --project services/painter")


# ---- POST /packs/{name}/install ----


def test_the_install_needs_the_token_and_without_it_nothing_is_started(client: TestClient, app: StandInApp) -> None:
    assert client.post("/packs/poses/install").status_code == 401
    assert client.post("/packs/poses/install", headers={"Authorization": "Bearer invalid"}).status_code == 401
    time.sleep(0.3)  # a stand-in that was started would have written by now
    assert app.calls() == []


def test_the_install_starts_the_app_with_exactly_install_pack_and_the_name_and_does_not_wait_for_it(
    client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = StandInApp(tmp_path / "installing", monkeypatch, install=True)  # it stays in ``installing`` until told
    response = client.post("/packs/poses/install", headers=auth)
    assert (response.status_code, response.json()) == (202, {"status": "installing"})
    assert app.wait_for_calls(1) == [["--install-pack", "poses"]]
    deadline = time.monotonic() + WAIT_S
    while not get(client)["installing"]:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    found = get(client)  # answered while the app was still at work
    assert (found["installing"], found["installed"], found["log"][-1]) == (True, False, "Downloading torch 100%")
    assert found["log"][0] == "Resolved 120 packages"
    app.go()
    while not get(client)["installed"]:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert get(client)["installing"] is False and get(client)["log"] == ["poses: ready (3.0 s)"]
    assert (INSTALLING_AT, INSTALLED_AT) == (1000, 1042)


def test_the_painters_install_is_the_apps_install_of_the_painter(
    client: TestClient, auth: dict[str, str], app: StandInApp
) -> None:
    assert client.post("/packs/painter/install", headers=auth).status_code == 202
    assert app.wait_for_calls(1) == [["--install-pack", "painter"]]


def test_a_pack_that_is_installed_is_not_installed_again(
    client: TestClient, auth: dict[str, str], app: StandInApp
) -> None:
    app.interpreter("poses")
    response = client.post("/packs/poses/install", headers=auth)
    assert (response.status_code, response.json()) == (200, {"status": "installed"})
    time.sleep(0.3)
    assert app.calls() == []


def test_a_pack_that_is_being_installed_is_not_installed_again(
    client: TestClient, auth: dict[str, str], app: StandInApp
) -> None:
    app.state("poses", {"state": "installing", "at": 5})
    response = client.post("/packs/poses/install", headers=auth)
    assert (response.status_code, response.json()) == (202, {"status": "installing"})
    time.sleep(0.3)
    assert app.calls() == []


def test_an_install_that_failed_is_tried_again(client: TestClient, auth: dict[str, str], app: StandInApp) -> None:
    app.state("poses", {"state": "failed", "why": UV_FAILED, "at": 5})
    app.interpreter("poses")  # the sync was done and the models could not be fetched
    assert client.post("/packs/poses/install", headers=auth).status_code == 202
    assert app.wait_for_calls(1) == [["--install-pack", "poses"]]


@pytest.mark.parametrize("why", ["not the desktop app", "no app file"])
def test_outside_the_app_the_install_is_a_409_with_the_command_and_nothing_is_started(
    client: TestClient, auth: dict[str, str], app: StandInApp, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    if why == "not the desktop app":
        monkeypatch.delenv("DAYCUBE_DESKTOP")
    else:
        monkeypatch.delenv("DAYCUBE_APP_EXE")
    for name, command in (("poses", packs.NO_POSES_CHECKOUT), ("painter", packs.NO_PAINTER_CHECKOUT)):
        response = client.post(f"/packs/{name}/install", headers=auth)
        assert (response.status_code, response.json()["detail"]) == (409, command)
    time.sleep(0.3)
    assert app.calls() == []


@pytest.mark.skipif(sys.platform == "win32", reason="a .cmd file of garbage is still started, by cmd")
def test_an_app_file_that_cannot_be_started_is_a_500_in_plain_words(
    client: TestClient, auth: dict[str, str], app: StandInApp
) -> None:
    app.exe.write_bytes(b"\x00\x01 not a program")
    response = client.post("/packs/poses/install", headers=auth)
    assert response.status_code == 500
    assert response.json()["detail"] == "DayCube could not be asked to install the pack"
