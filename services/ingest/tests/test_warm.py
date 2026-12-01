"""``warm.Depth``: the depth models in a child process that stays. The child is a stand-in script that
speaks the protocol of ``poses.py --serve`` (no model, no GPU, no package of the poses environment)."""

from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from ingest.items import poses
from ingest.videoscan import warm

WAIT_S = 30  # a child that takes longer than this is stuck
SERVER = """
import os, sys, time
from pathlib import Path
import numpy as np

folder = Path(sys.argv[2])
while not os.path.exists(os.environ["STAND_IN_GO"]):  # the load takes as long as the test says
    time.sleep(0.01)
if os.environ.get("STAND_IN_FAILS"):
    sys.exit(3)
print("ready Stand-in GPU 0.5 0.25", flush=True)
for line in sys.stdin:
    kind, _, name = line.strip().partition(" ")
    pictures = np.load(folder / f"{name}.npy")
    if not pictures.any():
        print(f"error {name} ValueError: black pictures", flush=True)
        continue
    if kind == "people":  # the person model: a mask of the bright pixels, and what made it
        np.savez(folder / f"{name}.npz", masks=(pictures.mean(-1) > 100).astype(np.uint8), model=np.array("stand-in-seg"),
                 version=np.array("1.2.3"), score=np.array(0.3), pid=np.array(os.getpid()))
        print(name, flush=True)
        continue
    np.savez(folder / f"{name}.npz", depth=pictures.mean(-1) + (kind == "metric"), pid=np.array(os.getpid()),
             argv=np.array(sys.argv[1:]))  # what it was started with, after the script's name
    print(name, flush=True)
"""


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in in place of ``poses.py`` and the interpreter of the poses environment; it waits for the
    file this returns to exist before it says it is ready."""
    script, go = tmp_path / "poses.py", tmp_path / "go"
    script.write_text(textwrap.dedent(SERVER))
    monkeypatch.setattr(warm.poses, "__file__", str(script))
    monkeypatch.setattr(warm, "poses_python", lambda: Path(sys.executable))
    monkeypatch.setenv("STAND_IN_GO", str(go))
    monkeypatch.delenv("STAND_IN_FAILS", raising=False)
    return go


@pytest.fixture
def depth() -> Iterator[warm.Depth]:
    models = warm.Depth()
    yield models
    models.close()


PICTURES = np.full((2, 4, 6, 3), 10, np.uint8)  # two pictures; the stand-in answers with their mean


def test_nothing_runs_before_it_is_started_and_closing_it_twice_is_nothing(depth: warm.Depth) -> None:
    assert depth.status() == {"state": "off", "device": None, "load_s": None, "warm_s": None, "error": None}
    depth.close()
    depth.close()
    assert depth.status()["state"] == "off" and depth.last_call_s is None


def test_start_does_not_wait_for_the_load_and_a_call_waits_for_it(server: Path, depth: warm.Depth) -> None:
    depth.start()  # the stand-in is still loading: this returns at once
    assert depth.status() == {"state": "loading", "device": None, "load_s": None, "warm_s": None, "error": None}
    answers: list[dict[str, np.ndarray]] = []
    call = threading.Thread(target=lambda: answers.append(depth.video(PICTURES)))
    call.start()
    time.sleep(0.5)
    assert call.is_alive() and answers == []  # the call waits for ready
    server.write_text("go")
    call.join(WAIT_S)
    assert not call.is_alive()
    assert depth.status() == {
        "state": "ready", "device": "Stand-in GPU", "load_s": 0.5, "warm_s": 0.25, "error": None
    }  # fmt: skip
    (answer,) = answers
    assert answer["depth"].shape == (2, 4, 6) and (answer["depth"] == 10).all()
    assert depth.last_call_s is not None and 0 < depth.last_call_s < WAIT_S  # the call's, the load not in it


def test_the_child_is_asked_to_warm_up_on_each_shape_a_scan_will_use_before_it_is_ready(
    server: Path, depth: warm.Depth
) -> None:
    server.write_text("go")
    *start, model, flag, shapes = depth.video(PICTURES)["argv"].tolist()
    assert (start[0], model, flag) == ("--serve", poses.VIDEO_MODEL, "--warm") and len(start) == 2
    # The first picture alone and a window of 6 keyframes through the video model, one keyframe through the metric
    # model, all 16:9 at 640 px on the long side (what ``keyframes.grab`` gives a 1080p video).
    assert shapes == "video:1:640x360,video:6:640x360,metric:1:640x360"
    assert depth.status()["warm_s"] == 0.25 and depth.status()["load_s"] == 0.5  # the seconds are told apart


def test_the_two_models_answer_through_one_child_one_request_at_a_time(server: Path, depth: warm.Depth) -> None:
    server.write_text("go")
    answers: list[dict[str, np.ndarray]] = []
    calls = [threading.Thread(target=lambda: answers.append(depth.metric(PICTURES))) for _ in range(4)]
    calls.append(threading.Thread(target=lambda: answers.append(depth.video(PICTURES))))
    for call in calls:
        call.start()
    for call in calls:
        call.join(WAIT_S)
    assert sorted(float(a["depth"][0, 0, 0]) for a in answers) == [10, 11, 11, 11, 11]  # metric adds 1: each its own
    assert len({int(a["pid"]) for a in answers}) == 1  # one process answered them all


def test_a_child_that_was_killed_is_started_again_by_the_next_call(server: Path, depth: warm.Depth) -> None:
    server.write_text("go")
    first = int(depth.video(PICTURES)["pid"])
    child = depth._child
    assert child is not None
    child.kill()
    child.wait()
    assert depth.status()["state"] == "failed" and depth.status()["error"] == "The depth models stopped"
    assert int(depth.metric(PICTURES)["pid"]) != first  # a new process, loaded again
    assert depth.status()["state"] == "ready"


def test_a_request_that_fails_says_why_and_the_child_goes_on(server: Path, depth: warm.Depth) -> None:
    server.write_text("go")
    pid = int(depth.video(PICTURES)["pid"])
    with pytest.raises(RuntimeError, match="The depth models failed: ValueError: black pictures"):
        depth.video(np.zeros((1, 4, 6, 3), np.uint8))
    assert int(depth.video(PICTURES)["pid"]) == pid and depth.status()["state"] == "ready"


def test_the_person_model_answers_through_the_same_child_and_its_failure_says_so(
    server: Path, depth: warm.Depth
) -> None:
    server.write_text("go")
    pictures = np.full((2, 4, 6, 3), 10, np.uint8)
    pictures[1] = 200  # the second picture is bright: the stand-in's "person" everywhere in it
    pid = int(depth.video(PICTURES)["pid"])
    answer = depth.people(pictures)
    assert answer["masks"].shape == (2, 4, 6) and not answer["masks"][0].any() and answer["masks"][1].all()
    assert (str(answer["model"]), str(answer["version"]), float(answer["score"])) == ("stand-in-seg", "1.2.3", 0.3)
    assert int(answer["pid"]) == pid  # the one process the depth models are in (nothing second to load or to hold)
    with pytest.raises(RuntimeError, match="^The person model failed: ValueError: black pictures$"):
        depth.people(np.zeros((1, 4, 6, 3), np.uint8))
    assert int(depth.video(PICTURES)["pid"]) == pid and depth.status()["state"] == "ready"  # the depth models go on


def test_models_that_cannot_be_loaded_fail_the_call_and_are_tried_again_by_the_next(
    server: Path, depth: warm.Depth, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.write_text("go")
    monkeypatch.setenv("STAND_IN_FAILS", "1")
    with pytest.raises(RuntimeError, match=r"stopped while loading \(exit 3\)"):
        depth.video(PICTURES)
    status = depth.status()
    assert (status["state"], status["device"], status["load_s"]) == ("failed", None, None)
    assert "stopped while loading (exit 3)" in status["error"]
    monkeypatch.delenv("STAND_IN_FAILS")
    assert depth.video(PICTURES)["depth"].shape == (2, 4, 6)  # the environment was mended: the next call loads again


def test_closing_ends_the_child_even_while_it_is_loading_and_forgets_it(
    server: Path, depth: warm.Depth, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(warm, "EXIT_S", 0.5)
    depth.start()
    child = depth._child
    assert child is not None and child.poll() is None
    started = time.monotonic()
    depth.close()  # the stand-in has not said ready: it does not read its input
    assert time.monotonic() - started < warm.EXIT_S + 5 and child.poll() is not None  # asked to leave, then killed
    assert depth.status()["state"] == "off"


def test_without_the_environment_there_is_nothing_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(warm, "poses_python", lambda: None)
    models = warm.Depth()
    with pytest.raises(RuntimeError, match="environment is not installed"):
        models.start()
    assert models.status()["state"] == "off"


def test_the_child_is_the_poses_script_in_serve_mode_in_the_poses_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[tuple[list[str], dict]] = []

    class Child:
        stdout = io.StringIO("")  # no ready line: the thread that waits for it ends at once

        def poll(self) -> None:
            return None  # alive

        def wait(self) -> int:
            return 0

    def popen(command: list[str], **options: object) -> Child:
        started.append((command, options))
        return Child()

    monkeypatch.setattr(warm, "poses_python", lambda: Path("poses-python"))
    monkeypatch.setattr(warm.subprocess, "Popen", popen)
    models = warm.Depth("depth-anything/DA3-LARGE-1.1")
    models.start()
    models.start()  # a child that is alive: nothing more
    ((command, options),) = started
    assert command[0] == "poses-python" and command[2] == "--serve" and command[4] == "depth-anything/DA3-LARGE-1.1"
    assert command[5] == "--warm" and command[6].startswith("video:1:")
    assert Path(command[1]).name == "poses.py" and Path(command[1]).parent.name == "items"
    assert options["stdin"] == options["stdout"] == subprocess.PIPE
    assert options["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
