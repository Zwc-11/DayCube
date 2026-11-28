"""The eyes' pictures kept with clicks and the eye network (gaze.eyes, gaze.netfit, gaze.learn):
the pictures are cut level and mirrored, kept with their clicks and bounded; the network's numpy
forward pass is the trained PyTorch network's; and a network is used only while it beats the ridge
on clicks it never saw."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from gaze import learn as learn_module  # noqa: E402
from gaze.eyes import RECORD, EyeFile, EyeNet, H, W, crop, inputs, mirror_directions  # noqa: E402
from gaze.face import LEFT_EYE, RIGHT_EYE  # noqa: E402
from gaze.head import pose_terms, unpack  # noqa: E402
from gaze.learn import EYES_FILE, NET_DATA, NET_FILE, NET_JUDGE, NET_STATE, Learner  # noqa: E402
from test_learn import CALIBRATED, MONITOR, clicks, estimator  # noqa: E402

T0 = 1_800_000_000.0


def test_both_eyes_are_cut_level_with_the_left_mirrored() -> None:
    """A face symmetric about the image's middle gives the same picture of each eye; turning the
    head in the image does not turn the picture."""
    rng = np.random.default_rng(0)
    half = rng.integers(0, 255, (480, 320)).astype(np.uint8)
    gray = np.hstack([half, half[:, ::-1]])  # symmetric about x = 320
    points = np.full((478, 3), np.nan)
    points[RIGHT_EYE[0], :2], points[RIGHT_EYE[1], :2] = (230.0, 200.0), (282.0, 200.0)
    points[LEFT_EYE[0], :2], points[LEFT_EYE[1], :2] = (640 - 230.0 - 1, 200.0), (640 - 282.0 - 1, 200.0)
    pair = crop(gray, points)
    assert pair is not None and pair.shape == (2, H, W) and pair.dtype == np.uint8
    assert np.abs(pair[0].astype(int) - pair[1].astype(int)).mean() < 6  # resampling differs by a pixel's share

    # A diagonal stripe that the eye's line follows: level, it is a horizontal stripe in the picture.
    yy, xx = np.mgrid[0:480, 0:640]
    tilted = (((yy - 0.3 * xx) // 6) % 2 * 255).astype(np.uint8)
    corners = np.full((478, 3), np.nan)
    for eye, (a, b) in ((RIGHT_EYE, (200.0, 300.0)), (LEFT_EYE, (450.0, 350.0))):
        corners[eye[0], :2] = (a, 100 + 0.3 * a)
        corners[eye[1], :2] = (b, 100 + 0.3 * b)
    level = crop(tilted, corners)
    assert level is not None
    rows = level[0].astype(float)
    assert rows.std(1).mean() < 0.35 * rows.std()  # along a row the stripe barely changes

    points[RIGHT_EYE[1], :2] = np.nan
    assert crop(gray, points) is None


def test_pictures_are_kept_by_click_time_bounded_and_survive_a_torn_write(tmp_path: Path) -> None:
    store = EyeFile(tmp_path / EYES_FILE, keep=5)
    for k in range(12):
        store.append(T0 + k + 0.0004, np.full((2, H, W), k, np.uint8))
    with (tmp_path / EYES_FILE).open("ab") as out:
        out.write(struct.pack("<d", T0 + 99) + b"\x01" * 100)  # a write cut short
    pictures = store.load()
    assert sorted(pictures) == [round(T0 + k + 0.0004, 3) for k in range(7, 12)]
    assert int(pictures[round(T0 + 11.0004, 3)][0, 0, 0]) == 11
    assert (tmp_path / EYES_FILE).stat().st_size == 5 * RECORD  # rewritten to the newest once twice too big
    assert sorted(store.load(since=T0 + 10)) == [round(T0 + k + 0.0004, 3) for k in (10, 11)]


def pictured_learner(folder: Path | None, n: int = 120, seed: int = 3) -> tuple[Learner, list]:
    """A learner given ``n`` clicks, each with a picture pair that names the click (its number in
    the first two bytes), so a stand-in network can know which click it is looking at."""
    est = estimator()
    learner = Learner(est, MONITOR, folder, CALIBRATED)
    sample = clicks(n, seed=seed)
    for k, (x, y, vector, _) in enumerate(sample):
        pair = np.zeros((2, H, W), np.uint8)
        pair[0, 0, 0], pair[0, 0, 1] = k % 256, k // 256
        learner.add(T0 + 2 * k, x, y, vector, pair)
    return learner, sample


def test_a_click_keeps_the_steady_looks_mean_picture_and_finds_it_again(tmp_path: Path) -> None:
    est = estimator(offset=(0.0, 0.0))
    learner = Learner(est, MONITOR, tmp_path, CALIBRATED)
    vector = clicks(1, seed=5)[0][2]
    x, y = est.predict(vector[None, :])[0]
    for k in range(10):
        learner.frame(T0 + k / 30, vector, float(x), float(y), np.full((2, H, W), 10 + 2 * (k % 2), np.uint8))
    assert learner.click(T0 + 10 / 30, float(x), float(y)) == "used"
    assert learner.clicks[-1].eye is not None and int(learner.clicks[-1].eye[0, 0, 0]) == 11  # the look's mean
    for k in range(10, 20):  # frames without pictures: the click keeps none
        learner.frame(T0 + k / 30, vector, float(x), float(y))
    learner.click(T0 + 20 / 30, float(x), float(y))
    assert learner.clicks[-1].eye is None

    again = Learner(estimator(offset=(0.0, 0.0)), MONITOR, tmp_path, CALIBRATED)
    assert [c.eye is not None for c in again.clicks] == [True, False]
    assert int(again.clicks[0].eye[1, 5, 5]) == 11
    assert len((tmp_path / EYES_FILE).read_bytes()) == RECORD  # only the click with pictures


class Oracle:
    """A stand-in network that reads the click's number from its picture and answers with the eye
    directions that click needed, plus ``error`` (radians, along x)."""

    def __init__(self, learner: Learner, sample: list, error: float = 0.0) -> None:
        X = np.array([v for *_, v, _ in sample])
        looked = np.array([p for *_, p in sample])
        self.Y = learner.estimator.model.required(unpack(X), looked)
        self.error = error
        self.meta: dict = {}

    def directions(self, pairs: np.ndarray, F: np.ndarray, R: np.ndarray, eyes: np.ndarray) -> np.ndarray:
        k = pairs[:, 0, 0, 0].astype(int) + 256 * pairs[:, 0, 0, 1].astype(int)
        return self.Y[k] + np.array([self.error, 0.0])


def candidate(learner: Learner, net: Oracle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data, meta = learner.net_data()
    net.meta = meta
    path = tmp_path / "candidate.npz"
    path.write_bytes(b"stand-in")
    monkeypatch.setattr(learn_module.EyeNet, "load", classmethod(lambda cls, p: net))
    return path


def test_a_network_is_used_only_if_it_beats_the_model_in_use_on_clicks_it_never_saw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner, sample = pictured_learner(tmp_path)
    data, meta = learner.net_data()
    held = [c for c in learner.usable() if c.eye is not None and c.t >= meta["held_from"]]
    assert len(held) >= 10 and len(data["pairs"]) + len(held) == meta["pictured"]
    assert all(c.t < meta["held_from"] for c in learner.usable()[: len(data["pairs"])])

    assert learner.judge_net(candidate(learner, Oracle(learner, sample, error=0.3), tmp_path, monkeypatch)) == (
        "rejected"
    )
    assert learner.estimator.net is None and not (tmp_path / NET_FILE).exists()
    assert learner.judge_net(candidate(learner, Oracle(learner, sample), tmp_path, monkeypatch)) == "accepted"
    assert learner.estimator.net is not None and (tmp_path / NET_FILE).exists()
    state = json.loads((tmp_path / NET_STATE).read_text())
    assert state["in_use"] and state["error_px"]["network"] < 0.97 * state["error_px"]["in_use"]
    report = learner.state()["eye_network"]
    assert report["in_use"] and report["last"]["outcome"] == "accepted"

    # With it in use, a click's error is the network's, and the ridge's is kept beside it.
    x, y, vector, _ = clicks(1, seed=8)[0]
    pair = np.zeros((2, H, W), np.uint8)
    pair[0, 0, 0] = 0  # the oracle answers for click 0: wrong for this one, which shows whose error it is
    learner.add(T0 + 10_000, x, y, vector, pair)
    made = learner.clicks[-1]
    assert made.net and math.isfinite(made.ridge_px) and made.error_px != pytest.approx(made.ridge_px)


def test_a_network_that_falls_behind_the_ridge_on_new_clicks_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner, sample = pictured_learner(tmp_path)
    assert learner.judge_net(candidate(learner, Oracle(learner, sample), tmp_path, monkeypatch)) == "accepted"
    later = clicks(NET_JUDGE, seed=21)
    for k, (x, y, vector, _) in enumerate(later):  # pictures that name the wrong clicks: the network is off
        pair = np.zeros((2, H, W), np.uint8)
        pair[0, 0, 0] = (k * 7 + 3) % 120
        learner.add(T0 + 20_000 + 2 * k, x, y, vector, pair)
    assert learner.estimator.net is None
    state = json.loads((tmp_path / NET_STATE).read_text())
    assert not state["in_use"] and state["dropped"]["network"] >= state["dropped"]["ridge"]
    restarted = Learner(estimator(), MONITOR, tmp_path, CALIBRATED)
    assert restarted.estimator.net is None  # not used again until a training replaces it


def test_a_training_starts_when_enough_clicks_have_pictures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = []

    class Process:
        def __init__(self, command: list, **kwargs: object) -> None:
            started.append((command, kwargs))

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(learn_module, "NET_MIN_CLICKS", 50)
    monkeypatch.setattr(learn_module.subprocess, "Popen", Process)
    learner, _ = pictured_learner(tmp_path, n=40)
    monkeypatch.delenv("DAYCUBE_TORCH_PYTHON", raising=False)
    assert learner.maybe_net(T0) is None  # no interpreter with PyTorch: nothing to train with
    python = tmp_path / "python"
    python.write_text("")
    monkeypatch.setenv("DAYCUBE_TORCH_PYTHON", str(python))
    assert learner.maybe_net(T0) is None  # too few clicks with pictures
    more, _ = pictured_learner(tmp_path, n=120, seed=4)
    assert more.maybe_net(T0) == "started"
    command, kwargs = started[0]
    assert command[:3] == [str(python), "-m", "gaze.netfit"] and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    with np.load(tmp_path / NET_DATA) as bundle:
        assert bundle["pairs"].shape[1:] == (2, H, W) and bundle["Y"].shape == (len(bundle["pairs"]), 2, 2)
        meta = json.loads(str(bundle["meta"]))
    assert meta["calibration"] == CALIBRATED and meta["clicks"] == len(np.load(tmp_path / NET_DATA)["pairs"])
    assert more.maybe_net(T0 + 60) == "failed"  # the stand-in wrote no network
    assert not (tmp_path / NET_DATA).exists()
    assert more.maybe_net(T0 + 120) is None  # not again so soon


def test_the_numpy_network_is_the_trained_pytorch_network(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from gaze import netfit

    rng = np.random.default_rng(1)
    n = 64
    R = np.repeat(np.eye(3)[None], n, 0)
    centres = np.tile(np.array([[-30.0, 0.0, 600.0], [30.0, 0.0, 600.0]]), (n, 1, 1))
    ref = (np.eye(3), centres.mean(1).mean(0))
    data = {
        "pairs": rng.integers(0, 255, (n, 2, H, W)).astype(np.uint8),
        "F": rng.normal(0, 1, (n, 2, 4)),
        "P": pose_terms(R, centres, ref),
        "Y": rng.normal(0, 0.2, (n, 2, 2)),
        "w": np.ones(n),
    }
    img, extra, _, _ = netfit.rows(data)
    model, scaling = netfit.trained(data, steps=30)  # batch norms with running statistics, in eval mode
    net = EyeNet(netfit.folded(model), scaling | {"pose_ref": {"R": ref[0].tolist(), "p": ref[1].tolist()}})
    ours = net.directions(data["pairs"], data["F"], R, centres)
    scaled = extra.copy()
    scaled[:, :-1] = (scaled[:, :-1] - np.array(scaling["mean"])) / np.array(scaling["sd"])
    with torch.no_grad():
        theirs = model(torch.from_numpy(img), torch.from_numpy(scaled.astype(np.float32))).numpy()
    assert np.allclose(ours, mirror_directions(theirs.reshape(n, 2, 2)), atol=1e-4)
    assert inputs(data["F"], data["P"]).shape == (n, 2, 11)
