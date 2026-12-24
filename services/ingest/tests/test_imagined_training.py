"""A scan's world trained with what was imagined (``splat.dataset.add_imagined``, ``splat.run``, ``splat.export``): the painted
views in Brush's set with only real frames held out, the splats no real frame saw written apart, the scene's entry, a set Brush
fails on, the training again of a splat trained before the views were kept, and the painting going before the training. Brush is
a stand-in script that places its splats where a test asks; no model runs."""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import DAY
from fastapi.testclient import TestClient
from ingest.api import videos
from ingest.api.jobs import Jobs
from ingest.imagined import Preempted, lift
from ingest.splat import dataset, export
from ingest.splat import run as splat
from ingest.vault import Vault, read_json
from PIL import Image
from test_splat import make_model_capture
from test_splat_job import MOMENT, MOMENT_URL, Models, picky_brush, video_world, wait_until

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
VIEWS, VIEW_SIZE = 20, (64, 36)  # painted views of the stand-in layer, and their size
KEYFRAMES = 18  # ``make_model_capture``'s keyframes
EVERY = splat.eval_every(KEYFRAMES)  # Brush holds out the frames whose index is a multiple of this
SHARE = 0.6  # the stand-in layer's painted share
# Where the stand-in Brush puts its splats, in the walk's world (``test_splat``: the camera walks along -z from the origin at
# 1.2 m a second, looking the way it walks, 1.4 m over the ground, with a wall at x = 2 m):
SEEN = (0.0, -1.4, -6.2)  # the ground 5 m ahead of keyframe 1, which trains: real
SKY = (0.0, 10.0, -60.0)  # over the ground ahead, past the reach, where no keyframe has a depth: real (it saw the ray)
HELD = (0.0, -1.4, -4.5)  # the ground 4.5 m ahead of keyframe 0, which is held out, too near keyframe 1's feet: real
BEHIND = (0.0, -1.4, 5.0)  # the ground behind the walk's start, which no keyframe looks at: imagined
MIRROR = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL's camera axes to OpenCV's, and back


def painted_layer(moment: Path, *, convention: str = dataset.CONVENTION) -> Path:
    """``moment``'s imagined layer as ``lift.write`` leaves it: ``VIEWS`` painted views (each a picture of one colour, the left half
    painted), cameras behind and over the walk's start looking along it, a few points and ``imagined.json``."""
    layer = moment / lift.FOLDER
    views = layer / lift.VIEWS
    views.mkdir(parents=True)
    (w, h), mask = VIEW_SIZE, np.zeros(VIEW_SIZE[::-1], bool)
    mask[:, : w // 2] = True
    c2w = np.tile(MIRROR, (VIEWS, 1, 1))  # OpenCV's axes, looking along -z of the world as the walk does
    c2w[:, :3, 3] = [[0.0, 1.0, 3.0 - 0.2 * k] for k in range(VIEWS)]
    for k in range(VIEWS):
        Image.new("RGB", VIEW_SIZE, (10 * k, 100, 100)).save(views / f"{k:05d}.jpg")
        dataset.write_mask(views / f"{k:05d}.png", ~mask)
    cameras = {"size": [w, h], "K": [[40.0, 0, w / 2], [0, 40.0, h / 2], [0, 0, 1]], "c2w": c2w.tolist(),
               "t": np.linspace(0, KEYFRAMES - 1, VIEWS).tolist(), "convention": convention}  # fmt: skip
    (views / "cameras.json").write_text(json.dumps(cameras))
    points = np.zeros(5, lift.RECORD)
    points["xyz"], points["rgb"] = [[0.0, -1.4, 2.0 + k] for k in range(5)], (250, 120, 20)
    (layer / "points.bin").write_bytes(points.tobytes())
    info = {"model": "m", "sampler": "rcm", "steps": 4, "seconds": 9.0, "painted_share": SHARE, "views": VIEWS}
    (layer / "imagined.json").write_text(json.dumps(info))
    return layer


def placing_brush(folder: Path, centres: list[tuple[float, float, float]]) -> Path:
    """A stand-in for Brush that keeps the set it was given (its ``transforms.json`` and ``transforms_val.json`` frames, as
    ``seen.json`` beside its export), says it read them as Brush does, and exports a splat at each of ``centres``."""
    script = folder / "placing_brush.py"
    script.write_text(
        "import json, pathlib, sys, numpy as np\n"
        "args = sys.argv[1:]\n"
        "data, out = pathlib.Path(args[0]), pathlib.Path(args[args.index('--export-path') + 1])\n"
        "seen = {n: json.loads((data / n).read_text())['frames'] for n in ('transforms.json', 'transforms_val.json')\n"
        "        if (data / n).is_file()}\n"
        "(out / 'seen.json').write_text(json.dumps(seen))\n"
        "held = len(seen.get('transforms_val.json', []))\n"
        "print(f\"Loaded dataset with {len(seen['transforms.json'])} training, {held} eval views\", flush=True)\n"
        "print('Eval iter 15000: PSNR 25.0, ssim 0.80', flush=True)\n"
        "f = ['x','y','z','scale_0','scale_1','scale_2','opacity','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2']\n"
        f"c = np.array({centres!r}, np.float32)\n"
        "d = np.zeros(len(c), dtype=[(k, '<f4') for k in f]); d['rot_0'] = 1; d['opacity'] = 3\n"
        "d['x'], d['y'], d['z'] = c.T\n"
        "for k in ('scale_0', 'scale_1', 'scale_2'): d[k] = -4\n"
        "h = f'ply\\nformat binary_little_endian 1.0\\nelement vertex {len(c)}\\n' + ''.join(f'property float {k}\\n' for k in f)\n"
        "(out / args[args.index('--export-name') + 1]).write_bytes((h + 'end_header\\n').encode() + d.tobytes())\n"
    )
    launcher = folder / "placing_brush"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(0o755)
    return launcher


@pytest.fixture(autouse=True)
def trained_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Painted views are not trained on by default (``splat.TRAIN_ON_IMAGINED``): these tests are of a training that is told to."""
    monkeypatch.setattr(splat, "TRAIN_ON_IMAGINED", True)


@pytest.fixture
def placed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(placing_brush(tmp_path / "tools", [SEEN, SKY, HELD, BEHIND])))
    return tmp_path / "tools"


def train(vault: Vault) -> dict:
    return splat.train_video(vault, DAY, MOMENT, step=lambda *a: None, stopped=lambda: False, say=lambda _: None)


def brush_split(out: Path, every: int) -> tuple[list[str], list[str]]:
    """Brush 0.3.0's split of the set ``out`` into the pictures it trains on and those it holds out, as its source has it
    (``crates/brush-dataset/src/formats/nerfstudio.rs:233-272``): with a ``transforms_val.json``, that file's frames are held
    out and every frame of ``transforms.json`` is trained on; without, the frames of ``transforms.json`` whose index is a
    multiple of ``--eval-split-every`` are held out."""
    frames = [f["file_path"] for f in json.loads((out / "transforms.json").read_text())["frames"]]
    if (out / dataset.HELD_OUT).is_file():
        return frames, [f["file_path"] for f in json.loads((out / dataset.HELD_OUT).read_text())["frames"]]
    return [p for i, p in enumerate(frames) if i % every], [p for i, p in enumerate(frames) if i % every == 0]


# The training set.


def test_the_painted_views_join_the_set_with_their_masks_and_only_the_real_frames_brush_held_out_are_held_out(
    tmp_path: Path,
) -> None:
    out = tmp_path / "train"
    dataset.build(make_model_capture(tmp_path / "walk"), out, target=100, long_side=320, say=lambda _: None)
    plain_train, plain_held = brush_split(out, EVERY)
    built = (out / "transforms.json").read_bytes(), (out / "init.ply").read_bytes()
    layer = painted_layer(tmp_path / "mo")
    lines: list[str] = []
    added = dataset.add_imagined(out, layer, EVERY, say=lines.append)
    kept = KEYFRAMES - len(plain_held)
    assert added == {"views": kept, "of": VIEWS, "held_out": len(plain_held), "points": 5}  # one painted a real one
    trains, held = brush_split(out, EVERY)
    assert held == plain_held  # the same real frames held out as without painted views: the score means what it meant
    painted = [p for p in trains if Path(p).stem.startswith(dataset.IMAGINED)]
    assert trains == plain_train + painted and len(painted) == kept
    frames = json.loads((out / "transforms.json").read_text())["frames"]
    picks = sorted(int(Path(p).stem.removeprefix(dataset.IMAGINED)) for p in painted)
    assert picks[0] == 0 and picks[-1] == VIEWS - 1  # spread through the whole clip
    cameras = json.loads((layer / lift.VIEWS / "cameras.json").read_text())
    for frame in (f for f in frames if f.get("imagined")):
        k = int(Path(frame["file_path"]).stem.removeprefix(dataset.IMAGINED))
        assert (frame["w"], frame["h"], frame["fl_x"], frame["cx"]) == (64, 36, 40.0, 32.0)  # its own intrinsics
        assert np.allclose(frame["transform_matrix"], cameras["c2w"][k] @ MIRROR) and frame["t"] == cameras["t"][k]
        stem = Path(frame["file_path"]).stem
        assert (out / "masks" / f"{stem}.png").read_bytes() == (layer / lift.VIEWS / f"{k:05d}.png").read_bytes()
        assert (out / "images" / f"{stem}.jpg").read_bytes() == (layer / lift.VIEWS / f"{k:05d}.jpg").read_bytes()
    init = export.read_ply(out / "init.ply")
    assert len(init) == len(export.read_ply(out / f"init.ply{dataset.REAL}")) + 5
    assert np.allclose(np.stack([init["x"], init["y"], init["z"]], 1)[-5:], [[0.0, -1.4, 2.0 + k] for k in range(5)])
    assert [f["file_path"] for f in dataset.real_frames(out)] == [f"images/{k:05d}.jpg" for k in range(KEYFRAMES)]
    assert len(dataset.real_frames(out, held_out=False)) == kept
    assert lines == [f"Painted views: {kept} of {VIEWS} trained on beside {kept} real frames, 4 real frames held out, "
                     "5 starting points"]  # fmt: skip
    dataset.drop_imagined(out)  # the set ``build`` wrote, again
    assert ((out / "transforms.json").read_bytes(), (out / "init.ply").read_bytes()) == built
    assert not (out / dataset.HELD_OUT).exists() and not list(out.rglob(f"{dataset.IMAGINED}*"))


def test_cameras_are_read_only_with_the_token_opencv_and_a_layer_without_views_or_it_adds_nothing(
    tmp_path: Path,
) -> None:
    c2w = np.eye(4)
    c2w[:3, 3] = [1, 2, 3]
    cameras = {"c2w": [c2w.tolist()], "convention": "opencv"}
    assert np.allclose(dataset.imagined_cameras(cameras)[0], c2w @ MIRROR)  # turned to the set's OpenGL axes
    for said in ("OpenCV", "opengl", "c2w: OpenCV camera axes (x right, y down, z forward)", None):
        with pytest.raises(ValueError, match=re.escape(f"convention is {said!r}, not 'opencv'")):
            dataset.imagined_cameras(cameras | {"convention": said})
    out = tmp_path / "train"
    dataset.build(make_model_capture(tmp_path / "walk"), out, target=100, long_side=320, say=lambda _: None)
    lines: list[str] = []
    assert dataset.add_imagined(out, painted_layer(tmp_path / "a", convention="y up"), EVERY, say=lines.append) is None
    assert dataset.add_imagined(out, tmp_path / "b", EVERY, say=lines.append) is None  # painted before views were kept
    assert len(lines) == 2 and all(line.startswith("The painted views are not trained on") for line in lines)
    assert not (out / dataset.HELD_OUT).exists()


# Which splats are imagined.


def test_a_centre_is_real_where_a_frame_saw_it_at_its_trusted_depth_or_past_the_reach_and_imagined_elsewhere() -> None:
    w, h = 40, 30
    depth = np.full((h, w), 5000, np.uint16)  # a wall 5 m ahead
    trusted = np.ones((h, w), bool)
    trusted[:, :5], depth[:, :5] = False, 50_000  # the sky, at the left: an untrusted depth past the reach
    trusted[:, 5:10] = False  # a silhouette: the wall's depth, not trusted
    trusted[:, 10:13], depth[:, 10:13] = False, 0  # no depth at all
    left = np.zeros((h, w), bool)
    left[:5, 30:] = True  # a mover the training's mask left out
    K, reach = np.array([20.0, 20.0, 19.5, 14.5]), 13.5
    ahead = export.Frame(np.eye(4), K, depth, trusted, left, reach)  # at the origin, looking along -z
    back = export.Frame(np.diag([-1.0, 1.0, -1.0, 1.0]), K, depth, trusted, None, reach)  # the same, looking along +z
    centres = np.array([
        [0, 0, -5], [0, 0, -4.6],  # on the wall; nearer by 8%, within the capture's bound
        [0, 0, -6], [0, 0, -3],  # behind the wall by 20%; in front of it, in the space the frame looks through
        [0, 0, 5], [100, 0, -5],  # behind the camera; out of the picture
        [-52.5, 0, -60], [-8.75, 0, -10],  # on the sky's pixels beyond the sky's depth, and nearer than it
        [3.875, 3.125, -5],  # on the wall where the mover was left out
        [-6.25, 0, -10], [-12.5, 0, -20],  # behind the silhouette: within the reach, and past it (its depth is not)
        [-4.25, 0, -10], [-8.5, 0, -20],  # where there is no depth: within the reach, and past it
    ], float)  # fmt: skip
    real = [True, True, False, False, False, False, True, False, False, False, False, False, True]
    assert export.real(centres, [ahead], 0.1).tolist() == real
    assert export.real(centres, [ahead._replace(left_out=None)], 0.1)[-1]  # a frame that left nothing out saw it
    assert export.real(centres, [ahead, back], 0.1).tolist() == [r or k == 4 for k, r in enumerate(real)]  # any frame


def test_the_splats_no_real_frame_saw_are_written_apart_and_a_training_without_painted_views_writes_one_file(
    tmp_path: Path,
) -> None:
    fields = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
              "f_dc_0", "f_dc_1", "f_dc_2"]  # fmt: skip
    data = np.zeros(4, dtype=[(f, "<f4") for f in fields])
    data["x"], data["rot_0"], data["opacity"] = np.arange(4), 1.0, 5.0
    data["scale_0"] = data["scale_1"] = data["scale_2"] = np.log(0.02)
    ply = tmp_path / "splat.ply"
    properties = "".join(f"property float {f}\n" for f in fields)
    ply.write_bytes(f"ply\nformat binary_little_endian 1.0\nelement vertex 4\n{properties}end_header\n".encode())
    ply.write_bytes(ply.read_bytes() + data.tobytes())
    one = export.splat_from_gaussians(ply, tmp_path / "plain.splat")
    assert one["splats"] == 4 and "imagined" not in one
    two = export.splat_from_gaussians(ply, tmp_path / "scene.splat", imagined=tmp_path / "imagined.splat",
                                      real=lambda p: p[:, 0] < 2)  # fmt: skip
    real, made = (np.frombuffer((tmp_path / n).read_bytes(), export.RECORD) for n in ("scene.splat", "imagined.splat"))
    assert sorted(real["position"][:, 0]) == [0, 1] and sorted(made["position"][:, 0]) == [2, 3]
    assert two["splats"] == 2 and two["imagined"] == {"splats": 2, "bytes": 64} and two["trained"] == 4
    none = export.splat_from_gaussians(ply, tmp_path / "all.splat", imagined=tmp_path / "no.splat", real=lambda p: p[:, 0] < 9)  # fmt: skip
    assert none["splats"] == 4 and "imagined" not in none and not (tmp_path / "no.splat").exists()  # none imagined


# The training.


def test_painted_views_are_not_trained_on_by_default(
    vault: Vault, tmp_path: Path, placed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()  # the constant as it is shipped ...
    monkeypatch.setenv(
        "DAYCUBE_BRUSH", str(placing_brush(tmp_path / "tools", [SEEN, BEHIND]))
    )  # ... and the stand-in again
    assert splat.TRAIN_ON_IMAGINED is False
    moment = video_world(vault, tmp_path)
    painted_layer(moment)
    train(vault)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["training"]["imagined_views"] == 0 and "imagined" not in entry and entry["splats"] == 2
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    assert list(read_json(work / "export" / "seen.json")) == ["transforms.json"]  # the keyframes, split by Brush itself
    del entry["training"]["imagined_views"]  # as a splat trained before there were painted views
    (moment / "scene.json").write_text(json.dumps(read_json(moment / "scene.json") | {"splat": entry}))
    assert not splat.unimagined(moment) and not splat.train_again(moment)  # nothing to train again for


def test_a_training_with_painted_views_holds_out_real_frames_and_writes_the_imagined_splat_and_its_entry(
    vault: Vault, tmp_path: Path, placed: Path, client: TestClient
) -> None:
    moment = video_world(vault, tmp_path)
    painted_layer(moment)
    train(vault)
    work = vault.root / "derived" / "splat" / DAY / MOMENT
    seen = json.loads((work / "export" / "seen.json").read_text())
    held = seen[dataset.HELD_OUT]
    assert [f["file_path"] for f in held] == [f"images/{k:05d}.jpg" for k in range(0, KEYFRAMES, EVERY)]
    assert not any(f.get("imagined") for f in held)  # the held-out score is the real frames' alone
    views = sum(bool(f.get("imagined")) for f in seen["transforms.json"])
    assert views == KEYFRAMES - len(held) == len(seen["transforms.json"]) - views
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["imagined"] == {"file": splat.IMAGINED, "splats": 1, "share": SHARE, "views": views,
                                 "painter": {"sampler": "rcm", "steps": 4}}  # fmt: skip
    assert entry["training"]["imagined_views"] == views and entry["training"]["held_out_frames"] == len(held)
    assert entry["splats"] == 3  # the ground ahead (one seen by a held-out frame alone) and the sky
    made = np.frombuffer((moment / splat.IMAGINED).read_bytes(), export.RECORD)
    assert np.allclose(made["position"], [BEHIND])
    got = client.get(MOMENT_URL, params={"date": DAY}).json()["scene"]["splat"]["imagined"]
    assert got == entry["imagined"]
    served = client.get(f"/vault/{DAY}/moments/{MOMENT}/{got['file']}")
    assert (served.status_code, served.headers["content-type"]) == (200, "application/octet-stream")
    assert len(served.content) == 32
    assert not splat.train_again(moment)
    shutil.rmtree(moment / lift.FOLDER)  # the layer gone: trained as before, with nothing imagined
    train(vault)
    entry = read_json(moment / "scene.json")["splat"]
    assert "imagined" not in entry and entry["training"]["imagined_views"] == 0 and entry["splats"] == 4
    assert not (moment / splat.IMAGINED).exists()
    assert dataset.HELD_OUT not in read_json(work / "export" / "seen.json")  # Brush's own split, as today


def test_a_training_whose_splats_are_all_real_writes_no_imagined_file_or_entry_and_no_depth_maps_no_painted_views(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    painted_layer(moment)
    (moment / "splat").mkdir(exist_ok=True)
    (moment / splat.IMAGINED).write_bytes(bytes(32))  # a last training's
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(placing_brush(tmp_path / "tools", [SEEN, SKY])))
    train(vault)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["training"]["imagined_views"] > 0 and entry["splats"] == 2  # with them, and nothing imagined
    assert "imagined" not in entry and not (moment / splat.IMAGINED).exists()
    lines: list[str] = []
    monkeypatch.setattr(export, "measured", lambda train, capture: [])  # no real frame with a depth map to split by
    splat.train_video(vault, DAY, MOMENT, step=lambda *a: None, stopped=lambda: False, say=lines.append)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["training"]["imagined_views"] == 0 and "imagined" not in entry
    assert "The painted views are not trained on: no real frame has a depth map to tell what is real" in lines


def test_a_set_with_painted_views_that_brush_fails_on_early_is_trained_without_masks_or_painted_views(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = video_world(vault, tmp_path)
    painted_layer(moment)
    (tmp_path / "tools").mkdir()
    monkeypatch.setenv("DAYCUBE_BRUSH", str(picky_brush(tmp_path / "tools")))  # fails on masks, before evaluating
    train(vault)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["status"] == "trained" and entry["training"]["imagined_views"] == 0 and "imagined" not in entry
    assert entry["training"]["masked"] is False  # a capture without movers: its masks were the painted views' alone
    out = vault.root / "derived" / "splat" / DAY / MOMENT / "train"
    frames = json.loads((out / "transforms.json").read_text())["frames"]
    assert len(frames) == KEYFRAMES and not (out / dataset.HELD_OUT).exists()  # the set ``build`` wrote


def test_a_splat_trained_before_its_moments_painted_views_were_kept_is_trained_again_once(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = vault.day_path(DAY) / "moments" / "mo_scan_a"  # a scan, as the API's start finds them
    shutil.copytree(make_model_capture(tmp_path / "walk"), moment / "capture")
    (moment / "splat").mkdir()
    (moment / "splat" / "scene.splat").write_bytes(bytes(32))
    (moment / "scene.json").write_text(json.dumps({"kind": "camera-path"}))
    training = {"trainer": "Brush 0.3.0", "masked": False, "masked_share": 0.0}  # people-free: not stale for its people

    def trained(**more: object) -> None:
        entry = {"status": "trained", "trained": "splat/scene.splat", "training": training | more}
        (moment / "scene.json").write_text(json.dumps(read_json(moment / "scene.json") | {"splat": entry}))

    trained()
    assert not splat.unimagined(moment) and not splat.train_again(moment)  # no painted views
    painted_layer(moment)
    assert splat.unimagined(moment) and splat.train_again(moment) and not splat.stale(moment)
    monkeypatch.setenv("DAYCUBE_SPLAT_TRAIN", "1")
    asked: list[str] = []
    monkeypatch.setattr(videos, "trained", lambda vault, device, day, name, *a: asked.append(name) or {})
    jobs = Jobs()
    (again,) = videos.retrain_later(vault, jobs, Models())
    wait_until(lambda: (jobs.get(again) or {})["status"] == "complete")
    assert asked == [moment.name]
    trained(imagined_views=0)  # trained since: said, even where it had none
    assert not splat.unimagined(moment) and videos.retrain_later(vault, Jobs(), Models()) == []
    trained()
    entry = read_json(moment / "scene.json")
    (moment / "scene.json").write_text(json.dumps(entry | {"splat": entry["splat"] | {"status": "failed"}}))
    assert not splat.train_again(moment)  # a try that failed is not made again at a start
    shutil.rmtree(moment / lift.FOLDER / lift.VIEWS)  # a layer painted before the views were kept
    assert not splat.unimagined(moment)


def test_a_painting_that_gives_way_to_a_video_still_goes_before_its_moments_training() -> None:
    jobs, order, begun = Jobs(), [], threading.Event()

    def paints(step: Callable, stopped: Callable[[], bool], preempted: int) -> dict:
        order.append(f"paint {preempted}")
        begun.set()
        if preempted == 0:
            wait_until(stopped)
            raise Preempted
        return {}

    jobs.admit_imagine(DAY, MOMENT, paints)
    assert begun.wait(10)
    training = jobs.admit_splat(DAY, MOMENT, lambda *a: order.append("splat") or {})
    jobs.admit_video(lambda job_id, step: order.append("video") or {}, Path("."), time.monotonic())
    wait_until(lambda: (jobs.get(training) or {})["status"] == "complete")
    assert order == ["paint 0", "video", "paint 1", "splat"]
