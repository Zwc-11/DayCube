# ruff: noqa: F811  (``walked`` is a fixture of ``test_movers``)
"""The track's frames in a video scan's training set (``splat.dense``, ``splat.run``): which are taken, their pictures and cameras, what
is held out and what may not stand beside it, the starting points two pictures agree on, the set without a track byte for byte as it
was, a set Brush fails on, and the training again of a splat trained on the keyframes alone. The scan is the hall of ``moving_room``
(every picture carries its own number); Brush is a stand-in script; no model runs."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
from conftest import DAY
from ingest.splat import dataset, dense, export
from ingest.splat import run as splat
from ingest.vault import Vault, read_json
from ingest.videoscan import original, settle, track, trackjob
from ingest.videoscan.join import lift
from ingest.videoscan.live import thin
from test_movers import Hall, walked  # noqa: F401

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
MOMENT = "mo_scan_hall"
FPS = 10  # the track's: ``track.LIVE_FPS``, the hall's own rate
QUIET = lambda _: None  # noqa: E731


def say_put_right(folder: Path, right: object) -> None:
    """The track in ``folder`` with ``right(number)`` as each frame's ``refined`` (None: the frame does not say)."""
    index = json.loads((folder / "frames.json").read_text())
    for f in index["frames"]:
        f.pop("refined", None)
        if (said := right(f["index"])) is not None:  # type: ignore[operator]
            f["refined"] = said
    (folder / "frames.json").write_text(json.dumps(index))


@pytest.fixture(scope="module")
def tracked(walked: Hall, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The hall's track at 10 frames a second, its frames matched to the keyframes."""
    out = tmp_path_factory.mktemp("dense") / "track"
    track.build(walked.folder / "capture", walked.folder / "walk.mp4", out, see=walked.models.see, fps=FPS, say=QUIET)
    say_put_right(
        out, lambda n: True
    )  # their cameras were matched to the keyframes (the stand-in model knows them; here it says so)
    return out


def built(walk: Hall, out: Path) -> tuple[dict, int]:
    """The keyframes' own training set of the hall in ``out``, as the training makes it, and Brush's ``--eval-split-every`` for it."""
    report = dataset.build(walk.folder / "capture", out, video=walk.folder / "capture" / "rgb.mp4", say=QUIET)
    return report, splat.eval_every(report["frames"])


def frames_of(out: Path, name: str = "transforms.json") -> list[dict]:
    return json.loads((out / name).read_text())["frames"]


def files_of(out: Path) -> dict[str, str]:
    """Every file under ``out`` with its content's hash."""
    return {
        p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob("*") if p.is_file()
    }


@pytest.fixture(scope="module")
def made(walked: Hall, tracked: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, int]:
    out = tmp_path_factory.mktemp("set") / "train"
    _, every = built(walked, out)
    added = dense.add(out, walked.folder / "capture", walked.folder / "walk.mp4", tracked, every, QUIET)
    assert added is not None
    return out, added, every


# Which frames.


def test_a_set_has_100_to_200_pictures_by_the_videos_length() -> None:
    assert [dense.wanted(s) for s in (5, 20, 23.5, 30, 40, 300)] == [100, 100, 118, 150, 200, 200]
    assert dense.PER_S * 2 == track.LIVE_FPS  # each window has two of the track's frames to choose from


def test_the_sharpest_allowed_frame_of_every_window_without_a_keyframe_is_taken() -> None:
    sharp = np.array([5, 9, 1, 2, 8, 3, 4, 7, 6, 6.0])
    allowed = np.ones(10, bool)
    assert dense.pick(sharp, allowed, 10, np.zeros(0), 5).tolist() == [1, 3, 4, 7, 8]
    # a keyframe is its window's picture
    assert dense.pick(sharp, allowed, 10, np.array([0.1, 0.45]), 5).tolist() == [3, 7, 8]
    # keyframes closer together than the windows: no more than ``target`` in all
    assert len(dense.pick(sharp, allowed, 10, np.array([0.0, 0.05, 0.1, 0.15]), 5)) == 1


def test_what_the_windows_cannot_give_is_made_up_from_the_frames_left_the_farthest_in_time_first() -> None:
    sharp, allowed = np.array([5, 9, 1, 2, 8, 3, 4, 7, 6, 6.0]), np.ones(10, bool)
    allowed[[7, 8, 9]] = (
        False  # the last window has none to give: 0, 2 and 5 are left, each a frame from a picture of the set
    )
    assert dense.pick(sharp, allowed, 10, np.zeros(0), 5).tolist() == [0, 1, 3, 4, 6]  # 0 is the sharpest of them
    # Ten windows of 4 frames, of which only the third may give one beside the keyframes' three.
    sharp, allowed = np.ones(40), np.zeros(40, bool)
    allowed[[1, 2, 3, 8, 9, 10, 11]] = True
    sharp[8], sharp[11], sharp[2] = 4, 2, 3
    keys = np.array([0.0, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9])
    assert dense.pick(sharp, allowed, 10, keys, 10).tolist() == [
        3,
        8,
        11,
    ]  # 3 frames from the others; 2 is sharper and nearer
    assert dense.pick(sharp, allowed, 10, np.append(keys, 3.0), 10).tolist() == [8, 11]  # of two as far, the sharper
    allowed[:] = False
    allowed[[2, 3]] = True
    assert dense.pick(sharp, allowed, 10, keys, 10).tolist() == [2, 3]  # and never one that is not allowed


def test_a_picture_that_is_the_one_before_it_again_is_not_another_picture(tmp_path: Path) -> None:
    frames = hall.make_room(12).frames
    hall.encode(frames, tmp_path / "ten.mp4")
    sharp, fresh = dense.score(tmp_path / "ten.mp4", 20)  # a video of 10 a second read at 20
    assert len(sharp) == 24 and fresh.tolist() == [True, False] * 12
    assert np.allclose(sharp[::2], sharp[1::2])
    blurred = frames.copy()
    blurred[5] = np.mean([np.roll(frames[5], k, 1) for k in range(-6, 7)], 0).astype(np.uint8)
    hall.encode(blurred, tmp_path / "blurred.mp4")
    assert dense.score(tmp_path / "blurred.mp4", 10)[0].argmin() == 5


def test_no_frame_within_the_gap_of_a_held_out_second_is_clear_of_it() -> None:
    t = np.arange(20) / 10
    assert np.flatnonzero(~dense.clear_of(t, np.array([1.0]), 0.5)).tolist() == list(range(5, 16))
    assert dense.clear_of(t, np.zeros(0)).all()


# The set.


def test_the_set_holds_out_the_keyframes_brush_would_and_trains_on_no_frame_near_them(
    made: tuple[Path, dict, int],
    walked: Hall,
) -> None:
    out, added, every = made
    keys = [f"images/{k:05d}.jpg" for k in range(len(walked.keys))]
    trained, held = frames_of(out), frames_of(out, dataset.HELD_OUT)
    assert [f["file_path"] for f in held] == keys[
        ::every
    ]  # what ``--eval-split-every`` holds out of the keyframes alone
    of_track = [f for f in trained if "track" in f]
    assert [f["file_path"] for f in trained if "frame" in f] == [k for i, k in enumerate(keys) if i % every]
    assert len(of_track) == added["frames"] > len(keys) and added["trained"] == len(trained)
    assert added["held_out"] == len(held) and added["heldout_gap_s"] == dense.HELD_GAP_S
    first = walked.world.t[0]
    held_t = walked.world.t[::every]
    times = np.array([f["track"] / FPS for f in of_track])
    assert np.abs(times[:, None] - held_t[None]).min() > dense.HELD_GAP_S
    assert np.allclose([f["t"] + first for f in of_track], times, atol=1e-3)  # on the keyframes' own clock
    assert not set((times * FPS).round().astype(int)) & set(walked.keys.tolist())  # a keyframe is not in it twice


def test_a_track_frames_picture_is_the_videos_at_exactly_its_time_and_its_camera_is_the_true_one(
    made: tuple[Path, dict, int],
    walked: Hall,
) -> None:
    out, _, _ = made
    of_track = [f for f in frames_of(out) if "track" in f]
    size = (of_track[0]["w"], of_track[0]["h"])
    assert size == hall.SIZE  # the training's size (here the video's own), not the track's JPEGs'
    pictures = np.stack([dataset.read_picture(out / f["file_path"], size) for f in of_track])
    assert hall.read_number(pictures).tolist() == [f["track"] for f in of_track]
    for f in of_track:
        assert (f["fl_x"], f["cx"], f["cy"]) == pytest.approx((hall.FOCAL, size[0] / 2, size[1] / 2), rel=1e-3)
    held = frames_of(out, dataset.HELD_OUT)[0]
    assert (held["cx"], held["cy"]) == pytest.approx(
        (size[0] / 2, size[1] / 2), abs=0.02
    )  # the keyframes' too, Brush's way
    # The set's world is the scan's: a rigid move of the hall's. Between two track frames the camera turned and went as it did there.
    a, b = of_track[3], of_track[-3]
    moved = np.linalg.inv(np.array(a["transform_matrix"])) @ np.array(b["transform_matrix"])
    true = np.linalg.inv(walked.room.c2w[a["track"]]) @ walked.room.c2w[b["track"]]
    true = dataset.MIRROR @ true @ dataset.MIRROR
    assert np.allclose(moved[:3, :3], true[:3, :3], atol=0.03) and np.allclose(moved[:3, 3], true[:3, 3], atol=0.15)


def test_the_walker_is_masked_out_of_the_track_frames_they_are_in(made: tuple[Path, dict, int], walked: Hall) -> None:
    out, added, _ = made
    of_track = [f for f in frames_of(out) if "track" in f]
    masks = {p.stem for p in (out / dataset.MASKS).glob(f"{dense.STEM}*.png")}
    assert len(masks) == added["masks"]["pictures"] > 0
    left = []
    for f in of_track:
        walker = walked.room.what[f["track"]] == hall.WALKER
        if walker.sum() < 60 or Path(f["file_path"]).stem not in masks:  # few pixels of them at the edge
            continue
        mask = dataset.read_picture(out / dataset.MASKS / f"{Path(f['file_path']).stem}.png", (f["w"], f["h"]))[..., 0]
        learned = mask[2::4, 2::4] > 127  # at the maps' size
        left.append(float((learned & walker).sum() / walker.sum()))
    assert len(left) > 5 and np.median(left) < 0.2  # little of the walker is learned from (0.11 when this was written)


def test_the_starting_points_lie_on_the_halls_surfaces(made: tuple[Path, dict, int], walked: Hall) -> None:
    out, added, _ = made
    ply, sky = export.read_ply(out / "init.ply"), export.read_ply(out / "sky.ply")
    assert len(ply) == added["init"]["points"] + len(sky)
    xyz = np.stack([ply["x"], ply["y"], ply["z"]], 1)[: added["init"]["points"]]
    # the scan's world to the hall's, by the first keyframe's camera
    to_hall = walked.room.c2w[walked.keys[0]] @ np.linalg.inv(walked.world.c2w[0])
    p = xyz @ to_hall[:3, :3].T + to_hall[:3, 3]
    box = np.maximum(hall.STILL_BOX[0] - p, p - hall.STILL_BOX[1]).max(1)
    off = np.min([np.abs(p[:, 1]), np.abs(p[:, 0] - hall.LEFT), np.abs(p[:, 0] - hall.RIGHT), np.abs(p[:, 2] - hall.END),
                  np.abs(box)], 0)  # fmt: skip
    assert np.quantile(off, 0.95) < 0.12
    assert added["init"]["from_points"] <= added["init"]["asked"]


def test_a_surface_that_no_keyframe_confirms_seeds_no_point() -> None:
    room = hall.make_room(30)
    keep = np.arange(0, 30, 3)
    depth = room.depth[keep].astype(np.float32)
    views = dense.Views(depth.copy(), np.tile(room.K, (10, 1, 1)), room.c2w[keep], np.ones(depth.shape, bool))
    colours = np.zeros((*depth.shape, 3), np.uint8)
    for k in (6, 7):  # a patch that flies in front of the wall, in two pictures of one window of the depth model
        views.depth[k, 10:20, 20:40] *= 0.5
        colours[k, 10:20, 20:40] = 255
    points, rgb, asked = dense.fuse(views, 5, colours, 30.0)  # the first five are keyframes
    assert len(points) > 0.6 * asked and not (rgb == 255).any()
    flying = lift(views.depth[6], room.K, room.c2w[keep[6]])[12:18, 22:38].reshape(-1, 3)
    nearest = min(float(np.linalg.norm(points - q, axis=1).min()) for q in flying[::16])
    assert nearest > 0.5


def test_a_thinned_maps_intrinsics_lift_each_sample_to_the_place_its_pixel_shows() -> None:
    room = hall.make_room(1)
    full = room.depth[0].astype(np.float32)
    picture_K = (
        np.diag([hall.MAP_SCALE, 1.25 * hall.MAP_SCALE, 1]) @ room.K
    )  # a picture a quarter taller than its map says
    small = full[::2, ::2]
    maps = (full.shape[1], full.shape[0])
    K = dense.grid_K(picture_K, (hall.SIZE[0], round(1.25 * hall.SIZE[1])), maps, 2)
    assert np.allclose(lift(small, K, room.c2w[0]), lift(full, room.K, room.c2w[0])[::2, ::2], atol=1e-4)
    assert thin(np.zeros((288, 504))).shape == (144, 252)  # the step the track takes of the model's 504 columns: 2


def test_a_frame_whose_depth_disagrees_with_the_keyframe_beside_it_is_left_out(
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
) -> None:
    out, folder = tmp_path / "train", tmp_path / "track"
    _, every = built(walked, out)
    shutil.copytree(tracked, folder)
    index = json.loads((folder / "frames.json").read_text())
    numbers = {f["track"] for f in _add(out, walked, tracked, every)}
    dense.drop(out)
    bad, rng = sorted(numbers)[4], np.random.default_rng(1)  # not off by a scale, which would be put right
    entry = index["frames"][bad]
    depth = np.frombuffer((folder / entry["depth"]["file"]).read_bytes(), "<f2")
    (folder / entry["depth"]["file"]).write_bytes((depth * rng.uniform(0.5, 1.6, len(depth))).astype("<f2").tobytes())
    lines: list[str] = []
    left = {f["track"] for f in _add(out, walked, folder, every, lines.append)}
    assert left == numbers - {bad} and any("1 for their depth" in line for line in lines)


def test_only_the_frames_whose_camera_was_put_right_are_trained_on_each_by_itself(
    walked: Hall, tracked: Path, tmp_path: Path
) -> None:
    out, folder, capture, video = (
        tmp_path / "train",
        tmp_path / "track",
        walked.folder / "capture",
        walked.folder / "walk.mp4",
    )
    _, every = built(walked, out)
    alone = files_of(out)
    numbers = {f["track"] for f in _add(out, walked, tracked, every)}
    dense.drop(out)
    shutil.copytree(tracked, folder)
    rough = set(range(40, 50))
    say_put_right(folder, lambda n: n not in rough)  # a scan that is right in part
    lines: list[str] = []
    added = dense.add(out, capture, video, folder, every, lines.append)
    assert added is not None and added["rough"] == len(rough) and "10 with a rough camera" in lines[-1]
    assert {f["track"] for f in frames_of(out) if "track" in f} == numbers - rough and numbers & rough
    dense.drop(out)
    for said in (False, None):  # none was put right, or a track made before it was said
        say_put_right(folder, lambda n, said=said: said)
        assert dense.add(out, capture, video, folder, every, lines.append) is None
        assert "80 of 80 have a rough camera" in lines[-1] and files_of(out) == alone
    assert dense.add(out, capture, video, folder, every, QUIET, as_laid=True) is not None  # a benchmark's


def test_a_track_frame_has_the_camera_and_the_lens_that_its_track_says(
    made: tuple[Path, dict, int], tracked: Path
) -> None:
    index = json.loads((tracked / "frames.json").read_text())["frames"]
    for f in (f for f in frames_of(made[0]) if "track" in f):
        said = index[f["track"]]
        assert np.allclose(np.array(f["transform_matrix"]) @ dataset.MIRROR, said["c2w"], atol=1e-6)
        assert f["fl_x"] == pytest.approx(said["K"][0][0] * hall.SIZE[0] / said["image"]["w"])


def _add(out: Path, walk: Hall, folder: Path, every: int, say: object = QUIET) -> list[dict]:
    added = dense.add(out, walk.folder / "capture", walk.folder / "walk.mp4", folder, every, say)  # type: ignore[arg-type]
    assert added is not None
    return [f for f in frames_of(out) if "track" in f]


def test_a_set_whose_track_is_dropped_is_the_keyframes_own_byte_for_byte(
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "train"
    _, every = built(walked, out)
    before = files_of(out)
    dense.drop(out)
    assert files_of(out) == before  # nothing to drop
    _add(out, walked, tracked, every)
    assert files_of(out) != before
    dense.drop(out)
    assert files_of(out) == before


# The training.


def hall_world(vault: Vault, walk: Hall, folder: Path | None) -> Path:
    """The hall as a scan moment of the vault, with its preview, its kept video and, given its ``folder``, its track."""
    moment = vault.day_path(DAY) / "moments" / MOMENT
    shutil.copytree(walk.folder / "capture", moment / "capture")
    original.keep(moment, walk.folder / "walk.mp4")
    (moment / "scene.json").write_text(json.dumps({"kind": "camera-path", "splat": {"status": "lidar"}}))
    if folder is not None:
        give_track(moment, folder)
    return moment


def give_track(moment: Path, folder: Path) -> None:
    shutil.copytree(folder, moment / trackjob.FOLDER)
    scene = read_json(moment / "scene.json") | {"track": {"frames": trackjob.FRAMES, "fps": FPS}}
    (moment / "scene.json").write_text(json.dumps(scene))


def keeping_brush(folder: Path, *, fails_on_track: bool = False) -> Path:
    """A stand-in for Brush that keeps a copy of the set it was given (``set/`` beside the export; ``refused/`` for one with track
    frames where it ``fails_on_track`` before its first evaluation), writes the held-out pictures' renders as Brush does (each the
    picture itself with 10 levels added, and white where its mask leaves it out) and exports one splat."""
    folder.mkdir(exist_ok=True)
    script = folder / "keeping_brush.py"
    script.write_text(
        "import json, pathlib, shutil, sys, numpy as np\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "data, out = pathlib.Path(args[0]), pathlib.Path(args[args.index('--export-path') + 1])\n"
        "steps, every = (int(args[args.index(f) + 1]) for f in ('--total-steps', '--eval-split-every'))\n"
        "work = out.parent\n"
        f"refuse = {fails_on_track!r} and any((data / 'images').glob('track_*'))\n"
        "shutil.rmtree(work / ('refused' if refuse else 'set'), ignore_errors=True)\n"
        "shutil.copytree(data, work / ('refused' if refuse else 'set'))\n"
        "if refuse:\n"
        "    print('Out of memory', flush=True)\n"
        "    sys.exit(101)\n"
        "(work / 'argv.json').write_text(json.dumps(args))\n"
        "frames = json.loads((data / 'transforms.json').read_text())['frames']\n"
        "val = data / 'transforms_val.json'\n"
        "held = json.loads(val.read_text())['frames'] if val.is_file() else frames[::every]\n"
        "for step in (steps // 2, steps):\n"
        "    (out / f'eval_{step}').mkdir()\n"
        "    for f in held:\n"
        "        p = data / f['file_path']\n"
        "        x = np.asarray(Image.open(p)).astype(int)\n"
        "        x = np.where(x > 127, x - 10, x + 10)\n"
        "        m = data / 'masks' / f'{p.stem}.png'\n"
        "        if m.is_file(): x[np.asarray(Image.open(m)) == 0] = 255\n"
        "        Image.fromarray(x.astype(np.uint8)).save(out / f'eval_{step}' / f'{p.stem}.png')\n"
        "print(f'Loaded dataset with {len(frames)} training, {len(held)} eval views', flush=True)\n"
        "print(f'Eval iter {steps}: PSNR 23.0, ssim 0.80', flush=True)\n"
        "f = ['x','y','z','scale_0','scale_1','scale_2','opacity','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2']\n"
        "d = np.zeros(1, dtype=[(k, '<f4') for k in f]); d['rot_0'] = 1; d['opacity'] = 3; d['x'] = 2.5\n"
        "for k in ('scale_0', 'scale_1', 'scale_2'): d[k] = -4\n"
        "h = 'ply\\nformat binary_little_endian 1.0\\nelement vertex 1\\n' + ''.join(f'property float {k}\\n' for k in f)\n"
        "(out / args[args.index('--export-name') + 1]).write_bytes((h + 'end_header\\n').encode() + d.tobytes())\n"
    )
    launcher = folder / "keeping_brush"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(0o755)
    return launcher


def train(vault: Vault, say: object = QUIET) -> dict:
    return splat.train_video(vault, DAY, MOMENT, step=lambda *a: None, stopped=lambda: False, say=say)  # type: ignore[arg-type]


def work_of(vault: Vault) -> Path:
    return vault.root / "derived" / "splat" / DAY / MOMENT


def test_without_a_track_brush_is_given_the_keyframes_own_set_byte_for_byte(
    vault: Vault,
    walked: Hall,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = hall_world(vault, walked, None)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(keeping_brush(tmp_path / "tools")))
    train(vault)
    capture = moment / "capture"
    report = dataset.build(capture, tmp_path / "alone", target=1260, video=capture / "rgb.mp4", say=QUIET)
    assert files_of(work_of(vault) / "set") == files_of(tmp_path / "alone")
    args = json.loads((work_of(vault) / "argv.json").read_text())
    every = splat.eval_every(report["frames"])
    assert args[args.index("--total-steps") + 1] == str(splat.VIDEO_STEPS)
    assert args[args.index("--eval-split-every") + 1] == str(every)
    training = read_json(moment / "scene.json")["splat"]["training"]
    assert training["track_frames"] == 0 and training["track_tried"] is False and training["heldout_gap_s"] is None
    t = walked.world.t
    trained = np.array([x for k, x in enumerate(t) if k % every])
    nearest = [np.abs(trained - x).min() for x in t[::every]]
    assert training["heldout_nearest_s"] == pytest.approx(np.median(nearest), abs=2e-3)


def test_a_moment_with_its_track_is_trained_on_it_and_says_how(
    vault: Vault,
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = hall_world(vault, walked, tracked)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(keeping_brush(tmp_path / "tools")))
    lines: list[str] = []
    train(vault, lines.append)
    given = work_of(vault) / "set"
    of_track = [f for f in frames_of(given) if "track" in f]
    entry = read_json(moment / "scene.json")["splat"]
    training = entry["training"]
    assert training["track_frames"] == len(of_track) > 0 and training["track_tried"] is True
    assert training["heldout_gap_s"] == dense.HELD_GAP_S and training["heldout_nearest_s"] > 0
    assert training["held_out_frames"] == len(frames_of(given, dataset.HELD_OUT))
    assert training["masked"] is True and training["imagined_views"] == 0
    assert any(line.startswith("Track: ") for line in lines)
    assert read_json(work_of(vault) / "dataset.json")["track"]["frames"] == len(of_track)
    # Brush's score counts every pixel, ours the ones no mask leaves out: off by 10 levels there, whatever is under the masks.
    assert training["psnr_db"] == 23.0
    assert training["psnr_people_free_db"] == pytest.approx(20 * np.log10(255 / 10), abs=0.3)
    kept = [p.name for p in (work_of(vault) / "export").glob("eval_*")]
    assert kept == [f"eval_{training['steps']}"]  # the last evaluation's renders alone
    assert not splat.train_again(moment)


def test_a_set_that_brush_fails_on_early_is_trained_on_the_keyframes_alone(
    vault: Vault,
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = hall_world(vault, walked, tracked)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(keeping_brush(tmp_path / "tools", fails_on_track=True)))
    train(vault)
    work = work_of(vault)
    assert any((work / "refused" / "images").glob("track_*")) and (work / "brush-track.log").is_file()
    dataset.build(moment / "capture", tmp_path / "alone", target=1260, video=moment / "capture" / "rgb.mp4", say=QUIET)
    assert files_of(work / "set") == files_of(tmp_path / "alone")
    training = read_json(moment / "scene.json")["splat"]["training"]
    assert training["track_frames"] == 0 and training["track_tried"] is True and training["masked"] is True
    assert not splat.train_again(moment)  # it had its try


def test_a_track_that_cannot_be_read_does_not_stop_the_training(
    vault: Vault,
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = hall_world(vault, walked, tracked)
    for path in (moment / trackjob.FOLDER).glob("*.f16"):
        path.write_bytes(b"")
    monkeypatch.setenv("DAYCUBE_BRUSH", str(keeping_brush(tmp_path / "tools")))
    lines: list[str] = []
    train(vault, lines.append)
    entry = read_json(moment / "scene.json")["splat"]
    assert entry["status"] == "trained" and entry["training"]["track_frames"] == 0
    assert any(line.startswith("The track is not trained on (") for line in lines)
    assert not any((work_of(vault) / "set" / "images").glob("track_*"))


def test_a_splat_trained_on_the_keyframes_alone_is_trained_again_once_when_its_track_is_there(
    vault: Vault,
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = hall_world(vault, walked, None)
    monkeypatch.setenv("DAYCUBE_BRUSH", str(keeping_brush(tmp_path / "tools")))
    train(vault)
    assert not splat.sparse(moment) and not splat.train_again(moment)  # no track
    give_track(moment, tracked)
    assert splat.sparse(moment) and splat.train_again(moment)
    train(vault)
    assert not splat.sparse(moment) and not splat.train_again(moment)
    scene = read_json(moment / "scene.json")
    del scene["splat"]["training"]["track_tried"]  # a splat trained before the track's frames were
    (moment / "scene.json").write_text(json.dumps(scene))
    assert splat.train_again(moment)
    say_put_right(moment / trackjob.FOLDER, lambda n: False)  # no frame of it can be trained on
    assert not splat.train_again(moment)
    say_put_right(moment / trackjob.FOLDER, lambda n: n > 60)
    assert splat.train_again(moment)
    original.find(moment).unlink()  # type: ignore[union-attr]  # its video is gone: nothing to take the pictures from
    assert not splat.train_again(moment)


def test_the_steps_are_125_passes_over_each_picture_within_brushs_own_bounds() -> None:
    assert [splat.video_steps(n) for n in (6, 57, 120, 140, 200, 400)] == [
        15_000,
        15_000,
        15_000,
        17_500,
        25_000,
        30_000,
    ]
    plan = splat.video_tuning(57, 960, 160)
    assert plan.steps == 20_000 and plan.growth_stop_iter == 10_000
    assert plan.eval_every_n_frames == splat.video_tuning(57, 960).eval_every_n_frames  # the same keyframes held out


# With painted views, and the splats a track frame saw.


def test_painted_views_beside_track_frames_leave_the_held_out_keyframes_and_are_dropped_first(
    walked: Hall,
    tracked: Path,
    tmp_path: Path,
) -> None:
    from test_imagined_training import painted_layer

    out = tmp_path / "train"
    _, every = built(walked, out)
    alone = files_of(out)
    _add(out, walked, tracked, every)
    dense_set = files_of(out)
    held = frames_of(out, dataset.HELD_OUT)
    added = dataset.add_imagined(out, painted_layer(tmp_path / "moment"), every, QUIET)
    assert added is not None and added["views"] > 0 and added["held_out"] == len(held)
    assert frames_of(out, dataset.HELD_OUT) == held
    dataset.drop_imagined(out)
    assert files_of(out) == dense_set
    dataset.drop_imagined(out)
    assert files_of(out) == dense_set  # nothing painted left to drop: the track's frames stay
    dense.drop(out)
    assert files_of(out) == alone


def test_a_splat_that_a_track_frame_saw_is_real(made: tuple[Path, dict, int], walked: Hall, tracked: Path) -> None:
    out, added, _ = made
    capture = walked.folder / "capture"
    keys = export.real_frames(
        out, capture, masked=True
    )  # the keyframes, as before: a track frame has no map in the capture
    assert len(keys) == len(walked.keys)
    seen = dense.seen_by(out, tracked, dense.map_size(capture), dataset.reach(capture), masked=True)
    assert len(seen) == added["frames"]
    k = next(
        i for i, f in enumerate(f for f in frames_of(out) if "track" in f) if f["track"] > 60
    )  # the walker is gone
    number = [f["track"] for f in frames_of(out) if "track" in f][k]
    index = json.loads((tracked / "frames.json").read_text())["frames"][number]
    depth, _ = dense.read(tracked).maps(number)
    K = dense.grid_K(np.array(index["K"]), (index["image"]["w"], index["image"]["h"]), dense.map_size(capture), 1)
    points = lift(depth, K, np.array(index["c2w"]))
    sure = (depth > 0) & settle.smooth_maps({"depth": [depth]})[0]
    assert export.real(points[sure], [seen[k]], 0.10).mean() > 0.95
    nearer = lift(depth * 0.5, K, np.array(index["c2w"]))[sure]
    assert export.real(nearer, [seen[k]], 0.10).mean() < 0.05
