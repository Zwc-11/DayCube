"""The replay of a scan's track (``ingest.splat.replay``): the depth it carries in from the keyframes past the track's reach, which samples other
photographs confirm and which they do not, what moves as pieces beside the still world, its pages and mattes, and how it is made once, again for another track, and never at a track's cost. The scene is
``test_splat``'s: a checkered ground and a wall under a plain sky; the track is its keyframes."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ingest import forget, holds
from ingest.api import videos
from ingest.phone.importer import import_phone
from ingest.splat import dataset, replay
from ingest.splat.run import write_scene
from ingest.time import instant
from ingest.vault import Vault, read_json, read_lines
from ingest.videoscan import track, trackjob
from test_splat import make_model_capture

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

REACH_M = 6.0  # the test track's: its wall is past it


def scan(vault: Vault, tmp_path: Path, mover: bool = False, refined: bool | None = True) -> Path:
    """A scan whose track is its own keyframes, cut at ``REACH_M``; with ``mover``, a block of the third frame's ground moves, and one of the wall past the reach. ``refined``: what the
    frames say of their cameras; None, nothing, as a track of before replays."""
    import_phone(vault, [make_model_capture(tmp_path / "drop" / "walk")], transcribe=False, say=lambda _: None)
    moment = next(vault.root.glob("*/moments/mo_scan_*"))
    said = moment / "capture" / "capture.json"
    said.write_text(json.dumps(json.loads(said.read_text()) | {"reach_m": REACH_M}))
    world, out = track.read_world(moment / "capture"), moment / "track"
    out.mkdir()
    height, width = world.depth.shape[1:]
    dataset.extract(moment / "video.mp4", np.arange(len(world.t)), out / "all", (width * 2, height * 2))
    frames = []
    for n, (t, K, c2w, depth) in enumerate(zip(world.t, world.K, world.c2w, world.depth, strict=True)):
        key, moving = f"f{n:06d}", np.zeros(depth.shape, np.uint8)
        moving[height * 3 // 4 :, : width // 2] = moving[: height // 4, : width // 4] = mover and n == 2
        (out / "all" / f"{n:05d}.jpg").rename(out / f"{key}.jpg")
        (out / f"{key}.f16").write_bytes(np.where(depth > REACH_M, 0, depth).astype("<f2").tobytes())
        (out / f"{key}.u8").write_bytes(moving.tobytes())
        size = (width * 2, height * 2), (width, height)
        frame = track.entry(key, n, 10, True, np.diag([2, 2, 1]) @ K, c2w, *size, bool(refined)) | {"t": float(t)}
        if refined is None:
            del frame["refined"]
        frames.append(frame)
    (out / "frames.json").write_text(
        json.dumps({"version": 1, "stage": "track", "fps": 10, "history_s": 3.0, "frames": frames})
    )
    return moment


def frames_of(moment: Path) -> list[dict]:
    return read_json(moment / "track/frames.json")["frames"]


def grids(moment: Path) -> tuple[np.ndarray, ...]:
    frames = frames_of(moment)
    size = replay.grid_size(frames[0]["image"]["w"], frames[0]["image"]["h"])
    return replay.grids(moment, frames, replay.keyframes(moment, size), lambda: None)


def test_the_depth_past_the_tracks_reach_is_the_keyframes_and_says_so(vault: Vault, tmp_path: Path) -> None:
    moment = scan(vault, tmp_path)
    depth, flags, flat, own = grids(moment)
    assert not flat.any() and not own.any()
    size = (depth.shape[2], depth.shape[1])
    true = replay.nearest(track.read_world(moment / "capture").depth, size)
    past = true > REACH_M
    assert 0.02 < past.mean() < 0.9 and (depth > 0).all()
    assert np.median(np.abs(depth[past] - true[past]) / true[past]) < 0.02
    assert (((flags & replay.MEASURED) > 0) == ((true > replay.NEAR_M) & ~past)).all()
    assert not (flags[past] & replay.CONFIRMED).any()


def test_other_photographs_confirm_what_stands_still_and_not_what_moves(vault: Vault, tmp_path: Path) -> None:
    moment = scan(vault, tmp_path, mover=True)
    depth, flags, flat, own = grids(moment)
    measured, confirmed, loose, behind = (
        (flags & bit) > 0 for bit in (replay.MEASURED, replay.CONFIRMED, replay.MOVER, replay.BEHIND)
    )
    assert confirmed[measured].mean() > 0.6 and not confirmed[loose | behind].any()
    assert not (loose | behind)[[0, 1, 3]].any()
    assert behind[2, -5, 10] and own[2, -5, 10] and flat[2, -5, 10] > 0  # the ground's block is a piece
    assert loose[2, 5, 5] and flat[2, 5, 5] == 0  # the wall's has no depth to have a plane from
    assert (depth[2] > 0).all()


def test_a_depth_that_the_others_see_through_is_not_confirmed(vault: Vault, tmp_path: Path) -> None:
    moment = scan(vault, tmp_path)
    frames = frames_of(moment)
    file = moment / "track" / frames[2]["depth"]["file"]
    near = np.fromfile(file, "<f2")
    before = grids(moment)[1]
    file.write_bytes(np.where(near > 0, near * 0.6, 0).astype("<f2").tobytes())
    after = grids(moment)[1]
    share = lambda flags: (flags[2] & replay.CONFIRMED > 0).mean()  # noqa: E731
    assert share(before) > 0.1 and share(after) < 0.25 * share(before)


def test_unknown_depth_takes_its_neighbours_and_nothing_known_changes() -> None:
    depth = np.zeros((5, 5), np.float32)
    assert (replay.spread(depth) == 0).all()
    depth[2, :2] = [3, 5]
    filled = replay.spread(depth)
    assert (filled[2, :2] == [3, 5]).all() and (filled > 0).all() and filled.max() <= 5 and filled.min() >= 3


@pytest.mark.parametrize("size", [(480, 640), (640, 360), (842, 304), (640, 640)])
def test_the_grid_has_the_pictures_shape(size: tuple[int, int]) -> None:
    columns, rows = replay.grid_size(*size)
    assert max(columns, rows) == replay.GRID and abs(columns / rows - size[0] / size[1]) < 0.02 * size[0] / size[1]


def test_a_page_holds_each_depth_to_a_millimetre_and_the_pieces_beside_it(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    depth, flat = rng.uniform(0.3, 60, (2, 10, 12, 9)).astype(np.float32)
    flat[:, :3] = 0
    flags = rng.integers(0, 8, depth.shape).astype(np.uint8)
    replay.write_page(tmp_path / "page.png", depth, flags, flat)
    wide, tall = 2 * replay.COLUMNS * 9, 3 * 12
    assert dataset.png_size(tmp_path / "page.png") == (wide, tall)
    rgb = dataset.read_picture(tmp_path / "page.png", (wide, tall)).astype(int)
    row, column = divmod(9, replay.COLUMNS)  # the tenth frame
    for beside, metres, blue in ((0, depth[9], flags[9]), (9, flat[9], replay.MOVER * (flat[9] > 0))):
        tile = rgb[12 * row :, 18 * column + beside :][:12, :9]
        assert np.abs((tile[..., 0] * 256 + tile[..., 1]) / 1000 - metres).max() <= 0.0011
        assert (tile[..., 2] == blue).all()


def test_a_track_gets_one_replay_and_another_track_another(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment, lines = scan(vault, tmp_path), []
    monkeypatch.setattr(replay, "PAGE_PX", 400)  # two rows of tiles to a page
    entry = replay.make(vault, moment, lines.append)
    assert entry is not None and read_json(moment / "scene.json")["replay"] == entry
    raw = (moment / "track/frames.json").read_bytes()
    assert entry["track"] == hashlib.sha256(raw).hexdigest()[:32]
    assert entry["frames"] == len(frames_of(moment)) and len(entry["pages"]) == -(
        -entry["frames"] // (entry["rows"] * entry["columns"])
    )
    assert all((moment / page).is_file() for page in entry["pages"])
    picture = frames_of(moment)[0]["image"]
    mattes = sorted((moment / entry["mattes"]).iterdir())
    assert [m.name for m in mattes] == [f"{n:06d}.png" for n in range(entry["frames"])]
    assert dataset.png_size(mattes[0]) == (picture["w"], picture["h"])
    assert sum(line.startswith("Replay for") for line in lines) == 1
    with monkeypatch.context() as same:
        same.setattr(replay, "build", lambda *_: pytest.fail("made twice"))
        assert replay.make(vault, moment, lines.append) == entry
    (moment / "track/frames.json").write_bytes(raw + b"\n")
    again = replay.make(vault, moment, lines.append)
    assert again is not None and again["track"] != entry["track"]
    folders = [p.name for p in (moment / "replay").iterdir() if p.is_dir()]
    assert folders == [again["pages"][0].split("/")[1]]


def test_the_one_before_goes_after_the_new_one_is_listed(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = scan(vault, tmp_path)
    first = replay.make(vault, moment)
    frames = moment / "track/frames.json"
    frames.write_bytes(frames.read_bytes() + b"\n")
    with monkeypatch.context() as crash:
        crash.setattr("ingest.splat.run.write_scene", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            replay.make(vault, moment)
    assert read_json(moment / "scene.json")["replay"] == first and all((moment / p).is_file() for p in first["pages"])
    second = replay.make(vault, moment)
    assert [p.name for p in (moment / "replay").iterdir()] == [second["pages"][0].split("/")[1]]


def test_one_that_cannot_be_made_is_said_once_and_the_scan_is_as_it_was(vault: Vault, tmp_path: Path) -> None:
    moment, lines = scan(vault, tmp_path), []
    (moment / "track" / frames_of(moment)[1]["depth"]["file"]).unlink()
    before = read_json(moment / "scene.json")
    for _ in range(2):  # not tried again for this track, at each opening of the scan
        assert replay.make(vault, moment, lines.append) is None and len(lines) == 1
    assert "its Live is as it was" in lines[0]
    after = read_json(moment / "scene.json")
    assert after.pop("replay") == {"track": replay.read_track(moment)[1], "failed": True} and after == before
    assert not [p for p in (moment / "replay").rglob("*") if p.is_file()]
    shutil.rmtree(moment / "track")
    assert replay.make(vault, moment, lines.append) is None and len(lines) == 1


def test_a_track_of_before_replays_has_none(
    vault: Vault, client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    moment = scan(vault, tmp_path, refined=None)
    before = read_json(moment / "scene.json")
    assert not replay.wanted(moment) and replay.make(vault, moment) is None
    ask = {"url": f"/moment/{moment.name}/replay", "params": {"date": moment.parent.parent.name}, "headers": auth}
    assert client.post(**ask).status_code == 409 and read_json(moment / "scene.json") == before


def test_a_track_whose_cameras_could_not_be_put_right_has_one(vault: Vault, tmp_path: Path) -> None:
    moment = scan(vault, tmp_path, refined=False)
    assert not any(frame["refined"] for frame in frames_of(moment))
    entry = replay.make(vault, moment)
    assert entry is not None and entry["pages"] and read_json(moment / "scene.json")["replay"] == entry


def test_it_gives_way_between_two_frames_and_leaves_nothing(vault: Vault, tmp_path: Path) -> None:
    moment, told = scan(vault, tmp_path), []
    with pytest.raises(track.Stopped):
        replay.make(vault, moment, step=lambda *k: told.append(k), stopped=lambda: len(told) >= 5)
    assert len(told) == 5 and "replay" not in read_json(moment / "scene.json")
    assert not list((moment / "replay").iterdir())
    assert replay.make(vault, moment, step=lambda *k: told.append(k))
    count = len(frames_of(moment))
    assert told[-1] == (count, count) and all(a <= b for (a, _), (b, _) in zip(told[5:], told[6:], strict=False))


def test_a_long_track_is_worked_on_in_stretches_that_change_nothing(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = np.arange(944) / 10
    parts = replay.stretches(t, 32)
    assert [(a, b) for _, a, b, _ in parts] == [(a, min(a + 128, 944)) for a in range(0, 944, 128)]
    assert all(t[a] - t[first] >= 1.4 or first == 0 for first, a, _, _ in parts)
    assert all(t[last - 1] - t[b - 1] >= 1.4 or last == 944 for _, _, b, last in parts)
    assert max(last - first for first, _, _, last in parts) <= 128 + 32
    moment = scan(vault, tmp_path, mover=True)
    whole = replay.build(moment)
    monkeypatch.setattr(replay, "PAGE_PX", 150)  # a page a row of four
    monkeypatch.setattr(replay, "STRETCH", 1)
    cut = replay.build(moment)

    def tile(e: dict, k: int) -> np.ndarray:
        page = moment / e["pages"][k // (e["columns"] * e["rows"])]
        row, column = divmod(k % (e["columns"] * e["rows"]), e["columns"])
        picture = dataset.read_picture(page, dataset.png_size(page))
        return picture[row * e["height"] :, 2 * column * e["width"] :][: e["height"], : 2 * e["width"]]

    for k in range(whole["frames"]):
        assert (tile(whole, k) == tile(cut, k)).all(), k
        a, b = (moment / e["mattes"] / f"{k:06d}.png" for e in (whole, cut))
        assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("name", ["O'Brien", "[2] 100% é", "a %03d b"])
def test_any_folder_name_will_do(vault: Vault, tmp_path: Path, name: str) -> None:
    moment = tmp_path / name / "moment"
    shutil.copytree(scan(vault, tmp_path), moment)
    entry = replay.build(moment)
    assert len(list((moment / entry["mattes"]).iterdir())) == entry["frames"]
    assert all((moment / page).stat().st_size > 1000 for page in entry["pages"])


@pytest.mark.parametrize("after_s", [0.0, 0.3, 1.0])
def test_a_recording_deleted_while_its_replay_is_made_is_gone(vault: Vault, tmp_path: Path, after_s: float) -> None:
    moment, ended = scan(vault, tmp_path), []
    meta = read_json(moment / "meta.json")
    t0 = instant(meta["t0"])
    begun = threading.Event()

    def slowly(done: int, total: int) -> None:
        begun.set()
        time.sleep(0.05)

    def work() -> None:
        try:
            ended.append(replay.make(vault, moment, step=slowly))
        except holds.Deleted as gone:
            ended.append(str(gone))

    thread = threading.Thread(target=work)
    thread.start()
    assert begun.wait(20)
    time.sleep(after_s)
    span = (t0 - timedelta(seconds=1), t0 + timedelta(seconds=meta["duration_s"] + 1))
    done = forget.forget(vault, moment.parent.parent.name, span)
    thread.join(20)
    assert done["removed"]["recordings"] == 1 and "left" not in done and not moment.exists()
    assert ended == [holds.DELETED]


def test_a_track_whose_replay_gave_way_goes_on_with_the_replay(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moment = scan(vault, tmp_path)
    day, told = moment.parent.parent.name, []
    entry = {"frames": trackjob.FRAMES, "fps": 10, "count": 5, "movers_share": 0.0, "seconds": 2.0, "device": "cpu"}

    def make(*_: object) -> dict:
        assert not told, "the track is made once"
        write_scene(vault, moment, entry, "track")
        return {"day": day, "moment": moment.name, "windows": 1} | entry

    monkeypatch.setattr(trackjob, "make", make)
    step = lambda *said: told.append(said)  # noqa: E731
    with pytest.raises(videos.Preempted):
        videos.tracked(vault, None, day, moment.name, step, lambda: len(told) >= 3, 0)
    assert "replay" not in read_json(moment / "scene.json") and not (vault.root / videos.SCANS).exists()
    assert videos.tracked(vault, None, day, moment.name, step, lambda: False, 1)["count"] == 5
    count = len(frames_of(moment))
    assert told[-1] == (videos.REPLAYING, count, count) and read_json(moment / "scene.json")["replay"]["pages"]
    assert [line["status"] for line in read_lines(vault.root / videos.SCANS)] == ["complete"]


def test_an_old_track_is_given_one_when_the_viewer_asks(
    vault: Vault, client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    moment = scan(vault, tmp_path)
    ask = {"url": f"/moment/{moment.name}/replay", "params": {"date": moment.parent.parent.name}}
    assert client.post(**ask).status_code == 401
    entry = client.post(**ask, headers=auth).json()["replay"]
    assert client.get(f"/moment/{moment.name}", params=ask["params"]).json()["scene"]["replay"] == entry
    at = f"/vault/{moment.parent.parent.name}/moments/{moment.name}"
    shown = client.get(f"{at}/{entry['pages'][0]}")
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/png"
    shutil.rmtree(moment / "track")
    assert client.post(**ask, headers=auth).status_code == 409
    assert client.post("/moment/mo_none/replay", params=ask["params"], headers=auth).status_code == 404
