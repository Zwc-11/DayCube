"""``videoscan.people`` (what a person model finds, joined to the free-space test's movers) and the person model's
worker (``items.poses``), with a stand-in for the model: the hall of ``moving_room``, where the stand-in is told which
pixels are people (it has no weights and no package; no real model runs in the suite).

The hall has a walker who crosses it (a mover) and a box that stays (the "still" person: not a mover, but a person)."""

from __future__ import annotations

import json
import shutil
import sys
import types
from collections.abc import Callable
from pathlib import Path

import moving_room as hall
import numpy as np
import pytest
from ingest.items import poses
from ingest.splat import dataset
from ingest.videoscan import movers, people, run, track
from ingest.videoscan.live import LIVE_DEPTH_W
from test_movers import FALSE_STILL, Hall, rates, walked  # noqa: F401

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")

MODEL, VERSION, SCORE = "stand-in-seg", "9.9", 0.3  # what the stand-in says it is


class Segmenter:
    """The person model as it would answer if it knew the world: the pixels of the hall's frames that show something of
    ``who`` (``moving_room``'s ``WALKER`` and ``STILL``), in frames ``sees`` says it looks at, at the pictures' own size.
    It reads which frame a picture is from the blocks ``moving_room.number`` wrote in it. ``asked`` holds the frame numbers
    of each request; after ``fails_after`` requests it raises."""

    def __init__(
        self, room: hall.Room, who: tuple[int, ...] = (hall.WALKER,), sees: Callable[[int], bool] = lambda k: True,
        fails_after: int | None = None,
    ) -> None:  # fmt: skip
        self.room, self.who, self.sees, self.fails_after = room, who, sees, fails_after
        self.asked: list[np.ndarray] = []

    def person(self, k: int) -> np.ndarray:
        """Where the people are in frame ``k``, at the models' map size."""
        return np.isin(self.room.what[k], self.who) & self.sees(k)

    def expected(self, k: int) -> np.ndarray:
        """What ``people.find`` should make of frame ``k`` at the map's size: the people, grown."""
        return movers.grow(self.person(k), movers.band(self.room.what.shape[2], people.PEOPLE_GROW))

    def __call__(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        ks = hall.read_number(pictures)
        self.asked.append(ks)
        if self.fails_after is not None and len(self.asked) > self.fails_after:
            raise RuntimeError("The person model failed: the stand-in was told to stop")
        side = pictures.shape[1] // self.room.what.shape[1]
        masks = np.stack([np.kron(self.person(k), np.ones((side, side), np.uint8)) for k in ks])
        return {"masks": masks, "model": np.array(MODEL), "version": np.array(VERSION), "score": np.array(SCORE)}


def convert(walk: Hall, folder: Path, find_people: people.Find | None, lines: list[str] | None = None) -> dict:
    """The capture of the hall's video, made as ``walked``'s was (the same stand-in depth models, with their noise, so the
    free-space masks are the same) but with ``find_people``; its ``capture.json``."""
    models = hall.Models(walk.room)
    return run.convert(
        walk.folder / "walk.mp4", folder / "capture", see=models.see, metric=models.metric,
        say=(lambda _: None) if lines is None else lines.append, find_people=find_people,
    )  # fmt: skip


def masks_of(folder: Path) -> np.ndarray:
    return track.read_world(folder / "capture").moving


def pixels(masks: list[np.ndarray] | np.ndarray) -> int:
    return sum(int(np.count_nonzero(m)) for m in masks)


# ---------------------------------------------------------------- the union in a capture


def test_the_movers_of_a_capture_are_the_free_space_test_and_the_people_joined(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    free = np.stack(walked.world.moving)  # the capture made without a person model
    # The model looks at the walker in the keyframes whose frame number is even, and at nobody in the others.
    seg = Segmenter(walked.room, sees=lambda k: k % 2 == 0)
    meta = convert(walked, tmp_path, seg)
    found = np.stack([seg.expected(k) for k in walked.keys])
    got = masks_of(tmp_path)
    assert (got == (free | found)).all()  # the union, pixel for pixel
    only_people = found & ~free
    assert only_people.sum() > 0  # people the free-space test did not find (the walker at the ends of their crossing)
    assert (free & ~found).sum() > 0  # and what the person model did not find, the free-space test did
    assert meta["movers_share"] == pytest.approx(movers.share(list(got)), abs=1e-4)  # the share is the union's
    assert meta["movers_share"] > movers.share(list(free))
    assert meta["people_share"] == pytest.approx(movers.share(list(found)), abs=1e-4)  # and this is the model's alone


def test_every_pixel_of_a_person_is_a_mover_in_every_keyframe_the_free_space_test_missed_some_of(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    seg = Segmenter(walked.room)  # the walker, wherever they are
    convert(walked, tmp_path, seg)
    got = masks_of(tmp_path)
    walker = np.stack([walked.room.what[k] == hall.WALKER for k in walked.keys])
    free = np.stack(walked.world.moving)
    have = walker.any((1, 2))
    assert have.sum() >= 3
    assert (got & walker).sum() == walker.sum()  # all of them
    assert (free & walker).sum() < walker.sum()  # where the free-space test alone found 0.97 of them (test_movers)
    assert (got[~have] == free[~have]).all()  # a keyframe with no person in it is as the free-space test made it


def test_a_person_who_stands_still_is_a_mover_once_the_person_model_sees_them(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    free = np.stack(walked.world.moving)
    still = np.stack([walked.room.what[k] == hall.STILL for k in walked.keys])
    left_be = rates(free, walked.room.what[walked.keys], walked.room.depth[walked.keys])[2]
    assert left_be < FALSE_STILL  # the free-space test leaves them be (their silhouette's halo aside): they were there
    seg = Segmenter(walked.room, who=(hall.STILL,))
    meta = convert(walked, tmp_path, seg)
    got = masks_of(tmp_path)
    assert (got & still).sum() == still.sum()  # and now every pixel of them is out of the memory
    assert (got & ~still & ~free).sum() <= pixels([movers.grow(m, 1) & ~m for m in still])  # only a rim more
    assert meta["people_share"] > 0 and meta["movers_share"] > movers.share(list(free))


def test_a_person_model_that_finds_nobody_leaves_the_free_space_masks_as_they_were(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    meta = convert(walked, tmp_path, Segmenter(walked.room, who=()))
    assert (masks_of(tmp_path) == np.stack(walked.world.moving)).all()
    assert meta["people_share"] == 0.0 and meta["people"]["model"] == MODEL  # it ran, and found nobody
    assert meta["movers_share"] == walked.meta["movers_share"]


def test_without_a_person_model_the_capture_has_the_free_space_masks_and_says_so(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    meta = convert(walked, tmp_path, None, lines)
    assert (masks_of(tmp_path) == np.stack(walked.world.moving)).all()
    assert meta["people"] is None and meta["people_share"] is None
    assert not [line for line in lines if line.startswith("people:")]  # none was asked for: nothing to say


@pytest.mark.parametrize("how", ["raises", "wrong count"])
def test_a_person_model_that_fails_costs_the_scan_one_line_and_nothing_else(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
    how: str,
) -> None:
    seg = Segmenter(walked.room, fails_after=1 if how == "raises" else None)
    if how == "wrong count":
        good = seg

        def seg(pictures: np.ndarray) -> dict[str, np.ndarray]:  # type: ignore[no-redef]
            return good(pictures) | {"masks": good(pictures)["masks"][:-1]}

    lines: list[str] = []
    meta = convert(walked, tmp_path, seg, lines)
    assert (
        masks_of(tmp_path) == np.stack(walked.world.moving)
    ).all()  # none of it is kept, not even the first window's
    assert meta["people"] is None and meta["people_share"] is None
    said = [line for line in lines if line.startswith("people:")]
    assert len(said) == 1 and "free-space masks alone" in said[0]
    assert meta["keyframes"] == len(walked.keys)  # the capture is whole


def test_a_missing_model_is_a_failed_request_with_the_reason_in_the_line(walked: Hall, tmp_path: Path) -> None:  # noqa: F811
    def nothing(pictures: np.ndarray) -> dict[str, np.ndarray]:
        raise RuntimeError("The person model failed: FileNotFoundError: the person model's weights are not on this PC")

    lines: list[str] = []
    meta = convert(walked, tmp_path, nothing, lines)
    assert meta["people"] is None
    assert any("weights are not on this PC" in line for line in lines if line.startswith("people:"))


# ---------------------------------------------------------------- what the capture says


def test_capture_json_names_the_model_and_gives_its_share_beside_the_unions(walked: Hall, tmp_path: Path) -> None:  # noqa: F811
    seg = Segmenter(walked.room, who=(hall.WALKER, hall.STILL))
    meta = convert(walked, tmp_path, seg)
    on_disk = json.loads((tmp_path / "capture" / "capture.json").read_text())
    assert on_disk == meta
    assert list(meta)[-4:] == ["movers_share", "people_share", "people", "seconds"]
    assert meta["people"] == {"model": MODEL, "version": VERSION, "score": SCORE, "grow": people.PEOPLE_GROW}
    found = [seg.expected(k) for k in walked.keys]
    assert meta["people_share"] == round(movers.share(found), 4)
    assert meta["movers_share"] == round(movers.share(list(masks_of(tmp_path))), 4)
    assert meta["people_share"] <= meta["movers_share"] < 1
    again = dataset.read_movers(tmp_path / "capture", list(range(len(walked.keys))), walked.world.depth.shape[1:])
    assert again is not None and (again == masks_of(tmp_path)).all()  # ``movers/`` holds the union


# ---------------------------------------------------------------- the track


def build(walk: Hall, capture: Path, out: Path, find_people: people.Find | None, lines: list[str]) -> dict:
    """The track of ``capture`` with the hall's depth models afresh (their noise is from a generator that moves on with
    each call, so two tracks to compare are made with one each, at the same seed)."""
    models = hall.Models(walk.room)
    return track.build(
        capture, walk.folder / "walk.mp4", out, see=models.see, fps=5, say=lines.append, find_people=find_people
    )  # fmt: skip


def track_masks(out: Path) -> dict[int, np.ndarray]:
    """The mask of each frame of a track, by the frame of the hall (10 a second) it is, at the track's grid."""
    listed = json.loads((out / "frames.json").read_text())["frames"]
    return {
        round(f["t"] * hall.FPS): np.frombuffer((out / f["mask"]["file"]).read_bytes(), np.uint8)
        .reshape(f["mask"]["h"], f["mask"]["w"]).astype(bool)
        for f in listed
    }  # fmt: skip


@pytest.fixture(scope="module")
def peopled(walked: Hall, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Segmenter]:  # noqa: F811
    """A capture of the hall made with a person model that sees the walker and the box that stays."""
    folder = tmp_path_factory.mktemp("peopled")
    seg = Segmenter(walked.room, who=(hall.WALKER, hall.STILL))
    convert(walked, folder, seg)
    return folder / "capture", seg


def test_the_frames_between_the_keyframes_get_the_union_too(
    walked: Hall,  # noqa: F811
    peopled: tuple[Path, Segmenter],
    tmp_path: Path,
) -> None:
    capture, seg = peopled
    lines: list[str] = []
    ask = Segmenter(walked.room, who=(hall.WALKER, hall.STILL))
    out = tmp_path / "track"
    result = build(walked, capture, out, ask, lines)
    masks = track_masks(out)
    free_masks = track_masks_without(walked, capture, tmp_path)
    keys = set(walked.keys.tolist())
    between = [k for k in masks if k not in keys]
    assert len(between) > 20 and ask.asked  # the model was asked for the pictures between the keyframes only
    assert not (set(np.concatenate(ask.asked).tolist()) & keys)
    for k in between:
        person = seg.expected(k)  # at the map's size: the track's grid is the map's here (64 columns, under the limit)
        assert masks[k].shape == person.shape and (masks[k] & person).sum() == person.sum(), k  # every person pixel
        assert (masks[k] >= free_masks[k]).all(), k  # and what the free-space test found
    assert any((masks[k] & ~free_masks[k]).any() for k in between)  # more than it, in some frame
    assert result["movers_share"] > 0 and not [line for line in lines if "people" in line]
    for k in keys & set(masks):  # a keyframe's mask is the capture's: the union already
        assert (masks[k] == masks_of(capture.parent)[int(np.flatnonzero(walked.keys == k)[0])]).all()


def track_masks_without(walk: Hall, capture: Path, tmp_path: Path) -> dict[int, np.ndarray]:
    """The same track made as before the person model: ``find_people`` not given."""
    out = tmp_path / "track-free"
    build(walk, capture, out, None, [])
    return track_masks(out)


def test_a_track_of_a_capture_made_without_the_person_model_does_not_use_one(
    walked: Hall,  # noqa: F811
    tmp_path: Path,
) -> None:
    ask, lines = Segmenter(walked.room), []
    build(walked, walked.folder / "capture", tmp_path / "track", ask, lines)  # ``walked`` has ``people: null``
    assert ask.asked == []  # the track agrees with its keyframes and its memory layer, which had none
    assert sum("without the person model" in line for line in lines) == 1


def test_a_person_model_that_stops_in_the_middle_of_a_track_costs_one_line_and_the_free_space_masks_after(
    walked: Hall,  # noqa: F811
    peopled: tuple[Path, Segmenter],
    tmp_path: Path,
) -> None:
    capture, seg = peopled
    flaky, lines = Segmenter(walked.room, who=(hall.WALKER, hall.STILL), fails_after=2), []
    out = tmp_path / "track"
    result = build(walked, capture, out, flaky, lines)
    assert result["count"] == round(hall.SECONDS * 5)  # whole
    assert sum("people not found" in line for line in lines) == 1
    assert len(flaky.asked) == 3  # the third request failed, and it was not asked again
    masks, free = track_masks(out), track_masks_without(walked, capture, tmp_path)
    first = {int(k) for ks in flaky.asked[:2] for k in ks}
    last = max(masks)
    assert (masks[last] == free[last]).all() and last not in first
    assert all(((masks[k] & seg.expected(k)).sum() == seg.expected(k).sum()) for k in first)


# ---------------------------------------------------------------- the pieces


def test_a_mask_is_fitted_to_a_smaller_map_by_majority_and_a_thin_limb_is_kept() -> None:
    big = np.zeros((20, 30), bool)
    big[:, 12:14] = True  # a limb two pixels wide
    big[4:12, 20:30] = True  # a body
    small = people.fit(big, (10, 15))  # half the size
    assert small[:, 6].all() and small[2:6, 10:15].all() and small.sum() == 10 + 4 * 5
    assert people.fit(big, (20, 30)).tolist() == big.tolist()
    up = people.fit(small, (20, 30))  # larger: each cell takes the pixel at its middle
    assert up.shape == (20, 30) and up[:, 12:14].all() and up[4:12, 20:].all()
    half = np.zeros((4, 4), bool)
    half[:, :1] = True  # a quarter of each 2 x 2 cell: not a majority
    half[:, 1:2] = True  # half of it: is
    assert people.fit(half, (2, 2)).tolist() == [[True, False], [True, False]]


def test_the_rim_of_a_person_is_in_proportion_to_the_maps_width() -> None:
    assert movers.band(LIVE_DEPTH_W, people.PEOPLE_GROW) == people.PEOPLE_GROW
    assert movers.band(378, people.PEOPLE_GROW) == 5  # the map of the 23.5 s walk it was measured on
    assert movers.band(LIVE_DEPTH_W) == movers.MOVER_GROW  # the free-space rim, as it was
    assert (
        people.PEOPLE_GROW > movers.MOVER_GROW
    )  # a person model's tight outline needs more than the free-space test's


def test_people_are_asked_for_a_window_at_a_time_and_each_answer_is_checked(walked: Hall) -> None:  # noqa: F811
    seg = Segmenter(walked.room)
    pictures = np.stack([walked.room.frames[k] for k in range(14)])
    found = people.find(seg, pictures, walked.room.what.shape[1:])
    assert [len(ks) for ks in seg.asked] == [people.BATCH, people.BATCH, 2] and people.BATCH == 6
    assert len(found.masks) == 14 and all(
        m.shape == walked.room.what.shape[1:] and m.dtype == bool for m in found.masks
    )
    assert (found.model, found.version, found.score) == (MODEL, VERSION, SCORE)
    assert found.record() == {"model": MODEL, "version": VERSION, "score": SCORE, "grow": people.PEOPLE_GROW}
    with pytest.raises(RuntimeError, match="answered"):
        people.find(lambda p: {**seg(p), "masks": np.zeros((1, 4, 4), np.uint8)}, pictures, (48, 64))
    with pytest.raises(RuntimeError, match="no pictures"):
        people.find(seg, pictures[:0], (48, 64))
    assert people.union([np.array([[True, False]])], people.Found([np.array([[False, False]])], "m", "v", 0.3))[
        0
    ].tolist() == [[True, False]]


def test_the_constants_say_where_they_come_from() -> None:
    for module, names in ((people, ("PEOPLE_GROW", "FIT_SHARE", "BATCH")), (poses, ("PEOPLE_SCORE", "PEOPLE_BYTES"))):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for name in names:
            before = source.split(f"\n{name} = ")[0].splitlines()[-1]
            assert before.startswith("#"), name  # a comment on the lines above it
    assert (
        0 < poses.PEOPLE_SCORE < 0.5
    )  # lower than the package's default of 0.5: the reason is in the comment above it
    assert people.FIT_SHARE == 0.5


# ---------------------------------------------------------------- the model's worker (items/poses.py)


class Detections:
    def __init__(self, mask: np.ndarray | None) -> None:
        self.mask = mask


class Net:
    """RF-DETR-Seg as ``Persons`` uses it: ``predict(picture, threshold, include_source_image)``."""

    def __init__(self, per_picture: list[np.ndarray | None]) -> None:
        self.per_picture, self.calls = per_picture, []

    def predict(self, picture: np.ndarray, threshold: object, include_source_image: bool) -> Detections:
        self.calls.append((picture.shape, threshold, include_source_image))
        return Detections(self.per_picture[len(self.calls) - 1])


def test_the_worker_unions_the_people_of_each_picture_at_the_pictures_size() -> None:
    a, b = np.zeros((4, 6), bool), np.zeros((4, 6), bool)
    a[:2, :2], b[3, 5] = True, True
    net = Net(
        [np.stack([a, b]), None, np.zeros((0, 4, 6), bool)]
    )  # two people, a picture with none given, and an empty one
    persons = poses.Persons(net, "thresholds")
    got = persons.masks(np.zeros((3, 4, 6, 3), np.uint8))
    assert got.dtype == np.uint8 and got.shape == (3, 4, 6)
    assert got[0].tolist() == (a | b).astype(int).tolist() and not got[1].any() and not got[2].any()
    assert all(call == ((4, 6, 3), "thresholds", False) for call in net.calls)  # one at a time, the source not kept


def test_the_worker_answers_with_the_masks_and_what_made_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "shot.npy"
    np.save(file, np.zeros((1, 4, 6, 3), np.uint8))
    monkeypatch.setattr(poses.importlib.metadata, "version", lambda name: "1.2.3")
    poses.people_answer(poses.Persons(Net([np.ones((1, 4, 6), bool)]), None), file)
    with np.load(file.with_suffix(".npz")) as answer:
        assert answer["masks"].tolist() == np.ones((1, 4, 6), int).tolist()
        assert (str(answer["model"]), str(answer["version"]), float(answer["score"])) == (
            poses.PEOPLE_MODEL, "1.2.3", poses.PEOPLE_SCORE,
        )  # fmt: skip


def test_weights_that_are_not_on_the_pc_are_not_downloaded_by_a_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "rfdetr", None)  # importing the package would fail: it must not be reached
    with pytest.raises(FileNotFoundError, match="not on this PC.*3D from video pack fetches them"):
        poses.load_people("cpu")
    assert poses.people_weights() == tmp_path / f"{poses.PEOPLE_MODEL}.pt" and not list(tmp_path.iterdir())


def test_the_weights_are_kept_beside_the_hugging_face_cache_unless_told_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("RF_HOME", "ROBOFLOW_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "huggingface"))
    assert (
        poses.rf_home() == tmp_path / "huggingface" / "rfdetr"
    )  # one model folder for the app (``Layout::model_cache``)
    monkeypatch.setenv("ROBOFLOW_HOME", str(tmp_path / "alias"))
    assert poses.rf_home() == tmp_path / "alias"
    monkeypatch.setenv("RF_HOME", str(tmp_path / "own"))
    assert poses.rf_home() == tmp_path / "own"  # the package's own variable first, as the package reads them
    monkeypatch.setenv("RF_HOME", "")
    assert poses.rf_home() == tmp_path / "alias"  # empty is unset, as the package reads it


def test_the_licence_notice_names_the_model_its_backbone_and_the_licence(monkeypatch: pytest.MonkeyPatch) -> None:
    dist = types.SimpleNamespace(
        read_text=lambda name: "  Apache License\\n Version 2.0  " if name == "licenses/LICENSE" else None
    )
    monkeypatch.setattr(poses.importlib.metadata, "distribution", lambda name: dist)
    text = poses.notice()
    for words in (
        "RF-DETR-Seg Medium",
        "Roboflow",
        "Apache License, Version 2.0",
        "DINOv2",
        "Meta Platforms",
        "LW-DETR",
    ):
        assert words in text, words
    assert text.rstrip().endswith("Version 2.0")  # the package's own text of the licence, whole, at the end
    assert poses.PEOPLE_MODEL == "rf-detr-seg-medium"
