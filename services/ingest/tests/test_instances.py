"""The person model's instances of every class (``items.poses.Persons``, ``videoscan.people.unpack`` and ``instances``), beside the
union of the people that the movers keep using (``tests/test_people.py`` holds that one)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from ingest.items import poses
from ingest.videoscan import people


class Detections:
    """``supervision.Detections`` as ``Persons.instances`` reads it: ``mask``, ``confidence`` and ``data["class_name"]``."""

    def __init__(
        self, mask: np.ndarray | None, names: list[str] | None = None, score: list[float] | None = None
    ) -> None:
        self.mask = mask
        self.confidence = None if score is None else np.array(score)
        self.data = {} if names is None else {"class_name": np.array(names)}

    def __len__(self) -> int:
        return 0 if self.mask is None else len(self.mask)


class Net:
    def __init__(self, per_picture: list[Detections]) -> None:
        self.per_picture, self.calls = per_picture, 0

    def predict(self, picture: np.ndarray, threshold: object, include_source_image: bool) -> Detections:
        self.calls += 1
        return self.per_picture[self.calls - 1]


def blob(shape: tuple[int, int], rows: slice, cols: slice) -> np.ndarray:
    out = np.zeros(shape, bool)
    out[rows, cols] = True
    return out


SHAPE = (6, 13)  # a width that is not a multiple of 8: the packed bits are padded


def model() -> tuple[poses.Persons, np.ndarray, list[np.ndarray]]:
    person, car, other = (
        blob(SHAPE, slice(0, 3), slice(0, 4)),
        blob(SHAPE, slice(3, 6), slice(5, 13)),
        blob(SHAPE, slice(1, 2), slice(9, 12)),
    )
    net = Net([
        Detections(np.stack([person, car, other]), ["person", "car", "person"], [0.9, 0.7, 0.4]),
        Detections(None),
        Detections(np.zeros((0, *SHAPE), bool)),
        Detections(np.stack([car]), ["truck"], [0.55]),
    ])  # fmt: skip
    return poses.Persons(net, "thresholds"), np.zeros((4, *SHAPE, 3), np.uint8), [person, car, other]


def test_the_union_is_the_people_alone_and_the_instances_are_every_class() -> None:
    persons, pictures, (person, car, other) = model()
    answer = persons.answer(pictures)
    assert answer["masks"].dtype == np.uint8 and answer["masks"].shape == (4, *SHAPE)
    assert (answer["masks"][0] != 0).tolist() == (person | other).tolist()  # the car is not in it
    assert not answer["masks"][1:].any()  # a truck is not a person either
    assert answer["inst_picture"].tolist() == [0, 0, 0, 3] and answer["inst_class"].tolist() == [
        "person",
        "car",
        "person",
        "truck",
    ]
    assert answer["inst_score"].tolist() == pytest.approx([0.9, 0.7, 0.4, 0.55])
    assert answer["inst_size"].tolist() == list(SHAPE) and answer["inst_masks"].shape == (
        4,
        SHAPE[0],
        2,
    )  # 13 columns: 2 bytes a row
    # the same pictures through ``masks`` (the way the answer was before) give the same union
    persons_again, _, _ = model()
    assert (persons_again.masks(pictures) == answer["masks"]).all()


def test_a_detection_set_without_class_names_is_the_person_model_alone() -> None:
    mask = blob(SHAPE, slice(0, 2), slice(0, 2))
    persons = poses.Persons(Net([Detections(np.stack([mask]))]), None)
    names, scores, masks = persons.instances(Detections(np.stack([mask])))
    assert names == ["person"] and scores == [1.0] and masks.shape == (1, *SHAPE)
    assert persons.masks(np.zeros((1, *SHAPE, 3), np.uint8))[0].tolist() == mask.astype(int).tolist()


def test_the_instances_the_worker_lists_are_the_ones_the_track_reads_back() -> None:
    persons, pictures, (person, car, other) = model()
    found = people.unpack(persons.answer(pictures), len(pictures))
    assert [[i.name for i in each] for each in found] == [["person", "car", "person"], [], [], ["truck"]]
    assert [i.score for i in found[0]] == pytest.approx([0.9, 0.7, 0.4])
    assert [(i.mask == m).all() for i, m in zip(found[0], (person, car, other), strict=True)] == [True, True, True]
    assert found[0][0].mask.shape == SHAPE and found[0][0].mask.dtype == bool  # the padding's bits are cut off


def test_instances_are_asked_a_window_at_a_time_and_fitted_to_the_map_asked_for() -> None:
    count = 2 * people.BATCH + 1
    mask = blob((8, 16), slice(2, 6), slice(4, 12))
    asked: list[int] = []

    def look(chunk: np.ndarray) -> dict[str, np.ndarray]:
        asked.append(len(chunk))
        net = Net([Detections(np.stack([mask]), ["person"], [0.8]) for _ in chunk])
        return poses.Persons(net, None).answer(chunk)

    got = people.instances(look, np.zeros((count, 8, 16, 3), np.uint8))
    assert asked == [people.BATCH, people.BATCH, 1] and len(got) == count and all(len(each) == 1 for each in got)
    small = people.instances(look, np.zeros((2, 8, 16, 3), np.uint8), shape=(4, 8))
    assert (
        small[0][0].mask.shape == (4, 8) and small[0][0].mask.sum() == 2 * 4
    )  # fitted by majority, as the union's are


def test_an_answer_that_lists_no_instances_or_wrong_ones_is_refused() -> None:
    plain = {
        "masks": np.zeros((2, 4, 6), np.uint8),
        "model": np.array("m"),
        "version": np.array("1"),
        "score": np.array(0.3),
    }
    with pytest.raises(RuntimeError, match="lists no instances"):
        people.unpack(plain, 2)  # a worker of the days before instances
    persons, pictures, _ = model()
    answer = persons.answer(pictures)
    with pytest.raises(RuntimeError, match="do not fit"):
        people.unpack(answer, 2)  # it names a picture that was not asked about (3)
    with pytest.raises(RuntimeError, match="do not fit"):
        people.unpack({**answer, "inst_score": answer["inst_score"][:-1]}, 4)
    with pytest.raises(RuntimeError, match="lists no instances"):
        people.instances(lambda chunk: plain, np.zeros((2, 4, 6, 3), np.uint8))
    assert people.unpack(persons.answer(np.zeros((0, *SHAPE, 3), np.uint8)), 0) == []


def test_the_worker_writes_the_instances_beside_the_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    persons, pictures, _ = model()
    file = tmp_path / "shot.npy"
    np.save(file, pictures)
    monkeypatch.setattr(poses.importlib.metadata, "version", lambda name: "1.2.3")
    poses.people_answer(persons, file)
    with np.load(file.with_suffix(".npz")) as answer:
        assert set(answer.files) >= {
            "masks",
            "model",
            "version",
            "score",
            "inst_picture",
            "inst_class",
            "inst_score",
            "inst_masks",
            "inst_size",
        }
        assert str(answer["model"]) == poses.PEOPLE_MODEL and float(answer["score"]) == poses.PEOPLE_SCORE
        assert [i.name for each in people.unpack(dict(answer), 4) for i in each] == ["person", "car", "person", "truck"]


def test_the_model_keeps_a_person_at_the_scan_s_score_and_any_other_class_at_the_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"x")
    monkeypatch.setattr(poses, "people_weights", lambda: weights)
    made: dict[str, object] = {}

    class ClassThresholds:
        def __init__(self, values: dict[str, float], default: float) -> None:
            self.values, self.default = values, default

    class Seg:
        def __init__(self, **options: object) -> None:
            made.update(options)

    fake = types.ModuleType("rfdetr")
    fake.ClassThresholds, fake.RFDETRSegMedium = ClassThresholds, Seg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    loaded = poses.load_people("cpu")
    assert (loaded.thresholds.values, loaded.thresholds.default) == ({"person": poses.PEOPLE_SCORE}, poses.OBJECT_SCORE)
    assert made == {"pretrain_weights": str(weights), "device": "cpu"}
    assert (
        poses.PEOPLE_SCORE == 0.3 < poses.OBJECT_SCORE == 0.5
    )  # a person stays at the 0.3 the movers were measured with
