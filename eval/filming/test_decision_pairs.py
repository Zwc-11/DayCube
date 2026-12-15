"""Synthetic checks for the AVE pilot. No downloads and no GPU required."""

from pathlib import Path

import numpy as np
import pytest
from decision_pairs import (
    FIELDS,
    HISTORY,
    WIDTHS,
    Split,
    by_scene,
    encode,
    matched_indices,
    read_data,
    shot_format,
    slice_masks,
)
from intent_audit import audit, ceil_second


def test_no_frame_rate_assumption_or_duplicate_votes() -> None:
    assert ceil_second("00:00:04:00") == 4
    assert ceil_second("00:00:04:45") == 5
    with pytest.raises(ValueError):
        ceil_second("00:61:04:01")
    rows = [
        dict(video_id="demo", message=k, annotator_index=i, segments=[[f"00:00:0{k}:00", f"00:00:0{k + 2}:00"]] * 3)
        for k in (0, 3, 6)
        for i in range(3)
    ]
    assert audit(rows)["support"][3]["pairs_at_least_two_ticks"] == 3
    rows[0]["segments"] = []
    assert audit(rows)["support"][3]["pairs_at_least_two_ticks"] == 1


def test_multilabel_sets_and_gaps() -> None:
    row = {key: [values[0]] for key, values in FIELDS.items()}
    row["shot-type"] = ["group", "group-shot", "single"]
    first = shot_format(row)
    assert first is not None and sum(encode(first)) == 5
    row["shot-type"] = ["single", "group-shot"]
    assert first == shot_format(row)
    row["shot-motion"] = ["other"]
    assert shot_format(row) is None
    row["shot-motion"] = []
    assert shot_format(row) is None


def test_pair_matching_honours_context_and_interruption() -> None:
    first = [1, 2, 3, 4, 5, 6, 7]
    second = [10, 11, 12, 13, 14, 6, 9]
    assert matched_indices(first + second) == [(6, 13)]
    assert not matched_indices(first[1:] + second)
    assert not matched_indices(first + second[1:])
    assert not matched_indices(first + [-1] + second[1:])
    assert not matched_indices(first + second[:-1] + [7])
    assert not matched_indices(first + second[:-2] + [16, 9])


def test_exclusion_slice_rejects_either_candidate_in_either_history() -> None:
    rows = np.array([[[0] * HISTORY + [1], [0] * HISTORY + [2]]] * 3)
    rows[1, 1, 0] = 1
    rows[2, 0, 2] = 2
    data = Split(rows, np.zeros(3, int), [], np.zeros((3, 2), int))
    assert slice_masks(data)["neither_seen"].tolist() == [True, False, False]


def test_equal_scene_weight_ties_and_missing_values() -> None:
    scene = np.array([0, 1, 1, 1, 1, 2])
    diff = np.array([1.0, -1, -1, -1, -1, 0])
    mask = np.ones(len(scene), dtype=bool)
    np.testing.assert_equal(by_scene(diff, scene, mask), [1, 0, 0.5])
    np.testing.assert_equal(by_scene(diff, scene, scene != 1), [1, 0.5])
    diff[0] = np.nan
    with pytest.raises(ValueError):
        by_scene(diff, scene, mask)


def test_unverified_inputs_fail_before_parsing(tmp_path: Path) -> None:
    src = tmp_path / "broken.json"
    src.write_bytes(b"{}")
    with pytest.raises(ValueError, match="original AVE"):
        read_data(src)


def test_shared_scores_have_no_left_right_or_row_bias() -> None:
    torch = pytest.importorskip("torch")
    from train_cuts import Scorer, contrasts, loss_per_pair

    torch.manual_seed(31)
    x = torch.randn(5, 2, HISTORY, sum(WIDTHS))
    y = torch.randn(5, 2, sum(WIDTHS))
    model = Scorer(lag_only=False)
    raw = model(x, y)
    delta = contrasts(raw).sum(1)
    torch.testing.assert_close(contrasts(model(x, y.flip(1))).sum(1), -delta)
    torch.testing.assert_close(contrasts(model(x.flip(1), y)).sum(1), -delta)
    fixed = torch.randn(5, 1, 2) + torch.randn(5, 2, 1)
    torch.testing.assert_close(contrasts(raw + fixed).sum(1), delta)
    same = model(x[:, :1].expand_as(x), y)
    torch.testing.assert_close(contrasts(same).sum(1), torch.zeros(5))
    assert loss_per_pair(contrasts(raw), independent=False).shape == (5,)
    assert loss_per_pair(contrasts(raw), independent=True).shape == (5,)
