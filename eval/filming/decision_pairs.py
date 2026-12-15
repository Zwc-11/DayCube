"""Construct paired continuations from the original AVE annotation JSON, without media."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

AVE_SHA256 = "f284c34324be441a3412bab3ce008865b94ad6a0412ccb524dff18660011d739"
HISTORY = 6
FIELDS = {
    "shot-size": ("extreme-wide", "wide", "medium", "close-up", "extreme-close-up"),
    "shot-type": ("single", "two-shot", "three-shot", "group-shot", "insert", "ots"),
    "shot-angle": ("eye-level", "low-angle", "high-angle", "overhead", "aerial"),
    "shot-motion": ("locked", "handheld", "pan", "tilt", "zoom"),
}
WIDTHS = tuple(len(values) for values in FIELDS.values())
Format = tuple[tuple[str, ...], ...]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_for(scene_id: str) -> str:
    bucket = int(hashlib.sha256(scene_id.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 7 else "dev" if bucket == 7 else "test"


def shot_format(row: dict) -> Format | None:
    """Preserve multi-label sets. An unrecognized shot breaks the window, never the timeline."""
    result = []
    for field, allowed in FIELDS.items():
        labels = row[field]
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            raise ValueError(f"Unexpected labels for {field}")
        values = {"group-shot" if field == "shot-type" and x == "group" else x for x in labels}
        if not values or not values.issubset(allowed):
            return None
        result.append(tuple(sorted(values)))
    return tuple(result)


def encode(format_: Format) -> list[int]:
    return [int(x in names) for names, alphabet in zip(format_, FIELDS.values(), strict=True) for x in alphabet]


def matched_indices(tokens: list[int]) -> list[tuple[int, int]]:
    """Both contexts have the same final format. Each pair uses 14 disjoint source shots."""
    by_previous: dict[int, list[int]] = {}
    for i in range(HISTORY, len(tokens)):
        if -1 not in tokens[i - HISTORY : i + 1]:
            by_previous.setdefault(tokens[i - 1], []).append(i)
    return [
        (i, j)
        for group in by_previous.values()
        for i, j in combinations(group, 2)
        if j - i > HISTORY and tokens[i] != tokens[j]
    ]


@dataclass
class Split:
    # Two sequences per row, with the observed continuation in the last column.
    rows: np.ndarray
    scene: np.ndarray
    # Per-scene records keep the original IDs, source timestamps and chronological indices locally.
    sources: list[tuple[str, list[tuple[str, float, float]]]]
    targets: np.ndarray

    def proof(self, index: int) -> dict:
        scene_id, source = self.sources[self.scene[index]]
        return {
            "scene_id": scene_id,
            "sequences": [
                [dict(shot_id=s, start_s=a, end_s=b) for s, a, b in source[t - HISTORY : t + 1]]
                for t in self.targets[index]
            ],
        }


def read_data(path: Path) -> tuple[dict[str, Split], list[Format], dict]:
    if sha256(path) != AVE_SHA256:
        raise ValueError("Expected the original AVE labels. See the pinned source and hash in TASTE.md.")
    with path.open(encoding="utf-8") as stream:
        scenes = json.load(stream)
    vocabulary: dict[Format, int] = {}
    grouped: dict[str, list[tuple]] = {k: [] for k in ("train", "dev", "test")}
    shots = dropped = zero_length = 0
    for scene_id, collection in scenes.items():
        records = sorted(collection.items(), key=lambda item: item[1]["start-time"][0])
        tokens, trace = [], []
        for shot_id, record in records:
            (a,), (b,) = record["start-time"], record["end-time"]
            if not (math.isfinite(a) and math.isfinite(b) and 0 <= a <= b) or (trace and a < trace[-1][2]):
                raise ValueError(f"Invalid AVE timestamps in {scene_id}/{shot_id}")
            trace.append((shot_id, a, b))
            zero_length += a == b
            fmt = shot_format(record) if a != b else None
            tokens.append(-1 if fmt is None else vocabulary.setdefault(fmt, len(vocabulary)))
            dropped += fmt is None
        shots += len(tokens)
        indices = matched_indices(tokens)
        if indices:
            ends = np.asarray(indices, dtype=np.int32)
            windows = np.asarray(tokens, dtype=np.int32)[ends[..., None] + np.arange(-HISTORY, 1)]
            grouped[split_for(scene_id)].append((scene_id, trace, ends, windows))
    splits = {}
    for name, groups in grouped.items():
        sources = [(key, trace) for key, trace, _, _ in groups]
        ends = np.concatenate([idx for _, _, idx, _ in groups])
        scene = np.repeat(np.arange(len(groups)), [len(idx) for _, _, idx, _ in groups])
        rows = np.concatenate([data for _, _, _, data in groups])
        splits[name] = Split(rows, scene, sources, ends)
    return (
        splits,
        list(vocabulary),
        dict(scenes=len(scenes), shots=shots, unusable_shots=dropped, zero_length=zero_length),
    )


def slice_masks(data: Split) -> dict[str, np.ndarray]:
    candidates = data.rows[:, :, -1]
    histories = data.rows[:, :, :-1].reshape(len(data.rows), -1)
    new = ~(histories[:, :, None] == candidates[:, None, :]).any(axis=(1, 2))
    return {"all": np.ones(len(data.rows), bool), "neither_seen": new}


def by_scene(margin: np.ndarray, scene: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Half credit on exact ties. Return one accuracy per contributing scene."""
    if not np.isfinite(margin).all():
        raise ValueError("Non-finite score")
    credit = (np.sign(margin[mask]) + 1) / 2
    count = np.bincount(scene[mask])
    total = np.bincount(scene[mask], weights=credit)
    return total[count > 0] / count[count > 0]
