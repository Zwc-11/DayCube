"""Count opposing editorial selections in MEDit-Bench. Only an annotation audit."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path

ROW_HASH = "b9061433abbcdcb99cfadd74a46f795ac60c1900ab948c6d25bf9157c31f0311"


def ceil_second(stamp: str) -> int:
    """First whole-second tick at or after HH:MM:SS:FF, without assuming a frame rate."""
    if not re.fullmatch(r"[0-9]{2}:[0-5][0-9]:[0-5][0-9]:[0-9]{2}", stamp):
        raise ValueError("Malformed source timecode")
    h, m, s, frame = map(int, stamp.split(":"))
    return (h * 60 + m) * 60 + s + int(frame > 0)


def source_rows(path: Path) -> list[dict]:
    rows = []
    for offset in range(0, 540, 100):
        page = json.loads((path / f"medit-{offset}.json").read_bytes())
        for item in page["rows"]:
            if item["row_idx"] != len(rows) or item["truncated_cells"]:
                raise ValueError("Incomplete annotation page")
            rows.append(item["row"])
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != ROW_HASH:
        raise ValueError("Unexpected MEDit-Bench version")
    return rows


def opposing_run(a: Counter, b: Counter, threshold: int) -> int:
    """Longest sequence of consecutive whole-second ticks with support for A but none for B."""
    times = sorted(t for t, votes in a.items() if votes >= threshold and b[t] == 0)
    runs = groupby(enumerate(times), key=lambda it: it[0] - it[1])
    return max((sum(1 for _ in run) for _, run in runs), default=0)


def audit(rows: list[dict]) -> dict:
    groups = defaultdict(lambda: defaultdict(dict))
    empty = 0
    for row in rows:
        selected = set()
        for a, b in row["segments"]:
            if a > b:
                raise ValueError("Decreasing edit timecodes")
            empty += a == b
            selected.update(range(ceil_second(a), ceil_second(b)))
        bucket = groups[row["video_id"]][row["message"]]
        key = row["annotator_index"]
        if key in bucket:
            raise ValueError("Repeated annotation index")
        bucket[key] = selected
    pairs = []
    for video, messages in groups.items():
        if len(messages) != 3 or any(len(annotations) != 3 for annotations in messages.values()):
            raise ValueError("Expected three messages with three independent edits each")
        counts = [Counter(t for ticks in annotations.values() for t in ticks) for annotations in messages.values()]
        pairs.extend((video, a, b) for a, b in combinations(counts, 2))
    results = {}
    for votes in (2, 3):
        sizes = [(src, min(opposing_run(a, b, votes), opposing_run(b, a, votes))) for src, a, b in pairs]
        results[votes] = {
            "pairs_at_least_two_ticks": sum(length >= 2 for _, length in sizes),
            "sources_at_least_two_ticks": len({src for src, length in sizes if length >= 2}),
            "pairs_at_least_five_ticks": sum(length >= 5 for _, length in sizes),
        }
    return dict(rows=len(rows), sources=len(groups), pairs=len(pairs), empty_intervals=empty, support=results)


if __name__ == "__main__":
    print(json.dumps(audit(source_rows(Path(sys.argv[1]))), indent=2))
