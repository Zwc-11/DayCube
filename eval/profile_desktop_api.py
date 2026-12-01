"""Record local desktop API latency, response hashes and source/runtime metadata.

Reads the running user's vault through loopback HTTP; reports contain counts and hashes, not
note bodies. Live capture remains active, so this is an observation, not a controlled benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlencode
from urllib.request import urlopen


def request(base: str, path: str) -> tuple[dict, float, int]:
    started = perf_counter()
    with urlopen(base + path, timeout=90) as response:  # noqa: S310 - explicit local profiling target
        data = response.read()
    return json.loads(data), (perf_counter() - started) * 1000, len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:7701/api")
    parser.add_argument("--date", default="2026-11-15")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--note-refresh", action="store_true", help="Use the optimized single-note refresh route")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.base.startswith(("http://127.0.0.1:", "http://localhost:")) or args.repeats < 1:
        parser.error("Use a loopback HTTP base and positive repeats")
    operations: dict = {}
    for name in ("note_graph", "recorded_note", "search"):
        samples, sizes, hashes = [], [], []
        for i in range(args.repeats + 1):
            started = perf_counter()
            if name == "note_graph":
                body, _, size = request(args.base, "/notes/graph")
            elif name == "recorded_note":
                query = {"path": f"Daily/{args.date}.md"}
                size = 0
                if args.note_refresh:
                    query["date"] = args.date
                else:
                    _, _, size = request(args.base, f"/day/{args.date}/notes")
                body, _, note_size = request(args.base, "/note?" + urlencode(query))
                size += note_size
            else:
                body, _, size = request(args.base, "/search?q=Leetcode")
            elapsed = (perf_counter() - started) * 1000
            body.pop("took_ms", None)
            if i:
                samples.append(round(elapsed, 2))
                sizes.append(size)
                hashes.append(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
            sleep(0.3)  # let capture produce new records between measured requests
        operations[name] = {"samples_ms": samples, "median_ms": statistics.median(samples),
                            "bytes": sizes, "output_sha256": hashes}  # fmt: skip
        print(name, operations[name]["median_ms"], "ms", flush=True)
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
        },
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "workload": {"date": args.date, "repeats": args.repeats, "warmups": 1, "note_refresh": args.note_refresh},
        "operations": operations,
        "limits": "Live loopback HTTP on the current vault with capture active; concurrent writes and background "
        "workers are not controlled. Graph and search outputs can change between samples. Note workflow includes "
        "refresh and read; optimized requests omit the unused full day view. No browser/native painting is timed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
