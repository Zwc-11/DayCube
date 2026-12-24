"""Where the owner's recordings are that the live world's evaluations were run on. They are private and not in the repository, and neither are
their names: each is given by an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

RECORDINGS = {
    "DAYCUBE_EVAL_WALK": "the moment folder of an indoor walk scanned from a video (video.mp4, capture/)",
    "DAYCUBE_EVAL_TRAIL": "the Stray Scanner folder of a LiDAR walk outdoors",
    "DAYCUBE_EVAL_VLOG": "a video that goes from indoors to a street",
}


def recording(name: str) -> Path:
    """The path that ``name`` (one of ``RECORDINGS``) gives; ends the program, saying what to set, without one."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} to {RECORDINGS[name]}")
    return Path(value)
