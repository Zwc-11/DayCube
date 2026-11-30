"""The dropped video itself, kept in its moment.

The moment's own ``video.mp4`` is the keyframes of the scan, alone and without sound (``capture.keyframe_video``): a
few frames a second at the times they were taken, and what the 3D is made from. The video as it was recorded is kept
beside it as ``original.<ext>``, copied as it is, not encoded again, so that its pictures and its sound are as they
were. The track (``track``) is made from it, and the viewer plays it as the clock of the 3D: its seconds are the
track's.

``TYPES`` is the one list of the extensions it can be kept under and the media type each is served as (the asset
route, ``api.days``); a file with any other extension is kept as ``.mp4``, which is only a name: the decoders read
what is in it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

NAME = "original"
TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/x-m4v",
    ".mov": "video/quicktime",  # a phone's (Windows has no .mov in its registry by default)
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}


def find(moment: Path) -> Path | None:
    """The moment's kept video (``moment`` is its folder), or None."""
    return next((p for p in sorted(moment.glob(f"{NAME}.*")) if p.suffix.lower() in TYPES and p.is_file()), None)


def keep(moment: Path, video: Path) -> str:
    """Copy ``video`` into the moment's folder as ``original.<ext>``, in place of one kept before; returns the name."""
    suffix = video.suffix.lower() if video.suffix.lower() in TYPES else ".mp4"
    for earlier in moment.glob(f"{NAME}.*"):
        earlier.unlink()
    target = moment / f"{NAME}{suffix}"
    shutil.copyfile(video, target)
    return target.name
