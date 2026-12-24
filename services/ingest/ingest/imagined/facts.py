"""The painter's sentence made of what the scan already knows: whether it is indoors, and which standing things the person model
found. No model runs for it, and nothing is named that was not found.

People, animals and what people carry are never named: a scan is a place without its people (``videoscan.movers``), and a noun
in the sentence is painted into the holes.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from ..videoscan.objects import FILE_OBJECTS, HEIGHT_MIN_WHOLE

# The classes of the person model (COCO's names) that stand in a place and belong to it.
STANDING = frozenset(
    ("bicycle", "car", "motorcycle", "bus", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
     "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "microwave", "oven", "sink", "refrigerator", "clock",
     "vase")
)  # fmt: skip
STILL_M_S = 0.3  # a thing whose median speed is over this is passing through: chosen, not measured
SENTENCE = "The same place{where}{things}, continuing naturally in the same light and style: a photographic, realistic phone video."


def outdoors(moment: Path) -> bool | None:
    """Whether the scan in the folder ``moment`` is outdoors, by the share of its picture that is sky (``capture.json``), as the
    importer files it (``phone.importer``): some sky is outdoors, none is a room. None where no model measured it."""
    try:
        sky = json.loads((moment / "capture" / "capture.json").read_text(encoding="utf-8")).get("sky")
    except (OSError, ValueError):
        return None
    return None if sky is None else sky > 0


def standing(moment: Path) -> list[str]:
    """The names, in order, of the standing things (``STANDING``) of the scan's track (``track/objects.json``) that were seen
    ``HEIGHT_MIN_WHOLE`` times or more and did not move; none for a scan without that file."""
    try:
        things = json.loads((moment / "track" / FILE_OBJECTS).read_text(encoding="utf-8"))["objects"]
    except (OSError, ValueError, KeyError):
        return []
    found = set()
    for thing in things:
        seen = [s["speed"] for s in thing["samples"] if s["seen"]]
        if thing["class"] in STANDING and len(seen) >= HEIGHT_MIN_WHOLE and median(seen) <= STILL_M_S:
            found.add(thing["class"])
    return sorted(found)


def prompt(moment: Path) -> str:
    """``SENTENCE`` for the scan in the folder ``moment``: where it is and what stands there, as far as the scan knows."""
    where = {True: " outdoors", False: " indoors", None: ""}[outdoors(moment)]
    named = [f"{'an' if name[0] in 'aeiou' else 'a'} {name}" for name in standing(moment)]
    things = " with " + " and ".join([", ".join(named[:-1]), named[-1]] if len(named) > 1 else named) if named else ""
    return SENTENCE.format(where=where, things=things)
