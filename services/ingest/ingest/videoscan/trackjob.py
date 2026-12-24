"""The track as a job (``api.jobs``): what runs behind a finished scan to make its video play in its 3D.

``wanted`` says whether a scan has a track made; ``make`` is the work (``track.build`` on the moment's kept video and
capture). It runs behind every scan waiting, and before any painting: the painter takes the depth models off the card
(``imagined.job``) and the track needs them. It runs on a GPU and on a processor, at ``track.LIVE_FPS`` or
``track.LIVE_FPS_CPU``, and gives way to a dropped video between two windows (``stopped``): ``Preempted`` goes back to the
job, which is queued again behind that scan, and the frames written are kept; the next run goes on from them if it
runs at the same rate (``track.read_partial``), else starts over.

Where the scan's cameras were put right by what its pictures share (``bundle``), the frames between its keyframes are too, by the same
request to the same models; an older pack that cannot answer it makes the track without (``track.build``).

When the frames are made and the person model runs, the job goes on to the things in them (``objects``: ``track/objects.json``,
listed in the index, and each frame's ``.id8``, which thing each pixel shows, ``ids``): the people, cars and the like, each with a
place, a size and a heading in every frame. They are one more
step of the same job, after the frames and with the same models; where they cannot be made (no person model, a failure) the track
stands without them, and says so in the log. A track that is made again loses them until they are made again.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..imagined import Preempted
from ..items.poses import VIDEO_MODEL
from ..splat.run import write_scene
from ..vault import Record, Vault, read_json
from . import objects, original, track
from .warm import Depth

log = logging.getLogger("daycube.track")
TRACKING = (
    "Making it play with the video"  # the job's message is "<TRACKING> k of N" (``Jobs.tell``): windows done of all
)
PLACING = (
    "Placing the people and cars in it"  # ... and then "<PLACING> k of N": frames done of all, for the things in them
)
FOLDER = "track"  # in the moment's folder
FRAMES = f"{FOLDER}/{track.FILE}"
READY_S = 300  # the depth models take about 30 s to load; ones that are not ready after this long fail the track
POLL_S = 0.5  # how often a track that waits for the models looks at them, and for a dropped video
Step = Callable[[str, int, int], None]


def wanted(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` has a track made: a depth model's capture is kept in it, and the video it
    was made from."""
    try:
        info = read_json(moment / "capture" / "capture.json")
    except (OSError, ValueError):
        return False
    return (
        isinstance(info, dict)
        and info.get("by") == "depth model"
        and (moment / "capture" / "odometry.csv").is_file()
        and (moment / "capture" / "depth").is_dir()
        and original.find(moment) is not None
    )


def has_track(moment: Path) -> bool:
    """Whether the scan in the folder ``moment`` has its track: its ``scene.json`` has a ``track`` entry and the index it
    names is there. A track that failed or was stopped has no entry (``forget`` took it out as the work began), whatever
    frames it left in the folder."""
    try:
        entry = read_json(moment / "scene.json").get("track")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(entry, dict) and entry.get("frames") == FRAMES and (moment / FRAMES).is_file()


def device_fps(status: dict[str, Any]) -> int:
    """The frames a second to make the track at: ``track.LIVE_FPS`` where the models run on a GPU, else
    ``track.LIVE_FPS_CPU``."""
    return track.LIVE_FPS if status.get("device") not in (None, "cpu") else track.LIVE_FPS_CPU


def ready(depth: Depth, stopped: Callable[[], bool]) -> dict[str, Any]:
    """The models' status once they are loaded (started, if they were not). Raises ``Preempted`` while waiting for a
    dropped video, RuntimeError (worded for a person) when they cannot be loaded or are not in ``READY_S``."""
    depth.start()
    deadline = time.monotonic() + READY_S
    while (status := depth.status())["state"] == "loading":
        if stopped():
            raise Preempted
        if time.monotonic() > deadline:
            raise RuntimeError("The depth models took too long to load")
        time.sleep(POLL_S)
    if status["state"] != "ready":
        raise RuntimeError(status["error"] or "The depth models are not running")
    return status


def forget(vault: Vault, moment: Path) -> None:
    """The moment's ``scene.json`` without a ``track`` entry, nor the ``replay`` made of it (``splat.replay``): while the track is
    made again it is not one the viewer can use."""
    with vault.lock:
        scene = read_json(moment / "scene.json")
        if [scene.pop(key, None) for key in ("track", "replay")] != [None, None]:
            vault.write_json(moment / "scene.json", scene)


def place_things(moment: Path, video: Path, models: Depth, step: Step, stopped: Callable[[], bool]) -> Record | None:
    """The things in the track's frames (``objects.build``, with the person model of ``models``): ``{objects, people, seconds}``,
    or None when there are none to make: no person model, no ground to stand them on, or a failure (said in the log: the track is
    complete without them, and the job does not fail for them). Raises ``track.Stopped`` as a dropped video stops it."""
    if models.people is None:
        return None
    try:
        reach = float(read_json(moment / "capture" / "capture.json")["reach_m"])
        made = objects.build(
            moment / FOLDER, video, look=models.people, reach_m=reach,
            recorded_ground=objects.recorded_ground(read_json(moment / "scene.json")), say=log.info,
            step=lambda _name, done, total: step(PLACING, done, total), stopped=stopped,
        )  # fmt: skip
    except track.Stopped:
        raise
    except (
        Exception
    ) as error:  # the person model failed to load or answer, a video that decodes short, a capture without its reach
        log.warning("%s: no objects in the track: %s", moment.name, error)
        objects.remove(moment / FOLDER)
        return None
    return made


def make(vault: Vault, depth: Depth | None, day: str, moment_id: str, step: Step, stopped: Callable[[], bool],
         preempted: int, *, models: Callable[[str], Depth] = Depth) -> Record:  # fmt: skip
    """Make the track of the scan ``moment_id`` of ``day`` and record it in the moment's ``scene.json`` (``track``:
    ``frames``, ``fps``, ``count``, ``movers_share``, ``seconds``, ``device`` and ``video``, the kept video's name; and
    ``objects`` and ``people``: how many things and how many of them people, when they were made (``place_things``)).
    ``depth`` is the API's models, or None: the job then loads its own (``models``, given the scan's model) and lets them
    go at its end. ``step`` is told ``TRACKING`` and the windows done of all; ``stopped()`` turns true while a video
    waits, and this raises ``Preempted``. ``preempted`` is how many times it did before. Returns the track's ``count``,
    ``fps``, ``windows``, ``movers_share``, ``seconds`` and ``device`` (and ``objects`` and ``people`` where there are
    things). RuntimeError (worded for a person) when it cannot be made."""
    moment = vault.day_path(day) / "moments" / moment_id
    video = original.find(moment)
    if video is None or not (moment / "capture" / "capture.json").is_file():
        raise RuntimeError("The video and its world are not there to make it play with")
    own = depth is None
    models_in_use = models(read_json(moment / "capture" / "capture.json").get("model", VIDEO_MODEL)) if own else depth
    assert models_in_use is not None
    step(TRACKING, 0, 0)
    started = time.monotonic()
    try:
        status = ready(models_in_use, stopped)
        fps = device_fps(status)
        forget(vault, moment)
        objects.remove(moment / FOLDER)  # the old track's things are not this one's
        try:
            made = track.build(
                moment / "capture", video, moment / FOLDER, see=models_in_use.video, fps=fps, say=log.info,
                step=lambda _name, done, total: step(TRACKING, done, total), stopped=stopped,
                find_people=models_in_use.people, refine=getattr(models_in_use, "refine", None),
            )  # fmt: skip
            things = place_things(moment, video, models_in_use, step, stopped)
        except track.Stopped:
            raise Preempted from None
    finally:
        if own:
            with contextlib.suppress(Exception):  # the scan that waits loads its own
                models_in_use.close()
    seconds = round(time.monotonic() - started, 1)
    entry = {"frames": FRAMES, "fps": fps, "count": made["count"], "movers_share": made["movers_share"],
             "seconds": seconds, "device": status["device"], "video": video.name}  # fmt: skip
    if things is not None:
        entry |= {"objects": things["objects"], "people": things["people"]}
    write_scene(vault, moment, entry, "track")
    log.info("%s: a track of %d frames in %.1f s (%d windows, %d times preempted)", moment_id, made["count"], seconds,
             made["windows"], preempted)  # fmt: skip
    return {"day": day, "moment": moment_id, "windows": made["windows"]} | {
        k: entry[k] for k in ("count", "fps", "movers_share", "seconds", "device", "objects", "people") if k in entry
    }
