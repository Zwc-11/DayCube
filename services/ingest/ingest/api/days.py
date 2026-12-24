"""A day's records: listing days, reading one (its events, moments and files) and correcting it."""

from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import Field

from ..capture.synthesize import capture_days
from ..generated.event import Event
from ..vault import Record, read_json
from ..videoscan import original
from ..videoscan.warm import OFF
from .deps import AUTHORIZED, RequestModel, TheDepth, TheSettings, TheStore, TheVault, conditional

router = APIRouter()

MEDIA_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".svg", ".mp4", ".wav", ".m4a", ".mp3", ".glb", ".ply", ".spz", ".splat", ".bin"}
    | {
        ".f16",
        ".u8",
        ".id8",
    }  # a track's depths and mover masks (``videoscan.track``), its object ids (``videoscan.ids``)
    | set(original.TYPES)  # the dropped video, kept in its moment (``videoscan.original``)
)
# Types the platform may not know (Windows has no .m4a in its registry by default).
MEDIA_TYPES = {
    **original.TYPES,  # the video is served with its own type, and as ranges: the viewer seeks in it
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".glb": "model/gltf-binary",
    ".spz": "application/octet-stream",
    ".splat": "application/octet-stream",
    ".bin": "application/octet-stream",  # imagined/points.bin (``ingest.imagined.lift``)
    ".f16": "application/octet-stream",  # track/<key>.f16 and .u8 (``videoscan.track``): bytes the viewer decodes itself
    ".u8": "application/octet-stream",
    ".id8": "application/octet-stream",  # track/<key>.id8: a byte a pixel, the object there (``videoscan.ids``)
    ".json": "application/json",  # only a track's index, its objects and the painted views' list (``TRACK_INDEX``)
}
MESH_FRAMES = 120  # frames of a mesh's index sent with the moment at most (``splat.frames.MOST`` are written)
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")
SAFE_FILE = re.compile(r"[A-Za-z0-9_-]+\.json")
TRACK_FRAMES = "track/frames.json"  # ``videoscan.trackjob.FRAMES``, which loads numpy: the API's start does not (a test holds them equal)
TRACK_OBJECTS = (
    "track/objects.json"  # ``videoscan.objects.FILE_OBJECTS`` in the track's folder (a test holds them equal, too)
)
PAINTED_VIEWS = (
    rf"replay/painted/(?:{SAFE_ID.pattern}/)*views\.json"  # the views a model painted, listed as a track's frames are
)
# The .json files the route serves: the track's index, the things in it, and the painted views' (the viewer reads them; the others are records)
TRACK_INDEX = re.compile(
    rf"moments/{SAFE_ID.pattern}/(?:{re.escape(TRACK_FRAMES)}|{re.escape(TRACK_OBJECTS)}|{PAINTED_VIEWS})"
)


class EventsRequest(RequestModel):
    date: str
    events: list[Event] = Field(min_length=1, max_length=1000)


class RenameRequest(RequestModel):
    place_id: str
    name: str = Field(min_length=1, max_length=120)


class SpeakerRequest(RequestModel):
    date: str
    moment_id: str
    diar_label: str
    person_id: str = Field(pattern=r"^person:[\w-]{1,80}$")  # letters of any script: names are not only ASCII


@router.get("/health")
def health(settings: TheSettings, store: TheStore, depth: TheDepth) -> Record:
    return {
        "status": "ok",
        "version": "0.1.0",
        "timezone": settings.timezone,
        "depth": depth.status() if depth is not None else OFF,  # the video scan's models (``Depth.status``)
        "capabilities": {
            "vault": True,
            "fts_search": True,
            "ask_mode": "extractive",
            "vector_search": store.vectors,
            "capture": False,
            "gpu_pipeline": False,
            "delete_hours": True,
            "world": True,
        },
    }


@router.get("/days")
def days(vault: TheVault, store: TheStore) -> list[Record]:
    """Newest first: vault days, and days with only computer capture (no places). ``capture``
    says the day has capture logs; ``records`` is its searchable record count once indexed."""
    listed = {d["date"]: {**d, "capture": False, "records": None} for d in vault.list_days()}
    for day in capture_days(vault):
        listed.setdefault(
            day,
            {
                "date": day,
                "stats": {"events": 0, "moments": 0, "places": 0, "floor_changes": 0},
                "kinds": [],
                "records": None,
            },
        )["capture"] = True
    if store.path.exists():
        with store.connect() as db:
            for day, units in db.execute("SELECT day, units FROM days"):
                if day in listed:
                    listed[day]["records"] = units
    return [listed[day] for day in sorted(listed, reverse=True)]


@router.get("/day/{date}")
def day(date: str, request: Request, vault: TheVault) -> Response:
    """Serialized once per change of the day's files; repeat loads replay the same bytes, and a
    client holding the current copy gets an empty 304."""
    return conditional(request, *vault.tagged_day(date))


@router.get("/day/{date}/events")
def events(
    date: str, vault: TheVault, t0: str | None = None, t1: str | None = None, type: str | None = None
) -> list[Record]:
    return vault.events_in(date, t0, t1, type)


@router.get("/day/{date}/skeleton")
def skeleton(date: str, vault: TheVault) -> Record:
    return vault.snapshot(date).skeleton


@router.get("/day/{date}/graph")
def graph(date: str, vault: TheVault) -> Record:
    return vault.snapshot(date).graph


@router.get("/day/{date}/seen")
def day_seen(date: str, vault: TheVault, store: TheStore) -> Record:
    """What was on screen through the day, page by page (ingest/seen.py)."""
    from ..seen import seen

    vault.day_path(date, must_exist=False)
    return seen(store, date)


def imagined(path: Path, scene: Any) -> Record | None:
    """The moment's imagined layer (``ingest.imagined.lift``) as the viewer takes it: the names of the two files in the
    moment's folder, as ``scene.json`` has them (the client makes each the URL of ``asset``, with the API's own prefix
    that only it knows), what ``imagined.json`` says of the points, and the share of the clip that was painted. None for
    a moment with none, or one whose files do not parse."""
    entry = scene.get("imagined") if isinstance(scene, dict) else None
    with suppress(ValueError, KeyError, TypeError, OSError):
        info = read_json(path / "imagined" / "imagined.json")
        return {
            "points": entry["points"], "count": info["points"], "voxel_m": info["voxel_m"], "chase": entry["chase"],
            "painted_share": entry["painted_share"], "made": info["made"],
        }  # fmt: skip
    return None


def track(path: Path, scene: Any) -> Record | None:
    """The moment's track (``videoscan.trackjob``) as the viewer takes it: the name of its index in the moment's folder
    (``frames``; the client makes it the URL of ``asset``, as for ``imagined``), its ``fps``, ``count`` of frames,
    ``movers_share``, ``seconds`` it took and ``device``, and ``video``: the name of the dropped video kept beside it
    (``videoscan.original``), which the viewer plays as the track's clock, or None when that file is gone; and, where the
    track has its things (``track/objects.json``, ``videoscan.objects``), how many ``objects`` and how many of them ``people``.
    None for a moment with no track, one whose index does not parse or does not hold ``count`` frames."""
    entry = scene.get("track") if isinstance(scene, dict) else None
    with suppress(ValueError, KeyError, TypeError, OSError, AttributeError):
        if entry["frames"] != TRACK_FRAMES:
            return None
        index = read_json(path / TRACK_FRAMES)
        if index["stage"] != "track" or len(index["frames"]) != entry["count"]:
            return None
        kept = original.find(path)
        return {
            "frames": entry["frames"], "fps": entry["fps"], "count": entry["count"], "movers_share": entry.get("movers_share"),
            "seconds": entry.get("seconds"), "device": entry.get("device"),
            "video": kept.name if kept is not None and kept.name == entry.get("video") else None,
        } | {k: entry[k] for k in ("objects", "people") if isinstance(entry.get(k), int)}  # fmt: skip
    return None


def track_possible(path: Path) -> bool:
    """Whether the scan in the moment's folder ``path`` has what its track is made from (``videoscan.trackjob.wanted``): a depth
    model's capture and the video kept beside it. Whether or not its track is made. It costs, for a moment with no capture (a
    recording), one failed open of ``capture/capture.json``; for a scan, the read of that file (a few hundred bytes), two stats and
    the listing of the moment's folder for ``original.*``."""
    from ..videoscan import trackjob  # loads the track's code with the first moment asked, not with the API's start

    return trackjob.wanted(path)


def splat_possible(vault: Any, depth: Any, date: str, moment_id: str) -> bool:
    """Whether the scan can be trained now, as ``POST /moment/{id}/splat`` would accept it: exactly where ``splat_blocked`` says
    nothing. It reads the depth models' present state (``Depth.status``) and starts or loads nothing, so models that are not
    loaded read as no GPU; a few stats, two small JSON reads and a look for the trainer's file."""
    from . import videos  # the training's code loads with the first moment asked, not with the API's start

    return videos.splat_blocked(vault, depth, date, moment_id) is None


def splat_stale(path: Path) -> bool:
    """Whether the trained splat of the scan in the moment's folder ``path`` holds its people (``splat.run.stale``): one read of
    ``scene.json`` for a moment without a trained splat; for one with it, up to three more small JSON reads and a few stats."""
    from ..splat import run  # the training's code loads with the first moment asked, not with the API's start

    return run.stale(path)


@router.get("/moment/{moment_id}")
def moment(moment_id: str, vault: TheVault, depth: TheDepth, date: str = Query(...)) -> Record:
    if not SAFE_ID.fullmatch(moment_id):
        raise ValueError("Invalid moment id")
    path = vault.day_path(date) / "moments" / moment_id
    scene = read_json(path / "scene.json")
    out = {"meta": read_json(path / "meta.json"), "scene": scene, "transcript": read_json(path / "transcript.json")}
    # A capture's camera path (phone imports): small enough to send with the moment.
    camera = scene.get("path") if isinstance(scene, dict) else None
    if isinstance(camera, str) and SAFE_FILE.fullmatch(camera) and (path / camera).is_file():
        out["camera"] = read_json(path / camera)
    # A scan in 3D: where the camera was every few frames, for the viewer to follow the walk.
    splat = scene.get("splat") if isinstance(scene, dict) else None
    if isinstance(splat, dict) and (path / "splat" / "cameras.json").is_file():
        out["splat_cameras"] = read_json(path / "splat" / "cameras.json")
    # A mesh coloured from the frames that saw it: where each was taken from, for the viewer to project
    # them onto the mesh (the pictures beside the index are assets). A file that does not parse leaves
    # the mesh in its vertex colours rather than failing the moment.
    mesh = scene.get("mesh") if isinstance(scene, dict) else None
    index = path / "mesh" / "frames" / "index.json"
    if isinstance(mesh, dict) and mesh.get("frames") and index.is_file():
        with suppress(ValueError, KeyError, TypeError):
            frames = read_json(index)
            out["mesh_frames"] = {"size": frames["size"], "frames": frames["frames"][:MESH_FRAMES]}
    # What a model painted where no frame saw: points and a clip (``ingest.imagined``), or null.
    out["imagined"] = imagined(path, scene)
    # The video playing in the scan's 3D (``ingest.videoscan.trackjob``): its index and numbers, or null.
    out["track"] = track(path, scene)
    # Whether a track can be made for the scan, now or again (a depth model's capture and its kept video): the viewer then offers to
    # make it where there is none and no job of the API's memory says why (it has restarted). A few stats and one small JSON read.
    out["track_possible"] = track_possible(path)
    # Whether the scan can be trained now (``POST /moment/{id}/splat``): the viewer offers the training where it is true and the
    # moment is not trained, as the API's jobs are in its memory and nothing queues the training again at a start.
    out["splat_possible"] = splat_possible(vault, depth, date, moment_id)
    # Whether its trained splat holds the people its capture has movers for (trained before the masks): the API trains it again on
    # its own (``splat.run.stale``). For the viewer's words only.
    out["splat_stale"] = splat_stale(path)
    # A recording's speech (services/speech): per turn its emotion and fillers, sound events,
    # and whose voice each speaker is.
    if (path / "speech.json").is_file():
        speech = read_json(path / "speech.json")
        out["speech"] = {k: speech.get(k) for k in ("languages", "speakers", "turns", "events", "voices", "models")}
    return out


def servable(day_path: Path, candidate: Path) -> bool:
    """Whether the route serves the file ``candidate`` of the day: media by its suffix, and of the ``.json`` files only a
    moment's lists of frames (the viewer reads them; the others are records, which have their own routes)."""
    suffix = candidate.suffix.lower()
    if suffix == ".json":
        return TRACK_INDEX.fullmatch(candidate.relative_to(day_path).as_posix()) is not None
    return suffix in MEDIA_SUFFIXES


@router.get("/vault/{date}/{asset_path:path}")
def asset(date: str, asset_path: str, vault: TheVault) -> FileResponse:
    day_path = vault.day_path(date)
    candidate = (day_path / asset_path).resolve()
    suffix = candidate.suffix.lower()
    if not candidate.is_relative_to(day_path) or not candidate.is_file() or not servable(day_path, candidate):
        raise HTTPException(404, "Asset not found")
    return FileResponse(
        candidate,
        media_type=MEDIA_TYPES.get(suffix),
        headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"},
    )


@router.post("/events", dependencies=AUTHORIZED)
def add_events(body: EventsRequest, vault: TheVault) -> Record:
    accepted = vault.append_events(
        body.date, [event.model_dump(mode="json", by_alias=True, exclude_unset=True) for event in body.events]
    )
    return {"accepted": accepted}


@router.post("/places/rename", dependencies=AUTHORIZED)
def rename(body: RenameRequest, vault: TheVault) -> Record:
    if not body.name.strip():
        raise ValueError("Name must not be blank")
    if not vault.has_place(body.place_id):
        raise HTTPException(404, "Place not found")
    with vault.lock:
        names = read_json(vault.root / "places.json")
        names[body.place_id] = body.name.strip()
        vault.write_json(vault.root / "places.json", names)
    return {"ok": True}


@router.post("/speakers/confirm", dependencies=AUTHORIZED)
def confirm(body: SpeakerRequest, vault: TheVault) -> Record:
    if not SAFE_ID.fullmatch(body.moment_id):
        raise ValueError("Invalid moment id")
    with vault.lock:
        path = vault.day_path(body.date) / "moments" / body.moment_id / "transcript.json"
        transcript = read_json(path)
        if body.diar_label not in {s["speaker"] for s in transcript["segments"]}:
            raise ValueError("Speaker label is not present in the transcript")
        transcript["speaker_map"][body.diar_label] = body.person_id
        vault.write_json(path, transcript)
        vault.invalidate_index(body.date)
        # Given by hand, even when it is the name the voice already had.
        speech_path = path.with_name("speech.json")
        speech = read_json(speech_path) if speech_path.is_file() else None
        if isinstance(speech, dict) and isinstance(speech.get("voices"), dict):
            entry = speech["voices"].setdefault(body.diar_label, {"voice": None})
            entry.update(person=body.person_id, how="confirmed")
            vault.write_json(speech_path, speech)
    # The name goes with the voice: every other recording where it speaks gets it too.
    from ..voices import update as spread_names

    spread_names(vault)
    return {"ok": True, "message": "Speaker named here and wherever their voice speaks"}
