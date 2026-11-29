"""The view a model paints (``ingest.imagined.request``), on a box room (``imagined_room``): where the camera stands,
that its frames spread evenly over the walk, that the mask is exactly where no frame saw, and that the mesh point of a
pixel is NaN where the ray meets none. The room is a stand-in for a scan: no model, no depth map."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import imagined_room as room
import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from ingest.imagined import Preempted, request
from PIL import Image

STAND = PROJECT_ROOT / "apps" / "viewer" / "src" / "lib" / "meshStand.ts"
SMALL, FEW = (
    (96, 54),
    5,
)  # what the room is painted at in these tests: ``request.SIZE`` and ``request.FRAMES`` are the model's
SLOPE = 0.96  # the tangent of the angle at which a keyframe stops seeing (``room.FOCAL``: its edge is 2% in)
EDGE = 0.03  # pixels this close to the edge of what a keyframe sees (as a slope) are not judged: sampling decides them


@pytest.fixture
def moment(tmp_path: Path) -> Path:
    room.make_moment(tmp_path / "mo_room")
    return tmp_path / "mo_room"


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request, "SIZE", SMALL)
    monkeypatch.setattr(request, "FRAMES", FEW)


def cameras(**more: object) -> dict:
    """A walk straight along +z at 1 m a second."""
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    return {"t": t, "position": [[0.0, 1.5, z] for z in t], "forward": [[0.0, 0.0, 1.0]] * 5} | more


def number(name: str, source: str) -> float:
    """The constant ``name`` of meshStand.ts: ``const NAME = 8;``."""
    return float(re.search(rf"const {name} = ([\d.]+);", source).group(1))  # type: ignore[union-attr]


def test_the_stand_is_the_viewers_behind_stand_read_from_its_source() -> None:
    source = STAND.read_text(encoding="utf-8")
    behind = re.search(r"behind: \{ back: ([\d.]+), rise: ([\d.]+), ahead: ([\d.]+) \}", source)
    assert behind is not None
    assert tuple(float(v) for v in behind.groups()) == (request.BACK, request.RISE, request.AHEAD)
    assert tuple(number(name, source) for name in ("SIDE_PER_UNIT_M", "UNIT_MIN_M", "UNIT_MAX_M")) == (
        request.SIDE_PER_UNIT_M,
        request.UNIT_MIN_M,
        request.UNIT_MAX_M,
    )
    assert (
        number("HEADING_SMOOTH_S", source),
        number("MIN_HEADING_RUN", source),
    ) == (request.HEADING_SMOOTH_S, request.MIN_HEADING_RUN)
    assert f"FIRST_HEADING: Heading = [{int(request.FIRST_HEADING[0])}, {int(request.FIRST_HEADING[1])}]" in source


def test_the_model_runs_at_its_own_size_for_five_seconds() -> None:
    assert (request.SIZE, request.FRAMES, request.FPS) == ((832, 480), 81, 16)
    assert (request.STEPS, request.GUIDANCE, request.SHIFT) == (30, 5.0, 3.0)
    assert (request.FRAMES - 1) % 4 == 0 and 5 < request.FRAMES / request.FPS < 5.1
    assert request.PROMPT.count(".") == 1  # one sentence


@pytest.mark.parametrize(("side", "unit"), [(2.0, 0.6), (8.0, 1.0), (24.0, 3.0), (60.0, 4.0)])
def test_the_unit_is_the_longest_side_over_eight_kept_between_a_room_and_a_street(side: float, unit: float) -> None:
    assert request.stand_unit({"min": [0, 0, 0], "max": [side, side / 4, 1]}) == pytest.approx(unit)


def test_the_camera_stands_back_and_up_by_the_offsets_and_looks_ahead_of_the_phone() -> None:
    eyes, targets = request.stands(cameras(), 2.0)
    phone = np.array([[0.0, 1.5, z] for z in np.linspace(0, 4, request.FRAMES)])
    # 1.5 units (3 m) behind along the heading (+z), 0.75 units (1.5 m) up; the look-at is 2 units (4 m) ahead, level.
    assert np.allclose(eyes, phone + [0, 1.5, -3.0])
    assert np.allclose(targets, phone + [0, 0, 4.0])


def test_the_frames_are_spread_evenly_over_the_whole_walk() -> None:
    walk = cameras(
        t=[0.0, 2.0, 10.0], position=[[0.0, 1.5, z] for z in (0.0, 2.0, 10.0)], forward=[[0.0, 0.0, 1.0]] * 3
    )
    eyes, _ = request.stands(walk, 1.0)
    z = eyes[:, 2] + request.BACK  # the phone's place along the walk, one a frame
    assert len(z) == request.FRAMES == 81
    assert (z[0], z[-1]) == (0.0, 10.0)
    assert np.allclose(np.diff(z), 10.0 / 80)  # the same step every frame: even in time and, at this pace, in distance


def test_the_heading_is_the_phones_level_forward_averaged_over_a_second_either_side() -> None:
    t = np.arange(5.0)
    forward = np.array([[1.0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    ahead = request.headings(t, forward, np.array([0.0, 2.0, 4.0]))
    # At 2 s: the samples at 1, 2, 3 s, of which one looks along +x and two along +z.
    assert np.allclose(ahead, [[1, 0], np.array([1, 2]) / math.sqrt(5), [0, 1]])


def test_a_phone_that_looks_up_or_whose_headings_cancel_keeps_the_heading_before() -> None:
    t = np.arange(5.0)
    up = np.array([[0.0, 1, 0]] * 5)
    assert np.allclose(request.headings(t, up, np.array([1.0])), [request.FIRST_HEADING])  # none yet: the first heading
    # +z, +z, then +x and -x, then up. At 2.5 s the window holds +x and -x, which cancel: the heading before stays.
    walk = np.array([[0.0, 0, 1], [0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0]])
    assert np.allclose(request.headings(t, walk, np.array([0.0, 2.5, 4.0])), [[0, 1], [0, 1], [-1, 0]])
    # At 4 s the window holds -x and a look straight up, which has no heading and is not counted: -x alone.


def sees(points: np.ndarray, frame_z: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether a keyframe at the phone's height, ``frame_z`` along the walk and looking along +z sees each point, from
    its frustum alone (a ray at a slope under ``SLOPE`` and more than 10 cm ahead) and how near the edge of it the point is."""
    depth = points[..., 2] - frame_z
    ahead = depth > 0.1
    slope = np.maximum(np.abs(points[..., 0]), np.abs(points[..., 1] - room.EYE_M)) / np.where(ahead, depth, 1)
    return ahead & (slope < SLOPE), (np.abs(slope - SLOPE) < EDGE * SLOPE) | (np.abs(depth - 0.1) < 0.05)


def test_the_mask_is_exactly_where_no_keyframe_saw_and_hits_are_nan_off_the_mesh(
    moment: Path, tmp_path: Path, small: None
) -> None:
    out = tmp_path / "request"
    asked = request.make(moment, out)
    src, mask, hits = (np.load(out / f"{name}.npy") for name in ("src", "mask", "hits"))
    assert (src.shape, mask.shape, hits.shape) == ((FEW, 54, 96, 3), (FEW, 54, 96), (FEW, 54, 96, 3))
    assert (src.dtype, mask.dtype, hits.dtype) == (np.uint8, np.bool_, np.float32)
    hit = ~np.isnan(hits).any(-1)
    assert hit.any() and not hit.all()  # the room is open at the top: some rays meet nothing
    assert mask[~hit].all()  # and a pixel with no mesh to see is painted
    # Where a ray meets the mesh, the point is on the floor or a wall of the room.
    x, y, z = (hits[hit][:, k] for k in range(3))
    on = np.stack([np.abs(y), np.abs(x + 4), np.abs(x - 4), np.abs(z + 4), np.abs(z - 4)])
    assert on.min(0).max() < 1e-3
    assert (hits[hit] >= np.array(room.LOW) - 1e-3).all() and (hits[hit] <= np.array(room.HIGH) + 1e-3).all()

    # A pixel is real (not masked) only where some keyframe's frustum holds the point...
    frames = [room.walk_z(seconds) for seconds, _ in room.KEYFRAMES]
    inside = np.zeros_like(hit)
    near_edge = np.zeros_like(hit)
    for frame_z in frames:
        seen, edge = sees(np.nan_to_num(hits), frame_z)
        inside |= seen & hit
        near_edge |= edge
    assert not (~mask & ~inside).any()
    # ... and on a wall that faces the keyframes (the one at z = 4) it is real wherever one holds it, so the mask
    # is exactly where none did. (Floors and side walls are met at a glancing angle: the frame's own depth of them
    # does not agree within 8 cm at every pixel, which is the check working, not what is tested here.)
    wall = hit & (np.abs(hits[..., 2] - 4) < 1e-3)
    judged = wall & ~near_edge
    assert judged.sum() > 100
    assert (mask[judged] == ~inside[judged]).all()
    assert (hit & mask).any() and (hit & ~mask).any()  # some surface the keyframes did not see, and some they did

    # Real pixels hold their keyframe's colour (as a JPEG gives it back); the rest is grey.
    assert (src[mask] == 128).all()
    colours = np.array([colour for _, colour in room.KEYFRAMES])
    real = src[~mask].astype(int)
    assert len(real) and (np.abs(real[:, None] - colours).max(-1).min(-1) <= 4).all()

    assert asked["real_share"] == pytest.approx(1 - mask.mean(), abs=1e-3)
    assert json.loads((out / "request.json").read_text()) == asked


def test_the_request_is_what_the_painter_reads(moment: Path, tmp_path: Path, small: None) -> None:
    asked = request.make(moment, tmp_path / "request")
    assert (asked["size"], asked["frames"], asked["fps"]) == (list(SMALL), FEW, 16)
    assert (asked["steps"], asked["guidance"], asked["shift"], asked["seed"]) == (30, 5.0, 3.0, 0)
    assert asked["prompt"] == request.PROMPT and asked["reference"] is False
    # The reference is the keyframe nearest the middle of the walk (5 s): the one at 5.2 s, which is the green one.
    picture = np.asarray(Image.open(tmp_path / "request" / "reference.jpg").convert("RGB")).reshape(-1, 3)
    assert np.abs(picture.astype(int) - room.KEYFRAMES[1][1]).max() <= 4


def test_a_dropped_video_stops_the_request_between_views(moment: Path, tmp_path: Path, small: None) -> None:
    asked = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) > 2

    with pytest.raises(Preempted):
        request.make(moment, tmp_path / "request", stopped=stopped)
    assert len(asked) == 3  # asked before every view; the third said stop
