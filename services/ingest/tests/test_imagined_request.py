"""The view a model paints (``ingest.imagined.request``), on a box room (``imagined_room``): where the camera stands,
that its frames spread evenly over the walk, that the mask is exactly where no frame saw, that the mesh point of a
pixel is NaN where the ray meets none, that the cameras it records put each mesh point on its own pixel, and what each part
of a repair (``request.Repair``) adds. The room is a stand-in for a scan: no model, no depth map."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import imagined_room as room
import numpy as np
import pytest
from ingest.config import PROJECT_ROOT
from ingest.imagined import Preempted, anchors, request, trust
from PIL import Image

VIEWER = PROJECT_ROOT / "apps" / "viewer" / "src"
STAND, LIVE = VIEWER / "lib" / "meshStand.ts", VIEWER / "lib" / "trackPlayer.ts"
LENSES = (VIEWER / "components" / "modals" / "SplatView.tsx", VIEWER / "components" / "modals" / "MeshView.tsx")
PAINT = PROJECT_ROOT / "services" / "painter" / "paint.py"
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


def test_the_stand_is_the_viewers_live_stand_read_from_its_source() -> None:
    live = re.search(r"export const LIVE_STAND: Stand = '(\w+)';", LIVE.read_text(encoding="utf-8"))
    assert live is not None and live.group(1) == request.LIVE_STAND
    source = STAND.read_text(encoding="utf-8")
    offsets = re.search(rf"{request.LIVE_STAND}: \{{ back: ([\d.]+), rise: ([\d.]+), ahead: ([\d.]+) \}}", source)
    assert offsets is not None
    assert tuple(float(v) for v in offsets.groups()) == (request.BACK, request.RISE, request.AHEAD)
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


@pytest.mark.parametrize("view", LENSES, ids=lambda path: path.name)
def test_the_lens_is_the_viewers_the_recordings_long_side_held_under_its_most(view: Path) -> None:
    lens = re.search(r"Math\.min\(([\d.]+), cameras\.fov_long_deg\)", view.read_text(encoding="utf-8"))
    assert lens is not None and float(lens.group(1)) == request.FOV_MAX_DEG


def test_the_model_runs_at_its_own_size_for_five_seconds_in_four_passes() -> None:
    assert (request.SIZE, request.FRAMES, request.FPS, request.CLIPS) == ((832, 480), 81, 16, 1)
    assert request.SETTINGS == {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": 80.0}
    assert request.LEGACY == {"sampler": "unipc", "steps": 30, "guidance": 5.0, "shift": 3.0}  # request 67's
    assert (request.FRAMES - 1) % 4 == 0 and 5 < request.FRAMES / request.FPS < 5.1
    assert request.PROMPT.count(".") == 1  # one sentence


def test_the_benchmarks_old_and_new_settings_are_the_requests() -> None:
    """``paint.py``'s ``BENCH`` (the painter's own environment, which cannot import the core) names LEGACY and the
    default; read here from the file, which imports nothing heavy at its top."""
    spec = importlib.util.spec_from_file_location("paint", PAINT)
    assert spec is not None and spec.loader is not None
    paint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paint)
    for name, settings in (("legacy", request.LEGACY), ("rcm4", request.SETTINGS)):
        assert paint.BENCH[name] == settings, name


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
    assert (asked["size"], asked["frames"], asked["fps"], asked["clips"]) == (list(SMALL), FEW, 16, 1)
    chosen = {key: asked[key] for key in ("sampler", "steps", "guidance", "sigma_max", "seed")}
    assert chosen == {"sampler": "rcm", "steps": 4, "guidance": 1.0, "sigma_max": 80.0, "seed": 0}
    assert asked["prompt"] == request.PROMPT and asked["stand"] == "behind"
    assert asked["fov_deg"] == 60.0  # the room's long side is 60 degrees, under the viewer's most
    # Nothing past the clip and its mask unless a repair asks for it.
    assert (asked["references"], asked["anchors"], asked["keep"], asked["holes"]) == (0, False, "seen", "grey")
    assert sorted(p.name for p in (tmp_path / "request").iterdir()) == [
        "hits.npy",
        "mask.npy",
        "request.json",
        "src.npy",
    ]


@pytest.mark.parametrize("repair", [request.PLAIN, request.Repair(anchors=True)], ids=["stand", "anchors"])
def test_the_cameras_put_every_mesh_point_on_its_own_pixel(
    repair: request.Repair, moment: Path, tmp_path: Path, small: None
) -> None:
    """``cameras`` is what a painted frame needs to be a training view: through ``K`` (the view's own ``focal`` where it has one)
    and the inverse of ``c2w`` (OpenCV axes), the mesh point a pixel's ray met lands on that pixel's centre; the times are the
    clip's."""
    asked = request.make(moment, tmp_path / "request", repair=repair)
    cameras, hits = asked["cameras"], np.load(tmp_path / "request" / "hits.npy")
    assert cameras["size"] == list(SMALL) and len(cameras["c2w"]) == len(cameras["t"]) == FEW
    assert cameras["convention"] == "opencv"  # a token the training checks; the words are in ``axes``
    assert "y down, z forward" in cameras["axes"] and "+y up" in cameras["axes"]
    K = np.array(cameras["K"])
    assert K[0, 0] == pytest.approx(0.5 * SMALL[1] / math.tan(math.radians(30)), abs=1e-3)  # 60 degrees vertically
    assert (K[0, 2], K[1, 2]) == (SMALL[0] / 2, SMALL[1] / 2)
    rows, columns = np.mgrid[0 : SMALL[1], 0 : SMALL[0]]
    assert ("focal" in cameras) == repair.anchors
    for c2w, hit, focal in zip(np.array(cameras["c2w"]), hits, cameras.get("focal", [K[0, 0]] * FEW), strict=True):
        K[0, 0] = K[1, 1] = focal
        assert np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-5) and np.linalg.det(c2w[:3, :3]) > 0
        assert c2w[1, 1] < 0  # the camera's y is down, against the world's +y up
        met = ~np.isnan(hit).any(-1)
        local = (hit[met] - c2w[:3, 3]) @ c2w[:3, :3]
        pixel = local @ K.T
        u, v = pixel[:, 0] / pixel[:, 2], pixel[:, 1] / pixel[:, 2]
        assert np.abs(u - (columns[met] + 0.5)).max() < 1e-2 and np.abs(v - (rows[met] + 0.5)).max() < 1e-2
    walk = json.loads((moment / "splat" / "cameras.json").read_text())["t"]
    walk = [room.KEYFRAMES[0][0], room.KEYFRAMES[-1][0]] if repair.anchors else walk  # the photographs' own times
    assert np.allclose(cameras["t"], np.linspace(walk[0], walk[-1], FEW))


def test_a_dropped_video_stops_the_request_between_views(moment: Path, tmp_path: Path, small: None) -> None:
    asked = []

    def stopped() -> bool:
        asked.append(1)
        return len(asked) > 2

    with pytest.raises(Preempted):
        request.make(moment, tmp_path / "request", stopped=stopped)
    assert len(asked) == 3  # asked before every view; the third said stop


def test_the_clip_starts_and_ends_on_a_photograph_with_nothing_of_it_painted(
    moment: Path, tmp_path: Path, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(anchors, "EASE", 2)
    asked = request.make(moment, tmp_path / "request", repair=request.Repair(anchors=True))
    src, mask = (np.load(tmp_path / "request" / f"{name}.npy") for name in ("src", "mask"))
    for view, (seconds, colour) in ((0, room.KEYFRAMES[0]), (-1, room.KEYFRAMES[-1])):
        assert not mask[view].any() and np.abs(src[view].astype(int) - colour).max() <= 4
        c2w = np.array(asked["cameras"]["c2w"][view])  # the phone's own place and look
        assert np.allclose(c2w[:3, 3], [0, room.EYE_M, room.walk_z(seconds)]) and np.allclose(c2w[:3, 2], [0, 0, 1])
        # A keyframe holds slopes to 1 either side (its focal length is half a picture): its crop in the clip's shape is whole.
        assert asked["cameras"]["focal"][view] == pytest.approx(SMALL[0] / 2)
    plain = request.make(moment, tmp_path / "plain")
    assert asked["cameras"]["focal"][2] == asked["cameras"]["K"][0][0]  # past the easing: the stand and its lens
    assert np.allclose(asked["cameras"]["c2w"][2], plain["cameras"]["c2w"][2])  # both clips are 5 s into the walk there
    assert mask[2].any()


def test_a_stand_nearer_the_phone_moves_the_camera_and_nothing_else(moment: Path, tmp_path: Path, small: None) -> None:
    near = request.make(moment, tmp_path / "near", repair=request.Repair(back=0.5, rise=0.25))
    far = request.make(moment, tmp_path / "far")
    gap = np.array(far["cameras"]["c2w"])[:, :3, 3] - np.array(near["cameras"]["c2w"])[:, :3, 3]
    assert np.allclose(gap, [0, 0.5 * near["unit_m"], -1.0 * near["unit_m"]], atol=2e-6)
    assert (near["back"], near["rise"], far["back"], far["rise"]) == (0.5, 0.25, request.BACK, request.RISE)
    assert near["real_share"] > far["real_share"]


def paint_pictures(moment: Path, colours: list[tuple[int, int, int]]) -> None:
    for k, colour in enumerate(colours):
        Image.new("RGB", room.PICTURE, colour).save(moment / "mesh" / "frames" / f"{k:06d}.jpg", quality=95)


def test_only_what_two_frames_agree_on_is_kept_and_the_fill_starts_from_it(
    moment: Path, tmp_path: Path, small: None
) -> None:
    repair = request.Repair(keep="trusted", holes="fill")
    apart = request.make(moment, tmp_path / "apart", repair=repair)  # red, green and blue: no two frames agree
    assert apart["kept_share"] == 0 and apart["real_share"] > 0.1
    paint_pictures(moment, [(90, 90, 90)] * 3)
    asked = request.make(moment, tmp_path / "alike", repair=repair)
    level, mask, src, filled = (np.load(tmp_path / "alike" / f"{n}.npy") for n in ("trust", "mask", "src", "fill"))
    assert 0 < asked["kept_share"] < asked["real_share"]
    assert (level[mask] == trust.GONE).all() and (level[~mask] > trust.GONE).all()
    assert asked["kept_share"] == pytest.approx((level == trust.KEPT).mean(), abs=1e-3)
    assert np.array_equal(filled[level == trust.KEPT], src[level == trust.KEPT])
    assert np.abs(filled.astype(int) - 90).max() <= 4  # one colour everywhere: the room's open top is under no sky


def test_a_room_whose_ceiling_was_not_scanned_gets_no_sky(moment: Path, tmp_path: Path, small: None) -> None:
    for k in range(3):  # blue above the horizon, where the room is open
        picture = np.full((room.PICTURE[1], room.PICTURE[0], 3), 90, np.uint8)
        picture[: room.PICTURE[1] // 3] = (60, 90, 220)
        Image.fromarray(picture).save(moment / "mesh" / "frames" / f"{k:06d}.jpg", quality=95)
    top = {}
    for name, sky in (("outdoors", 0.2), ("indoors", 0.0)):
        (moment / "capture").mkdir(exist_ok=True)
        (moment / "capture" / "capture.json").write_text(json.dumps({"sky": sky}))
        request.make(moment, tmp_path / name, repair=request.Repair(holes="fill"))
        mask = np.load(tmp_path / name / "mask.npy")
        top[name] = np.load(tmp_path / name / "fill.npy")[0, 0][mask[0, 0]].mean(0)
    assert top["outdoors"][2] > top["outdoors"][0] + 100  # the sky's blue
    assert top["indoors"][2] < top["outdoors"][2]  # the walls' own colours run up instead


def test_the_references_are_the_keyframes_that_saw_the_most_with_few_people(
    moment: Path, tmp_path: Path, small: None
) -> None:
    asked = request.make(moment, tmp_path / "all", repair=request.Repair(references=9))
    assert 1 <= asked["references"] <= request.MOST_REFERENCES
    assert len(list((tmp_path / "all").glob("reference_*.jpg"))) == asked["references"] == len(asked["reference_t"])
    # The first keyframe stands farthest back and sees the most of the room...
    assert asked["reference_t"][0] == room.KEYFRAMES[0][0]
    first = np.asarray(Image.open(tmp_path / "all" / "reference_0.jpg").convert("RGB")).reshape(-1, 3)
    assert np.abs(first.astype(int) - room.KEYFRAMES[0][1]).max() <= 4
    # ... until most of its picture is people.
    index = moment / "mesh" / "frames" / "index.json"
    listed = json.loads(index.read_text())
    listed["frames"][0]["mover"] = "000000.mover.png"
    index.write_text(json.dumps(listed))
    crowd = np.full((36, 64), 255, np.uint8)
    crowd[:2] = 0
    Image.fromarray(crowd).save(moment / "mesh" / "frames" / "000000.mover.png")
    again = request.make(moment, tmp_path / "again", repair=request.Repair(references=1))
    assert again["references"] == 1 and again["reference_t"][0] != room.KEYFRAMES[0][0]
