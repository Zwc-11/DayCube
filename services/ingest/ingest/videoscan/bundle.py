"""The scan's cameras put right by what their pictures share, and each view's depth put on what the cameras then see.

The pose model looks at a few keyframes at a time and ``join`` lays its windows end to end: nothing makes the camera of one
window agree with the pictures of another, and a surface that two keyframes see lands in two places. Here the keyframes'
pictures say where they agree. Everything starts from the joined scene and stays in its frame and unit:

1. **Matches** (``matched``): keypoints in every keyframe (none on a person), matched between keyframes that stand near each other in
   the walk and between those whose cameras look at the same surfaces (``pairs``: that is where a walk that comes back is tied
   to its beginning). A pair's matches are kept where one motion of the camera explains them (``verified``): a walker's do not.
2. **Tracks** (``tracks``): the matches that chain through several pictures are one point of the scene.
3. **Adjustment** (``adjust``): every camera, one focal length and every point moved together until the points land on their keypoints
   (bundle adjustment), while the pose model's own word holds what the matches do not say: how deep each point lies in each
   view (up to a scale of that view's), and how each camera stands to the one before it. In a crowd, a blur or before a plain floor a keyframe has
   few matches or none: it goes with its neighbours, and does not keep the others from being put right. That is why this is done here,
   in numpy, and not by COLMAP's solver, which was used first and takes neither: on a real walk through a crowd it could adjust 23 of 58
   keyframes together, and what tied them was so weak in places that the scale of the walk slipped by three times.
   Where the walk falls apart all the same (``parts``), the frames of the video between two such keyframes are matched and adjusted too (``Between``),
   as cameras that nothing is answered of: at a tenth of a second from one to the next they see the same things.
4. **Depth** (``depth_fields``): each view's depth map times a smooth ratio, which passes through what each point it sees says there (the
   point's depth in the adjusted camera over the map's) and makes views that see the same surface agree. The model gets a view's scale wrong,
   and near against far as well.
5. **Guard** (``refine``): a tenth of the matches is kept back from all this. The new cameras are used only when those lie nearer to where the
   cameras say they can than they did, and no camera moved further than ``MOVED_MAX`` of the walk or turned more than ``TURNED_MAX_DEG`` against its neighbour.
   Else the scene stays as it was, and the record says why.

``refine`` runs in the poses environment (``items/poses.py --serve``, the request ``refine``), which loads this file by its path:
``ingest`` cannot be imported there, so nothing of it is imported here. It is numpy, and COLMAP (``pycolmap``, BSD) inside ``verified``.
``put_right`` is the scan's side: it asks, and never fails a scan. ``track`` asks for the frames between two keyframes, which are held ``still``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Protocol

import numpy as np

NEAR = 3  # each keyframe is matched with this many after it, whatever their cameras say
FAR = 4  # ... and with this many more, spread over all those that share its surfaces
SHARED_MIN = 0.25  # two keyframes share surfaces when this much of each one's picture is in the other's
OVERLAP_STEP = 8  # every this many pixels of a depth map is asked whether another view has it
HIDDEN = 0.3  # a place is hidden from a view whose own surface there is nearer or further by more than this share
VERIFY_PX = 2.0  # a match lies within this of where the pair's motion puts it
MATCHES_MIN = 15  # a pair with fewer verified matches says nothing (COLMAP's ``min_num_inliers``)
# ... and two keyframes of a scan want this many: on a real walk rows of equal lamps gave pairs that see nothing in common up to 22 which one motion
# explains, each pair another motion. Pictures a tenth of a second apart have too much in common for that.
KEY_MATCHES_MIN = 30
HELD_BACK = 0.1  # the share of every pair's matches that the adjustment never sees, for the guard
# A keyframe's own matches put it right when so many of its keypoints hold; else its neighbours and the model do.
VIEW_POINTS_MIN = 20
# ... and this share of a walk's keyframes must be put right by their own. On the simulated walk with the matches of some of its 16 taken away, the
# cameras came nearer to the truth with half of them left (from 18 cm out to 6), and further from it with 5 left (91 cm), far apart.
TIED_SHARE_MIN = 0.4
LINK_POINTS_MIN = 12  # points that two parts of a walk both show, for the one to say where the other stands
# The furthest a camera may move, as a share of the length of the walk. On a real walk the right answer moved one by 5%. On the simulated walk
# with the matches of some of its 16 keyframes taken away, 60 ways, answers up to 11% were no worse than the others; one of 16% was 1 m wrong.
MOVED_MAX = 0.15
# The same between two keyframes held still, as a share of the length of the window: a metre or two, of which the pose model puts a camera
# wrong by a good part. Right answers moved one by up to 39% on the simulated walk's 55 windows.
MOVED_BETWEEN_MAX = 0.5
TURNED_MAX_DEG = 15.0  # the most a camera's turn from the one before it may change (5 degrees on the real walk)
EDGE = 0.06  # ``join.EDGE``: depth changing faster than this share of itself from a pixel to the next is a silhouette
ANGLE_MIN_DEG = 1.5  # a point's depth is known when two of its rays meet at this angle (COLMAP's ``min_angle``)
FIELD = (8, 5)  # columns and rows of the grid of ratios a view's depth map is put right by
FIELD_POINTS_MIN = 20  # a view with fewer points bends as if it had so many; two views that share fewer places say nothing of each other
FIELD_NEAR = 6  # views each view's depth is held to (``settle.NEIGHBOURS``)
FIELD_PLACES = 42  # ... at so many places across its map
AGREE = 10.0  # what a pair of views that see the same surface weighs, in points
STIFF = 0.003  # how much a step between two neighbours of the grid costs, against the points' misses: a share of their number
LOOSE = 1e-6  # the same for a grid's distance from where it began
HELD = 1e4  # and for a map that is right as it is
FITS = 4
# The pose model's own word, as standard deviations. A camera's turn from the one before it (measured on the simulated walk: 0.3 to 1 degree)
# and its step, as a share of the step (measured on two simulated walks, along each axis: 9% and 4%) and of the scene's median depth; the scale
# of a view's depth (4 to 6% there). With the step held half as firmly as measured, walks whose matches fall apart into pieces came out worse
# than the pose model had them 18 times of 51, and 5 of 52 so.
TURN_SD_DEG, STEP_SD, STEP_FLOOR, SCALE_SD = 1.0, 0.07, 0.005, 0.05
POINTS_MIN_LENS = 150  # with fewer points the lens stays the pose model's: found by fewer it was up to 6% out, from 150 up within 0.9%
# A step is often right and now and then not at all: on a real walk beside a man who kept pace the model made steps of 0.8 m a second a quarter as long. One
# that is further off than so many of its standard deviations is listened to less and less (Cauchy's loss): what is large there says the depth.
STEP_LOSS = 2.0
STEPS, TOLERANCE = 20, 1e-6  # of a round, at the most; and the share of the cost a step must save for another to follow
DAMP, DAMP_LESS, DAMP_MORE, TRIES = 1e-4, 5.0, 8.0, 6  # Levenberg and Marquardt's: chosen, not measured
CHUNK = 2048  # points whose part of the sums is made at once: what a long walk may ask of memory
TINY = 1e-9
BEHIND_PX = 1000.0  # what the record counts a point for that lies behind a camera which shows it
PRIOR = 1e-4  # how much a point's starting place weighs against a ray (1) when it is placed


class Round(NamedTuple):
    """One pass of the adjustment: the scale of the robust loss, in pixels of the keyframe pictures (640 on the long side); how far a point may
    land from its keypoint, as the pass begins, for the keypoint to be heard in it (and twice that from any other of its own); the standard deviation of the pose model's depth at a
    point (a share of it); and whether the focal length is adjusted with the rest."""

    loss_px: float
    hear_px: float
    depth_sd: float
    lens: bool


# The start is up to a few degrees out, which is 10 px a degree, so the first pass hears keypoints that far off, each a little. Those of points that lie
# further off in any view are left out, whole points at a time: they are mostly on somebody who walks. With all heard in the first pass, a walker
# with a quarter of the matches in the tests' hall took the cameras along: 1.7 m between two that were held, and 5 degrees in a walk; so it is
# under a centimetre and 0.03.
ROUNDS = (
    Round(2.0, 32.0, 1.0, False), Round(2.0, 8.0, 1.0, False), Round(2.0, 4.0, 0.3, True), Round(1.0, 2.0, 1.0, True),
)  # fmt: skip
# A frame between two keyframes begins on the straight way from the one to the other. It may leave it by so much (the turn, and the step as a share of
# itself): the camera whips round there. Chosen, not measured.
BETWEEN_TURN_SD_DEG, BETWEEN_STEP_SD = 5.0, 0.5
BETWEEN_NEAR = 3  # each picture of a gap (its two keyframes too) is matched with this many after it
KEEP_PX = 2.0  # a keypoint holds when its point lands this near in the end


class Matcher(Protocol):
    """The keypoint and matching models, as ``refine`` asks them."""

    names: tuple[str, ...]

    def detect(self, picture: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, Any]:
        """The keypoints (k, 2) of an RGB ``picture``, in pixels from its corner (a pixel's centre is at .5), where ``keep``
        (h, w; bool) is true, and whatever ``match`` needs of them."""

    def match(self, a: Any, b: Any) -> np.ndarray:
        """Which keypoints of two pictures are the same place: (m, 2) indices."""


class Seen(NamedTuple):
    """The keypoints that show the scene's points: one row each."""

    point: np.ndarray  # (m,) which point, 0 to ``count``
    view: np.ndarray  # (m,) in which keyframe
    xy: np.ndarray  # (m, 2) where, px from the picture's corner
    count: int

    def where(self, ok: np.ndarray) -> Seen:
        """The rows ``ok``, without the points that fewer than two views are left to show."""
        ok = ok & (np.bincount(self.point[ok], minlength=self.count)[self.point] >= 2)
        return self._replace(point=self.point[ok], view=self.view[ok], xy=self.xy[ok])


class Cameras(NamedTuple):
    c2w: np.ndarray  # (n, 4, 4) camera to world, OpenCV axes
    focal: np.ndarray  # (n,) px of the picture
    centre: np.ndarray  # (2,) px


class Between(NamedTuple):
    """Frames of the video between keyframes that share too little, to carry the matches from the one to the other. They are cameras of the
    adjustment, and not of the scene."""

    pictures: np.ndarray  # (m, H, W, 3) of the keyframes' size, in the order of time
    after: np.ndarray  # (m,) the keyframe each follows
    share: np.ndarray  # (m,) how much of the time from that keyframe to the next has gone
    people: np.ndarray | None  # (m, any size) not 0 where a person is


def among(start: Cameras, between: Between) -> Cameras:
    """``start`` with the frames ``between`` after them, each on the straight way from its keyframe to the next."""
    a, b, share = start.c2w[between.after], start.c2w[between.after + 1], between.share[:, None]
    c2w = np.tile(np.eye(4), (len(a), 1, 1))
    c2w[:, :3, :3] = a[:, :3, :3] @ turns(share * turn_vectors(a[:, :3, :3].transpose(0, 2, 1) @ b[:, :3, :3]))
    c2w[:, :3, 3] = (1 - share) * a[:, :3, 3] + share * b[:, :3, 3]
    focal = np.where(between.share < 0.5, start.focal[between.after], start.focal[between.after + 1])
    return Cameras(np.concatenate([start.c2w, c2w]), np.concatenate([start.focal, focal]), start.centre)


def chains(n: int, after: np.ndarray) -> list[list[int]]:
    """The views of each gap of ``n`` keyframes in the order of time: a keyframe, the frames ``after`` it (numbered from ``n`` on), the next; and
    on through the gap after that where there is one, so that matches can pass a keyframe that shows too little itself."""
    out: list[list[int]] = []
    for k in np.unique(after).tolist():
        if not out or out[-1][-1] != k:
            out.append([k])
        out[-1] += [*(n + np.flatnonzero(after == k)).tolist(), k + 1]
    return out


# ---- which pictures to match -------------------------------------------------------------------------------------


def lifted(scene: dict, view: np.ndarray, u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The world points (m, 3) at the map pixels (``u``, ``v``; from the corner) of the views ``view``, at ``depth``."""
    K, c2w = scene["K"][view], scene["c2w"][view]
    cam = np.stack([(u - K[:, 0, 2]) / K[:, 0, 0] * depth, (v - K[:, 1, 2]) / K[:, 1, 1] * depth, depth], 1)
    return np.einsum("mij,mj->mi", c2w[:, :3, :3], cam) + c2w[:, :3, 3]


def shares(scene: dict) -> np.ndarray:
    """How much of keyframe i's picture keyframe j has too, by the pose model's own cameras and depth: (n, n), the lower of the
    two ways round. A place counts when it falls in the other's picture and is not hidden there (``HIDDEN``)."""
    n, (h, w) = len(scene["c2w"]), scene["depth"].shape[1:]
    v, u = (a.ravel() for a in np.mgrid[OVERLAP_STEP // 2 : h : OVERLAP_STEP, OVERLAP_STEP // 2 : w : OVERLAP_STEP])
    out = np.eye(n)
    for i in range(n):
        points = lifted(scene, np.full(len(u), i), u + 0.5, v + 0.5, scene["depth"][i][v, u])
        for j in range(n):
            cam = (points - scene["c2w"][j][:3, 3]) @ scene["c2w"][j][:3, :3]
            z, K = np.maximum(cam[:, 2], 1e-9), scene["K"][j]
            x, y = cam[:, 0] / z * K[0, 0] + K[0, 2], cam[:, 1] / z * K[1, 1] + K[1, 2]
            inside = (cam[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            theirs = scene["depth"][j][np.where(inside, y, 0).astype(int), np.where(inside, x, 0).astype(int)]
            out[i, j] = (inside & (np.abs(theirs / z - 1) < HIDDEN)).mean()
    return np.minimum(out, out.T)


def pairs(shared: np.ndarray) -> list[tuple[int, int]]:
    """The keyframes to match with each other (i < j): each with the ``NEAR`` after it, and with ``FAR`` of the others that share
    ``SHARED_MIN`` of its picture (``shares``), spread evenly over them in the order of the walk, so that some are near and some
    are as far off as the same surfaces are seen."""
    n = len(shared)
    out = {(i, j) for i in range(n) for j in range(i + 1, min(i + NEAR, n - 1) + 1)}
    for i in range(n):
        others = [j for j in range(n) if abs(j - i) > NEAR and shared[i, j] >= SHARED_MIN]
        for k in np.unique(np.linspace(0, len(others) - 1, min(FAR, len(others))).round().astype(int)):
            out.add((min(i, others[k]), max(i, others[k])))
    return sorted(out)


# ---- matches and tracks -----------------------------------------------------------------------------------------


def camera(focal: float, size: tuple[int, int]) -> Any:
    """COLMAP's camera of a picture of ``size`` (width, height): square pixels, the axis through the middle."""
    import pycolmap

    w, h = size
    return pycolmap.Camera(model="SIMPLE_PINHOLE", width=w, height=h, params=[focal, w / 2, h / 2], camera_id=1)


def verified(lens: Any, a: np.ndarray, b: np.ndarray, index: np.ndarray) -> np.ndarray:
    """The matches ``index`` (m, 2) between the keypoints ``a`` and ``b`` that one motion of the camera explains, within
    ``VERIFY_PX`` (COLMAP's two-view geometry: an essential matrix, or a homography for a flat scene or a pan); none when they are
    fewer than ``MATCHES_MIN``."""
    import pycolmap

    none = np.zeros((0, 2), np.int64)
    if len(index) < MATCHES_MIN:
        return none
    options = pycolmap.TwoViewGeometryOptions()
    options.min_num_inliers = MATCHES_MIN
    options.detect_watermark = False
    options.ransac.max_error = VERIFY_PX
    options.ransac.random_seed = 0
    found = pycolmap.estimate_calibrated_two_view_geometry(lens, a, lens, b, index.astype(np.uint32), options)
    kept = np.asarray(found.inlier_matches, np.int64).reshape(-1, 2)
    return kept if len(kept) >= MATCHES_MIN else none


def components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For ``count`` things of which ``a[k]`` and ``b[k]`` belong together, the lowest number in each one's group."""
    label = np.arange(count)
    while True:
        low, after = np.minimum(label[a], label[b]), label.copy()
        np.minimum.at(after, a, low)
        np.minimum.at(after, b, low)
        after = after[after]
        if (after == label).all():
            return label
        label = after


def tracks(points: list[np.ndarray], found: dict[tuple[int, int], np.ndarray]) -> Seen:
    """The points of the scene that the verified matches ``found`` make of the keypoints ``points`` of each picture: matches chained
    through the pictures. A chain that comes to two keypoints of one picture is a wrong match somewhere, and is left out."""
    first = np.concatenate([[0], np.cumsum([len(p) for p in points])])
    view, xy = np.repeat(np.arange(len(points)), np.diff(first)), np.concatenate(points)
    a = np.concatenate([first[i] + m[:, 0] for (i, _), m in found.items()])
    b = np.concatenate([first[j] + m[:, 1] for (_, j), m in found.items()])
    label = components(first[-1], a, b)
    used = np.unique(np.concatenate([a, b]))
    pair = label[used] * len(points) + view[used]  # one number for a (point, picture)
    _, at, times = np.unique(pair, return_inverse=True, return_counts=True)
    twice = np.zeros(first[-1], bool)
    twice[label[used][times[at] > 1]] = True
    used = used[~twice[label[used]]]
    names, point = np.unique(label[used], return_inverse=True)
    return Seen(point, view[used], xy[used], len(names))


class Back(NamedTuple):
    """Matches that the adjustment does not see: where each place is in the two pictures that show it."""

    views: np.ndarray  # (k, 2) which two
    xy: np.ndarray  # (k, 2, 2) px from the pictures' corners


def matched(
    pictures: Sequence[np.ndarray], keep: Sequence[np.ndarray] | None, scene: dict, lens: Any, matcher: Matcher,
    gaps: Sequence[Sequence[int]] = (), least: int = 0,
) -> tuple[Seen, Back, dict]:  # fmt: skip
    """The scene's points as the keyframes show them; every so many of each pair's matches, kept back from them (``HELD_BACK``); and how many
    pairs were matched and matches found and verified."""
    found = [matcher.detect(p, None if keep is None else keep[k]) for k, p in enumerate(pictures)]
    points = [np.asarray(xy, np.float64).reshape(-1, 2) for xy, _ in found]
    near = pairs(shares(scene))
    across = {(min(a, b), max(a, b)) for g in gaps for k, a in enumerate(g) for b in g[k + 1 : k + 1 + BETWEEN_NEAR]}
    todo, kept, raw, views, places = (
        near + sorted(across - set(near)),
        {},
        0,
        [np.zeros((0, 2), int)],
        [np.zeros((0, 2, 2))],
    )
    for i, j in todo:
        index = matcher.match(found[i][1], found[j][1])
        raw += len(index)
        good = verified(lens, points[i], points[j], index)
        if not len(good) or len(good) < least and max(i, j) < len(scene["c2w"]):
            continue
        # Of a pair with a frame between two keyframes nothing is kept back: there are few, and they are not what is judged.
        back = (np.arange(len(good)) % round(1 / HELD_BACK) == 0) & (max(i, j) < len(scene["c2w"]))
        kept[i, j] = good[~back]
        views.append(np.tile([i, j], (back.sum(), 1)))
        places.append(np.stack([points[i][good[back, 0]], points[j][good[back, 1]]], 1))
    held_back = Back(np.concatenate(views), np.concatenate(places))
    counts = {"pairs": len(todo), "matched": raw, "matches": sum(map(len, kept.values())) + len(held_back.views)}
    if not kept:
        return Seen(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), 0), held_back, counts
    return tracks(points, kept), held_back, counts


# ---- the adjustment ---------------------------------------------------------------------------------------------


def rays(seen: Seen, cameras: Cameras) -> np.ndarray:
    """The unit direction in the world of each row of ``seen``, from its camera."""
    d = np.column_stack([(seen.xy - cameras.centre) / cameras.focal[seen.view, None], np.ones(len(seen.view))])
    d = np.einsum("mij,mj->mi", cameras.c2w[seen.view, :3, :3], d)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def placed(seen: Seen, cameras: Cameras, start: np.ndarray, weight: np.ndarray | float = 1.0) -> np.ndarray:
    """Each point (``count``, 3) where its rays come nearest to each other (each heard by its ``weight``), pulled by ``PRIOR`` to its ``start``: what decides
    where a point lies along rays that are all but the same."""
    d, eye = rays(seen, cameras), cameras.c2w[seen.view, :3, 3]
    across = (np.eye(3) - d[:, :, None] * d[:, None, :]) * np.broadcast_to(weight, len(d))[:, None, None]
    A = np.tile(PRIOR * np.eye(3), (seen.count, 1, 1))
    b = PRIOR * start
    np.add.at(A, seen.point, across)
    np.add.at(b, seen.point, np.einsum("mij,mj->mi", across, eye))
    return np.linalg.solve(A, b[..., None])[..., 0]


def misses(seen: Seen, cameras: Cameras, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far (px) each row's point lands from its keypoint (infinite behind the camera), and its depth there."""
    c2w = cameras.c2w[seen.view]
    cam = np.einsum("mji,mj->mi", c2w[:, :3, :3], points[seen.point] - c2w[:, :3, 3])
    z = np.maximum(cam[:, 2], 1e-9)
    at = cam[:, :2] / z[:, None] * cameras.focal[seen.view, None] + cameras.centre
    return np.where(cam[:, 2] > 1e-9, np.linalg.norm(at - seen.xy, axis=1), np.inf), cam[:, 2]


def cross(v: np.ndarray) -> np.ndarray:
    """The matrices (..., 3, 3) that take the cross product with the vectors ``v`` (..., 3)."""
    out = np.zeros((*v.shape, 3))
    x, y, z = np.moveaxis(v, -1, 0)
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 0], out[..., 1, 2], out[..., 2, 0], out[..., 2, 1] = -z, y, z, -x, -y, x
    return out


def turns(v: np.ndarray) -> np.ndarray:
    """The rotation matrices (..., 3, 3) of axes times angles (..., 3; radians): Rodrigues' formula."""
    angle = np.linalg.norm(v, axis=-1)[..., None, None]
    safe = np.maximum(angle, TINY)
    K = cross(v)
    return np.eye(3) + np.where(angle > TINY, np.sin(angle) / safe, 1) * K + (1 - np.cos(angle)) / safe**2 * K @ K


def turn_vectors(R: np.ndarray) -> np.ndarray:
    """The axes times angles of rotation matrices (..., 3, 3) of less than half a turn."""
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    twice_sine = np.linalg.norm(v, axis=-1)
    angle = np.arctan2(twice_sine, np.trace(R, axis1=-2, axis2=-1) - 1)
    return v / np.maximum(twice_sine, TINY)[..., None] * angle[..., None]


class State(NamedTuple):
    """What the adjustment moves."""

    R: np.ndarray  # (n, 3, 3) world to camera
    t: np.ndarray  # (n, 3)
    scale: np.ndarray  # (n,) logs: how much deeper the scene is in each view than its depth map says
    focal: float
    points: np.ndarray  # (count, 3)


class Misses(NamedTuple):
    """How far a state is from everything that is said of it."""

    cam: np.ndarray  # (m, 3) each row's point in its camera
    seen: np.ndarray  # (m,) bool: the point is in front of the camera
    px: np.ndarray  # (m, 2) from the keypoint
    depth: np.ndarray  # (m,) from the map's depth, in its standard deviations; 0 where the map says nothing
    turn: np.ndarray  # (l, 3, 3) for each two cameras of ``links`` the second's turn from the first, now
    step: np.ndarray  # (l, 3) and its step
    pose: np.ndarray  # (l, 6) both from what the pose model said, in standard deviations


class Adjustment:
    """The sum that ``adjust`` makes small: over the rows of ``seen``, the distance of each point from its keypoint and its depth from the
    map's ``depth`` there (0 where that is not to be heard), both through a robust loss (Cauchy's); and over the views, their scales and
    their steps from one to the next as ``start`` has them."""

    def __init__(
        self, seen: Seen, depth: np.ndarray, start: Cameras, still: Sequence[int], gaps: Sequence[Sequence[int]] = ()
    ) -> None:
        self.seen, self.known, self.centre, self.views = seen, depth > 0, start.centre, len(start.c2w)
        self.heard = np.ones(len(seen.view), bool)  # the rows that count in this round
        self.log_depth = np.log(np.maximum(depth, TINY))
        self.middle = float(np.median(depth[self.known])) if self.known.any() else 1.0
        w2c = np.linalg.inv(start.c2w)
        self.R, self.t = w2c[:, :3, :3], w2c[:, :3, 3]
        # The keyframes are each tied to the next, and the frames between them one after another.
        n = self.views - len({v for g in gaps for v in g if v > max(g[0], g[-1])})
        loose = [two for g in gaps for two in zip(g, g[1:], strict=False)]
        self.links = np.array([(k, k + 1) for k in range(n - 1)] + loose).reshape(-1, 2).T
        self.turn, self.step = self.steps(self.R, self.t)
        firm = (np.arange(self.links.shape[1]) < n - 1)[:, None]
        step_sd = np.where(firm, STEP_SD, BETWEEN_STEP_SD) * np.linalg.norm(self.step, axis=1, keepdims=True)
        step_sd += STEP_FLOOR * self.middle
        turn_sd = np.radians(np.where(firm, TURN_SD_DEG, BETWEEN_TURN_SD_DEG))
        self.pose_sd = np.repeat(np.concatenate([turn_sd, step_sd], 1), 3, axis=1)
        self.free = np.ones(7 * self.views + 1, bool)  # each camera's turn, place and scale, then the lens
        for k in still or (0,):  # with none held, the first keeps the scene where it is
            self.free[7 * k : 7 * k + 6] = False

    def steps(self, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.links
        turn = R[b] @ R[a].transpose(0, 2, 1)
        return turn, t[b] - np.einsum("kij,kj->ki", turn, t[a])

    def misses(self, at: State, how: Round) -> Misses:
        point, view = self.seen.point, self.seen.view
        cam = np.einsum("mij,mj->mi", at.R[view], at.points[point]) + at.t[view]
        front = cam[:, 2] > 0.01 * self.middle
        z = np.where(front, cam[:, 2], self.middle)
        px = np.where(front[:, None], at.focal * cam[:, :2] / z[:, None] + self.centre - self.seen.xy, 0.0)
        depth = np.where(self.known & front, (np.log(z) - self.log_depth - at.scale[view]) / how.depth_sd, 0.0)
        turn, step = self.steps(at.R, at.t)
        off = turn @ self.turn.transpose(0, 2, 1)
        pose = np.concatenate([turn_vectors(off), step - np.einsum("kij,kj->ki", off, self.step)], 1) / self.pose_sd
        return Misses(cam, front, px, depth, turn, step, pose)

    def each(self, miss: Misses, how: Round) -> np.ndarray:
        """What each row costs. A point behind its camera costs as much as one ``BEHIND_PX`` off."""
        square = np.where(miss.seen, (miss.px**2).sum(1), BEHIND_PX**2)
        return self.heard * (how.loss_px**2 * np.log1p(square / how.loss_px**2) + np.log1p(miss.depth**2))

    def cost(self, at: State, miss: Misses, how: Round) -> float:
        far = (miss.pose[:, 3:] ** 2).sum(1)
        pose = (miss.pose[:, :3] ** 2).sum() + STEP_LOSS**2 * np.log1p(far / STEP_LOSS**2).sum()
        return float(self.each(miss, how).sum() + pose + ((at.scale / SCALE_SD) ** 2).sum())

    def begun(self, at: State, how: Round) -> State:
        """``at`` with each point where its rays meet, or where those of them do that its place now agrees with, if it costs less there; and
        the keypoints to be heard in the round ``how`` that begins there (``hear_px``)."""
        self.heard[:] = True
        c2w = np.tile(np.eye(4), (self.views, 1, 1))
        c2w[:, :3, :3], c2w[:, :3, 3] = at.R.transpose(0, 2, 1), -np.einsum("kji,kj->ki", at.R, at.t)
        cameras = Cameras(c2w, np.full(self.views, at.focal), self.centre)
        miss = self.misses(at, how)
        agree = np.where(miss.seen, 1 / (1 + (miss.px**2).sum(1) / how.loss_px**2), 0.0)
        for weight in (np.ones(len(agree)), agree):
            other = at._replace(points=placed(self.seen, cameras, at.points, weight))
            costs = [
                np.bincount(self.seen.point, self.each(self.misses(s, how), how), self.seen.count) for s in (at, other)
            ]
            at = at._replace(points=np.where((costs[1] < costs[0])[:, None], other.points, at.points))
        miss = self.misses(at, how)
        off = np.where(miss.seen, np.linalg.norm(miss.px, axis=1), np.inf)
        worst = np.zeros(self.seen.count)
        np.maximum.at(worst, self.seen.point, off)
        self.heard = (off <= how.hear_px) & (worst <= 2 * how.hear_px)[self.seen.point]
        return at

    def equations(self, at: State, miss: Misses, how: Round) -> tuple[np.ndarray, ...]:
        """The normal equations of one step (Gauss and Newton's, the robust loss as weights): ``H`` and ``g`` of the cameras and the lens,
        ``V`` and ``e`` of each point, and each row's part ``W`` (m, 8, 3) of what lies between a camera (7), the lens (1) and a point."""
        view, point, n, size = self.seen.view, self.seen.point, self.views, len(self.free)
        z = np.where(miss.seen, miss.cam[:, 2], self.middle)
        there = miss.seen & self.heard
        weight = np.where(there, 1 / (1 + (miss.px**2).sum(1) / how.loss_px**2), 0.0)
        by_depth = np.where(self.known & there, 1 / (1 + miss.depth**2), 0.0)
        by_cam = np.zeros((len(view), 3, 3))  # of the two pixels and the depth, by the point's place in the camera
        by_cam[:, 0, 0] = by_cam[:, 1, 1] = at.focal / z
        by_cam[:, :2, 2] = -at.focal * miss.cam[:, :2] / z[:, None] ** 2
        by_cam[:, 2, 2] = 1 / z / how.depth_sd
        by_view = np.zeros((len(view), 3, 8))  # by the camera's turn, step and scale, and the lens (its log)
        by_view[:, :, :3], by_view[:, :, 3:6] = -by_cam @ cross(miss.cam), by_cam
        by_view[:, 2, 6] = -1 / how.depth_sd
        by_view[:, :2, 7] = at.focal * miss.cam[:, :2] / z[:, None]
        root = np.sqrt(np.column_stack([weight, weight, by_depth]))
        off = root * np.column_stack([miss.px, miss.depth])
        by_view, by_point = by_view * root[:, :, None], by_cam @ at.R[view] * root[:, :, None]
        H, g = np.zeros((size, size)), np.zeros(size)
        blocks, sums = np.zeros((n, 8, 8)), np.zeros((n, 8))
        np.add.at(blocks, view, by_view.transpose(0, 2, 1) @ by_view)
        np.add.at(sums, view, np.einsum("mij,mi->mj", by_view, off))
        for k in range(n):
            own = [*range(7 * k, 7 * k + 7), size - 1]
            H[np.ix_(own, own)] += blocks[k]
            g[own] += sums[k]
        scales = np.arange(6, size - 1, 7)
        H[scales, scales] += 1 / SCALE_SD**2
        g[scales] += at.scale / SCALE_SD**2
        carried = np.zeros((len(miss.turn), 6, 6))  # how the one before moves the step to the next
        carried[:, :3, :3] = carried[:, 3:, 3:] = miss.turn
        carried[:, 3:, :3] = cross(miss.step) @ miss.turn
        for k, (i, j) in enumerate(self.links.T):
            trust = np.ones(6)
            trust[3:] = 1 / np.sqrt(1 + (miss.pose[k, 3:] ** 2).sum() / STEP_LOSS**2)
            by_two = np.concatenate([-carried[k], np.eye(6)], 1) * (trust / self.pose_sd[k])[:, None]
            two = [*range(7 * i, 7 * i + 6), *range(7 * j, 7 * j + 6)]
            H[np.ix_(two, two)] += by_two.T @ by_two
            g[two] += by_two.T @ (trust * miss.pose[k])
        V, e = np.zeros((self.seen.count, 3, 3)), np.zeros((self.seen.count, 3))
        np.add.at(V, point, by_point.transpose(0, 2, 1) @ by_point)
        np.add.at(e, point, np.einsum("mij,mi->mj", by_point, off))
        return H, g, V, e, by_view.transpose(0, 2, 1) @ by_point

    def step_by(self, system: tuple[np.ndarray, ...], damp: float, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The step that solves ``system``, damped: of the cameras and the lens (the points summed out of their equations), and of the points."""
        H, g, V, e, W = system
        size = len(g)
        ridge = TINY * (1 + np.trace(V, axis1=1, axis2=2))
        inverse = np.linalg.inv(V * (1 + damp * np.eye(3)) + ridge[:, None, None] * np.eye(3))
        S, b = H * (1 + damp * np.eye(size)), g.copy()
        columns = np.concatenate([7 * self.seen.view[:, None] + np.arange(7), np.full((len(W), 1), size - 1)], 1)

        def between(first: int) -> tuple[slice, np.ndarray]:
            """What lies between the cameras and the points from ``first`` on: (points, size, 3)."""
            some = slice(first, min(first + CHUNK, len(V)))
            mine = (self.seen.point >= some.start) & (self.seen.point < some.stop)
            dense = np.zeros((some.stop - some.start, size, 3))
            np.add.at(dense, (self.seen.point[mine][:, None] - first, columns[mine]), W[mine])
            return some, dense

        for some, dense in map(between, range(0, len(V), CHUNK)):
            through = dense @ inverse[some]
            S -= np.tensordot(through, dense, axes=((0, 2), (0, 2)))
            b -= np.einsum("mpi,mi->p", through, e[some])
        move, at = np.zeros(size), np.flatnonzero(free)
        move[at] = -np.linalg.solve(S[np.ix_(at, at)] + TINY * np.trace(S) / size * np.eye(len(at)), b[at])
        points = np.zeros_like(e)
        for some, dense in map(between, range(0, len(V), CHUNK)):
            points[some] = -np.einsum("mij,mj->mi", inverse[some], e[some] + np.einsum("mpi,p->mi", dense, move))
        return move, points

    def moved(self, at: State, move: np.ndarray, points: np.ndarray) -> State:
        each = move[:-1].reshape(self.views, 7)
        turn = turns(each[:, :3])
        t = np.einsum("kij,kj->ki", turn, at.t) + each[:, 3:6]
        return State(turn @ at.R, t, at.scale + each[:, 6], at.focal * float(np.exp(move[-1])), at.points + points)


def adjust(
    seen: Seen,
    depth: np.ndarray,
    start: Cameras,
    points: np.ndarray,
    still: Sequence[int] = (),
    gaps: Sequence[Sequence[int]] = (),
) -> tuple[Cameras, np.ndarray, np.ndarray]:
    """The cameras with one focal length, the points and each view's scale (its log; ``State``) after ``ROUNDS``: Levenberg and Marquardt's
    steps down ``Adjustment``'s sum. The cameras ``still`` and with them the lens stay as they are."""
    sum_, damp = Adjustment(seen, depth, start, still, gaps), DAMP
    at = State(sum_.R, sum_.t, np.zeros(len(start.c2w)), float(np.median(start.focal)), points)
    lens = not still and len(np.unique(seen.point)) >= POINTS_MIN_LENS
    for how in ROUNDS:
        at, free = sum_.begun(at, how), sum_.free.copy()
        free[-1] = lens and how.lens
        miss = sum_.misses(at, how)
        cost = sum_.cost(at, miss, how)
        for _ in range(STEPS):
            system, better = sum_.equations(at, miss, how), None
            for _ in range(TRIES):
                other = sum_.moved(at, *sum_.step_by(system, damp, free))
                other_miss = sum_.misses(other, how)
                other_cost = sum_.cost(other, other_miss, how)
                if other_cost < cost:
                    better, damp = other, max(damp / DAMP_LESS, TINY)
                    break
                damp *= DAMP_MORE
            if better is None:
                break
            saved, at, miss, cost = (cost - other_cost) / cost, better, other_miss, other_cost
            if saved < TOLERANCE:
                break
    U, _, Vt = np.linalg.svd(at.R)  # a rotation again, after many small turns
    c2w = np.tile(np.eye(4), (len(at.R), 1, 1))
    c2w[:, :3, :3] = (U @ Vt).transpose(0, 2, 1)
    c2w[:, :3, 3] = -np.einsum("kij,kj->ki", c2w[:, :3, :3], at.t)
    return Cameras(c2w, np.full(len(c2w), at.focal), start.centre), at.points, at.scale


# ---- the depth maps ---------------------------------------------------------------------------------------------


def smooth(depth: np.ndarray) -> np.ndarray:
    """Where a depth map (h, w) has no silhouette (``join.edges`` under ``join.EDGE``)."""
    lg = np.log(np.maximum(depth, 1e-6))
    gx, gy = np.abs(np.diff(lg, axis=1, append=lg[:, -1:])), np.abs(np.diff(lg, axis=0, append=lg[-1:]))
    return np.maximum(np.maximum(gx, np.roll(gx, 1, 1)), np.maximum(gy, np.roll(gy, 1, 0))) < EDGE


def at_places(maps: np.ndarray, seen: Seen, size: tuple[int, int]) -> np.ndarray:
    """The value of its view's map (n, h, w) at each row of ``seen``, whose pictures are of ``size`` (width, height)."""
    h, w = maps.shape[1:]
    col, row = (np.clip((seen.xy[:, k] * m / size[k]).astype(int), 0, m - 1) for k, m in enumerate((w, h)))
    return maps[seen.view, row, col]


def smooth_at(depth: np.ndarray, seen: Seen, size: tuple[int, int]) -> np.ndarray:
    """Whether each row of ``seen`` lies away from the silhouettes of its view's depth map."""
    return at_places(np.stack([smooth(d) for d in depth]), seen, size)


def widest(seen: Seen, cameras: Cameras, points: np.ndarray) -> np.ndarray:
    """The widest angle (degrees) between a point's middle ray and any other of its rays, twice: about the widest between two."""
    d = points[seen.point] - cameras.c2w[seen.view, :3, 3]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    middle = np.zeros((seen.count, 3))
    np.add.at(middle, seen.point, d)
    middle /= np.maximum(np.linalg.norm(middle, axis=1, keepdims=True), 1e-12)
    angle, out = np.degrees(np.arccos(np.clip((d * middle[seen.point]).sum(1), -1, 1))), np.zeros(seen.count)
    np.maximum.at(out, seen.point, 2 * angle)
    return out


def bilinear(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """What each node of a ``FIELD`` grid laid over a picture counts for at the places (``u``, ``v``; shares of its width and height):
    (m, nodes), row by row."""
    cols, rows = FIELD
    x, y = np.clip(u, 0, 1) * (cols - 1), np.clip(v, 0, 1) * (rows - 1)
    i, j = np.minimum(x.astype(int), cols - 2), np.minimum(y.astype(int), rows - 2)
    fx, fy, at, out = x - i, y - j, np.arange(len(x)), np.zeros((len(x), cols * rows))
    for down, right, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (0, 1, fx * (1 - fy)),
        (1, 0, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        out[at, (j + down) * cols + i + right] = weight
    return out


def spread(field: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A ``FIELD`` grid's values (rows, columns) over a map of ``size`` (height, width)."""
    h, w = size
    v, u = np.mgrid[0:h, 0:w]
    return (bilinear((u.ravel() + 0.5) / w, (v.ravel() + 0.5) / h) @ field.ravel()).reshape(h, w)


def heard(miss: np.ndarray) -> np.ndarray:
    """What each of some misses weighs in a fit: less from two of their spreads on."""
    return 1 / (1 + (miss / (2 * max(1.4826 * float(np.median(np.abs(miss))), 1e-3))) ** 2)


def stiffness() -> np.ndarray:
    """The sum (nodes, nodes) that a ``FIELD`` grid's bending costs for each place it is fitted to. The last term is there for a sum that
    would have no answer without it."""
    cols, rows = FIELD
    node = np.arange(cols * rows).reshape(rows, cols)
    ends = np.concatenate([np.column_stack([node[:, :-1].ravel(), node[:, 1:].ravel()]),
                           np.column_stack([node[:-1].ravel(), node[1:].ravel()])])  # fmt: skip
    step = np.eye(cols * rows)[ends[:, 0]] - np.eye(cols * rows)[ends[:, 1]]
    return STIFF * step.T @ step + LOOSE * np.eye(cols * rows)


def beside(c2w: np.ndarray) -> list[tuple[int, int]]:
    """Each view with the ``FIELD_NEAR`` that stand nearest to it and look the same way (within 90 degrees)."""
    far = np.linalg.norm(c2w[:, None, :3, 3] - c2w[None, :, :3, 3], axis=2)
    far[(c2w[:, :3, 2] @ c2w[:, :3, 2].T <= 0) | np.eye(len(c2w), dtype=bool)] = np.inf
    return [(i, int(j)) for i in range(len(c2w)) for j in np.argsort(far[i])[:FIELD_NEAR] if np.isfinite(far[i, j])]


def depth_fields(
    seen: Seen, cameras: Cameras, points: np.ndarray, scales: np.ndarray, depth: np.ndarray, size: tuple[int, int],
    free: np.ndarray, still: Sequence[int] = (),
) -> np.ndarray:  # fmt: skip
    """The log of what each view's depth map (n, h, w) is to be multiplied by, as ``FIELD`` grids (n, rows, columns), all of them fitted at
    once: to the points (those a view shows whose rays meet at ``ANGLE_MIN_DEG`` or more: the log of the point's depth over the map's), and to each
    other, so that two views that see the same surface (``beside``; where both are ``free`` (n, h, w), of silhouettes and people) put it
    in the same place. Where a view shows few points its neighbours say what its depth is. ``FITS`` fits from ``scales``, each hearing less of what
    the one before missed. The maps of views held ``still`` are right as they
    are, and the others are fitted to them and to each other alone: how deep a point lies between two keyframes hangs on the step from the one to the
    other, a metre or less and never sure to the half of it."""
    n, (h, w), nodes = len(depth), depth.shape[1:], FIELD[0] * FIELD[1]
    theirs, flat, z = at_places(depth, seen, size), at_places(free, seen, size), misses(seen, cameras, points)[1]
    ok = flat & (theirs > 0) & (z > 0) & (widest(seen, cameras, points)[seen.point] >= ANGLE_MIN_DEG) & (not len(still))
    scales = np.zeros(n) if len(still) else scales
    view, at, said = seen.view[ok], bilinear(*(seen.xy[ok] / size).T), np.log(z[ok] / theirs[ok])
    step = max(w // FIELD_PLACES, 1)
    row, col = (a.ravel() for a in np.mgrid[step // 2 : h : step, step // 2 : w : step])
    places = bilinear((col + 0.5) / w, (row + 0.5) / h)
    f = cameras.focal[:, None] * [w / size[0], h / size[1]]
    fields, stiff, pairs_ = np.repeat(scales[:, None], nodes, 1), stiffness(), beside(cameras.c2w)
    for _ in range(FITS):
        A, b = np.zeros((n * nodes, n * nodes)), np.zeros(n * nodes)
        for k in range(n):
            own, mine = slice(k * nodes, (k + 1) * nodes), view == k
            count = max(int(mine.sum()), FIELD_POINTS_MIN)
            A[own, own] += count * stiff
            b[own] += count * LOOSE * scales[k]
            if k in still:
                A[own, own] += HELD * np.eye(nodes)
            if mine.any():
                weight = heard(said[mine] - at[mine] @ fields[k])[:, None]
                A[own, own] += (at[mine] * weight).T @ at[mine]
                b[own] += (at[mine] * weight).T @ said[mine]
        for i, j in pairs_:
            z = depth[i, row, col] * np.exp(places @ fields[i])
            ray = np.column_stack([(np.column_stack([col, row]) + 0.5 - [w / 2, h / 2]) / f[i], np.ones(len(z))])
            ray = (ray * z[:, None]) @ cameras.c2w[i, :3, :3].T
            there = (ray + cameras.c2w[i, :3, 3] - cameras.c2w[j, :3, 3]) @ cameras.c2w[j, :3, :3]
            deep = np.maximum(there[:, 2], TINY)
            x, y = (there[:, :2] / deep[:, None] * f[j] + [w / 2, h / 2]).T
            into = free[i, row, col] & (there[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            across, down = (np.where(into, a, 0).astype(int) for a in (x, y))
            into &= free[j, down, across]
            theirs_at = bilinear(x[into] / w, y[into] / h)
            off = np.log(depth[j, down, across][into] / deep[into]) + theirs_at @ fields[j]
            near = np.abs(off) < HIDDEN
            if near.sum() < FIELD_POINTS_MIN:
                continue
            nearer = (ray @ cameras.c2w[j, :3, 2] / deep)[into][
                near, None
            ]  # what a step along i's ray is along j's axis
            both = np.concatenate([places[into][near] * nearer, -theirs_at[near]], 1)
            weight = heard(off[near] - np.median(off[near]))[:, None]
            weight *= AGREE / weight.sum()
            two = np.r_[i * nodes : (i + 1) * nodes, j * nodes : (j + 1) * nodes]
            A[np.ix_(two, two)] += (both * weight).T @ both
            b[two] += (both * weight).T @ (both @ np.concatenate([fields[i], fields[j]]) + off[near])
        fields = np.linalg.solve(A, b).reshape(n, nodes)
    return fields.reshape(n, *FIELD[::-1])


# ---- the whole of it --------------------------------------------------------------------------------------------


def moves(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    """The furthest a camera moved, as a share of the length of the walk, and the most that one's turn from the one before it changed
    (degrees): small errors of the pose model's add up along a walk, and a camera far along it may be a good way round from where it was."""
    walked = np.linalg.norm(np.diff(after[:, :3, 3], axis=0), axis=1).sum()
    far = np.linalg.norm(before[:, :3, 3] - after[:, :3, 3], axis=1).max()
    steps = [c[1:, :3, :3].transpose(0, 2, 1) @ c[:-1, :3, :3] for c in (before, after)]
    changed = np.linalg.norm(turn_vectors(steps[0].transpose(0, 2, 1) @ steps[1]), axis=1).max()
    return float(far / max(walked, TINY)), float(np.degrees(changed))


def parts(seen: Seen, views: int) -> np.ndarray:
    """For each of the ``views`` the number of its part of the walk, from 0 on in the order of their first views. A part is what points tie together:
    two of them that show ``LINK_POINTS_MIN`` points in common are one. What lies between two parts is the pose model's word alone."""
    label = np.arange(views)
    while True:
        shown = np.zeros((seen.count, views), np.float32)
        shown[seen.point, label[seen.view]] = 1
        a, b = np.nonzero(np.triu(shown.T @ shown, 1) >= LINK_POINTS_MIN)
        if not len(a):
            return np.unique(label, return_inverse=True)[1]
        label = components(views, a, b)[label]


def lines_off(back: Back, cameras: Cameras) -> np.ndarray:
    """How far (px) each match kept back lies from where the two cameras say it can: in either picture the distance from the line on which
    the other's place must fall, the larger of the two. Neither the points nor the depth have a part in it."""
    i, j = back.views.T
    w2c = np.linalg.inv(cameras.c2w)
    turn = np.einsum("mij,mjk->mik", w2c[j, :3, :3], cameras.c2w[i, :3, :3])
    step = np.einsum("mij,mj->mi", w2c[j, :3, :3], cameras.c2w[i, :3, 3]) + w2c[j, :3, 3]
    a, b = (np.concatenate([(back.xy[:, k] - cameras.centre) / cameras.focal[v, None], np.ones((len(v), 1))], 1) for k, v in enumerate((i, j)))  # fmt: skip
    E = cross(step) @ turn
    in_b, in_a = np.einsum("mij,mj->mi", E, a), np.einsum("mji,mj->mi", E, b)
    miss = np.abs((b * in_b).sum(1))
    return np.maximum(
        miss / np.maximum(np.hypot(in_b[:, 0], in_b[:, 1]), TINY) * cameras.focal[j],
        miss / np.maximum(np.hypot(in_a[:, 0], in_a[:, 1]), TINY) * cameras.focal[i],
    )


def refine(
    pictures: np.ndarray, scene: dict, people: np.ndarray | None, matcher: Matcher, still: Sequence[int] = (),
    between: Between | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The cameras and the depth of the keyframes ``pictures`` (n, H, W, 3; RGB bytes) put right (the module's docstring). ``scene`` holds what
    the pose model says of them: ``c2w`` (n, 4, 4; OpenCV axes), and at the maps' size ``K`` (n, 3, 3) and ``depth`` (n, h, w).
    ``people`` (n, any size) is not 0 where a person is. ``still`` are the pictures whose cameras are right already (the keyframes that a window
    of the track is laid between): they and the lens stay, and the others are moved to them. The frames ``between`` keyframes carry the matches over
    where two share too little; nothing is answered of them.

    Answers ``c2w`` and ``K`` in the scene's frame and unit; ``scale`` (n, rows, columns), the ``FIELD`` grid each view's depth is to be
    multiplied by; and ``record``: ``status`` (``refined``, or ``kept``: the scene is to stay as it is, and ``why``) and what was found on the way,
    ``loose`` among it: the views whose own matches did not put them right, which went with their neighbours as the pose model has them."""
    began = time.monotonic()
    n, size, (h, w) = len(pictures), (pictures.shape[2], pictures.shape[1]), scene["depth"].shape[1:]
    K = np.asarray(scene["K"], np.float64)
    focal = (K[:, 0, 0] * size[0] / w + K[:, 1, 1] * size[1] / h) / 2
    start = Cameras(np.asarray(scene["c2w"], np.float64), focal, np.array(size) / 2)
    record: dict[str, Any] = {"status": "kept", "models": [*matcher.names, "pycolmap"], "keyframes": n}

    def answer(
        cameras: Cameras = start, K: np.ndarray = K, fields: np.ndarray | None = None, **more: Any
    ) -> dict[str, Any]:
        record.update(more, seconds=round(time.monotonic() - began, 1))
        scale = np.ones((n, *FIELD[::-1])) if fields is None else np.exp(fields)
        return {"c2w": cameras.c2w, "K": K, "scale": scale, "record": record}

    def unseen(people: np.ndarray) -> np.ndarray:
        """Where nobody is, at the pictures' size."""
        rows, cols = (np.arange(new) * old // new for new, old in zip(size[::-1], people.shape[1:], strict=True))
        return people[:, rows][:, :, cols] == 0

    keep = None if people is None else unseen(people)
    whole, gaps, all_pictures, all_keep = start, [], [*pictures], None if keep is None else [*keep]
    owner = np.arange(n)  # the keyframe whose depth map says where a picture's points begin
    if between is not None:
        whole, gaps = among(start, between), chains(n, between.after)
        all_pictures += [*between.pictures]
        owner = np.concatenate([owner, between.after + (between.share >= 0.5)])
        if all_keep is not None:
            free = (
                np.ones((len(between.after), *size[::-1]), bool) if between.people is None else unseen(between.people)
            )
            all_keep += [*free]
    lens = camera(float(np.median(focal)), size)
    seen, back, counts = matched(all_pictures, all_keep, scene, lens, matcher, gaps, 0 if still else KEY_MATCHES_MIN)
    record.update(counts, points=seen.count, between=len(whole.c2w) - n, matching_s=round(time.monotonic() - began, 1))
    if not seen.count:
        return answer(why="no two keyframes have enough matches")
    own, key = seen._replace(view=owner[seen.view]), seen.view < n
    there = at_places(scene["depth"], own, size)
    depth = np.where(key & smooth_at(scene["depth"], own, size), there, 0.0)
    lift, heard_by = (
        np.zeros((seen.count, 3)),
        np.where(key, 1.0, 1e-3),
    )  # the mean of where the keyframes that show a point put it
    u, v = (seen.xy * [w, h] / size).T
    laid = lifted({"c2w": whole.c2w, "K": K[owner]}, seen.view, u, v, there)
    np.add.at(lift, seen.point, laid * heard_by[:, None])
    lift /= np.bincount(seen.point, heard_by, seen.count)[:, None]
    every, points, scales = adjust(seen, depth, whole, lift, still, gaps)
    px = [misses(seen, c, p)[0] for c, p in ((whole, placed(seen, whole, lift)), (every, points))]
    used = seen.where(px[1] <= KEEP_PX)
    shows = np.bincount(used.view, minlength=len(owner)) >= VIEW_POINTS_MIN
    tied, cameras, scales = shows[:n], Cameras(every.c2w[:n], every.focal[:n], every.centre), scales[:n]
    px, key = [m[key] for m in px], used.view < n
    part = np.where(tied, parts(used, len(owner))[:n], -1)
    part[tied] = np.unique(part[tied], return_inverse=True)[1]
    off = [lines_off(back, c) for c in (start, cameras)]
    moved, turned = moves(start.c2w, cameras.c2w)
    record.update(
        tied=int(tied.sum()), loose=np.flatnonzero(~tied).tolist(), part=part.tolist(),
        stretches=[[int(k[0]), int(k[-1])] for k in (np.flatnonzero(part == p) for p in np.unique(part[tied]))], focal=round(float(cameras.focal[0] / size[0]), 4),
        reprojection_px=[round(float(np.median(np.minimum(m, BEHIND_PX))), 2) for m in px],
        kept_back_px=[round(float(np.median(m)), 2) for m in off],
        kept_back_px_90=[round(float(np.percentile(m, 90)), 2) for m in off],
        moved_share=round(moved, 4), turned_deg=round(turned, 2),
    )  # fmt: skip
    if not np.delete(tied, still).any() or not still and tied.mean() < TIED_SHARE_MIN:
        return answer(why=f"the matches of {int(tied.sum())} of {n} keyframes hold")
    if not np.isfinite(cameras.c2w).all() or not np.median(off[1]) < np.median(off[0]):
        return answer(why="the matches kept back lie no nearer to where the cameras say they can")
    if moved > (MOVED_BETWEEN_MAX if still else MOVED_MAX) or turned > TURNED_MAX_DEG:
        return answer(why=f"a camera moved {100 * moved:.0f}% of the walk or turned {turned:.0f} degrees")
    K = np.tile(np.array([[0, 0, w / 2], [0, 0, h / 2], [0, 0, 1.0]]), (n, 1, 1))
    K[:, 0, 0], K[:, 1, 1] = cameras.focal * w / size[0], cameras.focal * h / size[1]
    free = np.stack([smooth(d) for d in scene["depth"]])
    if keep is not None:
        free &= keep[:, np.arange(h) * size[1] // h][:, :, np.arange(w) * size[0] // w]
    of_keys = used._replace(point=used.point[key], view=used.view[key], xy=used.xy[key])
    fields = depth_fields(of_keys, cameras, points, scales, scene["depth"], size, free, still)
    return answer(cameras, K, fields, status="refined")


def held(sent: dict[str, np.ndarray]) -> dict[str, Any]:
    """``refine``'s arguments after the pictures, but the matcher, from what ``asked`` sent with them."""
    parts_of = {name: sent.pop(f"between_{name}", None) for name in Between._fields}
    between = None if parts_of["pictures"] is None else Between(**parts_of)
    people, still = sent.pop("people", None), sent.pop("still", np.zeros(0, int)).tolist()
    return {"scene": sent, "people": people, "still": still, "between": between}


# ``warm.Depth.refine``: the pictures, what is held of them (``refine``'s ``scene``, with ``people`` and ``still`` where there are any).
Refine = Callable[[np.ndarray, dict[str, np.ndarray]], dict[str, np.ndarray]]


def asked(
    ask: Refine, pictures: np.ndarray, scene: dict, people: np.ndarray | None, still: Sequence[int] = (),
    between: Between | None = None,
) -> tuple[dict, dict]:  # fmt: skip
    """``scene`` with the cameras and depth that ``refine`` answers through ``ask``, and its record; the scene itself where the
    answer is to leave it as it is. Raises what ``ask`` raises."""
    more = ({} if people is None else {"people": people}) | ({"still": np.array(still)} if len(still) else {})
    if between is not None:
        more |= {f"between_{name}": part for name, part in between._asdict().items() if part is not None}
    found = ask(pictures, {k: scene[k] for k in ("c2w", "K", "depth")} | more)
    record = json.loads(str(found["record"]))
    if record["status"] != "refined":
        return scene, record
    ratio = np.stack([spread(field, scene["depth"].shape[1:]) for field in found["scale"]])
    depth = (scene["depth"] * ratio).astype(np.float32)
    return {**scene, "c2w": found["c2w"], "K": found["K"], "depth": depth}, record


def gaps_of(record: dict) -> list[int]:
    """The keyframes after which a walk that was put right falls apart: that and the next are not of one part."""
    part = record.get("part", [])
    return [k for k, (a, b) in enumerate(zip(part, part[1:], strict=False)) if a < 0 or b < 0 or a != b]


def put_right(
    ask: Refine, pictures: np.ndarray, scene: dict, people: np.ndarray | None, say: Callable[[str], None],
    between: Callable[[list[int]], Between | None] | None = None,
) -> tuple[dict, dict]:  # fmt: skip
    """The scan's ``scene`` (``join.join``) put right (``asked``), and the record, with one line said; the scene as it was where no
    answer comes (an older pack, no weights): a scan never fails because of it. Where the walk falls apart (``gaps_of``) it is asked once more with the
    frames that ``between`` gives for those gaps, and that answer is taken if it leaves fewer of them."""
    try:
        out, record = asked(ask, pictures, scene, people)
    except Exception as error:
        say(f"cameras: left as the depth model gave them ({type(error).__name__}: {error})")
        return scene, {"status": "failed", "why": f"{type(error).__name__}: {error}"}
    gaps = gaps_of(record)
    if gaps and between is not None:
        try:
            more = between(gaps)
            again = None if more is None else asked(ask, pictures, scene, people, between=more)
        except Exception as error:
            say(f"cameras: {len(gaps)} gaps left open ({type(error).__name__}: {error})")
            again = None
        if again is not None and again[1]["status"] == "refined" and len(gaps_of(again[1])) < len(gaps):
            out, record = again
    if record["status"] != "refined":
        say(f"cameras: left as the depth model gave them: {record['why']}")
        return out, record
    parts = "1 part" if len(record["stretches"]) == 1 else f"{len(record['stretches'])} parts"
    before, after = record["reprojection_px"]
    say(f"cameras: put right by {record['points']} points of {record['matches']} matches, {before} px off before and "
        f"{after} after, in {parts} ({record['seconds']} s)")  # fmt: skip
    return out, record
