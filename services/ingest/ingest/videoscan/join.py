"""Windows of keyframes through the pose model, laid one on the next into a single frame.

The model sees a few pictures at once and answers in a frame and a unit of its own: each window's
cameras and depth are in a different frame, at a different scale. Window by window, each is laid on
what is done by the keyframes they share: its scale from their depths, its turn and place from their
cameras (``scale_between``, ``rigid_between``). The frame and unit are the first window's.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

WINDOW, SHARED = 6, 2  # keyframes the model sees at once, and those two neighbouring windows share
EDGE = 0.06  # depth changing faster than this fraction of itself from one pixel to the next is a silhouette

Look = Callable[[np.ndarray], dict[str, np.ndarray]]  # pictures (n, h, w, 3) -> w2c (n, 3, 4), K, depth, conf


def edges(depth: np.ndarray) -> np.ndarray:
    """How fast depth changes at each pixel, as a fraction of the depth (large at silhouettes)."""
    lg = np.log(np.maximum(depth, 1e-6))
    gx, gy = np.abs(np.diff(lg, axis=1, append=lg[:, -1:])), np.abs(np.diff(lg, axis=0, append=lg[-1:]))
    return np.maximum(np.maximum(gx, np.roll(gx, 1, 1)), np.maximum(gy, np.roll(gy, 1, 0)))


def lift(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, step: int = 1) -> np.ndarray:
    """Every pixel of one view as a world point (h, w, 3). ``depth`` may be a view's map taken at every
    ``step``-th pixel (``depth[::step, ::step]``): each sample is lifted from the pixel it was taken at, so ``K``
    stays the full map's."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64) * step + 0.5, np.arange(h, dtype=np.float64) * step + 0.5)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def solve(see: Look, pictures: np.ndarray) -> dict:
    """One window through the model: camera-to-world matrices (n, 4, 4), intrinsics (n, 3, 3), and
    depth and confidence (n, h, w) at the size the model worked at."""
    answer = see(pictures)
    w2c = np.tile(np.eye(4), (len(pictures), 1, 1))
    w2c[:, :3] = answer["w2c"][:, :3]
    return {"c2w": np.linalg.inv(w2c), "K": np.asarray(answer["K"], np.float64),
            "depth": np.asarray(answer["depth"], np.float32), "conf": np.asarray(answer["conf"], np.float32)}  # fmt: skip


def depth_ratios(
    mine: np.ndarray, conf: np.ndarray, theirs: np.ndarray, usable: np.ndarray | None = None
) -> np.ndarray:
    """The log of the ratio of the two depths a pair of views gives the same pixels: ``theirs`` over ``mine``,
    where ``mine`` is above its own median confidence ``conf``, is away from silhouettes and both are depths;
    and, with ``usable``, only where that is true."""
    ok = (conf > np.median(conf)) & (edges(mine) < EDGE) & (mine > 1e-6) & (theirs > 1e-6)
    if usable is not None:
        ok &= usable
    return np.log(theirs[ok] / mine[ok])


def scale_between(win: dict, done: dict, a: int, m: int) -> float:
    """How many of the earlier window's units one of this window's is: the median, over the pixels of
    the ``m`` keyframes both hold (the earlier window's from its keyframe ``a``), of the ratio of the
    two depths each gives the same pixel. A ratio per pixel weighs near and far alike. A similarity
    fitted to the 3D points (Umeyama) is led by the far points, where depth is worst: on an 87 s
    recording against motion capture the path was 8 cm off over 21.5 m this way and 37 cm off with
    that fit."""
    ratios = [depth_ratios(win["depth"][j], win["conf"][j], done["depth"][a + j]) for j in range(m)]
    return float(np.exp(np.median(np.concatenate(ratios))))


def rigid_between(mine: np.ndarray, theirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t carrying this window's cameras (m, 4, 4; already at the earlier window's scale) onto the
    same keyframes' cameras in the earlier one: the rotation nearest all their relative rotations,
    then the mean offset of the camera centres."""
    U, _, Vt = np.linalg.svd(sum(b[:3, :3] @ a[:3, :3].T for a, b in zip(mine, theirs, strict=True)))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, (theirs[:, :3, 3] - mine[:, :3, 3] @ R.T).mean(0)


def move(win: dict, s: float, R: np.ndarray, t: np.ndarray) -> dict:
    """A window's cameras and depth carried into another frame by a similarity."""
    c2w = win["c2w"].copy()
    c2w[:, :3, :3] = R @ c2w[:, :3, :3]
    c2w[:, :3, 3] = s * c2w[:, :3, 3] @ R.T + t
    return {**win, "c2w": c2w, "depth": win["depth"] * s}


def join(
    see: Look,
    pictures: np.ndarray,
    size: int,
    shared: int,
    say: Callable[[str], None],
    progress: Callable[[int, int], None],
    grown: Callable[[dict], None] | None = None,
) -> dict:
    """All keyframes in one frame: windows of ``size`` keyframes, each sharing ``shared`` with the one
    before, solved one by one and laid on what is done. ``progress(finished, windows)`` is told, before
    the first window and after each, how many of the ``windows`` are done; ``grown(done)``, after each,
    the keyframes so far (a keyframe is never moved by a window laid after it)."""
    n, step, done = len(pictures), size - shared, None
    starts = range(0, max(n - shared, 1), step)
    progress(0, len(starts))
    for finished, a in enumerate(starts, 1):
        b = min(a + size, n)
        win = solve(see, pictures[a:b])
        if done is None:
            done = win
        else:
            m = len(done["c2w"]) - a  # the keyframes both hold
            win = move(win, scale_between(win, done, a, m), np.eye(3), np.zeros(3))
            R, t = rigid_between(win["c2w"][:m], done["c2w"][a : a + m])
            win = move(win, 1.0, R, t)
            done = {k: np.concatenate([done[k], win[k][m:]]) for k in done}
        say(f"window {a}:{b} of {n}")
        if grown is not None:
            grown(done)
        progress(finished, len(starts))
    return done
