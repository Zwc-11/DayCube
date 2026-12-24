"""The joined keyframes in metres, with up and a settled depth map each.

- **Metres** (``metres``): the pose model's unit is its own; a metric model, looking at a few keyframes
  alone, gives depth in metres.
- **One size** (``sizes``, ``sized``): the same model says how the pose model's unit drifts along the walk.
- **Up** (``up_axis``, ``surface_up``, ``level``): people hold a camera level, so up is the direction
  the cameras' sideways axes are square to; where the pictures show enough floor and ground, the
  direction most of their surfaces face refines it. Then the first camera sits over the origin
  looking along -z.
- **Settled depth** (``settle``): each view's depth after hearing its neighbours, and a confidence of
  2 where another view measured the same surface, 1 where only this view is sure, else 0.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .join import EDGE, Look, edges, lift

METRIC_FOCAL = 300.0  # the DA3 metric model's depth is for this focal length (its README): metres = out * f / 300
NEIGHBOURS = 6  # other views each view's depth is checked against
CONF_QUANTILE = 0.15  # share of each view's least sure pixels left out
CLEAR_MIN = 0.05  # the share of a picture away from people that is enough to read its size there alone
SEEN_MIN = 100  # pixels two views must have in common for the spread of their disagreement to be read


def looks(metric: Look, pictures: np.ndarray, count: int) -> dict[int, dict]:
    """What the metric model says of ``count`` keyframes spread through the capture, each alone: by the keyframe's number its ``depth`` in metres,
    for a focal length of ``METRIC_FOCAL``, and its ``sky`` (a bool map) where the model has one."""
    n, out = len(pictures), {}
    for k in np.unique(np.linspace(0, n - 1, min(count, n)).round().astype(int)):
        answer = metric(pictures[k : k + 1])
        out[int(k)] = {"depth": answer["depth"][0]} | ({"sky": answer["sky"][0] > 0.3} if "sky" in answer else {})
    return out


def compared(look: dict, scene: dict, k: int, focal: float) -> tuple[np.ndarray, np.ndarray]:
    """The log of metres over the model's depth in keyframe ``k`` with a lens of ``focal``, and where it can be read: the surer half of the
    picture, but the sky."""
    m, d, c = look["depth"] * focal / METRIC_FOCAL, scene["depth"][k], scene["conf"][k]
    ok = (c >= np.median(c)) & (d > 1e-3) & (m > 1e-2)
    if "sky" in look:
        ok &= ~look["sky"]
    return np.log(np.maximum(m, 1e-2) / np.maximum(d, 1e-3)), ok


def metres(looked: dict[int, dict], scene: dict) -> tuple[float, dict[int, np.ndarray], float]:
    """The factor from the model's unit to metres, which pixels are sky on the frames looked at, and
    the share of the picture that is sky (0 to 1), from what the metric model said of some keyframes (``looks``):
    each gives the median over its pixels of the log of metres over the model's depth (a pixel counts
    near and far alike, sky left out), and the answer is the middle frame's, so that one odd frame
    cannot move it. The share of sky is the middle frame's too, of each frame's mean of its mask (a
    frame without a mask has none): it says whether the capture was made out of doors."""
    ratios = []
    for k, look in looked.items():
        ratio, ok = compared(look, scene, k, (scene["K"][k, 0, 0] + scene["K"][k, 1, 1]) / 2)
        ratios.append(float(np.median(ratio[ok])))
    sky = {k: look["sky"] for k, look in looked.items() if "sky" in look}
    shares = [float(sky[k].mean()) if k in sky else 0.0 for k in looked]
    return float(np.exp(np.median(ratios))), sky, float(np.median(shares))


def sizes(looked: dict[int, dict], scene: dict, people: np.ndarray | None) -> np.ndarray:
    """How large each keyframe's part of the scene is to be made for all of them to be of one size: the log of a factor (n,), 0 for the middle one.
    The pose model's windows are joined end to end by the depth of the keyframes they share, and a small error at each join adds up. The metric
    model sees each picture alone and has no such drift: what it says of a keyframe over what the scene has there (away from ``people``, where
    they leave ``CLEAR_MIN`` of the picture), straight between the keyframes it looked at, and through one lens."""
    n, focal, at, logs = len(scene["depth"]), float(np.median(scene["K"][:, [0, 1], [0, 1]])), [], []
    for k, look in looked.items():
        ratio, ok = compared(look, scene, k, focal)
        if people is not None and (ok & (people[k] == 0)).mean() >= CLEAR_MIN:
            ok &= people[k] == 0
        if ok.any():
            at.append(k)
            logs.append(float(np.median(ratio[ok])))
    if not at:
        return np.zeros(n)
    out = np.interp(np.arange(n), at, logs)
    return out - np.median(out)


def sized(scene: dict, size: np.ndarray) -> dict:
    """``scene`` with each keyframe's depth, and the way from each to the next, made larger by what ``size`` (n,; logs) says."""
    c2w = scene["c2w"].copy()
    way = np.diff(c2w[:, :3, 3], axis=0) * np.exp((size[1:] + size[:-1]) / 2)[:, None]
    c2w[1:, :3, 3] = c2w[0, :3, 3] + np.cumsum(way, 0)
    return {**scene, "c2w": c2w, "depth": (scene["depth"] * np.exp(size)[:, None, None]).astype(np.float32)}


def up_axis(c2w: np.ndarray) -> np.ndarray:
    """Up, in the model's frame. A camera held level has its x axis horizontal, so up is the
    direction all the x axes are square to; where they leave a choice (a straight walk), the one
    nearest the cameras' own average up."""
    x, y = c2w[:, :3, 0], c2w[:, :3, 1]
    A = x.T @ x / len(x)
    guess = -y.mean(0)
    u = np.linalg.solve(A + 1e-3 * np.trace(A) * np.eye(3), guess)
    return u / np.linalg.norm(u)


def surface_up(scene: dict, up: np.ndarray, cone: float = 0.5, rounds: int = 6) -> np.ndarray:
    """Up from what the scene shows: floors, tables and ground face up, so of all the surface
    directions within a wide cone (radians) of the cameras' up, the one most of them share, the cone
    narrowing each round. Kept as it was when too little of the picture is level ground: fewer than 2% of
    the sampled positions of all the pictures (the ``[::4, ::4]`` grid, before the confidence and flatness
    filters) share a direction, not 2% of the normals that passed them, which can be a handful."""
    normals, total = [], 0
    for i in range(len(scene["c2w"])):
        d, c = scene["depth"][i], scene["conf"][i]
        p = lift(d, scene["K"][i], scene["c2w"][i])[::4, ::4]
        n = np.cross(p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1])
        ok = (c[::4, ::4][:-1, :-1] > np.median(c)) & (edges(d)[::4, ::4][:-1, :-1] < 0.02)  # sure and flat
        total += ok.size
        n = n[ok]
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
    n = np.concatenate(normals)
    n = n * np.sign(n @ up)[:, None]  # both faces of a level surface count
    u = up
    n = n[n @ up > np.cos(cone)]
    for k in range(rounds):
        near = n[n @ u > np.cos(cone / (k + 1))]
        if len(near) < 0.02 * total:
            return up
        u = near.mean(0)
        u /= np.linalg.norm(u)
    return u


def level(scene: dict, up: np.ndarray, scale: float) -> dict:
    """The scene in metres, y up, the first camera over the origin looking along -z."""
    y = up
    fwd = scene["c2w"][0, :3, 2]
    z = -(fwd - (fwd @ y) * y)
    z /= np.linalg.norm(z)
    R = np.stack([np.cross(y, z), y, z])
    c2w = scene["c2w"].copy()
    t = -R @ c2w[0, :3, 3] * scale
    c2w[:, :3, :3] = R @ c2w[:, :3, :3]
    c2w[:, :3, 3] = scale * c2w[:, :3, 3] @ R.T + t
    return {**scene, "c2w": c2w, "depth": scene["depth"] * scale}


def nearest(scene: dict, centre: np.ndarray, forward: np.ndarray, use: np.ndarray, near: int,
            skip: int | None = None) -> list[int]:  # fmt: skip
    """The views in ``use`` (but ``skip``) whose cameras stand closest to ``centre`` and look roughly the way
    ``forward`` does: at most ``near`` of them, nearest first."""
    c, f = scene["c2w"][:, :3, 3], scene["c2w"][:, :3, 2]
    same_way = f[use] @ forward > 0
    order = np.argsort(np.linalg.norm(c[use] - centre, axis=1) + np.where(same_way, 0, np.inf))
    return [int(use[k]) for k in order if use[k] != skip and same_way[k]][:near]


def neighbours(scene: dict, i: int, use: np.ndarray, near: int) -> list[int]:
    """The views in ``use`` that stand closest to view i and look roughly the same way."""
    return nearest(scene, scene["c2w"][i, :3, 3], scene["c2w"][i, :3, 2], use, near, skip=i)


def smooth_maps(scene: dict) -> list[np.ndarray]:
    """Per view, where its depth is smooth: away from silhouettes (``join.edges``)."""
    return [edges(d) < EDGE for d in scene["depth"]]


def sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``image`` (h, w) read at pixel coordinates (x, y), each pixel's value at its own integer
    coordinates: bilinear, and a pixel outside the picture is 0, so a sample within a pixel of the
    border is pulled toward 0."""
    h, w = image.shape
    padded = np.pad(image, 1)
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    # Taps beyond the padding read its zeros: clip (as floats, so far-off points cannot overflow).
    xa, xb = (np.clip(x0 + k, 0, w + 1).astype(np.intp) for k in (1, 2))
    ya, yb = (np.clip(y0 + k, 0, h + 1).astype(np.intp) for k in (1, 2))
    top = padded[ya, xa] * (1 - fx) + padded[ya, xb] * fx
    bottom = padded[yb, xa] * (1 - fx) + padded[yb, xb] * fx
    return top * (1 - fy) + bottom * fy


class Sighting(NamedTuple):
    """World points as view j sees them: where they land in its picture, how deep they are in its camera and how
    deep it measured there."""

    mx: np.ndarray  # where they land, in the coordinates ``sample`` reads (a pixel's centre is its integer coordinate)
    my: np.ndarray
    u: np.ndarray  # and in a model's (a pixel's corner is the integer)
    v: np.ndarray
    ds: np.ndarray  # the depth view j measured there
    seen: np.ndarray  # view j has a measurement there, on smooth pixels, and the point is in front of its camera
    rel: np.ndarray  # how much deeper the point is than that measurement, as a fraction of it: < 0, j looks past it
    tol: float  # this pair's spread: 3 median absolute deviations of ``rel``, as a standard deviation's


def sight(P: np.ndarray, scene: dict, j: int, smooth: list[np.ndarray]) -> Sighting | None:
    """World points ``P`` (n, 3) as view j sees them (``Sighting``), or None when they share fewer than
    ``SEEN_MIN`` pixels with it."""
    Kj, cj = scene["K"][j], scene["c2w"][j]
    to = np.linalg.inv(cj)
    cam = P @ to[:3, :3].T + to[:3, 3]
    z = np.maximum(cam[:, 2], 1e-9)
    u, v = cam[:, 0] / z * Kj[0, 0] + Kj[0, 2], cam[:, 1] / z * Kj[1, 1] + Kj[1, 2]
    mx, my = u - 0.5, v - 0.5  # pixel centres are at integer coordinates
    ds = sample(scene["depth"][j], mx, my)
    ok = sample(smooth[j], mx, my) > 0.99  # all four taps on smooth, in-picture pixels
    seen = ok & (cam[:, 2] > 1e-6) & (ds > 0)
    if seen.sum() < SEEN_MIN:
        return None
    rel = (z - ds) / np.maximum(ds, 1e-9)
    tol = 3 * 1.4826 * np.median(np.abs(rel[seen] - np.median(rel[seen]))) + 1e-3
    return Sighting(mx, my, u, v, ds, seen, rel, float(tol))


def consensus(
    i: int, scene: dict, others: list[int], smooth: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """View i's depth after hearing the other views: each one that sees the same surface (within
    that pair's own spread of disagreement) pulls the depth toward what it measured. Also returned:
    how many views agreed with each pixel, and how many looked straight through it."""
    d, K, c2w = scene["depth"][i], scene["K"][i], scene["c2w"][i]
    h, w = d.shape
    P = lift(d, K, c2w).reshape(-1, 3)
    back = np.linalg.inv(c2w)
    den = scene["conf"][i].ravel().astype(np.float64)
    num = den * d.ravel()
    hit, ahead = np.zeros(h * w, np.int16), np.zeros(h * w, np.int16)
    for j in others:
        Kj, cj = scene["K"][j], scene["c2w"][j]
        s = sight(P, scene, j, smooth)
        if s is None:
            continue
        cs = sample(scene["conf"][j], s.mx, s.my)
        good = s.seen & (np.abs(s.rel) <= s.tol)
        Q = (
            np.stack([(s.u - Kj[0, 2]) / Kj[0, 0] * s.ds, (s.v - Kj[1, 2]) / Kj[1, 1] * s.ds, s.ds], 1) @ cj[:3, :3].T
            + cj[:3, 3]
        )
        zi = Q @ back[2, :3] + back[2, 3]  # the depth view j proposes for this pixel of view i
        num[good] += cs[good] * zi[good]
        den[good] += cs[good]
        hit += good
        ahead += s.seen & (s.rel < -s.tol)
    return (num / den).reshape(h, w).astype(np.float32), hit.reshape(h, w), ahead.reshape(h, w)


def settle(scene: dict, sky: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Each view's depth after hearing its neighbours (``consensus``), and how far each pixel can be
    trusted: 2 where another view confirmed it, 1 where only this view is sure of it, else 0 (an
    unsure pixel, a silhouette, one other views look through, and sky)."""
    n = len(scene["c2w"])
    use = np.arange(n)
    smooth = smooth_maps(scene)
    depth, trust = np.zeros_like(scene["depth"]), np.zeros(scene["depth"].shape, np.uint8)
    for i in range(n):
        d, hit, ahead = consensus(i, scene, neighbours(scene, i, use, NEIGHBOURS), smooth)
        sure = (scene["conf"][i] > np.quantile(scene["conf"][i], CONF_QUANTILE)) & smooth[i] & (ahead <= hit)
        if i in sky:
            sure &= ~sky[i]
        depth[i] = d
        trust[i] = np.where(sure & (hit >= 1), 2, np.where(sure, 1, 0))
    return depth, trust
