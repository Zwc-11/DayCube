"""The ground drawn from the frames' own pixels, the way a car's surround view lays its cameras' pictures on the road.

``ground`` fits a level plane to a depth model's mesh and lays it where the fusion left holes, coloured a cell
(16 cm) at a time from the one frame that looked at it most steeply. Seen from behind or above the phone that is
holes where the fusion left none, streaks where one frame's colour ends and the next's begins, and black where a
walker was taken out (``movers``). The frames saw that ground, though, and the plane says where it is. Here every
texel of the plane (about one picture pixel across) takes its colour from all the frames that saw it.

**What a frame vouches for.** A texel is projected into every frame (the fused keyframes, ``mesh.build``'s). The
frame paints it when the texel is inside the picture (not within ``ground.EDGE`` of its edge), in front of the
camera and within ``reach_m``, looked at steeply enough (``ground.GROUND_GRAZE``), and the frame's own depth at that
pixel agrees that the ground is what it sees there: within ``depth_bound`` (the source's, ``dataset.Source``) of the
plane's distance, as ``ground.sheet`` asks, so a wall, a car or a person in front does not paint the floor behind.
Pixels where the frame has no depth (the capture's ``movers/`` and ``people`` are made zero there), that are on a
depth edge (``join.EDGE``, the flying pixels that ``dataset`` also leaves out of ``far.ply``), or that the caller
names as movers, paint nothing.

**The colour.** The frames that vouch for a texel (the ``SLOTS`` best by weight) are weighed by how many picture
pixels they spend on it, ``sine / distance**2`` (steeper and nearer is better), and mixed in linear light. Before
the mix, once ``MIN_VOTES`` frames vouch, a frame whose colour is farther than ``AGREE_TOLERANCE`` from the
per-channel median of them does not count (``agreeing``): the rule that S19f measured for the viewer's mesh colours
(``apps/viewer/src/lib/meshFrames.ts``), here on the plane. A walker that the masks missed is in some of the frames
that see a floor texel and not in the rest, so he is the minority at it and the median is the floor.

**What is not painted.** A texel no frame vouches for is transparent in ``ground_alpha.png``: nothing is filled in or
invented. The colour picture is padded past the seen texels by ``PAD_TEXELS`` (the nearest seen colour, under alpha
0) so that the viewer's filtering and the JPEG's blocks do not bring black into the edge of the seen ground.

**The plane's frame** (``scene.json``'s ``mesh.ground.texture``): the scene's own, as ``splat/cameras.json`` has it
(metres, +Y up). Texel (column c, row r) is the square whose near corner is ``origin + c * texel_m * u + r * texel_m *
v``, ``u`` = +X and ``v`` = +Z, on the plane's height; row 0 is the picture's top. Seen from above, with +X to the right, +Z
is toward the bottom of the screen, so the picture is not mirrored.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..videoscan import join
from . import ground
from .ground import Views

# The texel's side when the frames give no footprint to take it from (and the first value tried: 2 cm is the picture
# pixel at 5 m for a lens of 1.0 picture widths, a phone's). ``footprint`` sets it from the frames.
GROUND_TEXEL_M = 0.02
# Picture pixels across one texel at the median ground distance: the texel is one pixel's footprint there
# (``Footprint.texel_m``). Finer would only repeat pixels; coarser would throw detail away.
PIXELS_PER_TEXEL = 1.0
# A texture side is at most this many texels, whatever the footprint says (the texel grows to fit): the largest
# texture that every desktop GPU and nearly all phones take (WebGL 2 guarantees only 2048).
MAX_SIDE = 4096
# Texels worked on at once, bounding the memory (``SLOTS`` weights and colours each): 2**19 texels is 28 MB of slots.
BAND_TEXELS = 1 << 19
# Frames kept for each texel, the best by weight: the viewer's ``ACTIVE`` (apps/viewer/src/lib/meshFrames.ts), the
# slots its shader holds for a spot, so that the vote the rule takes is over as many frames.
SLOTS = 8
# The rule of S19f (``MIN_AGREE_VOTES`` and ``AGREE_TOLERANCE`` of apps/viewer/src/lib/meshFrames.ts), in its space: with
# fewer than ``MIN_VOTES`` frames the odd one out cannot be called (4 is S19f's, the smallest count with three that
# agree; on a real walk's capture 3 and 6 changed the same texels to within 0.2 points). A frame farther than ``AGREE_TOLERANCE``
# from the per-channel median, Euclidean in the square root of linear light (0 the same, 1.73 black against white),
# does not count. S19f's tolerance is 1.0, from a sweep on textured 3D surfaces seen from far apart, where the best
# frame is often the farthest from the median; at 1.0 a mid floor and pure red (0.66 apart) are the same colour, and on
# a real walk's capture it dropped 0.09% of the frames. A plane is the same texel in every frame, so it takes a tighter one:
# 0.5 (the sweep, docs/splat.md): it drops 0.24% of the frames of the texels it votes on where the masks are right
# (0.3: 2.3%, 0.1: 24%), takes the most walker out where the masks are not given (the texels a walker hid from a frame
# that moved from 4.2% to 3.0%; 0.3: 3.1%, 0.7: 3.5%, 1.0: 4.2%), and cost the simulated walk 0.01 dB (0.1: 0.04).
MIN_VOTES = 4
AGREE_TOLERANCE = 0.5
# A free slot's colour in the sort: above any square root of linear light (at most 1), so it sorts last (S19f's
# ``AGREE_PAD``).
AGREE_PAD = 4.0
# The frames of a texel mix by (sine / distance**2) to this power. 1 is the picture pixels the frame spends on the
# texel (the sine of the look over the distance squared). The simulated walk (Behind dB; detail, the render's image
# gradient over the truth's): 0.5 20.19 and 0.33, 1 20.16 and 0.36, 2 20.08 and 0.43, 4 19.98 and 0.50, 8 19.91 and
# 0.55, the best frame alone 19.89 and 0.57. The score falls and the detail rises with the power (PSNR rewards blur:
# the viewer's MIX_SHARPNESS of 4 was chosen on detail for the same reason); 0.5 is 0.03 dB over 1, which is noise, so
# the physical 1.
WEIGHT_POWER = 1.0
# A texel's alpha is its evidence (the weights of the frames that count after the median rule, summed: the picture
# pixels spent on it, which falls with few frames, far frames and long looks along the plane alike) over the evidence
# of ``FULL_VIEWS`` frames that look at the ground from its median distance at ``REFERENCE_SINE`` (30 degrees over the
# plane, between ``ground.GROUND_GRAZE`` and straight down), at most 1. The simulated walk's sweep (Behind / Above):
# 0 (the old 0 or 255), 0.5, 1 and 2 are the same to two decimals; 4 takes the share of the quad's pixels that are not
# ground from 2.2 / 1.5 % to 1.6 / 1.2 % for 0.02 / 0.01 dB of the drawn ground (and 1.1 / 1.5 points of coverage, which
# are the thin texels now left to the mesh); 8: 1.4 / 0.9 % for 0.08 / 0.09 dB; 16: 0.5 / 0.4 % for 0.13 / 0.15 dB and
# 2.4 points of coverage. 4 is the last before the dB moves by more than a tenth.
FULL_VIEWS = 4.0
REFERENCE_SINE = 0.5
# Texels on a side of the blocks that a frame's work is cut into: a frame is sampled only in the blocks that hold ground
# it saw (and the margin of the pre-pass's stride around them), one run of blocks a block row at a time, not in the
# box around all of it. 128 keeps the calls few (a 4096-texel side is 32 block rows) while a block is under 3 m.
BLOCK = 128
# The pre-pass looks at every this-many-th pixel of a depth map for the ground each frame saw: a pixel is a few
# centimetres, and the margin below lets the box reach what the stride jumped over.
FOOTPRINT_STEP = 4
# A frame vouches for a texel only when its picture resolves it: the length along the look of one pixel's footprint
# on the plane (``distance / (focal length * sine)``) is at most this many texels. A grazing, distant look smears one
# pixel over many texels, which shows as a streak running away from the camera. The simulated walk's sweep: 2, 4 and 8
# lose 4.1, 3.1 and 1.9 points of the ground behind (0.66, 0.46 and 0.17 dB below with no limit), and 16 and 32 change
# nothing. 16 is the loosest that is a limit at all; the picture of a real walk's capture shows what it still lets through.
MAX_STRETCH = 16.0
# A frame sees nothing nearer than this (``anyview.NEAR_M``).
NEAR_M = 0.1
# The seen colour is carried this many texels past the seen ground (under alpha 0): a JPEG block is 8 texels, and the
# viewer's bilinear and mip filtering reach a few more.
PAD_TEXELS = 8
# The colour picture's JPEG quality: the repository's pictures of its own are 85 to 90 (``recon.memory``, ``live``).
JPEG_QUALITY = 90

COLOUR_FILE, ALPHA_FILE = "ground.jpg", "ground_alpha.png"


def _linear() -> np.ndarray:
    """sRGB's 256 levels as linear light, (256,) float32."""
    s = np.arange(256) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


LINEAR = _linear()
ROOT = np.sqrt(LINEAR)  # the space the colours are compared in: the square root of linear light (S19f's ``agreeSpace``)


def encode(light: np.ndarray) -> np.ndarray:
    """Linear light (..., 3) as sRGB bytes."""
    s = np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.power(np.maximum(light, 1e-8), 1 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class Footprint:
    """What the frames saw of the plane, from a look at every ``FOOTPRINT_STEP``-th pixel of each depth map."""

    boxes: np.ndarray  # (n, 4): x0, x1, z0, z1 of the ground each frame saw, metres, margin included; NaN if none
    points: list  # per frame, (2, m) float64: x, z of the ground pixels looked at (empty if none)
    margins: np.ndarray  # (n,) the metres that the stride may have jumped over around each point
    lo: np.ndarray  # (2,) x, z of the least corner of all the boxes
    hi: np.ndarray  # (2,) the greatest
    texel_m: float  # one picture pixel's footprint at the median ground distance, ``PIXELS_PER_TEXEL`` of them
    distance_m: float  # the median distance along the frames' forward of the ground pixels
    pixels: int  # ground pixels looked at


@dataclass
class Texture:
    """A plane's texture in its frame: ``colour`` (rows, columns, 3) uint8 (black where unseen) and ``alpha``
    (rows, columns) uint8, 255 where some frame saw the texel and 0 where none did."""

    colour: np.ndarray
    alpha: np.ndarray
    origin: np.ndarray  # (3,) the near corner of texel (0, 0), metres, on the plane
    texel_m: float
    height: float  # the plane's y
    stats: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in texels."""
        return self.alpha.shape[1], self.alpha.shape[0]


def usable(views: Views, movers: np.ndarray | None = None, *, edges: bool = True) -> np.ndarray:
    """Which pixels of each frame (n, h, w) may paint the ground: it has depth, and the pixel is not named a mover
    (``movers``, (n, h, w)) and not on a depth edge (``join.EDGE``; ``edges=False`` keeps them, for the sweeps)."""
    ok = views.depth > 0
    if movers is not None:
        ok &= ~movers
    if edges:
        for k in range(len(ok)):
            ok[k] &= join.edges(views.depth[k].astype(np.float32)) < join.EDGE
    return ok


def _rays(views: Views, k: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """World directions (3, n) of frame ``k``'s depth-map pixels (column ``i``, row ``j``), whose component along the
    frame's forward is 1, so that a depth times a ray is the point (``dataset.unproject``)."""
    fx, fy, cx, cy = views.K[k]
    x = ((i + 0.5) / views.scale - 0.5 - cx) / fx
    y = ((j + 0.5) / views.scale - 0.5 - cy) / fy
    return views.c2w[k, :3, :3] @ np.stack([x, -y, -np.ones_like(x)])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value at which half the total weight lies below."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def footprint(
    views: Views, height: float, ok: np.ndarray, *, reach_m: float, depth_bound: float, texel_m: float | None = None
) -> Footprint | None:
    """Where on the plane ``y = height`` each frame saw ground, and the texel that follows from it. A pixel's ray
    meets the plane at ``a`` along the frame's forward; the pixel counts when ``ok`` has it, the frame looks at it
    steeply enough (``ground.GROUND_GRAZE``), ``a`` is within ``reach_m`` and the frame's depth there agrees with
    ``a`` to within ``depth_bound`` of it: the rules of the texels, on the pixels. None when no frame saw any.

    The texel is ``PIXELS_PER_TEXEL`` pixels' footprint, ``a / f`` (``f`` the picture's focal length in the depth
    map's pixels), at the median ground distance: the median of ``a`` over the ground the frames saw, each pixel
    weighing the area it covers there (``(a / f)**2 / sine``), so that the near ground, which fills the pictures
    with small pixels, does not set the texel for all of it; ``texel_m`` overrides it."""
    n, h, w = views.depth.shape
    jj, ii = np.mgrid[FOOTPRINT_STEP // 2 : h : FOOTPRINT_STEP, FOOTPRINT_STEP // 2 : w : FOOTPRINT_STEP]
    ii, jj = ii.ravel(), jj.ravel()
    boxes = np.full((n, 4), np.nan)
    points, margins = [np.empty((2, 0))] * n, np.zeros(n)
    distances, texels, areas = [], [], []
    for k in range(n):
        eye = views.c2w[k, :3, 3]
        ray = _rays(views, k, ii, jj)
        down = ray[1] < 0
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(down, (height - eye[1]) / ray[1], 0.0)  # along the forward, where the ray meets the plane
            sine = -ray[1] / np.linalg.norm(ray, axis=0)
        own = views.depth[k, jj, ii] / 1000.0
        keep = (
            down & (a > NEAR_M) & (a < reach_m) & (sine >= ground.GROUND_GRAZE) & ok[k, jj, ii]
            & (np.abs(own - a) < depth_bound * a)
        )  # fmt: skip
        if not keep.any():
            continue
        a, sine = a[keep], sine[keep]
        x, z = eye[0] + a * ray[0][keep], eye[2] + a * ray[2][keep]
        f = float(np.sqrt(views.K[k, 0] * views.K[k, 1])) * views.scale  # the picture's focal length, depth-map pixels
        margin = (FOOTPRINT_STEP + 1) * float(np.max(a / (f * sine)))  # what the stride may have jumped over, metres
        boxes[k] = x.min() - margin, x.max() + margin, z.min() - margin, z.max() + margin
        points[k], margins[k] = np.stack([x, z]), margin
        distances.append(a)
        texels.append(a / f)
        areas.append((a / f) ** 2 / sine)
    if not distances:
        return None
    seen = ~np.isnan(boxes[:, 0])
    lo = np.array([boxes[seen, 0].min(), boxes[seen, 2].min()])
    hi = np.array([boxes[seen, 1].max(), boxes[seen, 3].max()])
    area = np.concatenate(areas)
    pixel, distance = (_weighted_median(np.concatenate(v), area) for v in (texels, distances))
    return Footprint(
        boxes, points, margins, lo, hi, pixel * PIXELS_PER_TEXEL if texel_m is None else texel_m, distance, len(area)
    )


def _sample(
    views: Views,
    k: int,
    ok: np.ndarray,
    height: float,
    box: tuple[int, int, int, int],
    band: tuple[int, int],
    origin: np.ndarray,
    texel: float,
    *,
    reach_m: float,
    depth_bound: float,
    bilinear: bool,
    stretch: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What frame ``k`` vouches for in the texels of ``box`` (first row, last row, first column, last column, past
    the end) of the grid whose rows ``band`` (first, width) are being worked on: their flat indices into the band's
    texels, the weight of the frame's view of each and its colour there (uint8 (m, 3)). The box's numbers are metres
    from the eye in float32: a texel is millimetres."""
    r0, r1, c0, c1 = box
    c2w, (fx, fy, cx, cy), s = views.c2w[k], views.K[k], views.scale
    depth = views.depth[k]
    h, w = depth.shape
    # The texels' middles from the eye, along x and z, and the plane's height under it (y, below the eye).
    dx = (origin[0] + (np.arange(c0, c1) + 0.5) * texel - c2w[0, 3]).astype(np.float32)
    dz = (origin[2] + (np.arange(r0, r1) + 0.5) * texel - c2w[2, 3]).astype(np.float32)
    dy = np.float32(height - c2w[1, 3])
    R = c2w[:3, :3].astype(np.float32)
    # Texels in front of the camera (z back is negative), within reach, and looked at steeply: with y below the eye
    # the sine is -dy / distance, so ``sine >= GROUND_GRAZE`` is distance**2 <= dy**2 / GROUND_GRAZE**2.
    along = -(R[0, 2] * dx[None, :] + R[2, 2] * dz[:, None] + R[1, 2] * dy)
    square = (dx**2 + dy**2)[None, :] + (dz**2)[:, None]
    smear = np.float32(
        stretch * float(np.sqrt(fx * fy)) * s * texel * -dy
    )  # distance**2 / -dy is the length along the look
    look = (
        (along > NEAR_M) & (along < reach_m) & (square <= dy**2 / ground.GROUND_GRAZE**2) & (dy < 0) & (square <= smear)
    )
    at = np.flatnonzero(look)
    if not len(at):
        return at, np.empty(0, np.float32), np.empty((0, 3), np.uint8)
    along, square = along.ravel()[at], square.ravel()[at]
    row, col = np.divmod(at, c1 - c0)
    x, z = dx[col], dz[row]
    at = (row + (r0 - band[0])) * band[1] + col + c0  # into the band's texels
    u = (((R[0, 0] * x + R[2, 0] * z + R[1, 0] * dy) / along) * fx + cx + 0.5) * s - 0.5
    v = (((-(R[0, 1] * x + R[2, 1] * z + R[1, 1] * dy)) / along) * fy + cy + 0.5) * s - 0.5
    inside = (np.abs((u + 0.5) / w - 0.5) <= 0.5 - ground.EDGE) & (np.abs((v + 0.5) / h - 0.5) <= 0.5 - ground.EDGE)
    at, along, square, u, v = (a[inside] for a in (at, along, square, u, v))
    pixel = np.round(v).astype(np.int64) * w + np.round(u).astype(np.int64)
    own = depth.ravel()[pixel] / 1000.0
    agree = ok[k].ravel()[pixel] & (np.abs(own - along) < depth_bound * along)
    at, square, u, v = (a[agree] for a in (at, square, u, v))
    weight = -dy / square  # sine / distance**2, with the sine -dy / distance
    picture = views.colour[k].reshape(-1, 3)
    if not bilinear:
        return at, weight.astype(np.float32), picture[np.round(v).astype(np.int64) * w + np.round(u).astype(np.int64)]
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = (u - u0)[:, None], (v - v0)[:, None]
    u1, v1 = np.minimum(u0 + 1, w - 1), np.minimum(v0 + 1, h - 1)
    mix = (
        picture[v0 * w + u0] * ((1 - fu) * (1 - fv)) + picture[v0 * w + u1] * (fu * (1 - fv))
        + picture[v1 * w + u0] * ((1 - fu) * fv) + picture[v1 * w + u1] * (fu * fv)
    )  # fmt: skip
    return at, weight.astype(np.float32), np.clip(np.rint(mix), 0, 255).astype(np.uint8)


def _mix(weights: np.ndarray, power: float) -> np.ndarray:
    """The mixing weights (m, SLOTS) summing to 1 of texels whose slots hold ``weights`` (0 for a free slot): each to
    ``power`` over the texel's best, normalised; ``power`` inf gives the best frame all of it."""
    best = weights.max(1, keepdims=True)
    mix = (weights >= best).astype(np.float32) if np.isinf(power) else (weights / best) ** np.float32(power)
    return mix / mix.sum(1, keepdims=True)


def _runs(seen_by: Footprint, origin: np.ndarray, texel: float, width: int, rows: int) -> list[dict]:
    """Per frame, {block row: (first block, last block)} of the ``BLOCK``-texel blocks of the grid that hold ground the
    frame saw, with the pre-pass's margin around it (the blocks that margin reaches)."""
    out = []
    for points, margin in zip(seen_by.points, seen_by.margins, strict=True):
        runs: dict[int, tuple[int, int]] = {}
        if points.shape[1]:
            reach = int(np.ceil(margin / texel / BLOCK))
            col = np.floor((points[0] - origin[0]) / texel / BLOCK).astype(np.int64)
            row = np.floor((points[1] - origin[2]) / texel / BLOCK).astype(np.int64)
            n_col, n_row = -(-width // BLOCK), -(-rows // BLOCK)
            occupied = np.zeros((n_row, n_col), bool)
            occupied[np.clip(row, 0, n_row - 1), np.clip(col, 0, n_col - 1)] = True
            padded = np.pad(occupied, reach)
            grown = np.zeros_like(occupied)
            for dr in range(2 * reach + 1):
                for dc in range(2 * reach + 1):
                    grown |= padded[dr : dr + n_row, dc : dc + n_col]
            for br in np.flatnonzero(grown.any(1)):
                cols = np.flatnonzero(grown[br])
                runs[int(br)] = (int(cols[0]), int(cols[-1]))
        out.append(runs)
    return out


def agreeing(
    weights: np.ndarray, colours: np.ndarray, tolerance: float = AGREE_TOLERANCE
) -> tuple[np.ndarray, np.ndarray]:
    """The rule of S19f on texels' slots: ``weights`` (m, SLOTS), 0 for a free slot, and ``colours`` (m, SLOTS, 3)
    uint8, at least ``MIN_VOTES`` of them filled in each row. A frame whose colour is farther than ``tolerance``
    from the row's per-channel median (the mean of the two middle values for an even count), in the square root of
    linear light, gets weight 0, but for the one nearest the median (the lowest slot of equals): when all are far
    from it, one is left. Returns the new weights and how many frames of each row were dropped (m,)."""
    filled = weights > 0
    votes = filled.sum(1)
    root = np.where(filled[..., None], ROOT[colours], AGREE_PAD)
    ranked = np.sort(root, axis=1)  # free slots last
    low, high = ((votes - 1) // 2)[:, None, None], (votes // 2)[:, None, None]
    median = 0.5 * (np.take_along_axis(ranked, low, 1) + np.take_along_axis(ranked, high, 1))  # (m, 1, 3)
    far = np.where(filled, np.linalg.norm(root - median, axis=2), np.inf)
    drop = filled & (far > tolerance)
    drop[np.arange(len(drop)), far.argmin(1)] = False
    return np.where(drop, 0.0, weights).astype(weights.dtype), drop.sum(1)


def texture(
    views: Views,
    height: float,
    *,
    reach_m: float,
    depth_bound: float,
    movers: np.ndarray | None = None,
    texel_m: float | None = None,
    agree: bool = True,
    tolerance: float = AGREE_TOLERANCE,
    min_votes: int = MIN_VOTES,
    power: float = WEIGHT_POWER,
    stretch: float = MAX_STRETCH,
    bilinear: bool = True,
    edges: bool = True,
    slots: int = SLOTS,
    full_views: float = FULL_VIEWS,
) -> Texture | None:
    """The plane ``y = height`` coloured from ``views`` (see the module's text), None when no frame saw any of it.
    ``reach_m`` and ``depth_bound`` are the source's (``dataset.read_source``); ``movers`` (n, h, w) names pixels
    that must not paint. The keywords after ``texel_m`` are for the sweeps; their defaults are the constants."""
    started = time.monotonic()
    ok = usable(views, movers, edges=edges)
    seen_by = footprint(views, height, ok, reach_m=reach_m, depth_bound=depth_bound, texel_m=texel_m)
    if seen_by is None:
        return None
    texel = round(seen_by.texel_m if texel_m is None else texel_m, 6)  # a number that scene.json can hold exactly
    extent = seen_by.hi - seen_by.lo
    texel = max(texel, round(float(extent.max()) / (MAX_SIDE - 1) + 5e-7, 6))  # the grid fits MAX_SIDE texels a side
    origin = np.array([round(float(seen_by.lo[0]), 4), height, round(float(seen_by.lo[1]), 4)])
    width, rows = (int(v) for v in np.ceil(extent / texel) + 1)
    colour = np.zeros((rows, width, 3), np.uint8)
    alpha = np.zeros((rows, width), np.uint8)
    # Each frame's runs of blocks: per block row, the first and last block of columns that hold what it saw.
    runs = _runs(seen_by, origin, texel, width, rows)
    full = full_views * REFERENCE_SINE / seen_by.distance_m**2  # the evidence that makes alpha 1
    band = max(BLOCK, BAND_TEXELS // width // BLOCK * BLOCK)
    vouched = kept = dropped = voted = slots_voted = 0
    for first in range(0, rows, band):
        last = min(first + band, rows)
        weights = np.zeros(((last - first) * width, slots), np.float32)
        colours = np.zeros(((last - first) * width, slots, 3), np.uint8)
        filled = np.zeros((last - first) * width, np.uint8)  # slots taken, in the order the frames come
        for k in range(len(views.depth)):
            for br, (b0, b1) in runs[k].items():
                if not first // BLOCK <= br < -(-last // BLOCK):
                    continue
                c0, c1 = b0 * BLOCK, min((b1 + 1) * BLOCK, width)
                r0, r1 = max(br * BLOCK, first), min((br + 1) * BLOCK, last, rows)
                flat, weight, rgb = _sample(views, k, ok, height, (r0, r1, c0, c1), (first, width), origin, texel,
                                            reach_m=reach_m, depth_bound=depth_bound, bilinear=bilinear, stretch=stretch)  # fmt: skip
                if not len(flat):
                    continue
                vouched += len(flat)
                slot = filled[flat]
                free = slot < slots  # a free slot is taken; a texel with none replaces its weakest, if this is better
                weights[flat[free], slot[free]], colours[flat[free], slot[free]] = weight[free], rgb[free]
                filled[flat[free]] += 1
                flat, weight, rgb = flat[~free], weight[~free], rgb[~free]
                mine = weights[flat]
                weakest = mine.argmin(1)
                better = weight > mine[np.arange(len(flat)), weakest]
                flat, weakest = flat[better], weakest[better]
                weights[flat, weakest], colours[flat, weakest] = weight[better], rgb[better]
                kept += int(free.sum() + better.sum())
        votes = (weights > 0).sum(1)
        voting = np.flatnonzero(votes >= min_votes)
        voted += len(voting)
        slots_voted += int(votes[voting].sum())
        if agree and len(voting):
            weights[voting], out = agreeing(weights[voting], colours[voting], tolerance)
            dropped += int(out.sum())
        evidence = weights.sum(1)  # what the frames that count spent on the texel, before the power
        seen = np.flatnonzero(evidence > 0)
        mix = _mix(weights[seen], power)
        light = (LINEAR[colours[seen]] * mix[..., None]).sum(1)
        band_colour = np.zeros(((last - first) * width, 3), np.uint8)
        band_alpha = np.zeros((last - first) * width, np.uint8)
        band_colour[seen] = encode(light)
        if full_views == 0:
            band_alpha[seen] = 255
        else:
            band_alpha[seen] = np.rint(255 * np.minimum(evidence[seen] / full, 1.0)).astype(np.uint8)
        colour[first:last], alpha[first:last] = band_colour.reshape(-1, width, 3), band_alpha.reshape(-1, width)
    seen_rows, seen_cols = np.flatnonzero(alpha.any(1)), np.flatnonzero(alpha.any(0))
    if not len(seen_rows):
        return None
    r0, r1, c0, c1 = seen_rows[0], seen_rows[-1] + 1, seen_cols[0], seen_cols[-1] + 1  # the seen texels' box
    colour, alpha = colour[r0:r1], alpha[r0:r1]
    colour, alpha = colour[:, c0:c1], alpha[:, c0:c1]
    origin = np.array([round(origin[0] + c0 * texel, 4), height, round(origin[2] + r0 * texel, 4)])
    seen_texels = int((alpha > 0).sum())
    stats = {
        "texels": int(alpha.size),
        "seen": seen_texels,
        "seen_m2": round(seen_texels * texel**2, 1),
        "median_distance_m": round(seen_by.distance_m, 2),
        "samples_vouched": vouched,  # (texel, frame) pairs that a frame vouched for
        "samples_kept": kept,  # of them, taken into a slot at the time (the best ``slots`` stay)
        "texels_voted": voted,  # texels with at least ``min_votes`` frames
        "frames_voted": slots_voted,  # their frames (slots filled), of which ``samples_dropped`` were left out
        "samples_dropped": dropped,  # frames the rule left out of a texel
        "seconds": round(time.monotonic() - started, 2),
    }
    return Texture(colour, alpha, origin, texel, height, stats)


def _fill_along(colour: np.ndarray, have: np.ndarray, texels: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """``colour`` (rows, columns, 3) with each texel that ``have`` no colour for given that of the nearest one that has
    it along ``axis``, if that is within ``texels``; and ``have`` with those added."""
    n = have.shape[axis]
    at = np.arange(n).reshape([-1 if a == axis else 1 for a in range(2)])
    before = np.maximum.accumulate(np.where(have, at, -n), axis=axis)  # the last texel with colour at or before this
    after = np.flip(np.minimum.accumulate(np.flip(np.where(have, at, 2 * n), axis), axis=axis), axis)  # the first after
    nearer = after - at < at - before
    source = np.where(nearer, after, before)
    fill = ~have & (np.where(nearer, after - at, at - before) <= texels)
    taken = np.take_along_axis(colour, np.clip(source, 0, n - 1)[..., None], axis)
    return np.where(fill[..., None], taken, colour), have | fill


def pad(colour: np.ndarray, seen: np.ndarray, texels: int = PAD_TEXELS) -> np.ndarray:
    """``colour`` with each unseen texel within ``texels`` of a seen one, along a row and then along a column, given
    that one's colour. Under alpha 0 none of it is drawn; it keeps the picture's filtering and JPEG blocks from
    bringing black into the edge of the seen ground."""
    padded, have = _fill_along(colour, seen, texels, 1)
    return _fill_along(padded, have, texels, 0)[0]


def write(tex: Texture, folder: Path) -> dict:
    """``ground.jpg`` and ``ground_alpha.png`` in ``folder``, and the ``texture`` entry of ``scene.json``'s
    ``mesh.ground`` that says what they are (paths from the moment, which is ``folder``'s parent)."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pad(tex.colour, tex.alpha > 0)).save(
        folder / COLOUR_FILE, quality=JPEG_QUALITY, subsampling=0, optimize=True
    )
    Image.fromarray(tex.alpha).save(folder / ALPHA_FILE, optimize=True)
    width, height = tex.size
    return {
        "colour": f"{folder.name}/{COLOUR_FILE}",
        "alpha": f"{folder.name}/{ALPHA_FILE}",
        "origin": [round(float(v), 4) for v in tex.origin],
        "u": [1.0, 0.0, 0.0],
        "v": [0.0, 0.0, 1.0],
        "texel_m": tex.texel_m,
        "width": width,
        "height": height,
    }


def clear(folder: Path) -> None:
    """Remove the texture's files from ``folder``: none that the mesh's entry does not list."""
    for name in (COLOUR_FILE, ALPHA_FILE):
        (folder / name).unlink(missing_ok=True)


def make(
    views: Views,
    height: float,
    folder: Path,
    *,
    reach_m: float,
    depth_bound: float,
    movers: np.ndarray | None = None,
    say: Callable[[str], None] = print,
) -> dict | None:
    """The texture of the plane at ``height`` written to ``folder`` (``write``), or None: none of it was seen, or it
    could not be written. The mesh is already made, and nothing about its texture may lose it."""
    clear(folder)
    try:
        tex = texture(views, height, reach_m=reach_m, depth_bound=depth_bound, movers=movers)
        if tex is None:
            say("No texture for the ground: no frame vouched for any of it")
            return None
        entry = write(tex, folder)
    except Exception as error:
        clear(folder)
        say(f"No texture for the ground ({error}); the mesh is kept")
        return None
    kilobytes = sum((folder / name).stat().st_size for name in (COLOUR_FILE, ALPHA_FILE)) / 1000
    say(f"Texture for the ground: {entry['width']}x{entry['height']} texels of {tex.texel_m * 100:.1f} cm, "
        f"{tex.stats['seen_m2']:.0f} m2 seen ({tex.stats['seen'] / tex.alpha.size:.0%} of the picture), "
        f"{kilobytes:.0f} kB, {tex.stats['seconds']:.1f} s")  # fmt: skip
    return entry
