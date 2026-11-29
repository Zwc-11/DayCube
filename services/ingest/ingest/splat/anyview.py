"""A scan's mesh drawn from any viewpoint with the recording's own pixels, the way the viewer paints it: no model is
trained and nothing is baked. ``ingest.imagined.request`` makes the view that a model paints the rest of from it, and
``eval/videoscan/behind.py`` scores it against a simulated walk.

For each pixel of the view, the surface the fused mesh has there; its colour is the colour of the frame that
saw that surface from the direction most like the view's. A frame saw a surface when the mesh in front of that
frame is at the surface's distance (within ``AGREE_M``): a surface behind another one, or out of the picture,
was not seen. A pixel where the mesh has a hole or where no frame saw the surface is not drawn.

The scan is read from a moment's folder: ``mesh/scene.glb`` (what Open3D writes) and ``mesh/frames/`` (the
pictures and ``index.json``, ``ingest.splat.frames``: world metres, +y up, cameras looking along ``forward``,
intrinsics as fractions of the picture, ``v`` down from the top).
"""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

AGREE_M = 0.08  # how far apart (m) a frame's mesh surface and a point may be for the frame to have seen the point
NEAR_M = 0.1  # a frame sees nothing nearer than this
EDGE = 0.02  # nor within this share of the picture's edge
SEEN_SCALE = 2  # the mesh is cast into each frame at 1/2 its size: the depth that frame saw


class View(NamedTuple):
    picture: np.ndarray  # (h, w, 3) uint8, grey (128) where nothing is drawn
    drawn: np.ndarray  # (h, w) bool: a surface of the mesh is there and a frame saw it
    depth: np.ndarray  # (h, w) metres along the view's forward, 0 where nothing is drawn
    points: np.ndarray  # (h, w, 3) float32: where each pixel's ray meets the mesh, NaN where it meets none


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def read_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and triangles (m, 3) of the ``.glb`` that Open3D writes. Its buffer is a data URI in the
    JSON chunk, which Open3D's own reader refuses."""
    raw = path.read_bytes()
    doc = json.loads(raw[20 : 20 + struct.unpack("<I", raw[12:16])[0]])
    binary = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])
    primitive = doc["meshes"][0]["primitives"][0]

    kinds = {5123: "<u2", 5125: "<u4", 5126: "<f4"}  # glTF component types: unsigned short, unsigned int, float

    def accessor(index: int, width: int) -> np.ndarray:
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binary, kinds[a["componentType"]], a["count"] * width, offset)

    # Open3D writes the indices as 16 bit when the mesh has fewer than 65536 vertices, and as 32 bit otherwise.
    return (
        accessor(primitive["attributes"]["POSITION"], 3).reshape(-1, 3),
        accessor(primitive["indices"], 1).reshape(-1, 3).astype(np.uint32),
    )


def grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The centres of a (h, w) picture's pixels as fractions of its width (u) and height (v, down)."""
    return np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)


def directions(
    u: np.ndarray,
    v: np.ndarray,
    forward: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    intrinsics: Sequence[float],
) -> np.ndarray:
    """The rays through the picture points (u, v) of a camera whose intrinsics are (fx, fy, cx, cy), as a share
    of the picture. Their component along ``forward`` is 1, so a depth times a ray is the point."""
    fx, fy, cx, cy = intrinsics
    return ((u - cx) / fx)[..., None] * right - ((v - cy) / fy)[..., None] * up + forward


class Scan:
    """A mesh and the frames that saw it, ready to be looked at from anywhere."""

    def __init__(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        frames: Sequence[dict],
        pictures: Sequence[np.ndarray],
        agree: float = AGREE_M,
    ) -> None:
        """``frames``: ``index.json``'s entries (position, forward, up, fx, fy, cx, cy); ``pictures``: theirs,
        (h, w, 3) uint8. ``agree``: see ``AGREE_M``."""
        import open3d as o3d  # the mesh extra's: imported where used, so the scorer's other parts need not have it

        self.agree = agree
        self.pictures = list(pictures)
        self.eyes = np.array([f["position"] for f in frames])
        self.forwards = unit(np.array([f["forward"] for f in frames]))
        ups = unit(np.array([f["up"] for f in frames]))
        self.ups = unit(ups - (ups * self.forwards).sum(1, keepdims=True) * self.forwards)
        self.rights = np.cross(self.forwards, self.ups)
        self.intrinsics = np.array([[f["fx"], f["fy"], f["cx"], f["cy"]] for f in frames])
        self.mesh = o3d.t.geometry.RaycastingScene()
        self.mesh.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(triangles))
        # What each frame sees of the mesh: its distance along the frame's forward, infinite where nothing.
        h, w = self.pictures[0].shape[:2]
        w, h = w // SEEN_SCALE, h // SEEN_SCALE
        self.seen = np.empty((len(self), h, w), np.float32)
        for j in range(len(self)):
            rays = unit(directions(*grid(w, h), *self.camera(j)))
            points, hit = self.cast(self.eyes[j], rays)
            self.seen[j] = np.where(hit, ((points - self.eyes[j]) * self.forwards[j]).sum(-1), np.inf)

    @classmethod
    def load(cls, moment: Path) -> Scan:
        """The scan of a moment's folder."""
        vertices, triangles = read_glb(moment / "mesh/scene.glb")
        frames = json.loads((moment / "mesh/frames/index.json").read_text())["frames"]
        pictures = [np.asarray(Image.open(moment / "mesh/frames" / f["file"]).convert("RGB")) for f in frames]
        return cls(vertices, triangles, frames, pictures)

    def __len__(self) -> int:
        return len(self.eyes)

    def camera(self, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Frame ``j``'s forward, right, up and intrinsics, as ``directions`` takes them."""
        return self.forwards[j], self.rights[j], self.ups[j], self.intrinsics[j]

    def cast(self, eye: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the (h, w, 3) unit ``rays`` from ``eye`` hit the mesh (h, w, 3), and whether each hit anything."""
        import open3d as o3d

        origins = np.broadcast_to(eye, rays.shape)
        hits = self.mesh.cast_rays(o3d.core.Tensor(np.concatenate([origins, rays], -1).astype(np.float32)))
        t = hits["t_hit"].numpy()
        return eye + rays * np.where(np.isfinite(t), t, 0)[..., None], np.isfinite(t)

    def colour(self, points: np.ndarray, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each of the (n, 3) surface ``points``' colour, seen from ``eye``: that of the frame which saw it from
        the direction most like ``eye``'s, and whether any frame did."""
        best = np.full(len(points), np.inf)  # 1 - cosine of the angle between the frame's direction and ours
        rgb = np.zeros((len(points), 3), np.uint8)
        mine = unit(points - eye)
        for j in range(len(self)):
            q = points - self.eyes[j]
            z = q @ self.forwards[j]
            fx, fy, cx, cy = self.intrinsics[j]
            ahead = np.maximum(z, 1e-6)
            u = cx + fx * (q @ self.rights[j]) / ahead
            v = cy - fy * (q @ self.ups[j]) / ahead
            ok = (z > NEAR_M) & (u > EDGE) & (u < 1 - EDGE) & (v > EDGE) & (v < 1 - EDGE)
            sh, sw = self.seen[j].shape
            mesh_z = self.seen[j][np.clip((v * sh).astype(int), 0, sh - 1), np.clip((u * sw).astype(int), 0, sw - 1)]
            ok &= np.abs(mesh_z - z) < self.agree
            score = 1 - (mine * unit(q)).sum(1)
            take = ok & (score < best)
            best[take] = score[take]
            ph, pw = self.pictures[j].shape[:2]
            rgb[take] = self.pictures[j][
                np.clip((v[take] * ph).astype(int), 0, ph - 1), np.clip((u[take] * pw).astype(int), 0, pw - 1)
            ]
        return rgb, np.isfinite(best)

    def render(
        self, eye: Sequence[float], forward: Sequence[float], up: Sequence[float], vfov: float, w: int, h: int
    ) -> View:
        """The scan from ``eye`` looking along ``forward`` (vertical field of view ``vfov`` radians), (h, w)."""
        eye = np.asarray(eye, float)
        forward = unit(np.asarray(forward, float))
        right = unit(np.cross(forward, up))
        up = np.cross(right, forward)
        fy = 0.5 / np.tan(vfov / 2)
        rays = unit(directions(*grid(w, h), forward, right, up, (fy * h / w, fy, 0.5, 0.5)))
        points, hit = self.cast(eye, rays)
        picture = np.full((h, w, 3), 128, np.uint8)
        drawn = np.zeros((h, w), bool)
        rgb, got = self.colour(points[hit], eye)
        picture[hit] = np.where(got[:, None], rgb, 128)
        drawn[hit] = got
        depth = np.where(drawn, ((points - eye) * forward).sum(-1), 0.0)
        return View(picture, drawn, depth, np.where(hit[..., None], points, np.nan).astype(np.float32))
