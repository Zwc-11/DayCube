# /// script
# requires-python = "==3.11.*"
# dependencies = ["bpy==5.0.1", "numpy", "OpenEXR>=3.3", "pillow"]
# ///
"""A small simulated square with a walk through it, rendered with Blender's path tracer on the processor: the
video a phone would record, and what a camera behind and above that phone would really see at the same moments,
with every camera's exact pose and the true depth of every picture. It is the answer key for ``behind.py``, which
scores how a video scan (``daycube scan-video``, docs/splat.md) looks from there.

    uv run --script eval/videoscan/town.py OUT [--only phone|behind|above] [--frames A:B] [--samples N]

The script declares its own dependencies (Blender as a Python module, OpenEXR), so nothing is added to the
project's environments; ``ffmpeg`` must be on the PATH. The square, the walk and the cameras are fixed (one seed,
one set of sizes and times), so every run draws the same pictures. It writes:

- ``OUT/phone/NNNN.png``: the 100 pictures of a 20 s walk at 5 a second, 640 x 360, as a phone's main camera
  filming landscape would take them, and ``OUT/walk.mp4``, those pictures as the video the scan is made from.
- ``OUT/behind/NNNN.png`` and ``OUT/above/NNNN.png``: 38 each, 832 x 480, every half second from the first:
  a camera 3 m behind the phone and 2 m above it, and one 6 m above it looking down.
- ``NNNN.npy`` beside each picture: its depth, float32 metres along the camera's forward, 0 where there is
  only sky.
- ``OUT/poses.json``: every camera's position, forward and up (metres, +z up) and its horizontal field of view.

``--only`` renders one of the three sets, ``--frames A:B`` a slice of a set's frames (``--only phone --frames
0:1 --samples 2`` is a smoke test of a few seconds), ``--samples N`` sets the path tracer's samples a pixel
(16, then denoised). A picture whose ``.png`` exists is not rendered again, so an interrupted run resumes.

On 2 processor cores, at the default 16 samples, a phone picture takes 7.5 s and a view 12.7 s: the whole walk, about 30 minutes. Blender
writes each picture as one EXR file with a part for every pass (the picture, its depth, the picture before
denoising); ``convert`` reads the first two and removes the file.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

# isort: off
import bpy  # first: it puts Blender's own modules on the path
import bmesh
from mathutils import Matrix, Vector

# isort: on
import numpy as np
import OpenEXR
from PIL import Image

SEED = 7  # of the shake in the tree crowns, the only randomness in the scene
SECONDS, RATE = 20.0, 5  # a 20 s walk filmed at 5 frames a second
SPEED, EYE = 1.2, 1.5  # metres a second, and how high the phone is held
VIEW_TIMES = [1.0 + 0.5 * k for k in range(38)]  # when the cameras behind and above look, seconds into the walk

Point = Sequence[float] | np.ndarray
Palette = dict[str, "bpy.types.Material"]
Camera = Callable[[float], tuple[np.ndarray, np.ndarray]]  # time -> eye, unit forward


class Lens(NamedTuple):
    size: tuple[int, int]  # width and height, px
    hfov: float  # horizontal field of view, radians


PHONE = Lens((640, 360), math.radians(69.4))
VIEW = Lens((832, 480), 2 * math.atan(math.tan(math.radians(60.0) / 2) * 832 / 480))  # 60 degrees vertically


# ---- materials: every surface carries fine pattern, so a misplaced pixel shows ------------------------------------


def link(tree: bpy.types.NodeTree, source: object, target: object) -> None:
    tree.links.new(source, target)


def grain(tree: bpy.types.NodeTree, coords: object, amount: float) -> object:
    """A grey noise around 1, ``amount`` either way, that scales a surface's colour."""
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 8.0
    link(tree, coords.outputs["Object"], noise.inputs["Vector"])
    squeeze = tree.nodes.new("ShaderNodeMapRange")
    squeeze.inputs["To Min"].default_value = 1.0 - 2 * amount
    squeeze.inputs["To Max"].default_value = 1.0 + 2 * amount
    link(tree, noise.outputs[0], squeeze.inputs["Value"])
    grey = tree.nodes.new("ShaderNodeCombineColor")
    for channel in range(3):
        link(tree, squeeze.outputs[0], grey.inputs[channel])
    return grey.outputs[0]


def bricks(
    tree: bpy.types.NodeTree,
    coords: object,
    colour: Sequence[float],
    joints: Sequence[float],
    scale: float,
    panes: bool,
) -> object:
    """Bricks of ``colour`` with ``joints`` between, ``scale`` to the metre. For ``panes`` the pattern runs along
    a wall and up it (a wall of windows, the joints being the wall between them)."""
    brick = tree.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = scale
    brick.inputs["Color1"].default_value = (*colour, 1)
    brick.inputs["Color2"].default_value = (*[min(1, c * 1.18) for c in colour], 1)
    brick.inputs["Mortar"].default_value = (*joints, 1)
    if not panes:
        link(tree, coords.outputs["Object"], brick.inputs["Vector"])
        return brick.outputs["Color"]
    brick.offset = 0.0
    brick.inputs["Mortar Size"].default_value = 0.22
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.25
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    along = tree.nodes.new("ShaderNodeMath")  # x + y: along the wall, whichever way it faces
    join = tree.nodes.new("ShaderNodeCombineXYZ")
    link(tree, coords.outputs["Object"], split.inputs[0])
    link(tree, split.outputs["X"], along.inputs[0])
    link(tree, split.outputs["Y"], along.inputs[1])
    link(tree, along.outputs[0], join.inputs["X"])
    link(tree, split.outputs["Z"], join.inputs["Y"])
    link(tree, join.outputs[0], brick.inputs["Vector"])
    return brick.outputs["Color"]


def material(
    name: str,
    colour: Sequence[float],
    rough: float = 0.8,
    pattern: str | None = None,
    colour2: Sequence[float] | None = None,
    scale: float = 1.0,
    speckle: float = 0.12,
) -> bpy.types.Material:
    """A surface of ``colour`` with noise speckle. ``pattern`` "brick" lays ``colour2`` joints over it, "panes"
    the same as a wall of windows, ``scale`` to the metre."""
    surface = bpy.data.materials.new(name)
    surface.use_nodes = True
    tree = surface.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    coords = tree.nodes.new("ShaderNodeTexCoord")
    base = tree.nodes.new("ShaderNodeMix")  # the colour times the speckle
    base.data_type = "RGBA"
    base.blend_type = "MULTIPLY"
    base.inputs[0].default_value = 1.0
    link(tree, grain(tree, coords, speckle), base.inputs[7])
    if pattern in ("brick", "panes"):
        joints = colour2 or [c * 0.45 for c in colour]
        link(tree, bricks(tree, coords, colour, joints, scale, pattern == "panes"), base.inputs[6])
    else:
        base.inputs[6].default_value = (*colour, 1)
    link(tree, base.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    return surface


def palette() -> Palette:
    return {
        "paving": material("paving", (0.62, 0.61, 0.60), pattern="brick", scale=2.2, colour2=(0.30, 0.30, 0.31)),
        "asphalt": material("asphalt", (0.20, 0.20, 0.21), speckle=0.25),
        "white": material("white", (0.92, 0.92, 0.90)),
        "yellow": material("yellow", (0.95, 0.74, 0.10)),
        "red": material("red", (0.78, 0.12, 0.10)),
        "blue": material("blue", (0.12, 0.30, 0.72)),
        "teal": material("teal", (0.10, 0.62, 0.66), rough=0.5),
        "wood": material("wood", (0.42, 0.27, 0.15), pattern="brick", scale=5.0),
        "dark": material("dark", (0.05, 0.05, 0.06), rough=0.6),
        "metal": material("metal", (0.55, 0.57, 0.60), rough=0.4),
        "leaf": material("leaf", (0.14, 0.42, 0.12), speckle=0.3),
        "bark": material("bark", (0.30, 0.20, 0.12), speckle=0.3),
        "glass": material("glass", (0.20, 0.30, 0.38), rough=0.3),
        "water": material("water", (0.15, 0.40, 0.60), rough=0.2),
        "grass": material("grass", (0.25, 0.50, 0.18), speckle=0.3),
    }


# ---- shapes -----------------------------------------------------------------------------------------------------


def solid(name: str, shape: bmesh.types.BMesh, surface: bpy.types.Material) -> bpy.types.Object:
    """``shape`` as an object of the scene, wearing ``surface``."""
    mesh = bpy.data.meshes.new(name)
    shape.to_mesh(mesh)
    shape.free()
    thing = bpy.data.objects.new(name, mesh)
    thing.data.materials.append(surface)
    bpy.context.scene.collection.objects.link(thing)
    return thing


def box(name: str, centre: Point, size: Point, surface: bpy.types.Material, turn: float = 0.0) -> bpy.types.Object:
    """A cuboid of ``size`` (x, y, z) around ``centre``, turned ``turn`` radians about z."""
    shape = bmesh.new()
    placing = Matrix.Translation(centre) @ Matrix.Rotation(turn, 4, "Z") @ Matrix.Diagonal((*size, 1))
    bmesh.ops.create_cube(shape, size=1.0, matrix=placing)
    return solid(name, shape, surface)


def post(
    name: str,
    foot: Point,
    radius: float,
    height: float,
    surface: bpy.types.Material,
    top: float | None = None,
    sides: int = 20,
) -> bpy.types.Object:
    """An upright cone from ``foot`` up ``height``: a post, or narrowing to ``top``, a trunk or an umbrella."""
    shape = bmesh.new()
    placing = Matrix.Translation((foot[0], foot[1], foot[2] + height / 2))
    bmesh.ops.create_cone(
        shape,
        cap_ends=True,
        segments=sides,
        radius1=radius,
        radius2=radius if top is None else top,
        depth=height,
        matrix=placing,
    )
    return solid(name, shape, surface)


def ball(
    name: str, centre: Point, radius: float, surface: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Object:
    """A sphere, its corners shaken by 6% of the radius so a crown is not a perfect one."""
    shape = bmesh.new()
    bmesh.ops.create_icosphere(shape, subdivisions=3, radius=radius, matrix=Matrix.Translation(centre))
    for corner in shape.verts:
        corner.co += Vector(rng.normal(0, radius * 0.06, 3))
    return solid(name, shape, surface)


def wheel(name: str, centre: Point, radius: float, width: float, surface: bpy.types.Material) -> bpy.types.Object:
    """A tyre standing on its edge, its axle along y."""
    tyre = post(name, (0, 0, 0), radius, width, surface)
    tyre.matrix_world = (
        Matrix.Translation(centre) @ Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Translation((0, 0, -width / 2))
    )
    return tyre


# ---- the square -------------------------------------------------------------------------------------------------

# x, y of the centre, width, depth, height, wall colour, window colour
HOUSES = [
    (2, 22, 16, 10, 11, (0.70, 0.52, 0.40), (0.15, 0.22, 0.30)),
    (21, 24, 14, 12, 15, (0.78, 0.76, 0.70), (0.10, 0.16, 0.24)),
    (44, 21, 18, 10, 9, (0.55, 0.30, 0.25), (0.75, 0.80, 0.82)),
    (0, -24, 20, 12, 13, (0.45, 0.50, 0.58), (0.85, 0.82, 0.70)),
    (26, -25, 18, 12, 10, (0.82, 0.70, 0.45), (0.18, 0.20, 0.26)),
    (52, -4, 10, 26, 14, (0.60, 0.62, 0.66), (0.12, 0.20, 0.32)),
]
# x, y of the foot and the crown's radius
TREES = [
    (5, 9.5, 1.9),
    (-3, 6.5, 1.6),
    (29, 9.5, 2.1),
    (36, 5.5, 1.7),
    (8, -7.6, 1.5),
    (19, -7.8, 1.8),
    (38, -7.4, 1.6),
]
TRUCK = np.array([11.0, 5.4, 0.0])
CAR = np.array([27.0, -5.6, 0.0])


def streets(m: Palette) -> None:
    box("ground", (20, 0, -0.05), (120, 90, 0.1), m["paving"])
    box("road", (20, -11.5, 0.004), (120, 7, 0.01), m["asphalt"])
    for k in range(12):
        box(f"dash{k}", (-30 + 9 * k, -11.5, 0.012), (3, 0.18, 0.005), m["white"])
    for k in range(7):  # a crossing the walk passes over
        box(f"zebra{k}", (7.0, -2.6 + 0.9 * k, 0.006), (3.2, 0.5, 0.005), m["white"])
    box("line", (14, -4.2, 0.006), (44, 0.14, 0.005), m["yellow"])
    for k in range(5):  # parking bays beside the truck
        box(f"bay{k}", (12.5 + 2.9 * k, 6.5, 0.006), (0.12, 5.0, 0.005), m["white"])
    box("bluebay", (21.2, 6.5, 0.007), (2.3, 2.3, 0.005), m["blue"])
    box("redmark", (2.5, 3.5, 0.006), (1.2, 1.2, 0.005), m["red"])
    box("lawn", (30, 13, 0.02), (16, 8, 0.04), m["grass"])


def houses(m: Palette) -> None:
    for k, (x, y, w, d, h, wall, panes) in enumerate(HOUSES):
        facade = material(f"facade{k}", panes, pattern="panes", scale=0.5, colour2=wall, rough=0.5)
        box(f"house{k}", (x, y, h / 2), (w, d, h), facade)
        door_y = y - d / 2 * np.sign(y) if abs(y) > 10 else y  # on the face toward the square
        box(f"door{k}", (x - w / 4, door_y, 1.1), (1.4, 0.2, 2.2), m["dark"])


def truck(m: Palette) -> None:
    """A cab, a flat bed with rails, four wheels."""
    t = TRUCK
    box("bed", t + (0, 0, 1.05), (4.6, 2.2, 0.22), m["wood"])
    box("cab", t + (3.2, 0, 1.45), (1.8, 2.1, 1.7), m["teal"])
    box("windscreen", t + (4.11, 0, 1.75), (0.04, 1.7, 0.7), m["glass"])
    box("hood", t + (4.5, 0, 1.0), (1.0, 2.0, 0.8), m["teal"])
    box("bumper", t + (5.05, 0, 0.6), (0.15, 2.1, 0.25), m["metal"])
    box("plate", t + (-2.32, 0, 0.9), (0.03, 0.5, 0.14), m["white"])
    for side in (-1, 1):
        box(f"rail{side}", t + (0, side * 1.06, 1.55), (4.6, 0.08, 0.8), m["wood"])
    box("tail", t + (-2.28, 0, 1.55), (0.08, 2.2, 0.8), m["wood"])
    for k, (dx, dy) in enumerate([(-1.4, -1.0), (-1.4, 1.0), (3.6, -1.0), (3.6, 1.0)]):
        tyre = wheel(f"wheel{k}", t + (dx, dy, 0.47), 0.47, 0.3, m["dark"])
        hub = post(f"hub{k}", (0, 0, 0), 0.2, 0.32, m["metal"])
        hub.matrix_world = tyre.matrix_world


def car(m: Palette) -> None:
    c = CAR
    box("car", c + (0, 0, 0.62), (4.2, 1.8, 0.75), m["blue"])
    box("carroof", c + (-0.2, 0, 1.25), (2.2, 1.6, 0.55), m["glass"])
    for k, (dx, dy) in enumerate([(-1.3, -0.85), (-1.3, 0.85), (1.3, -0.85), (1.3, 0.85)]):
        wheel(f"cwheel{k}", c + (dx, dy, 0.33), 0.33, 0.22, m["dark"])


def furniture(m: Palette, rng: np.random.Generator) -> None:
    """A kiosk with an umbrella and chairs, benches, lamps, trees, bins, a fountain, planters."""
    box("kiosk", (22, 8.8, 1.4), (2.6, 2.6, 2.8), m["red"])
    box("kioskband", (22, 8.8, 2.2), (2.64, 2.64, 0.35), m["white"])
    box("counter", (22, 7.42, 1.0), (1.8, 0.12, 0.08), m["metal"])
    post("umbrellapole", (17.5, 9.5, 0), 0.03, 2.3, m["metal"])
    post("umbrella", (17.5, 9.5, 2.0), 1.5, 0.5, m["yellow"], top=0.02)
    for k, (dx, dy) in enumerate([(-0.8, 0.3), (0.7, 0.5), (0.1, -0.9)]):
        box(f"chair{k}", (17.5 + dx, 9.5 + dy, 0.25), (0.42, 0.42, 0.5), m["red"])
    for k, (x, y, turn) in enumerate([(3.0, -3.4, 0.0), (15.5, -3.3, 0.0), (24.5, 3.6, 0.5), (33, -2.5, 1.2)]):
        box(f"bench{k}", (x, y, 0.25), (1.8, 0.5, 0.5), m["wood"], turn=turn)
        box(f"back{k}", (x, y, 0.62), (1.8, 0.08, 0.3), m["wood"], turn=turn)
    for k, x in enumerate([-2, 10, 22, 34]):
        post(f"lamp{k}", (x, -6.6, 0), 0.07, 4.2, m["metal"])
        box(f"lamphead{k}", (x, -6.2, 4.2), (0.25, 0.9, 0.12), m["dark"])
    for k, (x, y, r) in enumerate(TREES):
        post(f"trunk{k}", (x, y, 0), 0.2, 2.8, m["bark"], top=0.14)
        ball(f"crown{k}", (x, y, 2.8 + r * 0.8), r, m["leaf"], rng)
    for k, (x, y) in enumerate([(6.2, -3.3), (18.3, -3.2), (25.5, 6.6)]):
        post(f"bin{k}", (x, y, 0), 0.28, 0.9, m["dark"] if k % 2 else m["metal"])
    post("basin", (33, 2.2, 0), 1.7, 0.5, m["metal"])
    post("pool", (33, 2.2, 0.42), 1.5, 0.1, m["water"])
    post("jet", (33, 2.2, 0.5), 0.12, 1.0, m["white"], top=0.05)
    for k, (x, y) in enumerate([(0.5, 8.5), (14.0, 10.5), (40, -3)]):
        box(f"planter{k}", (x, y, 0.3), (1.6, 0.7, 0.6), m["metal"])
        box(f"plants{k}", (x, y, 0.72), (1.5, 0.6, 0.25), m["leaf"])


def build_scene() -> None:
    """The square (paving, road, six buildings, a truck, a car and street furniture), a sun for shadows and a
    plain sky."""
    m = palette()
    streets(m)
    houses(m)
    truck(m)
    car(m)
    furniture(m, np.random.default_rng(SEED))
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("sky")
    scene.world.use_nodes = True
    sky = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    sky.inputs["Color"].default_value = (0.42, 0.62, 0.95, 1)
    sky.inputs["Strength"].default_value = 0.9
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.2
    sun.data.angle = math.radians(1.5)
    sun.rotation_euler = (math.radians(52), 0, math.radians(-38))
    scene.collection.objects.link(sun)


# ---- the walk and the cameras -----------------------------------------------------------------------------------


def walk(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the walker is and is heading at time ``t``, without the hand's shake: +x across the square, a slow
    S-curve, a turn at the end. The point is the phone's height above the ground; the heading is a unit vector."""
    x = -4 + SPEED * t
    y = -0.6 + 1.1 * math.sin(2 * math.pi * t / 17.0) + 0.04 * max(0.0, t - 14) ** 2
    dy = 1.1 * 2 * math.pi / 17.0 * math.cos(2 * math.pi * t / 17.0) + 0.08 * max(0.0, t - 14)
    heading = np.array([SPEED, dy, 0.0])
    return np.array([x, y, EYE]), heading / np.linalg.norm(heading)


def phone(t: float) -> tuple[np.ndarray, np.ndarray]:
    """The phone itself: the walk with step bounce, sway and the hand's tremor, looking a little down and toward
    things."""
    p, h = walk(t)
    side = np.array([-h[1], h[0], 0.0])
    p = p + np.array([0, 0, 0.02 * math.sin(2 * math.pi * 1.9 * t)]) + side * 0.02 * math.sin(2 * math.pi * 0.95 * t)
    yaw = math.radians(
        10 * math.sin(2 * math.pi * t / 9.0)
        + 0.6 * math.sin(2 * math.pi * 3.1 * t)
        + 0.3 * math.sin(2 * math.pi * 7.3 * t + 1)
    )
    pitch = math.radians(-7 + 0.4 * math.sin(2 * math.pi * 2.7 * t + 2))
    f = math.cos(yaw) * h + math.sin(yaw) * side
    f = math.cos(pitch) * f + math.sin(pitch) * np.array([0, 0, 1.0])
    return p, f / np.linalg.norm(f)


def behind(t: float) -> tuple[np.ndarray, np.ndarray]:
    """3 m behind the walker and 2 m above the phone, looking at the ground 4 m ahead of it."""
    p, h = walk(t)
    eye = p - 3 * h + [0, 0, 2.0]
    f = p + 4 * h - [0, 0, 1.0] - eye
    return eye, f / np.linalg.norm(f)


def above(t: float) -> tuple[np.ndarray, np.ndarray]:
    """6 m over the phone, half a metre behind it, looking at the ground 2 m ahead of the walker."""
    p, h = walk(t)
    eye = p - 0.5 * h + [0, 0, 6.0]
    f = np.array([p[0] + 2 * h[0], p[1] + 2 * h[1], 0.0]) - eye
    return eye, f / np.linalg.norm(f)


SETS: dict[str, tuple[Camera, Lens, list[float]]] = {
    "phone": (phone, PHONE, [k / RATE for k in range(int(SECONDS * RATE))]),
    "behind": (behind, VIEW, VIEW_TIMES),
    "above": (above, VIEW, VIEW_TIMES),
}


def aim(scene: bpy.types.Scene, eye: Sequence[float], forward: Sequence[float], lens: Lens) -> list[float]:
    """Put the scene's camera at ``eye`` looking along ``forward`` through ``lens`` (right-handed, +z up, no roll),
    and return its up."""
    f = Vector(forward)
    right = f.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(f)
    scene.camera.matrix_world = Matrix(
        (
            (right.x, up.x, -f.x, eye[0]),
            (right.y, up.y, -f.y, eye[1]),
            (right.z, up.z, -f.z, eye[2]),
            (0, 0, 0, 1),
        )
    )
    scene.camera.data.lens = 18.0 / math.tan(lens.hfov / 2)  # on a 36 mm sensor
    scene.render.resolution_x, scene.render.resolution_y = lens.size
    return [*map(float, up)]


def write_poses(scene: bpy.types.Scene, out: Path) -> None:
    """``poses.json``: every camera of every set, whether or not it is rendered now."""
    sets = {}
    for name, (where, lens, times) in SETS.items():
        frames = []
        for t in times:
            eye, forward = where(t)
            up = aim(scene, eye, forward, lens)
            frames.append({"t": t, "position": [*map(float, eye)], "forward": [*map(float, forward)], "up": up})
        sets[name] = {"size": lens.size, "hfov": lens.hfov, "frames": frames}
    note = "metres; cameras look along forward; depth in the files is distance along forward"
    (out / "poses.json").write_text(json.dumps({"up": [0, 0, 1], "note": note, **sets}))


# ---- rendering ----------------------------------------------------------------------------------------------------


def film(scene: bpy.types.Scene, samples: int) -> None:
    """The camera, and the path tracer's settings: ``samples`` a pixel (stopping early where a pixel has settled),
    three bounces, denoised; colour and depth written as 32-bit multilayer EXR, in linear light."""
    scene.camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(scene.camera)
    scene.camera.data.sensor_fit = "HORIZONTAL"
    scene.camera.data.sensor_width = 36.0
    scene.camera.data.clip_start = 0.05
    scene.camera.data.clip_end = 400
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "AUTO"
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True  # keep the scene between pictures
    bpy.context.view_layer.use_pass_z = True
    image = scene.render.image_settings
    image.media_type = "MULTI_LAYER_IMAGE"
    image.file_format = "OPEN_EXR_MULTILAYER"
    image.color_depth = "32"
    image.exr_codec = "ZIP"


def render(scene: bpy.types.Scene, exr: Path) -> None:
    scene.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)


def srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light to sRGB, both 0 to 1."""
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def convert(exr: Path) -> None:
    """The EXR file as ``.npy`` (the depth, metres along the camera's forward, 0 for sky) and ``.png`` (the
    picture), then removed. The picture is written last: where it exists, the frame is whole."""
    passes = {}
    with OpenEXR.File(str(exr)) as file:  # a part for each pass
        for part in file.parts:
            passes[part.name()] = np.array(next(iter(part.channels.values())).pixels)
    colour = next(v for k, v in passes.items() if k.endswith("Combined"))
    depth = next(v for k, v in passes.items() if k.endswith("Depth"))
    z = depth[..., 0] if depth.ndim == 3 else depth
    np.save(exr.with_suffix(".npy"), np.where(z > 1e4, 0, z).astype(np.float32))  # sky is ~1e10
    Image.fromarray((srgb(colour[..., :3]) * 255).round().astype(np.uint8)).save(exr.with_suffix(".png"))
    exr.unlink()


def encode(out: Path) -> None:
    """``walk.mp4``: the phone's pictures at the walk's frame rate, near lossless."""
    pictures = str(out / "phone" / "%04d.png")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", pictures]
    subprocess.run([*cmd, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out / "walk.mp4")], check=True)


def frame_slice(text: str | None, count: int) -> list[int]:
    """The frame numbers of ``A:B`` (either may be empty) among ``count``; all of them without it."""
    if text is None:
        return list(range(count))
    return list(range(count))[slice(*[int(x) if x else None for x in text.split(":")])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="the folder to write")
    parser.add_argument("--only", choices=list(SETS), help="render this set alone")
    parser.add_argument("--frames", help="A:B, a slice of each set's frames")
    parser.add_argument("--samples", type=int, default=16, help="path tracer samples a pixel")
    args = parser.parse_args()
    chosen = [args.only] if args.only else list(SETS)
    if "phone" in chosen and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on the PATH: install it before rendering, it makes walk.mp4 at the end")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    build_scene()
    film(scene, args.samples)
    args.out.mkdir(parents=True, exist_ok=True)
    write_poses(scene, args.out)
    for name in chosen:
        where, lens, times = SETS[name]
        (args.out / name).mkdir(exist_ok=True)
        for k in frame_slice(args.frames, len(times)):
            target = args.out / name / f"{k:04d}"
            if target.with_suffix(".png").exists():
                continue
            began = time.perf_counter()
            aim(scene, *where(times[k]), lens)
            render(scene, target.with_suffix(".exr"))
            convert(target.with_suffix(".exr"))
            print(f"{name} {k} of {len(times)}: {time.perf_counter() - began:.1f} s", flush=True)
    if "phone" in chosen and len(list((args.out / "phone").glob("*.png"))) == len(SETS["phone"][2]):
        encode(args.out)


if __name__ == "__main__":
    main()
