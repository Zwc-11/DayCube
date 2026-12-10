"""Where the scan puts the simulated square's people and cars when the detector is not in question: placement and following under a
depth model's depth and the scan's cameras, with the true masks of the figures.

    python eval/videoscan/place_true.py TRACK SIM [--video FILE] [--out NAME] [--json FILE]

``TRACK`` is the track folder of a real scan (``daycube scan-video``, docs/live.md) of the walk ``town.py`` renders, ``SIM`` the render
(``phone/NNNN.png``, ``phone/NNNN.npy`` true depth, ``poses.json``, ``walkers.json``). The person model does not see ``town.py``'s box
figures (a real scan of that walk finds none), so ``objects.json`` of such a scan cannot score the placing. This script instead:

1. finds, for each track frame, the render frame the track's picture is: the track samples the video at its own rate, so a frame
   is one of the two render frames nearest its time (the picture of each is compared with the track's, and the closer wins;
   ``frames_of``). The render frame's own time and true camera (``poses.json``) are then the frame's truth;
2. casts the figures (``eval/videoscan/walkers.py``'s boxes, by ``tests/walker_town.py``'s ray caster) at that true camera, at the
   track picture's size, and keeps a figure's pixels where they are no farther than ``VISIBLE_M`` behind the render's true depth: what
   the square's own things (a truck, a tree) cover of it stays covered. One instance (class ``person`` or ``car``, score 1) for each
   figure that has pixels;
3. hands the instances to ``objects.build``, the placing and following the track job runs, with the track's stored depth (the depth
   model's) and cameras (the scan's), in a copy of the track, and writes the result beside the track's own as ``NAME`` (default
   ``objects_truemask.json``; the track's ``objects.json`` and ``frames.json`` are not touched);
4. scores it with ``objects.py``'s scorer, in which each frame's time is its render frame's time.

It measures the placing and the following (foot, height, heading, speed, ids) under a depth model's depth and the scan's cameras. It does
not measure detection (what the person model finds, how often, at what score), the quality of its masks (the masks here are exact,
the model's are not: its bottom edge's error enters a foot as ``objects.FOOT_SD_FRAC``), or what the model takes a box figure for.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services/ingest/tests"))
sys.path.insert(0, str(Path(__file__).parent))

import objects as scoring  # noqa: E402  (eval/videoscan/objects.py: the scorer)
import walker_town as wt  # noqa: E402
from ingest.videoscan import objects  # noqa: E402

VISIBLE_M = (
    0.15  # a figure's pixel is seen when the figure is at most this much behind what the render drew there: the box
)
# figures of the caster and of the render are the same boxes (``tests/test_eval_objects.py``) to a few cm; a lens and a sampling's worth
FRAME_FPS = 5.0  # the render's rate (``town.py``: the phone's pictures are 5 a second)


def true_camera(pose: dict[str, Any]) -> np.ndarray:
    """The render's camera ``pose`` (``poses.json``: position, forward, up; +z up) as camera to world with OpenCV axes."""
    f = np.array(pose["forward"], float)
    f /= np.linalg.norm(f)
    right = np.cross(f, np.array(pose["up"], float))
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, down, f], 1)
    c2w[:3, 3] = pose["position"]
    return c2w


def frames_of(track: Path, frames: dict[str, Any], sim: Path) -> list[int]:
    """For each frame of the track, the render frame whose picture it is: of those within one of the track's intervals of its
    time, the one whose picture is closest (mean absolute difference) to the track's. A track's picture is the frame on screen at
    its time (``keyframes.at_rate``), so at or just before it; a track made before that fix holds the one up to half an interval
    after it (from the 5 fps render at 2 a second: 0.1 or 0.2 s after), which the two frames nearest its time do not always hold."""
    out = []
    count = len(json.loads((sim / "poses.json").read_text())["phone"]["frames"])
    interval = 1.0 / float(frames["fps"])
    for f in frames["frames"]:
        mine = np.asarray(Image.open(track / f["image"]["file"]).convert("RGB"), np.float32)
        first = max(0, int(np.floor((f["t"] - interval) * FRAME_FPS)))
        near = list(range(first, min(count - 1, int(np.ceil((f["t"] + interval) * FRAME_FPS))) + 1))
        diffs = []
        for i in near:
            pic = Image.open(sim / "phone" / f"{i:04d}.png").convert("RGB").resize(mine.shape[1::-1])
            diffs.append(float(np.abs(np.asarray(pic, np.float32) - mine).mean()))
        out.append(near[int(np.argmin(diffs))])
    return out


class TrueMasks:
    """The person model's place, answering with each figure's true mask: the worker's own arrays (``items.poses.instance_arrays``),
    for the pictures in the order the build asks for them."""

    def __init__(self, sim: Path, chosen: list[int], size: tuple[int, int]) -> None:
        self.sim, self.chosen, self.size, self.at = sim, chosen, size, 0
        self.poses = json.loads((sim / "poses.json").read_text())["phone"]["frames"]

    def instances(self, k: int) -> tuple[list[str], list[float], np.ndarray]:
        h, w = self.size
        i = self.chosen[k]
        pose = self.poses[i]
        z, label, _ = wt.cast(true_camera(pose), w, h, float(pose["t"]))
        drawn = np.load(self.sim / "phone" / f"{i:04d}.npy")
        drawn = np.asarray(Image.fromarray(drawn).resize((w, h), Image.NEAREST)) if drawn.shape != (h, w) else drawn
        seen = (z > 0) & ((drawn <= 0) | (z <= drawn + VISIBLE_M))
        names, masks = [], []
        for lab in sorted(set(np.unique(label)) - {0}):
            m = (label == lab) & seen
            if m.any():
                names.append("person" if lab < wt.CAR_ID else "car")
                masks.append(m)
        return names, [1.0] * len(names), np.stack(masks) if masks else np.zeros((0, h, w), bool)

    def __call__(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        from ingest.items import poses

        listed = [self.instances(self.at + j) for j in range(len(pictures))]
        self.at += len(pictures)
        union = np.stack(
            [
                np.any([m for n, m in zip(c, ms, strict=True) if n == "person"], axis=0)
                if c
                else np.zeros(self.size, bool)
                for c, _, ms in listed
            ]
        )
        return {"masks": union.astype(np.uint8), **poses.instance_arrays(listed, self.size)}


def run(track: Path, sim: Path, video: Path | None = None, out: str = "objects_truemask.json") -> dict[str, Any]:
    """The objects of ``track`` placed from the true masks; written as ``out`` beside the track's files; the scorer's result."""
    frames = json.loads((track / "frames.json").read_text())
    moment = track.parent
    chosen = frames_of(track, frames, sim)
    video = video or moment / "original.mp4"
    h, w = frames["frames"][0]["image"]["h"], frames["frames"][0]["image"]["w"]
    scene = json.loads((moment / "scene.json").read_text()) if (moment / "scene.json").is_file() else {}
    reach = float(json.loads((moment / "capture" / "capture.json").read_text())["reach_m"])
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "track"
        shutil.copytree(track, copy)
        (copy / "objects.json").unlink(missing_ok=True)
        look = TrueMasks(sim, chosen, (h, w))
        objects.build(
            copy, video, look=look, reach_m=reach, recorded_ground=objects.recorded_ground(scene), say=lambda _: None
        )
        doc = json.loads((copy / "objects.json").read_text())
        (track / out).write_text(json.dumps(doc))
    poses = json.loads((sim / "poses.json").read_text())["phone"]["frames"]
    true_t = {round(f["t"], 6): float(poses[i]["t"]) for f, i in zip(frames["frames"], chosen, strict=True)}
    for o in doc["objects"]:
        for s in o["samples"]:
            s["t"] = round(true_t[round(s["t"], 6)], 6)
    shifted = {**frames, "frames": [{**f, "t": true_t[round(f["t"], 6)]} for f in frames["frames"]]}
    truth = scoring.Truth.file(sim / "walkers.json") if (sim / "walkers.json").is_file() else scoring.Truth.module()
    result = scoring.score(doc, shifted, truth)
    result["render_frames"] = chosen
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("track", type=Path)
    parser.add_argument("sim", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", default="objects_truemask.json")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = run(args.track, args.sim, args.video, args.out)
    print(scoring.report(result))
    print("people foot by source:", json.dumps(result["people"]["foot_cm"]))
    print("vehicles foot by source:", json.dumps(result["vehicles"]["foot_cm"]))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
