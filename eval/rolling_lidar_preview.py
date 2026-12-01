"""Replay a short Stray Scanner segment as a rolling, gravity-aligned third-person view."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
from ingest.moments.media import executable, probe
from ingest.recon.single import Cloud, render
from ingest.splat import dataset
from PIL import Image, ImageDraw, ImageFont

FPS = 8
WINDOW_S = 3
SIZE = (832, 512)
VIEW_K = np.array([520.0, 520.0, SIZE[0] / 2 - 0.5, SIZE[1] / 2 - 0.5])


def measured_cloud(capture: Path, frame: int, rgb: np.ndarray, k: np.ndarray, pose: np.ndarray, scale: float) -> Cloud:
    """Use only depth pixels with medium or high source confidence, in the local LiDAR range."""
    name = f"{frame:06d}.png"
    with Image.open(capture / "depth" / name) as image:
        z = np.asarray(image).astype(np.float32) / 1000
    with Image.open(capture / "confidence" / name) as image:
        confidence = np.asarray(image)
    if z.shape != rgb.shape[:2] or confidence.shape != z.shape:
        raise ValueError(f"{name}: RGB, depth and confidence dimensions differ")
    good = (confidence >= 1) & (confidence <= 2) & (z >= 0.2) & (z <= 5.5)
    good[1::2, :] = False
    good[:, 1::2] = False
    xyz = dataset.back_project(z, k, pose, good, scale)
    return Cloud(xyz.astype(np.float32), rgb[good], (2 * z[good] / (scale * k[0])).astype(np.float32))


def chase_pose(phone: np.ndarray) -> np.ndarray:
    """Gravity-aligned offset camera, OpenCV axes for the existing splat renderer."""
    up = np.array([0.0, 1.0, 0.0])
    heading = -phone[:3, 2].copy()
    heading[1] = 0
    if np.linalg.norm(heading) < 1e-5:
        heading = np.cross(up, phone[:3, 0])
    heading /= np.linalg.norm(heading)
    right = np.cross(heading, up)
    eye = phone[:3, 3] - 3.7 * heading + 2.3 * up + 1.1 * right
    forward = phone[:3, 3] + 1.2 * heading - 0.6 * up - eye
    forward /= np.linalg.norm(forward)
    x = np.cross(forward, up)
    x /= np.linalg.norm(x)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x, np.cross(forward, x), forward))
    result[:3, 3] = eye
    return result


def caption_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def replay(capture: Path, start: float, seconds: float, output: Path) -> None:
    if not (start >= 0 and 1 <= seconds <= 30):
        raise ValueError("Choose a nonnegative start and 1–30 seconds of footage.")
    video = capture / "rgb.mp4"
    stream = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    width, height = stream["width"], stream["height"]
    odom = dataset.read_odometry(capture, width, height)
    times = start + np.arange(round(seconds * FPS)) / FPS
    if np.any(np.diff(odom.t) < 0) or times[-1] > odom.t[-1]:
        raise ValueError("The replay needs ordered poses covering the selected interval.")
    indices = np.searchsorted(odom.t, times, side="right") - 1
    selected = odom.frame[indices]
    if len(np.unique(selected)) != len(selected):
        raise ValueError("The segment has fewer than eight distinct source frames a second.")
    images, found = dataset.frames_at(video, selected)
    if not found.all():
        raise ValueError("RGB missing for a selected frame.")
    history: deque[tuple[float, Cloud, np.ndarray]] = deque(maxlen=WINDOW_S * FPS)
    title, small = caption_font(22), caption_font(16)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "preview.mp4"
        with subprocess.Popen(
            [
                executable("ffmpeg"),
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1088x576",
                "-r",
                str(FPS),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
            stdin=subprocess.PIPE,
        ) as encoder:
            assert encoder.stdin is not None
            for i, rgb in zip(indices, images, strict=True):
                pose, stamp = odom.c2w[i], odom.t[i]
                cloud = measured_cloud(capture, int(odom.frame[i]), rgb, odom.K[i], pose, dataset.DEPTH_W / width)
                history.append((stamp, cloud, pose[:3, 3]))
                while stamp - history[0][0] >= WINDOW_S:
                    history.popleft()
                merged = Cloud(
                    *(
                        np.concatenate([getattr(item[1], field) for item in history])
                        for field in ("xyz", "rgb", "size_m")
                    )
                )
                camera = chase_pose(pose)
                pixels, seen = render(merged, camera, VIEW_K, SIZE)
                pixels[~seen] = (14, 23, 22)
                surface = Image.fromarray(pixels)
                overlay = ImageDraw.Draw(surface)
                path = (np.array([item[2] for item in history]) - camera[:3, 3]) @ camera[:3, :3]
                visible = path[path[:, 2] > 0.1]
                points = visible[:, :2] / visible[:, 2, None] * VIEW_K[:2] + VIEW_K[2:]
                if len(points) > 1:
                    overlay.line([tuple(p) for p in points], fill="#bdf6ad", width=3)
                x, y = points[-1]
                overlay.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#bdf6ad")
                screen = Image.new("RGB", (1088, 576), "#19231e")
                screen.paste(surface, (256, 64))
                draw = ImageDraw.Draw(screen)
                draw.text((16, 18), "iPhone camera", font=title, fill="#e1ebe4")
                draw.text((276, 18), "Rolling LiDAR reconstruction", font=title, fill="#e1ebe4")
                inset = Image.fromarray(rgb)
                if abs(pose[1, 0]) > abs(pose[1, 1]):
                    inset = inset.transpose(Image.Transpose.ROTATE_90 if pose[1, 0] > 0 else Image.Transpose.ROTATE_270)
                inset.thumbnail((230, 300))
                screen.paste(inset, ((256 - inset.width) // 2, 80))
                for j, line in enumerate(
                    (
                        f"Scan time   {stamp:.2f} s",
                        f"Source frame   {odom.frame[i]}",
                        f"Depth frames   {len(history)}",
                        f"Visible-range samples   {len(merged.xyz):,}",
                        "Green marker · phone pose",
                        "Recorded scan replay",
                    )
                ):
                    draw.text((14, 355 + j * 27), line, fill="#c3d5c8", font=small)
                encoder.stdin.write(screen.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode the replay.")
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=1)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    replay(args.capture, args.start, args.seconds, args.output)
