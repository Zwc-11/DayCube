"""Compare raw and reference-scaled live-preview depth on later, untouched frames from two recordings."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from ingest.moments.media import probe
from ingest.recon.single import DEPTH_MODELS, depth_model, depth_of_points
from ingest.splat import dataset
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
Frame = tuple[int, np.ndarray, np.ndarray, np.ndarray]


def resize_truth(depth: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(depth).resize(size, Image.Resampling.NEAREST))


def trail_frames(capture: Path) -> Iterator[Frame]:
    video = capture / "rgb.mp4"
    stream = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    w, h = stream["width"], stream["height"]
    odom = dataset.read_odometry(capture, w, h)
    indices = np.linspace(30, len(odom.t) - 2, 48, dtype=int)
    size = (384, round(384 * h / w))
    rgbs, found = dataset.frames_at(video, indices, size)
    if not found.all():
        raise ValueError("RGB missing for a selected source frame")
    for idx, rgb in zip(indices, rgbs, strict=True):
        name = f"{odom.frame[idx]:06d}.png"
        with Image.open(capture / "depth" / name) as im, Image.open(capture / "confidence" / name) as conf:
            z = np.array(im, dtype=np.float32) * 0.001
            z[(np.asarray(conf) != 2) | (z < 0.2) | (z > 5.5)] = 0
        k = odom.K[idx].copy()
        k[:2] *= size[0] / w
        k[2:] = (k[2:] + 0.5) * size[0] / w - 0.5
        yield int(odom.frame[idx]), rgb, resize_truth(z, size), k


def town_frames(archive: Path) -> Iterator[Frame]:
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "walk.mp4"
        video.write_bytes(z.read("truth/walk.mp4"))
        source = json.loads(z.read("truth/poses.json"))["phone"]
        indices = np.linspace(0, len(source["frames"]) - 1, 48, dtype=int)
        size = (384, 216)
        rgbs, found = dataset.frames_at(video, indices, size)
        if not found.all():
            raise ValueError("Missing simulated RGB")
        f = size[0] / (2 * np.tan(source["hfov"] / 2))
        k = np.array([f, f, (size[0] - 1) / 2, (size[1] - 1) / 2])
        for i, rgb in zip(indices, rgbs, strict=True):
            with Image.open(io.BytesIO(z.read(f"truth/depth/phone/{i:04d}.png"))) as im:
                truth = np.array(im, dtype=np.float32) * 0.002
            truth[(truth < 0.2) | (truth > 50)] = 0
            yield int(i), rgb, resize_truth(truth, size), k


def reference_candidates(pred: np.ndarray, truth: np.ndarray, k: np.ndarray) -> list[dict]:
    """Fixed grid in a fixed order. Select flat reference targets using measured depth, never prediction error."""
    h, w = truth.shape
    candidates = []
    for v in [0.5, 0.65, 0.8, 0.35, 0.2, 0.9, 0.1]:
        for u in [0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9]:
            x, y = int(w * u), int(h * v)
            patch = truth[y - 2 : y + 3, x - 2 : x + 3]
            if patch.min() <= 0 or np.ptp(patch) > 0.10 * np.median(patch):
                continue
            ray = np.sqrt(1 + ((x - k[2]) / k[0]) ** 2 + ((y - k[3]) / k[1]) ** 2)
            candidates.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "range": float(truth[y, x] * ray),
                    "patch": pred[y - 2 : y + 3, x - 2 : x + 3].flatten().tolist(),
                }
            )
    return candidates


def fit(candidates: list, hfov: float) -> dict:
    # Use the exact browser sampling, reliability rules and scale fit. One accepted point per early frame.
    script = """
import { referenceAt, fitScale, maxReferences } from './apps/live-preview/calibration.js';
import { readFileSync } from 'node:fs';
const { frames,hfov } = JSON.parse(readFileSync(0,'utf8')), refs=[], selected=[];
for (const [id, choices] of frames) {
  for (const p of choices) {
    const depths = new Uint16Array(p.w*p.h);
    for(let j=0;j<5;j++) depths.set(p.patch.slice(j*5,j*5+5),(p.y-2+j)*p.w+p.x-2);
    try {
      refs.push(referenceAt(depths,p.w,p.h,p.x,p.y,p.range));
      selected.push({frame:id,x:p.x,y:p.y,range_m:p.range}); break;
    } catch { /* Unknown or depth edge, try the next predeclared location. */ }
  }
  if(refs.length===maxReferences) break;
}
if(!refs.length) throw Error('No usable calibration references');
console.log(JSON.stringify({scale:fitScale(refs,hfov),first_scale:fitScale(refs.slice(0,1),hfov),selected}));
"""
    return json.loads(
        subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=ROOT,
            input=json.dumps({"frames": candidates, "hfov": hfov}),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    )


def score(frames: Iterator[Frame], model: Callable, held_depths: dict | None = None) -> dict:
    early, ratios, evaluated, excluded = [], [], [], []
    coverage = []
    fovs = []
    fingerprint = hashlib.sha256()
    inputs = hashlib.sha256()
    for index, (frame, rgb, truth, k) in enumerate(frames):
        # Match the preview's 384-pixel JPEG input, including its depth wire precision.
        compressed = io.BytesIO()
        for values in (np.array([frame], dtype="<i8"), rgb, truth, k):
            inputs.update(values.tobytes())
        Image.fromarray(rgb).save(compressed, format="JPEG", quality=90)
        compressed.seek(0)
        with Image.open(compressed) as im:
            raw = model(np.array(im.convert("RGB")), k)
        pred = np.rint(np.where(np.isfinite(raw) & (raw >= 0.1) & (raw <= 80), raw, 0) * 100).astype("<u2")
        fingerprint.update(pred.tobytes())
        if index < 12:
            early.append((frame, reference_candidates(pred, truth, k)))
            fovs.append(float(np.degrees(2 * np.arctan(rgb.shape[1] / (2 * k[0])))))
            continue
        valid = (truth > 0) & (pred > 0)
        if valid.sum() < 128:
            excluded.append(frame)
            continue
        coverage.append(float(valid.sum() / (truth > 0).sum()))
        ratios.append(pred[valid].astype(float) / 100 / truth[valid])
        evaluated.append(frame)
        if held_depths is not None:
            held_depths[frame] = (pred.astype(np.float32) / 100, truth, k)
    if not evaluated:
        raise ValueError("No held-out frames contained enough valid depth")
    calibration = fit(early, float(np.median(fovs)))

    def metrics(scale: float) -> dict:
        per_frame = [np.abs(r * scale - 1) for r in ratios]
        return {
            "median_frame_median_rel": float(np.median([np.median(e) for e in per_frame])),
            "mean_frame_mean_rel": float(np.mean([np.mean(e) for e in per_frame])),
            "median_frame_p90_rel": float(np.median([np.quantile(e, 0.9) for e in per_frame])),
        }

    return {
        "calibration": calibration,
        "hfov_deg": float(np.median(fovs)),
        "eligible_calibration_frames": [e[0] for e in early],
        "held_out_frames": evaluated,
        "too_few_truth_pixels": excluded,
        "evaluated_pixels": sum(map(len, ratios)),
        "mean_valid_prediction_coverage": float(np.mean(coverage)),
        "wire_depth_sha256": fingerprint.hexdigest(),
        "sampled_rgb_truth_intrinsics_sha256": inputs.hexdigest(),
        "raw": metrics(1),
        "one_reference": metrics(calibration["first_scale"]),
        "calibrated": metrics(calibration["scale"]),
    }


def camera_pose(frame: dict) -> np.ndarray:
    """Blender camera to world, right/up/backward columns as used by dataset.back_project."""
    forward, up = np.asarray(frame["forward"]), np.asarray(frame["up"])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((np.cross(forward, up), up, -forward))
    pose[:3, 3] = frame["position"]
    return pose


def project_depth(world: np.ndarray, dest: np.ndarray, intrinsics: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    camera = ((world - dest[:3, 3]) @ dest[:3, :3]) * [1, -1, -1]
    return depth_of_points(camera, intrinsics, size)


def draw_comparison(archive: Path, rows: dict, path: Path) -> None:
    """Show the independent target render beside its depth agreement masks at the fixed 12-second mark."""
    frame_id = 22
    canvas = Image.new("RGB", (1104, 458), "#faf9f5")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=24)
    body = ImageFont.load_default(size=17)
    draw.text((18, 12), "Which surfaces land at the correct depth?", font=title, fill="#15232a")
    draw.text(
        (18, 48),
        "Green = within 10% of target depth     Red = larger error     Dark = no projected sample     Gray = outside truth range",
        font=body,
        fill="#253546",
    )
    for col, label in enumerate(("Target camera", "Raw RGB depth", "Calibrated", "Calibrated + 3 s")):
        draw.text((18 + col * 270, 84), label, font=body, fill="#15232a")
    for row, (name, (truth, valid, rendered)) in enumerate(rows.items()):
        y = 115 + row * 170
        with (
            zipfile.ZipFile(archive.parent / f"sim-truth-{name}-2.zip") as z,
            Image.open(io.BytesIO(z.read(f"{name}/{frame_id:04d}.png"))) as im,
        ):
            canvas.paste(im.convert("RGB").resize((260, 150), Image.Resampling.LANCZOS), (18, y))
        draw.text((23, y + 5), name.capitalize(), font=body, fill="white", stroke_width=2, stroke_fill="#203040")
        for col, method in enumerate(("raw", "calibrated", "calibrated_3s"), 1):
            estimate = rendered[method]
            pixels = np.full((*truth.shape, 3), (86, 92, 96), np.uint8)
            pixels[valid] = (21, 32, 43)
            seen = valid & np.isfinite(estimate)
            pixels[seen] = (223, 117, 90)
            pixels[seen & (np.abs(estimate - truth) <= 0.1 * truth)] = (76, 189, 160)
            canvas.paste(Image.fromarray(pixels).resize((260, 150), Image.Resampling.NEAREST), (18 + col * 270, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def novel_views(archive: Path, held_depths: dict, scale: float, figure: Path | None = None) -> dict:
    """Evaluate a single frame and a three-second causal history from independent, known camera poses."""
    results = {}
    comparison = {}
    with zipfile.ZipFile(archive) as z:
        poses = json.loads(z.read("truth/poses.json"))
        sources = poses["phone"]["frames"]
        history = {}
        for i, (pred, _, source_K) in held_depths.items():
            history[i] = dataset.back_project(pred * scale, source_K, camera_pose(sources[i]), pred > 0, 1)
        for name in ("behind", "above"):
            target = poses[name]
            width, height = (n // 4 for n in target["size"])
            focal = width / (2 * np.tan(target["hfov"] / 2))
            K = np.array([focal, focal, (width - 1) / 2, (height - 1) / 2])
            rows = []
            for j, frame in enumerate(target["frames"]):
                eligible = [i for i in held_depths if sources[i]["t"] <= frame["t"]]
                if not eligible:
                    continue
                i = max(eligible)
                src, dest = camera_pose(sources[i]), camera_pose(frame)
                with Image.open(io.BytesIO(z.read(f"truth/depth/{name}/{j:04d}.png"))) as im:
                    truth = resize_truth(np.asarray(im, dtype=np.float32) * 0.002, (width, height))
                valid = (truth >= 0.2) & (truth <= 50)
                pred, source_truth, source_K = held_depths[i]
                row = {"target_frame": j, "source_frame": i}
                hypotheses = {
                    "raw": dataset.back_project(pred, source_K, src, pred > 0, 1),
                    "calibrated": history[i],
                    "true_source_depth": dataset.back_project(source_truth, source_K, src, source_truth > 0, 1),
                }
                rendered = {key: project_depth(world, dest, K, (width, height)) for key, world in hypotheses.items()}
                recent = [earlier for earlier in eligible if earlier != i and frame["t"] - sources[earlier]["t"] < 3]
                accumulated = rendered["calibrated"].copy()
                for earlier in recent:
                    np.fmin(accumulated, project_depth(history[earlier], dest, K, (width, height)), out=accumulated)
                rendered["calibrated_3s"] = accumulated
                row["history_frames"] = len(recent) + 1
                for method, image in rendered.items():
                    seen = valid & np.isfinite(image)
                    correct = seen & (np.abs(image - truth) <= 0.1 * truth)
                    row[method] = {
                        "coverage": float(seen.sum() / valid.sum()),
                        "within_10pct_of_all_valid": float(correct.sum() / valid.sum()),
                    }
                common = valid & np.isfinite(rendered["raw"]) & np.isfinite(rendered["calibrated"])
                row["common_pixels"] = int(common.sum())
                for method in ("raw", "calibrated"):
                    row[method]["common_median_rel"] = (
                        float(np.median(np.abs(rendered[method][common] / truth[common] - 1))) if common.any() else None
                    )
                rows.append(row)
                if figure and j == 22:
                    comparison[name] = truth, valid, rendered
            if not rows:
                raise ValueError(f"No held-out views for {name}")
            summary = {}
            for method in ("raw", "calibrated", "true_source_depth", "calibrated_3s"):
                summary[method] = {
                    key: float(np.median([r[method][key] for r in rows if r[method][key] is not None]))
                    for key in rows[0][method]
                }
            results[name] = {"size": [width, height], "frames": len(rows), "median_per_view": summary, "views": rows}
    if figure:
        draw_comparison(archive, comparison, figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--sim-zip", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--figure", type=Path, help="PNG at t=12s; needs the two sim-truth-*-2.zip archives beside sim-zip"
    )
    args = parser.parse_args()
    model = depth_model("dav2-metric")
    held_depths = {}
    result = {
        "model": DEPTH_MODELS["dav2-metric"],
        "capture": args.capture.parent.name + "/" + args.capture.name,
        "simulation": args.sim_zip.name,
        "iphone": score(trail_frames(args.capture), model),
        "town": score(town_frames(args.sim_zip), model, held_depths),
    }
    result["town_novel_views"] = novel_views(
        args.sim_zip, held_depths, result["town"]["calibration"]["scale"], args.figure
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name in ("iphone", "town"):
        print(name, {key: result[name][key] for key in ("raw", "calibrated", "evaluated_pixels")})
