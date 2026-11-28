"""Pictures of the eyes kept with clicks, and the small network that reads them.

The landmark numbers limit the ridge: the eye's turn is read from where four landmarks and the
iris sit, and at a webcam's 640x480 an eye is about 22 px wide. On MPIIFaceGaze (15 people, their
own laptops over days; ``docs/gaze-training.md``) a small network that sees a 60x36 grey picture
of each eye beside the same numbers, trained on noisy click labels alone, was 25.1 mm off against
the ridge's 35.6 mm at 1,000 labels (29% under), 29.8 against 39.1 at 300 and 38.9 against 44.3 at
100. So the network is a candidate beside the ridge, trained once a few hundred clicks have
pictures, and used only while it beats the ridge on clicks it never saw (``gaze.learn``).

What is kept: with each click, the steady look's mean picture of each eye, levelled and scaled by
the eye's own width, the left eye mirrored (``crop``): 2 x 36 x 60 bytes. They go to
``vault/calibration/eyes.u8`` (``EyeFile``), at most ``KEEP`` of them (13 MB), and nowhere else:
not to the receiver, not into the vault's days. Nothing else of the camera's image is kept.

The network (``eval/gaze_train_bench.py``'s ``make_net``, trained by ``gaze.netfit`` in an
environment with PyTorch) runs here in numpy: four 3x3 convolutions with their batch norms folded
in, three 2x2 max pools, an adaptive average pool to 2x3, then two linear layers on that and the
eye's numbers. About 6.5 million multiply-adds an eye, under a millisecond a frame.
"""

from __future__ import annotations

import contextlib
import math
import struct
from pathlib import Path

import numpy as np

W, H = 60, 36  # the crop: as the benchmark's, from a 640x480 frame
SPAN = 1.8  # crop width in eye widths
SIZE = 2 * H * W  # bytes of one click's pair
RECORD = 8 + SIZE  # the click's time (float64), then the pair
KEEP = 3000  # pictures kept: as many as the clicks (gaze.learn.MAX_CLICKS)
MIRRORED = (0, 4, 8, 9)  # of an eye's 10 inputs, those whose sign flips for the mirrored left eye


def crop(gray: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """(2, H, W) uint8: the person's right eye, then the left mirrored, each turned level and as wide
    as ``SPAN`` eye widths, from a grey image and its landmarks (pixels). None when an eye's corners
    are missing."""
    import cv2

    from .face import LEFT_EYE, RIGHT_EYE

    out = np.empty((2, H, W), np.uint8)
    for e, (eye, sign) in enumerate(((RIGHT_EYE, 1.0), (LEFT_EYE, -1.0))):
        a, b = np.asarray(points[eye[0], :2], dtype=float), np.asarray(points[eye[1], :2], dtype=float)
        v = (b - a) * sign  # along the image's x
        w = float(np.hypot(*v))
        if not math.isfinite(w) or w < 2:
            return None
        c, s = v / w
        k = SPAN * w / W
        m = (a + b) / 2
        # output pixel (u, v) -> source: m + k * R * (u - u0, v - v0), the picture's middle on the eye's
        u0, v0 = (W - 1) / 2, (H - 1) / 2
        M = np.array([[k * c, -k * s, m[0] - k * (c * u0 - s * v0)],
                      [k * s, k * c, m[1] - k * (s * u0 + c * v0)]])  # fmt: skip
        flags = (cv2.INTER_AREA if k > 1.5 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        out[e] = cv2.warpAffine(gray, M, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    out[1] = out[1, :, ::-1]  # one network reads both eyes: the left as a right
    return out


def mean_crop(crops: list[np.ndarray]) -> np.ndarray:
    return np.rint(np.mean(np.stack(crops).astype(np.float32), axis=0)).astype(np.uint8)


class EyeFile:
    """The pictures, a record per click: its time (little-endian float64), then its pair. Appended
    as clicks come; a torn last record is ignored; rewritten to the newest ``keep`` once it holds
    twice that."""

    def __init__(self, path: Path, keep: int = KEEP) -> None:
        self.path, self.keep = path, keep

    def append(self, t: float, pair: np.ndarray) -> None:
        with contextlib.suppress(OSError), self.path.open("ab") as out:
            out.write(struct.pack("<d", t) + np.ascontiguousarray(pair, dtype=np.uint8).tobytes())

    def load(self, since: float | None = None) -> dict[float, np.ndarray]:
        """Pictures by click time (rounded to the millisecond, as clicks.jsonl stores it)."""
        try:
            data = self.path.read_bytes()
        except OSError:
            return {}
        n = len(data) // RECORD
        rows = np.frombuffer(data, np.uint8, count=n * RECORD).reshape(n, RECORD)
        times = rows[:, :8].copy().view("<f8")[:, 0]
        keep = np.flatnonzero(np.isfinite(times) & (times >= (since if since is not None else -np.inf)))
        keep = keep[-self.keep :]
        out = {round(float(times[i]), 3): rows[i, 8:].reshape(2, H, W).copy() for i in keep}
        if n > 2 * self.keep:
            with contextlib.suppress(OSError):
                temporary = self.path.with_suffix(".tmp")
                temporary.write_bytes(b"".join(rows[i].tobytes() for i in keep))
                temporary.replace(self.path)
        return out


def prepare(pairs: np.ndarray) -> np.ndarray:
    """(n, 2, H, W) float32 from uint8 pairs: each picture with zero mean and unit spread."""
    c = np.asarray(pairs, dtype=np.float32)
    return (c - c.mean((2, 3), keepdims=True)) / (c.std((2, 3), keepdims=True) + 1e-3)


def inputs(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    """(n, 2, 11): each eye's measurements (n, 2, 4) and the head's place and turn (``pose_terms``,
    n x 6), the left eye's mirrored, and which eye it is."""
    X = np.concatenate([np.asarray(F, dtype=float), np.repeat(np.asarray(P, dtype=float)[:, None, :], 2, 1)], -1)
    X[:, 1, list(MIRRORED)] *= -1
    flag = np.broadcast_to(np.array([0.0, 1.0])[None, :, None], (len(X), 2, 1))
    return np.concatenate([X, flag], -1)


def mirror_directions(xy: np.ndarray) -> np.ndarray:
    """(n, 2, 2) directions with the left eye's x flipped: to and from the network's frame."""
    out = np.array(xy, dtype=float, copy=True)
    out[:, 1, 0] *= -1
    return out


def _conv3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 convolution, padding 1: (n, c, h, w) -> (n, o, h, w)."""
    n, c, h, wd = x.shape
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))  # (n, c, h, w, 3, 3)
    columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * wd, c * 9)
    out = columns @ w.reshape(len(w), c * 9).T + b
    return out.reshape(n, h, wd, len(w)).transpose(0, 3, 1, 2)


def _pool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, : 2 * h2, : 2 * w2].reshape(n, c, h2, 2, w2, 2).max((3, 5))


def _adaptive(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """PyTorch's AdaptiveAvgPool2d: bin i spans floor(i L / O) to ceil((i + 1) L / O)."""
    n, c, h, w = x.shape
    out = np.empty((n, c, *size), x.dtype)
    for i in range(size[0]):
        r0, r1 = (i * h) // size[0], -((-(i + 1) * h) // size[0])
        for j in range(size[1]):
            c0, c1 = (j * w) // size[1], -((-(j + 1) * w) // size[1])
            out[:, :, i, j] = x[:, :, r0:r1, c0:c1].mean((2, 3))
    return out


class EyeNet:
    """The trained network, in numpy: ``directions`` gives each eye's direction in the head (as the
    ridge's ``xy``) from its picture and numbers."""

    LAYERS = 4

    def __init__(self, weights: dict[str, np.ndarray], meta: dict) -> None:
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.mean = np.asarray(meta["mean"], dtype=np.float32)
        self.sd = np.asarray(meta["sd"], dtype=np.float32)
        ref = meta["pose_ref"]
        self.pose_ref = (np.asarray(ref["R"], dtype=float), np.asarray(ref["p"], dtype=float))
        self.meta = meta

    @classmethod
    def load(cls, path: Path) -> EyeNet:
        import json

        with np.load(path, allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files if k != "meta"}
            meta = json.loads(str(data["meta"]))
        return cls(weights, meta)

    def forward(self, img: np.ndarray, extra: np.ndarray) -> np.ndarray:
        """(m, 2) from pictures (m, 1, H, W) and inputs (m, 11), both already in the network's frame."""
        x = np.asarray(img, dtype=np.float32)
        for k in range(self.LAYERS):
            x = np.maximum(_conv3(x, self.w[f"conv{k}.w"], self.w[f"conv{k}.b"]), 0.0)
            if k < self.LAYERS - 1:
                x = _pool2(x)
        x = _adaptive(x, (2, 3)).reshape(len(x), -1)
        z = np.concatenate([x, (np.asarray(extra, dtype=np.float32)[:, :-1] - self.mean) / self.sd,
                            np.asarray(extra, dtype=np.float32)[:, -1:]], 1)  # fmt: skip
        z = np.maximum(z @ self.w["fc1.w"].T + self.w["fc1.b"], 0.0)
        return z @ self.w["fc2.w"].T + self.w["fc2.b"]

    def directions(self, pairs: np.ndarray, F: np.ndarray, R: np.ndarray, eyes: np.ndarray) -> np.ndarray:
        """(n, 2, 2): each eye's direction in the head from uint8 picture pairs (n, 2, H, W), eye
        measurements (n, 2, 4), head rotations (n, 3, 3) and eyeball centres (n, 2, 3)."""
        from .head import pose_terms

        n = len(pairs)
        img = prepare(pairs).reshape(n * 2, 1, H, W)
        extra = inputs(F, pose_terms(R, eyes, self.pose_ref)).reshape(n * 2, -1)
        return mirror_directions(self.forward(img, extra).reshape(n, 2, 2))
