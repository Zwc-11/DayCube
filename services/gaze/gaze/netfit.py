"""Train the eye network on this person's clicks (``gaze.eyes``), in an environment with PyTorch.

The tracker's own environment has no PyTorch (EyeTrax pins numpy below 2; PyTorch with CUDA is
2.5 GB), so the learner writes the clicks it may train on to a file and runs this script with
another environment's interpreter (``DAYCUBE_TORCH_PYTHON``: the receiver sets it to the speech
worker's), on the processor at idle priority, so it never takes the GPU or time from anything else.
From ``services/gaze`` (so ``gaze`` is importable without installing the tracker's environment):

    <python with torch> -m gaze.netfit --data eyes-train.npz --out gaze-net.candidate.npz

The training is the benchmark's (``eval/gaze_train_bench.py``: ``make_net``, ``train_net``,
``steps_for``): AdamW, one-cycle learning rate, a Huber loss on the direction, shifts of up to 2 px
and changes of brightness and contrast, newer clicks weighted more. Its output is the weights with
the batch norms folded into the convolutions, which ``gaze.eyes.EyeNet`` reads with numpy. Whether
the network is used is decided by the learner, on the newest clicks, which are not in the file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .eyes import H, W, inputs, mirror_directions, prepare

HIDDEN = 96


def make_net(extra: int) -> Any:
    import torch
    import torch.nn as nn

    def block(i: int, o: int) -> list:
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class EyeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(*block(1, 16), nn.MaxPool2d(2), *block(16, 32), nn.MaxPool2d(2), *block(32, 64),
                                      nn.MaxPool2d(2), *block(64, 64), nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten())  # fmt: skip
            self.body = nn.Sequential(nn.Linear(384 + extra, HIDDEN), nn.ReLU(inplace=True))
            self.out = nn.Sequential(nn.Dropout(0.1), nn.Linear(HIDDEN, 2))

        def forward(self, img: Any, extra: Any) -> Any:
            return self.out(self.body(torch.cat([self.conv(img), extra], 1)))

    return EyeNet()


def steps_for(n_rows: int) -> int:
    return int(min(1000, max(300, 40 * n_rows / 128)))


def train(net: Any, img: np.ndarray, extra: np.ndarray, target: np.ndarray, weights: np.ndarray, *, steps: int,
          lr: float = 2e-3, batch: int = 128, seed: int = 0, wd: float = 1e-3) -> Any:  # fmt: skip
    import torch
    import torch.nn.functional as Fn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    img_t, extra_t, target_t = torch.from_numpy(img), torch.from_numpy(extra), torch.from_numpy(target)
    w_t = torch.from_numpy(weights.astype(np.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    n = len(img_t)
    net.train()
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, n, min(batch, n)))
        dx, dy = rng.integers(-2, 3, 2)  # a shift of up to 2 px, and a change of brightness and contrast
        x = torch.roll(img_t[idx], (int(dy), int(dx)), (2, 3))
        gain = torch.from_numpy(rng.uniform(0.8, 1.25, (len(idx), 1, 1, 1)).astype(np.float32))
        bias = torch.from_numpy(rng.normal(0, 0.15, (len(idx), 1, 1, 1)).astype(np.float32))
        pred = net(x * gain + bias, extra_t[idx])
        per = Fn.huber_loss(pred, target_t[idx], delta=0.06, reduction="none").sum(1)  # delta about 3.4 degrees
        opt.zero_grad()
        (per * w_t[idx]).mean().backward()
        opt.step()
        sched.step()
    return net.eval()


def folded(net: Any) -> dict[str, np.ndarray]:
    """The weights for ``gaze.eyes.EyeNet``: each convolution with its batch norm folded in."""
    convs = [m for m in net.conv if m.__class__.__name__ == "Conv2d"]
    norms = [m for m in net.conv if m.__class__.__name__ == "BatchNorm2d"]
    out = {}
    for k, (conv, norm) in enumerate(zip(convs, norms, strict=True)):
        scale = (norm.weight / (norm.running_var + norm.eps).sqrt()).detach().numpy()
        out[f"conv{k}.w"] = conv.weight.detach().numpy() * scale[:, None, None, None]
        out[f"conv{k}.b"] = norm.bias.detach().numpy() - norm.running_mean.detach().numpy() * scale
    out["fc1.w"], out["fc1.b"] = net.body[0].weight.detach().numpy(), net.body[0].bias.detach().numpy()
    out["fc2.w"], out["fc2.b"] = net.out[1].weight.detach().numpy(), net.out[1].bias.detach().numpy()
    return {k: v.astype(np.float32) for k, v in out.items()}


def rows(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Both eyes of each click as rows: pictures (2n, 1, H, W), inputs (2n, 11), targets (2n, 2) in
    the network's frame, weights (2n,)."""
    n = len(data["pairs"])
    img = prepare(data["pairs"]).reshape(n * 2, 1, H, W)
    extra = inputs(data["F"], data["P"]).reshape(n * 2, -1).astype(np.float32)
    target = mirror_directions(data["Y"]).reshape(n * 2, 2).astype(np.float32)
    return img, extra, target, np.repeat(np.asarray(data["w"], dtype=float), 2)


def trained(data: dict, *, steps: int | None = None, seed: int = 0) -> tuple[Any, dict]:
    """The network trained on one bundle (in evaluation mode), and its inputs' scaling."""
    import torch

    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    img, extra, target, weights = rows(data)
    mean, sd = extra[:, :-1].mean(0), extra[:, :-1].std(0) + 1e-6
    extra = extra.copy()
    extra[:, :-1] = (extra[:, :-1] - mean) / sd
    net = train(make_net(extra.shape[1]), img, extra, target, weights / weights.mean(),
                steps=steps or steps_for(len(img)), seed=seed)  # fmt: skip
    return net, {"mean": mean.tolist(), "sd": sd.tolist()}


def fit(data: dict, *, steps: int | None = None, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
    """The folded weights and the inputs' scaling for ``EyeNet``, trained on one bundle."""
    net, scaling = trained(data, steps=steps, seed=seed)
    return folded(net), scaling


def lower_priority() -> None:
    try:
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00000040)  # IDLE_PRIORITY_CLASS
        else:
            os.nice(19)
    except (OSError, AttributeError):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    lower_priority()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the processor: the GPU is the speech worker's
    started = time.time()
    with np.load(args.data, allow_pickle=False) as bundle:
        data = {k: bundle[k] for k in bundle.files}
    meta = json.loads(str(data.pop("meta")))
    weights, scaling = fit(data, steps=args.steps)
    meta |= scaling | {"trained_s": round(time.time() - started, 1), "rows": 2 * len(data["pairs"])}
    temporary = args.out.with_name(args.out.name + ".tmp")
    with temporary.open("wb") as out:
        np.savez(out, meta=np.array(json.dumps(meta)), **weights)
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
