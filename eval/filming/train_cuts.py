"""Research only. Fit a continuation scorer on the local AVE annotation file. No film pixels."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from decision_pairs import AVE_SHA256, FIELDS, HISTORY, WIDTHS, Split, by_scene, encode, read_data, sha256, slice_masks
from torch import Tensor, nn
from torch.nn import functional as F

SEEDS = (17, 41, 73)
MODES = ("lag", "independent", "crossed")
BATCH = 2048
EPOCHS = 12


class Scorer(nn.Module):
    """The same function scores each cell independently. No candidate position input."""

    def __init__(self, lag_only: bool) -> None:
        super().__init__()
        self.lag_only = lag_only
        lag_dim = HISTORY * (len(WIDTHS) + 1)
        size = sum(WIDTHS) * (HISTORY + 1) + lag_dim
        self.net = (
            nn.Linear(lag_dim, 1, bias=False)
            if lag_only
            else nn.Sequential(
                nn.Linear(size, 128), nn.SiLU(), nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 1, bias=False)
            )
        )

    def forward(self, histories: Tensor, candidates: Tensor) -> Tensor:
        # [batch, context, option, lag, feature]. Inputs are binary set membership.
        h = histories[:, :, None].expand(-1, -1, candidates.shape[1], -1, -1)
        c = candidates[:, None].expand(-1, histories.shape[1], -1, -1)
        same = (h == c[..., None, :]).split(WIDTHS, dim=-1)
        lag = torch.stack([x.all(dim=-1) for x in same], dim=-1)
        x = torch.cat((lag, lag.all(dim=-1, keepdim=True)), dim=-1).flatten(3).float()
        if not self.lag_only:
            x = torch.cat([x, h.flatten(3), c], dim=-1)
        return self.net(x).squeeze(-1)


def contrasts(scores: Tensor) -> Tensor:
    """Two signed advantages of the observed continuations over the swapped ones."""
    return scores.diagonal(dim1=-2, dim2=-1) - scores.flip(-1).diagonal(dim1=-2, dim2=-1)


def loss_per_pair(d: Tensor, independent: bool) -> Tensor:
    return F.softplus(-d).mean(dim=1) if independent else F.softplus(-d.sum(dim=1))


def compare(model: Scorer, vocabulary: Tensor, rows: Tensor) -> Tensor:
    x = vocabulary[rows]
    return contrasts(model(x[:, :, :HISTORY], x[:, :, HISTORY]))


@torch.inference_mode()
def evaluate(model: Scorer, vocabulary: Tensor, rows: Tensor) -> np.ndarray:
    return torch.cat([compare(model, vocabulary, batch) for batch in rows.split(BATCH)]).cpu().numpy()


def fit(
    mode: str,
    seed: int,
    vocabulary: Tensor,
    rows: dict[str, Tensor],
    splits: dict[str, Split],
) -> tuple[Scorer, dict]:
    torch.manual_seed(seed)
    model = Scorer(mode == "lag").to(vocabulary.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025 if mode == "lag" else 0.002, weight_decay=0.01)
    generator = torch.Generator(device=vocabulary.device).manual_seed(seed)
    # All examples are used. Give each scene the same total weight regardless of length.
    scene = splits["train"].scene
    weight = 1.0 / np.bincount(scene)[scene]
    weights = torch.as_tensor(weight / weight.mean(), device=vocabulary.device, dtype=torch.float32)
    dev = splits["dev"]
    mask = np.ones(len(dev.rows), dtype=bool)
    best, best_state, curve = -1.0, {}, []
    for _ in range(EPOCHS):
        permutation = torch.randperm(len(scene), generator=generator, device=vocabulary.device)
        for ix in permutation.split(BATCH):
            d = compare(model, vocabulary, rows["train"][ix])
            loss = (loss_per_pair(d, mode == "independent") * weights[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        margins = evaluate(model, vocabulary, rows["dev"]).sum(axis=1)
        val = float(by_scene(margins, dev.scene, mask).mean())
        curve.append(val)
        if val > best:
            best = val
            best_state = {k: value.detach().clone() for k, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), dict(
        dev_macro=curve, selected_epoch=curve.index(best) + 1, parameters=sum(p.numel() for p in model.parameters())
    )


def bootstrap_effect(diff: np.ndarray) -> dict:
    """Paired resampling by scene, conditional on the three trained seeds."""
    rng = np.random.default_rng(214)
    estimates = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(4000)])
    return dict(delta=float(diff.mean()), ci95=np.quantile(estimates, [0.025, 0.975]).tolist())


def summaries(test: Split, predictions: dict[str, list[np.ndarray]]) -> dict:
    results = {}
    for name, mask in slice_masks(test).items():
        summary, per_scene = {}, {}
        for method, runs in predictions.items():
            scores = np.stack([by_scene(run.sum(1), test.scene, mask) for run in runs])
            per_scene[method] = scores.mean(0)
            summary[method] = dict(macro=float(scores.mean()), by_run=scores.mean(1).tolist())
        results[name] = dict(
            pairs=int(mask.sum()),
            scenes=int(len(per_scene["lag"])),
            scores=summary,
            crossed_minus={
                key: bootstrap_effect(per_scene["crossed"] - per_scene[key]) for key in ("independent", "lag")
            },
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path, help="A new local output folder. No checkpoint is overwritten.")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Use the recon environment or opt into --device cpu.")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    data, forms, counts = read_data(args.source)
    args.out.mkdir(exist_ok=False, parents=True)
    files = [Path(__file__), Path(__file__).with_name("decision_pairs.py")]
    report = dict(
        dataset_sha256=AVE_SHA256,
        code_sha256={f.name: sha256(f) for f in files},
        source=counts,
        task="Match two recorded shot formats to their six-shot prefixes, within the same scene",
        evidence="AVE camera labels only. Swaps are constructed foils. No personal preferences or audience labels.",
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        epochs=EPOCHS,
        batch=BATCH,
        seeds=SEEDS,
        splits={k: dict(pairs=len(v.rows), scenes=len(v.sources)) for k, v in data.items()},
        fits=[],
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    vocabulary = torch.tensor([encode(form) for form in forms], device=device, dtype=torch.float32)
    rows = {name: torch.as_tensor(part.rows, device=device, dtype=torch.long) for name, part in data.items()}
    fits = {}
    for mode in MODES:
        fits[mode] = []
        for seed in SEEDS:
            model, stats = fit(mode, seed, vocabulary, rows, data)
            checkpoint = args.out / f"{mode}-{seed}.pt"
            torch.save(dict(state=model.state_dict(), fields=FIELDS, mode=mode, history=HISTORY), checkpoint)
            report["fits"].append(dict(mode=mode, seed=seed, sha256=sha256(checkpoint), **stats))
            fits[mode].append(model)
            print(mode, seed, "dev", round(max(stats["dev_macro"]), 5), "epoch", stats["selected_epoch"], flush=True)
    test = data["test"]
    predictions = {key: [evaluate(m, vocabulary, rows["test"]) for m in collection] for key, collection in fits.items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    report["fit_and_score_seconds"] = time.perf_counter() - start
    # A context-free or immediately previous shot scorer ties every assignment by construction.
    repeat = (test.rows[:, :, None, :-1] == test.rows[:, None, :, -1, None]).sum(-1)
    predictions["repeat_count"] = [contrasts(torch.from_numpy(repeat)).numpy()]
    report["test"] = summaries(test, predictions)
    np.savez_compressed(args.out / "test-scores.npz", **{key: np.stack(val) for key, val in predictions.items()})
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
