# Local experiment · What can a better training objective fix?

[Gemini starting brief](../GEMINI-WORLD-TRAINING.md) · [Training equations](world-training-math.md) · [Prior audit](world-model-audit.md)

**Measured on 15 December 2026, base revision `f35b08c`.** This page is both the experiment log and the complete CPU reference. It never updates a recording, a checkpoint or the viewer. All tests below concern covered pixels in the buffered Cycle D cache. The original scan in the screenshot used a separate static splat.

## 1. A small model learned to switch sources, with mixed results

I ran this on a Ryzen 7 9800X3D with two PyTorch CPU threads, using the recon environment's PyTorch 2.9.1+cu128. The script never places a tensor on the GPU. It uses cached projections whose earlier creation required separate compute. I sampled up to 2,048 covered pixels per training frame, then required at least two valid candidates and excluded pixels where any valid candidate carried a motion score of 0.2 or higher.

| Training visit | Cached frames | Eligible sampled pixels |
| --- | ---: | ---: |
| truck_walk | 84 | 49,237 |
| oct24_trail | 132 | 257,902 |
| front_street | 160 | 291,985 |
| Total | 376 | 599,124 |

A set of three 12-coefficient linear models learned differences in RGB error between candidate sources. Each fit omitted one visit. A source switch required all three predictions to favor it by more than 1 RGB level. The [derivation](world-training-math.md#the-cpu-control) explains how this fits from one small matrix per visit. The medoid control picks the valid source with the lowest average RGB distance to the others. All policies freeze the same flagged moving pixels.

| Evaluation visit | Covered pixels | Baseline MAE | Medoid | Learned | Perfect per-pixel source choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| nov27_concourse, 42 queries | 1,952,634 | 24.5725 | 24.8769 | 24.4930 | 22.1358 |
| vlog_mixed, 87 queries | 3,133,183 | 23.5910 | 25.4058 | 24.3914 | 17.6341 |

Lower is better. The model helped on 59,132 concourse pixels and hurt 45,428 of the 104,686 switched pixels. On the vlog it helped 213,863 and hurt 239,037 of 453,527 switches. The balance had equal absolute error. **Keep this as a negative control.** The measured changes were a 0.32% improvement and a 3.39% regression. Requiring agreement among fits does not remove shared bias.

The first run spent 28.03 s fitting and 43.96 s through the two source-choice evaluations. A repeat after reading the files took 4.14 s and 14.10 s respectively. Both returned the same scores. The timings include file hashing and loading, exclude interpreter startup, cache preparation and the tile diagnostic, and have no controlled warmup. These two observations illustrate sensitivity to the local machine state. They are unsuitable as latency targets.

## 2. What if the model could correct small registration errors?

Here the scoring program **sees the withheld answer**. It computes the best action for every tile after the fact. That is an oracle bound. No network has yet achieved the results below from its inputs.

Divide the cached projection into aligned square tiles. Permit one choice for each complete tile, with the original color as fallback at invalid, moving or out-of-bounds pixels. Each action chooses one of up to eight source maps or the existing composite and one of 13 integer shifts. Shift zero and the composite together exactly reproduce the baseline. Unknown target pixels stay unknown. Both the destination and the sampled location must pass the cached motion and coverage guards for an edit. All scores use the original covered denominator.

| Visit | Tile width | Source choice only | Shift composite only | Joint source and shift |
| --- | ---: | ---: | ---: | ---: |
| Concourse | 4 | 22.5301 | 22.6572 | **21.0621** |
| Concourse | 8 | 22.7362 | 23.0561 | **21.5391** |
| Concourse | 16 | 22.9507 | 23.3749 | **21.9575** |
| Vlog | 4 | 19.0506 | 19.9429 | **16.6615** |
| Vlog | 8 | 19.8551 | 20.6725 | **17.7507** |
| Vlog | 16 | 20.6212 | 21.2159 | **18.7189** |

On the concourse the best unshifted per-pixel source decision can reduce baseline error by 9.92% under this guard. The joint 8 × 8 action has 12.34% headroom there and 24.76% on the vlog. This is why the next test couples source and alignment. The apparent advantage can include exposure differences, blur or chance color matches. It cannot establish that geometry improved. Small tiles have more freedom to exploit those effects.

## 3. Can we compress the decision?

For each 8 × 8 tile, keep the **exact** costs of changing only the source or only the shift. Compute the interaction left after subtracting both main effects. Compress just that interaction with a truncated singular value decomposition (SVD). Pick the action with the smallest estimated cost, then score it using the original cost table. The columns report actual selected-action error, averaged over covered pixels.

| Visit | Independent effects | Rank 1 | Rank 2 | Rank 4 | Full oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concourse | 22.2819 | 21.7460 | 21.5783 | 21.5403 | 21.5391 |
| Vlog | 19.8887 | 18.3597 | 17.9068 | 17.7630 | 17.7507 |

Rank 2 captured 94.72% and 92.70% of the **incremental** improvement from independent effects to the full oracle, calculated as (independent − rank 2) / (independent − full). This measures compressibility with access to the target. The student still has to infer the main effects and the interaction without that access. Low rank is a hypothesis about useful structure. It does not guarantee fast inference or generalization.

**Limits.** The two evaluation recordings were already inspected in earlier work. Use them as development diagnostics. The evaluation is at cached resolution with known or estimated query poses and up to 500 ms of lookahead. It does not score uncovered areas, true future motion, temporal stability, full-resolution playback or a real rear camera. The cache lacks per-candidate source identity for production provenance. Freeze new visits before tuning a release candidate.

## Reproduce locally

From the repository root, use PowerShell to extract the single Python block below into an ignored scratch file and run it. This requires the prepared `.cache/selector-pilot/v1` cache and the existing recon Python. The command will stop on missing inputs. The [preparation code](../eval/pilot_source_selector.py) describes the originals needed to rebuild them. Keep those inputs on your machine.

```powershell
$doc = Get-Content -Raw -LiteralPath docs/world-training-cpu-lab.md
$match = [regex]::Match($doc, '(?ms)^~~~python\r?\n(.*?)^~~~\s*$')
if (-not $match.Success) { throw "CPU reference block missing" }
$folder = New-Item -ItemType Directory -Force -Path exports/world-plan
$scriptPath = Join-Path $folder.FullName "gemini_local_pilot.py"
Set-Content -LiteralPath $scriptPath -Value $match.Groups[1].Value -NoNewline -Encoding utf8
& .\services\recon\.venv\Scripts\python.exe $scriptPath
if ($LASTEXITCODE -ne 0) { throw "Pilot failed. Check input files and assertions." }
```

The code prints each cache SHA-256. The five files used here had these hashes.

```text
truck_walk       7de26d095e79bf521d2ad4b810a8f75f56e9bbcba5eecb45cd75a16bf1a8065b
oct24_trail      a88164027daf37128dab155c821c228dc67bdf2e5ac80aa78153857f25b4ac9a
front_street     ae1bda3fa303d4aa25e013256a88ee8425a45228531236ec4f8b6d781dfc8b3b
nov27_concourse  abed07b61682730c89fc36c7b86db2a17d38ae81316f114e3a96e361195c428c
vlog_mixed       dda127cd587bf153f5c41fe87bb49b286db869d19caa6341bcaed359d6f442ef
```

### Executable reference

~~~python
"""Offline, buffered source selection on DAYCUBE's existing Cycle D tensor cache."""

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import torch as t

ROOT = Path(".cache/selector-pilot/v1")
TRAIN = ("truck_walk", "oct24_trail", "front_street")
TEST = ("nov27_concourse", "vlog_mixed")
N = 2048
RIDGE = 1e-4
MARGIN = 1.0
Record = dict[str, Any]


def batches(name: str, train: bool) -> Any:
    src = ROOT / f"{name}.pt"
    info = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    v = info["visits"][name]
    assert info["version"] == "cycle-d-v1" and not v["synthetic"]
    assert v["split"] == ("train" if train else "test_real")
    assert v["lookahead_policy"] == "strict_500ms"
    with src.open("rb") as stream:
        print(name, hashlib.file_digest(stream, "sha256").hexdigest())
    frames = t.load(src, map_location="cpu", weights_only=True, mmap=True)
    assert len(frames) == v["sanity"]["count"]
    gen = t.Generator().manual_seed(5070)
    for f in frames:
        assert f["visit"] == name and 0 < f["max_fut_dt"] <= 0.500001
        valid = f["cand_valid"][:, 0].bool()
        mask = f["fill_covered"][0].bool()
        assert t.equal(valid.any(0), mask)
        idx = t.nonzero(mask, as_tuple=False)
        if train:
            idx = idx[t.randperm(len(idx), generator=gen)[:N]]
        for part in idx.split(8192):
            if len(part):
                yield f, part[:, 0], part[:, 1]


def features(f: Record, y: t.Tensor, x: t.Tensor) -> tuple[t.Tensor, ...]:
    valid = f["cand_valid"][:, 0, y, x].bool().T
    rgb = f["cand_rgb"][:, :, y, x].permute(2, 0, 1).float()
    baseline = valid.int().argmax(1)
    row = t.arange(len(x))
    assert t.equal(rgb[row, baseline], f["fill_rgb"][:, y, x].T.float())
    count = valid.sum(1, keepdim=True)
    dist = (rgb[:, :, None] - rgb[:, None, :]).abs().mean(-1)
    d = (dist * valid[:, None, :]).sum(-1) / count
    medoid = d.masked_fill(~valid, t.inf).argmin(1)
    future = f["cand_is_future"].float()[None].expand_as(d)
    k = t.arange(valid.shape[1])[None]
    rank = t.where(future.bool(), k - int(f["n_past"]), k).float() / 4
    close = (dist < 12 / 255).float()
    votes = (close * valid[:, None, :]).sum(-1) / count
    phi = t.stack(
        [
            rank,
            rank**2,
            future,
            d,
            d**2,
            votes,
            rank * d,
            future * d,
            rank * votes,
            future * votes,
            d * votes,
            rank * future,
        ],
        -1,
    )
    moving = ((f["cand_dyn"][:, 0, y, x].T.float() >= 0.2) & valid).any(1)
    return rgb, valid, phi, baseline, medoid, moving


def errors(f: Record, y: t.Tensor, x: t.Tensor, rgb: t.Tensor) -> t.Tensor:
    return 255 * (rgb - f["target_rgb"][:, y, x].T.float()[:, None]).abs().mean(-1)


def stats(name: str) -> t.Tensor:
    gram = t.zeros(13, 13, dtype=t.double)
    seen = 0
    for f, y, x in batches(name, True):
        rgb, valid, phi, _, _, moving = features(f, y, x)
        n = valid.sum(1)
        use = (n >= 2) & ~moving
        if not use.any():
            continue
        z = t.cat([phi, errors(f, y, x, rgb)[..., None]], -1)[use].double()
        mask = valid[use, :, None]
        count = n[use, None, None]
        centered = (z - (z * mask).sum(1, keepdim=True) / count) * mask
        weighted = (centered * (2.0 / (count.double() - 1)).sqrt()).flatten(0, 1)
        gram += weighted.T @ weighted
        seen += len(count)
    assert seen > 0 and t.isfinite(gram).all()
    print("training pixels", seen)
    return gram / seen


def fit(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    g = (a + b) / 2
    return t.linalg.solve(g[:-1, :-1] + RIDGE * t.eye(12, dtype=t.double), g[:-1, -1])


def evaluate(name: str, w: t.Tensor) -> None:
    totals = t.zeros(4, dtype=t.double)
    changed = helped = hurt = pixels = 0
    for f, y, x in batches(name, False):
        rgb, valid, phi, base, medoid, moving = features(f, y, x)
        row = t.arange(len(x))
        s = phi.double() @ w
        benefit = (s[row, base][:, None] - s).amin(2).masked_fill(~valid, -t.inf)
        gain, proposal = benefit.max(1)
        chosen = t.where((gain > MARGIN) & ~moving, proposal, base)
        assert valid[row, chosen].all()
        assert t.equal(chosen[moving], base[moving])
        err = errors(f, y, x, rgb)
        original = err[row, base]
        selected = err[row, chosen]
        vote = t.where(moving, original, err[row, medoid])
        oracle = t.where(moving, original, err.masked_fill(~valid, t.inf).amin(1))
        assert (oracle <= selected).all()
        totals += t.stack([original, vote, selected, oracle], 1).sum(0, dtype=t.double)
        pixels += len(x)
        changed += int((base != chosen).sum())
        helped += int((selected < original).sum())
        hurt += int((selected > original).sum())
    assert pixels and t.isfinite(totals).all()
    print("pixels, changes, helped, hurt", pixels, changed, helped, hurt)
    print("base, vote, learned, oracle MAE", (totals / pixels).tolist())


def joint_bound(name: str) -> None:
    """Scoring with target access. No inference code may use these choices."""
    sizes = (4, 8, 16)
    moves = [
        (0, 0),
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (0, 2),
        (0, -2),
        (2, 0),
        (-2, 0),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ]
    sums = {s: t.zeros(3, dtype=t.double) for s in sizes}
    ablated = t.zeros(4, dtype=t.double)
    base = 0.0
    pixels = 0
    frames = t.load(ROOT / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)
    for f in frames:
        assert f["visit"] == name and 0 < f["max_fut_dt"] <= 0.500001
        target = f["target_rgb"].float()
        b = f["fill_rgb"].float()
        cover = f["fill_covered"][0].bool()
        valid = f["cand_valid"][:, 0].bool()
        dyn = ((f["cand_dyn"][:, 0] >= 0.2) & valid).any(0)
        safe = cover & ~dyn
        views = t.cat([b[None], f["cand_rgb"].float()])
        allowed = t.cat([cover[None], valid]) & safe
        h, w = cover.shape
        assert h % 16 == w % 16 == 0
        raw = (b - target).abs().mean(0) * 255 * cover
        pixels += int(cover.sum())
        base += float(raw.double().sum())
        costs: dict[int, list[t.Tensor]] = {s: [] for s in sizes}
        for dy, dx in moves:
            active = safe & t.roll(allowed, (dy, dx), (-2, -1))
            if dy > 0:
                active[:, :dy] = False
            elif dy < 0:
                active[:, dy:] = False
            if dx > 0:
                active[:, :, :dx] = False
            elif dx < 0:
                active[:, :, dx:] = False
            shifted = t.roll(views, (dy, dx), (-2, -1))
            err = t.where(active, (shifted - target).abs().mean(1) * 255, raw).double()
            if not (dy or dx):
                assert t.equal(err[0], raw.double())
            for s in sizes:
                costs[s].append(err.reshape(len(views), h // s, s, w // s, s).sum((2, 4)))
        for s in sizes:
            cube = t.stack(costs[s])
            source = cube[0].amin(0)
            shift = cube[:, 0].amin(0)
            joint = cube.amin((0, 1))
            assert (joint <= t.minimum(source, shift)).all()
            sums[s] += t.stack([source, shift, joint]).sum((1, 2))
            if s == 8:
                # Exact single-factor costs plus target-derived rank r interaction.
                c = cube.flatten(2).permute(2, 0, 1)
                additive = c[:, :1, :] + c[:, :, :1] - c[:, :1, :1]
                u, sigma, vh = t.linalg.svd(c - additive, full_matrices=False)
                for j, r in enumerate((0, 1, 2, 4)):
                    estimate = additive + (u[:, :, :r] * sigma[:, None, :r]) @ vh[:, :r, :]
                    pick = estimate.flatten(1).argmin(1)
                    actual = c.flatten(1)[t.arange(len(c)), pick]
                    assert (actual >= c.amin((1, 2))).all()
                    ablated[j] += actual.sum()
    assert (sums[4] <= sums[8] + 1e-5).all() and (sums[8] <= sums[16] + 1e-5).all()
    print("8px privileged ranks 0 1 2 4", (ablated / pixels).tolist())
    print(
        name,
        "tile oracle [source, shift, joint]",
        pixels,
        base / pixels,
        {s: (sums[s] / pixels).tolist() for s in sizes},
    )


@t.inference_mode()
def main() -> None:
    t.set_num_threads(2)
    start = time.perf_counter()
    grams = [stats(name) for name in TRAIN]
    weights = t.stack([fit(a, b) for a, b in itertools.combinations(grams, 2)], 1)
    print("fit incl. training reads (s)", time.perf_counter() - start)
    for name in TEST:
        evaluate(name, weights)
    print("fit and source test incl. reads (s)", time.perf_counter() - start)
    for name in TEST:
        joint_bound(name)


if __name__ == "__main__":
    main()
~~~
