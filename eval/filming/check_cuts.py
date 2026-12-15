"""Replay the saved models and check if the first five shots' order matters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from train_cuts import HISTORY, SEEDS, Scorer, by_scene, encode, evaluate, read_data, sha256, torch


def main() -> None:
    path, run = map(Path, sys.argv[1:])
    splits, forms, _ = read_data(path)
    test = splits["test"]
    source = json.loads((run / "report.json").read_bytes())
    if any(sha256(Path(__file__).with_name(k)) != v for k, v in source["code_sha256"].items()):
        raise ValueError("Code version mismatch")
    torch.use_deterministic_algorithms(True)
    vocabulary = torch.tensor([encode(fmt) for fmt in forms], dtype=torch.float32, device="cuda")
    base = torch.as_tensor(test.rows, device="cuda", dtype=torch.long)
    # Keep the last context shot, each candidate and all earlier shots. Permute only their order.
    rng = np.random.default_rng(829)
    indices = np.broadcast_to(np.arange(HISTORY + 1), test.rows.shape).copy()
    indices[:, :, : HISTORY - 1] = rng.permuted(indices[:, :, : HISTORY - 1], axis=2)
    shuffled = torch.gather(base, 2, torch.as_tensor(indices, device="cuda", dtype=torch.long))
    mask = np.ones(len(test.rows), dtype=bool)
    result = {}
    with np.load(run / "test-scores.npz") as stored:
        for mode in ("lag", "independent", "crossed"):
            values = []
            for i, seed in enumerate(SEEDS):
                ckpt = run / f"{mode}-{seed}.pt"
                meta = next(m for m in source["fits"] if (m["mode"], m["seed"]) == (mode, seed))
                if sha256(ckpt) != meta["sha256"]:
                    raise ValueError("Unexpected checkpoint")
                model = Scorer(mode == "lag").to("cuda").eval()
                model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True)["state"])
                pred = evaluate(model, vocabulary, base)
                np.testing.assert_array_equal(pred, stored[mode][i])
                altered = evaluate(model, vocabulary, shuffled)
                values.append(float(by_scene(altered.sum(1), test.scene, mask).mean()))
            result[mode] = dict(
                original=source["test"]["all"]["scores"][mode]["macro"], shuffled=float(np.mean(values))
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
