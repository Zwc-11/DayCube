"""``paint.py``'s rCM path without a card or a download: the conversion of a checkpoint in rCM's layout, the converted
network against the rCM network's own output, and the sampler against rCM's loop.

The checks run in the painter's environment (``rcm_check.py``) and are skipped where it is not installed. The numbers
they are held to are ``rcm_reference.json``: a tiny network (2 heads of 12, 3 blocks) with weights drawn from a seed,
and the sampling loop with a stand-in velocity, from a transcription of the official code (NVlabs/rcm, the commit,
files and lines are in the file). The real checkpoint's names and shapes were checked once, outside these tests
(docs/imagined-server.md, "The painter")."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from ingest.config import PROJECT_ROOT, environment_python

PYTHON = environment_python("painter", windowless=False)
CHECK = Path(__file__).with_name("rcm_check.py")
REFERENCE = Path(__file__).with_name("rcm_reference.json")
pytestmark = pytest.mark.skipif(
    PYTHON is None, reason="needs the painter environment (uv sync --project services/painter)"
)

MATCH = 1e-4  # the converted network's output against the reference's: float32 on both sides
RUN_S = 600  # a check that takes longer than this is stuck (seconds on two cores)


def check(*args: object) -> dict[str, Any]:
    assert PYTHON is not None
    done = subprocess.run(
        [str(PYTHON), str(CHECK), *map(str, args)], capture_output=True, text=True, timeout=RUN_S, cwd=PROJECT_ROOT
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_checkpoint_in_rcms_layout_converts_into_every_base_name_and_no_other(tmp_path: Path) -> None:
    done = check("convert", REFERENCE, tmp_path)
    keys = len(json.loads(REFERENCE.read_text())["network"]["keys"])
    assert done["written"] == done["base"] == keys  # the training's tallies are left out
    assert done["missing_base"] == [] and done["unexpected"] == []
    assert done["source"]["sha256"] and done["source"]["revision"] and done["source"]["tensors"] == keys
    assert "blocks.1.norm2.weight" in done["refused"]  # a checkpoint short of a weight is refused, by name


def test_the_converted_network_gives_the_rcm_networks_output() -> None:
    done = check("network", REFERENCE)
    assert done["layout"]  # rcm_layout names and shapes the reference network's parameters
    for t, gap in done["gaps"].items():
        assert gap < MATCH, f"at {t}: {gap} (largest value {done['largest'][t]})"
    assert done["swapped_gap"] > 100 * MATCH  # the patch embedding's axes matter: the check can see a wrong order


def test_the_sampler_takes_rcms_times_and_updates_for_one_two_and_four_steps() -> None:
    done = check("sampler", REFERENCE)
    for steps in ("1", "2", "4"):
        assert done[steps]["times"] < 1e-15, steps
        assert done[steps]["timesteps"] == done[steps]["want_timesteps"], steps  # 1000 t, as bfloat16 rounds it
        assert done[steps]["states"] < 1e-12 and done[steps]["dtype"] == "torch.float64", steps
    assert done["4"]["want_timesteps"] == [988.0, 932.0, 852.0, 608.0]
    assert "1 to 4 steps" in done["too_many"]
