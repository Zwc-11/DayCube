"""Which depth weights the live world loads: the Apache-2.0 ones unless the others are asked for."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import world_engine  # noqa: E402


class Asked(Exception):
    pass


def asked_for(monkeypatch: pytest.MonkeyPatch, **options: str) -> str:
    from transformers import AutoImageProcessor

    def ask(name: str) -> None:
        raise Asked(name)

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", ask)
    with pytest.raises(Asked) as asked:
        world_engine.load_fast_depth_model("cpu", **options)
    return str(asked.value)


def test_the_small_model_is_the_default_and_the_large_one_must_be_asked_for(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert asked_for(monkeypatch).endswith("-Small-hf")
    assert "evaluation only" not in capsys.readouterr().out
    assert asked_for(monkeypatch, depth_model="large").endswith("-Large-hf")
    assert "evaluation only" in capsys.readouterr().out


def test_the_adapter_of_the_large_model_is_refused_for_the_small_one() -> None:
    with pytest.raises(ValueError, match="large"):
        world_engine.load_fast_depth_model("cpu", adapter_path=Path("adapter.pt"))
