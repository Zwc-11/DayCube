"""Checks of ``paint.py``'s rCM path, run in the painter's own environment (torch, diffusers) by ``test_painter_rcm.py``,
which reads the one JSON object each prints. The numbers they are held to are ``rcm_reference.json``'s.

    python rcm_check.py convert REFERENCE FOLDER   a tiny checkpoint in rCM's layout, converted and loaded
    python rcm_check.py network REFERENCE          the converted network against the reference network's output
    python rcm_check.py sampler REFERENCE          the sampler's times and updates against the reference loop's
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import WanVACETransformer3DModel
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "painter"))
import paint  # noqa: E402

VACE_LAYERS = [0, 2]  # the tiny model's (``paint.tiny``): VACE blocks the base runs beside
VACE_CHANNELS = 96


def tiny_net(config: dict[str, Any]) -> Any:
    """The diffusers transformer of the reference's tiny config, with VACE blocks."""
    return WanVACETransformer3DModel(
        patch_size=tuple(config["patch_size"]), num_attention_heads=config["num_heads"],
        attention_head_dim=config["dim"] // config["num_heads"], in_channels=config["in_dim"],
        out_channels=config["out_dim"], text_dim=config["text_dim"], freq_dim=config["freq_dim"], ffn_dim=config["ffn_dim"],
        num_layers=config["num_layers"], cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=config["eps"],
        vace_layers=VACE_LAYERS, vace_in_channels=VACE_CHANNELS,
    ).eval()  # fmt: skip


def reference_state(network: dict[str, Any]) -> tuple[dict[str, Any], Any, Any]:
    """The reference's weights (``net.``-prefixed, as the checkpoint has them), input and text, drawn as it drew them:
    numpy's PCG64 from its seed, the weights in sorted name order and then the input and the text."""
    rng = np.random.default_rng(network["seed"])
    state = {
        paint.RCM_PREFIX + name: torch.from_numpy((rng.standard_normal(shape) * network["scale"]).astype(np.float32))
        for name, shape in sorted(network["keys"].items())
    }
    x = torch.from_numpy(rng.standard_normal(network["x_shape"]).astype(np.float32))
    text = torch.from_numpy(rng.standard_normal(network["context_shape"]).astype(np.float32))
    return state, x, text


def convert(reference: dict[str, Any], folder: Path) -> dict[str, Any]:
    network = reference["network"]
    net = tiny_net(network["config"])
    net.save_config(folder / "transformer")
    state, _, _ = reference_state(network)
    state |= {paint.RCM_PREFIX + name: torch.tensor(0) for name in paint.RCM_COUNTERS}
    torch.save(state, folder / "rcm.pt")
    written = paint.convert_rcm(folder / "rcm.pt", folder)
    loaded = net.load_state_dict(load_file(folder / paint.RCM_FOLDER / paint.RCM_WEIGHTS), strict=False)
    broken = dict(state)
    broken.pop(paint.RCM_PREFIX + "blocks.1.norm3.weight")
    torch.save(broken, folder / "broken.pt")
    try:
        paint.convert_rcm(folder / "broken.pt", folder)
        refused = ""
    except ValueError as error:
        refused = str(error)
    return {
        "written": written, "base": sum(not k.startswith(paint.VACE_PREFIX) for k in net.state_dict()),
        "missing_base": [k for k in loaded.missing_keys if not k.startswith(paint.VACE_PREFIX)],
        "unexpected": loaded.unexpected_keys, "source": json.loads((folder / paint.RCM_FOLDER / paint.RCM_SOURCE).read_text()),
        "refused": refused,
    }  # fmt: skip


def network(reference: dict[str, Any]) -> dict[str, Any]:
    """The converted diffusers network's output with its VACE hints scaled to 0 (the base alone, which is what rCM
    replaces) against the reference's, at each of its times; and the same with the patch embedding's two spatial axes
    swapped, which a right conversion must tell apart."""
    spec = reference["network"]
    net = tiny_net(spec["config"])
    state, x, text = reference_state(spec)
    weights = paint.rcm_to_diffusers(state, net.config)
    paint.check_base(weights, net)
    net.load_state_dict(weights, strict=False)
    control = torch.randn(1, VACE_CHANNELS, *x.shape[2:], generator=torch.Generator().manual_seed(1))

    def run(t: float) -> Any:
        with torch.no_grad():
            return net(
                hidden_states=x, timestep=torch.tensor([t]), encoder_hidden_states=text, control_hidden_states=control,
                control_hidden_states_scale=torch.zeros(len(VACE_LAYERS)), return_dict=False,
            )[0]  # fmt: skip

    gaps = {
        t: float((run(float(t)) - torch.tensor(want).view(x.shape)).abs().max()) for t, want in spec["outputs"].items()
    }
    largest = {t: float(np.abs(want).max()) for t, want in spec["outputs"].items()}
    swapped = weights["patch_embedding.weight"].transpose(3, 4).contiguous()
    net.load_state_dict({"patch_embedding.weight": swapped}, strict=False)
    first = next(iter(spec["outputs"]))
    wrong = float((run(float(first)) - torch.tensor(spec["outputs"][first]).view(x.shape)).abs().max())
    layout = paint.rcm_layout(net.config) == {k: tuple(v) for k, v in spec["keys"].items()}
    return {"gaps": gaps, "largest": largest, "swapped_gap": wrong, "layout": layout}


def sampler(reference: dict[str, Any]) -> dict[str, Any]:
    """``RcmSampler`` driven as the pipeline drives it, with the reference loop's stand-in velocity (0.5 x + the time
    the network is given / 4000) and a generator from the same seed, for each number of steps."""
    spec, out = reference["sampler"], {}
    for steps, want in spec["steps"].items():
        rcm = paint.RcmSampler(spec["sigma_max"], torch.Generator().manual_seed(spec["seed"]))
        rcm.set_timesteps(int(steps))
        x = rcm.start(spec["shape"])
        states = []
        for t in rcm.timesteps:
            x = rcm.step(0.5 * x + t.double() / 4000, t, x)[0]
            states.append(x.flatten())
        out[steps] = {
            "times": float((rcm.times - torch.tensor(want["times"], dtype=torch.float64)).abs().max()),
            "timesteps": rcm.timesteps.tolist(), "want_timesteps": want["net_timesteps"],
            "states": float((torch.stack(states) - torch.tensor(want["states"], dtype=torch.float64)).abs().max()),
            "dtype": str(x.dtype),
        }  # fmt: skip
    try:
        paint.rcm_times(len(paint.MID_T) + 2, spec["sigma_max"])
        out["too_many"] = ""
    except ValueError as error:
        out["too_many"] = str(error)
    return out


if __name__ == "__main__":
    what, reference = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if what == "convert":
        print(json.dumps(convert(reference, Path(sys.argv[3]))))
    else:
        print(json.dumps({"network": network, "sampler": sampler}[what](reference)))
