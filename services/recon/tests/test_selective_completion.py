from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selective_completion import (  # noqa: E402
    PROVENANCE_GENERATED,
    PROVENANCE_REPROJECTED,
    PROVENANCE_UNAVAILABLE,
    RecurrentCompletionState,
    RecurrentHoleCompleter,
    complete_frame_tiles,
    compute_completion_loss,
    extract_unsupported_tiles,
    multiscale_normalized_fill,
)


def test_multiscale_normalized_fill_preserves_observed_and_fills_holes() -> None:
    rgb = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    rgb[:, 0] = 0.2
    rgb[:, 1] = 0.6
    rgb[:, 2] = 0.8
    mask = torch.ones((1, 1, 64, 64), dtype=torch.float32)
    mask[:, :, 20:44, 20:44] = 0.0
    rgb_masked = rgb * mask

    filled = multiscale_normalized_fill(rgb_masked, mask)
    assert torch.equal(filled[:, :, :15, :], rgb[:, :, :15, :])
    assert float((filled[:, :, 24:40, 24:40] - rgb[:, :, 24:40, 24:40]).abs().max()) < 0.05


def test_tiled_completion_preserves_observed_bit_exact_and_abstains_when_sparse() -> None:
    torch.manual_seed(0)
    model = RecurrentHoleCompleter(base=16).eval()
    h, w = 128, 160
    obs_rgb = torch.rand((3, h, w), dtype=torch.float32)
    obs_mask = torch.ones((1, h, w), dtype=torch.float32)
    obs_mask[:, 16:48, 24:60] = 0.0  # small hole in top-left tiles only
    depth = torch.full((1, h, w), 5.0, dtype=torch.float32) * obs_mask
    conf = torch.ones((1, h, w), dtype=torch.float32) * obs_mask
    dyn = torch.zeros((1, h, w), dtype=torch.float32)

    tiles = extract_unsupported_tiles(obs_mask, tile_size=64, margin=16)
    assert len(tiles) == 1  # only the single top-left 64x64 tile has holes!

    res = complete_frame_tiles(model, obs_rgb, obs_mask, depth, conf, dyn, tile_size=64, margin=16, use_bf16=False)
    assert res["tiles_run"] == 1
    assert res["abstained_sparse_view"] is False
    obs_b = obs_mask[0] > 0.5
    # Observed pixels (including every seam pixel!) must be bit-for-bit identical.
    assert torch.equal(res["rgb"][:, obs_b], obs_rgb[:, obs_b])
    assert bool((res["provenance"][obs_b] == PROVENANCE_REPROJECTED).all())
    assert bool((res["provenance"][~obs_b] == PROVENANCE_GENERATED).all())

    # Large-hole tile consistency: an interior hole tile with ZERO local observed pixels must still
    # receive smooth full-frame color continuity (never collapse to black).
    big_obs_rgb = torch.full((3, 192, 192), 0.75, dtype=torch.float32)
    big_obs_mask = torch.zeros((1, 192, 192), dtype=torch.float32)
    big_obs_mask[:, :64, :64] = 1.0  # only top-left corner observed; bottom-right 64x64 tile has 0 local observed px
    big_res = complete_frame_tiles(
        model,
        big_obs_rgb * big_obs_mask,
        big_obs_mask,
        torch.full((1, 192, 192), 5.0) * big_obs_mask,
        big_obs_mask,
        torch.zeros_like(big_obs_mask),
        min_observed_share=0.05,
        use_bf16=False,
    )
    assert float(big_res["rgb"][:, 140:180, 140:180].mean()) > 0.65

    # Sparse view (< 12% observed) must refuse to hallucinate the entire scene and mark holes UNAVAILABLE.
    sparse_mask = torch.zeros((1, h, w), dtype=torch.float32)
    sparse_mask[:, :8, :8] = 1.0
    res_sparse = complete_frame_tiles(model, obs_rgb, sparse_mask, depth, conf, dyn, min_observed_share=0.12)
    assert res_sparse["tiles_run"] == 0
    assert res_sparse["abstained_sparse_view"] is True
    assert bool((res_sparse["provenance"][sparse_mask[0] < 0.5] == PROVENANCE_UNAVAILABLE).all())


def test_recurrent_state_resets_on_cuts_and_completer_trains() -> None:
    st = RecurrentCompletionState(
        prev_rgb=torch.zeros((3, 64, 64)),
        prev_c2w_gl=torch.eye(4),
        prev_obs_share=0.85,
        generation=1,
    )
    assert not st.should_reset(generation=1, c2w_gl=torch.eye(4), obs_share=0.80, cut=False)
    assert st.should_reset(generation=1, c2w_gl=torch.eye(4), obs_share=0.80, cut=True)
    assert st.should_reset(generation=2, c2w_gl=torch.eye(4), obs_share=0.80, cut=False)
    far = torch.eye(4)
    far[0, 3] = 4.0
    assert st.should_reset(generation=1, c2w_gl=far, obs_share=0.80, cut=False)
    assert st.should_reset(generation=1, c2w_gl=torch.eye(4), obs_share=0.35, cut=False)

    torch.manual_seed(1)
    model = RecurrentHoleCompleter(base=12)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    target = torch.full((2, 3, 64, 64), 0.7, dtype=torch.float32)
    target[:, :, 20:44, 20:44] = 0.35
    mask = torch.ones((2, 1, 64, 64), dtype=torch.float32)
    mask[:, :, 24:40, 24:40] = 0.0
    obs_rgb = target * mask
    depth = torch.full((2, 1, 64, 64), 4.0) * mask
    conf = mask.clone()
    dyn = torch.zeros_like(mask)

    losses = []
    for _ in range(8):
        opt.zero_grad()
        pred = model(obs_rgb, mask, depth, conf, dyn)
        loss, _ = compute_completion_loss(pred, target, mask)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]
