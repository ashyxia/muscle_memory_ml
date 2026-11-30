"""Tests for src/methods/mask_memory.py."""

import copy

import pytest
import torch
import torch.nn as nn

from src.methods.mask_memory import (
    apply_mask_hooks,
    enforce_mask,
    layerwise_mask,
    mask_storage_bytes,
    prepare_mask_condition,
)


def _make_tiny_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )


def test_layerwise_mask_exact_sparsity_and_no_ties():
    torch.manual_seed(0)
    model = _make_tiny_mlp()
    # Force identical magnitudes in layer 0 to verify topk handles ties with exact k.
    with torch.no_grad():
        model[0].weight.fill_(1.0)

    sparsity = 0.8
    masks = layerwise_mask(model, sparsity=sparsity)

    # Only p.dim() > 1 parameters should be masked (biases are 1D and skipped).
    assert set(masks.keys()) == {"0.weight", "2.weight"}
    for name, param in model.named_parameters():
        if param.dim() > 1:
            expected_k = max(1, int(round((1.0 - sparsity) * param.numel())))
            actual_k = int(masks[name].sum().item())
            assert actual_k == expected_k
            assert masks[name].shape == param.shape
        else:
            assert name not in masks


@pytest.mark.parametrize("opt_cls", [torch.optim.AdamW, torch.optim.SGD])
def test_hooks_and_enforce_mask_keep_weights_strictly_zero(opt_cls):
    torch.manual_seed(1)
    model = _make_tiny_mlp()
    masks = layerwise_mask(model, sparsity=0.75)
    enforce_mask(model, masks)
    handles = apply_mask_hooks(model, masks)

    try:
        kwargs = {"lr": 0.05, "weight_decay": 0.1}
        if opt_cls is torch.optim.SGD:
            kwargs["momentum"] = 0.9
        opt = opt_cls(model.parameters(), **kwargs)

        x = torch.randn(8, 16)
        y = torch.randint(0, 10, (8,))
        for _ in range(10):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            enforce_mask(model, masks)

        for name, param in model.named_parameters():
            if name in masks:
                zero_positions = masks[name] == 0
                assert torch.all(param.data[zero_positions] == 0.0)
                # Ensure at least some unmasked weights are non-zero after training.
                assert torch.any(param.data[~zero_positions] != 0.0)
    finally:
        for h in handles:
            h.remove()


def test_prepare_mask_conditions_m1_m2_m3_and_storage():
    torch.manual_seed(2)
    theta_0_model = _make_tiny_mlp()
    theta_0_state = copy.deepcopy(theta_0_model.state_dict())

    # Simulate trained Task-A model with distinct weights.
    model_a = copy.deepcopy(theta_0_model)
    with torch.no_grad():
        for p in model_a.parameters():
            p.add_(torch.randn_like(p) * 0.5)

    degraded_state = copy.deepcopy(model_a.state_dict())
    sparsity = 0.8

    # M1: remembered mask + theta_0
    m1_model, m1_masks = prepare_mask_condition(
        "M1", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=0
    )
    assert m1_masks is not None
    for name, p in m1_model.named_parameters():
        if name in m1_masks:
            mask_bool = m1_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])

    # M2: remembered mask + fresh random init (same mask as M1, different unmasked weights)
    m2_model, m2_masks = prepare_mask_condition(
        "M2", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=7
    )
    assert m2_masks is not None
    for name, p in m2_model.named_parameters():
        if name in m2_masks:
            assert torch.equal(m2_masks[name], m1_masks[name])
            mask_bool = m2_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert not torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])

    # M3: random mask with identical per-layer sparsity + theta_0
    m3_model, m3_masks = prepare_mask_condition(
        "M3", model_a, theta_0_state, degraded_state=degraded_state, sparsity=sparsity, seed=11
    )
    assert m3_masks is not None
    any_different_mask = False
    for name, p in m3_model.named_parameters():
        if name in m3_masks:
            assert int(m3_masks[name].sum().item()) == int(m1_masks[name].sum().item())
            if not torch.equal(m3_masks[name], m1_masks[name]):
                any_different_mask = True
            mask_bool = m3_masks[name] > 0.5
            assert torch.all(p.data[~mask_bool] == 0.0)
            assert torch.allclose(p.data[mask_bool], theta_0_state[name][mask_bool])
    assert any_different_mask

    # Storage bytes: 1-bit packed vs unpacked
    total_elems = sum(m.numel() for m in m1_masks.values())
    assert mask_storage_bytes(m1_masks, packed=True) == (total_elems + 7) // 8
    assert mask_storage_bytes(m1_masks, packed=False) == total_elems
    assert mask_storage_bytes(None) == 0
