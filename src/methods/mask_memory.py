"""Lottery-ticket / sparse mask memory methods (Sense B / E7)."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


def layerwise_mask(
    model: nn.Module, sparsity: float = 0.8
) -> dict[str, torch.Tensor]:
    """Compute exact-k magnitude pruning masks per layer for `p.dim() > 1`.

    `sparsity` is the fraction of weights zeroed out (e.g. 0.8 keeps 20%).
    """
    if not (0.0 <= sparsity <= 1.0):
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")

    masks: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if p.dim() <= 1:
            continue
        numel = p.numel()
        if sparsity >= 1.0:
            k = 0
        elif sparsity <= 0.0:
            k = numel
        else:
            k = max(1, int(round((1.0 - sparsity) * numel)))

        flat = p.detach().abs().reshape(-1)
        mask = torch.zeros_like(flat)
        if k == numel:
            mask.fill_(1.0)
        elif k > 0:
            idx = torch.topk(flat, k, largest=True, sorted=False).indices
            mask[idx] = 1.0
        masks[n] = mask.view_as(p).to(device=p.device, dtype=p.dtype)
    return masks


def apply_mask_hooks(
    model: nn.Module, masks: dict[str, torch.Tensor]
) -> list[torch.utils.hooks.RemovableHandle]:
    """Register backward gradient hooks zeroing out pruned weights."""
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for n, p in model.named_parameters():
        if p.requires_grad and n in masks:
            mask = masks[n]

            def _make_hook(m: torch.Tensor):
                def _hook(grad: torch.Tensor) -> torch.Tensor:
                    return grad * m.to(device=grad.device, dtype=grad.dtype)

                return _hook

            handles.append(p.register_hook(_make_hook(mask)))
    return handles


@torch.no_grad()
def enforce_mask(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Re-apply `p.data.mul_(masks[n])` after each optimizer step to prevent weight decay drift."""
    for n, p in model.named_parameters():
        if n in masks:
            p.data.mul_(masks[n].to(device=p.device, dtype=p.dtype))


def _reinit_model(model: nn.Module, seed: int) -> None:
    """Deterministically re-initialize all parameters of `model`."""
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for mod in model.modules():
            if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
                mod.reset_parameters()
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _random_masks_matching_sparsity(
    ref_masks: dict[str, torch.Tensor], seed: int
) -> dict[str, torch.Tensor]:
    """Generate random binary masks with the exact same per-layer `k` as `ref_masks`."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    rand_masks: dict[str, torch.Tensor] = {}
    for n, ref in ref_masks.items():
        numel = ref.numel()
        k = int(round(ref.detach().cpu().sum().item()))
        flat = torch.zeros(numel, dtype=ref.dtype)
        if k >= numel:
            flat.fill_(1.0)
        elif k > 0:
            perm = torch.randperm(numel, generator=g)[:k]
            flat[perm] = 1.0
        rand_masks[n] = flat.view_as(ref).to(device=ref.device, dtype=ref.dtype)
    return rand_masks


def _load_state(model: nn.Module, state: dict[str, Any]) -> None:
    """Load a full `state_dict()` or a parameter-only snapshot into `model`."""
    param_keys = {n for n, _ in model.named_parameters()}
    if param_keys.issubset(state.keys()) and not set(model.state_dict().keys()).issubset(state.keys()):
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state, strict=True)


def prepare_mask_condition(
    condition: str,
    model_a: nn.Module,
    theta_0_state: dict[str, Any],
    degraded_state: dict[str, Any] | None = None,
    rewind_state: dict[str, Any] | None = None,
    sparsity: float = 0.8,
    seed: int = 0,
) -> tuple[nn.Module, dict[str, torch.Tensor] | None]:
    """Prepare a model copy and optional mask dict for the given mask-memory condition.

    Supported conditions:
      - "M1": remembered mask (from `model_a`) + `theta_0_state`
      - "M1b": remembered mask (from `model_a`) + `rewind_state`
      - "M2": remembered mask (from `model_a`) + fresh random init
      - "M3": random mask with identical per-layer sparsity + `theta_0_state`
      - "M4": dense fresh random init (scratch), returns masks=None
      - "M5": dense degraded weights (naive), returns masks=None
      - "soft_prior": degraded weights + per-element gradient scaling (1.0x on masked,
        0.1x on unmasked) registered as hooks on the returned model; returns masks=None
        so `enforce_mask` does not zero out the 0.1x-LR weights.
    """
    model = copy.deepcopy(model_a)

    if condition == "M1":
        masks = layerwise_mask(model_a, sparsity=sparsity)
        _load_state(model, theta_0_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M1b":
        if rewind_state is None:
            raise ValueError("rewind_state must be provided for condition 'M1b'")
        masks = layerwise_mask(model_a, sparsity=sparsity)
        _load_state(model, rewind_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M2":
        masks = layerwise_mask(model_a, sparsity=sparsity)
        _reinit_model(model, seed=seed)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M3":
        ref_masks = layerwise_mask(model_a, sparsity=sparsity)
        masks = _random_masks_matching_sparsity(ref_masks, seed=seed)
        _load_state(model, theta_0_state)
        enforce_mask(model, masks)
        return model, masks

    if condition == "M4":
        _reinit_model(model, seed=seed)
        return model, None

    if condition == "M5":
        if degraded_state is None:
            raise ValueError("degraded_state must be provided for condition 'M5'")
        _load_state(model, degraded_state)
        return model, None

    if condition == "soft_prior":
        if degraded_state is None:
            raise ValueError(
                "degraded_state must be provided for condition 'soft_prior'"
            )
        masks = layerwise_mask(model_a, sparsity=sparsity)
        _load_state(model, degraded_state)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        for n, p in model.named_parameters():
            if p.requires_grad and n in masks:
                scale = masks[n] + 0.1 * (1.0 - masks[n])

                def _make_soft_hook(s: torch.Tensor):
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        return grad * s.to(device=grad.device, dtype=grad.dtype)

                    return _hook

                handles.append(p.register_hook(_make_soft_hook(scale)))
        model._soft_prior_hooks = handles  # type: ignore[attr-defined]
        return model, None

    raise ValueError(f"Unknown mask condition: {condition!r}")


def mask_storage_bytes(
    masks: dict[str, torch.Tensor] | None, packed: bool = True
) -> int:
    """Return exact stored bytes for `masks` (1-bit packed by default, or 1 byte/bool)."""
    if not masks:
        return 0
    total_elems = sum(m.numel() for m in masks.values())
    if packed:
        return (total_elems + 7) // 8
    return total_elems
