"""LoRA adapter subspace memory methods (Sense B / E7)."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn


def _iter_lora_modules(model: nn.Module):
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            yield name, mod


def _param_key(mod_name: str, attr: str) -> str:
    return f"{mod_name}.{attr}" if mod_name else attr


@torch.no_grad()
def prepare_adapter_condition(
    condition: str,
    lora_model: nn.Module,
    state_a: dict[str, Any],
    state_degraded: dict[str, Any] | None,
    seed: int = 0,
) -> nn.Module:
    """Prepare a copy of `lora_model` for the given adapter subspace condition.

    Supported conditions:
      - "R1": fresh random A, B=0
      - "R2": retained A from `state_a`, B=0
      - "R3": random A with exact same singular-value spectrum as retained A
              via SVD (`U @ diag(S) @ Vh` with random orthogonal `U, Vh`), B=0
      - "R4": retained A and B from `state_a`
      - "R5": continue from degraded adapter (`state_degraded`)
    """
    valid = {"R1", "R2", "R3", "R4", "R5"}
    if condition not in valid:
        raise ValueError(f"Unknown adapter condition: {condition!r}")

    model = copy.deepcopy(lora_model)
    base_state = state_degraded if state_degraded is not None else state_a
    param_keys = {n for n, _ in model.named_parameters()}
    if param_keys.issubset(base_state.keys()) and not set(model.state_dict().keys()).issubset(base_state.keys()):
        model.load_state_dict(base_state, strict=False)
    else:
        model.load_state_dict(base_state, strict=True)

    if condition == "R5":
        return model

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    for mod_name, mod in _iter_lora_modules(model):
        key_a = _param_key(mod_name, "lora_A")
        key_b = _param_key(mod_name, "lora_B")

        if condition == "R1":
            rand_a = torch.empty(mod.lora_A.shape, dtype=torch.float32, device="cpu")
            nn.init.kaiming_uniform_(rand_a, a=math.sqrt(5), generator=g)
            mod.lora_A.copy_(rand_a.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

        elif condition == "R2":
            mod.lora_A.copy_(state_a[key_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

        elif condition == "R3":
            a_src = state_a[key_a].detach().cpu().float()
            _, s, _ = torch.linalg.svd(a_src, full_matrices=False)
            r, d_in = a_src.shape
            k = s.numel()  # min(r, d_in)
            u_rand, _ = torch.linalg.qr(torch.randn(r, k, generator=g))
            v_rand, _ = torch.linalg.qr(torch.randn(d_in, k, generator=g))
            a_spec = (u_rand * s.unsqueeze(0)) @ v_rand.T
            mod.lora_A.copy_(a_spec.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.zero_()

        elif condition == "R4":
            mod.lora_A.copy_(state_a[key_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(state_a[key_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    return model


def adapter_storage_bytes(lora_model: nn.Module, include_B: bool = False) -> int:
    """Return total stored bytes for LoRA adapter parameters (`lora_A`, and optionally `lora_B`)."""
    total = 0
    for _name, mod in _iter_lora_modules(lora_model):
        total += mod.lora_A.numel() * mod.lora_A.element_size()
        if include_B:
            total += mod.lora_B.numel() * mod.lora_B.element_size()
    return total
