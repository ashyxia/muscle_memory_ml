"""5-stage checkpointed experimental pipeline (Train A -> Degrade -> Probe -> Relearn -> Score)."""

from __future__ import annotations

import copy
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from src.degrade import (
    degrade_finetune_b,
    degrade_gaussian_noise,
    degrade_magnitude_prune,
)
from src.probe import bn_recalibrate, linear_probe


def set_seed(seed: int) -> None:
    """Set deterministic seeds across random, numpy, and PyTorch (CPU & CUDA)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_accuracy(
    model: nn.Module,
    loader: Any,
    device: str | torch.device = "cpu",
) -> float:
    """Evaluate classification accuracy in [0, 1]."""
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            preds = model(x).argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return float(correct / max(total, 1))


def _clone_state_dict_cpu(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        for k, v in state_dict.items()
    }


def _snapshot_opt_cpu(opt: torch.optim.Optimizer) -> Dict[str, Any]:
    try:
        from src.methods.opt_state import snapshot_optimizer_state

        return snapshot_optimizer_state(opt)
    except ImportError:
        raw = opt.state_dict()
        copied: Dict[str, Any] = {
            "param_groups": copy.deepcopy(raw["param_groups"]),
            "state": {},
        }
        for k, v in raw["state"].items():
            copied["state"][k] = {
                sk: sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)
                for sk, sv in v.items()
            }
        return copied


def _restore_opt(
    opt: torch.optim.Optimizer,
    opt_state: Dict[str, Any],
    device: str | torch.device,
) -> None:
    try:
        from src.methods.opt_state import restore_optimizer_state

        restore_optimizer_state(opt, opt_state, device=device)
    except ImportError:
        opt.load_state_dict(opt_state)
        for state in opt.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)


def _enforce_mask_step(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    try:
        from src.methods.mask_memory import enforce_mask

        enforce_mask(model, masks)
    except ImportError:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in masks:
                    p.data.mul_(masks[name].to(device=p.device, dtype=p.dtype))


def _extract_bn_stats(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, _BatchNorm):
            stats[name] = {
                "running_mean": mod.running_mean.detach().cpu().clone()
                if mod.running_mean is not None
                else None,
                "running_var": mod.running_var.detach().cpu().clone()
                if mod.running_var is not None
                else None,
                "num_batches_tracked": mod.num_batches_tracked.detach().cpu().clone()
                if mod.num_batches_tracked is not None
                else None,
            }
    return stats


def _build_optimizer(
    params_or_groups: Any,
    cfg: Dict[str, Any],
) -> torch.optim.Optimizer:
    opt_name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    if opt_name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        return torch.optim.SGD(params_or_groups, lr=lr, momentum=momentum, weight_decay=weight_decay)
    return torch.optim.AdamW(params_or_groups, lr=lr, weight_decay=weight_decay)


def stage_train_a(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    cfg: Dict[str, Any],
    ckpt_dir: str,
    seed: int,
) -> Dict[str, Any]:
    """Stage 1: Train Task A until plateau or `max_steps`, saving `ckpt_a.pt`."""
    set_seed(seed)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    theta_0_state = _clone_state_dict_cpu(model.state_dict())

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = _build_optimizer(trainable, cfg)

    max_steps = int(cfg.get("max_steps", 2000))
    eval_every = int(cfg.get("eval_every", 50))
    patience = cfg.get("patience", 5)
    min_delta = float(cfg.get("min_delta", 1e-3))
    rewind_step = int(cfg.get("rewind_step", 500))
    use_amp = bool(cfg.get("use_amp", False)) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc = -1.0
    best_step = 0
    best_model_state: Optional[Dict[str, Any]] = None
    best_opt_state: Optional[Dict[str, Any]] = None
    best_bn_stats: Optional[Dict[str, Any]] = None
    rewind_state: Optional[Dict[str, Any]] = None
    no_improve = 0

    loader_iter = iter(train_loader)
    for step in range(1, max_steps + 1):
        model.train()
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)

        x, y = batch[0].to(device), batch[1].to(device)
        opt.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if step == rewind_step:
            rewind_state = _clone_state_dict_cpu(model.state_dict())

        if step % eval_every == 0 or step == max_steps:
            val_acc = evaluate_accuracy(model, val_loader, device=device)
            if val_acc > best_acc + min_delta:
                best_acc = val_acc
                best_step = step
                best_model_state = _clone_state_dict_cpu(model.state_dict())
                best_opt_state = _snapshot_opt_cpu(opt)
                best_bn_stats = _extract_bn_stats(model)
                no_improve = 0
            else:
                no_improve += 1

            if patience is not None and int(patience) > 0 and no_improve >= int(patience):
                break

    if best_model_state is None:
        best_acc = evaluate_accuracy(model, val_loader, device=device)
        best_step = max_steps
        best_model_state = _clone_state_dict_cpu(model.state_dict())
        best_opt_state = _snapshot_opt_cpu(opt)
        best_bn_stats = _extract_bn_stats(model)
    else:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

    ckpt = {
        "model_state": best_model_state,
        "theta_0_state": theta_0_state,
        "rewind_state": rewind_state,
        "opt_state": best_opt_state,
        "bn_stats": best_bn_stats,
        "acc_a_star": float(best_acc),
        "T_initial": int(best_step),
        "seed": int(seed),
    }
    torch.save(ckpt, os.path.join(ckpt_dir, "ckpt_a.pt"))
    return ckpt


def stage_degrade(
    model_a: nn.Module,
    degrade_cfg: Dict[str, Any],
    loader_b: Any,
    val_loader_a: Any,
    ckpt_dir: str,
    protection_fn: Optional[Any] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Stage 2: Apply configured degradation, log `acc_a_deg`, and save `ckpt_deg.pt`."""
    os.makedirs(ckpt_dir, exist_ok=True)
    kind = str(degrade_cfg.get("type", "finetune_b")).lower()
    device = degrade_cfg.get("device", "cpu")

    opt_b_state: Optional[Dict[str, Any]] = None
    if kind in ("finetune_b", "finetune"):
        steps = int(degrade_cfg.get("steps", degrade_cfg.get("knob", 100)))
        lr = float(degrade_cfg.get("lr", 1e-3))
        weight_decay = float(degrade_cfg.get("weight_decay", 0.0))
        model_deg, opt_b_state = degrade_finetune_b(
            model_a,
            loader_b=loader_b,
            steps=steps,
            lr=lr,
            device=device,
            protection_fn=protection_fn,
            weight_decay=weight_decay,
        )
    elif kind in ("magnitude_prune", "prune"):
        sparsity = float(degrade_cfg.get("sparsity", degrade_cfg.get("knob", 0.5)))
        model_deg = degrade_magnitude_prune(model_a, sparsity=sparsity)
    elif kind in ("gaussian_noise", "noise"):
        rel_std = float(degrade_cfg.get("rel_std", degrade_cfg.get("knob", 0.5)))
        seed = int(degrade_cfg.get("seed", 0))
        model_deg = degrade_gaussian_noise(model_a, rel_std=rel_std, seed=seed)
    else:
        raise ValueError(f"Unsupported degradation type: {kind}")

    acc_a_deg = evaluate_accuracy(model_deg, val_loader_a, device=device)
    ckpt_deg = {
        "model_state": _clone_state_dict_cpu(model_deg.state_dict()),
        "opt_b_state": opt_b_state,
        "acc_a_deg": float(acc_a_deg),
        "degrade_cfg": copy.deepcopy(degrade_cfg),
    }
    torch.save(ckpt_deg, os.path.join(ckpt_dir, "ckpt_deg.pt"))
    return model_deg, ckpt_deg


def stage_probe(
    model_deg: nn.Module,
    train_loader_a: Any,
    val_loader_a: Any,
    device: str | torch.device = "cpu",
    num_bn_samples: int = 1000,
    probe_epochs: int = 5,
    probe_lr: float = 1e-2,
) -> Dict[str, float]:
    """Stage 3: Zero-step BN recalibration and linear probe without mutating `model_deg`."""
    m_bn = copy.deepcopy(model_deg)
    acc_bn = bn_recalibrate(
        m_bn,
        loader_a=train_loader_a,
        num_samples=num_bn_samples,
        device=device,
        eval_loader=val_loader_a,
    )
    acc_probe = linear_probe(
        model_deg,
        train_loader_a=train_loader_a,
        val_loader_a=val_loader_a,
        epochs=probe_epochs,
        lr=probe_lr,
        device=device,
    )
    return {"acc_bn": float(acc_bn), "acc_probe": float(acc_probe)}


def stage_relearn(
    model: nn.Module,
    train_loader_a: Any,
    val_loader_a: Any,
    target_acc: float,
    cfg: Dict[str, Any],
    mask_hooks: Optional[List[Any]] = None,
    masks: Optional[Dict[str, torch.Tensor]] = None,
    opt_state: Optional[Dict[str, Any]] = None,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Stage 4: Relearn Task A, logging validation curve every `eval_every` steps."""
    del mask_hooks  # Hooks are already registered on `model`; kept in signature for caller convenience.
    model.to(device)

    param_groups = cfg.get("param_groups", None)
    if param_groups is not None:
        opt = _build_optimizer(param_groups, cfg)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = _build_optimizer(trainable, cfg)

    if opt_state is not None:
        _restore_opt(opt, opt_state, device=device)

    max_steps = int(cfg.get("max_steps", cfg.get("relearn_cap", 2000)))
    eval_every = int(cfg.get("eval_every", 50))
    early_eval_every = int(cfg.get("early_eval_every", 5))
    early_eval_until = int(cfg.get("early_eval_until", 50))
    stop_on_target = bool(cfg.get("stop_on_target", False))
    use_amp = bool(cfg.get("use_amp", False)) and torch.cuda.is_available() and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    curve_steps: List[int] = [0]
    curve_acc: List[float] = [evaluate_accuracy(model, val_loader_a, device=device)]

    if stop_on_target and curve_acc[0] >= target_acc:
        return {"curve_steps": curve_steps, "curve_acc": curve_acc, "final_acc": float(curve_acc[-1])}

    loader_iter = iter(train_loader_a)
    for step in range(1, max_steps + 1):
        model.train()
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader_a)
            batch = next(loader_iter)

        x, y = batch[0].to(device), batch[1].to(device)
        opt.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if masks is not None:
            _enforce_mask_step(model, masks)

        if (
            (early_eval_every > 0 and step <= early_eval_until and step % early_eval_every == 0)
            or (step % eval_every == 0)
            or (step == max_steps)
        ):
            acc = evaluate_accuracy(model, val_loader_a, device=device)
            curve_steps.append(step)
            curve_acc.append(float(acc))
            if stop_on_target and acc >= target_acc:
                break

    return {
        "curve_steps": curve_steps,
        "curve_acc": curve_acc,
        "final_acc": float(curve_acc[-1]),
    }


def stage_score(
    model: nn.Module,
    test_loader_a: Any,
    test_loader_b: Optional[Any] = None,
    device: str | torch.device = "cpu",
) -> Dict[str, Optional[float]]:
    """Stage 5: Evaluate held-out Task-A accuracy and optional Task-B accuracy."""
    acc_a = evaluate_accuracy(model, test_loader_a, device=device)
    acc_b = evaluate_accuracy(model, test_loader_b, device=device) if test_loader_b is not None else None
    return {"acc_a": float(acc_a), "acc_b": acc_b}
