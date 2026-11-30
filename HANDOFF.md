# Muscle Memory for ML Models — Project Handoff & Status

**Workspace:** `c:\Users\User\Desktop\ML Project\muscle_memory_ml`  
**Target Hardware:** AMD Ryzen 7 7700 + NVIDIA RTX 3060 12GB (Windows 11, Python 3.11.1, PyTorch 2.7.1+cu118, CUDA enabled)

---

## 1. What Work Is Done

The full codebase, hardware-tuned configurations, validation/training orchestrator, and unit test suite are implemented and verified.

### Core Library (`src/`)
- [src/data.py](src/data.py): Split-CIFAR-100 (10 tasks × 10 classes), Split-MNIST (5 tasks × 2 classes, debug), and an in-memory `synthetic` dataset. Supports deterministic `(task_a, task_b)` pairs per seed, fixed `val_size=2000` subsets, `num_workers`, `pin_memory`, and `persistent_workers`.
- [src/models.py](src/models.py): `CIFARResNet18`, `MNISTMLP`, `LoRALinear`, and `LoRABackboneModel` (`build_lora_backbone` for `resnet18` / `vit_s_16` / `vit_b_16`, `build_model` factory).
- [src/degrade.py](src/degrade.py): `degrade_finetune_b`, `degrade_magnitude_prune`, `degrade_gaussian_noise`, and `calibrate_degradation` (bisection search).
- [src/probe.py](src/probe.py): Zero-step `bn_recalibrate` and frozen-feature `linear_probe`.
- [src/stages.py](src/stages.py): Checkpointed 5-stage pipeline (`stage_train_a`, `stage_degrade`, `stage_probe`, `stage_relearn`, `stage_score`) with `torch.amp` mixed precision and deterministic seeding (`set_seed`).

### Methods (`src/methods/`)
- [src/methods/replay.py](src/methods/replay.py): `Reservoir` buffer (Algorithm R), `fill_reservoir_from_loader`, `train_with_sleep`, `train_mixed_replay`.
- [src/methods/ewc.py](src/methods/ewc.py): Diagonal Fisher (`compute_diagonal_fisher`), `ewc_loss`, `SIState`, and `freeze_topk_important`.
- [src/methods/mask_memory.py](src/methods/mask_memory.py): `layerwise_mask` (`topk` tie-safe), `apply_mask_hooks`, `enforce_mask`, `prepare_mask_condition` (`M1`, `M1b`, `M2`, `M3`, `M4`, `M5`, `soft_prior`), and `mask_storage_bytes`.
- [src/methods/adapter_subspace.py](src/methods/adapter_subspace.py): `prepare_adapter_condition` (`R1`–`R5`, including SVD singular-value-matched `R3`) and `adapter_storage_bytes`.
- [src/methods/opt_state.py](src/methods/opt_state.py): `snapshot_optimizer_state` and `restore_optimizer_state`.

### Metrics, Statistics, Preregistration & Runners
- [src/metrics.py](src/metrics.py): `steps_to_target` (with right-censoring), `relearn_auc`, `savings`, `speedup`, `probe_recovery`, `interference`.
- [src/stats.py](src/stats.py): Pure-NumPy `paired_bootstrap_ci` (`mean_diff`, `log_ratio`), `paired_permutation_pvalue`, `holm_correction`, and `censoring_summary` (no `scipy` dependency).
- [preregistration.md](preregistration.md): Pre-registered hypotheses H0–H5, minimum effects of interest, Holm correction plan, controls, and censoring rule.
- [configs/](configs/): Tuned for **R7 7700 + RTX 3060 12GB** (`use_amp: true`, `pin_memory: true`, `num_workers: 4`, `batch_size: 256` for `cifar_resnet18` and `128` for `lora_resnet18`):
  - `e0_calibration.yaml`, `e1_protection.yaml`, `e2_mask_memory.yaml`, `e3_adapter_subspace.yaml`, `e7_opt_state.yaml`, `debug_mnist.yaml`.
- [experiments/](experiments/): `common.py` (`ResultsLogger`, `dataloader_kwargs`, `build_task_model`, `compute_result_row`) and `run_e0.py`, `run_e1.py`, `run_e2.py`, `run_e3.py`, `run_e7.py`.
- [run_all.py](run_all.py): Dataset downloader, integrity validator (`CIFAR-100`, `MNIST`, pretrained `ResNet-18`), and sequential experiment runner (`--check-only`, `--download-only`, `--skip-download`, `--exp`, `--seeds`).

### Verification Completed
- `python -m pytest -v`: **11 passed** (`test_masks.py`, `test_metrics_stats.py`, `test_checkpoint_repro.py`, `test_pipeline_smoke.py`).
- `--dry-run` smoke runs passed for E0, E1, E2, E3, and E7 (saved under `results/dry_run_*.csv` and `checkpoints/`).
- **Important:** **No real models have been trained on CIFAR-100 yet** — all checkpoints and CSVs currently on disk are from synthetic `--dry-run` smoke tests.

---

## 2. What We Will Do Next

### Step 1: Download & Verify Datasets
- **MNIST**: In `data/MNIST/raw/` and validated (60,000 train / 10,000 test).
- **CIFAR-100**: Extracted in `data/cifar-100-python/` and validated (50,000 train / 10,000 test / 100 classes).
- **Option 3 — ResNet-18 pretrained weights for E3** (~45 MB): Download `https://download.pytorch.org/models/resnet18-f37072fd.pth` and place `resnet18-f37072fd.pth` in `data/` (`run_all.py` auto-caches it into `torch.hub`), or run `python run_all.py --download-only` with internet access.

To re-verify datasets at any time:
```powershell
python run_all.py --check-only --skip-download
```

### Step 2: Run E0 Pilot Calibration (Seeds 0–1)
Run the 2-seed calibration pilot on real Split-CIFAR-100 before full runs:
```powershell
python run_all.py --skip-download --exp e0 --seeds 0 1
```
Then inspect `results/results.csv` to:
1. Verify `acc_A*`, `T_initial`, and matched damage levels (~25%, 50%, 75% drop) across degradations.
2. Adjust `stage2.damage_levels` and `lr` in `configs/e1_protection.yaml`, `e2_mask_memory.yaml`, `e3_adapter_subspace.yaml`, `e7_opt_state.yaml` if needed.
3. Confirm the 1.2× minimum effect threshold in `preregistration.md` against pilot seed variance.

### Step 3: Run Core Experiments (E0 → E1 → E2 → E3 → E7)
Run the full 5–10 seed core study (estimated ~3 hours total on RTX 3060 12GB):
```powershell
python run_all.py --skip-download
```
*(Or run individually with `--exp e1`, `--exp e2`, `--exp e3`, `--exp e7`.)*

### Step 4: Statistical Analysis & Figures
1. Create analysis scripts / `notebooks/` to compute paired bootstrap 95% CIs (`src/stats.py`) and Holm-corrected p-values across H1–H5 from `results/results.csv`.
2. Plot savings-vs-damage curves, zero-step probe recovery breakdowns, and stored-bytes vs speedup tables.
3. Optionally tackle stretch goals (`S1`–`S4`: layer-paced relearning, warm restarts/shrink-and-perturb, interleaved vs blocked, small LLM LoRA) if core results finish on schedule.
