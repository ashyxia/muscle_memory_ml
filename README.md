# Muscle Memory in Continual Learning (`muscle_memory_ml`)

Experimental codebase investigating **"muscle memory"** in neural networks: whether retaining lightweight artifacts (sparse lottery-ticket masks, LoRA adapter subspaces, or optimizer moment states) or applying continual-learning protection (replay, EWC, SI) accelerates Task-A relearning after Task-B interference, pruning, or Gaussian noise degradation.

## Repository Layout

```text
muscle_memory_ml/
├── configs/                  # YAML experiment & debug configs (E0–E7, debug_mnist)
├── experiments/              # CLI runners (run_e0.py, run_e1.py, run_e2.py, run_e3.py, run_e7.py) & common.py
├── src/
│   ├── data.py               # Split-CIFAR-100, Split-MNIST, and synthetic dataloaders
│   ├── models.py             # CIFARResNet18, MNISTMLP, LoRALinear, build_lora_backbone, build_model
│   ├── degrade.py            # Finetune-B, magnitude pruning, Gaussian noise, bisection calibration
│   ├── probe.py              # Zero-step BN recalibration and linear probing
│   ├── stages.py             # 5-stage checkpointed pipeline (Train A -> Degrade -> Probe -> Relearn -> Score)
│   ├── metrics.py            # steps_to_target, relearn_auc, savings, speedup, probe_recovery, interference
│   ├── stats.py              # Pure-NumPy paired bootstrap CI, permutation p-values, Holm-Bonferroni, censoring
│   └── methods/
│       ├── replay.py         # Reservoir buffer, wake/sleep replay, mixed replay
│       ├── ewc.py            # Diagonal Fisher, EWC penalty, SIState, Fisher top-k freezing
│       ├── mask_memory.py    # Layerwise magnitude masks, hooks, enforce_mask, M1/M1b/M2/M3/M4/M5/soft_prior
│       ├── adapter_subspace.py # LoRA subspace conditions R1–R5 & storage accounting
│       └── opt_state.py      # Optimizer state CPU snapshot & restoration
├── tests/                    # pytest unit and smoke tests
├── preregistration.md        # Pre-registered hypotheses H0–H5, comparators, and censoring rules
└── requirements.txt          # Python dependencies
```
## Datasets

The project uses:

- [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz)
- [MNIST](https://github.com/fgnt/mnist)
- Synthetic data generated in memory (no download required)

The CIFAR-100 and MNIST dataloaders download datasets automatically to `./data`
when needed. Dataset files are excluded from this repository; see `.gitignore`.

## Datasets

The project uses:

- [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz)
- [MNIST](https://yann.lecun.com/exdb/mnist/)
- Synthetic data generated in memory (no download required)

The CIFAR-100 and MNIST dataloaders download datasets automatically to `./data`
when needed. Dataset files are excluded from this repository; see `.gitignore`.

## Setup

Python 3.11+ with PyTorch (CUDA optional), torchvision, NumPy, PyYAML, pandas, tqdm, and pytest (no SciPy required):

```bash
pip install -r requirements.txt
```

## Running Unit & Smoke Tests

```bash
python -m pytest -v
```

Test suites in `tests/`:
- `tests/test_masks.py`: exact per-layer `topk` sparsity, gradient hooks + `enforce_mask` under AdamW/SGD with weight decay, and `M1`/`M2`/`M3` conditions.
- `tests/test_metrics_stats.py`: right-censoring in `steps_to_target`, `relearn_auc`, `savings`, `paired_bootstrap_ci` (`mean_diff` & `log_ratio`), and `holm_correction`.
- `tests/test_checkpoint_repro.py`: deterministic branching from saved `ckpt_a.pt` and `ckpt_deg.pt` checkpoints.
- `tests/test_pipeline_smoke.py`: end-to-end 5-stage synthetic smoke test covering naive, replay, EWC, mask memory, LoRA adapter subspace (`R1`–`R5`), and optimizer state restoration.

## Running Experiments (E0–E7)

Each experiment script accepts `--config`, `--seeds`, `--dataset` (`cifar100`, `mnist`, `synthetic`), and `--dry-run` (fast smoke run):

- **E0 — Degradation Calibration** (bisection search for ~25%, 50%, 75% accuracy drop):
  ```bash
  python -m experiments.run_e0 --config configs/e0_calibration.yaml
  ```
- **E1 — Protection Baselines** (Naive, Sleep/Mixed Replay, EWC, SI, Fisher top-k freeze):
  ```bash
  python -m experiments.run_e1 --config configs/e1_protection.yaml
  ```
- **E2 — Sparse Mask Memory** (`M1`, `M1b`, `M2`, `M3`, `M4`, `M5`, `soft_prior`):
  ```bash
  python -m experiments.run_e2 --config configs/e2_mask_memory.yaml
  ```
- **E3 — LoRA Adapter Subspace** (`R1`–`R5` across pretrained backbone):
  ```bash
  python -m experiments.run_e3 --config configs/e3_adapter_subspace.yaml
  ```
- **E7 — Optimizer State Restoration** (fresh vs. Task-A moments vs. Task-B moments):
  ```bash
  python -m experiments.run_e7 --config configs/e7_opt_state.yaml
  ```

For a quick end-to-end dry run on synthetic/MNIST data, pass `--dry-run` or `--config configs/debug_mnist.yaml`. Results are logged to `results/results.csv` via `experiments/common.py`.
