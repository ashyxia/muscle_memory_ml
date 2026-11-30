# Antigravity Execution Goals — Muscle Memory for ML Models

**Workspace:** `c:\Users\User\Desktop\ML Project\muscle_memory_ml`

**Environment:** Windows 11 (PowerShell) · Python 3.11.1 · PyTorch 2.7.1+cu118 · RTX 3060 12GB

**Source of Truth:** `Muscle Memory for ML Models Refined Implementation Plan.md` & `preregistration.md`

> **Agent Operating Rules**
>
> 1. **Single-agent sequential execution:** Run one agent at a time for GPU workloads. Do **not** spawn parallel training sub-agents on a single RTX 3060 12GB.
> 2. Execute goals strictly in order. Do **not** start Goal $N+1$ until all Done Criteria for Goal $N$ are verified.
> 3. Never reuse pilot seeds (`0, 1`) in confirmatory experiments (`E1`–`E7`).
> 4. Never modify hyperparameters or configs after touching the held-out test set.
> 5. Frame all written outputs in ML terms (e.g., *"bio-inspired structural trace"*), never *"muscle memory"*.

## Known Pre-Flight Gaps to Resolve

| Gap | Risk | Resolved In |
| --- | --- | --- |
| Pilot seed contamination | Seeds `0, 1` leak into confirmatory tests | Goal 1 & Goal 2 |
| `batch_size: 256` vs. 50-step `eval_every` | Coarse `steps_to_target` resolution (~2.5 epochs/eval) | Goal 1 |
| Runtime estimate mismatch (~3 hrs vs. 15–30 GPU-hrs) | Possible leftover dry-run step caps in real configs | Goal 1 & Goal 2 |
| Synthetic dry-run artifacts on disk | Real runs accidentally branch from synthetic checkpoints | Goal 1 |
| Unverified controls & FLOPs logging | Missing good-init control, fresh-optimizer isolation, or FLOPs cost | Goal 1 (audit + patch) |
| Missing `resnet18-f37072fd.pth` & unlocked preregistration | `E3` fails; hypotheses not frozen before main runs | Goal 1 & Goal 2 |

## Goal 1: Pre-Flight Audit, Cleanup, Patching & Asset Readiness

**Objective:** Eliminate configuration mismatches, synthetic dry-run artifacts, missing pretrained weights, and any unimplemented controls before running real Split-CIFAR-100 workloads.

### Commands

```powershell
# 1. Download missing ResNet-18 pretrained weights for E3 and verify all datasets
python run_all.py --download-only
python run_all.py --check-only --skip-download

# 2. Clean synthetic dry-run artifacts (inspect first before removing)
Remove-Item -Path "results\dry_run_*.csv" -Force -ErrorAction SilentlyContinue
Remove-Item -Path "checkpoints\*" -Recurse -Force -ErrorAction SilentlyContinue

# 3. Verify unit test suite still passes after any patches
python -m pytest -v
```

### Agent Checklist (Audit & Patch-If-Missing)

* [ ] `data/resnet18-f37072fd.pth` downloaded and validated alongside `MNIST` and `CIFAR-100`.
* [ ] Synthetic `checkpoints/` and `results/dry_run_*.csv` archived or deleted so no real run branches from a dry-run checkpoint.
* [ ] Audited `configs/e0_calibration.yaml` through `configs/e7_opt_state.yaml`:
  * [ ] Confirmed full training lengths (patch immediately if any dry-run step/epoch caps remain).
  * [ ] Confirmed `eval_every` and step caps are scaled for `batch_size: 256` (~20 steps/epoch on 5,000 images); adjust `eval_every` (e.g., 20–25 steps) if 50 steps is too coarse.
  * [ ] Confirmed non-pilot default seed range (`2 3 4 5 6`) for `E1`, `E2`, `E3`, and `E7`.
* [ ] Audited `experiments/run_e1.py`–`run_e3.py` and `src/` — **implement/patch if missing**:
  * [ ] **Fresh optimizer reset:** Confirm every relearning branch initializes a fresh optimizer by default (except explicit `E7` conditions). If missing, patch `src/stages.py` or `experiments/common.py`.
  * [ ] **Good-initialization control:** Confirm a control initialized from a model trained on a *different* CIFAR-100 split of equal size is wired in. If missing, add it as a condition in `E1`/`E2` and add a smoke test.
  * [ ] **Extra FLOPs logging:** Confirm extra training/replay FLOPs are logged in `results/results.csv` alongside stored-bytes helpers (`mask_storage_bytes`, `adapter_storage_bytes`). If missing, add an analytical FLOPs/step counter to `experiments/common.py`.
* [ ] `python -m pytest -v` passes with 0 failures after all patches.

### Done Criteria

All datasets + ResNet-18 pass `--check-only`, `checkpoints/` is clean, all missing controls/metrics are patched and tested, and config fixes are committed.

## Goal 2: E0 Pilot Calibration & Preregistration Lock (Gate 1)

**Objective:** Calibrate matched damage levels (~25%, 50%, 75% accuracy drop), tune separate learning rates for scratch vs. naive relearning, benchmark real RTX 3060 throughput, and freeze `preregistration.md`.

### Commands

```powershell
# Run 2-seed pilot calibration on real Split-CIFAR-100
python run_all.py --skip-download --exp e0 --seeds 0 1
```

### Agent Checklist

* [ ] Inspect `results/results.csv` for pilot seeds `0` and `1`:
  * [ ] Verify `acc_A*` and `T_initial` on Split-CIFAR-100.
  * [ ] Verify H0 sanity check (naive degrade $\to$ retrain beats scratch).
  * [ ] Select best LR by Relearning AUC separately for **scratch** and **naive relearning**.
  * [ ] Record calibrated knobs for ~25%, 50%, and 75% damage across Task-B fine-tuning steps, global magnitude pruning sparsity, and relative Gaussian weight noise std.
  * [ ] Tune EWC $\lambda \in \{10, 100, 1000\}$ (and SI $c \in \{0.1, 1\}$ if enabled) once on pilot seeds.
* [ ] Record actual wall-clock time per run on the RTX 3060 12GB and update the total runtime estimate.
* [ ] Propagate calibrated `damage_levels`, `lr`, and EWC/SI settings into `configs/e1_protection.yaml`, `configs/e2_mask_memory.yaml`, `configs/e3_adapter_subspace.yaml`, and `configs/e7_opt_state.yaml`.
* [ ] Review pilot seed-to-seed variance and finalize the minimum effect threshold (default $1.2\times$) in `preregistration.md`.
* [ ] Commit calibrated configs and frozen `preregistration.md` to git:
  ```powershell
  git add configs/ preregistration.md
  git commit -m "Gate 1: Lock E0 calibration and preregistration before main runs"
  ```

### Done Criteria (Gate 1)

Calibrated YAMLs and `preregistration.md` are committed to git; pilot seeds `0, 1` are locked out of all subsequent confirmatory runs.

## Goal 3: Core Protection & Optimizer State Runs (E1 & E7)

**Objective:** Test H1 (protection reduces forgetting), H2 (at matched damage, protection adds no extra savings over naive), and H5 (restoring Task-A optimizer state adds little).

### Commands

```powershell
# Run E1 (Protection vs. Savings) on 5 non-pilot seeds
python run_all.py --skip-download --exp e1 --seeds 2 3 4 5 6

# Run E7 (Optimizer State control) branching from E1 checkpoints
python run_all.py --skip-download --exp e7 --seeds 2 3 4 5 6
```

### Agent Checklist

* [ ] `E1` completed for seeds `2`–`6` across all 3 degradations $\times$ 3 matched damage levels for:
  * [ ] Naive fine-tune (control)
  * [ ] Experience replay (sleep schedule) and mixed-batch replay at equal replay compute
  * [ ] EWC (and SI / top-$k$ weight freezing)
* [ ] Zero-step probe metrics (BN recalibration + frozen linear probe) logged before every relearning branch.
* [ ] `E7` completed for seeds `2`–`6` branching from `E1` checkpoints (fresh optimizer vs. Task-A moments restored vs. Task-B moments carried over).
* [ ] Verified `results/results.csv` has complete paired rows for seeds `2`–`6` with no `NaN` or missing probe/damage columns.

### Done Criteria

All `E1` and `E7` runs for seeds `2`–`6` are logged cleanly in `results/results.csv` with matched damage curves verified.

## Goal 4: Core Structural Trace Runs (E2 & E3) + Adaptive Seed Expansion (Gate 2)

**Objective:** Test H3 (remembered mask with reinitialized values beats random mask of equal sparsity) and H4 (retained LoRA `A` subspace beats fresh and SVD-matched random `A`).

### Commands

```powershell
# Run E2 (Remembered Mask: M1–M5) on 5 non-pilot seeds
python run_all.py --skip-download --exp e2 --seeds 2 3 4 5 6

# Run E3 (Retained Adapter Subspace: R1–R5) on 5 non-pilot seeds
python run_all.py --skip-download --exp e3 --seeds 2 3 4 5 6
```

### Agent Checklist

* [ ] `E2` (`M1`–`M5`) completed for seeds `2`–`6`.
  * [ ] If `M1` (mask + $\theta_0$) fails at CIFAR scale, run `M1b` (step-500 rewind, explicitly flagged as storing weight values) and/or `soft_prior`.
* [ ] `E3` (`R1`–`R5`, frozen pretrained ResNet-18 + rank-8 LoRA, including SVD-matched `R3`) completed for seeds `2`–`6`.
* [ ] Run an interim paired bootstrap 95% CI check via `src/stats.py` across H1–H5.
* [ ] **Adaptive Power Rule:** For any confirmatory contrast whose 95% CI crosses the preregistered threshold (e.g., $1.2\times$), expand that experiment to 10 non-pilot seeds:
  ```powershell
  # Example if E2 or E3 CI is borderline:
  python run_all.py --skip-download --exp e2 --seeds 7 8 9 10 11
  ```
* [ ] Check censoring rates per condition; flag any condition with $>20\%$ censored runs to use Relearning AUC as primary comparison metric.

### Done Criteria (Gate 2)

All confirmatory hypotheses (`H1`–`H5`) have fully powered, paired results in `results/results.csv` with censoring rates audited.

## Goal 5: Statistical Analysis, Figures & Final Test Evaluation

**Objective:** Execute the single held-out test evaluation and generate reproducible statistical tables and publication-ready figures.

### Agent Checklist

* [ ] Confirm all hyperparameters and configs are frozen; execute the single held-out test-set scoring pass.
* [ ] Create analysis scripts / `notebooks/` that read directly from `results/results.csv` and invoke `src/stats.py` to compute:
  * [ ] Paired differences / log speedup ratios with bootstrap 95% CIs (no bare `mean +/- std`).
  * [ ] Holm-corrected $p$-values across the confirmatory set (`H1`–`H5`).
  * [ ] Reach rates and Relearning AUC comparisons for any condition exceeding $20\%$ censoring.
* [ ] Generate the three required core reporting deliverables:
  1. **Savings-vs-Damage Curves:** Leading with naive relearning across all three degradations.
  2. **Zero-Step Probe Recovery Breakdown:** Separating shallow misalignment (BN/readout) from lost representations.
  3. **Cost vs. Speedup Table:** Stored bytes (buffer, masks, adapters) and extra FLOPs vs. speedup over naive relearning.
* [ ] Draft final verdicts for `H0`–`H5` (including null results) using strict ML terminology.

### Done Criteria

Analysis scripts/notebooks run end-to-end without manual edits, and all tables, figures, and hypothesis verdicts are saved cleanly under `results/` and `notebooks/`.

## Goal 6: Conditional Stretch Goals (S1–S4)

**Objective:** Attempt stretch experiments **only** if Goal 5 finishes within schedule; otherwise document them as future work.

### Agent Checklist

* [ ] **S1 (Layer-paced relearning):** Compare uniform LR, $0.1\times$ backbone LR, and LP-FT (5 seeds) measuring Task-B interference and loss spikes.
* [ ] **S2 (Plasticity / Resensitization):** Compare warm restarts and shrink-and-perturb across a 10-task sequence (3 seeds).
* [ ] **S3 (Schedules):** Compare interleaved vs. blocked tasks and spaced replay (3 seeds).
* [ ] **S4 (Small LLM LoRA):** Repeat the `E3` adapter subspace design on a ~0.5B parameter LLM across 2–3 text tasks (GPU-memory permitting).
* [ ] Tag all stretch outputs explicitly as **exploratory** and keep them separate from the confirmatory `H1`–`H5` Holm family.

### Done Criteria

Stretch experiments are either logged under exploratory tags or cleanly deferred to the Future Work section without delaying the core write-up.