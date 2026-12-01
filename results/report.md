# Bio-Inspired Structural Traces for Rapid Neural Network Relearning

## 1. Executive Summary

Across **522** experimental runs on Split-CIFAR-100 (`E0` pilot seeds `0–1`; `E1`, `E2`, `E7` confirmatory seeds `2–6`; `E3` expanded confirmatory seeds `2–11`, **0% censoring** across all conditions), we find that:

1. **Models retain latent Task-A structure even after severe accuracy collapse (`H0`):** Naive relearning after Task-B fine-tuning (`58.6%–61.0%` Task-A accuracy drop) recovers `95%` of original accuracy in `75–90` steps—saving **78.3%–81.4%** of initial training steps (`3.23x` faster than scratch in `E0`; `3.43x` faster than random initialization `M4` in `E2`, `p = 0.0002`).
2. **Zero-step probes reveal *where* Task-A knowledge resides:**
   - Under **magnitude pruning** (up to `85.4%` sparsity, dropping Task-A accuracy from `76.6%` to `23.4%`), **zero-step BatchNorm recalibration alone** restores accuracy to `75.2%` (`97.3%` of lost accuracy) without a single gradient update.
   - Under **Task-B fine-tuning**, BN recalibration yields no gain (`17.2%` vs `17.6%` degraded), but a **linear head probe** recovers `56.5%–58.5%` (`67%–71%` of lost accuracy), showing that backbone representations remain largely intact while the classification head and BN statistics drift.
3. **Data-free bio-inspired structural traces accelerate relearning:**
   - **Trained binary subnetwork mask (`M1`, E2):** A bio-inspired structural trace speeds relearning by **8.36x** over a random mask (`M3`, 95% CI `[6.60, 10.72]`, `p_holm = 0.0010`) and **1.38x** over unmasked dense relearning (`M5`, `[1.18, 1.60]`, `p = 0.0072`) at `59.4%` mean accuracy damage, storing **1,362.8 KB** (`1.33 MB`) and **no data**. An untrained mask (`M2 vs M3`) yields a null effect (**1.04x**, `[0.94, 1.14]`, `p = 0.607`).
   - **Low-rank adapter input subspace (`R2`, E3, 10 seeds):** A bio-inspired structural trace speeds relearning by **1.36x** over unmasked LoRA (`R5`, `[1.22, 1.51]`, `p = 0.0002`) and **1.31x** over fresh `A` initialization (`R1`, `[1.16, 1.49]`, `p_holm = 0.0012`) at `59.9%` mean accuracy damage, storing **16.0 KB** and **no data**.
   - **Optimizer state restoration (`H5`, E7) is falsified:** Restoring Adam moments (`O1`, `O2`, `O4`, `O_B`) is neutral-to-harmful (**0.86x–0.91x** vs fresh Adam `O3`), even at `87,296.6 KB` (`85.3 MB`) storage.

---

## 2. Naive Relearning Savings & Zero-Step Probe Recovery

### 2.1 Savings vs. Damage Across Degradation Regimes

On `E1` (`naive`, seeds `2–6`, baseline `acc_a_star = 76.61%`), relearning savings `((T_initial - T_relearn) / T_initial)` remain high across all three degradation mechanisms:

| Degradation Regime | Mean Damage (`acc_a_star - acc_a_deg`) | Mean `T_relearn` (steps) | Savings vs. Initial Training |
| --- | --- | --- | --- |
| Task-B fine-tuning (`low` / `med` / `high`) | `59.0%` / `58.6%` / `61.0%` | `75.0` / `85.0` / `90.0` | `81.4%` / `79.4%` / `78.3%` |
| Magnitude pruning (`70.8%` / `78.9%` / `85.4%`) | `18.9%` / `38.2%` / `53.2%` | `25.0` / `25.0` / `25.0` | `94.2%` / `94.2%` / `94.2%` |
| Gaussian noise (`low` / `med` / `high`) | `17.6%` / `28.9%` / `46.8%` | `25.0` / `25.0` / `40.0` | `94.2%` / `94.2%` / `90.0%` |

![Savings vs Damage and Confirmatory Speedups](../notebooks/figures/fig1_savings_vs_damage.png)

### 2.2 Zero-Step Representation Recovery (`BN Recalibration` vs. `Linear Probe`)

| Degradation Family | `acc_a_deg` | `acc_bn` (0-step BN) | `acc_probe` (Linear Head) | `acc_a_star` |
| --- | --- | --- | --- | --- |
| Task-B fine-tuning (`low` / `med` / `high`) | `17.6%` / `18.1%` / `15.6%` | `17.2%` / `17.0%` / `14.7%` | `56.5%` / `57.9%` / `58.5%` | `76.6%` |
| Magnitude pruning (`low` / `med` / `high`) | `57.7%` / `38.4%` / `23.4%` | `77.6%` / `77.2%` / `75.2%` | `77.5%` / `75.2%` / `71.0%` | `76.6%` |
| Gaussian noise (`low` / `med` / `high`) | `59.0%` / `47.7%` / `29.8%` | `70.4%` / `63.6%` / `48.7%` | `69.9%` / `64.0%` / `51.5%` | `76.6%` |

![Zero-Step Probe Recovery](../notebooks/figures/fig2_probe_recovery.png)

---

## 3. Confirmatory Hypothesis Verdicts (`H0`–`H5`)

All tests use paired `(seed, damage_level)` observations with 5,000-resample paired bootstrap 95% CIs (`log_ratio` for speedup, `mean_diff` for AUC) and two-sided paired sign-flip permutation p-values (`src/stats.py`). Censoring rate is **0.000** (`reach_rate = 1.000`) for every condition in `E0–E7`. Holm-Bonferroni correction (`p_holm5`) is applied across the 5 pre-registered primary `H1–H5` contrasts.

| Hyp. | Contrast | `n` (seeds) | Speedup `[95% CI]` (pairs) | Speedup `[95% CI]` (seed-avg) | `p_raw` | `p_holm5` | `ΔAUC` | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **H0** | `E0: naive vs scratch` (pilot) | 6 (2) | **3.227x** `[2.133, 5.004]` | **3.292x** `[1.923, 5.636]` | `0.0326` | — | `+0.0429` | **Supported** |
| **H0** | `E2: M5 vs M4` (random init) | 15 (5) | **3.434x** `[2.824, 4.196]` | **3.448x** `[2.463, 4.733]` | `0.0002` | — | `+0.0504` | **Supported** |
| **H1\*** | `E1: replay_mixed vs naive` | 15 (5) | **2.371x** `[1.933, 2.852]` | **2.312x** `[1.733, 2.794]` | `0.0002` | **0.0010** | `+0.0145` | **Supported** (`>1.2x`) |
| **H1** | `E1: freeze_topk vs naive` | 15 (5) | **1.716x** `[1.505, 2.009]` | **1.711x** `[1.455, 2.042]` | `0.0002` | — | `-0.0008` | **Supported** (`>1.2x`) |
| **H1** | `E1: ewc vs naive` | 15 (5) | **1.510x** `[1.330, 1.702]` | **1.504x** `[1.358, 1.666]` | `0.0004` | — | `+0.0048` | **Supported** (`>1.2x`) |
| **H1** | `E1: si vs naive` | 15 (5) | **0.941x** `[0.857, 1.039]` | **0.943x** `[0.856, 1.081]` | `0.4565` | — | `+0.0005` | **Null** |
| **H2\*** | `E1: replay_sleep vs replay_mixed` | 15 (5) | **0.313x** `[0.240, 0.415]` | **0.321x** `[0.239, 0.469]` | `0.0002` | **0.0010** | `-0.0236` | **Reversed** (mixed > sleep) |
| **H3\*** | `E2: M1 vs M3` (mask vs random) | 15 (5) | **8.360x** `[6.599, 10.722]` | **8.338x** `[5.619, 12.373]` | `0.0002` | **0.0010** | `+0.0621` | **Supported** (`>1.2x`) |
| **H3** | `E2: M1b vs M3` (LTH vs random) | 15 (5) | **8.403x** `[5.733, 12.429]` | **8.423x** `[4.328, 16.392]` | `0.0002` | — | `+0.0680` | **Supported** (`>1.2x`) |
| **H3** | `E2: M2 vs M3` (untrained vs random) | 15 (5) | **1.038x** `[0.937, 1.141]` | **1.034x** `[0.939, 1.103]` | `0.6071` | — | `-0.0013` | **Null** (specificity verified) |
| **H3** | `E2: M1 vs M5` (mask vs dense) | 15 (5) | **1.379x** `[1.177, 1.602]` | **1.371x** `[1.096, 1.741]` | `0.0072` | — | `-0.0244` | **Faster target, lower AUC** |
| **H3** | `E2: soft_prior vs M5` | 15 (5) | **1.000x** `[0.944, 1.059]` | **1.002x** `[0.944, 1.065]` | `1.0000` | — | `+0.0007` | **Null** |
| **H3** | `E2: M1 vs good_init` | 15 (5) | **3.086x** `[2.591, 3.711]` | **3.058x** `[2.387, 4.139]` | `0.0002` | — | `+0.0043` | **Supported** (`>1.2x`) |
| **H4\*** | `E3: R2 vs R1` (`A_A` vs fresh `A`) | 30 (10) | **1.311x** `[1.155, 1.493]` | **1.298x** `[1.109, 1.524]` | `0.0006` | **0.0012** | `+0.0027` | **Significant** (`p_holm=0.0012`) |
| **H4** | `E3: R2 vs R3` (`A_A` vs random `A`) | 30 (10) | **1.302x** `[1.172, 1.441]` | **1.289x** `[1.121, 1.447]` | `0.0010` | — | `+0.0031` | **Significant** |
| **H4** | `E3: R2 vs R5` (`A_A` vs unmasked) | 30 (10) | **1.356x** `[1.218, 1.507]` | **1.321x** `[1.162, 1.525]` | `0.0002` | — | `+0.0037` | **Supported** (`>1.2x`) |
| **H4** | `E3: R4 vs R2` (`A_A+B_A` vs `A_A`) | 30 (10) | **1.184x** `[1.053, 1.321]` | **1.129x** `[1.008, 1.244]` | `0.0182` | — | `+0.0017` | **Modest** (`<1.2x`) |
| **H5\*** | `E7: O1 vs O3` (full Adam vs fresh) | 15 (5) | **0.905x** `[0.838, 0.967]` | **0.909x** `[0.871, 0.954]` | `0.0614` | **0.0614** | `-0.0086` | **Falsified** (harmful) |
| **H5** | `E7: O2 vs O3` (2nd moment) | 15 (5) | **0.898x** `[0.773, 1.031]` | **0.883x** `[0.781, 0.992]` | `0.2172` | — | `-0.0075` | **Falsified** |
| **H5** | `E7: O4 vs O3` (1st moment) | 15 (5) | **0.858x** `[0.783, 0.930]` | **0.859x** `[0.816, 0.905]` | `0.0154` | — | `-0.0120` | **Falsified** (harmful) |
| **H5** | `E7: O_B vs O3` (Task-B Adam) | 15 (5) | **0.889x** `[0.817, 0.956]` | **0.880x** `[0.855, 0.907]` | `0.0286` | — | `-0.0089` | **Falsified** (harmful) |

\* Primary family representatives included in the 5-test Holm-Bonferroni correction.

### 3.1 Matched-Damage Control (`H2`, E1)

Interpolating each seed's `naive` `T_relearn` and `AUC` at each protection method's observed damage (`acc_a_star - acc_a_deg`) confirms that `replay_mixed` (`mean_damage = 40.9%` vs `naive` `59.5%`) still accelerates relearning by **2.246x** `[1.735, 2.830]` (`p = 0.0006`, `ΔAUC = +0.0147`), while `freeze_topk` (**1.765x**, `[1.589, 2.035]`, `p = 0.0002`) and `ewc` (**1.524x**, `[1.384, 1.670]`, `p = 0.0004`) provide genuine protection-independent speedups at matched `59.4%–59.9%` damage. `replay_sleep` remains slower (**0.704x**, `[0.627, 0.804]`, `p = 0.0016`) at matched damage and matched replay FLOPs.

---

## 4. Cost vs. Speedup Summary

| Experiment & Condition | Data-Free? | Stored Trace (KB) | Extra Compute (GFLOPs) | Mean `T_relearn` | Speedup vs. Baseline `[95% CI]` | Mean AUC |
| --- | --- | --- | --- | --- | --- | --- |
| `E1: replay_mixed` | No (data) | `2,400.0` | `33,565.3` | `36.7` | **2.371x** `[1.933, 2.852]` | `0.8010` |
| `E1: freeze_topk` | Yes | `1,364.0` | `1,964.0` | `48.3` | **1.716x** `[1.505, 2.009]` | `0.7857` |
| `E1: ewc` | Yes | `87,296.6` | `1,964.0` | `55.0` | **1.510x** `[1.330, 1.702]` | `0.7912` |
| `E1: si` | Yes | `87,296.6` | `1,363.0` | `88.3` | **0.941x** `[0.857, 1.039]` | `0.7870` |
| `E1: replay_sleep` | No (data) | `2,400.0` | `31,325.8` | `116.7` | **0.743x** `[0.646, 0.862]` | `0.7774` |
| `E2: M1` (trained mask) | Yes | `1,362.8` | `1,110.9` | `62.0` | **1.379x** `[1.177, 1.602]` (vs `M5`) | `0.7620` |
| `E2: M1b` (LTH rewind) | Yes | `45,048.8` | `1,110.9` | `67.0` | **1.386x** `[1.095, 1.740]` (vs `M5`) | `0.7679` |
| `E2: M2` (untrained mask) | Yes | `1,362.8` | `1,110.9` | `540.0` | **0.171x** `[0.129, 0.227]` (vs `M5`) | `0.6987` |
| `E3: R2` (saved `A_A`) | Yes | `16.0` | `74.6` | `85.7` | **1.356x** `[1.218, 1.507]` (vs `R5`) | `0.5207` |
| `E3: R4` (saved `A_A+B_A`) | Yes | `32.0` | `74.6` | `74.0` | **1.606x** `[1.406, 1.838]` (vs `R5`) | `0.5224` |
| `E7: O1` (full Adam) | Yes | `87,296.6` | `1,110.9` | `93.3` | **0.905x** `[0.838, 0.967]` (vs `O3`) | `0.7781` |

![Storage and Compute Cost vs Speedup](../notebooks/figures/fig3_cost_vs_speedup.png)

### Key Scientific Takeaways

- A **bio-inspired structural trace** (`M1` trained binary mask) speeds relearning by **8.36x** over a random mask (`M3`) and **1.38x** over unmasked naive relearning (`M5`) at **59.4%** accuracy damage, storing **1,362.8 KB** and **no data**.
- A **bio-inspired structural trace** (`R2` rank-8 LoRA input subspace `A_A`) speeds relearning by **1.36x** over unmasked LoRA relearning (`R5`) and **1.31x** over fresh subspace initialization (`R1`) at **59.9%** accuracy damage, storing **16.0 KB** and **no data**.
- Storing stale optimizer moments (`E7`) does **not** accelerate relearning, whereas keeping a compact, data-free structural trace (mask or low-rank input projection) reliably preserves Task-A's relearning trajectory.

---

## 5. Exploratory Stretch (`S1`) & Future Work (`S2`–`S4`)

> **Note:** Results in this section are strictly **exploratory** (`results/exploratory_s1.csv`, `tier="exploratory"`, seeds `2–6` on `medium` Task-B fine-tuning) and are kept separate from the pre-registered confirmatory `H1–H5` family.

### 5.1 `S1`: Layer-Paced Relearning Schedules

Reusing `checkpoints/e1/seed_{2..6}/medium/naive/ckpt_deg.pt` (`K=1500`, `lr=0.0003`), we compared `uniform` (`1.0x` LR on all parameters) against `backbone_0.1x` (`0.1x` backbone LR, `1.0x` head `fc` LR) and `lp_ft` (`200` steps linear-head probing followed by `1300` steps full-network fine-tuning):

| Schedule | Mean `T_relearn` | Mean AUC | Speedup vs. `uniform` `[95% CI]` | Task-B Interference (`Δ` vs. `uniform`) | Max Loss Spike (`Δ` vs. `uniform`) |
| --- | --- | --- | --- | --- | --- |
| `uniform` | `85.0` | `0.7886` | `1.000x` | `0.5972` | `0.4802` |
| `backbone_0.1x` | `415.0` | `0.7285` | **0.205x** `[0.181, 0.232]` | `0.5650` (**`-0.0322`** `[-0.0424, -0.0218]`) | `0.4775` (`-0.0028` `[-0.288, +0.259]`) |
| `lp_ft` | `260.0` | `0.7306` | **0.324x** `[0.300, 0.350]` | `0.6082` (**`+0.0110`** `[+0.0016, +0.0180]`) | `0.6251` (`+0.1449` `[-0.042, +0.332]`) |

Slowing the backbone (`backbone_0.1x`) reduces Task-B interference by `3.22` percentage points (`[-4.24%, -2.18%]`), but both layer-paced schedules substantially delay Task-A relearning (`0.205x–0.324x`) compared to uniform full-network updates.

### 5.2 Future Work (`S2`–`S4`)

- **`S2` (10-task sequential plasticity):** Extend the two-task (`A -> B -> A`) protocol to 10-task streams to test whether compact structural traces (`M1`, `R2`) compound or saturate under repeated task interference.
- **`S3` (Interleaved vs. blocked / spaced replay):** Evaluate spaced and interleaved replay schedules against matched-compute continuous replay to isolate consolidation dynamics beyond `E1`'s `wake_every=50` regime.
- **`S4` (~0.5B LLM LoRA):** Test whether low-rank input-subspace traces (`R2`, `16 KB` at ResNet-18 scale) generalize to ~0.5B parameter language models under sequential domain adaptation.

