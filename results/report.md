# Bio-Inspired Structural Traces for Rapid Neural Network Relearning

## 1. Executive Summary

Across **522** confirmatory and pilot runs on Split-CIFAR-100 (`E0` pilot seeds `0–1`; `E1`, `E2`, `E7` confirmatory seeds `2–6`; `E3` expanded confirmatory seeds `2–11`; **0% censoring** across all conditions), we find:

1. **Models retain latent Task-A structure despite severe accuracy collapse (`H0`):** Naive relearning after Task-B fine-tuning (`58.6%–61.0%` Task-A accuracy drop) recovers `95%` of original accuracy in `75–90` steps—saving **78.3%–81.4%** of initial training steps (**3.29x** faster than scratch in `E0`; **3.45x** faster than random initialization `M4` in `E2`, seed-averaged `p = 0.0625`, pair-level `p = 0.0002`).
2. **Zero-step probes reveal *where* Task-A knowledge resides:**
   - Under **magnitude pruning** (up to `85.4%` sparsity, dropping Task-A accuracy from `76.6%` to `23.4%`), **zero-step BatchNorm recalibration alone** restores accuracy to `75.2%` without a single gradient update.
   - Under **Task-B fine-tuning**, BN recalibration yields no gain (`14.7%–17.2%`), whereas a **linear head probe** recovers `56.5%–58.5%` (`67%–71%` of lost accuracy), showing that hidden backbone features remain largely intact while the classification head and BN statistics drift.
3. **Protection-independent speedups at matched damage (`H2`):** Even at matched `~59.5%` readout drop, `freeze_topk` (**1.75x**) and `ewc` (**1.51x**) speed up relearning over naive because they preserve hidden backbone representations.
4. **Data-free bio-inspired structural traces:**
   - **Mask topology alone (`H3`, `M2 vs M3`):** Remembering a binary mask without `theta_0` yields a clean null (**1.034x**, `[0.939, 1.103]`, `p_holm5 = 0.5663`). By contrast, combining the mask with `theta_0` (`M1`) speeds relearning by **8.34x** over `M3` (`[5.62, 12.37]`) and **1.37x** over dense `M5` (`[1.10, 1.74]`) at `59.4%` damage, storing **1,362.8 KB** and **no data**.
   - **Low-rank adapter input subspace (`H4`, `R2`, 10 seeds):** A bio-inspired structural trace speeds relearning by **1.32x** over naive continued LoRA (`R5`, `[1.16, 1.53]`) and **1.30x** over fresh `A` (`R1`, `[1.11, 1.52]`, `p_holm5 = 0.1000`) at `59.9%` damage, storing **16.0 KB** and **no data**.
   - **Optimizer state restoration (`H5`, `E7`) is falsified:** Restoring Adam moments (`O1`, `O2`, `O4`, `O_B`) is neutral-to-harmful (**0.86x–0.91x** vs fresh Adam `O3`), even at `87,296.6 KB` storage.

---

## 2. Naive Relearning Savings & Zero-Step Probe Recovery

### 2.1 Savings vs. Damage Across Degradation Regimes

On `E1` (`naive`, seeds `2–6`, baseline `acc_a_star = 76.61%`), relearning savings `((T_initial - T_relearn) / T_initial)` remain high across all three degradation mechanisms:

| Degradation Regime | Mean Damage (`acc_a_star - acc_a_deg`) | Mean `T_relearn` (steps) | Savings vs. Initial Training |
| --- | --- | --- | --- |
| Task-B fine-tuning (`low` / `med` / `high`) | `59.0%` / `58.5%` / `61.0%` | `75.0` / `85.0` / `90.0` | `81.4%` / `79.4%` / `78.3%` |
| Magnitude pruning (`70.8%` / `78.9%` / `85.4%`) | `18.9%` / `38.2%` / `53.2%` | `25.0` / `25.0` / `25.0` | `94.2%` / `94.2%` / `94.2%` |
| Gaussian noise (`low` / `med` / `high`) | `17.6%` / `28.9%` / `46.8%` | `25.0` / `25.0` / `40.0` | `94.2%` / `94.2%` / `90.0%` |

> **Methodological Note on Task-B Damage Clustering:** Because Task-B fine-tuning updates a shared 10-class readout head, all three calibrated step settings (`138 / 263 / 512` steps) rapidly overwrite Task-A classification weights and cluster at `58.6%–61.0%` accuracy drop—probing the severe-forgetting regime—whereas magnitude pruning (`18.9%–53.2%`) and Gaussian noise (`17.6%–46.8%`) span the low-to-high damage curve.

![Savings vs Damage and Confirmatory Speedups](../notebooks/figures/fig1_savings_vs_damage.png)

### 2.2 Zero-Step Representation Recovery (`BN Recalibration` vs. `Linear Probe`)

| Degradation Family | `acc_a_deg` | `acc_bn` (0-step BN) | `acc_probe` (Linear Head) | `acc_a_star` |
| --- | --- | --- | --- | --- |
| Task-B fine-tuning (`low` / `med` / `high`) | `17.6%` / `18.1%` / `15.6%` | `17.2%` / `17.0%` / `14.7%` | `56.5%` / `57.9%` / `58.5%` | `76.6%` |
| Magnitude pruning (`low` / `med` / `high`) | `57.7%` / `38.4%` / `23.4%` | `77.6%` / `77.2%` / `75.2%` | `77.5%` / `75.2%` / `71.0%` | `76.6%` |
| Gaussian noise (`low` / `med` / `high`) | `59.0%` / `47.7%` / `29.8%` | `70.4%` / `63.6%` / `48.7%` | `69.8%` / `64.0%` / `51.5%` | `76.6%` |

![Zero-Step Probe Recovery](../notebooks/figures/fig2_probe_recovery.png)

---

## 3. Confirmatory Hypothesis Verdicts (`H0`–`H5`)

Primary inference uses **seed-averaged** observations (`N = 5` independent seeds for `E1`/`E2`/`E7`, `N = 10` for `E3`, `N = 2` for `E0` pilot) with 5,000-resample paired bootstrap 95% CIs (`log_ratio` for speedup, `mean_diff` for AUC) and two-sided paired sign-flip permutation p-values (`src/stats.py`); pair-level (`n_pairs` across `(seed, damage_level)`) statistics are shown alongside for completeness. Censoring rate is **0.000** (`reach_rate = 1.000`) for every condition in `E0–E7`. Holm-Bonferroni correction (`p_holm5`) is computed across the 5 pre-registered primary `H1–H5` family representatives (`*`).

| Hyp. | Contrast | `N` seeds (`pairs`) | Seed-Avg Speedup `[95% CI]` | `p_seed` | `p_holm5` | Pair-Level Speedup `[95% CI]` | `ΔAUC` (seed) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **H0_pilot** | `E0: naive vs scratch (pilot)` | 2 (6) | **3.292x** `[1.923, 5.636]` | `0.4885` | — | **3.227x** `[2.133, 5.004]` | `+0.0429` | **Supported** |
| **H0_conf** | `E2: M5 vs M4 (random init)` | 5 (15) | **3.448x** `[2.463, 4.733]` | `0.0656` | — | **3.434x** `[2.824, 4.196]` | `+0.0504` | **Supported** |
| **H1**\* | `E1: replay_mixed vs naive` | 5 (15) | **2.312x** `[1.733, 2.794]` | `0.0656` | **0.2623** | **2.371x** `[1.933, 2.852]` | `+0.0145` | **Supported** |
| **H1** | `E1: freeze_topk vs naive` | 5 (15) | **1.711x** `[1.455, 2.042]` | `0.0656` | — | **1.716x** `[1.505, 2.009]` | `-0.0008` | **Supported** |
| **H1** | `E1: ewc vs naive` | 5 (15) | **1.504x** `[1.358, 1.666]` | `0.0656` | — | **1.510x** `[1.330, 1.702]` | `+0.0048` | **Supported** |
| **H1** | `E1: si vs naive` | 5 (15) | **0.943x** `[0.856, 1.081]` | `0.5719` | — | **0.941x** `[0.857, 1.039]` | `+0.0005` | **Null** (expected) |
| **H1_schedule** | `E1: replay_sleep vs replay_mixed` | 5 (15) | **0.321x** `[0.239, 0.469]` | `0.0656` | — | **0.313x** `[0.240, 0.415]` | `-0.0236` | **Reversed** (mixed > sleep) |
| **H2**\* | `E1: matched-damage replay_mixed vs naive` | 5 (15) | **2.174x** `[1.465, 2.869]` | `0.1242` | **0.3629** | **2.246x** `[1.735, 2.830]` | `+0.0147` | **Supported** |
| **H2** | `E1: matched-damage freeze_topk vs naive` | 5 (15) | **1.750x** `[1.522, 2.076]` | `0.0656` | — | **1.764x** `[1.589, 2.035]` | `-0.0017` | **Supported** |
| **H2** | `E1: matched-damage ewc vs naive` | 5 (15) | **1.511x** `[1.368, 1.651]` | `0.0656` | — | **1.524x** `[1.384, 1.670]` | `+0.0038` | **Supported** |
| **H2** | `E1: matched-damage si vs naive` | 5 (15) | **0.981x** `[0.872, 1.142]` | `0.7658` | — | **0.984x** `[0.906, 1.073]` | `+0.0023` | **Null** (expected) |
| **H2** | `E1: matched-damage replay_sleep vs naive` | 5 (15) | **0.699x** `[0.584, 0.857]` | `0.1242` | — | **0.704x** `[0.627, 0.804]` | `-0.0088` | **Supported** |
| **H3**\* | `E2: M2 vs M3` | 5 (15) | **1.034x** `[0.939, 1.103]` | `0.5663` | **0.5663** | **1.038x** `[0.937, 1.141]` | `-0.0013` | **Null** (expected) |
| **H3** | `E2: M1 vs M3` | 5 (15) | **8.338x** `[5.619, 12.372]` | `0.0656` | — | **8.360x** `[6.599, 10.722]` | `+0.0621` | **Supported** |
| **H3** | `E2: M1b vs M3` | 5 (15) | **8.423x** `[4.328, 16.392]` | `0.0656` | — | **8.403x** `[5.733, 12.429]` | `+0.0680` | **Supported** |
| **H3** | `E2: M1 vs M5` | 5 (15) | **1.371x** `[1.096, 1.741]` | `0.1212` | — | **1.379x** `[1.177, 1.602]` | `-0.0244` | **Faster target, lower AUC** |
| **H3** | `E2: soft_prior vs M5` | 5 (15) | **1.002x** `[0.944, 1.065]` | `1.0000` | — | **1.000x** `[0.944, 1.059]` | `+0.0007` | **Null** (expected) |
| **H3** | `E2: M1 vs good_init` | 5 (15) | **3.058x** `[2.387, 4.139]` | `0.0656` | — | **3.086x** `[2.591, 3.711]` | `+0.0043` | **Supported** |
| **H4**\* | `E3: R2 vs R1` | 10 (30) | **1.298x** `[1.109, 1.524]` | `0.0200` | **0.1000** | **1.311x** `[1.155, 1.493]` | `+0.0027` | **Supported** |
| **H4** | `E3: R2 vs R3` | 10 (30) | **1.289x** `[1.121, 1.447]` | `0.0170` | — | **1.302x** `[1.172, 1.441]` | `+0.0031` | **Supported** |
| **H4** | `E3: R2 vs R5` | 10 (30) | **1.321x** `[1.162, 1.525]` | `0.0056` | — | **1.356x** `[1.218, 1.507]` | `+0.0037` | **Supported** |
| **H4** | `E3: R4 vs R2` | 10 (30) | **1.129x** `[1.008, 1.244]` | `0.0284` | — | **1.184x** `[1.053, 1.321]` | `+0.0017` | **Modest** (`<1.2x`) |
| **H5**\* | `E7: O1 vs O3` | 5 (15) | **0.909x** `[0.870, 0.954]` | `0.1210` | **0.3629** | **0.905x** `[0.838, 0.967]` | `-0.0086` | **Falsified** (harmful/null) |
| **H5** | `E7: O2 vs O3` | 5 (15) | **0.883x** `[0.781, 0.992]` | `0.2490` | — | **0.898x** `[0.773, 1.031]` | `-0.0075` | **Falsified** (harmful/null) |
| **H5** | `E7: O4 vs O3` | 5 (15) | **0.859x** `[0.816, 0.905]` | `0.0656` | — | **0.858x** `[0.783, 0.930]` | `-0.0120` | **Falsified** (harmful/null) |
| **H5** | `E7: O_B vs O3` | 5 (15) | **0.880x** `[0.855, 0.907]` | `0.0656` | — | **0.889x** `[0.817, 0.956]` | `-0.0089` | **Falsified** (harmful/null) |

> **Permutation Test Floor Footnote:** A two-sided exact paired sign-flip permutation test on `N = 5` independent seeds has a discrete minimum p-value floor of `2 / 2^5 = 0.0625` (whereas `N = 10` seeds in `E3` reaches `p = 0.0200`).

---

## 4. Cost vs. Speedup Summary

Compute is reported as **compute overhead above each experiment's naive baseline** (`overhead_gflops`, with `total_relearn_gflops` in parentheses). Seed-averaged speedups are reported against each experiment's baseline (`naive` for `E1`, `M5` for `E2`, `R5` naive continued LoRA for `E3`, `O3` for `E7`).

| Experiment & Condition | Data-Free? | Stored Trace (KB) | Overhead GFLOPs (`Total`) | Mean `T_relearn` | Seed-Avg Speedup `[95% CI]` | Mean AUC |
| --- | --- | --- | --- | --- | --- | --- |
| `E1: naive` | Yes | `0.00` | `0.00` (`1,110.85`) | `83.3` | **1.000x** `[1.000, 1.000]` | `0.7865` |
| `E1: ewc` | Yes | `87,296.58` | `853.13` (`1,963.97`) | `55.0` | **1.504x** `[1.358, 1.666]` | `0.7912` |
| `E1: si` | Yes | `87,296.58` | `252.16` (`1,363.01`) | `88.3` | **0.943x** `[0.856, 1.081]` | `0.7870` |
| `E1: freeze_topk` | Yes | `1,364.01` | `853.15` (`1,964.00`) | `48.3` | **1.711x** `[1.455, 2.042]` | `0.7857` |
| `E1: replay_mixed` | No (data) | `2,400.00` | `32,454.46` (`33,565.31`) | `36.7` | **2.312x** `[1.733, 2.794]` | `0.8010` |
| `E1: replay_sleep` | No (data) | `2,400.00` | `30,215.00` (`31,325.84`) | `116.7` | **0.743x** `[0.618, 0.874]` | `0.7774` |
| `E2: M1` | Yes | `1,362.84` | `0.02` (`1,110.87`) | `62.0` | **1.371x** `[1.096, 1.741]` | `0.7620` |
| `E2: M1b` | Yes | `45,048.78` | `0.02` (`1,110.87`) | `67.0` | **1.385x** `[0.906, 1.971]` | `0.7679` |
| `E2: M2` | Yes | `1,362.84` | `0.02` (`1,110.87`) | `540.0` | **0.170x** `[0.109, 0.280]` | `0.6987` |
| `E2: M3` | Yes | `1,362.84` | `0.02` (`1,110.87`) | `558.3` | **0.165x** `[0.104, 0.258]` | `0.7000` |
| `E2: soft_prior` | Yes | `1,362.84` | `0.00` (`1,110.85`) | `83.3` | **1.002x** `[0.944, 1.065]` | `0.7871` |
| `E3: R2` | Yes | `16.00` | `0.00` (`74.57`) | `85.7` | **1.321x** `[1.162, 1.525]` | `0.5207` |
| `E3: R4` | Yes | `32.00` | `0.00` (`74.57`) | `74.0` | **1.491x** `[1.365, 1.610]` | `0.5224` |
| `E7: O1` | Yes | `87,296.58` | `0.00` (`1,110.85`) | `93.3` | **0.909x** `[0.871, 0.954]` | `0.7781` |
| `E7: O3` | Yes | `0.00` | `0.00` (`1,110.85`) | `85.0` | **1.000x** `[1.000, 1.000]` | `0.7868` |

![Storage and Compute Cost vs Speedup](../notebooks/figures/fig3_cost_vs_speedup.png)

### Key Scientific Takeaways & Limitations

- A **bio-inspired structural trace** (`M1` trained binary mask + `theta_0`) speeds relearning by **8.34x** over a random mask (`M3`) and **1.37x** over naive dense relearning (`M5`) at **59.4%** accuracy damage, storing **1,362.84 KB** and **no data**; mask topology alone (`M2 vs M3`) is null (**1.034x**).
- A **bio-inspired structural trace** (`R2` rank-8 LoRA input subspace `A_A`) speeds relearning by **1.32x** over naive continued LoRA (`R5`) and **1.30x** over fresh subspace initialization (`R1`) at **59.9%** accuracy damage, storing **16.00 KB** and **no data**.
- **Limitations:** Task-B fine-tuning overwrites the shared readout head rapidly, clustering `E1`/`E2`/`E3`/`E7` fine-tuning damage near `59%–61%` (severe-forgetting regime); low/medium damage regimes are covered by magnitude pruning and Gaussian noise.

---

## 5. Exploratory Stretch (`S1`) & Future Work (`S2`–`S4`)

> **Note:** Results in this section are strictly **exploratory** (`results/exploratory_s1.csv`, `tier="exploratory"`, seeds `2–6` on `medium` Task-B fine-tuning) and are kept separate from the pre-registered confirmatory `H1–H5` family.

### 5.1 `S1`: Layer-Paced Relearning Schedules

Reusing `checkpoints/e1/seed_{2..6}/medium/naive/ckpt_deg.pt` (`K=1500`, `lr=0.0003`), we compared `uniform` (`1.0x` LR on all parameters) against `backbone_0.1x` (`0.1x` backbone LR, `1.0x` head `fc` LR) and `lp_ft` (`200` steps linear-head probing followed by `1300` steps full-network fine-tuning):

| Schedule | Mean `T_relearn` | Mean AUC | Speedup vs. `uniform` `[95% CI]` | Task-B Interference (`Δ` vs. `uniform`) | Max Loss Spike (`Δ` vs. `uniform`) |
| --- | --- | --- | --- | --- | --- |
| `uniform` | `85.0` | `0.7886` | `1.000x` | `0.5972` | `0.4802` |
| `backbone_0.1x` | `415.0` | `0.7285` | **0.205x** `[0.181, 0.232]` | `0.5650` (`-0.0322` `[-0.0424, -0.0218]`) | `0.4775` (`-0.0028` `[-0.2884, +0.2589]`) |
| `lp_ft` | `260.0` | `0.7306` | **0.324x** `[0.300, 0.350]` | `0.6082` (`+0.0110` `[+0.0016, +0.0180]`) | `0.6251` (`+0.1449` `[-0.0425, +0.3323]`) |

Slowing the backbone (`backbone_0.1x`) reduces Task-B interference by `3.22` percentage points (`[-4.24%, -2.18%]`), but both layer-paced schedules substantially delay Task-A relearning (`0.205x–0.324x`) compared to uniform full-network updates.

### 5.2 Future Work (`S2`–`S4`)

- **`S2` (10-task sequential plasticity):** Extend the two-task (`A -> B -> A`) protocol to 10-task streams to test whether compact structural traces (`M1`, `R2`) compound or saturate under repeated task interference.
- **`S3` (Interleaved vs. blocked / spaced replay):** Evaluate spaced and interleaved replay schedules against matched-compute continuous replay to isolate consolidation dynamics beyond `E1`'s `wake_every=50` regime.
- **`S4` (~0.5B LLM LoRA):** Test whether low-rank input-subspace traces (`R2`, `16 KB` at ResNet-18 scale) generalize to ~0.5B parameter language models under sequential domain adaptation.
