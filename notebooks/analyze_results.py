"""Goal 5: Statistical analysis and figure generation for bio-inspired structural trace experiments."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import probe_recovery
from src.stats import (
    censoring_summary,
    holm_correction,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)


def _paired_contrast(
    df: pd.DataFrame,
    exp: str,
    cond_method: str,
    cond_base: str,
    dmg_filter: list[str] | None = None,
    *,
    hypothesis: str,
    label: str,
    is_primary: bool = False,
) -> dict:
    """Compute paired (seed, damage_level) and seed-level bootstrap CIs and permutation p-values."""
    sub = df[df["exp"] == exp].copy()
    if dmg_filter is not None:
        sub = sub[sub["damage_level"].isin(dmg_filter)]

    a = sub[sub["condition"] == cond_method].sort_values(["seed", "damage_level"])
    b = sub[sub["condition"] == cond_base].sort_values(["seed", "damage_level"])
    if list(zip(a["seed"], a["damage_level"])) != list(zip(b["seed"], b["damage_level"])):
        raise ValueError(f"Misaligned paired rows for {label}")

    ci_spd = paired_bootstrap_ci(
        b["T_relearn"].to_numpy(), a["T_relearn"].to_numpy(), stat_fn="log_ratio", n_boot=5000, seed=0
    )
    p_spd = paired_permutation_pvalue(
        b["T_relearn"].to_numpy(), a["T_relearn"].to_numpy(), n_perm=5000, seed=0
    )
    ci_auc = paired_bootstrap_ci(
        a["auc"].to_numpy(), b["auc"].to_numpy(), stat_fn="mean_diff", n_boot=5000, seed=0
    )
    p_auc = paired_permutation_pvalue(
        a["auc"].to_numpy(), b["auc"].to_numpy(), n_perm=5000, seed=0
    )
    ci_deg = paired_bootstrap_ci(
        a["acc_a_deg"].to_numpy(), b["acc_a_deg"].to_numpy(), stat_fn="mean_diff", n_boot=5000, seed=0
    )

    # Seed-level averaged paired CIs (one observation per seed)
    a_seed = a.groupby("seed")[["T_relearn", "auc", "acc_a_deg"]].mean()
    b_seed = b.groupby("seed")[["T_relearn", "auc", "acc_a_deg"]].mean()
    ci_spd_seed = paired_bootstrap_ci(
        b_seed["T_relearn"].to_numpy(), a_seed["T_relearn"].to_numpy(), stat_fn="log_ratio", n_boot=5000, seed=0
    )
    p_spd_seed = paired_permutation_pvalue(
        b_seed["T_relearn"].to_numpy(), a_seed["T_relearn"].to_numpy(), n_perm=5000, seed=0
    )
    ci_auc_seed = paired_bootstrap_ci(
        a_seed["auc"].to_numpy(), b_seed["auc"].to_numpy(), stat_fn="mean_diff", n_boot=5000, seed=0
    )

    cs_a = censoring_summary(a["reached"].tolist())
    cs_b = censoring_summary(b["reached"].tolist())

    return {
        "hypothesis": hypothesis,
        "label": label,
        "exp": exp,
        "method": cond_method,
        "comparator": cond_base,
        "is_primary": is_primary,
        "n_pairs": int(len(a)),
        "n_seeds": int(len(a_seed)),
        "speedup_est": ci_spd["estimate"],
        "speedup_ci_low": ci_spd["ci_low"],
        "speedup_ci_high": ci_spd["ci_high"],
        "p_speedup": p_spd,
        "speedup_seed_est": ci_spd_seed["estimate"],
        "speedup_seed_ci_low": ci_spd_seed["ci_low"],
        "speedup_seed_ci_high": ci_spd_seed["ci_high"],
        "p_speedup_seed": p_spd_seed,
        "auc_diff_est": ci_auc["estimate"],
        "auc_diff_ci_low": ci_auc["ci_low"],
        "auc_diff_ci_high": ci_auc["ci_high"],
        "p_auc": p_auc,
        "auc_diff_seed_est": ci_auc_seed["estimate"],
        "deg_diff_est": ci_deg["estimate"],
        "deg_diff_ci_low": ci_deg["ci_low"],
        "deg_diff_ci_high": ci_deg["ci_high"],
        "censored_method": cs_a["censored_rate"],
        "censored_comparator": cs_b["censored_rate"],
    }


def _matched_damage_analysis(df: pd.DataFrame) -> list[dict]:
    """H2 matched-damage test: interpolate naive T_relearn and AUC at each method's observed damage."""
    e1 = df[(df["exp"] == "e1") & (df["damage_level"].isin(["low", "medium", "high"]))].copy()
    e1["damage"] = e1["acc_a_star"] - e1["acc_a_deg"]
    naive = e1[e1["condition"] == "naive"]

    rows = []
    for cond in ["replay_mixed", "replay_sleep", "ewc", "si", "freeze_topk"]:
        m_df = e1[e1["condition"] == cond].sort_values(["seed", "damage_level"])
        t_matched = []
        auc_matched = []
        for _, r in m_df.iterrows():
            n_seed = naive[naive["seed"] == r["seed"]].sort_values("damage")
            x_dmg = n_seed["damage"].to_numpy()
            y_t = n_seed["T_relearn"].to_numpy()
            y_auc = n_seed["auc"].to_numpy()
            t_matched.append(float(np.interp(r["damage"], x_dmg, y_t)))
            auc_matched.append(float(np.interp(r["damage"], x_dmg, y_auc)))

        t_m = np.asarray(t_matched, dtype=float)
        auc_m = np.asarray(auc_matched, dtype=float)
        ci_spd = paired_bootstrap_ci(t_m, m_df["T_relearn"].to_numpy(), stat_fn="log_ratio", n_boot=5000, seed=0)
        p_spd = paired_permutation_pvalue(t_m, m_df["T_relearn"].to_numpy(), n_perm=5000, seed=0)
        ci_auc = paired_bootstrap_ci(m_df["auc"].to_numpy(), auc_m, stat_fn="mean_diff", n_boot=5000, seed=0)
        rows.append({
            "condition": cond,
            "n_pairs": int(len(m_df)),
            "mean_damage": float(m_df["damage"].mean()),
            "mean_naive_damage": float(naive["damage"].mean()),
            "speedup_vs_matched_naive": ci_spd["estimate"],
            "ci_low": ci_spd["ci_low"],
            "ci_high": ci_spd["ci_high"],
            "p_speedup": p_spd,
            "auc_diff_vs_matched_naive": ci_auc["estimate"],
            "auc_ci_low": ci_auc["ci_low"],
            "auc_ci_high": ci_auc["ci_high"],
        })
    return rows


def _build_cost_vs_speedup(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize storage, data-free status, extra FLOPs, and speedup for key conditions."""
    specs = [
        ("e1", "naive", ["low", "medium", "high"], "Naive relearning (E1)", True),
        ("e1", "ewc", ["low", "medium", "high"], "EWC (E1)", True),
        ("e1", "si", ["low", "medium", "high"], "SI (E1)", True),
        ("e1", "freeze_topk", ["low", "medium", "high"], "Freeze top-k Fisher (E1)", True),
        ("e1", "replay_mixed", ["low", "medium", "high"], "Mixed replay (E1)", False),
        ("e1", "replay_sleep", ["low", "medium", "high"], "Sleep replay (E1)", False),
        ("e2", "M1", ["low", "medium", "high"], "Trained binary mask M1 (E2)", True),
        ("e2", "M1b", ["low", "medium", "high"], "LTH rewind mask M1b (E2)", True),
        ("e2", "M2", ["low", "medium", "high"], "Untrained mask M2 (E2)", True),
        ("e2", "M3", ["low", "medium", "high"], "Random mask M3 (E2)", True),
        ("e2", "soft_prior", ["low", "medium", "high"], "Soft prior (E2)", True),
        ("e3", "R2", ["low", "medium", "high"], "Saved LoRA A_A R2 (E3)", True),
        ("e3", "R4", ["low", "medium", "high"], "Saved LoRA A_A+B_A R4 (E3)", True),
        ("e7", "O1", ["low", "medium", "high"], "Restored Adam O1 (E7)", True),
        ("e7", "O3", ["low", "medium", "high"], "Fresh Adam O3 (E7)", True),
    ]
    out = []
    for exp, cond, dmgs, label, data_free in specs:
        sub = df[(df["exp"] == exp) & (df["condition"] == cond) & (df["damage_level"].isin(dmgs))]
        base_cond = {"e1": "naive", "e2": "M5", "e3": "R5", "e7": "O3"}[exp]
        base = df[(df["exp"] == exp) & (df["condition"] == base_cond) & (df["damage_level"].isin(dmgs))]
        a = sub.sort_values(["seed", "damage_level"])
        b = base.sort_values(["seed", "damage_level"])
        ci_spd = paired_bootstrap_ci(
            b["T_relearn"].to_numpy(), a["T_relearn"].to_numpy(), stat_fn="log_ratio", n_boot=5000, seed=0
        )
        out.append({
            "exp": exp,
            "condition": cond,
            "label": label,
            "data_free": data_free,
            "stored_bytes": int(sub["stored_bytes"].mean()),
            "stored_kb": round(float(sub["stored_bytes"].mean()) / 1024.0, 2),
            "extra_flops_gflops": round(float(sub["extra_flops"].mean()) / 1e9, 2),
            "T_relearn_mean": round(float(sub["T_relearn"].mean()), 2),
            "speedup_est": round(ci_spd["estimate"], 4),
            "speedup_ci_low": round(ci_spd["ci_low"], 4),
            "speedup_ci_high": round(ci_spd["ci_high"], 4),
            "auc_mean": round(float(sub["auc"].mean()), 4),
        })
    return pd.DataFrame(out)


def _plot_fig1(df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 1: Savings vs. Damage curves across degradations and structural trace methods."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: Naive relearning savings across 3 degradation types
    ax = axes[0]
    e1n = df[(df["exp"] == "e1") & (df["condition"] == "naive")].copy()
    e1n["damage_pct"] = (e1n["acc_a_star"] - e1n["acc_a_deg"]) * 100.0
    e1n["savings_pct"] = e1n["savings"] * 100.0

    deg_groups = [
        ("Task-B fine-tuning", ["low", "medium", "high"], "#1f77b4", "o"),
        ("Magnitude pruning", ["magnitude_prune_low", "magnitude_prune_medium", "magnitude_prune_high"], "#2ca02c", "s"),
        ("Gaussian noise", ["gaussian_noise_low", "gaussian_noise_medium", "gaussian_noise_high"], "#ff7f0e", "^"),
    ]
    for label, lvls, color, marker in deg_groups:
        pts = []
        for lvl in lvls:
            g = e1n[e1n["damage_level"] == lvl]
            pts.append((g["damage_pct"].mean(), g["savings_pct"].mean(), g["savings_pct"].std()))
        pts.sort(key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        es = [p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=es, label=label, color=color, marker=marker, linewidth=2.0, capsize=3)

    ax.set_xlabel("Initial Task-A Accuracy Drop (%)")
    ax.set_ylabel("Relearning Savings vs. Initial Training (%)")
    ax.set_title("A. Naive Relearning Savings vs. Damage")
    ax.set_ylim(60, 100)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="lower left")

    # Panel B: Speedup vs Naive/Baseline across E1 protection & E2/E3 structural traces
    ax = axes[1]
    items = [
        ("E1: Replay (mixed)", "e1", "replay_mixed", "naive", "#d62728"),
        ("E1: Freeze top-k", "e1", "freeze_topk", "naive", "#9467bd"),
        ("E1: EWC", "e1", "ewc", "naive", "#8c564b"),
        ("E1: SI", "e1", "si", "naive", "#7f7f7f"),
        ("E2: Mask M1 (vs M3)", "e2", "M1", "M3", "#1f77b4"),
        ("E2: Mask M1 (vs M5)", "e2", "M1", "M5", "#17becf"),
        ("E2: Untrained M2 (vs M3)", "e2", "M2", "M3", "#bcbd22"),
        ("E3: LoRA A_A R2 (vs R1)", "e3", "R2", "R1", "#2ca02c"),
        ("E7: Adam O1 (vs O3)", "e7", "O1", "O3", "#e377c2"),
    ]
    dmgs = ["low", "medium", "high"]
    y_pos = np.arange(len(items))
    for i, (lbl, exp, cm, cb, col) in enumerate(items):
        sub = df[(df["exp"] == exp) & (df["damage_level"].isin(dmgs))]
        a = sub[sub["condition"] == cm].sort_values(["seed", "damage_level"])
        b = sub[sub["condition"] == cb].sort_values(["seed", "damage_level"])
        ci = paired_bootstrap_ci(b["T_relearn"].to_numpy(), a["T_relearn"].to_numpy(), stat_fn="log_ratio", n_boot=5000, seed=0)
        est, lo, hi = ci["estimate"], ci["ci_low"], ci["ci_high"]
        ax.errorbar(
            est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=col, capsize=3, markersize=6, linewidth=1.8
        )
    ax.axvline(1.0, color="black", linestyle=":", linewidth=1.0, label="Parity (1.0x)")
    ax.axvline(1.2, color="crimson", linestyle="--", linewidth=1.2, label="Preregistered threshold (1.2x)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in items])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Relearning Speedup Ratio (95% Paired Bootstrap CI, log scale)")
    ax.set_title("B. Confirmatory Speedup Effects (H1, H3, H4, H5)")
    ax.grid(alpha=0.25, linestyle="--", axis="x")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_savings_vs_damage.png", dpi=300)
    plt.close(fig)


def _plot_fig2(df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 2: Zero-step probe recovery (acc_a_deg -> acc_bn -> acc_probe vs acc_a_star)."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    e1n = df[(df["exp"] == "e1") & (df["condition"] == "naive")].copy()
    e1n["probe_rec"] = [
        probe_recovery(p, d, s)
        for p, d, s in zip(e1n["acc_probe"], e1n["acc_a_deg"], e1n["acc_a_star"])
    ]
    e1n["bn_rec"] = [
        probe_recovery(b, d, s)
        for b, d, s in zip(e1n["acc_bn"], e1n["acc_a_deg"], e1n["acc_a_star"])
    ]

    # Panel A: Accuracy stages across degradation types (medium/high average or low/med/high)
    ax = axes[0]
    cats = [
        ("FT-B\nlow", "low"),
        ("FT-B\nmed", "medium"),
        ("FT-B\nhigh", "high"),
        ("Prune\nlow", "magnitude_prune_low"),
        ("Prune\nhigh", "magnitude_prune_high"),
        ("Noise\nlow", "gaussian_noise_low"),
        ("Noise\nhigh", "gaussian_noise_high"),
    ]
    x = np.arange(len(cats))
    w = 0.20
    deg_vals = [e1n[e1n["damage_level"] == c[1]]["acc_a_deg"].mean() * 100 for c in cats]
    bn_vals = [e1n[e1n["damage_level"] == c[1]]["acc_bn"].mean() * 100 for c in cats]
    prb_vals = [e1n[e1n["damage_level"] == c[1]]["acc_probe"].mean() * 100 for c in cats]
    star_val = e1n["acc_a_star"].mean() * 100

    ax.bar(x - w, deg_vals, width=w, label="Degraded (0-step)", color="#d62728", alpha=0.85)
    ax.bar(x, bn_vals, width=w, label="BN recalibration", color="#ff7f0e", alpha=0.85)
    ax.bar(x + w, prb_vals, width=w, label="Linear probe", color="#1f77b4", alpha=0.85)
    ax.axhline(star_val, color="black", linestyle="--", linewidth=1.2, label=f"Original Task-A ({star_val:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.5)
    ax.set_ylabel("Task-A Validation Accuracy (%)")
    ax.set_title("A. Zero-Step Representation Recovery Across Degradations")
    ax.set_ylim(0, 90)
    ax.grid(alpha=0.25, linestyle="--", axis="y")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Recovery fraction (BN vs Linear Probe) by degradation family
    ax = axes[1]
    fams = [
        ("Task-B fine-tuning", ["low", "medium", "high"]),
        ("Magnitude pruning", ["magnitude_prune_low", "magnitude_prune_medium", "magnitude_prune_high"]),
        ("Gaussian noise", ["gaussian_noise_low", "gaussian_noise_medium", "gaussian_noise_high"]),
    ]
    xf = np.arange(len(fams))
    wf = 0.32
    bn_means, bn_stds, pr_means, pr_stds = [], [], [], []
    for _, lvls in fams:
        g = e1n[e1n["damage_level"].isin(lvls)]
        bn_means.append(g["bn_rec"].mean() * 100)
        bn_stds.append(g["bn_rec"].std() * 100)
        pr_means.append(g["probe_rec"].mean() * 100)
        pr_stds.append(g["probe_rec"].std() * 100)
    ax.bar(xf - wf / 2, bn_means, yerr=bn_stds, width=wf, label="BN recalibration", color="#ff7f0e", capsize=3)
    ax.bar(xf + wf / 2, pr_means, yerr=pr_stds, width=wf, label="Linear probe", color="#1f77b4", capsize=3)
    ax.set_xticks(xf)
    ax.set_xticklabels([f[0] for f in fams])
    ax.set_ylabel("Recovered Fraction of Lost Accuracy (%)")
    ax.set_title("B. Fraction of Lost Accuracy Recovered Without Weight Updates")
    ax.set_ylim(-5, 115)
    ax.grid(alpha=0.25, linestyle="--", axis="y")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_probe_recovery.png", dpi=300)
    plt.close(fig)


def _plot_fig3(cost_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 3: Storage cost (bytes) & extra compute vs. speedup over baseline."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: Stored bytes (log scale, +1 for 0-byte methods) vs Speedup
    ax = axes[0]
    plot_df = cost_df[cost_df["condition"].isin(["naive", "ewc", "si", "freeze_topk", "replay_mixed", "replay_sleep", "M1", "M1b", "M2", "R2", "R4", "O1"])].copy()
    for _, r in plot_df.iterrows():
        x_bytes = max(r["stored_bytes"], 1024)  # floor at 1 KB for log axis visibility
        color = "#1f77b4" if r["data_free"] else "#d62728"
        marker = "o" if r["data_free"] else "s"
        ax.scatter(x_bytes, r["speedup_est"], color=color, marker=marker, s=70, zorder=3)
        short = r["condition"]
        ax.annotate(short, (x_bytes, r["speedup_est"]), textcoords="offset points", xytext=(5, 4), fontsize=8.5)

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhline(1.2, color="crimson", linestyle="--", linewidth=1.1, label="1.2x threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Stored Trace Size (bytes, log scale; 0 B plotted at 1 KB)")
    ax.set_ylabel("Speedup vs. Experiment Baseline (x)")
    ax.set_title("A. Storage Overhead vs. Relearning Speedup")
    ax.grid(alpha=0.25, linestyle="--")
    # Custom legend for data-free vs replay
    ax.scatter([], [], color="#1f77b4", marker="o", label="Data-free trace")
    ax.scatter([], [], color="#d62728", marker="s", label="Stores replay data")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Extra FLOPs (GFLOPs) vs Speedup
    ax = axes[1]
    for _, r in plot_df.iterrows():
        color = "#1f77b4" if r["data_free"] else "#d62728"
        marker = "o" if r["data_free"] else "s"
        ax.scatter(r["extra_flops_gflops"], r["speedup_est"], color=color, marker=marker, s=70, zorder=3)
        ax.annotate(r["condition"], (r["extra_flops_gflops"], r["speedup_est"]), textcoords="offset points", xytext=(5, 4), fontsize=8.5)

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhline(1.2, color="crimson", linestyle="--", linewidth=1.1)
    ax.set_xscale("log")
    ax.set_xlabel("Extra Compute Overhead (GFLOPs, log scale)")
    ax.set_ylabel("Speedup vs. Experiment Baseline (x)")
    ax.set_title("B. Extra Compute vs. Relearning Speedup")
    ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_cost_vs_speedup.png", dpi=300)
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    fig_dir = ROOT / "notebooks" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_dir / "results.csv")
    ft = ["low", "medium", "high"]

    # H0-H5 Contrasts
    contrasts = [
        _paired_contrast(df, "e0", "naive", "scratch", ft, hypothesis="H0_pilot", label="E0: naive vs scratch (pilot)"),
        _paired_contrast(df, "e2", "M5", "M4", ft, hypothesis="H0_conf", label="E2: M5 vs M4 (random init)"),
        _paired_contrast(df, "e1", "replay_mixed", "naive", ft, hypothesis="H1", label="E1: replay_mixed vs naive", is_primary=True),
        _paired_contrast(df, "e1", "freeze_topk", "naive", ft, hypothesis="H1", label="E1: freeze_topk vs naive"),
        _paired_contrast(df, "e1", "ewc", "naive", ft, hypothesis="H1", label="E1: ewc vs naive"),
        _paired_contrast(df, "e1", "si", "naive", ft, hypothesis="H1", label="E1: si vs naive"),
        _paired_contrast(df, "e1", "replay_sleep", "replay_mixed", ft, hypothesis="H2", label="E1: replay_sleep vs replay_mixed", is_primary=True),
        _paired_contrast(df, "e2", "M1", "M3", ft, hypothesis="H3", label="E2: M1 vs M3", is_primary=True),
        _paired_contrast(df, "e2", "M1b", "M3", ft, hypothesis="H3", label="E2: M1b vs M3"),
        _paired_contrast(df, "e2", "M2", "M3", ft, hypothesis="H3", label="E2: M2 vs M3"),
        _paired_contrast(df, "e2", "M1", "M5", ft, hypothesis="H3", label="E2: M1 vs M5"),
        _paired_contrast(df, "e2", "soft_prior", "M5", ft, hypothesis="H3", label="E2: soft_prior vs M5"),
        _paired_contrast(df, "e2", "M1", "good_init", ft, hypothesis="H3", label="E2: M1 vs good_init"),
        _paired_contrast(df, "e3", "R2", "R1", ft, hypothesis="H4", label="E3: R2 vs R1", is_primary=True),
        _paired_contrast(df, "e3", "R2", "R3", ft, hypothesis="H4", label="E3: R2 vs R3"),
        _paired_contrast(df, "e3", "R2", "R5", ft, hypothesis="H4", label="E3: R2 vs R5"),
        _paired_contrast(df, "e3", "R4", "R2", ft, hypothesis="H4", label="E3: R4 vs R2"),
        _paired_contrast(df, "e7", "O1", "O3", ft, hypothesis="H5", label="E7: O1 vs O3", is_primary=True),
        _paired_contrast(df, "e7", "O2", "O3", ft, hypothesis="H5", label="E7: O2 vs O3"),
        _paired_contrast(df, "e7", "O4", "O3", ft, hypothesis="H5", label="E7: O4 vs O3"),
        _paired_contrast(df, "e7", "O_B", "O3", ft, hypothesis="H5", label="E7: O_B vs O3"),
    ]

    verdicts_df = pd.DataFrame(contrasts)
    # Apply Holm correction across the 5 pre-registered primary H1-H5 tests
    prim_mask = verdicts_df["is_primary"]
    verdicts_df["p_speedup_holm5"] = np.nan
    verdicts_df["p_auc_holm5"] = np.nan
    verdicts_df.loc[prim_mask, "p_speedup_holm5"] = holm_correction(
        verdicts_df.loc[prim_mask, "p_speedup"].tolist()
    )
    verdicts_df.loc[prim_mask, "p_auc_holm5"] = holm_correction(
        verdicts_df.loc[prim_mask, "p_auc"].tolist()
    )
    verdicts_df.to_csv(results_dir / "hypothesis_verdicts.csv", index=False)

    matched_dmg = _matched_damage_analysis(df)
    cost_df = _build_cost_vs_speedup(df)
    cost_df.to_csv(results_dir / "cost_vs_speedup.csv", index=False)

    # Censoring summary across all exp/condition
    cens_rows = []
    for (exp_name, cond), grp in df.groupby(["exp", "condition"]):
        cs = censoring_summary(grp["reached"].tolist())
        cens_rows.append({"exp": exp_name, "condition": cond, **cs})

    summary = {
        "total_rows": int(len(df)),
        "rows_by_exp": {k: int(v) for k, v in df["exp"].value_counts().to_dict().items()},
        "censoring": cens_rows,
        "matched_damage_h2": matched_dmg,
        "primary_holm5": verdicts_df[prim_mask][
            ["hypothesis", "label", "speedup_est", "speedup_ci_low", "speedup_ci_high", "p_speedup", "p_speedup_holm5", "auc_diff_est", "p_auc_holm5"]
        ].to_dict(orient="records"),
    }
    with open(results_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _plot_fig1(df, fig_dir)
    _plot_fig2(df, fig_dir)
    _plot_fig3(cost_df, fig_dir)
    print(f"[analyze_results] Saved verdicts, cost table, JSON summary, and 3 figures to {fig_dir}")


if __name__ == "__main__":
    main()
