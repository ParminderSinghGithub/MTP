"""
Generate publication-grade tables (CSV, MD, LaTeX) and figures (PNG)
for Controlled Synthetic Drift (E3/E4).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

REGIME_ORDER = ["sudden", "gradual", "recurring", "localized"]
POLICY_ORDER = ["P3_noswap", "P3", "HAT", "P0", "P2"]
LABELS = {
    "P3_noswap": "P3-NoSwap (Domain Seg)",
    "P3": "P3 (Domain Seg + Replace)",
    "HAT": "HAT (Internal Adaptive)",
    "P0": "P0 (Global Incr.)",
    "P2": "P2 (Global Replace)",
}
COLORS = {
    "P3_noswap": "#2ca02c",
    "P3": "#d62728",
    "HAT": "#9467bd",
    "P0": "#1f77b4",
    "P2": "#ff7f0e",
}


def main() -> None:
    df = pd.read_csv(TABLES_DIR / "controlled_drift_all_runs.csv")

    # Pivot Full-Stream PR-AUC (mean across seeds) by Regime x Policy
    piv_ap = df.groupby(["regime", "policy_tag"])["full_stream_pr_auc"].mean().unstack().loc[
        REGIME_ORDER, POLICY_ORDER
    ]
    piv_ap.to_csv(TABLES_DIR / "controlled_drift_summary_prauc.csv")
    piv_ap.to_markdown(TABLES_DIR / "controlled_drift_summary_prauc.md", floatfmt=".5f")
    piv_ap.to_latex(TABLES_DIR / "controlled_drift_summary_prauc.tex", float_format="%.5f")

    # Summary table with retrain time & p95 latency
    summary_cols = [
        "regime", "policy_tag", "seed", "full_stream_pr_auc", "pre_drift_pr_auc",
        "post_drift_pr_auc", "n_adaptations", "total_retrain_time_post_s", "latency_p95_ms",
    ]
    df_sorted = df.copy()
    df_sorted["r_ord"] = df_sorted["regime"].map({r: i for i, r in enumerate(REGIME_ORDER)})
    df_sorted["p_ord"] = df_sorted["policy_tag"].map({p: i for i, p in enumerate(POLICY_ORDER)})
    df_sorted = df_sorted.sort_values(["r_ord", "p_ord", "seed"]).drop(columns=["r_ord", "p_ord"])
    df_sorted[summary_cols].to_markdown(TABLES_DIR / "controlled_drift_full_summary.md", index=False, floatfmt=".5f")
    df_sorted[summary_cols].to_latex(TABLES_DIR / "controlled_drift_full_summary.tex", index=False, float_format="%.5f")

    # Figure 4: Full-Stream PR-AUC across 4 Controlled Drift Regimes
    plt.rcParams.update({"font.size": 10, "figure.dpi": 200})
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x = np.arange(len(REGIME_ORDER))
    bw = 0.15
    for i, pol in enumerate(POLICY_ORDER):
        vals = [piv_ap.loc[r, pol] for r in REGIME_ORDER]
        ax.bar(x + (i - 2) * bw, vals, width=bw, label=LABELS[pol], color=COLORS[pol])
    ax.set_xticks(x)
    ax.set_xticklabels([r.capitalize() for r in REGIME_ORDER])
    ax.set_ylabel("Full-Stream Prequential PR-AUC")
    ax.set_title("Controlled Synthetic Drift (E3/E4): PR-AUC Across 4 Drift Regimes (60k Stream, t_drift=25k)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_e3_regime_comparison.png")
    plt.close(fig)

    # Figure 5: Post-Drift Retrain Compute Time vs Full-Stream PR-AUC
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for pol in POLICY_ORDER:
        sub = df[df["policy_tag"] == pol]
        ax.scatter(
            sub["total_retrain_time_post_s"],
            sub["full_stream_pr_auc"],
            label=LABELS[pol],
            color=COLORS[pol],
            s=75,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )
    ax.set_xlabel("Post-Drift Retraining Time (s)")
    ax.set_ylabel("Full-Stream Prequential PR-AUC")
    ax.set_title("Operational Trade-Off Under Controlled Drift: PR-AUC vs. Retraining Compute")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_e3_retrain_cost_vs_prauc.png")
    plt.close(fig)

    print("Generated controlled drift tables and 2 figures successfully.")


if __name__ == "__main__":
    main()
