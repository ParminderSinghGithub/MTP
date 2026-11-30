"""
Generate publication-grade tables (CSV, MD, LaTeX) and figures (PNG)
for Factorial Decomposition & Calibration Audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "outputs" / "metrics"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ORDER = ["P3_noswap", "P0", "HAT", "Placebo_noswap", "P3"]
LABELS = {
    "P3_noswap": "P3-NoSwap (Domain Seg)",
    "P0": "P0 (Global Incr.)",
    "HAT": "HAT (Internal Adaptive)",
    "Placebo_noswap": "Placebo-NoSwap (Random)",
    "P3": "P3 (Domain Seg + Replace)",
}


def main() -> None:
    agg_df = pd.read_csv(TABLES_DIR / "pilot_calibration_summary.csv")
    seg_df = pd.read_csv(TABLES_DIR / "pilot_calibration_segments.csv")

    agg_df["order"] = agg_df["policy_tag"].map({k: i for i, k in enumerate(ORDER)})
    agg_df = agg_df.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    agg_df["label"] = agg_df["policy_tag"].map(LABELS)

    # Save clean factorial summary tables
    cols = [
        "policy_tag", "label", "pooled_pr_auc", "sample_weighted_pr_auc",
        "pos_weighted_pr_auc", "pooled_roc_auc", "pooled_brier", "pooled_ece_10bin",
    ]
    agg_df[cols].to_csv(TABLES_DIR / "factorial_summary.csv", index=False)
    agg_df[cols].to_markdown(TABLES_DIR / "factorial_summary.md", index=False, floatfmt=".5f")
    agg_df[cols].to_latex(TABLES_DIR / "factorial_summary.tex", index=False, float_format="%.5f")

    # Pivot per-segment PR-AUC table
    piv = seg_df.pivot(index="policy_tag", columns="segment", values="pr_auc").loc[ORDER]
    piv.to_csv(TABLES_DIR / "per_segment_prauc.csv")
    piv.to_markdown(TABLES_DIR / "per_segment_prauc.md", floatfmt=".4f")
    piv.to_latex(TABLES_DIR / "per_segment_prauc.tex", float_format="%.4f")

    # Per-segment calibration & operational summary tables (LaTeX + MD)
    seg_cols = [
        "policy_tag", "segment", "n_samples", "n_fraud", "base_rate",
        "mean_pred_prob", "pr_auc", "roc_auc", "brier", "ece_10bin",
    ]
    seg_df[seg_cols].to_markdown(TABLES_DIR / "per_segment_calibration.md", index=False, floatfmt=".4f")
    seg_df[seg_cols].to_latex(TABLES_DIR / "per_segment_calibration.tex", index=False, float_format="%.4f")

    op_rows = []
    for tag in ORDER:
        with open(METRICS_DIR / f"pilot_ecal_{tag}.json", "r", encoding="utf-8") as f:
            d = json.load(f)
        op_rows.append({
            "policy_tag": tag,
            "label": LABELS[tag],
            "wall_time_s": d.get("wall_time_s"),
            "throughput_tx_per_s": round(d["n_stream"] / d["wall_time_s"], 1) if d.get("wall_time_s") else None,
            "latency_p50_ms": d.get("latency_p50_ms"),
            "latency_p95_ms": d.get("latency_p95_ms"),
            "n_drift_triggers": d.get("n_drift_triggers"),
        })
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(TABLES_DIR / "natural_stream_operational_summary.csv", index=False)
    op_df.to_markdown(TABLES_DIR / "natural_stream_operational_summary.md", index=False, floatfmt=".4f")
    op_df.to_latex(TABLES_DIR / "natural_stream_operational_summary.tex", index=False, float_format="%.4f")

    # Figure 1: Pooled vs Sample-Wtd vs Pos-Wtd PR-AUC
    plt.rcParams.update({"font.size": 10, "figure.dpi": 200})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(agg_df))
    w = 0.25
    ax.bar(x - w, agg_df["pooled_pr_auc"], width=w, label="Pooled PR-AUC", color="#1f77b4")
    ax.bar(x, agg_df["pos_weighted_pr_auc"], width=w, label="Positive-Weighted PR-AUC", color="#2ca02c")
    ax.bar(x + w, agg_df["sample_weighted_pr_auc"], width=w, label="Sample-Weighted PR-AUC", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[t] for t in agg_df["policy_tag"]], rotation=18, ha="right")
    ax.set_ylabel("PR-AUC / Average Precision")
    ax.set_title("IEEE-CIS Natural Stream: Factorial Decomposition & Calibration-Aware Aggregation")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_factorial_decomposition_prauc.png")
    plt.close(fig)

    # Figure 2: Per-Segment PR-AUC across ProductCD
    segs = ["C", "H", "R", "S", "W"]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x = np.arange(len(segs))
    bw = 0.15
    colors = ["#2ca02c", "#1f77b4", "#9467bd", "#8c564b", "#d62728"]
    for i, tag in enumerate(ORDER):
        vals = [piv.loc[tag, s] for s in segs]
        ax.bar(x + (i - 2) * bw, vals, width=bw, label=LABELS[tag], color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([
        "C\n(58.7k, 12.1%)", "H\n(19.2k, 6.9%)", "R\n(27.1k, 4.8%)",
        "S\n(9.3k, 6.8%)", "W\n(387.7k, 2.1%)"
    ])
    ax.set_ylabel("Within-Segment PR-AUC")
    ax.set_title("Within-Segment PR-AUC Across ProductCD Sub-Populations")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_per_segment_prauc.png")
    plt.close(fig)

    # Figure 3: Event-level delta_ap comparison (Global vs Segment-Filtered)
    ev_df = pd.read_csv(TABLES_DIR / "pilot_event_audit.csv")
    rep_g = ev_df[ev_df["replacement_performed"] == True]["delta_ap"].dropna().to_numpy()
    ns_g = ev_df[ev_df["replacement_performed"] == False]["delta_ap"].dropna().to_numpy()
    with open(METRICS_DIR / "pilot_ecal_P3.json", "r", encoding="utf-8") as f:
        p3_seg = [
            e["seg_delta_ap"] for e in json.load(f).get("p3_segment_filtered_events", [])
            if e.get("seg_delta_ap") is not None
        ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.boxplot(
        [ns_g, rep_g, np.array(p3_seg)],
        tick_labels=[
            f"No-Swap Triggers\n(Global H=500, n={len(ns_g)})",
            f"Replacements\n(Global H=500, n={len(rep_g)})",
            f"P3 Replacements\n(Segment H=500, n={len(p3_seg)})",
        ],
        showmeans=True,
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_ylabel("Post - Pre Average Precision (delta_ap)")
    ax.set_title("Event-Level Post-Trigger AP Change: Global vs. Segment-Filtered Horizon")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_event_delta_ap_comparison.png")
    plt.close(fig)

    print("Generated factorial tables and 3 figures successfully.")


if __name__ == "__main__":
    main()
