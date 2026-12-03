"""
Generate reproducible Window Sensitivity (W in {5000, 10000, 20000}) tables and figure
from verified Objective 1 historical & M1 run artifacts in outputs/history/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIST_TABLES = ROOT / "outputs" / "history" / "tables"
HIST_RUNS = ROOT / "outputs" / "history" / "checkpoints" / "objective1_runs"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load verified historical W=5,000 baseline
    hist_df = pd.read_csv(HIST_TABLES / "objective1_table1_predictive_summary.csv")
    rows = []
    for _, r in hist_df.iterrows():
        rows.append({
            "policy": r["Policy"],
            "window_size": "N/A" if str(r["Window Size (W)"]) == "-" else int(r["Window Size (W)"]),
            "mode": r["Mode"],
            "pr_auc": float(r["PR-AUC"]),
            "roc_auc": float(r["ROC-AUC"]),
            "f1": float(r["F1-Score"]),
            "n_adaptations": int(r["Adaptation Events"]),
            "throughput_tx_per_s": float(r["Throughput (tx/s)"]),
        })

    # Load verified M1 (W=10,000 / 20,000) & M3 (No-Swap) seed42 JSONs
    for fp in sorted(HIST_RUNS.glob("*seed42.json")):
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d["policy"] == "P0":
            continue  # Already in hist_df
        m = d["final_metrics"]
        rows.append({
            "policy": d["policy"],
            "window_size": int(d["window_size"]),
            "mode": "M3 No-Swap" if d.get("no_swap") else "Normal Swap",
            "pr_auc": round(float(m["pr_auc"]), 5),
            "roc_auc": round(float(m["roc_auc"]), 5),
            "f1": round(float(m["f1"]), 5),
            "n_adaptations": int(d["adaptation_count"]),
            "throughput_tx_per_s": round(float(d["throughput_tx_per_sec"]), 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "window_sensitivity_summary.csv", index=False)
    df.to_markdown(TABLES_DIR / "window_sensitivity_summary.md", index=False, floatfmt=".5f")
    df.to_latex(TABLES_DIR / "window_sensitivity_summary.tex", index=False, float_format="%.5f")

    # Plot PR-AUC & Throughput vs Window Size W
    swap_df = df[df["mode"] == "Normal Swap"].copy()
    p0_ap = float(df[df["policy"] == "P0"]["pr_auc"].iloc[0])

    plt.rcParams.update({"font.size": 10, "figure.dpi": 200})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    colors = {"P1": "#ff7f0e", "P2": "#1f77b4", "P3": "#2ca02c"}
    labels = {"P1": "P1 (Periodic)", "P2": "P2 (Global Drift)", "P3": "P3 (Segment Drift)"}
    for pol in ["P1", "P2", "P3"]:
        sub = swap_df[swap_df["policy"] == pol].sort_values("window_size")
        ax1.plot(sub["window_size"], sub["pr_auc"], marker="o", linewidth=2, color=colors[pol], label=labels[pol])
        ax2.plot(sub["window_size"], sub["throughput_tx_per_s"], marker="s", linewidth=2, color=colors[pol], label=labels[pol])

    ax1.axhline(p0_ap, color="black", linestyle="--", linewidth=1.4, label=f"P0 Incremental ({p0_ap:.5f})")
    ax1.set_xticks([5000, 10000, 20000])
    ax1.set_xlabel("Retraining Window Size (W_adapt)")
    ax1.set_ylabel("Full-Stream PR-AUC")
    ax1.set_title("PR-AUC Sensitivity Across W = {5k, 10k, 20k}")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xticks([5000, 10000, 20000])
    ax2.set_xlabel("Retraining Window Size (W_adapt)")
    ax2.set_ylabel("Throughput (tx/sec)")
    ax2.set_title("Throughput Cost Across W = {5k, 10k, 20k}")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_window_sensitivity.png")
    plt.close(fig)
    print("Generated window_sensitivity_summary tables and fig_window_sensitivity.png.")


if __name__ == "__main__":
    main()
