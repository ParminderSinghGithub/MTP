"""
Generate a verified Literature Comparison Matrix (CSV/MD/LaTeX) and a
Visual Literature Capability & Gap Heatmap (PNG) across streaming fraud
detection, concept drift adaptation, and imbalanced stream mining.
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

# Strictly verified literature (no unverified/quarantined citations)
PAPERS = [
    # (Short Label, Family, Year, Learner / Method, Dataset(s), Key Metric / Result,
    #  7 capability flags: Streaming_Incr, Drift_Aware, Domain_Seg, Replace_Isolation, Placebo_Ctrl, Calib_Audit, Attack_Shift)
    ("Bifet & Gavalda (HAT) [2]", "Adaptive Trees", 2009, "HAT + ADWIN branch swap", "Synthetic/Real streams", "Accuracy / error rate", 1, 1, 0, 0, 0, 0, 0),
    ("Gomes et al. (ARF) [3]", "Adaptive Ensembles", 2017, "ARF + per-tree ADWIN", "Synthetic/Real streams", "Accuracy / Kappa", 1, 1, 0, 0, 0, 0, 0),
    ("Dal Pozzolo et al. [1]", "Streaming Fraud", 2018, "Sliding-window + delayed feedback", "Private Card Stream", "PR-AUC / Alert Precision", 1, 1, 0, 0, 0, 0, 0),
    ("Cano & Krawczyk (KUE) [4]", "Imbalanced Streams", 2020, "Kappa Updated Ensemble", "Imbalanced Streams", "Kappa / G-Mean", 1, 1, 0, 0, 0, 0, 0),
    ("Song et al. (SEGA) [5]", "Temporal Segments", 2022, "Drift-gradient temporal segments", "Synthetic/Real streams", "Accuracy / Delay", 1, 1, 0, 0, 0, 0, 0),
    ("Aguiar, Krawczyk & Cano [8]", "Imbalanced Survey", 2024, "24 stream learners benchmark", "515 imbalanced streams", "G-Mean / Kappa / F1", 1, 1, 0, 0, 0, 0, 0),
    ("Jesus et al. (BAF) [9]", "Fraud Benchmark", 2022, "CTGAN dynamic fraud suite", "Bank Account Fraud (1M)", "TPR@5%FPR / Fairness", 0, 1, 0, 0, 0, 0, 0),
    ("Shahapurkar & Patil [10]", "Streaming Fraud", 2023, "XGBoost + 4 drift detectors", "ULB + Twitter", "Accuracy / F1 / AUC", 0, 1, 0, 0, 0, 0, 0),
    ("Li et al. (TKDE) [11]", "Cross-Regional", 2024, "Continual learning transfer", "Regional fraud sets", "AUC / F1", 0, 1, 1, 0, 0, 0, 0),
    ("Yelleti (ROSFD) [6]", "Streaming Fraud", 2025, "ARF + ADWIN selective retrain", "5 fraud datasets", "ROC-AUC / Retrains", 1, 1, 0, 0, 0, 0, 0),
    ("Yin et al. (AOBHS) [7]", "Imbalanced Fraud", 2026, "Online bagging + hybrid sampling", "Credit card streams", "PR-AUC / G-Mean", 1, 1, 0, 0, 0, 0, 0),
    ("This Thesis (P3-NoSwap)", "Segment Isolation", 2026, "Per-segment HT + NoSwap + Audit", "IEEE-CIS + PaySim", "Pooled & Wtd PR-AUC", 1, 1, 1, 1, 1, 1, 1),
]

CAPS = [
    "Streaming\nIncremental",
    "Drift\nAware",
    "Domain\nSegmentation",
    "Replacement\nIsolation",
    "Random\nPlacebo",
    "Calibration\nAudit",
    "Attack / Tactic\nShift Profile",
]


def main() -> None:
    df = pd.DataFrame(
        PAPERS,
        columns=[
            "Paper", "Family", "Year", "Method", "Dataset", "Primary Metric",
            "Streaming", "Drift", "DomainSeg", "ReplaceIso", "Placebo", "CalibAudit", "AttackProfile",
        ],
    )
    df.to_csv(TABLES_DIR / "literature_comparison_matrix.csv", index=False)
    df[["Paper", "Family", "Year", "Method", "Dataset", "Primary Metric"]].to_markdown(
        TABLES_DIR / "literature_comparison_matrix.md", index=False
    )
    df[["Paper", "Family", "Year", "Method", "Dataset", "Primary Metric"]].to_latex(
        TABLES_DIR / "literature_comparison_matrix.tex", index=False
    )

    mat = df[["Streaming", "Drift", "DomainSeg", "ReplaceIso", "Placebo", "CalibAudit", "AttackProfile"]].to_numpy()
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 200})
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    cmap = plt.cm.colors.ListedColormap(["#f2f2f2", "#2ca02c"])
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(CAPS)))
    ax.set_xticklabels(CAPS)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["Paper"])

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = "Yes" if mat[i, j] == 1 else "-"
            col = "white" if mat[i, j] == 1 else "#888888"
            weight = "bold" if (i == mat.shape[0] - 1 or mat[i, j] == 1) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=8.5, fontweight=weight)

    # Grid lines between cells
    ax.set_xticks(np.arange(-0.5, len(CAPS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(df), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title("Literature Capability & Research Gap Matrix (Verified Streaming Fraud & Concept Drift Works)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_literature_landscape.png")
    plt.close(fig)
    print("Generated literature_comparison_matrix tables and fig_literature_landscape.png.")


if __name__ == "__main__":
    main()
