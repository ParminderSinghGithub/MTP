"""
Fraud-Pattern & Drift-Signature Characterization (Point 6 Deep Analysis).

Quantifies:
  1. Per-segment behavioral fraud signatures across IEEE-CIS ProductCD (C, H, R, S, W)
     using empirical KS distance between fraud (Y=1) and legitimate (Y=0) transactions.
  2. Temporal drift-signature decomposition across 10 chronological evaluation blocks
     (~16 days each), separating Fraud-Tactic Shift PSI (P(X|Y=1)) from
     Background Covariate Shift PSI (P(X|Y=0)).

Memory-safe: loads only interpretable behavioral columns (~200 MB RAM, <30s runtime).
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "ieee_cis"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BEHAVIORAL_FEATURES = [
    ("TransactionAmt", "Amount\n(TransactionAmt)"),
    ("C1", "Address/Card\nVelocity (C1)"),
    ("C13", "Entity\nCount (C13)"),
    ("C14", "Account\nVelocity (C14)"),
    ("D1", "Account\nAge (D1)"),
    ("D15", "Recency\nDelta (D15)"),
    ("dist1", "Geo/Addr\nDist (dist1)"),
]


def _ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 10 or len(b) < 10:
        return 0.0
    combined = np.sort(np.unique(np.concatenate([a, b])))
    if len(combined) > 500:
        combined = np.quantile(combined, np.linspace(0, 1, 500))
    cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), combined, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _psi(base: np.ndarray, curr: np.ndarray, n_bins: int = 10) -> float:
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]
    if len(base) < 20 or len(curr) < 20:
        return 0.0
    qs = np.quantile(base, np.linspace(0, 1, n_bins + 1))
    qs = np.unique(qs)
    if len(qs) < 3:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    b_cnt = np.histogram(base, bins=qs)[0].astype(float)
    c_cnt = np.histogram(curr, bins=qs)[0].astype(float)
    b_pct = np.clip(b_cnt / b_cnt.sum(), 1e-4, 1.0)
    c_pct = np.clip(c_cnt / c_cnt.sum(), 1e-4, 1.0)
    return float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))


def main() -> None:
    use_cols = ["TransactionID", "TransactionDT", "isFraud", "ProductCD"] + [f[0] for f in BEHAVIORAL_FEATURES]
    df = pd.read_csv(DATA_DIR / "train_transaction.csv", usecols=use_cols)
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

    n_warmup = 88_581
    df_warm = df.iloc[:n_warmup]
    df_eval = df.iloc[n_warmup:].reset_index(drop=True)

    # 1. Per-Segment Behavioral Fraud Signatures (KS(Y=1 vs Y=0))
    segs = ["C", "H", "R", "S", "W"]
    sig_rows = []
    for s in segs:
        sub = df_eval[df_eval["ProductCD"] == s]
        f_sub = sub[sub["isFraud"] == 1]
        l_sub = sub[sub["isFraud"] == 0]
        row = {
            "segment": s,
            "n_tx": len(sub),
            "fraud_rate_pct": round(100.0 * len(f_sub) / len(sub), 2),
            "median_amt_fraud": round(float(f_sub["TransactionAmt"].median()), 2),
            "median_amt_legit": round(float(l_sub["TransactionAmt"].median()), 2),
        }
        for col, _ in BEHAVIORAL_FEATURES:
            row[f"ks_{col}"] = round(_ks_stat(f_sub[col].to_numpy(float), l_sub[col].to_numpy(float)), 4)
        sig_rows.append(row)

    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(TABLES_DIR / "attack_segment_signatures.csv", index=False)
    sig_df.to_markdown(TABLES_DIR / "attack_segment_signatures.md", index=False, floatfmt=".4f")
    sig_df.to_latex(TABLES_DIR / "attack_segment_signatures.tex", index=False, float_format="%.4f")

    # Heatmap of KS(Fraud vs Legit) across Segments x Behavioral Features
    ks_cols = [f"ks_{c}" for c, _ in BEHAVIORAL_FEATURES]
    mat = sig_df[ks_cols].to_numpy()

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 200})
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(0.45, float(mat.max())))
    ax.set_xticks(np.arange(len(BEHAVIORAL_FEATURES)))
    ax.set_xticklabels([lbl for _, lbl in BEHAVIORAL_FEATURES])
    ax.set_yticks(np.arange(len(segs)))
    ax.set_yticklabels([f"{r['segment']} ({r['fraud_rate_pct']:.1f}% fraud)" for _, r in sig_df.iterrows()])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            col = "white" if mat[i, j] > 0.25 else "black"
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax, label="KS Separation (Fraud vs. Legitimate)")
    ax.set_title("Per-Segment Fraud Behavioral Signatures (IEEE-CIS Evaluation Stream)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_attack_segment_profiles.png")
    plt.close(fig)

    # 2. Temporal Drift-Signature Decomposition (10 chronological blocks)
    n_blocks = 10
    block_size = len(df_eval) // n_blocks
    psi_cols = ["TransactionAmt", "C1", "C13", "D1", "D15"]

    drift_rows = []
    for b in range(n_blocks):
        lo = b * block_size
        hi = len(df_eval) if b == n_blocks - 1 else (b + 1) * block_size
        blk = df_eval.iloc[lo:hi]
        day_start = (blk["TransactionDT"].iloc[0] - df["TransactionDT"].iloc[0]) / 86400.0
        day_end = (blk["TransactionDT"].iloc[-1] - df["TransactionDT"].iloc[0]) / 86400.0

        f_psi = {}
        l_psi = {}
        for c in psi_cols:
            f_psi[c] = _psi(
                df_warm[df_warm["isFraud"] == 1][c].to_numpy(float),
                blk[blk["isFraud"] == 1][c].to_numpy(float),
            )
            l_psi[c] = _psi(
                df_warm[df_warm["isFraud"] == 0][c].to_numpy(float),
                blk[blk["isFraud"] == 0][c].to_numpy(float),
            )
        mean_f_psi = float(np.mean(list(f_psi.values())))
        mean_l_psi = float(np.mean(list(l_psi.values())))
        dominant_f_feat = max(f_psi, key=f_psi.get)
        shift_type = (
            "Fraud-Tactic Shift" if mean_f_psi > max(0.10, 2.0 * mean_l_psi)
            else ("Covariate Shift" if mean_l_psi > 0.10 else "Stable")
        )
        drift_rows.append({
            "block": b + 1,
            "days": f"{day_start:.0f}-{day_end:.0f}",
            "n_tx": len(blk),
            "fraud_rate_pct": round(100.0 * blk["isFraud"].mean(), 2),
            "mean_fraud_psi": round(mean_f_psi, 4),
            "mean_legit_psi": round(mean_l_psi, 4),
            "top_shifted_fraud_feat": dominant_f_feat,
            "top_fraud_psi": round(f_psi[dominant_f_feat], 4),
            "shift_classification": shift_type,
        })

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(TABLES_DIR / "drift_signature_decomposition.csv", index=False)
    drift_df.to_markdown(TABLES_DIR / "drift_signature_decomposition.md", index=False, floatfmt=".4f")
    drift_df.to_latex(TABLES_DIR / "drift_signature_decomposition.tex", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(1, n_blocks + 1)
    ax.plot(x, drift_df["mean_fraud_psi"], marker="o", linewidth=2.2, color="#d62728", label="Fraud-Class PSI  P(X | Y=1)")
    ax.plot(x, drift_df["mean_legit_psi"], marker="s", linewidth=2.0, color="#1f77b4", label="Legitimate-Class PSI  P(X | Y=0)")
    ax.axhline(0.10, color="gray", linestyle="--", linewidth=1.0, label="Moderate Shift Threshold (PSI = 0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B{r['block']}\n(d{r['days']})" for _, r in drift_df.iterrows()], fontsize=8.5)
    ax.set_ylabel("Mean PSI vs. Warmup Baseline")
    ax.set_title("Temporal Drift-Signature Decomposition: Fraud-Tactic Shift vs. Covariate Shift")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_drift_feature_signatures.png")
    plt.close(fig)

    print("Generated attack_segment_signatures & drift_signature_decomposition tables and figures.")


if __name__ == "__main__":
    main()
