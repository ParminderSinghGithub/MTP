"""
Deep Fraud Attack Archetype, PaySim Mule-Chain, and Model Attribution-Shift Analysis.

Provides concrete empirical depth for Point 6 (Attack Pattern Characterization):
  1. IEEE-CIS Fraud Archetype Clustering (KMeans k=4 on all 20,663 fraud transactions)
     across Amount, Velocity (C1, C13), Account Age/Recency (D1, D15), and Identity Presence.
  2. Mapping of Fraud Archetypes across ProductCD channels (C, H, R, S, W) and
     chronological time blocks (Days 0-182).
  3. PaySim Multi-Step Account-Drain & TRANSFER->CASH_OUT Mule-Chain verification.
  4. Model-level feature-attribution stability (Spearman rank correlation of
     permutation importances across Warmup, Mid-Stream, and Late-Stream).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
IEEE_DIR = ROOT / "datasets" / "ieee_cis"
PAYSIM_CSV = ROOT / "datasets" / "paysim" / "PS_20174392719_1491204439457_log.csv"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def analyze_ieee_archetypes() -> None:
    tx_cols = [
        "TransactionID", "TransactionDT", "isFraud", "ProductCD",
        "TransactionAmt", "C1", "C13", "C14", "D1", "D15", "dist1",
    ]
    df_tx = pd.read_csv(IEEE_DIR / "train_transaction.csv", usecols=tx_cols)
    df_id = pd.read_csv(IEEE_DIR / "train_identity.csv", usecols=["TransactionID"])
    id_set = set(df_id["TransactionID"].to_numpy())
    df_tx["has_identity"] = df_tx["TransactionID"].isin(id_set).astype(float)
    df_tx = df_tx.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

    fraud = df_tx[df_tx["isFraud"] == 1].copy().reset_index(drop=True)
    feat_cols = ["TransactionAmt", "C1", "C13", "D1", "D15", "has_identity"]

    X_f = pd.DataFrame({
        "log_amt": np.log1p(np.clip(fraud["TransactionAmt"].fillna(0).to_numpy(), 0, None)),
        "log_c1": np.log1p(np.clip(fraud["C1"].fillna(0).to_numpy(), 0, None)),
        "log_c13": np.log1p(np.clip(fraud["C13"].fillna(0).to_numpy(), 0, None)),
        "log_d1": np.log1p(np.clip(fraud["D1"].fillna(0).to_numpy(), 0, None)),
        "log_d15": np.log1p(np.clip(fraud["D15"].fillna(0).to_numpy(), 0, None)),
        "has_id": fraud["has_identity"].to_numpy(),
    })
    X_scaled = StandardScaler().fit_transform(X_f)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    fraud["cluster"] = km.fit_predict(X_scaled)

    # Label clusters interpretably by their centroids
    prof = fraud.groupby("cluster").agg(
        n_frauds=("TransactionID", "count"),
        median_amt=("TransactionAmt", "median"),
        median_c1=("C1", "median"),
        median_c13=("C13", "median"),
        median_d1=("D1", "median"),
        pct_identity=("has_identity", lambda x: 100.0 * x.mean()),
    ).reset_index()

    # Deterministic descriptive naming based on cluster characteristics
    names = {}
    used = set()
    # Highest C13/C1 -> High-Velocity Automated Burst
    c_vel = int(prof.sort_values("median_c13", ascending=False).iloc[0]["cluster"])
    names[c_vel] = "A1: High-Velocity Burst"
    used.add(c_vel)
    # Highest identity % among remaining -> Identity-Linked Digital/CNP
    rem = prof[~prof["cluster"].isin(used)]
    c_id = int(rem.sort_values("pct_identity", ascending=False).iloc[0]["cluster"])
    names[c_id] = "A2: Identity-Present Digital"
    used.add(c_id)
    # Highest median_amt among remaining -> High-Value Purchase
    rem = prof[~prof["cluster"].isin(used)]
    c_amt = int(rem.sort_values("median_amt", ascending=False).iloc[0]["cluster"])
    names[c_amt] = "A3: High-Value Anomalous"
    used.add(c_amt)
    # Remaining -> Fresh-Account / Low-History
    for c in prof["cluster"]:
        if int(c) not in used:
            names[int(c)] = "A4: Fresh-Account / Low-History"

    prof["archetype"] = prof["cluster"].map(names)
    fraud["archetype"] = fraud["cluster"].map(names)
    prof = prof.sort_values("archetype")
    prof.to_csv(TABLES_DIR / "attack_archetypes.csv", index=False)
    prof.to_markdown(TABLES_DIR / "attack_archetypes.md", index=False, floatfmt=".2f")
    prof.to_latex(TABLES_DIR / "attack_archetypes.tex", index=False, float_format="%.2f")

    # Archetype x ProductCD share (%)
    ct = pd.crosstab(fraud["ProductCD"], fraud["archetype"], normalize="index") * 100.0
    ct.to_csv(TABLES_DIR / "attack_archetypes_by_segment.csv")
    ct.to_markdown(TABLES_DIR / "attack_archetypes_by_segment.md", floatfmt=".1f")

    # Temporal evolution across 6 monthly blocks (~30 days each)
    t0 = df_tx["TransactionDT"].min()
    fraud["month_bin"] = np.clip(((fraud["TransactionDT"] - t0) / (30.5 * 86400.0)).astype(int) + 1, 1, 6)
    mt = pd.crosstab(fraud["month_bin"], fraud["archetype"], normalize="index") * 100.0
    mt.to_csv(TABLES_DIR / "attack_archetypes_temporal.csv")

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 200})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ct.plot(kind="bar", stacked=True, ax=ax1, colormap="Set2", edgecolor="black", linewidth=0.4)
    ax1.set_title("Fraud Attack Archetypes by ProductCD Channel")
    ax1.set_ylabel("Share of Segment Frauds (%)")
    ax1.set_xlabel("ProductCD Segment")
    ax1.tick_params(axis="x", rotation=0)
    ax1.legend(fontsize=7.5, loc="lower right")

    mt.plot(kind="line", marker="o", linewidth=2.0, ax=ax2, colormap="Set2")
    ax2.set_title("Temporal Evolution of Fraud Archetypes (Months 1-6)")
    ax2.set_ylabel("Share of Monthly Frauds (%)")
    ax2.set_xlabel("Chronological Month (30-day bins)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_attack_archetype_evolution.png")
    plt.close(fig)

    # 4. Model-level Permutation Attribution Shift across Warmup vs Mid vs Late
    model_cols = ["TransactionAmt", "C1", "C13", "C14", "D1", "D15", "dist1", "has_identity"]
    X_all = df_tx[model_cols].fillna(-1.0)
    y_all = df_tx["isFraud"].to_numpy()
    n = len(df_tx)
    slices = {
        "Warmup (d0-21)": (0, 88_581),
        "Mid-Stream (d60-110)": (200_000, 350_000),
        "Late-Stream (d130-182)": (440_000, n),
    }
    imp_dict = {}
    for lbl, (lo, hi) in slices.items():
        X_s = X_all.iloc[lo:hi]
        y_s = y_all[lo:hi]
        clf = HistGradientBoostingClassifier(max_iter=60, max_depth=5, random_state=42)
        clf.fit(X_s, y_s)
        # Evaluate importance on a 20k sub-sample of that slice for speed
        sub_n = min(20_000, len(X_s))
        perm = permutation_importance(
            clf, X_s.iloc[:sub_n], y_s[:sub_n], n_repeats=3, random_state=42, scoring="average_precision"
        )
        imp_dict[lbl] = perm.importances_mean

    imp_df = pd.DataFrame(imp_dict, index=model_cols)
    rho_wm, _ = spearmanr(imp_df["Warmup (d0-21)"], imp_df["Mid-Stream (d60-110)"])
    rho_wl, _ = spearmanr(imp_df["Warmup (d0-21)"], imp_df["Late-Stream (d130-182)"])
    imp_df.loc["Spearman_rho_vs_Warmup", :] = [1.0, round(float(rho_wm), 4), round(float(rho_wl), 4)]
    imp_df.to_csv(TABLES_DIR / "model_attribution_shift.csv")
    imp_df.to_markdown(TABLES_DIR / "model_attribution_shift.md", floatfmt=".4f")


def analyze_paysim_chains() -> None:
    df = pd.read_csv(PAYSIM_CSV, nrows=200_000)
    fraud = df[df["isFraud"] == 1].copy()
    tr_f = fraud[fraud["type"] == "TRANSFER"]
    co_f = fraud[fraud["type"] == "CASH_OUT"]

    # Check exact full-balance drain (oldbalanceOrg == amount & newbalanceOrig == 0)
    full_drain_tr = float(((tr_f["oldbalanceOrg"] - tr_f["amount"]).abs() < 1e-2).mean() * 100.0) if len(tr_f) else 0.0
    full_drain_co = float(((co_f["oldbalanceOrg"] - co_f["amount"]).abs() < 1e-2).mean() * 100.0) if len(co_f) else 0.0
    # Check matching (step, amount) pairs between fraudulent TRANSFER and CASH_OUT
    paired = pd.merge(
        tr_f[["step", "amount", "nameDest"]],
        co_f[["step", "amount", "nameOrig"]],
        on=["step", "amount"],
        how="inner",
    )

    out = pd.DataFrame([
        {
            "total_rows": len(df),
            "total_frauds": len(fraud),
            "transfer_frauds": len(tr_f),
            "cashout_frauds": len(co_f),
            "other_type_frauds": int(len(fraud) - len(tr_f) - len(co_f)),
            "pct_transfer_full_drain": round(full_drain_tr, 1),
            "pct_cashout_full_drain": round(full_drain_co, 1),
            "matched_step_amount_pairs": len(paired),
        }
    ])
    out.to_csv(TABLES_DIR / "paysim_attack_chains.csv", index=False)
    out.to_markdown(TABLES_DIR / "paysim_attack_chains.md", index=False)
    out.to_latex(TABLES_DIR / "paysim_attack_chains.tex", index=False)


def main() -> None:
    analyze_ieee_archetypes()
    analyze_paysim_chains()
    print("Completed deep Point 6 archetype, PaySim chain, and attribution-shift analysis.")


if __name__ == "__main__":
    main()
