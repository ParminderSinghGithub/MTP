"""
Event-Level Mechanism & Cross-Segment Calibration Audit Script (Local CPU, Sequential).

Modes:
  1. event-audit:
     Reconciles objective1_artifacts_live.zip and objective1_runs/*.json,
     deduplicates seed42/seed101, separates replacement_performed=True (224)
     from no_swap=True (103), and tests whether n_fraud_window (N_pos)
     predicts delta_ap after controlling for segment, window_size, and prevalence.

  2. calibration-audit:
     Runs a SINGLE policy (--policy P0 | P3_noswap | P3) on IEEE-CIS using the
     frozen warmup preprocessor, then computes pooled, per-segment, and
     segment-weighted PR-AUC, calibration metrics (mean_pred vs base_rate,
     Brier, ECE), Recall@FPR, and (for P3) segment-filtered H=500 delta_ap.

Usage:
  .venv\\Scripts\\python.exe scripts/run_pilot_audit.py --mode event-audit
  .venv\\Scripts\\python.exe scripts/run_pilot_audit.py --mode calibration-audit --policy P0
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

# Enforce single-thread execution for thermal/CPU safety on local hardware
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from src.data.loader import load_ieee_cis
from src.data.preprocessing import StreamingPreprocessor
from src.pipeline.runner import PrequentialRunner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    if idx < 0:
        return 0.0
    return float(tpr[idx])


def _ece_10bin(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _compute_segment_filtered_delta_ap(
    records: List[Any],
    adaptation_log: List[Dict[str, Any]],
    n_warmup: int,
    horizon: int = 500,
) -> List[Dict[str, Any]]:
    """Compute within-segment H=500 pre/post AP for P3 adaptation events."""
    by_seg: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        seg = rec.segment_key or "__none__"
        by_seg.setdefault(seg, []).append(idx)

    # Map tx_index -> position in records
    tx_to_pos = {rec.tx_index: idx for idx, rec in enumerate(records)}

    enriched: List[Dict[str, Any]] = []
    for ev in adaptation_log:
        seg = ev.get("scope", "__none__")
        tx_idx = ev.get("tx_index")
        pos = tx_to_pos.get(tx_idx)
        seg_indices = by_seg.get(seg, [])
        if pos is None or not seg_indices:
            enriched.append({**ev, "seg_pre_ap": None, "seg_post_ap": None, "seg_delta_ap": None})
            continue

        # Find position within seg_indices
        import bisect
        seg_pos = bisect.bisect_left(seg_indices, pos)
        pre_idxs = seg_indices[max(0, seg_pos - horizon + 1) : seg_pos + 1]
        post_idxs = seg_indices[seg_pos + 1 : seg_pos + 1 + horizon]

        def _ap(idxs: List[int]) -> Optional[float]:
            if not idxs:
                return None
            yt = [records[k].y_true for k in idxs]
            yp = [records[k].y_prob for k in idxs]
            if sum(yt) == 0:
                return 0.0
            return float(average_precision_score(yt, yp))

        sp = _ap(pre_idxs)
        sq = _ap(post_idxs)
        sd = round(sq - sp, 6) if (sp is not None and sq is not None) else None
        enriched.append({
            **ev,
            "seg_pre_ap": round(sp, 6) if sp is not None else None,
            "seg_post_ap": round(sq, 6) if sq is not None else None,
            "seg_delta_ap": sd,
            "seg_pre_n": len(pre_idxs),
            "seg_post_n": len(post_idxs),
        })
    return enriched


# ---------------------------------------------------------------------------
# Mode 1: Event Audit
# ---------------------------------------------------------------------------

def run_event_audit() -> None:
    print("[Event Audit] Running Event Audit & ZIP Provenance Check...")
    zip_path = ROOT / "outputs" / "objective1_artifacts_live.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            has_w5k = any("W5000" in n or (
                n.startswith("runs/run_P") and "_W10000" not in n and "_W20000" not in n and "P0" not in n
            ) for n in names)
            print(f"  ZIP {zip_path.name}: {len(names)} entries; contains W=5,000 JSONs? {has_w5k}")
    else:
        has_w5k = False
        print("  ZIP not found.")

    run_files = sorted(glob.glob(str(ROOT / "outputs" / "checkpoints" / "objective1_runs" / "*seed42.json")))
    rows: List[Dict[str, Any]] = []
    for fp in run_files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        policy = d.get("policy")
        w_size = d.get("window_size")
        no_swap = bool(d.get("no_swap", False))
        for ev in d.get("adaptation_log", []):
            comp_pre = ev.get("model_complexity_pre") or {}
            comp_post = ev.get("model_complexity_post") or {}
            rows.append({
                "file": os.path.basename(fp),
                "policy": policy,
                "window_size": w_size,
                "no_swap": no_swap,
                "tx_index": ev.get("tx_index"),
                "scope": ev.get("scope"),
                "replacement_performed": ev.get("replacement_performed", True),
                "n_samples_window": ev.get("n_samples_window"),
                "n_fraud_window": ev.get("n_fraud_window"),
                "fraud_prevalence_window": ev.get("fraud_prevalence_window"),
                "pre_ap": ev.get("pre_ap"),
                "post_ap": ev.get("post_ap"),
                "delta_ap": ev.get("delta_ap"),
                "horizon_complete": ev.get("horizon_complete"),
                "nodes_pre": comp_pre.get("n_nodes"),
                "nodes_post": comp_post.get("n_nodes"),
            })

    df = pd.DataFrame(rows)
    out_csv = ROOT / "outputs" / "tables" / "pilot_event_audit.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    rep = df[df["replacement_performed"] == True].copy()
    noswap = df[df["replacement_performed"] == False].copy()

    lines = [
        "# Pilot Event Audit Summary (Deduplicated `seed42`)",
        "",
        f"- **W=5,000 JSONs in `objective1_artifacts_live.zip`:** `{has_w5k}` (historical W=5,000 summary preserved in `objective1_table1_predictive_summary.csv`).",
        f"- **Deduplicated Replacement Events (`replacement_performed=True`):** `{len(rep)}`",
        f"  - Negative `delta_ap` count: `{int((rep['delta_ap'] < 0).sum())}` / `{len(rep)}` (`{(rep['delta_ap'] < 0).mean()*100:.2f}%`)",
        f"  - Mean `delta_ap`: `{rep['delta_ap'].mean():.6f}` (median `{rep['delta_ap'].median():.6f}`)",
        f"- **Deduplicated No-Swap Trigger Events (`replacement_performed=False`):** `{len(noswap)}`",
        f"  - Negative `delta_ap` count: `{int((noswap['delta_ap'] < 0).sum())}` / `{len(noswap)}` (`{(noswap['delta_ap'] < 0).mean()*100:.2f}%`)",
        f"  - Mean `delta_ap`: `{noswap['delta_ap'].mean():.6f}` (median `{noswap['delta_ap'].median():.6f}`)",
        "",
        "## Breakdown by Policy & Window Size (Replacement Events Only)",
        "",
        "| Policy | Window Size | Events | Mean N_pos | Min N_pos | Max N_pos | Mean delta_ap | % Negative |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (pol, ws), g in rep.groupby(["policy", "window_size"]):
        lines.append(
            f"| {pol} | {ws} | {len(g)} | {g['n_fraud_window'].mean():.1f} | "
            f"{int(g['n_fraud_window'].min())} | {int(g['n_fraud_window'].max())} | "
            f"{g['delta_ap'].mean():.6f} | {(g['delta_ap'] < 0).mean()*100:.1f}% |"
        )

    # Mechanism checks on replacement events
    valid = rep.dropna(subset=["n_fraud_window", "delta_ap", "n_samples_window", "fraud_prevalence_window"]).copy()
    corr_npos = float(valid["n_fraud_window"].corr(valid["delta_ap"]))
    corr_prev = float(valid["fraud_prevalence_window"].corr(valid["delta_ap"]))
    corr_nsamp = float(valid["n_samples_window"].corr(valid["delta_ap"]))

    # OLS controlling for policy, window_size, scope, n_samples_window, fraud_prevalence_window
    X_ols = pd.get_dummies(valid[["policy", "scope"]], drop_first=True, dtype=float)
    X_ols["window_size"] = valid["window_size"].astype(float)
    X_ols["n_samples_window"] = valid["n_samples_window"].astype(float)
    X_ols["fraud_prevalence_window"] = valid["fraud_prevalence_window"].astype(float)
    X_ols["log1p_npos"] = np.log1p(valid["n_fraud_window"].astype(float))
    X_ols["const"] = 1.0
    y_ols = valid["delta_ap"].astype(float).to_numpy()
    beta, *_ = np.linalg.lstsq(X_ols.to_numpy(), y_ols, rcond=None)
    resid = y_ols - X_ols.to_numpy() @ beta
    n_obs, p_vars = X_ols.shape
    s2 = float((resid @ resid) / max(1, n_obs - p_vars))
    cov = s2 * np.linalg.pinv(X_ols.to_numpy().T @ X_ols.to_numpy())
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stats = beta / se
    col_list = list(X_ols.columns)
    idx_npos = col_list.index("log1p_npos")

    # P3-only quartiles of n_fraud_window
    p3_rep = valid[valid["policy"] == "P3"].copy()
    lines.extend([
        "",
        "## Minority-Sufficiency Mechanism Check (Replacement Events)",
        "",
        f"- Pearson `r(n_fraud_window, delta_ap)` = `{corr_npos:.4f}`",
        f"- Pearson `r(fraud_prevalence_window, delta_ap)` = `{corr_prev:.4f}`",
        f"- Pearson `r(n_samples_window, delta_ap)` = `{corr_nsamp:.4f}`",
        f"- Controlled OLS (`delta_ap ~ log1p(n_fraud_window) + policy + scope + window_size + n_samples_window + fraud_prevalence_window`):",
        f"  - `beta(log1p_npos)` = `{beta[idx_npos]:.6f}`, `SE` = `{se[idx_npos]:.6f}`, `t` = `{t_stats[idx_npos]:.3f}`",
        "",
        "### P3 Segment-Specific Replacement Events (`N={}`):".format(len(p3_rep)),
        "",
        "| Scope | Events | Mean N_pos | Min N_pos | Max N_pos | Mean delta_ap (global H=500) | % Negative |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sc, g in p3_rep.groupby("scope"):
        lines.append(
            f"| {sc} | {len(g)} | {g['n_fraud_window'].mean():.1f} | "
            f"{int(g['n_fraud_window'].min())} | {int(g['n_fraud_window'].max())} | "
            f"{g['delta_ap'].mean():.6f} | {(g['delta_ap'] < 0).mean()*100:.1f}% |"
        )

    out_md = ROOT / "outputs" / "tables" / "pilot_event_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved {out_csv} and {out_md}")


# ---------------------------------------------------------------------------
# Mode 2: Calibration & Within-Segment Audit
# ---------------------------------------------------------------------------

def run_calibration_audit(policy_tag: str) -> None:
    tag_map = {
        "P0": ("P0", False, False, 10_000),
        "P3_noswap": ("P3", True, True, 10_000),
        "P3": ("P3", True, False, 10_000),
    }
    if policy_tag not in tag_map:
        raise ValueError(f"Unsupported --policy '{policy_tag}'. Choose from {list(tag_map)}")
    policy_str, seg_aware, no_swap, w_size = tag_map[policy_tag]

    print(f"[Calibration Audit] Running Calibration Audit for {policy_tag} (sequential, single-thread)...")
    t0 = time.perf_counter()

    preproc_path = ROOT / "outputs" / "checkpoints" / "streaming_preprocessor_ieee_cis.json"
    with open(preproc_path, "r", encoding="utf-8") as f:
        preproc = StreamingPreprocessor.from_dict(json.load(f))

    df_raw = load_ieee_cis(ROOT / "datasets" / "ieee_cis", split="train", join_identity=True)
    df_raw = df_raw.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    X, y, seg = preproc.transform(df_raw)
    del df_raw
    gc.collect()

    n_warmup = 88_581
    runner = PrequentialRunner.from_config(
        policy_str=policy_str,
        detector_str="adwin",
        grace_period=200,
        delta=1e-7,
        window_size=w_size,
        n_interval=10_000,
        detector_kwargs={"delta": 0.002},
        segment_aware=seg_aware,
        seed=42,
        p0_mode="incremental",
        diagnostic_horizon=500,
        no_swap=no_swap,
    )
    res = runner.run(X=X, y=y, segment=seg, warmup_size=n_warmup)
    del X, y, seg
    gc.collect()

    y_true_all = np.array([r.y_true for r in res.records], dtype=np.int32)
    y_prob_all = np.array([r.y_prob for r in res.records], dtype=np.float64)
    seg_all = np.array([r.segment_key or "__none__" for r in res.records])

    pooled_ap = float(average_precision_score(y_true_all, y_prob_all))
    pooled_roc = float(roc_auc_score(y_true_all, y_prob_all))
    pooled_brier = float(brier_score_loss(y_true_all, y_prob_all))
    pooled_ece = _ece_10bin(y_true_all, y_prob_all)

    seg_rows: List[Dict[str, Any]] = []
    total_n = len(y_true_all)
    total_pos = int(y_true_all.sum())
    sample_weighted_ap = 0.0
    pos_weighted_ap = 0.0

    for s in sorted(np.unique(seg_all)):
        m = seg_all == s
        yt = y_true_all[m]
        yp = y_prob_all[m]
        n_s = int(m.sum())
        pos_s = int(yt.sum())
        base_rate = pos_s / n_s if n_s > 0 else 0.0
        ap_s = float(average_precision_score(yt, yp)) if pos_s > 0 else 0.0
        roc_s = float(roc_auc_score(yt, yp)) if (pos_s > 0 and pos_s < n_s) else None
        r_1pct = _recall_at_fpr(yt, yp, 0.01)
        r_5pct = _recall_at_fpr(yt, yp, 0.05)
        brier_s = float(brier_score_loss(yt, yp))
        ece_s = _ece_10bin(yt, yp)
        mean_pred_s = float(yp.mean())

        sample_weighted_ap += (n_s / total_n) * ap_s
        if total_pos > 0:
            pos_weighted_ap += (pos_s / total_pos) * ap_s

        seg_rows.append({
            "policy_tag": policy_tag,
            "segment": s,
            "n_samples": n_s,
            "n_fraud": pos_s,
            "base_rate": round(base_rate, 6),
            "mean_pred_prob": round(mean_pred_s, 6),
            "pr_auc": round(ap_s, 6),
            "roc_auc": round(roc_s, 6) if roc_s is not None else None,
            "recall_at_1pct_fpr": round(r_1pct, 6) if r_1pct is not None else None,
            "recall_at_5pct_fpr": round(r_5pct, 6) if r_5pct is not None else None,
            "brier": round(brier_s, 6),
            "ece_10bin": round(ece_s, 6),
        })

    summary = {
        "policy_tag": policy_tag,
        "policy": policy_str,
        "window_size": w_size,
        "no_swap": no_swap,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "n_stream": total_n,
        "n_fraud": total_pos,
        "pooled_pr_auc": round(pooled_ap, 6),
        "sample_weighted_pr_auc": round(sample_weighted_ap, 6),
        "pos_weighted_pr_auc": round(pos_weighted_ap, 6),
        "pooled_roc_auc": round(pooled_roc, 6),
        "pooled_brier": round(pooled_brier, 6),
        "pooled_ece_10bin": round(pooled_ece, 6),
        "segments": seg_rows,
    }

    if policy_tag == "P3":
        enriched_events = _compute_segment_filtered_delta_ap(
            res.records, res.adaptation_log, n_warmup=n_warmup, horizon=500
        )
        summary["p3_segment_filtered_events"] = enriched_events

    out_dir = ROOT / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"pilot_ecal_{policy_tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Rebuild combined CSV/MD from all completed pilot_ecal_*.json
    _consolidate_calibration_tables()
    print(f"  Completed {policy_tag} in {summary['wall_time_s']}s | Pooled AP={pooled_ap:.5f} | Sample-Wtd AP={sample_weighted_ap:.5f} | Pos-Wtd AP={pos_weighted_ap:.5f}")


def _consolidate_calibration_tables() -> None:
    files = sorted(glob.glob(str(ROOT / "outputs" / "metrics" / "pilot_ecal_*.json")))
    if not files:
        return
    all_seg_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        agg_rows.append({
            "policy_tag": d["policy_tag"],
            "pooled_pr_auc": d["pooled_pr_auc"],
            "sample_weighted_pr_auc": d["sample_weighted_pr_auc"],
            "pos_weighted_pr_auc": d["pos_weighted_pr_auc"],
            "pooled_roc_auc": d["pooled_roc_auc"],
            "pooled_brier": d["pooled_brier"],
            "pooled_ece_10bin": d["pooled_ece_10bin"],
        })
        all_seg_rows.extend(d["segments"])

    pd.DataFrame(all_seg_rows).to_csv(ROOT / "outputs" / "tables" / "pilot_calibration_segments.csv", index=False)
    pd.DataFrame(agg_rows).to_csv(ROOT / "outputs" / "tables" / "pilot_calibration_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Event & Calibration Audit Script")
    parser.add_argument("--mode", required=True, choices=["event-audit", "calibration-audit"])
    parser.add_argument("--policy", default="P0", choices=["P0", "P3_noswap", "P3"])
    args = parser.parse_args()

    if args.mode == "event-audit":
        run_event_audit()
    elif args.mode == "calibration-audit":
        run_calibration_audit(args.policy)


if __name__ == "__main__":
    main()

