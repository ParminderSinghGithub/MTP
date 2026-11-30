"""
Bounded PaySim Robustness Check (Local CPU, Sequential, Memory-Safe).

Tests whether the core IEEE-CIS findings (P3_noswap >= P0 > P3, plus
small-segment boundary conditions) generalize to a second streaming financial
dataset (PaySim, segmented by transaction `type`).

Memory-safe: reads a bounded chronological prefix (default 200,000 rows:
50,000 warmup + 150,000 evaluation stream) to respect 8 GB RAM limits.

Usage:
  .venv\\Scripts\\python.exe scripts/run_paysim_robustness.py --policy P0
  .venv\\Scripts\\python.exe scripts/run_paysim_robustness.py --policy P3_noswap
  .venv\\Scripts\\python.exe scripts/run_paysim_robustness.py --policy P3
  .venv\\Scripts\\python.exe scripts/run_paysim_robustness.py --policy HAT
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.adaptation.policy import PolicyManager
from src.data.preprocessing import StreamingPreprocessor
from src.drift.monitor import DriftMonitor
from src.evaluation.metrics import StreamingMetricsTracker
from src.models.base_learner import HoeffdingAdaptiveTreeLearner
from src.pipeline.runner import PrequentialRunner
from scripts.run_pilot_audit import _ece_10bin, _recall_at_fpr

OUT_DIR = ROOT / "outputs" / "metrics" / "paysim"
TABLES_DIR = ROOT / "outputs" / "tables"


def run_paysim(policy_tag: str, warmup_size: int = 50_000, stream_limit: int = 150_000) -> None:
    print(f"[PaySim Robustness] Running {policy_tag} (warmup={warmup_size}, stream={stream_limit})...")
    t0 = time.perf_counter()

    csv_path = ROOT / "datasets" / "paysim" / "PS_20174392719_1491204439457_log.csv"
    df_raw = pd.read_csv(csv_path, nrows=warmup_size + stream_limit)
    df_raw = df_raw.sort_values("step", kind="mergesort").reset_index(drop=True)

    # Drop high-cardinality string IDs (nameOrig, nameDest) to keep HoeffdingTree purely numeric/categorical
    drop_cols = [c for c in ("nameOrig", "nameDest") if c in df_raw.columns]
    if drop_cols:
        df_raw = df_raw.drop(columns=drop_cols)

    preproc = StreamingPreprocessor(dataset_name="paysim", scale_features=False)
    preproc.fit(df_raw.iloc[:warmup_size])
    X, y, seg = preproc.transform(df_raw)
    del df_raw
    gc.collect()

    seg_stream = seg.iloc[warmup_size:].astype(str).to_numpy()

    if policy_tag == "HAT":
        def _hat_factory() -> HoeffdingAdaptiveTreeLearner:
            return HoeffdingAdaptiveTreeLearner(grace_period=200, delta=1e-7, seed=42)

        learner = _hat_factory()
        monitor = DriftMonitor(detector_type="adwin", segment_aware=False, detector_kwargs={"delta": 0.002})
        policy = PolicyManager(policy="P0", retrain_fn=None, drift_monitor=monitor, memory_buffer=None)
        metrics = StreamingMetricsTracker(track_latency=True)
        runner = PrequentialRunner(
            learner=learner,
            retrainer=None,
            drift_monitor=monitor,
            policy_manager=policy,
            metrics_tracker=metrics,
            policy_name="P0",
            detector_type="adwin",
            learner_factory=_hat_factory,
            p0_mode="incremental",
        )
    else:
        tag_map = {
            "P0": ("P0", False, False, None),
            "P3_noswap": ("P3", True, True, 10_000),
            "P3": ("P3", True, False, 10_000),
        }
        p_str, seg_aware, no_swap, w_size = tag_map[policy_tag]
        runner = PrequentialRunner.from_config(
            policy_str=p_str,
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

    res = runner.run(X=X, y=y, segment=seg, warmup_size=warmup_size)
    wall_s = round(time.perf_counter() - t0, 2)
    del X, y, seg
    gc.collect()

    y_true_all = np.array([r.y_true for r in res.records], dtype=np.int32)
    y_prob_all = np.array([r.y_prob for r in res.records], dtype=np.float64)

    pooled_ap = float(average_precision_score(y_true_all, y_prob_all))
    pooled_roc = float(roc_auc_score(y_true_all, y_prob_all))
    pooled_brier = float(brier_score_loss(y_true_all, y_prob_all))
    pooled_ece = _ece_10bin(y_true_all, y_prob_all)

    seg_rows: List[Dict[str, Any]] = []
    total_n = len(y_true_all)
    total_pos = int(y_true_all.sum())
    sample_wtd_ap = 0.0
    pos_wtd_ap = 0.0

    for s in sorted(np.unique(seg_stream)):
        m = seg_stream == s
        yt = y_true_all[m]
        yp = y_prob_all[m]
        n_s = int(m.sum())
        pos_s = int(yt.sum())
        ap_s = float(average_precision_score(yt, yp)) if pos_s > 0 else 0.0
        roc_s = float(roc_auc_score(yt, yp)) if (0 < pos_s < n_s) else None
        sample_wtd_ap += (n_s / total_n) * ap_s
        if total_pos > 0:
            pos_wtd_ap += (pos_s / total_pos) * ap_s
        seg_rows.append({
            "policy_tag": policy_tag,
            "segment": s,
            "n_samples": n_s,
            "n_fraud": pos_s,
            "base_rate": round(pos_s / n_s, 6) if n_s else 0.0,
            "pr_auc": round(ap_s, 6),
            "roc_auc": round(roc_s, 6) if roc_s is not None else None,
            "brier": round(float(brier_score_loss(yt, yp)), 6),
            "ece_10bin": round(_ece_10bin(yt, yp), 6),
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "PaySim",
        "policy_tag": policy_tag,
        "wall_time_s": wall_s,
        "n_warmup": warmup_size,
        "n_stream": total_n,
        "n_fraud": total_pos,
        "n_adaptations": len([a for a in res.adaptation_log if a.get("replacement_performed", True)]),
        "pooled_pr_auc": round(pooled_ap, 6),
        "sample_weighted_pr_auc": round(sample_wtd_ap, 6),
        "pos_weighted_pr_auc": round(pos_wtd_ap, 6),
        "pooled_roc_auc": round(pooled_roc, 6),
        "pooled_brier": round(pooled_brier, 6),
        "pooled_ece_10bin": round(pooled_ece, 6),
        "latency_p50_ms": round(res.latency_percentiles.get("p50", 0.0) * 1000, 4),
        "latency_p95_ms": round(res.latency_percentiles.get("p95", 0.0) * 1000, 4),
        "segments": seg_rows,
    }
    with open(OUT_DIR / f"paysim_{policy_tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Consolidate PaySim tables
    files = sorted(glob.glob(str(OUT_DIR / "paysim_*.json")))
    agg_rows = []
    all_segs = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        agg_rows.append({
            "policy_tag": d["policy_tag"],
            "pooled_pr_auc": d["pooled_pr_auc"],
            "sample_weighted_pr_auc": d["sample_weighted_pr_auc"],
            "pos_weighted_pr_auc": d["pos_weighted_pr_auc"],
            "pooled_roc_auc": d["pooled_roc_auc"],
            "n_adaptations": d["n_adaptations"],
            "wall_time_s": d["wall_time_s"],
            "latency_p95_ms": d["latency_p95_ms"],
        })
        all_segs.extend(d["segments"])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(TABLES_DIR / "paysim_robustness_summary.csv", index=False)
    agg_df.to_markdown(TABLES_DIR / "paysim_robustness_summary.md", index=False, floatfmt=".5f")
    agg_df.to_latex(TABLES_DIR / "paysim_robustness_summary.tex", index=False, float_format="%.5f")
    pd.DataFrame(all_segs).to_csv(TABLES_DIR / "paysim_per_segment.csv", index=False)

    print(
        f"  Completed PaySim {policy_tag} in {wall_s}s | "
        f"Pooled AP={pooled_ap:.5f} | Sample-Wtd AP={sample_wtd_ap:.5f} | Pos-Wtd AP={pos_wtd_ap:.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded PaySim Robustness Runner")
    parser.add_argument("--policy", required=True, choices=["P0", "P3_noswap", "P3", "HAT"])
    args = parser.parse_args()
    run_paysim(args.policy)


if __name__ == "__main__":
    main()
