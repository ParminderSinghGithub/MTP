"""
Factorial Controls & Adaptive Baseline Runner (Local CPU, Sequential).

Runs ONE configuration at a time on IEEE-CIS (88,581 warmup / 501,959 stream):
  - Placebo_noswap: P3 with no_swap=True and a size-distribution-matched
                    random partition (probabilities fitted strictly on warmup
                    ProductCD, seed=42), evaluated across real ProductCD segments.
  - HAT:            River HoeffdingAdaptiveTreeClassifier (grace_period=200,
                    delta=1e-7, seed=42) in incremental P0 mode.

Usage:
  .venv\\Scripts\\python.exe scripts/run_factorial_baselines.py --policy Placebo_noswap
  .venv\\Scripts\\python.exe scripts/run_factorial_baselines.py --policy HAT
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
from src.adaptation.retrainer import RetrainingEngine
from src.data.loader import load_ieee_cis
from src.data.preprocessing import StreamingPreprocessor
from src.drift.monitor import DriftMonitor
from src.evaluation.metrics import StreamingMetricsTracker
from src.models.base_learner import HoeffdingAdaptiveTreeLearner, HoeffdingTreeLearner
from src.pipeline.runner import PrequentialRunner
from scripts.run_pilot_audit import _ece_10bin, _recall_at_fpr


def make_size_matched_placebo_segments(
    real_segments: pd.Series,
    warmup_size: int,
    seed: int = 42,
) -> pd.Series:
    """Create a size-distribution-matched random partition from warmup frequencies."""
    warmup_counts = real_segments.iloc[:warmup_size].astype(str).value_counts(normalize=True)
    labels = warmup_counts.index.tolist()
    probs = warmup_counts.to_numpy(dtype=np.float64)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    assigned = rng.choice(labels, size=len(real_segments), replace=True, p=probs)
    return pd.Series(assigned, index=real_segments.index, dtype=str)


def evaluate_and_save(
    policy_tag: str,
    policy_str: str,
    no_swap: bool,
    wall_time_s: float,
    records: List[Any],
    real_seg_stream: np.ndarray,
    extra_meta: Dict[str, Any],
) -> None:
    y_true_all = np.array([r.y_true for r in records], dtype=np.int32)
    y_prob_all = np.array([r.y_prob for r in records], dtype=np.float64)

    pooled_ap = float(average_precision_score(y_true_all, y_prob_all))
    pooled_roc = float(roc_auc_score(y_true_all, y_prob_all))
    pooled_brier = float(brier_score_loss(y_true_all, y_prob_all))
    pooled_ece = _ece_10bin(y_true_all, y_prob_all)

    seg_rows: List[Dict[str, Any]] = []
    total_n = len(y_true_all)
    total_pos = int(y_true_all.sum())
    sample_weighted_ap = 0.0
    pos_weighted_ap = 0.0

    for s in sorted(np.unique(real_seg_stream)):
        m = real_seg_stream == s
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
            "segment": str(s),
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
        "no_swap": no_swap,
        "wall_time_s": round(wall_time_s, 2),
        "n_stream": total_n,
        "n_fraud": total_pos,
        "pooled_pr_auc": round(pooled_ap, 6),
        "sample_weighted_pr_auc": round(sample_weighted_ap, 6),
        "pos_weighted_pr_auc": round(pos_weighted_ap, 6),
        "pooled_roc_auc": round(pooled_roc, 6),
        "pooled_brier": round(pooled_brier, 6),
        "pooled_ece_10bin": round(pooled_ece, 6),
        "segments": seg_rows,
        **extra_meta,
    }

    out_dir = ROOT / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"pilot_ecal_{policy_tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Consolidate all pilot_ecal_*.json into unified factorial tables
    files = sorted(glob.glob(str(out_dir / "pilot_ecal_*.json")))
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

    print(
        f"  Completed {policy_tag} in {summary['wall_time_s']}s | "
        f"Pooled AP={pooled_ap:.5f} | Sample-Wtd AP={sample_weighted_ap:.5f} | "
        f"Pos-Wtd AP={pos_weighted_ap:.5f}"
    )


def run_factorial_baseline(policy_tag: str) -> None:
    print(f"[Factorial Baselines] Running {policy_tag} (sequential, single-thread)...")
    t0 = time.perf_counter()

    preproc_path = ROOT / "outputs" / "checkpoints" / "streaming_preprocessor_ieee_cis.json"
    with open(preproc_path, "r", encoding="utf-8") as f:
        preproc = StreamingPreprocessor.from_dict(json.load(f))

    df_raw = load_ieee_cis(ROOT / "datasets" / "ieee_cis", split="train", join_identity=True)
    df_raw = df_raw.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    X, y, real_seg = preproc.transform(df_raw)
    del df_raw
    gc.collect()

    n_warmup = 88_581
    real_seg_stream = real_seg.iloc[n_warmup:].astype(str).to_numpy()

    if policy_tag == "Placebo_noswap":
        placebo_seg = make_size_matched_placebo_segments(real_seg, warmup_size=n_warmup, seed=42)
        runner = PrequentialRunner.from_config(
            policy_str="P3",
            detector_str="adwin",
            grace_period=200,
            delta=1e-7,
            window_size=10_000,
            n_interval=10_000,
            detector_kwargs={"delta": 0.002},
            segment_aware=True,
            seed=42,
            p0_mode="incremental",
            diagnostic_horizon=500,
            no_swap=True,
        )
        res = runner.run(X=X, y=y, segment=placebo_seg, warmup_size=n_warmup)
        extra = {
            "partition_type": "size_matched_random_placebo_seed42",
            "n_drift_triggers": len(res.adaptation_log),
            "latency_p50_ms": round(res.latency_percentiles.get("p50", 0.0) * 1000, 4),
            "latency_p95_ms": round(res.latency_percentiles.get("p95", 0.0) * 1000, 4),
        }
        p_str, ns = "P3", True
    elif policy_tag == "HAT":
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
        res = runner.run(X=X, y=y, segment=real_seg, warmup_size=n_warmup)
        extra = {
            "learner": "HoeffdingAdaptiveTreeClassifier(grace_period=200, delta=1e-7, seed=42)",
            "latency_p50_ms": round(res.latency_percentiles.get("p50", 0.0) * 1000, 4),
            "latency_p95_ms": round(res.latency_percentiles.get("p95", 0.0) * 1000, 4),
        }
        p_str, ns = "HAT", False
    else:
        raise ValueError(f"Unsupported --policy '{policy_tag}'")

    del X, y, real_seg
    gc.collect()

    evaluate_and_save(
        policy_tag=policy_tag,
        policy_str=p_str,
        no_swap=ns,
        wall_time_s=time.perf_counter() - t0,
        records=res.records,
        real_seg_stream=real_seg_stream,
        extra_meta=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Factorial Controls & HAT Baseline")
    parser.add_argument("--policy", required=True, choices=["Placebo_noswap", "HAT"])
    args = parser.parse_args()
    run_factorial_baseline(args.policy)


if __name__ == "__main__":
    main()
