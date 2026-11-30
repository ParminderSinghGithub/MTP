"""
Controlled Synthetic Drift (E3/E4) Runner (Local CPU, Chunked & Resumable).

Evaluates P0, P2, P3_noswap, P3, and HAT across controlled exogenous drift
regimes (sudden, gradual, recurring, localized) on IEEE-CIS (88,581 warmup +
60,000 stream transactions, t_drift=25,000).

Hardware Safety:
  - Single-thread execution (OMP/OPENBLAS/MKL=1)
  - Loads & preprocesses IEEE-CIS slice once per invocation, then runs sequentially
  - Skips already-completed JSONs in outputs/metrics/stage8_e3/ (resumable)
  - Calls gc.collect() and optional --cooldown-s pause between jobs

Usage:
  .venv\\Scripts\\python.exe scripts/run_controlled_drift.py --regimes sudden --policies P0 P2 P3_noswap P3 HAT --seeds 42 --cooldown-s 15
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

from src.adaptation.policy import PolicyManager
from src.data.loader import load_ieee_cis
from src.data.preprocessing import StreamingPreprocessor
from src.drift.injection import E3DriftConfig, SyntheticDriftInjector
from src.drift.monitor import DriftMonitor
from src.evaluation.event_metrics import compute_event_centered_metrics
from src.evaluation.metrics import StreamingMetricsTracker
from src.models.base_learner import HoeffdingAdaptiveTreeLearner
from src.pipeline.runner import PrequentialRunner

OUT_DIR = ROOT / "outputs" / "metrics" / "controlled_drift"
TABLES_DIR = ROOT / "outputs" / "tables"

DEFAULT_FEATURE_PAIRS = [("C1", "C2"), ("C3", "C4"), ("card1", "card2")]


def build_drift_config(regime: str, seed: int) -> E3DriftConfig:
    return E3DriftConfig(
        regime=regime,
        t_drift=25_000,
        transition_width=5_000,
        recurrence_period=25_000,
        target_segment="C",
        segment_col="ProductCD",
        feature_pairs=DEFAULT_FEATURE_PAIRS,
        seed=seed,
    )


def run_single_job(
    X_base: pd.DataFrame,
    y_base: pd.Series,
    seg_base: pd.Series,
    warmup_size: int,
    regime: str,
    policy_tag: str,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = build_drift_config(regime, seed)
    injector = SyntheticDriftInjector(cfg)
    X_drifted, y_drifted, seg_drifted, _ = injector.inject_dataframe(
        X_base, y_base, seg_base, warmup_size=warmup_size
    )

    if policy_tag == "HAT":
        def _hat_factory() -> HoeffdingAdaptiveTreeLearner:
            return HoeffdingAdaptiveTreeLearner(grace_period=200, delta=1e-7, seed=seed)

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
            "P2": ("P2", False, False, 10_000),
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
            seed=seed,
            p0_mode="incremental",
            diagnostic_horizon=500,
            no_swap=no_swap,
        )

    res = runner.run(X=X_drifted, y=y_drifted, segment=seg_drifted, warmup_size=warmup_size)
    wall_s = round(time.perf_counter() - t0, 2)

    ev_global = compute_event_centered_metrics(
        records=res.records,
        drift_event_log=res.drift_event_log,
        adaptation_log=res.adaptation_log,
        drift_config=cfg,
        horizon=5_000,
        recovery_window=1_000,
        recovery_tolerance=0.05,
        filter_segment=None,
        warmup_size=warmup_size,
    )
    out: Dict[str, Any] = {
        "regime": regime,
        "policy_tag": policy_tag,
        "seed": seed,
        "wall_time_s": wall_s,
        "n_adaptations": len([a for a in res.adaptation_log if a.get("replacement_performed", True)]),
        "n_triggers": len(res.adaptation_log),
        "n_drift_events": len(res.drift_event_log),
        "latency_p95_ms": round(res.latency_percentiles.get("p95", 0.0) * 1000, 4),
        "global_event_metrics": ev_global.as_dict(),
    }

    if regime == "localized":
        ev_seg_c = compute_event_centered_metrics(
            records=res.records,
            drift_event_log=res.drift_event_log,
            adaptation_log=res.adaptation_log,
            drift_config=cfg,
            horizon=5_000,
            recovery_window=1_000,
            recovery_tolerance=0.05,
            filter_segment="C",
            warmup_size=warmup_size,
        )
        out["target_segment_c_metrics"] = ev_seg_c.as_dict()

    del X_drifted, y_drifted, seg_drifted, res
    gc.collect()
    return out


def consolidate_results() -> None:
    files = sorted(glob.glob(str(OUT_DIR / "*.json")))
    if not files:
        return
    rows = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        g = d["global_event_metrics"]
        row = {
            "regime": d["regime"],
            "policy_tag": d["policy_tag"],
            "seed": d["seed"],
            "wall_time_s": d["wall_time_s"],
            "n_adaptations": d["n_adaptations"],
            "full_stream_pr_auc": g["full_stream_pr_auc"],
            "pre_drift_pr_auc": g["pre_drift_pr_auc"],
            "post_drift_pr_auc": g["post_drift_pr_auc"],
            "delta_pr_auc": g["delta_pr_auc"],
            "detection_delay": g["detection_delay"],
            "recovery_time": g["recovery_time"],
            "total_retrain_time_post_s": g["total_retrain_time_post_s"],
            "latency_p95_ms": d["latency_p95_ms"],
        }
        if "target_segment_c_metrics" in d:
            sc = d["target_segment_c_metrics"]
            row["seg_c_pre_pr_auc"] = sc["pre_drift_pr_auc"]
            row["seg_c_post_pr_auc"] = sc["post_drift_pr_auc"]
            row["seg_c_delta_pr_auc"] = sc["delta_pr_auc"]
            row["seg_c_full_pr_auc"] = sc["full_stream_pr_auc"]
        rows.append(row)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "controlled_drift_all_runs.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Drift (E3/E4) Runner")
    parser.add_argument("--regimes", nargs="+", default=["sudden"], choices=["sudden", "gradual", "recurring", "localized"])
    parser.add_argument("--policies", nargs="+", default=["P0", "P2", "P3_noswap", "P3", "HAT"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 123])
    parser.add_argument("--stream-limit", type=int, default=60_000)
    parser.add_argument("--cooldown-s", type=int, default=10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    warmup_size = 88_581
    total_rows = warmup_size + args.stream_limit

    print(f"[Controlled Drift] Loading IEEE-CIS slice (warmup={warmup_size}, stream={args.stream_limit})...")
    preproc_path = ROOT / "outputs" / "checkpoints" / "streaming_preprocessor_ieee_cis.json"
    with open(preproc_path, "r", encoding="utf-8") as f:
        preproc = StreamingPreprocessor.from_dict(json.load(f))

    df_raw = load_ieee_cis(ROOT / "datasets" / "ieee_cis", split="train", join_identity=True)
    df_raw = df_raw.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True).iloc[:total_rows]
    X_base, y_base, seg_base = preproc.transform(df_raw)
    del df_raw
    gc.collect()

    jobs = [(r, p, s) for r in args.regimes for p in args.policies for s in args.seeds]
    for idx, (regime, policy_tag, seed) in enumerate(jobs):
        out_path = OUT_DIR / f"e3_{regime}_{policy_tag}_seed{seed}.json"
        if out_path.exists():
            print(f"  [Skip] {out_path.name} already exists.")
            continue
        print(f"  [Run {idx+1}/{len(jobs)}] regime={regime}, policy={policy_tag}, seed={seed}...")
        result = run_single_job(X_base, y_base, seg_base, warmup_size, regime, policy_tag, seed)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        g = result["global_event_metrics"]
        print(
            f"    Done in {result['wall_time_s']}s | Full AP={g['full_stream_pr_auc']} | "
            f"Pre={g['pre_drift_pr_auc']} | Post={g['post_drift_pr_auc']} | "
            f"RecTime={g['recovery_time']}"
        )
        consolidate_results()
        if args.cooldown_s > 0 and idx < len(jobs) - 1:
            time.sleep(args.cooldown_s)

    consolidate_results()
    print("[Controlled Drift] Chunk complete.")


if __name__ == "__main__":
    main()
