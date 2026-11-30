# Segment-Aware Adaptation under Concept Drift in Streaming Financial Fraud Detection

*(Provisional Working Title: "Segment-Aware Adaptation under Concept Drift: Isolating Model Replacement Effects and Minority-Class Sufficiency in Streaming Fraud Detection")*

## Project Overview
This repository contains the **local, script-based Python pipeline**, adaptation policies, drift-injection infrastructure, and verified benchmark artifacts for an M.Tech thesis (Candidate: Parminder Singh, Target Completion: April 2027) investigating **model adaptation and retraining policies for streaming financial fraud detection under concept drift**.

The research focuses on a single, unified scientific contribution—backed by a complete thesis dissertation and **one solid, publication-grade research paper**—that:
1. Factorially separates **categorical segmentation** (`ProductCD` in IEEE-CIS) from **sliding-window model replacement** (`retrain_window`).
2. Audits **cross-segment score calibration** and within-segment discrimination under severe class imbalance.
3. Tests whether **recent minority-class sufficiency ($N_{\text{pos}}$)** explains harmful replacements and conditionally justifies a bounded gated-replacement policy (`P4`).
4. Validates robustness under **controlled synthetic drift regimes** (`Sudden`, `Gradual`, `Recurring`, `Localized`) and established adaptive baselines (`HAT`).

## Execution Philosophy: Local CPU, Script-First & Thermal-Safe
- **No Notebooks / No Kaggle:** All experiments, diagnostics, and analyses are executed via reproducible Python CLI scripts under `scripts/` and `src/`.
- **Hardware-Safe Chunked Execution:** Designed for local CPU execution (8-core / 8 GB RAM class hardware) using single-process sequential runs (`n_jobs=1`), explicit garbage collection, resumable manifests (`ExperimentManifest`), and configurable cooldown pauses between runs to prevent thermal throttling.

## Repository Structure
```text
Thesis/
├── .github/workflows/    # CI configuration
├── configs/              # Experiment YAML configurations (e.g., e3_regimes.yaml)
├── datasets/             # Local datasets (git-ignored: IEEE-CIS, PaySim, ULB)
├── docs/internal/        # Private working research docs & history (git-ignored)
├── outputs/              # Checkpoints, metrics, tables, figures, and history/
├── scripts/              # Terminal-based CLI experiment & analysis runners
├── src/                  # Core Python modules (data, streaming, models, drift, adaptation, evaluation, pipeline)
└── tests/                # Pytest unit & integration test suite (183 tests passing)
```

## Setup & Verification
- **Python Environment:** Python 3.12+ (`.venv`), River, Scikit-Learn, Pandas, NumPy, PyYAML, Psutil, Pytest.
- **Run Test Suite:**
  ```powershell
  .venv\Scripts\python.exe -m pytest
  ```
- **CLI Experiment & Artifact Scripts (`scripts/`):**
  - `scripts/run_pilot_audit.py` — Event-level mechanism (`--mode event-audit`) & cross-segment calibration (`--mode calibration-audit`)
  - `scripts/run_factorial_baselines.py` — Size-matched random partition (`Placebo_noswap`) & `HAT` baselines
  - `scripts/run_controlled_drift.py` — Controlled synthetic drift (`sudden`, `gradual`, `recurring`, `localized`)
  - `scripts/generate_factorial_artifacts.py` & `scripts/generate_drift_artifacts.py` — Publication tables (CSV/MD/LaTeX) & figures
- **Core Pipeline Modules (`src/`):**
  - `src/pipeline/runner.py` (`PrequentialRunner`)
  - `src/adaptation/policy.py` (`PolicyManager`: `P0`–`P3`, `M3 no_swap`)
  - `src/adaptation/retrainer.py` (`RetrainingEngine`)
  - `src/drift/monitor.py` & `src/drift/injection.py`
  - `src/evaluation/metrics.py`, `src/evaluation/event_metrics.py`, `src/evaluation/statistics.py`

## Datasets
1. **IEEE-CIS Fraud Detection** (Primary benchmark: 590,540 train rows, `88,581` warmup / `501,959` evaluation stream, `ProductCD` segments).
2. **PaySim** (Available locally for bounded robustness validation).
3. **ULB Credit Card Fraud** (Available locally for fast smoke-testing).
