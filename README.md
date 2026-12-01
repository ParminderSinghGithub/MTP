# Segment-Aware Adaptation Under Concept Drift in Streaming Financial Fraud Detection: Isolating Categorical Specialization from Model Replacement

## Problem Statement
Streaming financial fraud detection operates under severe class imbalance and continuous concept drift. While drift-triggered retraining policies are widely used to refresh models after distribution shifts, replacing a mature online model with a freshly trained sliding-window model can discard accumulated structural knowledge and degrade predictive performance. This repository provides a controlled, leakage-free prequential benchmarking framework that factorially separates **domain-categorical segmentation** from **sliding-window model replacement**, audits **cross-segment score calibration**, and evaluates **adaptation mechanisms** across natural and controlled synthetic drift regimes.

## Repository Structure
```text
├── .github/workflows/    # CI test pipeline
├── configs/              # Experiment YAML configurations
├── datasets/             # Local datasets (git-ignored: IEEE-CIS, PaySim, ULB)
├── docs/internal/        # Private research documentation (git-ignored)
├── outputs/              # Checkpoints, metrics, tables, and figures (git-ignored)
├── scripts/              # Sequential local-CPU experiment & artifact scripts
├── src/                  # Core prequential streaming, drift, adaptation, and evaluation modules
└── tests/                # Pytest unit & integration test suite (183 tests passing)
```

## Quick Start
```powershell
.venv\Scripts\python.exe -m pytest
```
- **Audit & Calibration:** `scripts/run_pilot_audit.py`
- **Factorial Baselines (`Placebo_noswap`, `HAT`):** `scripts/run_factorial_baselines.py`
- **Controlled Synthetic Drift (`sudden`, `gradual`, `recurring`, `localized`):** `scripts/run_controlled_drift.py`
- **Secondary Dataset Robustness (`PaySim`):** `scripts/run_paysim_robustness.py`
- **Artifact Generation:** `scripts/generate_factorial_artifacts.py`, `scripts/generate_drift_artifacts.py`
