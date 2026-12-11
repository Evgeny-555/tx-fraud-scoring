# ADR 001: ONNX Runtime for Model Serving

## Status
Accepted

## Context
Online fraud scoring must execute both the LightGBM champion and LogisticRegression shadow model per request under strict CPU latency bounds, without bundling training libraries or sklearn preprocessing graphs inside hot-path serving workers.

## Decision
Export both `LightGBM` (`champion.onnx`, 6.41 MB) and `LogisticRegression` (`shadow_logreg.onnx`, 15.7 KB) to ONNX and execute them via `onnxruntime` (`CPUExecutionProvider`, `intra_op_num_threads=1`). Categorical vocabularies, Platt calibration parameters, and operational thresholds are stored in `feature_metadata.json`.

## Consequences
- Single-row CPU inference runs at `0.130 ms` p50 and `0.833 ms` p99 (`< 4e-7` discrepancy vs native predictors), compared to `15.075 ms` p50 / `17.825 ms` p99 for a 3-model Python ensemble.
- Decouples serving workers from LightGBM/scikit-learn runtime upgrades.
- Trade-off: `feature_metadata.json` and `.onnx` artifacts must be deployed atomically so vocabularies and Platt coefficients stay aligned.
