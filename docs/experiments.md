# Experiments and Rejected Hypotheses

All experiments below were evaluated on the chronological Out-of-Time (OOT) split (`118,107` transactions, `4,063` frauds, `3.44%` base rate, `41.88` days) using the same feature schema and validation-calibrated capacity rules.

## Baseline, Champion, and Calibration Comparison (OOT)

| Variant | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1.0% FPR | Brier Score |
| --- | --- | --- | --- | --- | --- |
| `LogisticRegression` (Winsor + OHE) | 0.3370 | 0.8259 | 23.01% | 28.48% | 0.02726 |
| `LightGBM` (raw) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02301 |
| `LightGBM + Platt` (Champion) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02305 |
| `LightGBM + Isotonic` | 0.4929 | 0.9054 | 34.38% | 39.82% | 0.02315 |

Notes on calibration:
- Selecting a calibrator in-sample on full `Val` favors `IsotonicRegression` (`val Brier = 0.02147` vs `0.02212` raw), which overfits step boundaries and degrades OOT PR-AUC (`0.5044 -> 0.4929`) and OOT Brier (`0.02301 -> 0.02315`).
- Splitting `Val` chronologically (`val_fit` -> `val_sel`) picks `Platt` (`val_sel Brier = 0.021119` vs `0.021649` raw), preserving exact rank order on OOT while avoiding isotonic step overfitting.

## Rejected Hypotheses

### 1. Aggressive Class Reweighting and SMOTE Oversampling

Hypothesis: counteracting the `28.5:1` class imbalance during training improves rare-fraud recall.

| Variant | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Brier Score | Mean Pred Prob | Alert Rate @ 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Champion (`LightGBM + Platt`) | 0.5044 | 0.9058 | 34.85% | 0.02305 | 0.0368 | 1.69% (`1,991` alerts) |
| `class_weight="balanced"` | 0.4814 | 0.8902 | 33.25% | 0.03249 | 0.0800 | 3.94% (`4,648` alerts) |
| `SMOTE` (ratio 0.25 + median imp) | 0.4968 | 0.8986 | 35.17% | 0.02299 | 0.0307 | 1.46% (`1,719` alerts) |

Decision: **Rejected.**
- `class_weight="balanced"` worsens PR-AUC (`-2.30 pp`), ROC-AUC (`-1.56 pp`), and Brier Score (`+41%`), while inflating predicted probabilities to `2.3x` the actual fraud base rate (`8.00%` vs `3.44%`). A standard `0.5` decision boundary triggers `4,648` alerts (`3.94%` vs `0.50%` queue limit).
- `SMOTE` requires dense imputation before nearest-neighbor synthesis, removing native LightGBM `NaN` handling on MNAR identity/distance columns and reducing overall PR-AUC (`0.5044 -> 0.4968`) and ROC-AUC (`0.9058 -> 0.8986`).

### 2. Heavy 3-Model Ensemble for Online Serving

Hypothesis: blending deep/wide LightGBM models with `HistGradientBoostingClassifier` improves top-end detection enough to justify serving complexity.

| Variant | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Single-Row p50 (ms) | Single-Row p99 (ms) |
| --- | --- | --- | --- | --- | --- |
| Single `champion.onnx` (6.41 MB) | 0.5044 | 0.9058 | 34.85% | 0.130 | 0.833 |
| 3-Model Ensemble (2x LGBM + HGB) | 0.5182 | 0.9095 | 36.65% | 15.075 | 17.825 |

Decision: **Rejected for real-time path.**
- The ensemble adds `+1.38 pp` PR-AUC and `+1.80 pp` Recall @ 0.5% FPR, but increases single-transaction CPU inference latency by `116x` at p50 (`0.130 ms -> 15.075 ms`) and `21.4x` at p99 (`0.833 ms -> 17.825 ms`) and breaks single-artifact ONNX Runtime serving.

### 3. Extending Online Velocity Windows from 7d to 30d

Hypothesis: 30-day entity spend and frequency aggregates capture longer-horizon card compromise patterns.

| Window Config | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Mean ZSET Items / Event | p99 ZSET Items |
| --- | --- | --- | --- | --- | --- |
| 1h / 24h / 7d (Final) | 0.5044 | 0.9058 | 34.85% | 107.37 | -- |
| 1h / 24h / 7d / 30d | 0.5047 | 0.9051 | 34.70% | 386.56 | 2,581 |

Decision: **Rejected.**
- Adding 30-day aggregates produces negligible PR-AUC change (`+0.0003`) while slightly lowering ROC-AUC (`-0.0007`) and Recall @ 0.5% FPR (`-0.15 pp`).
- Retaining 30 days of per-transaction history increases Redis ZSET payload sizes by `3.6x` on average (`107.37 -> 386.56` items, `p99 = 2,581` items scanned per scoring request) and adds `28.16s` to offline DuckDB feature generation.

## Delayed Feedback Sensitivity (14d and 30d Chargeback Delay)

Evaluated by training on `train + val` (`472,433` rows up to `T_deploy = 12,192,900`) and scoring unseen `OOT` (`118,107` rows) with fixed operational threshold `tau = 0.9725`:

| Training Regime | Corrupted Frauds | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Brier Score | Mean Prob | Net Savings (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Oracle (`0d` delay) | 0 | 0.5689 | 0.9224 | 40.12% | 0.02104 | 0.03004 | $18,599.77 |
| Naive `14d` delay | 1,336 | 0.5004 | 0.9097 | 31.90% | 0.02388 | 0.02204 | $9,071.65 |
| Naive `30d` delay | 3,487 | 0.2201 | 0.6892 | 13.00% | 0.03061 | 0.01114 | $4,594.48 |
| Maturity-censored `30d` | 0 (dropped 88,847 rows) | 0.5008 | 0.9046 | 34.90% | 0.02309 | 0.02759 | $17,241.59 |

Naive retraining without label-maturity censoring causes systematic score deflation (`0.0300 -> 0.0111`), collapsing OOT net savings by `75.3%` at a fixed decision threshold under `30d` delay. Excluding unmatured transactions recovers `92.7%` of oracle net savings (`$17,241.59` vs `$18,599.77`) and restores calibration (`Brier = 0.02309`), leaving a `-6.81 pp` PR-AUC staleness gap from missing the latest 30 days of fraud drift.
