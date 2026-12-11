# tx-fraud-scoring

Real-time transaction fraud scoring and streaming feature platform built on IEEE-CIS Fraud Detection (`590,540` transactions, `3.50%` fraud rate, `182` days).

## Problem Statement and Constraints

- **Delayed labels:** Chargeback confirmations arrive weeks after transaction time; naive retraining treats unmatured fraud as benign and collapses calibration.
- **Alert queue capacity:** Manual analyst review is capped at `0.5%` of incoming transaction volume (`$15` review cost per alert, `80%` fraud recovery assumed).
- **Latency budget:** Single-event scoring and stateful sliding-window feature lookups must run in milliseconds without train-serving skew (`<= 1e-5` parity tolerance).

## Data Flow

```
  IEEE-CIS Raw CSVs ──> DuckDB Point-in-Time Engine ──> Train / Val / OOT Parquet
         │                  (1h, 24h, 7d windows)                 │
         │                                                        ▼
         │                                          LightGBM + Platt / LogReg
         │                                            (ONNX Export + Metadata)
         ▼                                                        │
  OOT Event Replay ──> Redpanda (transactions.raw)                │
                             │                                    ▼
                             └──> Consumer ──> FastAPI (/score) <─┴─ Redis ZSET Store
                                                 │                     (1h/24h/7d parity)
                                                 ├──> Champion ONNX (sync response)
                                                 ├──> Shadow LogReg ONNX (async task)
                                                 ├──> PostgreSQL (batched audit log)
                                                 └──> Prometheus / Grafana / PSI-CSI Drift
```

## Measured Results (OOT Split: 118,107 Transactions, 4,063 Frauds)

Chronological split: Train `383,852` (`110.28d`, `3.42%` fraud), Validation `88,581` (`29.84d`, `3.92%` fraud), Out-of-Time Test `118,107` (`41.88d`, `3.44%` fraud).

| Model / Variant | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1.0% FPR | Brier Score | Net Savings (0.5% Cap) |
| --- | --- | --- | --- | --- | --- | --- |
| `LogisticRegression` (Winsor + OHE) | 0.3370 | 0.8259 | 23.01% | 28.48% | 0.02726 | $4,927.66 (`238` alerts) |
| `LightGBM` (raw) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02301 | -- |
| `LightGBM + Platt` (Champion) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02305 | $22,818.01 (`443` alerts, 92.3% prec) |
| `LightGBM + Isotonic` | 0.4929 | 0.9054 | 34.38% | 39.82% | 0.02315 | -- |

At the validation-calibrated `0.5%` queue cutoff (`0.9725`), the Champion generates `443` alerts (`0.375%` rate, `0.030%` FPR, `$29,463.01` prevented loss minus `$6,645.00` review cost). By contrast, an F1-optimal cutoff (`0.2990`) triggers `3,186` alerts (`2.70%` rate, `5.4x` over queue capacity).

### Delayed Feedback Degradation (Train + Val -> OOT)

| Regime | Corrupted Frauds | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Brier Score | Net Savings |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle (`0d` delay) | 0 | 0.5689 | 0.9224 | 40.12% | 0.02104 | $18,599.77 |
| Naive `14d` delay | 1,336 | 0.5004 | 0.9097 | 31.90% | 0.02388 | $9,071.65 |
| Naive `30d` delay | 3,487 | 0.2201 | 0.6892 | 13.00% | 0.03061 | $4,594.48 |
| Maturity-censored `30d` | 0 | 0.5008 | 0.9046 | 34.90% | 0.02309 | $17,241.59 |

### Inference Latency and Load Benchmark

- **ONNX Runtime microbenchmark (`champion.onnx`, single-row CPU):** `p50 = 0.130 ms`, `p95 = 0.457 ms`, `p99 = 0.833 ms` (`< 4e-7` discrepancy vs LightGBM native `predict_proba`).
- **Redpanda end-to-end stream (`2,000` real OOT events):** producer published at `959.4` events/s (`2.085s`); sequential consumer scored all `2,000` events via `FastAPI + ONNX + Docker Redis + PostgreSQL` with `0` errors, `9` alerts (`0.45%` alert rate), client `p50 = 5.28 ms`, `p95 = 6.82 ms`, `p99 = 7.90 ms`. All `2,000` champion + background shadow decisions landed in PostgreSQL (`mean |champion - shadow| = 0.0274`).
- **Docker Compose HTTP `/score` load test (`3,000` real OOT events, `150` warmup, `concurrency=16`, 4-worker `uvicorn` container + `redis:7-alpine` + `postgres:16-alpine`):** `570.15 RPS` (`5.262s`), `0` errors, `11` alerts (`0.367%` alert rate); server handler latency `p50 = 4.28 ms`, `p95 = 9.63 ms`, `p99 = 12.59 ms`; client-observed HTTP latency `p50 = 25.22 ms`, `p95 = 40.34 ms`, `p99 = 51.75 ms` (AMD Ryzen 7 7735H, 16 logical CPUs, 15.2 GB RAM, Windows 11 Docker Desktop).

### Drift Monitoring (`Train` vs `OOT` and Live Replay)

Champion score PSI is `0.0027` (`stable`) on full OOT (`118,107` rows) and `0.0053` (`stable`) on the `2,000` replayed decisions queried from PostgreSQL. Key feature CSI highlights `D15` (`0.1007`, `moderate_shift` due to elapsed account-age delta across months) and `id_02` (`0.0596`, `stable`).

## Diagnostic Plots

![PR Curve and Low-FPR Operating Region](reports/figures/pr_recall_at_fpr.png)

![Delayed Feedback Degradation](reports/figures/delayed_feedback_degradation.png)

![HTTP Scoring Latency Distribution](reports/figures/latency_distribution.png)

## Engineering Documentation

- [Data Audit](docs/data_audit.md) — channel missingness (MNAR), monthly non-stationarity, sub-cent FX signal, and same-second bursts.
- [Rejected Hypotheses and Experiments](docs/experiments.md) — `class_weight="balanced"`, `SMOTE`, heavy 3-model ensemble, and 30d velocity window measurements.
- Architecture Decision Records:
  - [ADR 001: ONNX Runtime Serving](docs/adr/001-onnx-runtime-serving.md)
  - [ADR 002: Thin Redis Feature Layer](docs/adr/002-redis-online-features.md)
  - [ADR 003: Capacity-Constrained Threshold Policy](docs/adr/003-threshold-capacity-policy.md)

## Known Limitations

1. **Multi-worker Prometheus counters:** `scoring-api` runs `uvicorn --workers 4` without `PROMETHEUS_MULTIPROC_DIR`; each `/metrics` scrape reports one worker's local counters rather than an aggregated sum across all four workers.
2. **Composite entity key (`card1_card2`):** IEEE-CIS lacks an explicit `customer_id`. Missing `card2` (`1.51%`) maps to a shared `"na"` bucket, and cross-card account compromises are not linked.
3. **Static cutoff under score drift:** A fixed validation quantile cutoff (`0.9725`) under-alerts when score means shrink under label delay (`94` alerts at `14d` naive delay vs `338` oracle), requiring periodic threshold recalibration.
4. **External metadata dependency:** Categorical vocabularies and Platt coefficients live in `feature_metadata.json` outside `champion.onnx`, so model and metadata artifacts must be deployed atomically.

## Reproducible Setup

```bash
uv sync --extra dev
uv run python -m tx_fraud.data.download
uv run python -m tx_fraud.data.audit
uv run python -m tx_fraud.features.offline
uv run python -m tx_fraud.modeling.train
uv run python -m tx_fraud.modeling.delayed_feedback
uv run python -m tx_fraud.modeling.experiments
uv run python -m tx_fraud.monitoring.drift_report
uv run pytest -v
```

Full containerized stack (Redpanda on `19092`, Redis on `16379`, FastAPI + ONNX on `8000`, PostgreSQL on `15432`, Prometheus on `9090`, Grafana on `3000`):

```bash
docker compose up -d --build
uv run python -m tx_fraud.streaming.replay --limit 2000
uv run python -m tx_fraud.streaming.consumer --max-events 2000
uv run python -m tx_fraud.monitoring.drift_report --postgres-dsn postgresql://fraud:fraud@localhost:15432/fraud_db
uv run python loadtest/benchmark.py --requests 3000 --concurrency 16
```
