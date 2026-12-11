from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
import psycopg
from scipy.special import expit, logit

from tx_fraud.config import load_config
from tx_fraud.features.schema import encode_dataframe

MONITORED_FEATURES: list[str] = [
    "TransactionAmt",
    "log_amt",
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_7d",
    "tx_sum_7d",
    "time_since_prev_tx",
    "amt_to_avg_7d",
    "C1",
    "C13",
    "D1",
    "D15",
    "dist1",
    "id_02",
]


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population / Characteristic Stability Index with missing-value bin."""
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)

    exp_nan = np.isnan(exp_arr)
    act_nan = np.isnan(act_arr)
    exp_valid = exp_arr[~exp_nan]
    act_valid = act_arr[~act_nan]

    if len(exp_valid) == 0 or len(act_valid) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_valid, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_valid, bins=edges)
    act_counts, _ = np.histogram(act_valid, bins=edges)

    has_missing = (exp_nan.sum() > 0) or (act_nan.sum() > 0)
    if has_missing:
        exp_counts = np.append(exp_counts, int(exp_nan.sum()))
        act_counts = np.append(act_counts, int(act_nan.sum()))

    exp_pct = np.maximum(exp_counts / max(len(exp_arr), 1), eps)
    act_pct = np.maximum(act_counts / max(len(act_arr), 1), eps)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


def _psi_status(val: float) -> str:
    if val >= 0.25:
        return "significant_drift"
    if val >= 0.10:
        return "moderate_shift"
    return "stable"


def _score_matrix(
    sess: ort.InferenceSession,
    X: np.ndarray,
    calibration: dict,
    batch_size: int = 8192,
) -> np.ndarray:
    input_name = sess.get_inputs()[0].name
    preds: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        batch = X[start : start + batch_size]
        raw = sess.run(None, {input_name: batch})[1][:, 1]
        preds.append(raw)
    raw_all = np.concatenate(preds).astype(np.float64)

    mode = calibration.get("selected", "raw")
    if mode == "platt":
        platt = calibration["platt"]
        clipped = np.clip(raw_all, 1e-6, 1.0 - 1e-6)
        return expit(platt["coef"] * logit(clipped) + platt["intercept"])
    if mode == "isotonic":
        iso = calibration["isotonic"]
        return np.interp(raw_all, iso["x_thresholds"], iso["y_thresholds"])
    return raw_all


def run_drift_report(
    config_path: str = "configs/config.yaml",
    postgres_dsn: str | None = None,
) -> dict:
    cfg = load_config(config_path)
    meta = json.loads((cfg.artifacts_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    vocab = meta["categorical_vocab"]

    train_df = pl.read_parquet(cfg.processed_dir / "train.parquet")
    oot_df = pl.read_parquet(cfg.processed_dir / "oot.parquet")

    feature_csi: dict[str, dict] = {}
    for col in MONITORED_FEATURES:
        psi_val = calculate_psi(
            train_df[col].to_numpy(),
            oot_df[col].to_numpy(),
        )
        feature_csi[col] = {"csi": psi_val, "status": _psi_status(psi_val)}

    sess = ort.InferenceSession(
        str(cfg.artifacts_dir / "champion.onnx"), providers=["CPUExecutionProvider"]
    )
    X_train = encode_dataframe(train_df, vocab)
    train_scores = _score_matrix(sess, X_train, meta["calibration"])

    oot_npz = np.load(cfg.artifacts_dir / "oot_eval_scores.npz")
    oot_scores = oot_npz["champion_oot_probs"]
    score_psi = calculate_psi(train_scores, oot_scores)

    report: dict = {
        "reference_split": "train",
        "target_split": "oot",
        "score_psi": {"psi": score_psi, "status": _psi_status(score_psi)},
        "feature_csi": feature_csi,
    }

    if postgres_dsn:
        with psycopg.connect(postgres_dsn) as conn:
            rows = conn.execute(
                "SELECT champion_score FROM scoring_decisions ORDER BY id"
            ).fetchall()
        if rows:
            replay_scores = np.array([r[0] for r in rows], dtype=np.float64)
            replay_psi = calculate_psi(train_scores, replay_scores)
            report["replay_postgres_score_psi"] = {
                "n_rows": len(rows),
                "psi": replay_psi,
                "status": _psi_status(replay_psi),
            }

    out_path = Path(cfg.reports_dir) / "drift_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSI/CSI drift report")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--postgres-dsn", default=None)
    args = parser.parse_args()
    res = run_drift_report(args.config, postgres_dsn=args.postgres_dsn)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
