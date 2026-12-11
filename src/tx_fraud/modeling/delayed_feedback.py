from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import polars as pl

from tx_fraud.config import load_config
from tx_fraud.features.schema import CATEGORICAL_FEATURES, MODEL_FEATURES, encode_dataframe
from tx_fraud.modeling.metrics import (
    compute_classification_metrics,
    evaluate_economic_policy,
    find_capacity_threshold,
)


def run_delayed_feedback_simulation(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    meta = json.loads((cfg.artifacts_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    vocab = meta["categorical_vocab"]
    fixed_threshold = float(meta["champion_capacity_threshold"])
    n_trees = max(300, int(meta.get("best_iteration", 400)))

    train_df = pl.read_parquet(cfg.processed_dir / "train.parquet")
    val_df = pl.read_parquet(cfg.processed_dir / "val.parquet")
    oot_df = pl.read_parquet(cfg.processed_dir / "oot.parquet")

    hist_df = pl.concat([train_df, val_df]).sort(["TransactionDT", "TransactionID"])
    X_hist = encode_dataframe(hist_df, vocab)
    y_hist = hist_df["isFraud"].to_numpy().astype(np.int64)
    dt_hist = hist_df["TransactionDT"].to_numpy().astype(np.int64)
    t_deploy = int(dt_hist.max())

    X_oot = encode_dataframe(oot_df, vocab)
    y_oot = oot_df["isFraud"].to_numpy().astype(np.int64)
    amt_oot = oot_df["TransactionAmt"].to_numpy().astype(np.float64)

    n_num = len(MODEL_FEATURES) - len(CATEGORICAL_FEATURES)
    cat_indices = list(range(n_num, len(MODEL_FEATURES)))

    scenarios: list[tuple[str, int, str]] = [
        ("oracle_0d_delay", 0, "naive"),
        ("delay_14d_naive", 14, "naive"),
        ("delay_30d_naive", 30, "naive"),
        ("delay_30d_censored", 30, "censor"),
    ]

    results: dict[str, dict] = {}
    for name, delay_days, mode in scenarios:
        cutoff = t_deploy - delay_days * 86400
        if delay_days == 0:
            X_fit, y_fit = X_hist, y_hist
            corrupted_frauds = 0
        elif mode == "naive":
            unmatured = dt_hist > cutoff
            y_fit = y_hist.copy()
            corrupted_frauds = int(np.sum((y_hist == 1) & unmatured))
            y_fit[unmatured] = 0
            X_fit = X_hist
        else:
            matured = dt_hist <= cutoff
            X_fit = X_hist[matured]
            y_fit = y_hist[matured]
            corrupted_frauds = 0

        gbm = lgb.LGBMClassifier(
            n_estimators=n_trees,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=cfg.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        gbm.fit(X_fit, y_fit, categorical_feature=cat_indices)
        oot_probs = gbm.predict_proba(X_oot)[:, 1]

        metrics = compute_classification_metrics(y_oot, oot_probs)
        # Also evaluate policy if operating at a fixed score threshold calibrated on oracle scores
        cap_tau = find_capacity_threshold(oot_probs, cfg.alert_capacity_rate)
        econ_at_fixed = evaluate_economic_policy(
            y_oot,
            oot_probs,
            amt_oot,
            fixed_threshold,
            cfg.review_cost_usd,
            cfg.fraud_recovery_rate,
        )

        results[name] = {
            "delay_days": delay_days,
            "mode": mode,
            "train_rows": int(len(y_fit)),
            "observed_frauds": int(np.sum(y_fit)),
            "corrupted_recent_frauds": corrupted_frauds,
            "mean_pred_prob_oot": round(float(np.mean(oot_probs)), 5),
            "oot_dynamic_0_5pct_tau": round(cap_tau, 5),
            "metrics": {k: round(v, 6) for k, v in metrics.items()},
            "fixed_threshold_policy": econ_at_fixed,
        }

    out_path = cfg.reports_dir / "delayed_feedback.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate 14d and 30d chargeback label delay")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    res = run_delayed_feedback_simulation(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
