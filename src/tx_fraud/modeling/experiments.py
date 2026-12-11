from __future__ import annotations

import argparse
import json
import time

import duckdb
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import polars as pl
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer

from tx_fraud.config import load_config
from tx_fraud.features.offline import ID_SELECT_COLUMNS, TX_SELECT_COLUMNS
from tx_fraud.features.schema import CATEGORICAL_FEATURES, MODEL_FEATURES, encode_dataframe
from tx_fraud.modeling.metrics import (
    compute_classification_metrics,
    evaluate_economic_policy,
)


def _time_single_row_latency(fn, X_sample: np.ndarray, runs: int = 500) -> dict[str, float]:
    latencies_ms: list[float] = []
    for i in range(runs):
        row = X_sample[i : i + 1]
        t0 = time.perf_counter()
        fn(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def _compute_30d_velocity_features(config_path: str) -> tuple[pl.DataFrame, float, dict]:
    cfg = load_config(config_path)
    tx_path = (cfg.raw_dir / cfg.transaction_file).as_posix()
    id_path = (cfg.raw_dir / cfg.identity_file).as_posix()

    t0 = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    tx_cols_sql = ", ".join(f"t.{c}" for c in TX_SELECT_COLUMNS)
    id_cols_sql = ", ".join(f"i.{c}" for c in ID_SELECT_COLUMNS if c != "TransactionID")
    con.execute(
        f"""
        CREATE TEMP TABLE raw_30d AS
        SELECT
            {tx_cols_sql},
            {id_cols_sql},
            COALESCE(CAST(CAST(t.card1 AS BIGINT) AS VARCHAR), 'na')
                || '_'
                || COALESCE(CAST(CAST(t.card2 AS BIGINT) AS VARCHAR), 'na') AS entity_id
        FROM read_csv_auto('{tx_path}', sample_size=20000) t
        LEFT JOIN read_csv_auto('{id_path}', sample_size=20000) i
          ON t.TransactionID = i.TransactionID
        """
    )
    w30d = 30 * 86400
    w7d = 7 * 86400
    df_30d = pl.from_arrow(
        con.sql(
            f"""
            SELECT
                curr.TransactionID,
                COUNT(prev.TransactionID)::DOUBLE AS tx_count_30d,
                COALESCE(SUM(prev.TransactionAmt), 0.0)::DOUBLE AS tx_sum_30d,
                COUNT(
                    CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w7d}
                         THEN prev.TransactionID END
                )::DOUBLE AS avg_7d_window_items
            FROM raw_30d curr
            LEFT JOIN raw_30d prev
              ON curr.entity_id = prev.entity_id
             AND prev.TransactionDT >= curr.TransactionDT - {w30d}
             AND (
                 prev.TransactionDT < curr.TransactionDT
                 OR (
                     prev.TransactionDT = curr.TransactionDT
                     AND prev.TransactionID < curr.TransactionID
                 )
             )
            GROUP BY curr.TransactionID
            """
        ).to_arrow_table()
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    stats = {
        "mean_items_7d": round(float(df_30d["avg_7d_window_items"].mean()), 2),
        "mean_items_30d": round(float(df_30d["tx_count_30d"].mean()), 2),
        "p99_items_30d": round(float(df_30d["tx_count_30d"].quantile(0.99)), 2),
    }
    return df_30d.select(["TransactionID", "tx_count_30d", "tx_sum_30d"]), elapsed_sec, stats


def run_rejected_experiments(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    meta = json.loads((cfg.artifacts_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    vocab = meta["categorical_vocab"]

    train_df = pl.read_parquet(cfg.processed_dir / "train.parquet")
    val_df = pl.read_parquet(cfg.processed_dir / "val.parquet")
    oot_df = pl.read_parquet(cfg.processed_dir / "oot.parquet")

    X_train = encode_dataframe(train_df, vocab)
    y_train = train_df["isFraud"].to_numpy().astype(np.int64)
    X_val = encode_dataframe(val_df, vocab)
    y_val = val_df["isFraud"].to_numpy().astype(np.int64)
    X_oot = encode_dataframe(oot_df, vocab)
    y_oot = oot_df["isFraud"].to_numpy().astype(np.int64)
    amt_oot = oot_df["TransactionAmt"].to_numpy().astype(np.float64)

    n_num = len(MODEL_FEATURES) - len(CATEGORICAL_FEATURES)
    cat_indices = list(range(n_num, len(MODEL_FEATURES)))

    results: dict[str, dict] = {}

    # Baseline reference: Champion ONNX single-event latency
    sess_champ = ort.InferenceSession(
        str(cfg.artifacts_dir / "champion.onnx"), providers=["CPUExecutionProvider"]
    )
    champ_input = sess_champ.get_inputs()[0].name
    champ_lat = _time_single_row_latency(
        lambda r: sess_champ.run(None, {champ_input: r}), X_oot, runs=500
    )
    results["champion_reference_latency"] = {
        "onnx_size_mb": round((cfg.artifacts_dir / "champion.onnx").stat().st_size / 1e6, 3),
        "single_row_latency": champ_lat,
    }

    # Hypothesis 1a: class_weight='balanced' (~28x positive weight)
    gbm_bal = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=cfg.random_state,
        n_jobs=-1,
        verbose=-1,
    )
    gbm_bal.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=cat_indices,
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    bal_probs = gbm_bal.predict_proba(X_oot)[:, 1]
    bal_metrics = compute_classification_metrics(y_oot, bal_probs)
    results["exp_1a_class_weight_balanced"] = {
        "oot_metrics": {k: round(v, 6) for k, v in bal_metrics.items()},
        "mean_pred_prob": round(float(np.mean(bal_probs)), 5),
        "policy_at_0_5_cutoff": evaluate_economic_policy(
            y_oot, bal_probs, amt_oot, 0.5, cfg.review_cost_usd, cfg.fraud_recovery_rate
        ),
    }

    # Hypothesis 1b: SMOTE oversampling (sampling_strategy=0.25) on median-imputed train set
    imp = SimpleImputer(strategy="median")
    X_train_imp = imp.fit_transform(X_train)
    X_val_imp = imp.transform(X_val)
    X_oot_imp = imp.transform(X_oot)
    smote = SMOTE(sampling_strategy=0.25, random_state=cfg.random_state)
    X_smote, y_smote = smote.fit_resample(X_train_imp, y_train)
    gbm_smote = lgb.LGBMClassifier(
        n_estimators=1500,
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
    gbm_smote.fit(
        X_smote,
        y_smote,
        eval_set=[(X_val_imp, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    smote_probs = gbm_smote.predict_proba(X_oot_imp)[:, 1]
    results["exp_1b_smote_0_25"] = {
        "resampled_train_rows": int(len(y_smote)),
        "resampled_pos_rate": round(float(np.mean(y_smote)), 4),
        "oot_metrics": {
            k: round(v, 6) for k, v in compute_classification_metrics(y_oot, smote_probs).items()
        },
        "mean_pred_prob": round(float(np.mean(smote_probs)), 5),
        "policy_at_0_5_cutoff": evaluate_economic_policy(
            y_oot, smote_probs, amt_oot, 0.5, cfg.review_cost_usd, cfg.fraud_recovery_rate
        ),
    }

    # Hypothesis 2: Heavy 3-model ensemble (deep LGBM-127 + wide LGBM-63 + HistGradientBoosting)
    gbm_deep = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=127,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        random_state=cfg.random_state + 1,
        n_jobs=-1,
        verbose=-1,
    )
    gbm_deep.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=cat_indices,
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    gbm_wide = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=95,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=cfg.random_state + 2,
        n_jobs=-1,
        verbose=-1,
    )
    gbm_wide.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=cat_indices,
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=63,
        random_state=cfg.random_state,
    )
    hgb.fit(X_train, y_train)

    ens_probs = (
        gbm_deep.predict_proba(X_oot)[:, 1]
        + gbm_wide.predict_proba(X_oot)[:, 1]
        + hgb.predict_proba(X_oot)[:, 1]
    ) / 3.0

    # Measure Python ensemble single-row inference latency (n_jobs=1 to avoid thread spawn bias)
    gbm_deep.set_params(n_jobs=1)
    gbm_wide.set_params(n_jobs=1)
    ens_lat = _time_single_row_latency(
        lambda r: (
            gbm_deep.predict_proba(r)[:, 1]
            + gbm_wide.predict_proba(r)[:, 1]
            + hgb.predict_proba(r)[:, 1]
        )
        / 3.0,
        X_oot,
        runs=200,
    )
    ens_metrics = compute_classification_metrics(y_oot, ens_probs)
    results["exp_2_heavy_3model_ensemble"] = {
        "oot_metrics": {k: round(v, 6) for k, v in ens_metrics.items()},
        "single_row_latency": ens_lat,
    }

    # Hypothesis 3: Extending velocity lookback from 7d to 30d
    df_30d, query_sec_30d, vel_stats = _compute_30d_velocity_features(config_path)
    tr_30 = train_df.join(df_30d, on="TransactionID", how="left")
    va_30 = val_df.join(df_30d, on="TransactionID", how="left")
    oo_30 = oot_df.join(df_30d, on="TransactionID", how="left")

    def _add_30d_cols(df: pl.DataFrame, X_base: np.ndarray) -> np.ndarray:
        c30 = df["tx_count_30d"].to_numpy().astype(np.float32)
        s30 = df["tx_sum_30d"].to_numpy().astype(np.float32)
        amt = df["TransactionAmt"].to_numpy().astype(np.float32)
        mean_30 = np.divide(s30, np.maximum(c30, 1.0))
        ratio = np.where(
            (c30 > 0) & (mean_30 > 0), np.divide(amt, np.maximum(mean_30, 1e-6)), 1.0
        ).astype(np.float32)
        return np.column_stack([X_base, c30, s30, ratio])

    X_tr_30 = _add_30d_cols(tr_30, X_train)
    X_va_30 = _add_30d_cols(va_30, X_val)
    X_oo_30 = _add_30d_cols(oo_30, X_oot)
    gbm_30d = lgb.LGBMClassifier(
        n_estimators=1500,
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
    gbm_30d.fit(
        X_tr_30,
        y_train,
        eval_set=[(X_va_30, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=cat_indices,
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    probs_30d = gbm_30d.predict_proba(X_oo_30)[:, 1]
    metrics_30d = compute_classification_metrics(y_oot, probs_30d)
    results["exp_3_30d_velocity_window"] = {
        "duckdb_30d_query_sec": query_sec_30d,
        "window_cardinality_stats": vel_stats,
        "oot_metrics": {k: round(v, 6) for k, v in metrics_30d.items()},
    }

    out_path = cfg.reports_dir / "rejected_experiments.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rejected hypothesis experiments")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    res = run_rejected_experiments(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
