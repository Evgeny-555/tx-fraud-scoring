from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as LgbFloatTensorType
from scipy.special import expit, logit
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.algebra.onnx_ops import OnnxMax, OnnxMin
from skl2onnx.common.data_types import FloatTensorType
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tx_fraud.config import load_config
from tx_fraud.features.schema import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    MODEL_FEATURES,
    RAW_NUMERIC_FEATURES,
    encode_dataframe,
    fit_categorical_vocab,
)
from tx_fraud.modeling.metrics import (
    compute_classification_metrics,
    evaluate_economic_policy,
    find_capacity_threshold,
    find_f1_threshold,
)


class FeatureWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric features to empirical train quantiles to stabilize linear logits."""

    def __init__(self, low_q: float = 0.5, high_q: float = 99.5) -> None:
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> FeatureWinsorizer:
        self.low_ = np.nanpercentile(X, self.low_q, axis=0).astype(np.float32)
        self.high_ = np.nanpercentile(X, self.high_q, axis=0).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.low_, self.high_).astype(np.float32)


def _winsorizer_shape(operator) -> None:
    operator.outputs[0].type = FloatTensorType(operator.inputs[0].type.shape)


def _winsorizer_converter(scope, operator, container) -> None:
    x = operator.inputs[0]
    model = operator.raw_operator
    opv = container.target_opset
    capped = OnnxMin(x, model.high_, op_version=opv)
    out = OnnxMax(
        capped,
        model.low_,
        op_version=opv,
        output_names=[operator.outputs[0].full_name],
    )
    out.add_to(scope, container)


update_registered_converter(
    FeatureWinsorizer,
    "TxFraudFeatureWinsorizer",
    _winsorizer_shape,
    _winsorizer_converter,
)


def _normalize_batch_dim(model: onnx.ModelProto) -> onnx.ModelProto:
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        if dims:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "N"
    return model


def fit_platt_calibrator(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    x_logit = logit(clipped).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(x_logit, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return expit(coef * logit(clipped) + intercept)


def verify_onnx_parity(onnx_path: Path, X_sample: np.ndarray, expected: np.ndarray) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X_sample.astype(np.float32)})
    probs = outputs[1][:, 1]
    max_diff = float(np.max(np.abs(probs - expected)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity error {max_diff} exceeds 1e-4 for {onnx_path.name}")
    return max_diff


def train_pipeline(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    train_df = pl.read_parquet(cfg.processed_dir / "train.parquet")
    val_df = pl.read_parquet(cfg.processed_dir / "val.parquet")
    oot_df = pl.read_parquet(cfg.processed_dir / "oot.parquet")

    vocab = fit_categorical_vocab(train_df)

    X_train = encode_dataframe(train_df, vocab)
    y_train = train_df["isFraud"].to_numpy().astype(np.int64)

    X_val = encode_dataframe(val_df, vocab)
    y_val = val_df["isFraud"].to_numpy().astype(np.int64)

    X_oot = encode_dataframe(oot_df, vocab)
    y_oot = oot_df["isFraud"].to_numpy().astype(np.int64)
    amt_oot = oot_df["TransactionAmt"].to_numpy().astype(np.float64)

    n_num = len(MODEL_FEATURES) - len(CATEGORICAL_FEATURES)
    num_indices = list(range(n_num))
    cat_indices = list(range(n_num, len(MODEL_FEATURES)))

    # 1. Baseline: LogisticRegression with median imputation, winsorizing, scaling, and one-hot
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("win", FeatureWinsorizer(low_q=0.5, high_q=99.5)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_indices,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_indices),
        ]
    )
    logreg = Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=500, C=0.5, random_state=cfg.random_state)),
        ]
    )
    logreg.fit(X_train, y_train)
    lr_val_probs = logreg.predict_proba(X_val)[:, 1]
    lr_oot_probs = logreg.predict_proba(X_oot)[:, 1]

    # 2. Champion: LightGBM trained on raw empirical distribution
    gbm = lgb.LGBMClassifier(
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
    gbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=cat_indices,
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    gbm_val_raw = gbm.predict_proba(X_val)[:, 1]
    gbm_oot_raw = gbm.predict_proba(X_oot)[:, 1]

    # 3. Chronological split within val for out-of-sample calibration selection
    mid = len(y_val) // 2
    platt_c_sub, platt_b_sub = fit_platt_calibrator(gbm_val_raw[:mid], y_val[:mid])
    iso_sub = IsotonicRegression(out_of_bounds="clip").fit(gbm_val_raw[:mid], y_val[:mid])

    val_sel_raw = compute_classification_metrics(y_val[mid:], gbm_val_raw[mid:])
    val_sel_platt = compute_classification_metrics(
        y_val[mid:], apply_platt(gbm_val_raw[mid:], platt_c_sub, platt_b_sub)
    )
    val_sel_iso = compute_classification_metrics(y_val[mid:], iso_sub.predict(gbm_val_raw[mid:]))

    platt_coef, platt_intercept = fit_platt_calibrator(gbm_val_raw, y_val)
    gbm_val_platt = apply_platt(gbm_val_raw, platt_coef, platt_intercept)
    gbm_oot_platt = apply_platt(gbm_oot_raw, platt_coef, platt_intercept)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(gbm_val_raw, y_val)
    gbm_val_iso = iso.predict(gbm_val_raw)
    gbm_oot_iso = iso.predict(gbm_oot_raw)

    oot_metrics = {
        "logreg_baseline": compute_classification_metrics(y_oot, lr_oot_probs),
        "lgbm_raw": compute_classification_metrics(y_oot, gbm_oot_raw),
        "lgbm_platt": compute_classification_metrics(y_oot, gbm_oot_platt),
        "lgbm_isotonic": compute_classification_metrics(y_oot, gbm_oot_iso),
    }

    raw_pr = val_sel_raw["pr_auc"]
    sel_candidates: dict[str, tuple[float, np.ndarray, np.ndarray]] = {
        "raw": (val_sel_raw["brier_score"], gbm_val_raw, gbm_oot_raw),
        "platt": (val_sel_platt["brier_score"], gbm_val_platt, gbm_oot_platt),
    }
    if val_sel_iso["pr_auc"] >= raw_pr - 0.005:
        sel_candidates["isotonic"] = (val_sel_iso["brier_score"], gbm_val_iso, gbm_oot_iso)

    best_cal_name = min(sel_candidates, key=lambda k: sel_candidates[k][0])
    _, champion_val_probs, champion_oot_probs = sel_candidates[best_cal_name]

    cap_threshold = find_capacity_threshold(champion_val_probs, cfg.alert_capacity_rate)
    f1_threshold = find_f1_threshold(y_val, champion_val_probs)
    lr_cap_threshold = find_capacity_threshold(lr_val_probs, cfg.alert_capacity_rate)

    economics = {
        "champion_capacity_policy": evaluate_economic_policy(
            y_oot,
            champion_oot_probs,
            amt_oot,
            cap_threshold,
            cfg.review_cost_usd,
            cfg.fraud_recovery_rate,
        ),
        "champion_f1_policy": evaluate_economic_policy(
            y_oot,
            champion_oot_probs,
            amt_oot,
            f1_threshold,
            cfg.review_cost_usd,
            cfg.fraud_recovery_rate,
        ),
        "logreg_capacity_policy": evaluate_economic_policy(
            y_oot,
            lr_oot_probs,
            amt_oot,
            lr_cap_threshold,
            cfg.review_cost_usd,
            cfg.fraud_recovery_rate,
        ),
    }

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    n_features = len(MODEL_FEATURES)

    lr_onnx_path = cfg.artifacts_dir / "shadow_logreg.onnx"
    lr_onnx = convert_sklearn(
        logreg,
        initial_types=[("float_input", FloatTensorType([None, n_features]))],
        options={id(logreg): {"zipmap": False}},
    )
    lr_onnx = _normalize_batch_dim(lr_onnx)
    onnx.save(lr_onnx, str(lr_onnx_path))

    gbm_onnx_path = cfg.artifacts_dir / "champion.onnx"
    gbm_onnx = convert_lightgbm(
        gbm,
        initial_types=[("float_input", LgbFloatTensorType([None, n_features]))],
        zipmap=False,
    )
    gbm_onnx = _normalize_batch_dim(gbm_onnx)
    onnx.save(gbm_onnx, str(gbm_onnx_path))

    sample_n = min(1000, len(X_oot))
    lr_onnx_diff = verify_onnx_parity(lr_onnx_path, X_oot[:sample_n], lr_oot_probs[:sample_n])
    gbm_onnx_diff = verify_onnx_parity(gbm_onnx_path, X_oot[:sample_n], gbm_oot_raw[:sample_n])

    calibration_spec: dict = {
        "selected": best_cal_name,
        "platt": {"coef": platt_coef, "intercept": platt_intercept},
        "isotonic": {
            "x_thresholds": [float(v) for v in iso.X_thresholds_],
            "y_thresholds": [float(v) for v in iso.y_thresholds_],
        },
    }

    metadata = {
        "feature_names": MODEL_FEATURES,
        "num_raw_engineered": len(MODEL_FEATURES) - len(CATEGORICAL_FEATURES),
        "engineered_features": ENGINEERED_NUMERIC_FEATURES,
        "raw_numeric_features": RAW_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_vocab": vocab,
        "calibration": calibration_spec,
        "champion_capacity_threshold": cap_threshold,
        "champion_f1_threshold": f1_threshold,
        "logreg_capacity_threshold": lr_cap_threshold,
        "best_iteration": int(gbm.best_iteration_),
    }
    (cfg.artifacts_dir / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    np.savez_compressed(
        cfg.artifacts_dir / "oot_eval_scores.npz",
        y_oot=y_oot,
        amt_oot=amt_oot,
        lr_oot_probs=lr_oot_probs.astype(np.float32),
        lgbm_oot_raw=gbm_oot_raw.astype(np.float32),
        lgbm_oot_platt=gbm_oot_platt.astype(np.float32),
        lgbm_oot_iso=gbm_oot_iso.astype(np.float32),
        champion_oot_probs=champion_oot_probs.astype(np.float32),
    )

    report = {
        "best_iteration": int(gbm.best_iteration_),
        "selected_calibration": best_cal_name,
        "val_holdout_calibration": {
            "raw": val_sel_raw,
            "platt": val_sel_platt,
            "isotonic": val_sel_iso,
        },
        "oot_metrics": oot_metrics,
        "economics": economics,
        "onnx_parity_max_diff": {
            "shadow_logreg": lr_onnx_diff,
            "champion_lgbm": gbm_onnx_diff,
        },
        "artifact_sizes_bytes": {
            "shadow_logreg_onnx": lr_onnx_path.stat().st_size,
            "champion_onnx": gbm_onnx_path.stat().st_size,
        },
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "model_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline and champion fraud models")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    report = train_pipeline(args.config)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
