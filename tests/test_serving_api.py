from __future__ import annotations

import json
from pathlib import Path

import fakeredis.aioredis
import lightgbm as lgb
import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as LgbFloatTensorType
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tx_fraud.features.online import AsyncRedisFeatureStore
from tx_fraud.features.schema import CATEGORICAL_FEATURES, MISSING_TOKEN, MODEL_FEATURES, UNK_TOKEN
from tx_fraud.serving.app import create_app
from tx_fraud.serving.db import AsyncDecisionLogger


def _build_test_artifacts(artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    n_features = len(MODEL_FEATURES)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, n_features)).astype(np.float32)
    y = (X[:, 0] + X[:, 10] > 0.2).astype(int)

    gbm = lgb.LGBMClassifier(n_estimators=8, max_depth=3, random_state=7, verbose=-1)
    gbm.fit(X, y)
    gbm_onnx = convert_lightgbm(
        gbm,
        initial_types=[("float_input", LgbFloatTensorType([None, n_features]))],
        zipmap=False,
    )
    for out in gbm_onnx.graph.output:
        dims = out.type.tensor_type.shape.dim
        if dims:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "N"
    onnx.save(gbm_onnx, str(artifacts_dir / "champion.onnx"))

    lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", LogisticRegression(max_iter=200)),
    ])
    lr.fit(X, y)
    lr_onnx = convert_sklearn(
        lr,
        initial_types=[("float_input", FloatTensorType([None, n_features]))],
        options={id(lr): {"zipmap": False}},
    )
    onnx.save(lr_onnx, str(artifacts_dir / "shadow_logreg.onnx"))

    vocab = {col: {MISSING_TOKEN: 0, UNK_TOKEN: 1, "W": 2, "C": 3} for col in CATEGORICAL_FEATURES}
    metadata = {
        "feature_names": MODEL_FEATURES,
        "categorical_vocab": vocab,
        "calibration": {
            "selected": "platt",
            "platt": {"coef": 1.0, "intercept": 0.0},
        },
        "champion_capacity_threshold": 0.85,
    }
    (artifacts_dir / "feature_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


def test_serving_contract_and_stateful_velocity(tmp_path: Path) -> None:
    _build_test_artifacts(tmp_path)
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    store = AsyncRedisFeatureStore(fake_redis, prefix="api_test")
    app = create_app(
        artifacts_dir=tmp_path,
        redis_store=store,
        decision_logger=AsyncDecisionLogger(dsn=None),
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        payload_1 = {
            "TransactionID": 9001,
            "TransactionDT": 500000,
            "TransactionAmt": 125.50,
            "ProductCD": "W",
            "card1": 1000.0,
            "card2": 200.0,
        }
        r1 = client.post("/score", json=payload_1)
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["transaction_id"] == 9001
        assert body1["entity_id"] == "1000_200"
        assert 0.0 <= body1["champion_score"] <= 1.0
        assert body1["decision"] in {"ALERT", "APPROVE"}
        assert body1["shadow_scheduled"] is True

        payload_2 = {
            "TransactionID": 9002,
            "TransactionDT": 500060,
            "TransactionAmt": 250.00,
            "ProductCD": "C",
            "card1": 1000.0,
            "card2": 200.0,
            "DeviceInfo": "Android",
        }
        r2 = client.post("/score", json=payload_2)
        assert r2.status_code == 200

        invalid = client.post(
            "/score",
            json={
                "TransactionID": 9003,
                "TransactionDT": 500100,
                "TransactionAmt": -5.0,
                "ProductCD": "W",
            },
        )
        assert invalid.status_code == 422

        # Yield event loop so background shadow scoring tasks finish before scraping /metrics
        assert client.get("/health").status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "tx_fraud_requests_total" in metrics.text
        assert "tx_fraud_request_latency_seconds" in metrics.text
        assert "tx_fraud_champion_shadow_abs_diff_count 2.0" in metrics.text
