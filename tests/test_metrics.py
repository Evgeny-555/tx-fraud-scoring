from __future__ import annotations

import numpy as np
import pytest

from tx_fraud.modeling.metrics import (
    compute_classification_metrics,
    evaluate_economic_policy,
    find_capacity_threshold,
    recall_at_fpr,
)


def test_recall_at_fpr_respects_bound() -> None:
    y_true = np.array([0] * 200 + [1] * 10)
    neg_scores = np.linspace(0.0, 0.4, 200).tolist()
    pos_scores = [0.95, 0.92, 0.90, 0.35, 0.30, 0.25, 0.2, 0.1, 0.05, 0.01]
    scores = np.array(neg_scores + pos_scores, dtype=np.float64)

    # At 0.5% FPR (at most 1 FP out of 200 negatives), top 3 positives sit strictly above max neg
    r_05 = recall_at_fpr(y_true, scores, 0.005)
    assert r_05 == pytest.approx(0.3, abs=1e-9)


def test_capacity_threshold_and_economics() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.01, 0.02, 0.05, 0.10, 0.12, 0.15, 0.20, 0.85, 0.90, 0.30])
    amounts = np.array([50.0] * 8 + [500.0, 200.0])

    tau = find_capacity_threshold(y_prob, 0.20)
    assert tau == pytest.approx(0.85, abs=1e-9)

    econ = evaluate_economic_policy(
        y_true, y_prob, amounts, tau, review_cost_usd=15.0, recovery_rate=0.80
    )
    assert econ["alerts"] == 2
    assert econ["tp"] == 1
    assert econ["fp"] == 1
    assert econ["prevented_fraud_loss_usd"] == pytest.approx(400.0)
    assert econ["review_cost_usd"] == pytest.approx(30.0)
    assert econ["net_savings_usd"] == pytest.approx(370.0)


def test_classification_metrics_keys() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_classification_metrics(y_true, y_prob)
    assert set(metrics.keys()) == {
        "pr_auc",
        "roc_auc",
        "recall_at_0_5pct_fpr",
        "recall_at_1pct_fpr",
        "brier_score",
    }
    assert metrics["roc_auc"] == pytest.approx(1.0)
