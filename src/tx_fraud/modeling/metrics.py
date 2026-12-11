from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Return maximum achievable recall subject to FPR <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    mask = fpr <= target_fpr
    if not np.any(mask):
        return 0.0
    return float(np.max(tpr[mask]))


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "pr_auc": float(average_precision_score(y_true, clipped)),
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "recall_at_0_5pct_fpr": recall_at_fpr(y_true, clipped, 0.005),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, clipped, 0.01),
        "brier_score": float(brier_score_loss(y_true, clipped)),
    }


def find_capacity_threshold(y_prob: np.ndarray, capacity_rate: float) -> float:
    """Pick probability cutoff that flags top capacity_rate fraction of scores."""
    if not 0.0 < capacity_rate < 1.0:
        raise ValueError("capacity_rate must be in (0, 1)")
    n = len(y_prob)
    if n == 0:
        raise ValueError("y_prob must be non-empty")
    k = max(1, int(np.floor(n * capacity_rate)))
    sorted_desc = np.sort(y_prob)[::-1]
    return float(sorted_desc[k - 1])


def find_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1 = np.where(denom > 0, 2.0 * precision[:-1] * recall[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def evaluate_economic_policy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost_usd: float = 15.0,
    recovery_rate: float = 0.80,
) -> dict[str, float]:
    """Evaluate operational alert load and dollar savings under a fixed threshold."""
    flagged = y_prob >= threshold
    y_pos = y_true == 1
    y_neg = y_true == 0

    alerts = int(np.sum(flagged))
    tp = int(np.sum(y_pos & flagged))
    fp = int(np.sum(y_neg & flagged))
    total_fraud = int(np.sum(y_pos))
    total_legit = int(np.sum(y_neg))

    prevented_loss = float(np.sum(amounts[y_pos & flagged]) * recovery_rate)
    missed_fraud_loss = float(np.sum(amounts[y_pos & (~flagged)]))
    review_cost = float(alerts * review_cost_usd)
    net_savings = prevented_loss - review_cost

    return {
        "threshold": float(threshold),
        "alerts": alerts,
        "alert_rate": float(alerts / max(len(y_true), 1)),
        "tp": tp,
        "fp": fp,
        "precision": float(tp / max(alerts, 1)),
        "recall": float(tp / max(total_fraud, 1)),
        "fpr": float(fp / max(total_legit, 1)),
        "prevented_fraud_loss_usd": round(prevented_loss, 2),
        "missed_fraud_loss_usd": round(missed_fraud_loss, 2),
        "review_cost_usd": round(review_cost, 2),
        "net_savings_usd": round(net_savings, 2),
    }
