from __future__ import annotations

import numpy as np
import pytest

from tx_fraud.monitoring.drift_report import calculate_psi


def test_psi_stable_on_identical_distribution() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=2000)
    cur = rng.normal(0.0, 1.0, size=2000)
    psi = calculate_psi(ref, cur)
    assert psi < 0.05


def test_psi_detects_distribution_shift_and_missingness() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(1.5, 1.0, size=2000)
    assert calculate_psi(ref, shifted) > 0.25

    ref_nan = np.concatenate([ref, np.full(100, np.nan)])
    act_nan = np.concatenate([ref, np.full(800, np.nan)])
    assert calculate_psi(ref_nan, act_nan) > 0.15
    assert calculate_psi(np.array([np.nan, np.nan]), ref) == pytest.approx(0.0)
