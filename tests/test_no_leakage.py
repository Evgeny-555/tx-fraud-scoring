from __future__ import annotations

import duckdb
import polars as pl
import pytest

from tx_fraud.features.offline import compute_point_in_time_features, split_chronological
from tx_fraud.features.schema import CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES, VELOCITY_FEATURES


def _make_raw_frame(rows: list[dict]) -> pl.DataFrame:
    base_cols: dict[str, list] = {
        "TransactionID": [],
        "isFraud": [],
        "TransactionDT": [],
        "DeviceInfo": [],
    }
    for col in RAW_NUMERIC_FEATURES:
        base_cols[col] = []
    for col in CATEGORICAL_FEATURES:
        base_cols[col] = []

    for r in rows:
        base_cols["TransactionID"].append(int(r["TransactionID"]))
        base_cols["isFraud"].append(int(r.get("isFraud", 0)))
        base_cols["TransactionDT"].append(int(r["TransactionDT"]))
        base_cols["DeviceInfo"].append(r.get("DeviceInfo"))
        for col in RAW_NUMERIC_FEATURES:
            base_cols[col].append(r.get(col))
        for col in CATEGORICAL_FEATURES:
            base_cols[col].append(r.get(col))

    schema = {
        "TransactionID": pl.Int64,
        "isFraud": pl.Int64,
        "TransactionDT": pl.Int64,
        "DeviceInfo": pl.String,
        **{col: pl.Float64 for col in RAW_NUMERIC_FEATURES},
        **{col: pl.String for col in CATEGORICAL_FEATURES},
    }
    return pl.DataFrame(base_cols, schema=schema)


def _run_offline(rows: list[dict]) -> pl.DataFrame:
    df = _make_raw_frame(rows)
    con = duckdb.connect(database=":memory:")
    con.register("raw_events", df.to_arrow())
    return compute_point_in_time_features(con, "raw_events")


def test_future_transactions_do_not_leak_into_past() -> None:
    base_rows = [
        {
            "TransactionID": 1,
            "TransactionDT": 10_000,
            "TransactionAmt": 50.0,
            "card1": 1001.0,
            "card2": 111.0,
            "ProductCD": "W",
        },
        {
            "TransactionID": 2,
            "TransactionDT": 10_500,
            "TransactionAmt": 75.0,
            "card1": 1001.0,
            "card2": 111.0,
            "ProductCD": "C",
            "DeviceInfo": "Pixel",
            "R_emaildomain": "shop.com",
        },
    ]
    future_rows = [
        {
            "TransactionID": 3,
            "TransactionDT": 10_800,
            "TransactionAmt": 9999.0,
            "card1": 1001.0,
            "card2": 111.0,
            "ProductCD": "H",
            "DeviceInfo": "iPhone",
            "R_emaildomain": "other.com",
        },
        {
            "TransactionID": 4,
            "TransactionDT": 11_000,
            "TransactionAmt": 8888.0,
            "card1": 1001.0,
            "card2": 111.0,
            "ProductCD": "S",
            "DeviceInfo": "Mac",
        },
    ]

    without_future = _run_offline(base_rows).sort("TransactionID")
    with_future = (
        _run_offline(base_rows + future_rows)
        .filter(pl.col("TransactionID") <= 2)
        .sort("TransactionID")
    )

    for col in VELOCITY_FEATURES:
        assert without_future[col].to_list() == pytest.approx(with_future[col].to_list(), abs=1e-9)


def test_same_second_tie_breaking_by_transaction_id() -> None:
    rows = [
        {
            "TransactionID": 101,
            "TransactionDT": 20_000,
            "TransactionAmt": 40.0,
            "card1": 2002.0,
            "card2": 222.0,
            "ProductCD": "W",
        },
        {
            "TransactionID": 102,
            "TransactionDT": 20_000,
            "TransactionAmt": 80.0,
            "card1": 2002.0,
            "card2": 222.0,
            "ProductCD": "C",
            "DeviceInfo": "Win10",
        },
    ]
    out = _run_offline(rows).sort("TransactionID")
    r0 = out.row(0, named=True)
    r1 = out.row(1, named=True)

    assert r0["tx_count_1h"] == 0.0
    assert r0["tx_sum_1h"] == 0.0
    assert r0["time_since_prev_tx"] == -1.0

    assert r1["tx_count_1h"] == 1.0
    assert r1["tx_sum_1h"] == 40.0
    assert r1["time_since_prev_tx"] == 0.0
    assert r1["amt_to_avg_7d"] == pytest.approx(2.0, abs=1e-9)


def test_window_boundaries_1h_24h_7d() -> None:
    t0 = 1_000_000
    rows = [
        {
            "TransactionID": 1,
            "TransactionDT": t0 - 604801,
            "TransactionAmt": 10.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "W",
        },
        {
            "TransactionID": 2,
            "TransactionDT": t0 - 604800,
            "TransactionAmt": 20.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "W",
        },
        {
            "TransactionID": 3,
            "TransactionDT": t0 - 86401,
            "TransactionAmt": 30.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "W",
            "DeviceInfo": "OldDev",
        },
        {
            "TransactionID": 4,
            "TransactionDT": t0 - 86400,
            "TransactionAmt": 40.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "C",
            "DeviceInfo": "DevA",
            "R_emaildomain": "a.com",
        },
        {
            "TransactionID": 5,
            "TransactionDT": t0 - 3601,
            "TransactionAmt": 50.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "C",
            "DeviceInfo": "DevA",
            "R_emaildomain": "b.com",
        },
        {
            "TransactionID": 6,
            "TransactionDT": t0 - 3600,
            "TransactionAmt": 60.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "W",
        },
        {
            "TransactionID": 7,
            "TransactionDT": t0,
            "TransactionAmt": 100.0,
            "card1": 3003.0,
            "card2": 1.0,
            "ProductCD": "W",
        },
    ]
    out = _run_offline(rows).filter(pl.col("TransactionID") == 7).row(0, named=True)

    assert out["tx_count_1h"] == 1.0
    assert out["tx_sum_1h"] == 60.0
    assert out["tx_count_24h"] == 3.0
    assert out["tx_sum_24h"] == 150.0
    assert out["tx_count_7d"] == 5.0
    assert out["tx_sum_7d"] == 200.0
    assert out["time_since_prev_tx"] == 3600.0
    assert out["amt_to_avg_7d"] == pytest.approx(100.0 / 40.0, abs=1e-9)
    assert out["unique_devices_24h"] == 1.0
    assert out["unique_merchants_24h"] == 3.0


def test_chronological_split_strictly_separates_timestamps() -> None:
    rows = [
        {
            "TransactionID": i,
            "TransactionDT": 1000 + (i // 2) * 10,
            "TransactionAmt": 10.0,
            "card1": 1.0,
            "ProductCD": "W",
        }
        for i in range(1, 21)
    ]
    df = _make_raw_frame(rows)
    train_df, val_df, oot_df = split_chronological(df, train_frac=0.65, val_frac=0.15)

    assert train_df.height + val_df.height + oot_df.height == df.height
    assert int(train_df["TransactionDT"].max()) < int(val_df["TransactionDT"].min())
    assert int(val_df["TransactionDT"].max()) < int(oot_df["TransactionDT"].min())
