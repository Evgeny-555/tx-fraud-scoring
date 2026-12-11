from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import fakeredis
import numpy as np
import polars as pl
import redis

from tx_fraud.features.offline import compute_point_in_time_features
from tx_fraud.features.online import RedisFeatureStore
from tx_fraud.features.schema import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    MODEL_FEATURES,
    RAW_NUMERIC_FEATURES,
    VELOCITY_FEATURES,
    compute_stateless_features,
    encode_dataframe,
    encode_event_vector,
    fit_categorical_vocab,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "real_sample_events.json"


def _load_fixture_events() -> list[dict]:
    events = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    # Append an explicit same-second tie-break pair on an existing card to test burst ordering
    last_tx = events[-1]
    tie_dt = int(last_tx["TransactionDT"]) + 50
    base_id = int(last_tx["TransactionID"]) + 1000
    events.append(
        {
            **{k: None for k in last_tx},
            "TransactionID": base_id,
            "TransactionDT": tie_dt,
            "TransactionAmt": 123.456,
            "card1": last_tx["card1"],
            "card2": last_tx["card2"],
            "ProductCD": "C",
            "DeviceInfo": "TestBurstDevice",
            "R_emaildomain": "burst.example",
        }
    )
    events.append(
        {
            **{k: None for k in last_tx},
            "TransactionID": base_id + 1,
            "TransactionDT": tie_dt,
            "TransactionAmt": 246.912,
            "card1": last_tx["card1"],
            "card2": last_tx["card2"],
            "ProductCD": "W",
        }
    )
    return sorted(events, key=lambda r: (int(r["TransactionDT"]), int(r["TransactionID"])))


def _events_to_frame(events: list[dict]) -> pl.DataFrame:
    cols: dict[str, list] = {
        "TransactionID": [],
        "isFraud": [],
        "TransactionDT": [],
        "DeviceInfo": [],
    }
    for col in RAW_NUMERIC_FEATURES:
        cols[col] = []
    for col in CATEGORICAL_FEATURES:
        cols[col] = []

    for r in events:
        cols["TransactionID"].append(int(r["TransactionID"]))
        cols["isFraud"].append(int(r.get("isFraud") or 0))
        cols["TransactionDT"].append(int(r["TransactionDT"]))
        cols["DeviceInfo"].append(r.get("DeviceInfo"))
        for col in RAW_NUMERIC_FEATURES:
            val = r.get(col)
            cols[col].append(None if val is None else float(val))
        for col in CATEGORICAL_FEATURES:
            val = r.get(col)
            cols[col].append(None if val is None else str(val))

    schema = {
        "TransactionID": pl.Int64,
        "isFraud": pl.Int64,
        "TransactionDT": pl.Int64,
        "DeviceInfo": pl.String,
        **{col: pl.Float64 for col in RAW_NUMERIC_FEATURES},
        **{col: pl.String for col in CATEGORICAL_FEATURES},
    }
    return pl.DataFrame(cols, schema=schema)


def _get_redis_client() -> redis.Redis:
    redis_url = os.environ.get("REDIS_URL")
    if redis_url:
        client = redis.Redis.from_url(redis_url, decode_responses=False)
        client.ping()
        return client
    return fakeredis.FakeRedis(decode_responses=False)


def test_offline_online_feature_parity() -> None:
    events = _events_to_frame(_load_fixture_events())
    raw_events = _load_fixture_events()

    con = duckdb.connect(database=":memory:")
    con.register("raw_events", events.to_arrow())
    offline_df = compute_point_in_time_features(con, "raw_events").sort(
        ["TransactionDT", "TransactionID"]
    )

    vocab = fit_categorical_vocab(offline_df)
    offline_matrix = encode_dataframe(offline_df, vocab)

    client = _get_redis_client()
    prefix = f"parity_test_{os.getpid()}"
    store = RedisFeatureStore(client, prefix=prefix)

    max_abs_diff = 0.0
    try:
        for idx, event in enumerate(raw_events):
            off_row = offline_df.row(idx, named=True)
            assert int(off_row["TransactionID"]) == int(event["TransactionID"])

            on_vel = store.compute_and_record(event)
            for feat in VELOCITY_FEATURES:
                diff = abs(float(on_vel[feat]) - float(off_row[feat]))
                max_abs_diff = max(max_abs_diff, diff)
                assert diff <= 1e-5, (
                    f"Velocity skew on tx={event['TransactionID']} feat={feat}: "
                    f"online={on_vel[feat]} vs offline={off_row[feat]}"
                )

            on_stateless = compute_stateless_features(event)
            for feat in ENGINEERED_NUMERIC_FEATURES:
                diff = abs(float(on_stateless[feat]) - float(off_row[feat]))
                max_abs_diff = max(max_abs_diff, diff)
                assert diff <= 1e-5, (
                    f"Stateless skew on tx={event['TransactionID']} feat={feat}: "
                    f"online={on_stateless[feat]} vs offline={off_row[feat]}"
                )

            on_vec = encode_event_vector(event, on_vel, vocab)
            off_vec = offline_matrix[idx]
            assert on_vec.shape == (len(MODEL_FEATURES),)
            nan_match = np.isnan(on_vec) == np.isnan(off_vec)
            assert np.all(nan_match), f"NaN mask mismatch on tx={event['TransactionID']}"

            valid = ~np.isnan(off_vec)
            vec_diff = float(np.max(np.abs(on_vec[valid] - off_vec[valid])))
            max_abs_diff = max(max_abs_diff, vec_diff)
            assert vec_diff <= 1e-5, f"Encoded feature vector skew {vec_diff} on tx={idx}"
    finally:
        for key in client.scan_iter(f"{prefix}:*"):
            client.delete(key)

    assert max_abs_diff <= 1e-5


def test_boolean_categorical_encoding_matches_polars() -> None:
    vel = {k: 0.0 for k in VELOCITY_FEATURES}
    event = {
        "TransactionDT": 86400,
        "TransactionAmt": 0.0,
        "ProductCD": "W",
        "M1": True,
        "M2": False,
        "M4": "M0",
    }
    stateless = compute_stateless_features(event)
    df = pl.DataFrame(
        {
            **{col: [0.0] for col in VELOCITY_FEATURES},
            **{col: [stateless[col]] for col in ENGINEERED_NUMERIC_FEATURES},
            **{col: [event.get(col)] for col in RAW_NUMERIC_FEATURES},
            **{
                col: [None]
                for col in CATEGORICAL_FEATURES
                if col not in {"ProductCD", "M1", "M2", "M4"}
            },
            "ProductCD": ["W"],
            "M1": pl.Series([True], dtype=pl.Boolean),
            "M2": pl.Series([False], dtype=pl.Boolean),
            "M4": ["M0"],
        },
        schema_overrides={col: pl.Float64 for col in RAW_NUMERIC_FEATURES},
    )
    vocab = fit_categorical_vocab(df)
    off_vec = encode_dataframe(df, vocab)[0]

    on_vec = encode_event_vector(event, vel, vocab)
    assert np.allclose(on_vec, off_vec, equal_nan=True)

    event_str_tf = {**event, "M1": "T", "M2": "F"}
    on_vec_tf = encode_event_vector(event_str_tf, vel, vocab)
    assert np.allclose(on_vec_tf, off_vec, equal_nan=True)
