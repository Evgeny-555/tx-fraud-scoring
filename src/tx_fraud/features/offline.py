from __future__ import annotations

import argparse
import json

import duckdb
import polars as pl

from tx_fraud.config import load_config
from tx_fraud.features.schema import CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES, WINDOWS_SEC

TX_SELECT_COLUMNS = [
    c
    for c in [
        "TransactionID",
        "isFraud",
        "TransactionDT",
        *RAW_NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
    ]
    if not c.startswith("id_") and c != "DeviceType"
]
ID_SELECT_COLUMNS = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_02",
    "id_05",
    "id_06",
    "id_11",
    "id_12",
    "id_13",
    "id_15",
    "id_17",
    "id_19",
    "id_20",
    "id_31",
]


def compute_point_in_time_features(
    con: duckdb.DuckDBPyConnection,
    raw_table: str = "raw_events",
) -> pl.DataFrame:
    """Compute strictly point-in-time velocity and stateless features in DuckDB."""
    w1h = WINDOWS_SEC["1h"]
    w24h = WINDOWS_SEC["24h"]
    w7d = WINDOWS_SEC["7d"]

    query = f"""
    WITH prepared AS (
        SELECT
            *,
            COALESCE(CAST(CAST(card1 AS BIGINT) AS VARCHAR), 'na')
                || '_'
                || COALESCE(CAST(CAST(card2 AS BIGINT) AS VARCHAR), 'na') AS entity_id,
            CASE
                WHEN R_emaildomain IS NOT NULL AND TRIM(CAST(R_emaildomain AS VARCHAR)) <> ''
                    THEN TRIM(CAST(R_emaildomain AS VARCHAR))
                ELSE 'product:' || COALESCE(TRIM(CAST(ProductCD AS VARCHAR)), 'na')
            END AS merchant_proxy,
            NULLIF(TRIM(CAST(DeviceInfo AS VARCHAR)), '') AS device_clean
        FROM {raw_table}
    ),
    ordered AS (
        SELECT
            *,
            LAG(TransactionDT) OVER (
                PARTITION BY entity_id
                ORDER BY TransactionDT, TransactionID
            ) AS prev_dt
        FROM prepared
    ),
    vel AS (
        SELECT
            curr.TransactionID,
            COUNT(prev.TransactionID)::DOUBLE AS tx_count_7d,
            COALESCE(SUM(prev.TransactionAmt), 0.0)::DOUBLE AS tx_sum_7d,
            COUNT(
                CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w24h}
                     THEN prev.TransactionID END
            )::DOUBLE AS tx_count_24h,
            COALESCE(
                SUM(CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w24h}
                         THEN prev.TransactionAmt END),
                0.0
            )::DOUBLE AS tx_sum_24h,
            COUNT(
                CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w1h}
                     THEN prev.TransactionID END
            )::DOUBLE AS tx_count_1h,
            COALESCE(
                SUM(CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w1h}
                         THEN prev.TransactionAmt END),
                0.0
            )::DOUBLE AS tx_sum_1h,
            COUNT(
                DISTINCT CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w24h}
                              THEN prev.device_clean END
            )::DOUBLE AS unique_devices_24h,
            COUNT(
                DISTINCT CASE WHEN prev.TransactionDT >= curr.TransactionDT - {w24h}
                              THEN prev.merchant_proxy END
            )::DOUBLE AS unique_merchants_24h
        FROM ordered curr
        LEFT JOIN ordered prev
          ON curr.entity_id = prev.entity_id
         AND prev.TransactionDT >= curr.TransactionDT - {w7d}
         AND (
             prev.TransactionDT < curr.TransactionDT
             OR (
                 prev.TransactionDT = curr.TransactionDT
                 AND prev.TransactionID < curr.TransactionID
             )
         )
        GROUP BY curr.TransactionID
    )
    SELECT
        o.*,
        v.tx_count_1h,
        v.tx_sum_1h,
        v.tx_count_24h,
        v.tx_sum_24h,
        v.tx_count_7d,
        v.tx_sum_7d,
        CASE
            WHEN o.prev_dt IS NULL THEN -1.0
            ELSE (o.TransactionDT - o.prev_dt)::DOUBLE
        END AS time_since_prev_tx,
        CASE
            WHEN v.tx_count_7d > 0 AND v.tx_sum_7d > 0
                THEN o.TransactionAmt::DOUBLE / (v.tx_sum_7d / v.tx_count_7d)
            ELSE 1.0
        END AS amt_to_avg_7d,
        v.unique_devices_24h,
        v.unique_merchants_24h,
        LN(GREATEST(o.TransactionAmt::DOUBLE, 0.0) + 1.0) AS log_amt,
        ROUND(o.TransactionAmt::DOUBLE - FLOOR(o.TransactionAmt::DOUBLE), 6) AS amt_cents,
        CASE
            WHEN ABS(ROUND(o.TransactionAmt::DOUBLE, 2) - o.TransactionAmt::DOUBLE) > 1e-6
                THEN 1.0
            ELSE 0.0
        END AS is_subcent,
        ((o.TransactionDT // 3600) % 24)::DOUBLE AS hour_of_day,
        (((o.TransactionDT // 86400) + 4) % 7)::DOUBLE AS day_of_week,
        CASE
            WHEN NULLIF(TRIM(CAST(o.DeviceType AS VARCHAR)), '') IS NOT NULL
              OR o.device_clean IS NOT NULL
              OR o.id_01 IS NOT NULL
                THEN 1.0
            ELSE 0.0
        END AS has_identity,
        CASE
            WHEN NULLIF(TRIM(CAST(o.P_emaildomain AS VARCHAR)), '') IS NOT NULL
             AND NULLIF(TRIM(CAST(o.R_emaildomain AS VARCHAR)), '') IS NOT NULL
             AND TRIM(CAST(o.P_emaildomain AS VARCHAR))
                 = TRIM(CAST(o.R_emaildomain AS VARCHAR))
                THEN 1.0
            ELSE 0.0
        END AS same_email_domain,
        CASE WHEN o.dist1 IS NULL THEN 1.0 ELSE 0.0 END AS missing_dist1,
        CASE WHEN o.dist2 IS NULL THEN 1.0 ELSE 0.0 END AS missing_dist2,
        CASE WHEN o.addr1 IS NULL THEN 1.0 ELSE 0.0 END AS missing_addr1,
        CASE
            WHEN NULLIF(TRIM(CAST(o.R_emaildomain AS VARCHAR)), '') IS NULL THEN 1.0
            ELSE 0.0
        END AS missing_r_email
    FROM ordered o
    JOIN vel v ON o.TransactionID = v.TransactionID
    ORDER BY o.TransactionDT, o.TransactionID
    """
    return pl.from_arrow(con.sql(query).to_arrow_table())


def split_chronological(
    df: pl.DataFrame,
    train_frac: float,
    val_frac: float,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split sorted dataframe into strictly non-overlapping chronological partitions."""
    ordered = df.sort(["TransactionDT", "TransactionID"])
    n = ordered.height
    if n < 3:
        raise ValueError("Need at least 3 rows for train/val/oot split")

    dts = ordered["TransactionDT"].to_list()
    train_idx = int(n * train_frac)
    train_cut_dt = dts[train_idx]
    while train_idx < n - 2 and dts[train_idx] == train_cut_dt:
        train_idx += 1

    val_idx = max(train_idx + 1, int(n * (train_frac + val_frac)))
    val_cut_dt = dts[val_idx]
    while val_idx < n - 1 and dts[val_idx] == val_cut_dt:
        val_idx += 1

    train_df = ordered.slice(0, train_idx)
    val_df = ordered.slice(train_idx, val_idx - train_idx)
    oot_df = ordered.slice(val_idx, n - val_idx)
    return train_df, val_df, oot_df


def build_offline_dataset(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    tx_path = (cfg.raw_dir / cfg.transaction_file).as_posix()
    id_path = (cfg.raw_dir / cfg.identity_file).as_posix()

    con = duckdb.connect(database=":memory:")
    tx_cols_sql = ", ".join(f"t.{c}" for c in TX_SELECT_COLUMNS)
    id_cols_sql = ", ".join(f"i.{c}" for c in ID_SELECT_COLUMNS if c != "TransactionID")

    con.execute(
        f"""
        CREATE TEMP TABLE raw_events AS
        SELECT {tx_cols_sql}, {id_cols_sql}
        FROM read_csv_auto('{tx_path}', sample_size=20000) t
        LEFT JOIN read_csv_auto('{id_path}', sample_size=20000) i
          ON t.TransactionID = i.TransactionID
        """
    )

    features_df = compute_point_in_time_features(con, "raw_events")
    train_df, val_df, oot_df = split_chronological(features_df, cfg.train_frac, cfg.val_frac)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.write_parquet(cfg.processed_dir / "train.parquet")
    val_df.write_parquet(cfg.processed_dir / "val.parquet")
    oot_df.write_parquet(cfg.processed_dir / "oot.parquet")

    meta = {}
    for name, part in (("train", train_df), ("val", val_df), ("oot", oot_df)):
        dt_min = int(part["TransactionDT"].min())
        dt_max = int(part["TransactionDT"].max())
        meta[name] = {
            "rows": int(part.height),
            "fraud_count": int(part["isFraud"].sum()),
            "fraud_rate": round(float(part["isFraud"].mean()), 5),
            "dt_min": dt_min,
            "dt_max": dt_max,
            "span_days": round((dt_max - dt_min) / 86400.0, 2),
        }

    (cfg.processed_dir / "split_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline point-in-time feature parquets")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    meta = build_offline_dataset(args.config)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
