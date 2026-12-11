from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl

WINDOWS_SEC: dict[str, int] = {
    "1h": 3600,
    "24h": 86400,
    "7d": 604800,
}

VELOCITY_FEATURES: list[str] = [
    "tx_count_1h",
    "tx_sum_1h",
    "tx_count_24h",
    "tx_sum_24h",
    "tx_count_7d",
    "tx_sum_7d",
    "time_since_prev_tx",
    "amt_to_avg_7d",
    "unique_devices_24h",
    "unique_merchants_24h",
]

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "log_amt",
    "amt_cents",
    "is_subcent",
    "hour_of_day",
    "day_of_week",
    "has_identity",
    "same_email_domain",
    "missing_dist1",
    "missing_dist2",
    "missing_addr1",
    "missing_r_email",
]

V_SELECTED_FEATURES: list[str] = [
    "V12",
    "V13",
    "V19",
    "V20",
    "V29",
    "V30",
    "V35",
    "V36",
    "V45",
    "V53",
    "V54",
    "V69",
    "V70",
    "V75",
    "V76",
    "V82",
    "V83",
    "V90",
    "V91",
    "V95",
    "V126",
    "V127",
    "V128",
    "V130",
    "V131",
    "V279",
    "V280",
    "V282",
    "V283",
    "V285",
    "V291",
    "V294",
    "V307",
    "V308",
    "V310",
    "V312",
    "V317",
]

RAW_NUMERIC_FEATURES: list[str] = [
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    *[f"C{i}" for i in range(1, 15)],
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",
    "id_01",
    "id_02",
    "id_05",
    "id_06",
    "id_11",
    "id_13",
    "id_17",
    "id_19",
    "id_20",
    *V_SELECTED_FEATURES,
]

CATEGORICAL_FEATURES: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "DeviceType",
    "id_12",
    "id_15",
    "id_31",
]

BOOLEAN_FLAG_CATEGORICALS: set[str] = {"M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"}
_BOOL_FLAG_MAP: dict[str, str] = {
    "T": "true",
    "True": "true",
    "true": "true",
    "F": "false",
    "False": "false",
    "false": "false",
}

MODEL_FEATURES: list[str] = [
    *VELOCITY_FEATURES,
    *ENGINEERED_NUMERIC_FEATURES,
    *RAW_NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
]

RAW_EVENT_COLUMNS: list[str] = [
    "TransactionID",
    "TransactionDT",
    "DeviceInfo",
    *RAW_NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
]

MISSING_TOKEN = "__MISSING__"
UNK_TOKEN = "__UNK__"


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return isinstance(val, str) and val.strip() == ""


def make_entity_id(card1: Any, card2: Any) -> str:
    c1 = "na" if _is_missing(card1) else str(int(float(card1)))
    c2 = "na" if _is_missing(card2) else str(int(float(card2)))
    return f"{c1}_{c2}"


def make_merchant_proxy(r_emaildomain: Any, product_cd: Any) -> str:
    if not _is_missing(r_emaildomain):
        return str(r_emaildomain).strip()
    prod = "na" if _is_missing(product_cd) else str(product_cd).strip()
    return f"product:{prod}"


def compute_stateless_features(event: Mapping[str, Any]) -> dict[str, float]:
    amt = float(event.get("TransactionAmt") or 0.0)
    dt = int(event["TransactionDT"])
    p_email = event.get("P_emaildomain")
    r_email = event.get("R_emaildomain")
    has_id = (
        not _is_missing(event.get("DeviceType"))
        or not _is_missing(event.get("DeviceInfo"))
        or not _is_missing(event.get("id_01"))
    )
    same_email = (
        not _is_missing(p_email)
        and not _is_missing(r_email)
        and str(p_email).strip() == str(r_email).strip()
    )
    return {
        "log_amt": math.log1p(max(amt, 0.0)),
        "amt_cents": round(amt - math.floor(amt), 6),
        "is_subcent": 1.0 if abs(round(amt, 2) - amt) > 1e-6 else 0.0,
        "hour_of_day": float((dt // 3600) % 24),
        "day_of_week": float(((dt // 86400) + 4) % 7),
        "has_identity": 1.0 if has_id else 0.0,
        "same_email_domain": 1.0 if same_email else 0.0,
        "missing_dist1": 1.0 if _is_missing(event.get("dist1")) else 0.0,
        "missing_dist2": 1.0 if _is_missing(event.get("dist2")) else 0.0,
        "missing_addr1": 1.0 if _is_missing(event.get("addr1")) else 0.0,
        "missing_r_email": 1.0 if _is_missing(r_email) else 0.0,
    }


def _polars_clean_cat_expr(col: str) -> pl.Expr:
    expr = pl.col(col).cast(pl.String).str.strip_chars()
    if col in BOOLEAN_FLAG_CATEGORICALS:
        expr = expr.replace(_BOOL_FLAG_MAP)
    return expr


def fit_categorical_vocab(df: pl.DataFrame, max_categories: int = 200) -> dict[str, dict[str, int]]:
    vocab: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        mapping: dict[str, int] = {MISSING_TOKEN: 0, UNK_TOKEN: 1}
        counts = (
            df.select(_polars_clean_cat_expr(col).alias("val"))
            .filter(pl.col("val").is_not_null() & (pl.col("val") != ""))
            .group_by("val")
            .len()
            .sort(["len", "val"], descending=[True, False])
            .head(max_categories)
        )
        for idx, val in enumerate(counts["val"].to_list(), start=2):
            mapping[val] = idx
        vocab[col] = mapping
    return vocab


def _normalize_cat_value(name: str, val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip()
    if name in BOOLEAN_FLAG_CATEGORICALS:
        return _BOOL_FLAG_MAP.get(s, s)
    return s


def encode_event_vector(
    event: Mapping[str, Any],
    velocity: Mapping[str, float],
    vocab: Mapping[str, Mapping[str, int]],
) -> np.ndarray:
    stateless = compute_stateless_features(event)
    values: list[float] = []
    for name in VELOCITY_FEATURES:
        values.append(float(velocity[name]))
    for name in ENGINEERED_NUMERIC_FEATURES:
        values.append(float(stateless[name]))
    for name in RAW_NUMERIC_FEATURES:
        raw_val = event.get(name)
        values.append(np.nan if _is_missing(raw_val) else float(raw_val))
    for name in CATEGORICAL_FEATURES:
        raw_val = event.get(name)
        col_vocab = vocab[name]
        if _is_missing(raw_val):
            values.append(float(col_vocab[MISSING_TOKEN]))
        else:
            norm = _normalize_cat_value(name, raw_val)
            code = col_vocab.get(norm, col_vocab[UNK_TOKEN])
            values.append(float(code))
    return np.asarray(values, dtype=np.float32)


def encode_dataframe(df: pl.DataFrame, vocab: Mapping[str, Mapping[str, int]]) -> np.ndarray:
    exprs: list[pl.Expr] = []
    for col in VELOCITY_FEATURES + ENGINEERED_NUMERIC_FEATURES + RAW_NUMERIC_FEATURES:
        exprs.append(pl.col(col).cast(pl.Float32))

    for col in CATEGORICAL_FEATURES:
        col_vocab = vocab[col]
        cleaned = _polars_clean_cat_expr(col)
        encoded = (
            pl.when(cleaned.is_null() | (cleaned == ""))
            .then(pl.lit(col_vocab[MISSING_TOKEN], dtype=pl.Float32))
            .otherwise(
                cleaned.replace_strict(
                    col_vocab, default=col_vocab[UNK_TOKEN], return_dtype=pl.Float32
                )
            )
            .alias(col)
        )
        exprs.append(encoded)

    return df.select(exprs).to_numpy().astype(np.float32, copy=False)
