from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    hf_repo: str
    transaction_file: str
    identity_file: str
    train_frac: float
    val_frac: float
    windows_sec: dict[str, int]
    reference_epoch_ts: int
    alert_capacity_rate: float
    review_cost_usd: float
    fraud_recovery_rate: float
    random_state: int
    delayed_feedback_days: list[int]
    redis_url: str
    postgres_dsn: str
    kafka_bootstrap: str
    kafka_topic: str


def load_config(path: str | Path = "configs/config.yaml") -> AppConfig:
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    paths = raw["paths"]
    dataset = raw["dataset"]
    features = raw["features"]
    economics = raw["economics"]
    modeling = raw["modeling"]
    serving = raw["serving"]

    return AppConfig(
        raw_dir=Path(paths["raw_dir"]),
        processed_dir=Path(paths["processed_dir"]),
        artifacts_dir=Path(paths["artifacts_dir"]),
        reports_dir=Path(paths["reports_dir"]),
        hf_repo=dataset["hf_repo"],
        transaction_file=dataset["transaction_file"],
        identity_file=dataset["identity_file"],
        train_frac=float(dataset["train_frac"]),
        val_frac=float(dataset["val_frac"]),
        windows_sec={k: int(v) for k, v in features["windows_sec"].items()},
        reference_epoch_ts=int(features["reference_epoch_ts"]),
        alert_capacity_rate=float(economics["alert_capacity_rate"]),
        review_cost_usd=float(economics["review_cost_usd"]),
        fraud_recovery_rate=float(economics["fraud_recovery_rate"]),
        random_state=int(modeling["random_state"]),
        delayed_feedback_days=[int(d) for d in modeling["delayed_feedback_days"]],
        redis_url=str(serving["redis_url"]),
        postgres_dsn=str(serving["postgres_dsn"]),
        kafka_bootstrap=str(serving["kafka_bootstrap"]),
        kafka_topic=str(serving["kafka_topic"]),
    )
