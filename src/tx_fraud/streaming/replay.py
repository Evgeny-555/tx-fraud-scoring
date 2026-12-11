from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import polars as pl
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from tx_fraud.config import load_config
from tx_fraud.features.schema import RAW_EVENT_COLUMNS, make_entity_id


def _clean_record(row: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in row.items():
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        cleaned[k] = v
    return cleaned


def ensure_topic(bootstrap: str, topic: str) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap, "broker.address.family": "v4"})
    md = admin.list_topics(timeout=5.0)
    if topic not in md.topics:
        fs = admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        for fut in fs.values():
            fut.result(timeout=10.0)


def replay_oot(
    config_path: str = "configs/config.yaml",
    limit: int = 2000,
    rate: float = 0.0,
) -> dict[str, float]:
    cfg = load_config(config_path)
    ensure_topic(cfg.kafka_bootstrap, cfg.kafka_topic)

    df = (
        pl.read_parquet(cfg.processed_dir / "oot.parquet")
        .sort(["TransactionDT", "TransactionID"])
        .select([c for c in RAW_EVENT_COLUMNS])
        .head(limit)
    )

    producer = Producer(
        {
            "bootstrap.servers": cfg.kafka_bootstrap,
            "broker.address.family": "v4",
            "linger.ms": 5,
        }
    )
    sent = 0
    t0 = time.perf_counter()

    for row in df.iter_rows(named=True):
        payload = _clean_record(row)
        key = make_entity_id(payload.get("card1"), payload.get("card2")).encode("utf-8")
        producer.produce(
            cfg.kafka_topic,
            key=key,
            value=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )
        sent += 1
        if sent % 500 == 0:
            producer.poll(0)
        if rate > 0.0:
            expected_elapsed = sent / rate
            actual = time.perf_counter() - t0
            if expected_elapsed > actual:
                time.sleep(expected_elapsed - actual)

    producer.flush(15.0)
    elapsed = time.perf_counter() - t0
    return {
        "sent_events": sent,
        "elapsed_sec": round(elapsed, 3),
        "throughput_eps": round(sent / max(elapsed, 1e-6), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay OOT transactions into Redpanda")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=0.0)
    args = parser.parse_args()

    stats = replay_oot(args.config, limit=args.limit, rate=args.rate)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
