from __future__ import annotations

import argparse
import json
import time

import httpx
import numpy as np
from confluent_kafka import Consumer

from tx_fraud.config import load_config


def run_consumer(
    config_path: str = "configs/config.yaml",
    scoring_url: str = "http://localhost:8000/score",
    max_events: int = 2000,
    idle_timeout_sec: float = 10.0,
    group_id: str = "tx-fraud-scorer-consumer",
) -> dict:
    cfg = load_config(config_path)
    consumer = Consumer(
        {
            "bootstrap.servers": cfg.kafka_bootstrap,
            "broker.address.family": "v4",
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        }
    )
    consumer.subscribe([cfg.kafka_topic])

    processed = 0
    alerts = 0
    errors = 0
    latencies_ms: list[float] = []
    last_msg_ts = time.perf_counter()

    with httpx.Client(timeout=10.0) as client:
        try:
            while processed < max_events:
                msg = consumer.poll(timeout=1.0)
                if msg is None:
                    if time.perf_counter() - last_msg_ts >= idle_timeout_sec:
                        break
                    continue
                if msg.error():
                    errors += 1
                    continue

                last_msg_ts = time.perf_counter()
                payload = json.loads(msg.value().decode("utf-8"))
                t0 = time.perf_counter()
                resp = client.post(scoring_url, json=payload)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if data["decision"] == "ALERT":
                        alerts += 1
                    processed += 1
                else:
                    errors += 1
        finally:
            consumer.close()

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    return {
        "processed": processed,
        "alerts": alerts,
        "alert_rate": round(alerts / max(processed, 1), 5),
        "errors": errors,
        "client_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "client_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "client_p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume Redpanda events and score via FastAPI")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--scoring-url", default="http://localhost:8000/score")
    parser.add_argument("--max-events", type=int, default=2000)
    parser.add_argument("--idle-timeout", type=float, default=8.0)
    parser.add_argument("--group-id", default="tx-fraud-scorer-consumer")
    args = parser.parse_args()

    stats = run_consumer(
        args.config,
        scoring_url=args.scoring_url,
        max_events=args.max_events,
        idle_timeout_sec=args.idle_timeout,
        group_id=args.group_id,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
