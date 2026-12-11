from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import time
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from tx_fraud.config import load_config
from tx_fraud.features.schema import RAW_EVENT_COLUMNS


def _prepare_payloads(parquet_path: Path, limit: int) -> list[dict]:
    df = (
        pl.read_parquet(parquet_path)
        .sort(["TransactionDT", "TransactionID"])
        .select([c for c in RAW_EVENT_COLUMNS])
        .head(limit)
    )
    payloads: list[dict] = []
    for row in df.iter_rows(named=True):
        clean = {
            k: v
            for k, v in row.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        }
        payloads.append(clean)
    return payloads


async def run_benchmark(
    url: str,
    payloads: list[dict],
    concurrency: int,
    warmup: int,
) -> dict:
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        for row in payloads[:warmup]:
            r = await client.post(url, json=row)
            r.raise_for_status()

        test_rows = payloads[warmup:]
        queue: asyncio.Queue[dict] = asyncio.Queue()
        for row in test_rows:
            queue.put_nowait(row)

        latencies_ms: list[float] = []
        server_latencies_ms: list[float] = []
        alerts = 0
        errors = 0

        async def worker() -> None:
            nonlocal alerts, errors
            while True:
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                t0 = time.perf_counter()
                try:
                    resp = await client.post(url, json=item)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        latencies_ms.append(elapsed_ms)
                        body = resp.json()
                        server_latencies_ms.append(float(body["latency_ms"]))
                        if body["decision"] == "ALERT":
                            alerts += 1
                    else:
                        errors += 1
                except Exception:  # noqa: BLE001
                    errors += 1
                finally:
                    queue.task_done()

        t_start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        total_sec = time.perf_counter() - t_start

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    srv = (
        np.asarray(server_latencies_ms, dtype=np.float64)
        if server_latencies_ms
        else np.array([0.0])
    )
    completed = len(latencies_ms)

    return {
        "target_url": url,
        "concurrency": concurrency,
        "warmup_requests": warmup,
        "measured_requests": completed,
        "errors": errors,
        "alerts": alerts,
        "alert_rate": round(alerts / max(completed, 1), 5),
        "elapsed_sec": round(total_sec, 3),
        "throughput_rps": round(completed / max(total_sec, 1e-6), 2),
        "client_latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "mean": round(float(np.mean(arr)), 3),
            "max": round(float(np.max(arr)), 3),
        },
        "server_latency_ms": {
            "p50": round(float(np.percentile(srv, 50)), 3),
            "p95": round(float(np.percentile(srv, 95)), 3),
            "p99": round(float(np.percentile(srv, 99)), 3),
        },
        "machine": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
        },
        "latencies_sample_ms": [round(float(x), 3) for x in arr[:2000]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Async HTTP load benchmark for scoring API")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--url", default="http://localhost:8000/score")
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", default="reports/loadtest.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    payloads = _prepare_payloads(cfg.processed_dir / "oot.parquet", args.requests + args.warmup)
    res = asyncio.run(run_benchmark(args.url, payloads, args.concurrency, args.warmup))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = {k: v for k, v in res.items() if k != "latencies_sample_ms"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
