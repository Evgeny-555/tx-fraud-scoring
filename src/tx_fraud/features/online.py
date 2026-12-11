from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import redis
import redis.asyncio as aioredis

from tx_fraud.features.schema import (
    WINDOWS_SEC,
    _is_missing,
    make_entity_id,
    make_merchant_proxy,
)


def _decode_member(raw: str | bytes) -> str:
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def _build_event_payload(event: Mapping[str, Any]) -> tuple[str, int, int, str]:
    entity_id = make_entity_id(event.get("card1"), event.get("card2"))
    tx_id = int(event["TransactionID"])
    dt = int(event["TransactionDT"])
    amt = float(event.get("TransactionAmt") or 0.0)
    dev_raw = event.get("DeviceInfo")
    device_clean = None if _is_missing(dev_raw) else str(dev_raw).strip()
    merchant_proxy = make_merchant_proxy(event.get("R_emaildomain"), event.get("ProductCD"))
    payload = json.dumps([tx_id, amt, device_clean, merchant_proxy], separators=(",", ":"))
    return entity_id, dt, tx_id, payload


def _aggregate_velocity(
    dt: int,
    tx_id: int,
    amt: float,
    win_entries: list[tuple[str | bytes, float]],
    last_entries: list[tuple[str | bytes, float]],
) -> dict[str, float]:
    w1h = dt - WINDOWS_SEC["1h"]
    w24h = dt - WINDOWS_SEC["24h"]

    c1h = c24h = c7d = 0
    s1h = s24h = s7d = 0.0
    devices_24h: set[str] = set()
    merchants_24h: set[str] = set()

    for raw_member, raw_score in win_entries:
        prev_dt = int(round(raw_score))
        prev_tx_id, prev_amt, prev_dev, prev_merch = json.loads(_decode_member(raw_member))
        if prev_dt > dt or (prev_dt == dt and prev_tx_id >= tx_id):
            continue

        c7d += 1
        s7d += float(prev_amt)
        if prev_dt >= w24h:
            c24h += 1
            s24h += float(prev_amt)
            if prev_dev is not None:
                devices_24h.add(prev_dev)
            merchants_24h.add(prev_merch)
        if prev_dt >= w1h:
            c1h += 1
            s1h += float(prev_amt)

    prev_dt_max: int | None = None
    for raw_member, raw_score in last_entries:
        p_dt = int(round(raw_score))
        p_tx_id = int(_decode_member(raw_member))
        is_prior = p_dt < dt or (p_dt == dt and p_tx_id < tx_id)
        if is_prior and (prev_dt_max is None or p_dt > prev_dt_max):
            prev_dt_max = p_dt

    time_since_prev = -1.0 if prev_dt_max is None else float(dt - prev_dt_max)
    amt_to_avg_7d = amt / (s7d / c7d) if (c7d > 0 and s7d > 0.0) else 1.0

    return {
        "tx_count_1h": float(c1h),
        "tx_sum_1h": float(s1h),
        "tx_count_24h": float(c24h),
        "tx_sum_24h": float(s24h),
        "tx_count_7d": float(c7d),
        "tx_sum_7d": float(s7d),
        "time_since_prev_tx": time_since_prev,
        "amt_to_avg_7d": float(amt_to_avg_7d),
        "unique_devices_24h": float(len(devices_24h)),
        "unique_merchants_24h": float(len(merchants_24h)),
    }


class RedisFeatureStore:
    """Synchronous Redis sliding-window online feature store."""

    def __init__(self, client: redis.Redis, prefix: str = "txf") -> None:
        self.client = client
        self.prefix = prefix

    @classmethod
    def from_url(cls, url: str, prefix: str = "txf") -> RedisFeatureStore:
        return cls(redis.Redis.from_url(url, decode_responses=False), prefix=prefix)

    def _keys(self, entity_id: str) -> tuple[str, str]:
        return f"{self.prefix}:win:{entity_id}", f"{self.prefix}:last:{entity_id}"

    def compute_velocity(self, event: Mapping[str, Any]) -> dict[str, float]:
        entity_id, dt, tx_id, _ = _build_event_payload(event)
        amt = float(event.get("TransactionAmt") or 0.0)
        win_key, last_key = self._keys(entity_id)

        pipe = self.client.pipeline(transaction=False)
        pipe.zrangebyscore(win_key, dt - WINDOWS_SEC["7d"], dt, withscores=True)
        pipe.zrevrange(last_key, 0, 7, withscores=True)
        win_entries, last_entries = pipe.execute()
        return _aggregate_velocity(dt, tx_id, amt, win_entries, last_entries)

    def record_event(self, event: Mapping[str, Any]) -> None:
        entity_id, dt, tx_id, payload = _build_event_payload(event)
        win_key, last_key = self._keys(entity_id)
        prune_before = f"({dt - WINDOWS_SEC['7d']}"

        pipe = self.client.pipeline(transaction=False)
        pipe.zadd(win_key, {payload: float(dt)})
        pipe.zremrangebyscore(win_key, "-inf", prune_before)
        pipe.zadd(last_key, {str(tx_id): float(dt)})
        pipe.zremrangebyrank(last_key, 0, -9)
        pipe.execute()

    def compute_and_record(self, event: Mapping[str, Any]) -> dict[str, float]:
        velocity = self.compute_velocity(event)
        self.record_event(event)
        return velocity


class AsyncRedisFeatureStore:
    """Asynchronous Redis sliding-window online feature store for FastAPI serving."""

    def __init__(self, client: aioredis.Redis, prefix: str = "txf") -> None:
        self.client = client
        self.prefix = prefix

    @classmethod
    def from_url(cls, url: str, prefix: str = "txf") -> AsyncRedisFeatureStore:
        return cls(aioredis.from_url(url, decode_responses=False), prefix=prefix)

    def _keys(self, entity_id: str) -> tuple[str, str]:
        return f"{self.prefix}:win:{entity_id}", f"{self.prefix}:last:{entity_id}"

    async def compute_velocity(self, event: Mapping[str, Any]) -> dict[str, float]:
        entity_id, dt, tx_id, _ = _build_event_payload(event)
        amt = float(event.get("TransactionAmt") or 0.0)
        win_key, last_key = self._keys(entity_id)

        async with self.client.pipeline(transaction=False) as pipe:
            pipe.zrangebyscore(win_key, dt - WINDOWS_SEC["7d"], dt, withscores=True)
            pipe.zrevrange(last_key, 0, 7, withscores=True)
            win_entries, last_entries = await pipe.execute()
        return _aggregate_velocity(dt, tx_id, amt, win_entries, last_entries)

    async def record_event(self, event: Mapping[str, Any]) -> None:
        entity_id, dt, tx_id, payload = _build_event_payload(event)
        win_key, last_key = self._keys(entity_id)
        prune_before = f"({dt - WINDOWS_SEC['7d']}"

        async with self.client.pipeline(transaction=False) as pipe:
            pipe.zadd(win_key, {payload: float(dt)})
            pipe.zremrangebyscore(win_key, "-inf", prune_before)
            pipe.zadd(last_key, {str(tx_id): float(dt)})
            pipe.zremrangebyrank(last_key, 0, -9)
            await pipe.execute()

    async def compute_and_record(self, event: Mapping[str, Any]) -> dict[str, float]:
        velocity = await self.compute_velocity(event)
        await self.record_event(event)
        return velocity
