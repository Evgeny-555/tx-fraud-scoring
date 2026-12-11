from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass

import psycopg

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS scoring_decisions (
    id BIGSERIAL PRIMARY KEY,
    transaction_id BIGINT NOT NULL,
    transaction_dt BIGINT NOT NULL,
    entity_id TEXT NOT NULL,
    transaction_amt DOUBLE PRECISION NOT NULL,
    champion_score DOUBLE PRECISION NOT NULL,
    shadow_score DOUBLE PRECISION,
    decision TEXT NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    tx_count_1h DOUBLE PRECISION NOT NULL,
    tx_sum_24h DOUBLE PRECISION NOT NULL,
    amt_to_avg_7d DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_scoring_decisions_dt ON scoring_decisions (transaction_dt);
"""

INSERT_SQL = """
INSERT INTO scoring_decisions (
    transaction_id, transaction_dt, entity_id, transaction_amt,
    champion_score, shadow_score, decision, threshold, latency_ms,
    tx_count_1h, tx_sum_24h, amt_to_avg_7d
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


@dataclass(slots=True)
class DecisionRecord:
    transaction_id: int
    transaction_dt: int
    entity_id: str
    transaction_amt: float
    champion_score: float
    shadow_score: float | None
    decision: str
    threshold: float
    latency_ms: float
    tx_count_1h: float
    tx_sum_24h: float
    amt_to_avg_7d: float

    def as_tuple(self) -> tuple:
        return (
            self.transaction_id,
            self.transaction_dt,
            self.entity_id,
            self.transaction_amt,
            self.champion_score,
            self.shadow_score,
            self.decision,
            self.threshold,
            self.latency_ms,
            self.tx_count_1h,
            self.tx_sum_24h,
            self.amt_to_avg_7d,
        )


class AsyncDecisionLogger:
    """Non-blocking queued writer that batches decision logs to PostgreSQL."""

    def __init__(self, dsn: str | None, max_queue: int = 10000, batch_size: int = 100) -> None:
        self.dsn = dsn
        self.batch_size = batch_size
        self._queue: asyncio.Queue[DecisionRecord] = asyncio.Queue(maxsize=max_queue)
        self._task: asyncio.Task[None] | None = None
        self._conn: psycopg.AsyncConnection | None = None

    async def start(self) -> None:
        if not self.dsn:
            return
        self._conn = await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)
        await self._conn.execute(CREATE_TABLE_SQL)
        self._task = asyncio.create_task(self._worker())

    def enqueue(self, record: DecisionRecord) -> bool:
        if not self.dsn:
            return False
        try:
            self._queue.put_nowait(record)
            return True
        except asyncio.QueueFull:
            return False

    async def _flush_batch(self, batch: list[DecisionRecord]) -> None:
        if not batch or self._conn is None:
            return
        async with self._conn.cursor() as cur:
            await cur.executemany(INSERT_SQL, [r.as_tuple() for r in batch])

    async def _worker(self) -> None:
        while True:
            item = await self._queue.get()
            batch = [item]
            while len(batch) < self.batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                await self._flush_batch(batch)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to flush decision batch to Postgres: %s", exc)
            finally:
                for _ in batch:
                    self._queue.task_done()

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        remaining: list[DecisionRecord] = []
        while not self._queue.empty():
            remaining.append(self._queue.get_nowait())
        if remaining:
            with contextlib.suppress(Exception):
                await self._flush_batch(remaining)
        if self._conn is not None:
            await self._conn.close()
