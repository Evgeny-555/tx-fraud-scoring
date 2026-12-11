from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from scipy.special import expit, logit

from tx_fraud.features.online import AsyncRedisFeatureStore
from tx_fraud.features.schema import encode_event_vector, make_entity_id
from tx_fraud.serving.db import AsyncDecisionLogger, DecisionRecord
from tx_fraud.serving.schemas import ScoreResponse, TransactionRequest

REQUEST_COUNT = Counter(
    "tx_fraud_requests_total",
    "Total fraud scoring requests",
    ["decision"],
)
ERROR_COUNT = Counter(
    "tx_fraud_errors_total",
    "Total fraud scoring errors",
)
REQUEST_LATENCY = Histogram(
    "tx_fraud_request_latency_seconds",
    "End-to-end fraud scoring request latency",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)
SCORE_DIFF_HIST = Histogram(
    "tx_fraud_champion_shadow_abs_diff",
    "Absolute score difference between champion and shadow models",
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
)


class OnnxScoringEngine:
    """Loads champion + shadow ONNX sessions and shared feature metadata."""

    def __init__(self, artifacts_dir: Path) -> None:
        meta_path = artifacts_dir / "feature_metadata.json"
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, dict[str, int]] = self.metadata["categorical_vocab"]
        self.calibration: dict[str, Any] = self.metadata["calibration"]
        self.threshold = float(self.metadata["champion_capacity_threshold"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1

        self.champion_sess = ort.InferenceSession(
            str(artifacts_dir / "champion.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.champion_input = self.champion_sess.get_inputs()[0].name

        shadow_path = artifacts_dir / "shadow_logreg.onnx"
        self.shadow_sess: ort.InferenceSession | None = None
        self.shadow_input = ""
        if shadow_path.exists():
            self.shadow_sess = ort.InferenceSession(
                str(shadow_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.shadow_input = self.shadow_sess.get_inputs()[0].name

    def _calibrate(self, raw_prob: float) -> float:
        mode = self.calibration.get("selected", "raw")
        if mode == "platt":
            platt = self.calibration["platt"]
            p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
            return float(expit(platt["coef"] * logit(p) + platt["intercept"]))
        if mode == "isotonic":
            iso = self.calibration["isotonic"]
            return float(np.interp(raw_prob, iso["x_thresholds"], iso["y_thresholds"]))
        return float(raw_prob)

    def score_champion(self, vec: np.ndarray) -> float:
        batch = vec.reshape(1, -1)
        out = self.champion_sess.run(None, {self.champion_input: batch})
        raw_prob = float(out[1][0, 1])
        return self._calibrate(raw_prob)

    def score_shadow(self, vec: np.ndarray) -> float | None:
        if self.shadow_sess is None:
            return None
        batch = vec.reshape(1, -1)
        out = self.shadow_sess.run(None, {self.shadow_input: batch})
        return float(out[1][0, 1])


def create_app(
    artifacts_dir: Path | None = None,
    redis_store: AsyncRedisFeatureStore | None = None,
    decision_logger: AsyncDecisionLogger | None = None,
) -> FastAPI:
    resolved_artifacts = artifacts_dir or Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    resolved_redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    resolved_pg_dsn = os.environ.get("POSTGRES_DSN", "")

    @contextlib.asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.engine = OnnxScoringEngine(resolved_artifacts)
        if redis_store is not None:
            application.state.feature_store = redis_store
            application.state.owns_redis = False
        elif os.environ.get("USE_FAKEREDIS") == "1":
            import fakeredis.aioredis

            application.state.feature_store = AsyncRedisFeatureStore(
                fakeredis.aioredis.FakeRedis(decode_responses=False)
            )
            application.state.owns_redis = True
        else:
            application.state.feature_store = AsyncRedisFeatureStore.from_url(resolved_redis_url)
            application.state.owns_redis = True

        if decision_logger is not None:
            application.state.decision_logger = decision_logger
            application.state.owns_logger = False
        else:
            dsn = resolved_pg_dsn if resolved_pg_dsn.strip() else None
            pg_logger = AsyncDecisionLogger(dsn)
            await pg_logger.start()
            application.state.decision_logger = pg_logger
            application.state.owns_logger = True

        application.state.shadow_tasks: set[asyncio.Task[None]] = set()
        try:
            yield
        finally:
            if application.state.shadow_tasks:
                await asyncio.gather(*application.state.shadow_tasks, return_exceptions=True)
            if application.state.owns_logger:
                await application.state.decision_logger.close()
            if application.state.owns_redis:
                await application.state.feature_store.client.aclose()

    application = FastAPI(title="tx-fraud-scoring", version="0.1.0", lifespan=lifespan)
    logger = logging.getLogger(__name__)

    async def _run_shadow_and_log(
        engine: OnnxScoringEngine,
        pg_logger: AsyncDecisionLogger,
        vec: np.ndarray,
        tx_id: int,
        tx_dt: int,
        entity_id: str,
        amt: float,
        champion_score: float,
        decision: str,
        latency_ms: float,
        velocity: dict[str, float],
    ) -> None:
        try:
            shadow_score = engine.score_shadow(vec)
            if shadow_score is not None and math.isfinite(shadow_score):
                SCORE_DIFF_HIST.observe(abs(champion_score - shadow_score))
            else:
                shadow_score = None
            pg_logger.enqueue(
                DecisionRecord(
                    transaction_id=tx_id,
                    transaction_dt=tx_dt,
                    entity_id=entity_id,
                    transaction_amt=amt,
                    champion_score=champion_score,
                    shadow_score=shadow_score,
                    decision=decision,
                    threshold=engine.threshold,
                    latency_ms=latency_ms,
                    tx_count_1h=velocity["tx_count_1h"],
                    tx_sum_24h=velocity["tx_sum_24h"],
                    amt_to_avg_7d=velocity["amt_to_avg_7d"],
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Shadow scoring background task failed: %s", exc)

    @application.get("/health")
    async def health() -> dict[str, str]:
        await application.state.feature_store.client.ping()
        return {"status": "ok"}

    @application.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post("/score", response_model=ScoreResponse)
    async def score_transaction(payload: TransactionRequest) -> ScoreResponse:
        t0 = time.perf_counter()
        try:
            event = payload.model_dump()
            engine: OnnxScoringEngine = application.state.engine
            store: AsyncRedisFeatureStore = application.state.feature_store

            velocity = await store.compute_and_record(event)
            vec = encode_event_vector(event, velocity, engine.vocab)
            champion_score = engine.score_champion(vec)

            decision = "ALERT" if champion_score >= engine.threshold else "APPROVE"
            entity_id = make_entity_id(event.get("card1"), event.get("card2"))
            elapsed_sec = time.perf_counter() - t0
            latency_ms = round(elapsed_sec * 1000.0, 3)

            REQUEST_COUNT.labels(decision=decision).inc()
            REQUEST_LATENCY.observe(elapsed_sec)

            task = asyncio.create_task(
                _run_shadow_and_log(
                    engine=engine,
                    pg_logger=application.state.decision_logger,
                    vec=vec,
                    tx_id=payload.TransactionID,
                    tx_dt=payload.TransactionDT,
                    entity_id=entity_id,
                    amt=payload.TransactionAmt,
                    champion_score=champion_score,
                    decision=decision,
                    latency_ms=latency_ms,
                    velocity=velocity,
                )
            )
            application.state.shadow_tasks.add(task)
            task.add_done_callback(application.state.shadow_tasks.discard)

            return ScoreResponse(
                transaction_id=payload.TransactionID,
                entity_id=entity_id,
                champion_score=round(champion_score, 6),
                decision=decision,
                threshold=round(engine.threshold, 6),
                shadow_scheduled=engine.shadow_sess is not None,
                latency_ms=latency_ms,
            )
        except Exception:
            ERROR_COUNT.inc()
            raise

    return application


app = create_app()
