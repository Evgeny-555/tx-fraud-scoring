# ADR 002: Thin Redis Feature Layer Over Feast

## Status
Accepted

## Context
Real-time scoring requires sliding-window entity velocity aggregates (1h, 24h, 7d counts/sums, 24h distinct devices/merchants, time since previous event) that match DuckDB offline point-in-time joins within `1e-5`, including same-second tie-breaking.

## Decision
Implement a thin Redis Sorted Set (`ZSET`) wrapper (`src/tx_fraud/features/online.py`) using two keys per `card1_card2` entity: `txf:win:{entity_id}` (pruned at 7d, holding ~107 entries on average vs 387 for 30d) and `txf:last:{entity_id}` (capped to 8 entries for `time_since_prev_tx` across >7d gaps).

## Consequences
- Guarantees offline/online numerical parity (`<= 1e-5` across all 152 tested events) with two pipelined Redis commands and zero external feature-store control plane.
- Keeps local Compose stack lightweight (`redis:7-alpine` alongside Redpanda, FastAPI, Postgres, Prometheus, Grafana).
- Trade-off: No web feature catalog UI, lineage graph, or multi-team RBAC; historical point-in-time backfills stay in DuckDB (`offline.py`).
