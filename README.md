# tx-fraud-scoring

Система скоринга транзакционного фрода в реальном времени и потокового расчета признаков на базе датасета IEEE-CIS Fraud Detection (`590,540` транзакций, доля фрода `3.50%`, горизонт `182` дня).

## Постановка задачи и ограничения

- **Delayed feedback (задержка разметки):** подтверждения чарджбэков приходят спустя недели после транзакции; наивное переобучение помечает невызревший фрод как `0` и разрушает калибровку.
- **Пропускная способность очереди расследований (Alert Capacity):** ручной разбор ограничен `0.5%` от потока транзакций (стоимость проверки `$15` за алерт, коэффициент возврата предотвращенного фрода `80%`).
- **Бюджет latency и feature parity:** онлайн-скоринг и расчет оконных velocity-признаков должны укладываться в миллисекунды при расхождении с offline-витриной не более `1e-5`.

## Схема потока данных

```
  IEEE-CIS Raw CSVs ──> DuckDB Point-in-Time Engine ──> Train / Val / OOT Parquet
         │                  (окна 1h, 24h, 7d)                    │
         │                                                        ▼
         │                                          LightGBM + Platt / LogReg
         │                                            (ONNX Export + Metadata)
         ▼                                                        │
  OOT Event Replay ──> Redpanda (transactions.raw)                │
                             │                                    ▼
                             └──> Consumer ──> FastAPI (/score) <─┴─ Redis ZSET Store
                                                 │                     (parity <= 1e-5)
                                                 ├──> Champion ONNX (синхронный ответ)
                                                 ├──> Shadow LogReg ONNX (async task)
                                                 ├──> PostgreSQL (батчевый аудит)
                                                 └──> Prometheus / Grafana / PSI-CSI Drift
```

## Измеренные результаты (OOT-сплит: 118,107 транзакций, 4,063 фрода)

Хронологическое разбиение: Train `383,852` (`110.28` дн., фрод `3.42%`), Validation `88,581` (`29.84` дн., фрод `3.92%`), Out-of-Time (OOT) Test `118,107` (`41.88` дн., фрод `3.44%`).

| Модель / Вариант | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1.0% FPR | Brier Score | Net Savings (лимит 0.5%) |
| --- | --- | --- | --- | --- | --- | --- |
| `LogisticRegression` (Winsor + OHE) | 0.3370 | 0.8259 | 23.01% | 28.48% | 0.02726 | $4,927.66 (`238` алертов) |
| `LightGBM` (raw) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02301 | -- |
| `LightGBM + Platt` (Champion) | 0.5044 | 0.9058 | 34.85% | 41.52% | 0.02305 | $22,818.01 (`443` алерта, precision 92.3%) |
| `LightGBM + Isotonic` | 0.4929 | 0.9054 | 34.38% | 39.82% | 0.02315 | -- |

При пороге `0.9725`, откалиброванном на квоте `0.5%` validation-сплита, Champion-модель на OOT выдает `443` алерта (`0.375%` трафика, `0.030%` FPR, предотвращено потерь `$29,463.01` при затратах на разбор `$6,645.00`). Для сравнения, оптимизация порога по F1 (`0.2990`) генерирует `3,186` алертов (`2.70%` трафика — в `5.4x` выше лимита очереди).

### Деградация при Delayed Feedback (Train + Val -> OOT)

| Режим обучения | Искажено фрода | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Brier Score | Net Savings |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle (`0d` delay) | 0 | 0.5689 | 0.9224 | 40.12% | 0.02104 | $18,599.77 |
| Naive `14d` delay | 1,336 | 0.5004 | 0.9097 | 31.90% | 0.02388 | $9,071.65 |
| Naive `30d` delay | 3,487 | 0.2201 | 0.6892 | 13.00% | 0.03061 | $4,594.48 |
| Maturity-censored `30d` | 0 | 0.5008 | 0.9046 | 34.90% | 0.02309 | $17,241.59 |

### Latency инференса и нагрузочный тест

- **Микробенчмарк ONNX Runtime (`champion.onnx`, single-row CPU):** `p50 = 0.130 ms`, `p95 = 0.457 ms`, `p99 = 0.833 ms` (расхождение с нативным `predict_proba` LightGBM `< 4e-7`).
- **Сквозной поток через Redpanda (`2,000` реальных OOT-событий):** producer отправил события со скоростью `959.4` events/s (`2.085s`); последовательный consumer проскорил `2,000/2,000` событий через `FastAPI + ONNX + Docker Redis + PostgreSQL` с `0` ошибок (`9` алертов = `0.45%`), client `p50 = 5.28 ms`, `p95 = 6.82 ms`, `p99 = 7.90 ms`. В PostgreSQL записаны все `2,000` champion- и фоновых shadow-скоров (среднее `|champion - shadow| = 0.0274`).
- **Нагрузочный тест HTTP `/score` на Docker Compose (`3,000` реальных OOT-событий, `150` warmup, `concurrency=16`, `uvicorn --workers 4` + `redis:7-alpine` + `postgres:16-alpine`):** `570.15 RPS` (`5.262s`), `0` ошибок, `11` алертов (`0.367%`); server handler latency `p50 = 4.28 ms`, `p95 = 9.63 ms`, `p99 = 12.59 ms`; client-observed latency `p50 = 25.22 ms`, `p95 = 40.34 ms`, `p99 = 51.75 ms` (AMD Ryzen 7 7735H, 16 logical CPUs, 15.2 GB RAM, Windows 11 Docker Desktop).

### Мониторинг дрейфа (`Train` vs `OOT` и Replay)

PSI скоров Champion-модели составляет `0.0027` (`stable`) на всем OOT (`118,107` строк) и `0.0053` (`stable`) по `2,000` записям replay из PostgreSQL. По CSI признаков выделяются `D15` (`0.1007`, `moderate_shift` из-за сдвига давности истории с течением времени) и `id_02` (`0.0596`, `stable`).

## Диагностические графики

![PR-кривая и область низкого FPR](reports/figures/pr_recall_at_fpr.png)

![Деградация при задержке разметки](reports/figures/delayed_feedback_degradation.png)

![Распределение latency HTTP-запросов](reports/figures/latency_distribution.png)

## Инженерная документация

- [Аудит данных (data_audit.md)](docs/data_audit.md) — структурные пропуски (MNAR), нестационарность по 30-дневным окнам, sub-cent FX-признаки и всплески в пределах одной секунды.
- [Эксперименты и отклоненные гипотезы (experiments.md)](docs/experiments.md) — замеры `class_weight="balanced"`, `SMOTE`, 3-модельного ансамбля и 30-дневного окна velocity.
- Architecture Decision Records (ADR):
  - [ADR 001: ONNX Runtime для сервинга моделей](docs/adr/001-onnx-runtime-serving.md)
  - [ADR 002: Тонкий слой над Redis вместо Feast](docs/adr/002-redis-online-features.md)
  - [ADR 003: Выбор порога по квоте алертов вместо F1](docs/adr/003-threshold-capacity-policy.md)

## Known Limitations (ограничения текущей реализации)

1. **Счетчики Prometheus при `--workers 4`:** контейнер `scoring-api` запускает 4 воркера `uvicorn` без `PROMETHEUS_MULTIPROC_DIR`, поэтому `/metrics` отдает счетчики только одного из воркеров, обработавшего scrape-запрос.
2. **Составной ключ сущности (`card1_card2`):** в IEEE-CIS нет сквозного `customer_id`; пропущенный `card2` (`1.51%`) попадает в общий бакет `"na"`, а транзакции разных карт одного клиента не связываются.
3. **Статический порог при сдвиге скоров:** фиксированный квантильный порог (`0.9725`) снижает число алертов при сжатии скоров из-за delayed feedback (`94` алерта при наивной задержке 14д против `338` у Oracle), что требует регулярной рекалибровки.
4. **Внешний файл метаданных:** словари категорий и коэффициенты Platt хранятся в `feature_metadata.json` отдельно от `champion.onnx` и должны деплоиться атомарно.

## Воспроизводимый запуск

```bash
uv sync --extra dev
uv run python -m tx_fraud.data.download
uv run python -m tx_fraud.data.audit
uv run python -m tx_fraud.features.offline
uv run python -m tx_fraud.modeling.train
uv run python -m tx_fraud.modeling.delayed_feedback
uv run python -m tx_fraud.modeling.experiments
uv run python -m tx_fraud.monitoring.drift_report
uv run pytest -v
```

Запуск полного Docker-стека (Redpanda на `19092`, Redis на `16379`, FastAPI + ONNX на `8000`, PostgreSQL на `15432`, Prometheus на `9090`, Grafana на `3000`):

```bash
docker compose up -d --build
uv run python -m tx_fraud.streaming.replay --limit 2000
uv run python -m tx_fraud.streaming.consumer --max-events 2000
uv run python -m tx_fraud.monitoring.drift_report --postgres-dsn postgresql://fraud:fraud@localhost:15432/fraud_db
uv run python loadtest/benchmark.py --requests 3000 --concurrency 16
```
