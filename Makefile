UV ?= uv
PYTHON ?= $(UV) run python

.PHONY: setup download audit features train experiments drift test lint serve-local up down replay loadtest plots

setup:
	$(UV) sync --extra dev

download:
	$(PYTHON) -m tx_fraud.data.download

audit:
	$(PYTHON) -m tx_fraud.data.audit

features:
	$(PYTHON) -m tx_fraud.features.offline

train:
	$(PYTHON) -m tx_fraud.modeling.train

experiments:
	$(PYTHON) -m tx_fraud.modeling.experiments

drift:
	$(PYTHON) -m tx_fraud.monitoring.drift_report

plots:
	$(PYTHON) -m tx_fraud.monitoring.plots

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check src tests loadtest

serve-local:
	$(UV) run uvicorn tx_fraud.serving.app:app --host 0.0.0.0 --port 8000

up:
	docker compose up -d --build

down:
	docker compose down

replay:
	$(PYTHON) -m tx_fraud.streaming.replay

loadtest:
	$(PYTHON) loadtest/benchmark.py
