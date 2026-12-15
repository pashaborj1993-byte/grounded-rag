.PHONY: up down ingest test lint fmt

up:          ## Start Qdrant + API
	docker compose up -d --build

down:
	docker compose down

ingest:      ## Load ./sample_docs into Qdrant
	docker compose run --rm ingest

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

fmt:
	ruff format src tests && ruff check --fix src tests
