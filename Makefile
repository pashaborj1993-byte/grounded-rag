.PHONY: demo up up-ollama down ingest test lint fmt

up:          ## Start Qdrant + API (no LLM needed: extractive answers)
	docker compose up -d --build

up-ollama:   ## Start Qdrant + API + Ollama, pull llama3.2, answer with it
	RAG_LLM_PROVIDER=ollama docker compose --profile ollama up -d --build

demo:        ## No Docker, no key: ChromaDB in ./.chroma, UI on http://localhost:8000
	test -d .venv || python3 -m venv .venv
	.venv/bin/pip install -q -e ".[chroma]"
	RAG_STORE=chroma .venv/bin/grounded-rag-ingest sample_docs
	RAG_STORE=chroma .venv/bin/uvicorn grounded_rag.api:app --port 8000

down:
	docker compose --profile ollama down

ingest:      ## Load ./sample_docs into Qdrant
	docker compose run --rm ingest

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

fmt:
	ruff format src tests && ruff check --fix src tests
