# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Bake the models into the image so containers start fast and work offline.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')" && \
    python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder as T; T('${RERANKER_MODEL}')"

RUN useradd --create-home --uid 10001 app && chown -R app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"

# One worker per container: scale by running more containers, not more workers.
CMD ["uvicorn", "grounded_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
