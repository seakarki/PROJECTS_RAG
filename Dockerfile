
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app


RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY README.md ./

RUN uv sync --frozen --no-dev --no-install-project

ENV PATH="/app/.venv/bin:$PATH"

COPY src ./src
RUN uv sync --frozen --no-dev

COPY models ./models
RUN chmod -R a+rX /app/models

# Create a non-root application user
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
