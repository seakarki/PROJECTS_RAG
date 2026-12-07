FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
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
EXPOSE 8000
CMD ["uvicorn", "src.rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]