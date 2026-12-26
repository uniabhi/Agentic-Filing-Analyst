FROM ghcr.io/astral-sh/uv:0.6.11 AS uv
FROM python:3.11-slim-bookworm AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models HF_HUB_DISABLE_TELEMETRY=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True TOKENIZERS_PARALLELISM=false
RUN groupadd --gid 10001 analyst && useradd --uid 10001 --gid 10001 --create-home analyst \
    && mkdir -p data/raw data/parsed data/indexes data/runtime models \
    && chown -R analyst:analyst data models
COPY --from=dependencies /app/.venv /app/.venv
COPY data/filings.csv data/
COPY benchmarks/ benchmarks/
COPY .streamlit/config.toml .streamlit/
COPY src/filing_analyst/ src/filing_analyst/
COPY scripts/docker_smoke.py scripts/
USER analyst
CMD ["python", "-m", "filing_analyst.api"]
