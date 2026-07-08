FROM python:3.12-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install poetry==2.3.1
WORKDIR /app

COPY pyproject.toml poetry.lock* ./
ARG POETRY_INSTALL_CACHE_BUST=2026-04-09-feed-ml
# Private git deps auth via BuildKit secret (never baked into layers)
RUN --mount=type=secret,id=netrc,target=/root/.netrc \
    poetry config virtualenvs.create false && poetry install --no-root --only main

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1001 vihi && \
    useradd -u 1001 -g vihi -s /bin/sh -m vihi

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY . .

RUN chown -R vihi:vihi /app

USER vihi

EXPOSE 50051
EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS "http://localhost:${FEED_ML_ADMIN_PORT:-9090}/health" || exit 1

ENTRYPOINT ["python", "-m", "app.main"]
