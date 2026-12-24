# Multi-stage uv container image for massivekb-spectra-extractor.
# Build locally:
#   docker build -t massivekb-spectra-extractor:local .

ARG PYTHON_VERSION=3.12.10
ARG UV_VERSION=0.14.0

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install third-party dependencies first for layer caching.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:${PYTHON_VERSION}-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/bittremieux-lab/massivekb-spectra-extractor" \
      org.opencontainers.image.description="Extract MS2 and flanking MS1 spectra from MassIVE-KB into mzPeak or MGF" \
      org.opencontainers.image.licenses="Apache-2.0"

# procps provides `ps` required by Nextflow task metrics; ca-certificates enables HTTPS downloads.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates procps \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 appuser

COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1

USER appuser
ENTRYPOINT []
