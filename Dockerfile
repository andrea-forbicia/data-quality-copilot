# API image, built in two stages (D41): the builder installs the dependencies with
# uv, the runtime gets only the virtual environment, the code and the prompts.

# --- Builder ---------------------------------------------------------------
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /bin/uv

# Compile to bytecode at build time (faster start); copy instead of hard-linking,
# since the uv cache is a separate mount; do not download another Python.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first: this layer stays in the build cache until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Then the project itself: a code change rebuilds only from here.
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# --- Runtime ---------------------------------------------------------------
FROM python:3.12-slim

# The user of the host, so that the API can write in the bind-mounted logs/ folder
# (D57): `make` passes its UID; 1000 is the first user of a Linux host.
# --non-unique only matters for a host user that is root.
ARG UID=1000
RUN useradd --create-home --non-unique --uid ${UID} app

WORKDIR /app

# Same path as in the builder: the scripts in .venv/bin point to it.
COPY --from=builder /app/.venv /app/.venv
COPY prompts ./prompts
RUN mkdir logs && chown app:app logs

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "--factory", "dq_copilot.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
