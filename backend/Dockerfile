# syntax=docker/dockerfile:1
# Backend image: a builder stage resolves the locked dependencies with uv, and the
# runtime stage keeps only the virtualenv, run by a non-root user.
# Base images are pinned by their multi-arch index digest; the tag is a comment.

# python:3.14-slim-trixie
FROM python:3.14-slim-trixie@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b AS builder

# uv:0.13.9 (only the binary is taken from this image)
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /bin/uv

# Compile .pyc now: the runtime container is read-only, so Python cannot write them later.
# Copy files instead of hard-linking from uv's cache, which is not kept in the image.
# Use the image's Python, never a downloaded one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, in their own layer: it stays cached while only src/ changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the project itself, installed as a regular (non-editable) package, so the
# runtime stage needs nothing but the virtualenv.
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable


# python:3.14-slim-trixie (same digest as the builder: the venv points to /usr/local/bin/python)
FROM python:3.14-slim-trixie@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b AS runtime

# Fixed, numeric ids: an orchestrator can check runAsNonRoot, and the id does not
# clash with the usual host users (1000) or postgres (999).
RUN groupadd --system --gid 10001 jazzbot \
    && useradd --system --uid 10001 --gid jazzbot --no-create-home --shell /usr/sbin/nologin jazzbot

# The working directory resolves LLMSettings' relative default, config/llm.toml.
WORKDIR /app

# Owned by root: the process can read its code and config but not modify them.
COPY --from=builder /app/.venv /app/.venv
COPY config/ config/
COPY prompts/ prompts/
# Read by the one-shot migrate service (alembic upgrade head); the API never runs them.
COPY alembic.ini ./
COPY migrations/ migrations/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# The commit /ready reports: a build arg, since the build context (backend/) has no
# .git. Declared late, so a new SHA leaves the layers above cached.
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA

USER 10001:10001
EXPOSE 8000

# Exec form: uvicorn is PID 1 and receives SIGTERM directly on `docker compose down`.
# 0.0.0.0 is inside the container only; compose publishes the port on 127.0.0.1.
# One worker: the token key and the conversations live in that process's memory.
CMD ["uvicorn", "jazzbot.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
