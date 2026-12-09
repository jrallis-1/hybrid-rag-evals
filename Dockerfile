FROM python:3.13-slim AS base
# uv from PyPI (not ghcr.io): some hosts cannot pull from GitHub's registry
RUN pip install --no-cache-dir uv==0.13.13
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 UV_HTTP_TIMEOUT=900
WORKDIR /app

# dependencies first, for layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data ./data
COPY evals ./evals
RUN uv sync --frozen --no-dev

RUN useradd --create-home app && mkdir -p /app/.cache && chown app /app/.cache
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["ragevals", "serve", "--host", "0.0.0.0", "--port", "8000"]
