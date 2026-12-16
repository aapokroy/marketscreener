FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.11-slim-bookworm AS dependencies
WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python

FROM python:3.11-slim-bookworm AS backend
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN mkdir -p /data && chown 10001:10001 /data
COPY --from=dependencies /app/.venv .venv/
COPY *.py alembic.ini label-definition.json ./
COPY stack/ stack/
COPY alembic/ alembic/
COPY configs/ configs/
COPY manifests/ manifests/
COPY experiment/ experiment/
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "stack.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM backend AS service
COPY --from=ui /ui/dist/ frontend/dist/
