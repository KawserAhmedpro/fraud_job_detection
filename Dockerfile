# Stage 1: Build React + Vite production assets
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
ENV VITE_API_BASE_URL=/api
RUN npm run build

# Stage 2: Minimal Python 3.13 FastAPI runtime (Render Free 512MB optimized)
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    JOBSHIELD_FRONTEND_DIST_DIR=/app/frontend_dist \
    JOBSHIELD_DATABASE_URL=sqlite:////tmp/jobshield_prod.db \
    JOBSHIELD_PUBLIC_ISOLATION_MODE=true

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy backend, inference ML modules, and runtime artifacts only
COPY --chown=user:user ml/__init__.py ml/config.py ml/preprocessing.py ml/features.py ml/explain.py ml/warnings.py ./ml/
COPY --chown=user:user backend/ ./backend/
COPY --chown=user:user artifacts/detailed_model_pipeline.joblib artifacts/quick_model_pipeline.joblib artifacts/model_metadata.json artifacts/metrics_summary.json ./artifacts/
COPY --from=frontend-builder --chown=user:user /app/frontend/dist ./frontend_dist

USER user
EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
