FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

WORKDIR /app

COPY packages/meshcore /app/packages/meshcore
COPY packages/rigcore /app/packages/rigcore
COPY packages/providers /app/packages/providers
COPY apps/api /app/apps/api

RUN pip install --upgrade pip setuptools && \
    pip install /app/packages/meshcore /app/packages/rigcore /app/packages/providers /app/apps/api && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
