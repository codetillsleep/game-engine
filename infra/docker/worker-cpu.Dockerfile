FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --system worker && useradd --system --gid worker --create-home worker

WORKDIR /app

COPY packages/meshcore /app/packages/meshcore
COPY workers/cpu /app/workers/cpu

RUN pip install --upgrade pip setuptools && \
    pip install /app/packages/meshcore /app/workers/cpu && \
    chown -R worker:worker /app

USER worker

CMD ["celery", "-A", "cpu_worker.celery_app", "worker", "-Q", "cpu", "--loglevel=info"]
