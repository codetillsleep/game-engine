FROM nvidia/cuda:13.5.0-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3.11 python3-pip && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system worker && useradd --system --gid worker --create-home worker

WORKDIR /app

COPY packages/meshcore /app/packages/meshcore
COPY packages/rigcore /app/packages/rigcore
COPY packages/providers /app/packages/providers
COPY workers/gpu /app/workers/gpu

RUN python3.11 -m pip install --upgrade pip && \
    python3.11 -m pip install /app/packages/meshcore /app/packages/rigcore /app/packages/providers /app/workers/gpu && \
    chown -R worker:worker /app

USER worker

CMD ["python3.11", "-m", "celery", "-A", "gpu_worker.celery_app", "worker", "-Q", "gpu", "--loglevel=info"]
