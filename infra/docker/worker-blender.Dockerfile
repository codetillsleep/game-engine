# GPL-isolated headless Blender LTS worker container (PRD Sections 2, 4, 13, 14).
FROM python:3.13-slim

ARG BLENDER_VERSION=4.2.3
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BLENDER_BIN=/opt/blender/blender

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      curl \
      xz-utils \
      libx11-6 \
      libxi6 \
      libxxf86vm1 \
      libxfixes3 \
      libxrender1 \
      libgl1 \
      libglu1-mesa \
      libsm6 \
      libice6 \
      libxkbcommon0 && \
    curl -fsSL "https://download.blender.org/release/Blender4.2/blender-${BLENDER_VERSION}-linux-x64.tar.xz" -o /tmp/blender.tar.xz && \
    mkdir -p /opt/blender && \
    tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 && \
    rm -f /tmp/blender.tar.xz && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system blender && useradd --system --gid blender --create-home blender

RUN /opt/blender/4.2/python/bin/python3.11 -m pip install --no-cache-dir --upgrade pip setuptools certifi

WORKDIR /app

COPY workers/blender /app/workers/blender

RUN pip install --upgrade pip setuptools && \
    pip install /app/workers/blender && \
    chown -R blender:blender /app

USER blender

CMD ["celery", "-A", "blender_worker.celery_app", "worker", "-Q", "blender", "--loglevel=info"]
