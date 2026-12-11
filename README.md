# AI 3D Platform

Web platform to upload/generate, analyze, repair, auto-rig, animate, and export 3D models.
See [`AI_3D_PLATFORM.prd`](AI_3D_PLATFORM.prd) for the authoritative product and engineering specification.

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `/apps/web` | Next.js, React, TypeScript (strict), Tailwind, Three.js / React Three Fiber app |
| `/apps/api` | FastAPI backend (`/v1` REST, Auth, Projects, Assets, Jobs, Rigs, Billing) |
| `/workers/cpu` | Sandboxed Celery CPU workers (ingest, canonicalize, analyze, repair) |
| `/workers/gpu` | Celery GPU workers (ML inference; `safetensors` + checksum only) |
| `/workers/blender` | GPL-isolated headless Blender LTS container + versioned scripts |
| `/packages/meshcore` | Shared `CanonicalMesh`, parsers, serializers, geometry features (train + serve) |
| `/packages/rigcore` | Rig schema, templates (`H-Core`, `H-Full`), validators, retarget maps |
| `/packages/providers` | `GenerationProvider` / `MotionProvider` adapter interfaces |
| `/ml` | Training, evaluation, configs, and benchmarks (never imported by `/apps` or `/workers`) |
| `/infra` | Dockerfiles, Compose notes, Terraform, and Kubernetes manifests |
| `/docs` | Metrics log (`metrics.md`), license ledger (`licenses.md`), ADRs, runbooks |
| `/tests` | Conformance corpus, golden meshes, golden characters |

## Prerequisites

- Docker & Docker Compose v2
- Python 3.11+ (`ruff`, `mypy`, `pytest`, `pre-commit`)
- Node.js 22+ & npm

## Local Quickstart

1. Copy environment variables:
   ```sh
   cp .env.example .env
   ```
2. Start the local stack (Postgres, Redis, MinIO, API, Web, CPU & Blender workers):
   ```sh
   docker compose up --build
   ```
3. Optional GPU worker profile:
   ```sh
   docker compose --profile gpu up --build
   ```
4. Install pre-commit hooks locally:
   ```sh
   pre-commit install
   ```

## Service Endpoints (Local Dev)

- Web App: http://localhost:3000
- API Health: http://localhost:8000/v1/health
- API OpenAPI: http://localhost:8000/docs
- MinIO Console: http://localhost:9001
