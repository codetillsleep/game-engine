---
trigger: always_on
description: Core project rules from AI_3D_PLATFORM.prd Sections 0, 2, and 4
---

# AI 3D Platform — Workspace Rules

`AI_3D_PLATFORM.prd` at the repo root is the single source of truth. If code and the PRD disagree, stop and ask.

## Workflow & Process (PRD Section 0)
- Work ONE phase at a time, ONE milestone at a time. Do not start Phase N+1 until Phase N "Done When" is true.
- Reference task IDs (e.g., `P1-01`) in commit messages, PRs, and `TODO(<task-id>)` markers.
- Tick a task `[x]` in `AI_3D_PLATFORM.prd` ONLY when its acceptance check passes, not merely when code is written.
- Before writing code for a task: (1) restate the task, (2) list files you will touch, (3) write the test first when feasible.
- Never invent numbers. Provisional targets are marked `(prov)` in the PRD; measure and record real values in `/docs/metrics.md`.
- Prefer existing libraries/models over building from scratch (PRD Section 3). Check licenses before adding any model, dataset, or dependency and record them in `/docs/licenses.md`.
- Do not train on user data unless an explicit consent flag is `true`.
- When uncertain about scope: do the smaller thing, leave `TODO(<task-id>)`, and list it in your summary.

## Fixed Stack & Engineering Rules (PRD Section 2)
- **Frontend**: Next.js, React, TypeScript (strict), Tailwind CSS, Three.js + React Three Fiber (+ drei). Tooling: ESLint + `tsc --noEmit` (strict), Vitest, Playwright.
- **Backend**: Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2 + Alembic, Celery, Redis, PostgreSQL. Tooling: `ruff` + `mypy --strict` on core packages, `pytest`.
- **API**: REST with `/v1` prefix, OpenAPI generated from FastAPI, RFC 9457 Problem Details errors (`application/problem+json`), cursor pagination, `Idempotency-Key` on creating `POST` endpoints.
- **Async & Storage**: Heavy work NEVER runs in a request thread — API validates, writes a job row to Postgres, and enqueues a Celery task. Large files upload directly browser -> object storage via presigned multipart (never proxied through the API).
- **Security & Sandboxing**:
  - Load model weights ONLY from `safetensors` with checksum verification. Never use untrusted pickle (including Celery serializers — use JSON only).
  - Parsers and Blender run sandboxed: non-root user, no outbound network access, CPU/memory/time limits.
  - Every database record has `org_id`. Every query is org-scoped. Add a cross-tenant authorization test for every new endpoint.
  - Never commit secrets to the repository or container images.

## Architectural & Repo Boundaries (PRD Section 4)
- `/packages/meshcore` is the single geometry/feature library used both offline (training) and online (serving) to prevent training/serving skew.
- `/ml` (training, eval, configs, benchmarks) is NEVER imported by `/apps/*` or `/workers/*`.
- `/workers/blender` is GPL-isolated in its own container/process; do not import `bpy` or GPL code into `/apps/*`, `/packages/*`, or other workers.
- Do not modify Section 5 contracts (`CanonicalMesh`, model inputs, landmarks, `Rig`, `Job`, provider interfaces, storage key layout) without an ADR in `/docs/adr/`.
