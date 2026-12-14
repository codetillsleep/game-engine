# License & Legal Review Ledger

Per `AI_3D_PLATFORM.prd` Section 0 and Section 14, every dependency, dataset, and pretrained model must have its license verified and recorded here before adoption.

## Core Platform Stack

| Component / Model / Dataset | Type | License | Commercial Use Approved? | Isolation / Conditions | Reviewed By / Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Next.js / React | Framework | MIT | Yes | Standard MIT attribution | Init (2026-12-12) |
| Three.js / R3F / drei | 3D Web | MIT | Yes | Standard MIT attribution | Init (2026-12-12) |
| FastAPI / Pydantic / SQLAlchemy | Backend | MIT | Yes | Standard MIT attribution | Init (2026-12-12) |
| Celery | Queue | BSD-3-Clause | Yes | JSON serializer only (no pickle) | Init (2026-12-12) |
| PostgreSQL / Redis | Infra | PostgreSQL / RSALv2-SSPLv1 (check managed service) | Yes (self-hosted dev) | Review managed prod license before P5 | Init (2026-12-12) |
| Blender LTS (`bpy`) | 3D Processing | GPLv3 | Conditional (process isolation) | Must run ONLY in isolated `/workers/blender` container/process; never linked/imported by `/apps` or `/packages`; legal review open (Section 13) | Init (2026-12-12) |
| OpenTelemetry Python SDK & Instrumentation | Observability | Apache-2.0 | Yes | Standard Apache-2.0 attribution | P1-03 (2026-12-12) |
| Sentry Python SDK | Error Tracking | MIT | Yes | Standard MIT attribution | P1-03 (2026-12-12) |
| argon2-cffi | Password Hashing (Argon2id) | MIT | Yes | Standard MIT attribution | P1-04 (2026-12-12) |
| PyJWT | JWT Signing & Verification | MIT | Yes | Standard MIT attribution | P1-05 (2026-12-12) |
| email-validator | Email Syntax Validation | Unlicense | Yes | Public domain / Unlicense | P1-04 (2026-12-12) |
| httpx | HTTP Client (OAuth & Tests) | BSD-3-Clause | Yes | Standard BSD-3-Clause attribution | P1-04 (2026-12-12) |
| boto3 / botocore | S3-compatible Storage Client | Apache-2.0 | Yes | Standard Apache-2.0 attribution | P1-08 (2026-12-12) |
| ClamAV (`clamd`) | Malware Scanning Daemon | GPLv2 | Conditional (network daemon) | Isolated container/service over TCP (`INSTREAM`); never linked/imported into app code | P1-11 (2026-12-12) |
| trimesh | 3D Geometry & Mesh Parsing | MIT | Yes | Standard MIT attribution | P1-14 (2026-12-12) |
| pygltflib | glTF 2.0 / GLB Read-Write | MIT | Yes | Standard MIT attribution | P1-14 (2026-12-12) |
| Pillow | Image / WebP Thumbnail Encoding | MIT-CMU | Yes | Standard MIT-CMU attribution | P1-17 (2026-12-12) |
| MinIO (`pgsty/minio`, `pgsty/mc`) | Local S3 Dev Container | AGPLv3 | Yes (local dev only) | Local Docker Compose S3-compatible dev emulator only; never linked into app code; production uses managed S3/R2 | P1-01 (2026-12-12) |
| fast-simplification | Quadric Error Mesh Decimation | MIT | Yes | Standard MIT attribution; wrapped in `meshcore.repair.decimate` | P2-09 (2026-12-12) |
| PyYAML | YAML Metadata Serialization | MIT | Yes | Standard MIT attribution; safe_load only | P2-15 (2026-12-12) |
| PyTorch | Deep Learning Framework | BSD-3-Clause | Yes | Standard BSD-3-Clause attribution; GPU worker and offline /ml only | P2-16 (2026-12-12) |
| safetensors | Safe Tensor Weight Serialization | Apache-2.0 | Yes | Standard Apache-2.0 attribution; mandatory weight format with SHA-256 verification | P2-16 (2026-12-12) |
| DVC | Offline Dataset Versioning CLI | Apache-2.0 | Yes | Offline ML CLI tooling only; never imported by `/apps` or `/workers` | P2-13 (2026-12-12) |
| Synthetic Golden Mesh Set (`tests/golden_meshes`) | Procedural Golden Test Fixtures | CC0-1.0 | Yes | Generated deterministically in-repo via `ml.dataset.golden` | P2-12 (2026-12-12) |
| Synthetic Golden Characters Set (`tests/golden_characters`) | Procedural Golden Character Fixtures | CC0-1.0 | Yes | Generated deterministically in-repo via `ml.eval.golden_rig_regression` | P3-20 (2026-12-14) |
| Synthetic Conformance Corpus (`tests/conformance_corpus`) | Procedural Conformance Fixtures | CC0-1.0 | Yes | Generated deterministically in-repo via `tests/conformance_corpus/generate_corpus.py` | P1-18 (2026-12-12) |
| Quaternius Character Packs | Rigged Humanoid Corpus | CC0-1.0 | Yes | Public domain CC0-1.0 game-ready rigged characters (credit optional) | P3-30 (2026-12-14) |
| KayKit Character Packs | Rigged Humanoid Corpus | CC0-1.0 | Yes | Public domain CC0-1.0 stylized rigged humanoids (credit optional) | P3-30 (2026-12-14) |
| MakeHuman / MPFB2 Generated Characters | Rigged Humanoid Corpus | CC0-1.0 | Yes | CC0-1.0 exported character assets only; keep GPL addon scripts excluded from runtime repo | P3-30 (2026-12-14) |
| Blender Studio Open Characters | Rigged Humanoid Corpus | CC-BY-4.0 | Yes | Standard CC-BY-4.0 attribution (`artist_id` tracked in `manifest.jsonl`) | P3-30 (2026-12-14) |

## Requires Legal Review Before Adoption (PRD Section 14)

Do NOT ingest, train on, or bundle any item below until counsel review is recorded and `Commercial Use Approved?` is explicitly `Yes`.

| Component / Model / Dataset | Type | License Status | Commercial Use Approved? | Isolation / Conditions | Reviewed By / Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Mixamo | Dataset / Rigging | Proprietary ToS | Pending review | Do not scrape or train without counsel clearance | TBD |
| ShapeNet | Dataset | Research / Non-commercial restrictions | Pending review | Non-commercial terms likely block commercial training | TBD |
| AMASS | Mocap Dataset | Research / Non-commercial (most subsets) | Pending review | Check per-subset commercial terms | TBD |
| SMPL / SMPL-X / SMPL-H | Body Models | Proprietary / Non-commercial license | Pending review | Requires commercial license agreement | TBD |
| Objaverse / Objaverse-XL | Dataset | Per-item (CC-BY, CC0, etc.) | Pending review | Must filter strictly by per-item license tag | TBD |
| RigNet-derived data | Dataset | Mixed / copyrighted game assets | Pending review | High copyright risk; requires strict audit | TBD |
| Hunyuan3D 2.x | Gen Model | Community license (check MAU/revenue caps) | Pending review | Check commercial threshold & attribution | TBD |
| Stable Fast 3D / TripoSR / TRELLIS | Gen Models | Stability AI Community / MIT / etc. | Pending review | Verify per-model commercial terms | TBD |
| Autodesk FBX SDK | SDK | Proprietary Autodesk EULA | Pending review | Use Blender-based FBX path until cleared | TBD |
