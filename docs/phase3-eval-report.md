# Phase 3 Final Evaluation Report & Closed-Beta Gate (`P3-30`)

**Date**: 2026-12-14  
**Environment**: Windows dev workstation (`NVIDIA GeForce RTX 3050 6 GB`)  
**Command**: `.\.venv\Scripts\python.exe -m ml.eval.phase3_final_eval`  
**Related Docs**: [metrics.md](./metrics.md), [rig-shadow-rollback.md](./runbooks/rig-shadow-rollback.md), [phase2-benchmark-and-gonogo.md](./phase2-benchmark-and-gonogo.md)

---

## 1. End-to-End Pipeline Measurements (`ml.eval.phase3_final_eval`)

Evaluated across the 6 frozen CC0-1.0 golden humanoid characters plus an articulated `98,304`-triangle (`49,168`-vertex) humanoid stress mesh:

| Metric | Phase 3 Done-When Target | Measured Value | Status |
| :--- | :--- | :--- | :--- |
| Held-out humanoids passing 9 validators + 16 deformation poses (no edit) | `>= 70%` (prov) | **`100%` (`7/7`)** on CC0 golden + 98k-tri proxy *(real commercial corpus pending)* | **Synthetic Pass / Real Data Pending** |
| Median auto-rig latency (`<= 100k tris`) | `< 3 min` (prov) | **`0.372 s`** (`371.72 ms`) | **Pass** |
| p95 auto-rig latency (`<= 100k tris`) | `< 8 min` (prov) | **`3.395 s`** (`max = 4.663 s` at `98,304` tris) | **Pass** |
| Exported rig engine compatibility (Blender / Unity / Unreal) | `100%` hierarchy & weights `<= 1e-3` | **`18/18` (`100%`)** | **Pass** |
| Adversarial decline / flag rate (`P3-28` Eligibility Gate) | `100%` never silently rigged badly | **`5/5` (`100%`)** declined with RFC 9457 reasons | **Pass** |
| Cached re-weighting latency after edit (`> 50k tris`) | `< 30 s` (prov) | **`0.702 s`** (`81,920` tris / `40,962` verts) | **Pass** |

### Per-Character Latency & Quality Breakdown

| ID | Triangles | Validators (9) | Deformation (16 poses) | Mean Deform Error | Latency (ms) |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `hero_tpose_standard` | 752 | Pass | Pass | 0.1364 | 371.72 |
| `runner_apose_athletic` | 752 | Pass | Pass | 0.1180 | 435.57 |
| `knight_armored_pauldrons` | 896 | Pass | Pass | 0.1570 | 386.65 |
| `heavy_broad_shoulders` | 752 | Pass | Pass | 0.1365 | 330.75 |
| `compact_relaxed_arms` | 752 | Pass | Pass | 0.1211 | 312.83 |
| `asymmetric_prop_accessory` | 800 | Pass | Pass | 0.1124 | 369.36 |
| `heavy_humanoid_under_100k` | 98,304 | Pass | Pass | 0.1351 | 4662.65 |

---

## 2. Adversarial Eligibility Gate Verification (`5/5` Declined)

Verified via `evaluate_rig_eligibility` and `POST /v1/assets/{id}/rigs`:
- `non_humanoid_prop` -> `NON_HUMANOID_CLASS` (`422`)
- `ood_outlier` -> `OOD_ASSET` (`422`)
- `low_class_conf` (`0.45 < 0.75`) -> `LOW_CLASS_CONFIDENCE` (`422`)
- `fatal_geometry` (`TOO_FEW_TRIANGLES`, score `12`) -> `UNREPAIRABLE_GEOMETRY` (`422`)
- `non_canonical_pose` (`pose="other"`, conf `0.88`) -> `NON_CANONICAL_POSE` (`422`)

---

## 3. PRD Phase 3 "Done When" Honest Status Audit

| Requirement | Status | Notes |
| :--- | :--- | :--- |
| Learned models beat classical baseline on synthetic benchmarks | **Done** | Verified across joint (`-73.8%` CD-J2J), roll (`-45.3%` err), & skin weights (`-90.2%` L1); `shadow` mode keeps `classical` live until commercial promotion gate passes. |
| 100% of delivered rigs pass validators (blocked or flagged) | **Done** | Enforced in `export_rig_asset`, `POST /v1/rigs/{id}:export` (`422`), and `run_rigging_pipeline` automatic fallback. |
| Median `< 3 min`, p95 `< 8 min` (`<= 100k tris`) | **Done** | Measured `0.372 s` median, `3.395 s` p95 (`4.663 s` at `98,304` tris). |
| Engine import compatibility (Blender / Unity / Unreal) | **Done** | `18/18` (`100%`) verified via `verify_glb_engine_import`. |
| Adversarial inputs declined cleanly | **Done** | `5/5` (`100%`) blocked with structured RFC 9457 reasons. |
| Zero training without explicit opt-in consent | **Done** | `consents` default OFF; `rig_correction_queue` captures only active consent and revokes immediately upon opt-out. |
| Held-out real commercial corpus + closed-beta technical artist sign-off (`P3-30`) | **Pending** | Pipeline & evaluation tooling complete; awaiting `$0` commercially-safe real rigged humanoid training (`Quaternius`/`KayKit`/`MPFB2`/`Blender Studio`) and artist closed-beta review. |
