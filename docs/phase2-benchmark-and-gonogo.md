# Phase 2 Benchmark Report, Compute & Data Plan, and Phase 3 Go/No-Go Memo (`P2-20`, `P2-21`)

**Date**: 2026-12-12  
**Hardware**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`cuda`), local Windows dev workstation  
**Dataset Scope**: Synthetic CC0-1.0 corpus (`synth-cc0-v0.1.0`, `112` assets grouped strictly by `source_asset_id` & `artist_id`: `64` train / `24` val / `24` test, `humanoid_test=6`), split manifest SHA-256 `3480a011fe0846f21ab34696c2d5c8b8440b148d3f2ead51123e067717355254`, `leakage.is_clean = true`.  
**Seeds (`n = 3`)**: `[42, 137, 2026]` across all 4 architecture families on **identical splits** (`epochs=25`, `batch_size=8`, `num_points=2048` sampled in `meshcore`, `model_points=512`, `lr=0.002`).

---

## 1. Go / No-Go Decision for Phase 3

| Scope | Decision | Rationale |
| :--- | :--- | :--- |
| **Phase 3 M1–M2** (`P3-01`–`P3-06`: `rigcore` H-Core/H-Full spec, canonical GT mapper, classical landmark-template + Blender heat-diffusion fallback, Validators v1, GLB/FBX export) | **GO** | Geometry/topology validators, repair pipeline, `meshcore` deterministic feature builders, and `LandmarkDetectorV0` / `MeshClassifierModel` inference contracts are verified end-to-end (`91/91` tests pass, `119.6–1367.1 MB` peak VRAM fits easily inside 6 GB RTX 3050). M1–M2 ship the deterministic classical fallback path first per PRD Section 8. |
| **Phase 3 M3–M5** (`P3-07`–`P3-17`: learned joint & skin-weight promotion over classical baseline) | **CONDITIONAL / DATA-GATED HOLD** | Learned promotion requires commercially licensed rigged humanoids (`>= 1,500–2,500` clean multi-asset/artist characters across clothing, stylized proportions, and poses). All external rigging/body datasets listed in `docs/licenses.md` (`Mixamo`, `Objaverse` per-item audit, `AMASS`, `SMPL*`) remain `Pending review`. Learned models can be prototyped on synthetic rigged proxies locally (`\$0`), but promotion gates (Section 4) cannot be finalized on real anatomy until commercial training data passes legal clearance. |

---

## 2. Four-Architecture Benchmark Results (`mean ± std` & 95% Student-t CIs, `df = 2`)

Exact measurements from `ml.benchmarks.run_benchmark` (`--device cuda --seeds 42 137 2026`):

| Architecture | Params | Cls Acc (95% CI) | Macro-F1 | ECE (mean ± std) | OOD AUROC (FPR@95) | Pose / Up / Facing Acc | Landmark Mean Norm Err (Med / p95) | Peak VRAM (MB) | Train (s/seed) | Infer (ms/mesh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pointnet2` | 324,454 | `0.875 ± 0.000` (±0.000) | `0.833 ± 0.000` | `0.0733 ± 0.0124` | `1.000 ± 0.000` (`0.000`) | `0.278` / `0.500` / `0.222` | **`0.0983 ± 0.0072`** (`0.0676` / `0.3051`) | **119.6** | 12.79 | 3.51 |
| `dgcnn` | 300,358 | `0.917 ± 0.072` (±0.179) | `0.889 ± 0.096` | `0.0605 ± 0.0596` | `1.000 ± 0.000` (`0.000`) | `0.000` / `0.667` / `0.167` | `0.1318 ± 0.0028` (`0.0912` / `0.3201`) | 944.8 | **5.61** | **3.38** |
| `point_transformer` | 401,734 | `0.944 ± 0.064` (±0.158) | `0.930 ± 0.087` | `0.0657 ± 0.0209` | `1.000 ± 0.000` (`0.000`) | `0.222` / `0.667` / `0.389` | `0.2017 ± 0.0069` (`0.1986` / `0.3784`) | 950.9 | 7.71 | 4.16 |
| `sparse_conv` | 2,598,118 | **`0.986 ± 0.024`** (±0.060) | **`0.986 ± 0.025`** | **`0.0183 ± 0.0199`** | `0.904 ± 0.027` (`0.153`) | **`0.333` / `0.667` / `0.667`** | `0.1172 ± 0.0213` (`0.0828` / `0.3222`) | 1367.1 | 7.20 | 4.42 |

### Key Architecture Tradeoffs Observed
- **Classification, Calibration & Global Orientation (`sparse_conv`)**: Quantizing `meshcore` canonical coordinates into an active `24³` sparse-occupied voxel lattice achieved the highest classification accuracy (`98.6%`), lowest ECE (`0.0183`), and best facing accuracy (`66.7%`), at `1.37 GB` VRAM (`22.3%` of the RTX 3050 6 GB budget).
- **Local Landmark Localization & OOD Sharpness (`pointnet2`)**: Hierarchical farthest-point Set Abstraction + Feature Propagation achieved the lowest 22-point bbox-normalized landmark error (`0.0983` mean, `0.0676` median) at only `119.6 MB` VRAM, plus `1.000` OOD AUROC.
- **Implication for Phase 3**: No single pure backbone dominated all tasks. A hybrid routing strategy (`sparse_conv` or voxel+point fusion for coarse class/axis/eligibility, `pointnet2` / local-kNN attention decoder for dense surface-anchored joints & weights) gives the best accuracy-vs-VRAM balance on consumer GPUs.

---

## 3. Slice Analysis (`test=24`, `humanoid_test=6`)

1. **By Asset Class (`by_class`)**:
   - All 4 families scored `1.000 ± 0.000` on `creature`, `environment`, `prop`, `quadruped`, `unknown`, and `vehicle`.
   - The primary inter-class confusion was **`humanoid` vs. `stylized_humanoid`**: `stylized_humanoid` accuracy was `0.333 ± 0.577` (`pointnet2` and `dgcnn`), `0.667 ± 0.577` (`point_transformer`), and `0.889 ± 0.192` (`sparse_conv`), while `pointnet2` had `humanoid=0.667 ± 0.577` and `point_transformer` had `humanoid=0.889 ± 0.192`.
2. **By Landmark Anatomical Region (`by_landmark_region`, bbox-normalized L2 error)**:
   - Every architecture showed **1.5×–2.9× higher error on `upper_limbs`** (shoulder, elbow, wrist, hand_tip) than on `lower_limbs` and `core_torso`:
     - `pointnet2`: `lower_limbs = 0.0591`, `core_torso = 0.0750`, **`upper_limbs = 0.1550`**
     - `sparse_conv`: `lower_limbs = 0.0773`, `core_torso = 0.1098`, **`upper_limbs = 0.1626`**
     - `dgcnn`: `lower_limbs = 0.0731`, `core_torso = 0.0996`, **`upper_limbs = 0.2148`**
     - `point_transformer`: `lower_limbs = 0.1912`, `core_torso = 0.1588`, **`upper_limbs = 0.2443`**
3. **By Orientation (`by_orientation`: `canonical_plus_y` vs `non_canonical_up`)**:
   - On `canonical_plus_y` (`count=4`), models achieved `0.750` (`pointnet2`) to `1.000` (`dgcnn`, `point_transformer`, `sparse_conv`) up-axis accuracy.
   - On `non_canonical_up` (`count=2`), **all 4 models scored `0.000`** up-axis accuracy due to class imbalance (too few non-`+Y` training examples) and degraded `sparse_conv` landmark error (`0.0864` canonical vs `0.1786` non-canonical). Rotations MUST be normalized or heavily balanced via 6-axis augmentation prior to joint prediction.
4. **By Pose (`by_pose`)**:
   - `T_pose`, `A_pose`, and `other` had sparse held-out coverage (`humanoid_test=6`: `A_pose=4`, `other=2`), resulting in high pose-accuracy variance (`0.000–0.500`). Data volume—not backbone capacity—is the limiting factor on pose disambiguation.

---

## 4. Phase 3 Promotion Gates & Eligibility Thresholds (Derived from P2 Measurements)

Per PRD Section 7 & 8, Phase 3 targets are now anchored by measured baselines rather than guesses:

| Gate | Target Threshold | Basis in Phase 2 Measurements |
| :--- | :--- | :--- |
| **Eligibility Classifier Confidence** | Route to human review / OOD fallback when `is_ood == true` OR calibrated `max_prob < 0.75` (`sparse_conv` test ECE `0.0183`) | `sparse_conv` ECE `0.0183` supports reliable confidence thresholding; OOD detector catches geometric outliers (`AUROC 0.904–1.000`). |
| **Landmark Pre-Fit Error Gate** | Full-body mean normalized error `<= 0.04` and **`upper_limbs <= 0.06`** before promoting learned M3 joint predictors over classical template fit | Currently `0.0983` overall / `0.1550` upper limbs on 64 tiny synthetic training shapes; Phase 3 real rigged corpus must beat classical template + cut upper-limb error by >2.5×. |
| **Non-Canonical Axis Robustness** | `>= 98%` up-axis & facing accuracy on held-out rotated humanoids BEFORE downstream landmark/joint inference | Eliminates the `0.000` non-canonical up-axis failure mode observed in Slice 3. |
| **Held-Out Auto-Rig Validator + Deformation Pass Rate** | Retain **`>= 70%`** target on held-out commercial humanoids (PRD Section 8) as the M2→M8 promotion gate; fallback path (landmark-template + Blender heat-diffusion) must still pass 100% of structural validators (`P3-18`) | Cannot lower or raise empirical real-asset target until commercially licensed GT rigs exist. |

---

## 5. Compute & Data-Volume Plan for Phase 3

### A. Data Volume Plan (Minimum Leakage-Free Counts)
Using our `/annotate` studio (`P2-11`) + license-gated CLI (`P2-10`–`P2-13`):
1. **Stage A — Phase 3 M1–M2 (Classical Baseline & Validators, Zero Learned Weights Required)**:
   - `50` frozen golden/evaluation humanoid characters across T-pose (`40%`), A-pose (`40%`), and non-T/A (`20%`), covering tight bodies, armored/bulky outfits, and layered props (`CC0-1.0` / cleared `CC-BY-4.0` / commissioned).
2. **Stage B — Phase 3 M3–M5 (Learned Joint, Roll & Skinning Models)**:
   - **`2,000+` unique `source_asset_id` characters** across **`>= 150` unique `artist_id` creators** (ensuring `<= 2%` asset skew per artist on split boundaries):
     - Clean humanoid body types + stylized proportions: `600` assets
     - Clothed / armored / skirted / bulky accessories (to solve upper-limb & interior-joint occlusion): `900` assets
     - Posed / non-canonical orientations + rest-pose variation: `500` assets
   - Ground-truth format: canonicalized onto `H-Core` (`~24` bones) / `H-Full` (`~65` bones) templates with `K <= 8` sparse skin weights and verified Blender/Unity/Unreal rest rolls.

### B. Compute Budget Plan (Local RTX 3050 6 GB First -> Burst Cloud Only for Final Training)
- **Measured RTX 3050 6 GB Footprint**:
  - At `model_points=512`, all 4 architectures consumed `119.6 MB` (`pointnet2`) to `1,367.1 MB` (`sparse_conv`) VRAM (`1.9%–22.3%` of 6 GB), finishing 25 epochs × 3 sub-models in **`5.6–12.8 s/seed`**.
  - Extrapolating with AMP (`fp16`) and gradient accumulation (`batch_size=8`, `N=2048–4096` points):
    - **Local \$0 R&D / Prototyping (M1–M4 + Small Skin-Weight Ablations)**: 100% doable locally on the RTX 3050 6 GB (`<= 3.5–4.5 GB` VRAM with `fp16` AMP and `voxel_res=64`). Estimated 80 epochs on `2,000` characters ≈ `6–10 hours` overnight per experiment (`\$0` cloud spend).
    - **Scale-Up / Final Multi-Seed Release Runs (M5 P3-17 DDP)**: Rent 1× `L40S 48 GB` or 2× `RTX 4090 / A100` spot instance for final 3-seed skin-weight + deformation-aware pose loss runs (`~15–25 GPU-hours/milestone`), keeping total cloud training spend bounded while development stays `\$0` locally.

---

## 6. Revised Phase 3 Estimate (Post-Phase-2 Calibration)

Assuming local RTX 3050 dev velocity + phased commercial dataset clearance:

| Milestone | Scope | Original PRD Est. | Revised Estimate | Confidence |
| :--- | :--- | :--- | :--- | :--- |
| **P3-M1** (`P3-01`–`P3-02`) | `rigcore` H-Core/H-Full templates, Unity/Rigify maps, GT canonicalizer | 2–3 wks | **2 wks** | High |
| **P3-M2** (`P3-03`–`P3-06`) | Classical fallback end-to-end (template fit + Blender heat diffusion + export) | 4–6 wks | **3–4 wks** | High |
| **P3-M3 + M4** (`P3-07`–`P3-11`) | Learned H-Core joint prediction, hierarchy & roll + cross-engine import tests | 6–10 wks | **5–8 wks** (after Stage B data clears) | Medium |
| **P3-M5** (`P3-12`–`P3-17`) | GNN/Transformer skin weights + deformation-aware loss + refinement | 8–12 wks | **8–12 wks** | Low–Medium |
| **P3-M6 + M7 + M8** (`P3-18`–`P3-30`) | Validators, 12-pose deform tests, R3F Rig Editor UI, shadow mode & beta | 8–12 wks | **7–10 wks** (M6/M7 parallelize with M3–M5) | Medium |
| **Total Phase 3** | End-to-end Phase 3 completion | `24–40 wks` | **`25–36 wks` (2–3 wks faster on M1–M2; data clearance is critical path for M3–M5)** | Medium |
