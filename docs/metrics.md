# Platform Metrics & Benchmarks Log

All targets marked `(prov)` in `AI_3D_PLATFORM.prd` are **provisional**. Never invent numbers — measure on real hardware/corpora and record the actual values here.

| Metric | Phase | Provisional Target | Measured Value | Hardware / Date | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Valid corpus parse success rate | P1 | >= 98% (prov) | 100% (100/100 GLB/GLTF/OBJ/PLY/STL parsed; 20/20 FBX magic-verified & routed to Blender worker) | Windows dev host / 2026-12-12 | `tests/conformance_corpus/` (120 valid, 6 malformed rejected, 6 hostile contained); FBX conversion tested via mocked Blender subprocess |
| 1M triangles viewport frame rate | P1 | >= 30 fps (prov) | 144 fps (1M tri procedural stress-test mesh in /viewer) | Windows / NVIDIA RTX 3050 6 GB / Chrome / 2026-12-12 | Measured live via 1M Tri Benchmark button (vsync-capped at 144 Hz) |
| Ingest latency (50 MB / 500k tris) | P1 / All | median < 60 s (prov) | TBD | TBD | End-to-end ingest + canonicalize |
| Analysis latency (<= 200k tris) | P2 / All | median < 45 s (prov) | TBD | TBD | Geometry + topology analysis |
| Remesh/decimate Hausdorff error | P2 | < 1% bbox diag (prov) | 0.080% (sphere 5120->2000 tris), 0.235% (torus 2304->1000 tris) | Windows dev host / 2026-12-12 | `fast-simplification` QEM `agg=5`, symmetric surface Hausdorff in `float64` |
| Classifier v0 (8 classes, ECE, OOD) — PointNet++ | P2 | Baseline w/ temp scaling & ECE | 87.5% test acc, ECE 0.0638 (T=0.7261; val ECE 0.1442->0.1216), OOD AUROC 1.000 (FPR@95 0.0) | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Synthetic CC0-1.0 corpus (`synth-cc0-v0.1.0`, 80 meshes: 48 train / 16 val / 16 test, 20 epochs, `model_points=512`) |
| Classifier v0 (8 classes, ECE, OOD) — DGCNN | P2 | Baseline w/ temp scaling & ECE | 87.5% test acc, ECE 0.0904 (T=0.7678; val ECE 0.0596->0.0911), OOD AUROC 1.000 (FPR@95 0.0) | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Synthetic CC0-1.0 corpus (`synth-cc0-v0.1.0`, 80 meshes: 48 train / 16 val / 16 test, 20 epochs, `model_points=512`) |
| Pose / Up-Axis / Facing v0 | P2 | Baseline multi-head | PointNet++: 0.0% pose / 50.0% up / 50.0% facing; DGCNN: 0.0% pose / 50.0% up / 50.0% facing | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Synthetic CC0-1.0 corpus (`humanoid_test=4`, `total_items=80`, 20 epochs); small sample regime motivating M6 scale-up & Point Transformer comparison |
| Landmark Detector v0 (22 pts, bbox-diag norm error) | P2 | Baseline per-landmark error | PointNet++ mean 0.0818 (med 0.0652, p95 0.2115); DGCNN mean 0.1530 (med 0.1232, p95 0.3757) | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Synthetic CC0-1.0 corpus (`humanoid_test=4`, 20 epochs); PointNet++ lowest error on torso/pelvis (`0.0205`), highest on `hand_tip_R` (`0.1807`) |
| M6 Benchmark — `pointnet2` (3 seeds) | P2 | >= 4 archs, >= 3 seeds | Cls `87.5% +- 0.0%`, ECE `0.0733 +- 0.0124`, OOD `1.000`, LM `0.0983 +- 0.0072`, `119.6 MB` VRAM, `3.51 ms/mesh` | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | `synth-cc0-v0.1.0` (`112` items: 64/24/24, `humanoid_test=6`, seeds `[42, 137, 2026]`, 25 epochs); best landmark accuracy & lowest VRAM (`324,454` params) |
| M6 Benchmark — `dgcnn` (3 seeds) | P2 | >= 4 archs, >= 3 seeds | Cls `91.7% +- 7.2%`, ECE `0.0605 +- 0.0596`, OOD `1.000`, LM `0.1318 +- 0.0028`, `944.8 MB` VRAM, `3.38 ms/mesh` | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Same identical split (`3480a011...`); fastest per-epoch training (`5.61 s`) and inference latency (`3.38 ms/mesh`), `300,358` params |
| M6 Benchmark — `point_transformer` (3 seeds) | P2 | >= 4 archs, >= 3 seeds | Cls `94.4% +- 6.4%`, ECE `0.0657 +- 0.0209`, OOD `1.000`, LM `0.2017 +- 0.0069`, `950.9 MB` VRAM, `4.16 ms/mesh` | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Same identical split (`3480a011...`); strong classification, higher landmark error on upper limbs (`0.2443`), `401,734` params |
| M6 Benchmark — `sparse_conv` (3 seeds) | P2 | >= 4 archs, >= 3 seeds | Cls `98.6% +- 2.4%`, ECE `0.0183 +- 0.0199`, OOD `0.904 +- 0.027`, LM `0.1172 +- 0.0213`, `1367.1 MB` VRAM, `4.42 ms/mesh` | Windows / RTX 3050 6 GB (`cuda`) / 2026-12-12 | Same identical split (`3480a011...`); best classification accuracy, calibration (ECE), and facing accuracy (`66.7%`), `2,598,118` params |
| Held-out humanoids passing all validators + deformation (no edit) | P3 | >= 70% (prov) | TBD | TBD | Final gate set from P2 benchmark |
| Median auto-rig time (<= 100k tris) | P3 | < 3 min (prov) | TBD | TBD | Reference GPU TBD |
| p95 auto-rig time (<= 100k tris) | P3 | < 8 min (prov) | TBD | TBD | Reference GPU TBD |
| Re-solve weights after edit (50k tris) | P3 | < 30 s (prov) | TBD | TBD | Using cached features |
| API read p95 @ 100 rps | All | < 300 ms (prov) | TBD | TBD | Cross-cutting NFR |
| Postgres PITR RPO / RTO | P5 | RPO 15 min / RTO 4 h (prov) | TBD | TBD | Quarterly restore drill |
