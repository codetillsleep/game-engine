# Platform Metrics & Benchmarks Log

All targets marked `(prov)` in `AI_3D_PLATFORM.prd` are **provisional**. Never invent numbers — measure on real hardware/corpora and record the actual values here.

| Metric | Phase | Provisional Target | Measured Value | Hardware / Date | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Valid corpus parse success rate | P1 | >= 98% (prov) | 100% (100/100 GLB/GLTF/OBJ/PLY/STL parsed; 20/20 FBX magic-verified & routed to Blender worker) | Windows dev host / 2026-12-12 | `tests/conformance_corpus/` (120 valid, 6 malformed rejected, 6 hostile contained); FBX conversion tested via mocked Blender subprocess |
| 1M triangles viewport frame rate | P1 | >= 30 fps (prov) | 144 fps (1M tri procedural stress-test mesh in /viewer) | Windows / NVIDIA RTX 3050 6 GB / Chrome / 2026-12-12 | Measured live via 1M Tri Benchmark button (vsync-capped at 144 Hz) |
| Ingest latency (50 MB / 500k tris) | P1 / All | median < 60 s (prov) | TBD | TBD | End-to-end ingest + canonicalize |
| Analysis latency (<= 200k tris) | P2 / All | median < 45 s (prov) | TBD | TBD | Geometry + topology analysis |
| Remesh/decimate Hausdorff error | P2 | < 1% bbox diag (prov) | 0.080% (sphere 5120->2000 tris), 0.235% (torus 2304->1000 tris) | Windows dev host / 2026-12-12 | `fast-simplification` QEM `agg=5`, symmetric surface Hausdorff in `float64` |
| Held-out humanoids passing all validators + deformation (no edit) | P3 | >= 70% (prov) | TBD | TBD | Final gate set from P2 benchmark |
| Median auto-rig time (<= 100k tris) | P3 | < 3 min (prov) | TBD | TBD | Reference GPU TBD |
| p95 auto-rig time (<= 100k tris) | P3 | < 8 min (prov) | TBD | TBD | Reference GPU TBD |
| Re-solve weights after edit (50k tris) | P3 | < 30 s (prov) | TBD | TBD | Using cached features |
| API read p95 @ 100 rps | All | < 300 ms (prov) | TBD | TBD | Cross-cutting NFR |
| Postgres PITR RPO / RTO | P5 | RPO 15 min / RTO 4 h (prov) | TBD | TBD | Quarterly restore drill |
