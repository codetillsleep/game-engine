# Rig-Readiness Score Rubric (`v1.0.0`)

Per `AI_3D_PLATFORM.prd` **P2-06**, every ingested or repaired `CanonicalMesh` receives a deterministic **0–100 rig-readiness score**, structured `error` / `warn` / `info` issue records, and an overall readiness grade.

## Scoring Formula

- Starting score: **`100`**
- Subtract each triggered deduction (clamped to **`[0, 100]`**):
  $$\text{score} = \max\left(0,\ \min\left(100,\ 100 - \sum d_i\right)\right)$$

## Deductions & Auto-Repair Mapping

| Code | Severity | Deduction | Trigger Condition | Auto-Repair Op |
| :--- | :--- | :--- | :--- | :--- |
| `NON_MANIFOLD_EDGES` | `error` | `-25` | `non_manifold_edge_count > 0` | `split_non_manifold` |
| `NON_MANIFOLD_VERTICES` | `error` | `-20` | `non_manifold_vertex_count > 0` | `split_non_manifold` |
| `INCONSISTENT_WINDING` | `error` | `-20` | `inconsistent_winding_edge_count > 0` | `fix_winding` |
| `INVERTED_WINDING` | `error` | `-15` | `has_inverted_winding == True` | `fix_winding` |
| `DEGENERATE_FACES` | `error` | `-15` | `degenerate_face_count > 0` | `drop_degenerate` |
| `OPEN_BOUNDARIES` | `warn` | `-10` | `boundary_edge_count > 0` | `fill_small_holes` |
| `DUPLICATE_VERTICES` | `warn` | `-10` | `duplicate_vertex_count > 0` | `merge_duplicates` |
| `LOOSE_PARTS` | `warn` | `-10` | `connected_components > 1` | `drop_loose_parts` |
| `NON_UNIT_NORMALS` | `warn` | `-5` | `non_unit_vertex_normals > 0` or `non_unit_face_normals > 0` | `fix_winding` |
| `LOW_SYMMETRY` | `warn` | `-5` | `symmetry_score < 0.70` | `—` |
| `EXTREME_SCALE` | `warn` | `-5` | `bbox_diagonal < 0.05` or `bbox_diagonal > 20.0` (meters) | `—` |
| `UNREFERENCED_VERTICES` | `info` | `0` | `unreferenced_vertex_count > 0` | `merge_duplicates` |
| `HIGH_POLY_BUDGET` | `info` | `0` | `face_count > 200_000` | `—` (use budget decimation `P2-09`) |
| `EXISTING_SKELETON` | `info` | `0` | `mesh.skeleton is not None` | `—` |

## Grade Thresholds

| Grade | Rule | Meaning |
| :--- | :--- | :--- |
| `ready` | `score >= 85` and zero `error` issues (or `score >= 85` with only minor warnings) | Safe to enter landmark/rigging pipeline directly. |
| `needs_repair` | `50 <= score < 85` (and not blocked) | Auto-repair or manual cleanup recommended before rigging. |
| `blocked` | `score < 50`, or (`any error issue present` and `score < 70`) | Critical topology defects will break skinning/deformation; repair required. |
