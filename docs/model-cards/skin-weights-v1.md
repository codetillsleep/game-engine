# Model Card: `skin-weights-v1` (`MeshGraphSkinWeightNet` + Refinement)

- **Model ID**: `skin_weights_hcore` (`MeshGraphSkinWeightNet` + `refine_skin_weights`)
- **Task**: Sparse per-vertex skin binding weights (`K <= 4` influences for export, pruned `< 0.01`, sum `= 1.0`)
- **Weights Format**: `safetensors` verified by SHA-256 via `ModelRegistry`
- **Parameters / Footprint**: `353,281` params; `141.1 MB` peak VRAM (`RTX 3050 6 GB`, CUDA); `5.40 ms/mesh` inference

## Training & Evaluation Data (Provisional Pre-Commercial Baseline)

- **Corpus**: Articulated synthetic CC0-1.0 humanoids covering **bare** and **clothed / armored** geometry slices (`48` characters: `30` train / `9` val / `9` test, `seed=42`, `45` epochs with AMP + 6 geometric augmentations).
- **Commercial Status**: Synthetic CC0-1.0 prototype (`$0`). Pending retraining on `2,000+` cleared real humanoid characters (especially loose garments/armor) before replacing `classical` in production.

## Measured Evaluation Metrics (`docs/metrics.md`)

| Metric | Heat Diffusion | Geodesic Voxel | PointMLP Baseline | `skin-weights-v1` |
| :--- | ---: | ---: | ---: | ---: |
| Weight L1 Error | `0.6994` | `0.7658` | `0.1027` | **`0.0688`** (`-90.2%` vs heat) |
| F1 @ `0.05` (`P / R`) | `0.653` | `0.625` | `0.924` | **`0.974`** (`0.957 / 0.992`) |
| 12-Pose Deform Error | `0.00180` | `0.00204` | `0.000240` | **`0.000165`** (`-90.8%` vs heat) |
| Bare / Clothed Deform | `0.00171` / `0.00185` | `0.00217` / `0.00198` | `0.000167` / `0.000276` | **`0.000122` / `0.000186`** |

## Limitations & Safety Controls

- Enforced by `WEIGHTS_NORMALIZED`, `NO_UNWEIGHTED_VERTS`, `EXPORT_INFLUENCE_CAP`, and `ISLAND_COVERAGE` checks before any rig export (`POST /v1/rigs/{id}:export` blocks unvalidated rigs with HTTP `422`).
- Mesh-graph edge message passing (`MeshEdgeConvLayer`) bridges thin clothing layers and prevents cross-limb bleed between arms and torso.
