# Model Card: `roll-residual-v1` (`RollResidualNet`)

- **Model ID**: `roll_residual_hcore` (`RollResidualNet` over `compute_rule_based_roll_deg`)
- **Task**: Per-bone Euler roll residual correction (`sin/cos` bounded residual) conditioned on local surface twist + anatomical bone graph
- **Weights Format**: `safetensors` verified by SHA-256 via `ModelRegistry`
- **Parameters / Footprint**: `163,970` params; `22.6 MB` peak VRAM (`RTX 3050 6 GB`, CUDA); `0.069 ms/mesh` inference

## Training & Evaluation Data (Provisional Pre-Commercial Baseline)

- **Corpus**: Twisted articulated synthetic CC0-1.0 humanoids (`160` samples: `94` train / `33` val / `33` test, `seed=42`, H-Core 24 bones).
- **Commercial Status**: Synthetic CC0-1.0 prototype (`$0`). Pending retraining on cleared commercial rigged characters before production promotion.

## Measured Evaluation Metrics (`docs/metrics.md`)

| Metric | Rule-Based Pole Baseline | `roll-residual-v1` | Delta |
| :--- | ---: | ---: | ---: |
| Mean Abs Roll Error | `8.83°` | **`4.83°`** | `-45.3%` |
| Median / p95 Roll Error | `6.47°` / `23.86°` | **`3.39°` / `15.30°`** | Improved |
| Within `<= 5°` / `<= 10°` | `39.4%` / `64.5%` | **`65.5%` / `87.6%`** | `+26.1 pts` / `+23.1 pts` |
| Hand L / Hand R Error | `21.2°` / `20.3°` | **`8.1°` / `6.6°`** | `> 2.5×` reduction |

## Engine Compatibility & Safety Controls

- Verified rest-pose orientation matrices across **Blender (Rigify), Unity (LH), and Unreal (LH cm)** via `verify_glb_engine_import` (`3/3` engines passed, axis error `< 0.5°`, zero flipped bones).
- Wrapped deterministically into `[-180°, +180°]` and checked for bilateral symmetry (`LR_SYMMETRY`).
