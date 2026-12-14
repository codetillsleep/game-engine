# Model Card: `joint-predictor-v1` (`TransformerJointDecoderNet`)

- **Model ID**: `joint_predictor_hcore` (`transformer_decoder` on `pointnet2` backbone)
- **Task**: H-Core (`24`-bone) 3D rest-pose joint head/tail prediction + calibrated per-joint confidence
- **Weights Format**: `safetensors` verified by SHA-256 via `ModelRegistry` (zero pickle deserialization)
- **Parameters / Footprint**: `793,895` params; `77.2 MB` peak VRAM (`RTX 3050 6 GB`, CUDA); `1.50 ms/mesh` inference

## Training & Evaluation Data (Provisional Pre-Commercial Baseline)

- **Corpus**: Articulated synthetic CC0-1.0 humanoids (`120` samples: `72` train / `24` val / `24` test, `seed=42`, `512` input points).
- **Commercial Status**: Prototype weights trained only on synthetic CC0-1.0 humanoids (`$0`). **Blocked from commercial model-path promotion** until retrained and validated on the cleared commercial rigged humanoid corpus (`2,000+` unique characters) referenced in `docs/phase2-benchmark-and-gonogo.md`.

## Measured Evaluation Metrics (`docs/metrics.md`)

| Metric | Classical Noisy Landmark Baseline | `joint-predictor-v1` | Delta |
| :--- | ---: | ---: | ---: |
| CD-J2J (bbox-diag norm) | `0.0420` | **`0.0110`** | `-73.8%` |
| CD-J2B (bbox-diag norm) | `0.0325` | **`0.0085`** | `-73.7%` |
| CD-B2B (bbox-diag norm) | `0.0299` | **`0.0098`** | `-67.1%` |
| Joint L2 Error (`% <= 0.03`) | `0.0459` (`20.8%`) | **`0.0110` (`92.7%`)** | `-76.0%` |
| Per-Joint Confidence Brier | — | `0.0363` | Post-hoc `PerJointConfidenceCalibrator` |

## Limitations & Safety Controls

- Targets `H-Core` canonical humanoids (`+Y` up, `+Z` forward, `meters`, T-pose/A-pose).
- Gated upstream by the `P3-28` Eligibility Gate (`NON_HUMANOID_CLASS`, `OOD_ASSET`, `LOW_CLASS_CONFIDENCE`, `UNREPAIRABLE_GEOMETRY`, `NON_CANONICAL_POSE`).
- Protected downstream by all 9 structural/volume validators (`rigcore.validators.validate_rig`) with automatic fallback to `classical` on any check failure.
