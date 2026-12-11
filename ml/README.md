# ML Training, Evaluation & Benchmarks

This directory contains offline ML pipelines:
- `training/` — training scripts (DDP, AMP, fixed seeds)
- `eval/` — evaluation harnesses and slice analysis
- `configs/` — experiment configurations
- `benchmarks/` — architecture benchmark harnesses (Phase 2+)

## Architectural Rules

1. **No app/worker imports**: `/ml` is NEVER imported by `/apps/*` or `/workers/*`.
2. **Single feature library**: All geometry and model input representations MUST come from `/packages/meshcore` to prevent training/serving skew.
3. **Consent & licenses**: Never train on user data without an explicit `consent = true` flag, and never train on datasets lacking an approved entry in `/docs/licenses.md`.
4. **Weights format**: Export trained weights exclusively as `.safetensors` with SHA-256 checksums.
