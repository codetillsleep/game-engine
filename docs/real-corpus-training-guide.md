# Real `$0` Commercially-Safe Auto-Rigging Corpus & Training Guide

This guide explains how to assemble a `$0` commercially-safe rigged humanoid dataset, canonicalize it into `H-Core` (24 bones + rest rolls + `[V, 24]` skin weights), train the three auto-rigging models locally on an **RTX 3050 6 GB**, and activate the resulting `.safetensors` registry in the GPU worker.

---

## 1. Approved `$0` Commercially-Safe Sources (`docs/licenses.md`)

All items are automatically gated by `ml.dataset.licenses.verify_item_license` against [licenses.md](file:///c:/Users/saksham%20sharma/Desktop/Upcoming%20Projects/3d%20model%20folder/docs/licenses.md). Only characters whose `source_dataset` and `license_id` appear in the approved ledger are admitted into training:

| Source Pack | `source_dataset` value | `license_id` | Cost | Notes |
| --- | --- | --- | --- | --- |
| Quaternius Character Packs | `Quaternius Character Packs` | `CC0-1.0` | `$0` | Clean low/mid-poly rigged humanoids in `.glb`/`.gltf` |
| KayKit Character Packs | `KayKit Character Packs` | `CC0-1.0` | `$0` | Stylized characters with consistent humanoid rigs |
| MakeHuman / MPFB2 Generated Characters | `MakeHuman / MPFB2 Generated Characters` | `CC0-1.0` | `$0` | Exported character meshes/rigs ONLY (`CC0-1.0`); never copy GPL addon Python code into `/apps`, `/packages`, or workers |
| Blender Studio Open Characters | `Blender Studio Open Characters` | `CC-BY-4.0` | `$0` | Attribute Blender Studio in downstream releases; export rigged `.glb` with deformation bones |

> [!WARNING]
> **Automatically blocked datasets/licenses**: `Mixamo`, `ShapeNet`, `AMASS`, `SMPL` / `SMPL-X`, `Objaverse` (mixed licenses), and any item labeled `Proprietary` or `Research-Only` are rejected before feature extraction.

---

## 2. Folder Layout & `manifest.jsonl` Format

Place your exported rigged `.glb` / `.gltf` files under `data/real_rig_corpus/` (do not commit large binary packs to git):

```text
data/real_rig_corpus/
  manifest.jsonl
  quaternius/
    knight.glb
    mage.glb
  kaykit/
    adventurer.glb
  mpfb2/
    tall_athletic.glb
```

Each line in `data/real_rig_corpus/manifest.jsonl` is one JSON object:

```json
{"item_id": "quat_knight_01", "path": "quaternius/knight.glb", "source_dataset": "Quaternius Character Packs", "source_asset_id": "quat_knight", "artist_id": "quaternius", "license_id": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/", "slice_tag": "clothed_armored", "source_units": "meters", "source_up": "+Y"}
```

Field reference:
- `path`: Relative to `corpus_dir` (or absolute path) pointing to `.glb` or `.gltf`.
- `source_dataset`: Exact approved dataset name from `docs/licenses.md`.
- `license_id`: Approved SPDX license (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0`, `MIT`).
- `source_asset_id`: Shared asset identifier (variants/poses of the same mesh share `source_asset_id` so grouped splitting prevents train/test leakage).
- `artist_id`: Creator/studio group used for leakage-free grouped splitting (`train` / `val` / `test`).
- `slice_tag` *(optional)*: Evaluation slice label (e.g., `bare`, `clothed_armored`, `stylized`, `general`).
- `source_units` *(optional, default `"meters"`)* & `source_up` *(optional, default `"+Y"`)*: Normalized cleanly via `meshcore.parsers.parse_mesh_bytes`.

If `manifest.jsonl` is omitted during local experimentation, you may pass `--default-license CC0-1.0 --default-dataset "Quaternius Character Packs" --default-artist quaternius` to tag recursively discovered `*.glb` / `*.gltf` files.

---

## 2b. Automated Realistic Corpus Generation (Blender + MPFB2)

Instead of assembling realistic humanoids manually, you can generate 100–300+ diverse `CC0-1.0` rigged humanoids locally with Blender 4.2+ LTS and MPFB2 using [generate_mpfb2_corpus.ps1](file:///c:/Users/saksham%20sharma/Desktop/Upcoming%20Projects/3d%20model%20folder/scripts/generate_mpfb2_corpus.ps1):

```powershell
# First-time setup (installs MPFB2 extension, generates 120 humans, validates H-Core, & trains on RTX 3050):
.\scripts\generate_mpfb2_corpus.ps1 -InstallMpfb -Count 120 -Train

# Subsequent runs once MPFB2 is installed:
.\scripts\generate_mpfb2_corpus.ps1 -Count 200 -Seed 100 -Train
```

The script automatically:
- Emits `data/real_rig_corpus/mpfb2/mpfb2_XXXX_<pose>.glb` (`t_pose`, `a_pose_mild`, `a_pose_wide`, `relaxed`) with diverse gender, age, build, height, proportions, and ethnicity.
- Appends/deduplicates entries in `data/real_rig_corpus/manifest.jsonl` under `MakeHuman / MPFB2 Generated Characters` (`CC0-1.0`). You can also drop Quaternius or KayKit `.glb` files into `data/real_rig_corpus/quaternius/` and append rows to the same `manifest.jsonl` before running training.

---

## 3. Training on RTX 3050 6 GB (PowerShell)

Run the end-to-end training & registry pipeline from the repo root using the project `.venv`:

```powershell
.\.venv\Scripts\python.exe -m ml.training.train_real_rig_suite `
  --corpus-dir data/real_rig_corpus `
  --output-dir ml/runs/real_rig_v1 `
  --device cuda `
  --batch-size 16 `
  --model-points 2048 `
  --max-skin-verts 4096 `
  --joint-epochs 80 `
  --roll-epochs 60 `
  --skin-epochs 60 `
  --model-version 0.1.0-real
```

### Memory & Safety Guarantees
- **6 GB VRAM Fit**: Uses PyTorch `fp16` AMP (`torch.amp.autocast("cuda")`) and deterministically caps training skinning meshes at `--max-skin-verts 4096` (quadric decimation with nearest-vertex weight transfer, falling back to deterministic 3D vertex clustering) while keeping original resolution meshes for evaluation and inference.
- **Safetensors + SHA-256 Only**: Exports `joint_predictor_hcore.safetensors`, `roll_residual_hcore.safetensors`, `skin_weights_hcore.safetensors`, `joint_predictor_hcore_calibration.json`, and `registry.json` (plus sibling `.sha256` digests).
- **Shadow Verification**: Automatically runs `gpu_worker.tasks.rigging.run_rigging_pipeline(..., rollout_mode="shadow")` on held-out `test` characters and writes metrics to `ml/runs/real_rig_v1/training_report.json`.

---

## 4. Activating the Trained Models in the GPU Worker

1. Inspect `ml/runs/real_rig_v1/training_report.json`:
   - Confirm `models.joint_predictor_hcore.metrics.comparison_vs_classical_landmark.beats_all_chamfer` is `true`.
   - Confirm `models.skin_weights_hcore.metrics.comparison_vs_classical_heat.beats_all_baselines` is `true`.
   - Confirm every item in `shadow_eval` has `"fallback_triggered": false` and `"model_valid": true`.
2. Start in **shadow mode** first by setting worker environment variables:

```powershell
$env:MODEL_REGISTRY_PATH = (Resolve-Path "ml/runs/real_rig_v1/registry.json").Path
$env:RIGGING_ROLLOUT_MODE = "shadow"
```

3. Once shadow comparisons look clean on production meshes, switch `RIGGING_ROLLOUT_MODE` to `"model"` so served rigs use the learned `H-Core` checkpoints (automatic safe fallback to classical remains active if any validation check trips).
