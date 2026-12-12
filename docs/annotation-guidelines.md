# Humanoid Rig & Landmark Annotation Guidelines (`v1.0.0`)

Per `AI_3D_PLATFORM.prd` **P2-11** and Sections 5.3–5.4, all ground-truth humanoid annotations follow canonical `+Y` up, `+Z` forward, right-handed meter coordinates.

## 1. Canonical Humanoid Landmarks (PRD Section 5.3)

Annotate all explicitly defined Section 5.3 anatomical surface/volume landmarks with `id`, `[x, y, z]`, `confidence` (`0.0–1.0`), and `method` (`manual` | `mirrored` | `predicted`):

- **Centerline (6)**:
  - `head_top`: Crown / highest vertex on the cranium (`X ≈ 0`).
  - `chin`: Inferior tip of the mandible (`X ≈ 0`).
  - `neck_base`: Sternoclavicular notch / base of neck junction (`X ≈ 0`).
  - `chest`: Upper thoracic sternum / pectoral midline (`X ≈ 0`).
  - `mid_spine`: Ribcage/lumbar transition (`T12/L1` level, `X ≈ 0`).
  - `pelvis`: Iliac crest midpoint / pelvic center of mass (`X ≈ 0`).
- **Upper Limbs (8, `_L` = character left `+X`, `_R` = character right `-X`)**:
  - `shoulder_L` / `shoulder_R`: Glenohumeral (shoulder) pivot center.
  - `elbow_L` / `elbow_R`: Humero-ulnar crease / bend pivot.
  - `wrist_L` / `wrist_R`: Radiocarpal joint center.
  - `hand_tip_L` / `hand_tip_R`: Distal tip of middle finger or hand end.
- **Lower Limbs (8)**:
  - `hip_L` / `hip_R`: Femoral head trochanter pivot center.
  - `knee_L` / `knee_R`: Patellar / knee flexion axis center.
  - `ankle_L` / `ankle_R`: Talocrural (malleolus) pivot center.
  - `toe_L` / `toe_R`: Distal toe-box contact point.

## 2. Bilateral Symmetry & Coordinate Checks
- Character's **left side** is `+X` and **right side** is `-X` when facing `+Z`.
- For symmetric A/T-pose characters, corresponding `_L` and `_R` landmarks should satisfy $|X_L + X_R| \le 0.03 H$ and $|Y_L - Y_R| \le 0.02 H$, $|Z_L - Z_R| \le 0.02 H$ where $H$ is character height.
- Centerline landmarks should stay within $|X| \le 0.02 H$.

## 3. Joints & Skin Weights (PRD Section 5.4)
- **Root**: Single root joint (`pelvis` / `hips`), acyclic parent-child hierarchy, canonical `_L`/`_R` suffixes.
- **Skin Weights**: Max **`4` influences** per vertex at export (`K <= 4`), strictly non-negative, pruned below **`0.01`**, normalized so $\sum w_k = 1.0 \pm 10^{-4}$.

## 4. QA Sign-off Checklist
1. All 22 canonical Section 5.3 landmarks placed inside or on the character volume.
2. Bilateral symmetry passes automated QA check or asymmetry is explicitly noted in `qa.notes`.
3. Joint hierarchy has a single root and zero cycles.
4. Any sampled vertex skin weights pass normalization (`K <= 4`, sum `= 1.0`, prune `< 0.01`).
5. Set verdict (`approved`, `needs_revision`, or `rejected`) and export JSON.
