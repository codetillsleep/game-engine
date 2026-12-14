# Auto-Rigging Shadow Mode & Rollback Runbook (`P3-27`)

**SLO**: Rollback from `model` to `classical` must complete in **<= 15 minutes** (measured API switch latency: `< 1 second`).

---

## 1. Rollout Modes

| Mode | Behavior | When to Use |
| :--- | :--- | :--- |
| `classical` | Runs deterministic landmark-template joints + capsule heat-diffusion weights (`compute_classical_skin_weights`). Safe baseline fallback. | Incident response / rollback / pre-shadow baseline |
| `shadow` *(default)* | Always **serves `classical`** to users, runs the registered `safetensors` learned path alongside it, and logs side-by-side comparison metrics to `rig_shadow_runs`. | Closed beta & new model verification |
| `model` | Serves the learned path when all 9 structural/weight validators pass. **Automatic per-job fallback**: if any validator fails or inference throws, `run_rigging_pipeline` automatically serves `classical` and sets `fallback_triggered = true`. | Post-promotion production serving |

---

## 2. Promotion Gate Criteria (Shadow -> Model)

`PUT /v1/admin/rig-rollout` refuses switching `mode` to `"model"` (HTTP `409 Conflict`, `urn:ai3d:problem:shadow-promotion-blocked`) unless `evaluate_shadow_promotion` confirms:

1. `sample_count >= min_samples_required` across logged shadow comparison runs.
2. `model_validator_pass_rate >= classical_validator_pass_rate`.
3. `model_mean_deform_error < classical_mean_deform_error` across the deformation suite.
4. Models load strictly via `ModelRegistry.load_weights` (`safetensors` + SHA-256 checksum verification).

Inspect live status & metrics anytime (requires platform admin):

```http
GET /v1/admin/rig-rollout
```

---

## 3. Emergency Rollback Procedure (`<= 15 min` Target)

### Option A — Instant Control-Plane Rollback (Zero Restart, `< 5 s`)

1. Switch global rollout mode immediately to `classical`:

```http
PUT /v1/admin/rig-rollout
Content-Type: application/json

{
  "mode": "classical",
  "rollback_reason": "Incident ticket / brief description of regression"
}
```

2. Verify response confirms `"mode": "classical"` and inspect `audit_logs` (`action = "rig_rollout.updated"`).
3. All subsequent `POST /v1/assets/{id}/rigs` requests immediately route to `classical`.

### Option B — Environment Fallback (If Control Plane Admin Is Unavailable)

Set `RIG_ROLLOUT_MODE=classical` in the API / worker deployment environment and recycle processes (used as initial default when `rig_rollout_configs` row `"global"` is uninitialized or updated via SQL).

---

## 4. Verification After Rollback

1. Submit a golden humanoid sanity check via `POST /v1/assets/{id}/rigs`.
2. Confirm `served_path == "classical"` and `GET /v1/rigs/{rig_id}/validation` returns `"passed": true`.
3. Capture failing shadow `asset_version_id` and `rig_id` references for postmortem before re-enabling `shadow` mode.
