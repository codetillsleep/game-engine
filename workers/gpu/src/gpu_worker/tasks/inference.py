"""GPU inference tasks for classification, pose/orientation, landmarks, and OOD (P2-16..P2-19).

Security rule (PRD Section 2): Load model weights ONLY from safetensors with
SHA-256 checksum verification. Never load untrusted pickle checkpoints.
"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Protocol

import boto3
import numpy as np
import torch
import torch.nn.functional as F
from opentelemetry import trace

from gpu_worker.celery_app import celery_app
from gpu_worker.models import (
    ArchitectureName,
    LandmarkDetectorV0,
    MeshClassifierModel,
    ModelRegistry,
    OODDetector,
    PoseOrientationModel,
)
from gpu_worker.observability import extract_trace_context
from meshcore.canonical import CanonicalMesh
from meshcore.features import PointCloudFeature, apply_affine_points, build_point_cloud
from meshcore.intelligence import (
    ASSET_CLASSES,
    AXIS_DIRECTIONS,
    HUMANOID_LANDMARK_IDS,
    POSE_CLASSES,
    ClassificationPrediction,
    LandmarkPoint,
    LandmarkPredictionSet,
    OODAssessment,
    PosePrediction,
)
from meshcore.serializers import deserialize_canonical_bytes


class ObjectStore(Protocol):
    """Minimal S3-compatible object storage protocol."""

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        """Fetch an object containing a readable Body stream."""

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> Any:
        """Persist bytes at Key."""


def select_device(requested: str = "auto") -> torch.device:
    """Resolve torch device cleanly ('auto' prefers CUDA when available)."""
    req = requested.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    return torch.device(req)


def point_cloud_to_tensor(
    pc: PointCloudFeature,
    *,
    device: torch.device | str = "cpu",
    max_points: int | None = None,
) -> torch.Tensor:
    """Convert meshcore PointCloudFeature into [1, N, 8] float32 tensor."""
    feats = np.concatenate([pc.xyz, pc.normals, pc.curvature], axis=1)
    if max_points is not None and max_points < feats.shape[0]:
        step = max(1, feats.shape[0] // max_points)
        feats = feats[::step][:max_points]
    return torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).unsqueeze(0).to(device)


def _as_arch(name: str) -> ArchitectureName:
    if name == "pointnet2":
        return "pointnet2"
    if name == "dgcnn":
        return "dgcnn"
    if name == "point_transformer":
        return "point_transformer"
    if name == "sparse_conv":
        return "sparse_conv"
    raise ValueError(f"Unsupported architecture in registry: {name!r}")


def run_intelligence_on_mesh(
    mesh: CanonicalMesh,
    *,
    registry_path: Path,
    classifier_name: str = "mesh_classifier_v0",
    pose_name: str = "pose_orientation_v0",
    landmark_name: str = "landmark_detector_v0",
    num_points: int = 2048,
    seed: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """Run checksum-verified baseline inference using shared meshcore features."""
    torch_device = select_device(device)
    pc = build_point_cloud(mesh, num_points=num_points, seed=seed)

    registry = ModelRegistry(registry_path)
    cls_entry = registry.get(classifier_name)
    pose_entry = registry.get(pose_name)
    lm_entry = registry.get(landmark_name)

    cls_in_pts = int(cls_entry.config.get("model_points", num_points))
    pose_in_pts = int(pose_entry.config.get("model_points", num_points))
    lm_in_pts = int(lm_entry.config.get("model_points", num_points))

    cls_model = MeshClassifierModel(architecture=_as_arch(cls_entry.architecture)).to(torch_device)
    cls_model.load_state_dict(registry.load_weights(cls_entry, device=str(torch_device)))
    cls_model.eval()

    pose_model = PoseOrientationModel(architecture=_as_arch(pose_entry.architecture)).to(
        torch_device
    )
    pose_model.load_state_dict(registry.load_weights(pose_entry, device=str(torch_device)))
    pose_model.eval()

    lm_model = LandmarkDetectorV0(architecture=_as_arch(lm_entry.architecture)).to(torch_device)
    lm_model.load_state_dict(registry.load_weights(lm_entry, device=str(torch_device)))
    lm_model.eval()

    amp_ctx: Any = (
        torch.amp.autocast_mode.autocast("cuda", enabled=True)
        if torch_device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode(), amp_ctx:
        x_cls = point_cloud_to_tensor(pc, device=torch_device, max_points=cls_in_pts)
        probs_t, logits_t, emb_t = cls_model.predict_calibrated(x_cls)

        x_pose = point_cloud_to_tensor(pc, device=torch_device, max_points=pose_in_pts)
        pose_logits, up_logits, facing_logits = pose_model(x_pose)

        x_lm = point_cloud_to_tensor(pc, device=torch_device, max_points=lm_in_pts)
        pred_xyz_norm_t, lm_conf_t = lm_model(x_lm)

    probs_np = probs_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    logits_np = logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    emb_np = emb_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    temperature = float(cls_model.temperature.item())

    cls_idx = int(np.argmax(probs_np))
    cls_label = ASSET_CLASSES[cls_idx]
    cls_probs = {label: float(probs_np[i]) for i, label in enumerate(ASSET_CLASSES)}

    if cls_entry.ood_state is not None:
        ood_detector = OODDetector.from_dict(cls_entry.ood_state)
        ood = ood_detector.score_one(emb_np, logits_np)
    else:
        ood = OODAssessment(
            is_ood=False,
            energy_score=0.0,
            max_softmax_prob=float(np.max(probs_np)),
            mahalanobis_distance=0.0,
            combined_score=0.0,
            threshold=0.0,
        )

    classification = ClassificationPrediction(
        predicted_class=cls_label,
        probabilities=cls_probs,
        confidence=float(probs_np[cls_idx]),
        temperature=temperature,
        ood=ood,
        model_name=cls_entry.model_name,
        model_version=cls_entry.model_version,
        input_sha256=pc.input_sha256,
    )

    pose_probs = F.softmax(pose_logits.float(), dim=-1).squeeze(0).cpu().numpy()
    up_probs = F.softmax(up_logits.float(), dim=-1).squeeze(0).cpu().numpy()
    facing_probs = F.softmax(facing_logits.float(), dim=-1).squeeze(0).cpu().numpy()
    p_idx = int(np.argmax(pose_probs))
    u_idx = int(np.argmax(up_probs))
    f_idx = int(np.argmax(facing_probs))

    pose_pred = PosePrediction(
        pose=POSE_CLASSES[p_idx],
        pose_confidence=float(pose_probs[p_idx]),
        up_axis=AXIS_DIRECTIONS[u_idx],
        up_axis_confidence=float(up_probs[u_idx]),
        facing=AXIS_DIRECTIONS[f_idx],
        facing_confidence=float(facing_probs[f_idx]),
        model_name=pose_entry.model_name,
        model_version=pose_entry.model_version,
        input_sha256=pc.input_sha256,
    )

    pred_xyz_norm = pred_xyz_norm_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
    pred_xyz_world = apply_affine_points(pred_xyz_norm, pc.inverse_transform)
    lm_conf = lm_conf_t.squeeze(0).detach().cpu().numpy().astype(np.float64)

    landmarks = [
        LandmarkPoint(
            id=lm_id,
            xyz=(
                float(pred_xyz_world[idx, 0]),
                float(pred_xyz_world[idx, 1]),
                float(pred_xyz_world[idx, 2]),
            ),
            confidence=float(lm_conf[idx]),
            method=f"{lm_entry.model_name}:{lm_entry.model_version}",
        )
        for idx, lm_id in enumerate(HUMANOID_LANDMARK_IDS)
    ]
    landmark_set = LandmarkPredictionSet(
        landmarks=landmarks,
        model_name=lm_entry.model_name,
        model_version=lm_entry.model_version,
        input_sha256=pc.input_sha256,
    )

    return {
        "input_sha256": pc.input_sha256,
        "classification": classification.to_dict(),
        "pose": pose_pred.to_dict(),
        "landmarks": landmark_set.to_dict(),
    }


def run_intelligence_inference(
    canonical_npz: bytes,
    canonical_json: bytes,
    *,
    registry_path: Path,
    classifier_name: str = "mesh_classifier_v0",
    pose_name: str = "pose_orientation_v0",
    landmark_name: str = "landmark_detector_v0",
    num_points: int = 2048,
    seed: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """Deserialize CanonicalMesh and run verified baseline intelligence models."""
    mesh = deserialize_canonical_bytes(canonical_npz, canonical_json)
    return run_intelligence_on_mesh(
        mesh,
        registry_path=registry_path,
        classifier_name=classifier_name,
        pose_name=pose_name,
        landmark_name=landmark_name,
        num_points=num_points,
        seed=seed,
        device=device,
    )


def run_mesh_intelligence_s3(
    s3: ObjectStore,
    *,
    bucket: str,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    output_key: str,
    registry_path: Path,
    num_points: int = 2048,
    seed: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """Fetch canonical mesh from S3, run verified models, and persist intelligence.json."""
    canonical_npz = s3.get_object(Bucket=bucket, Key=canonical_npz_key)["Body"].read()
    canonical_json = s3.get_object(Bucket=bucket, Key=canonical_json_key)["Body"].read()
    payload = run_intelligence_inference(
        canonical_npz,
        canonical_json,
        registry_path=registry_path,
        num_points=num_points,
        seed=seed,
        device=device,
    )
    payload["asset_id"] = asset_id
    payload["version_id"] = version_id
    s3.put_object(
        Bucket=bucket,
        Key=output_key,
        Body=json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
    )
    payload["output_key"] = output_key
    return payload


@celery_app.task(name="gpu_worker.tasks.run_mesh_intelligence", bind=True)  # type: ignore[untyped-decorator]
def run_mesh_intelligence(
    self: Any,
    *,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    output_key: str,
    registry_path: str | None = None,
    num_points: int = 2048,
    seed: int = 0,
    device: str = "auto",
    job_id: str | None = None,
) -> dict[str, Any]:
    """Celery task: classify mesh, estimate pose/axes, and predict 22 landmarks."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("gpu_worker.run_mesh_intelligence", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        reg_arg = registry_path or os.getenv("MODEL_REGISTRY_PATH") or "models/registry.json"
        reg = Path(reg_arg)
        result = run_mesh_intelligence_s3(
            s3,
            bucket=bucket,
            asset_id=asset_id,
            version_id=version_id,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
            output_key=output_key,
            registry_path=reg,
            num_points=num_points,
            seed=seed,
            device=device,
        )
        if job_id is not None:
            result["job_id"] = job_id
        return result
