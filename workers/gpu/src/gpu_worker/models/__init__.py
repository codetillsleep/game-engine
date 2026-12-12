"""Baseline neural models, calibration, OOD detection, and safetensors registry."""

from gpu_worker.models.calibration import ECEReport, compute_ece, fit_temperature
from gpu_worker.models.dgcnn import DGCNNBackbone, EdgeConvBlock
from gpu_worker.models.heads import (
    ArchitectureName,
    LandmarkDetectorV0,
    MeshClassifierModel,
    PoseOrientationModel,
    build_backbone,
)
from gpu_worker.models.ood import OODDetector, compute_auroc, compute_fpr_at_95_tpr
from gpu_worker.models.pointnet2 import FeaturePropagation, PointNetPPBackbone, SetAbstraction
from gpu_worker.models.registry import ModelRegistry, ModelRegistryEntry, compute_config_hash
from gpu_worker.models.safetensors_io import (
    compute_file_sha256,
    load_verified_safetensors,
    save_verified_safetensors,
)

__all__ = [
    "ArchitectureName",
    "DGCNNBackbone",
    "ECEReport",
    "EdgeConvBlock",
    "FeaturePropagation",
    "LandmarkDetectorV0",
    "MeshClassifierModel",
    "ModelRegistry",
    "ModelRegistryEntry",
    "OODDetector",
    "PointNetPPBackbone",
    "PoseOrientationModel",
    "SetAbstraction",
    "build_backbone",
    "compute_auroc",
    "compute_config_hash",
    "compute_ece",
    "compute_file_sha256",
    "compute_fpr_at_95_tpr",
    "fit_temperature",
    "load_verified_safetensors",
    "save_verified_safetensors",
]
