"""Baseline neural models, calibration, OOD detection, and safetensors registry."""

from gpu_worker.models.calibration import ECEReport, compute_ece, fit_temperature
from gpu_worker.models.dgcnn import DGCNNBackbone, EdgeConvBlock
from gpu_worker.models.heads import (
    ALL_ARCHITECTURES,
    ArchitectureName,
    LandmarkDetectorV0,
    MeshClassifierModel,
    PoseOrientationModel,
    build_backbone,
)
from gpu_worker.models.joint_calibration import (
    BinaryCalibrationReport,
    PerJointConfidenceCalibrator,
    compute_binary_calibration,
)
from gpu_worker.models.joint_predictors import (
    NUM_HCORE_JOINTS,
    JointPredictionOutput,
    OffsetVotingJointNet,
    TransformerJointDecoderNet,
    predictions_to_hcore_rig,
)
from gpu_worker.models.ood import OODDetector, compute_auroc, compute_fpr_at_95_tpr
from gpu_worker.models.point_transformer import PointTransformerBackbone, PointTransformerBlock
from gpu_worker.models.pointnet2 import FeaturePropagation, PointNetPPBackbone, SetAbstraction
from gpu_worker.models.registry import ModelRegistry, ModelRegistryEntry, compute_config_hash
from gpu_worker.models.roll_predictor import RollResidualNet, extract_bone_roll_features
from gpu_worker.models.safetensors_io import (
    compute_file_sha256,
    load_verified_safetensors,
    save_verified_safetensors,
)
from gpu_worker.models.skin_weights import (
    MeshEdgeConvLayer,
    MeshGraphSkinWeightNet,
    PointMLPSkinBaseline,
    compute_vertex_bone_geometry,
)
from gpu_worker.models.sparse_conv import SparseVoxelConvBackbone, voxel_grid_to_sparse_tensor

__all__ = [
    "ALL_ARCHITECTURES",
    "NUM_HCORE_JOINTS",
    "ArchitectureName",
    "BinaryCalibrationReport",
    "DGCNNBackbone",
    "ECEReport",
    "EdgeConvBlock",
    "FeaturePropagation",
    "JointPredictionOutput",
    "LandmarkDetectorV0",
    "MeshClassifierModel",
    "MeshEdgeConvLayer",
    "MeshGraphSkinWeightNet",
    "ModelRegistry",
    "ModelRegistryEntry",
    "OODDetector",
    "OffsetVotingJointNet",
    "PerJointConfidenceCalibrator",
    "PointMLPSkinBaseline",
    "PointNetPPBackbone",
    "PointTransformerBackbone",
    "PointTransformerBlock",
    "PoseOrientationModel",
    "RollResidualNet",
    "SetAbstraction",
    "SparseVoxelConvBackbone",
    "TransformerJointDecoderNet",
    "build_backbone",
    "compute_auroc",
    "compute_binary_calibration",
    "compute_config_hash",
    "compute_ece",
    "compute_file_sha256",
    "compute_fpr_at_95_tpr",
    "compute_vertex_bone_geometry",
    "extract_bone_roll_features",
    "fit_temperature",
    "load_verified_safetensors",
    "predictions_to_hcore_rig",
    "save_verified_safetensors",
    "voxel_grid_to_sparse_tensor",
]
