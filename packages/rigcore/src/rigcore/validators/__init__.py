"""Rig validation checks and 12-pose deformation evaluation suite (P3-05)."""

from rigcore.validators.checks import (
    VALIDATOR_CODES,
    RigValidationReport,
    SeverityType,
    ValidationCheck,
    validate_rig,
)
from rigcore.validators.deformation import (
    DEFORMATION_POSES_12,
    DEFORMATION_POSES_16,
    DeformationSuiteReport,
    DeformationThresholds,
    PoseDeformationMetric,
    PoseRotations,
    compute_self_intersection_ratio,
    evaluate_lbs_pose,
    render_pose_strip_png,
    run_deformation_suite,
)

__all__ = [
    "DEFORMATION_POSES_12",
    "DEFORMATION_POSES_16",
    "VALIDATOR_CODES",
    "DeformationSuiteReport",
    "DeformationThresholds",
    "PoseDeformationMetric",
    "PoseRotations",
    "RigValidationReport",
    "SeverityType",
    "ValidationCheck",
    "compute_self_intersection_ratio",
    "evaluate_lbs_pose",
    "render_pose_strip_png",
    "run_deformation_suite",
    "validate_rig",
]
