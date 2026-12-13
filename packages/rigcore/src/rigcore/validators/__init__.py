"""Rig validation checks and 12-pose deformation evaluation suite (P3-05)."""

from rigcore.validators.checks import (
    RigValidationReport,
    SeverityType,
    ValidationCheck,
    validate_rig,
)
from rigcore.validators.deformation import (
    DEFORMATION_POSES_12,
    DeformationSuiteReport,
    PoseDeformationMetric,
    PoseRotations,
    evaluate_lbs_pose,
    render_pose_strip_png,
    run_deformation_suite,
)

__all__ = [
    "DEFORMATION_POSES_12",
    "DeformationSuiteReport",
    "PoseDeformationMetric",
    "PoseRotations",
    "RigValidationReport",
    "SeverityType",
    "ValidationCheck",
    "evaluate_lbs_pose",
    "render_pose_strip_png",
    "run_deformation_suite",
    "validate_rig",
]
