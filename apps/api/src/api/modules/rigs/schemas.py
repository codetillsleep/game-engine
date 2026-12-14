"""Pydantic v2 request and response schemas for M8 Rigging, Consent, and Rollout APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

RolloutMode = Literal["classical", "shadow", "model"]
ExportTarget = Literal["blender", "unity", "unreal", "canonical"]


class EligibilityReasonOut(BaseModel):
    code: str
    severity: Literal["error", "warn"]
    message: str


class RigEligibilityOut(BaseModel):
    eligible: bool
    repairable: bool
    status: Literal["eligible", "repair_required", "ineligible"]
    effective_class: str | None = None
    class_confidence: float | None = None
    is_ood: bool = False
    readiness_score: int | None = None
    readiness_grade: str | None = None
    pose: str | None = None
    pose_confidence: float | None = None
    reasons: list[EligibilityReasonOut] = Field(default_factory=list)
    warnings: list[EligibilityReasonOut] = Field(default_factory=list)


class CreateRigRequest(BaseModel):
    version_id: str | None = None
    template: Literal["H-Core", "H-Full"] = "H-Core"
    allow_repairable: bool = False
    allow_non_canonical_pose: bool = False


class CreateRigResponse(BaseModel):
    rig_id: str
    job_id: str
    status: str
    template: str
    rollout_mode: str
    eligibility: RigEligibilityOut


class RigOut(BaseModel):
    id: str
    org_id: str
    asset_id: str
    asset_version_id: str
    template: str
    status: str
    active_version_id: str | None
    active_version_number: int
    served_path: str
    rollout_mode: str
    eligibility: dict[str, Any]
    validation_passed: bool
    validation: dict[str, Any]
    deformation: dict[str, Any]
    export_refs: dict[str, Any]
    rig_data: dict[str, Any] | None = None
    created_by: str
    created_at: datetime
    updated_at: datetime


class UpdateRigRequest(BaseModel):
    rig: dict[str, Any]
    note: str = Field(default="manual edit", max_length=256)
    base_version_id: str | None = None


class ReweightRigRequest(BaseModel):
    smooth_iterations: int = Field(default=3, ge=0, le=20)
    mirror_direction: Literal["none", "L_to_R", "R_to_L"] = "none"


class RigJobTriggerResponse(BaseModel):
    rig_id: str
    job_id: str
    status: str


class RigVersionOut(BaseModel):
    id: str
    rig_id: str
    version_number: int
    content_sha256: str
    source: str
    note: str
    reverted_from_version_id: str | None = None
    created_by: str
    created_at: datetime


class RigVersionListResponse(BaseModel):
    items: list[RigVersionOut]
    next_cursor: int | None = None
    has_more: bool


class RevertRigRequest(BaseModel):
    target_version_id: str | None = None
    target_version_number: int | None = Field(default=None, ge=1)
    note: str = Field(default="revert", max_length=256)


class RigValidationOut(BaseModel):
    rig_id: str
    version_number: int
    passed: bool
    validation: dict[str, Any]


class RigDeformationRequest(BaseModel):
    pose_suite: Literal["12_pose", "16_pose"] = "16_pose"


class RigExportRequest(BaseModel):
    target: ExportTarget = "blender"


class ConsentUpdateRequest(BaseModel):
    scope: str = Field(default="rig_correction_capture", min_length=1, max_length=64)
    granted: bool
    policy_version: str = Field(default="2026-12-v1", min_length=1, max_length=32)


class ConsentOut(BaseModel):
    id: str
    org_id: str
    user_id: str
    scope: str
    granted: bool
    policy_version: str
    granted_at: datetime | None = None
    revoked_at: datetime | None = None
    updated_at: datetime


class RigCorrectionQueueOut(BaseModel):
    id: str
    org_id: str
    rig_id: str
    from_version_id: str
    to_version_id: str
    user_id: str
    consent_id: str
    diff: dict[str, Any]
    status: str
    created_at: datetime


class ShadowPromotionSummary(BaseModel):
    sample_count: int
    min_samples_required: int
    classical_validator_pass_rate: float
    model_validator_pass_rate: float
    classical_mean_deform_error: float
    model_mean_deform_error: float
    can_promote: bool
    reasons: list[str]


class RigRolloutStatusOut(BaseModel):
    mode: RolloutMode
    active_model_version: str | None
    rollback_reason: str | None
    updated_by: str | None
    updated_at: datetime
    promotion_summary: ShadowPromotionSummary


class RigRolloutUpdateRequest(BaseModel):
    mode: RolloutMode
    active_model_version: str | None = Field(default=None, max_length=64)
    rollback_reason: str | None = Field(default=None, max_length=512)
    force: bool = False
