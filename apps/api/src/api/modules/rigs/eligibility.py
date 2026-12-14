"""Auto-rigging eligibility gate combining class, OOD, readiness, and pose checks (P3-28)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from api.modules.analysis.models import AssetAnalysis, AssetClassification, AssetLandmarks

HUMANOID_ELIGIBLE_CLASSES = frozenset({"humanoid", "stylized_humanoid"})
FATAL_ANALYSIS_CODES = frozenset(
    {"EMPTY_MESH", "TOO_FEW_TRIANGLES", "CORRUPT_GEOMETRY", "NAN_OR_INF_VERTICES"}
)


@dataclass(frozen=True)
class EligibilityReason:
    """Structured explanation for an eligibility gate block or warning."""

    code: str
    severity: Literal["error", "warn"]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class RigEligibilityResult:
    """Structured P3-28 eligibility verdict returned by GET /rig-eligibility & POST /rigs."""

    eligible: bool
    repairable: bool
    status: Literal["eligible", "repair_required", "ineligible"]
    effective_class: str | None
    class_confidence: float | None
    is_ood: bool
    readiness_score: int | None
    readiness_grade: str | None
    pose: str | None
    pose_confidence: float | None
    reasons: list[EligibilityReason] = field(default_factory=list)
    warnings: list[EligibilityReason] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "repairable": self.repairable,
            "status": self.status,
            "effective_class": self.effective_class,
            "class_confidence": self.class_confidence,
            "is_ood": self.is_ood,
            "readiness_score": self.readiness_score,
            "readiness_grade": self.readiness_grade,
            "pose": self.pose,
            "pose_confidence": self.pose_confidence,
            "reasons": [r.to_dict() for r in self.reasons],
            "warnings": [w.to_dict() for w in self.warnings],
        }


def evaluate_rig_eligibility(
    *,
    classification: AssetClassification | None,
    analysis: AssetAnalysis | None,
    landmarks: AssetLandmarks | None,
    min_humanoid_conf: float = 0.75,
    min_readiness_score: int = 70,
    min_repairable_score: int = 40,
    allow_repairable: bool = False,
    allow_non_canonical_pose: bool = False,
) -> RigEligibilityResult:
    """Evaluate whether an asset version may enter the auto-rigging pipeline."""
    reasons: list[EligibilityReason] = []
    warnings: list[EligibilityReason] = []
    repairable = False

    effective_class: str | None = None
    class_conf: float | None = None
    is_ood = False

    if classification is None:
        reasons.append(
            EligibilityReason(
                code="MISSING_CLASSIFICATION",
                severity="error",
                message="Asset classification has not completed yet.",
            )
        )
    else:
        is_overridden = bool(
            classification.is_user_override and classification.user_override_class
        )
        effective_class = (
            classification.user_override_class
            if is_overridden and classification.user_override_class is not None
            else classification.predicted_class
        )
        class_conf = float(classification.confidence)
        is_ood = bool(classification.is_ood)

        if effective_class not in HUMANOID_ELIGIBLE_CLASSES:
            reasons.append(
                EligibilityReason(
                    code="NON_HUMANOID_CLASS",
                    severity="error",
                    message=(
                        f"Asset class '{effective_class}' is not supported by MVP humanoid rigging "
                        "(requires humanoid or stylized_humanoid)."
                    ),
                )
            )
        elif effective_class == "stylized_humanoid":
            warnings.append(
                EligibilityReason(
                    code="STYLIZED_HUMANOID_WARNING",
                    severity="warn",
                    message=(
                        "Asset is stylized_humanoid; review joint placement in Rig Editor after "
                        "auto-rigging."
                    ),
                )
            )

        if is_ood and not is_overridden:
            reasons.append(
                EligibilityReason(
                    code="OOD_ASSET",
                    severity="error",
                    message=(
                        "Classifier flagged mesh as out-of-distribution (OOD). Override class "
                        "explicitly only if you confirm it is a valid humanoid."
                    ),
                )
            )

        if not is_overridden and class_conf < min_humanoid_conf:
            reasons.append(
                EligibilityReason(
                    code="LOW_CLASS_CONFIDENCE",
                    severity="error",
                    message=(
                        f"Classification confidence {class_conf:.2f} is below required gate "
                        f"{min_humanoid_conf:.2f}."
                    ),
                )
            )

    readiness_score: int | None = None
    readiness_grade: str | None = None

    if analysis is None:
        reasons.append(
            EligibilityReason(
                code="MISSING_ANALYSIS",
                severity="error",
                message="Geometry and topology analysis report is required before auto-rigging.",
            )
        )
    else:
        report = json.loads(analysis.report_json)
        readiness = report.get("rig_readiness", {})
        readiness_score = int(readiness.get("score", 0))
        readiness_grade = str(readiness.get("grade", "blocked"))
        issues = list(report.get("issues", []))

        has_fatal_issue = any(
            str(issue.get("code", "")) in FATAL_ANALYSIS_CODES for issue in issues
        )
        if has_fatal_issue or readiness_score < min_repairable_score:
            reasons.append(
                EligibilityReason(
                    code="UNREPAIRABLE_GEOMETRY",
                    severity="error",
                    message=(
                        f"Mesh readiness score ({readiness_score}/100) or fatal geometry defects "
                        "block auto-rigging."
                    ),
                )
            )
        elif readiness_score < min_readiness_score:
            error_issues = [i for i in issues if i.get("severity") == "error"]
            repair_candidates = error_issues if error_issues else issues
            can_auto_repair = len(repair_candidates) > 0 and all(
                i.get("repair_op") is not None for i in repair_candidates
            )
            if can_auto_repair:
                repairable = True
                if allow_repairable:
                    warnings.append(
                        EligibilityReason(
                            code="REPAIR_RECOMMENDED",
                            severity="warn",
                            message=(
                                f"Readiness score {readiness_score}/100 is below "
                                f"{min_readiness_score}; proceeding with auto-repairable geometry."
                            ),
                        )
                    )
                else:
                    reasons.append(
                        EligibilityReason(
                            code="REPAIR_REQUIRED_BEFORE_RIG",
                            severity="error",
                            message=(
                                f"Readiness score {readiness_score}/100 is below "
                                f"{min_readiness_score}, but detected issues are auto-repairable."
                            ),
                        )
                    )
            else:
                reasons.append(
                    EligibilityReason(
                        code="LOW_READINESS_SCORE",
                        severity="error",
                        message=(
                            f"Readiness score {readiness_score}/100 is below threshold "
                            f"{min_readiness_score} without automated repair path."
                        ),
                    )
                )

    pose: str | None = None
    pose_confidence: float | None = None
    if landmarks is not None:
        pose = landmarks.pose
        pose_confidence = float(landmarks.pose_confidence)
        if pose == "other" and pose_confidence >= 0.75:
            if allow_non_canonical_pose:
                warnings.append(
                    EligibilityReason(
                        code="NON_CANONICAL_POSE_OVERRIDE",
                        severity="warn",
                        message=(
                            f"Non-canonical rest pose ('other', conf={pose_confidence:.2f}) "
                            "allowed by explicit caller override."
                        ),
                    )
                )
            else:
                reasons.append(
                    EligibilityReason(
                        code="NON_CANONICAL_POSE",
                        severity="error",
                        message=(
                            f"Detected pose '{pose}' (confidence {pose_confidence:.2f}) is not "
                            "T-pose/A-pose. Re-pose or set allow_non_canonical_pose=true."
                        ),
                    )
                )

    if reasons:
        only_repair_block = repairable and all(
            r.code == "REPAIR_REQUIRED_BEFORE_RIG" for r in reasons
        )
        return RigEligibilityResult(
            eligible=False,
            repairable=repairable,
            status="repair_required" if only_repair_block else "ineligible",
            effective_class=effective_class,
            class_confidence=class_conf,
            is_ood=is_ood,
            readiness_score=readiness_score,
            readiness_grade=readiness_grade,
            pose=pose,
            pose_confidence=pose_confidence,
            reasons=reasons,
            warnings=warnings,
        )

    return RigEligibilityResult(
        eligible=True,
        repairable=repairable,
        status="eligible",
        effective_class=effective_class,
        class_confidence=class_conf,
        is_ood=is_ood,
        readiness_score=readiness_score,
        readiness_grade=readiness_grade,
        pose=pose,
        pose_confidence=pose_confidence,
        reasons=[],
        warnings=warnings,
    )
