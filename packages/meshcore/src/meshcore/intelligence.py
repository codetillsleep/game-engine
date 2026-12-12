"""Pure-Python AI mesh intelligence contracts (classifier, pose, landmarks, OOD) (P2-16..P2-19)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

INTELLIGENCE_SCHEMA_VERSION = "0.1.0"

ASSET_CLASSES: tuple[str, ...] = (
    "humanoid",
    "stylized_humanoid",
    "quadruped",
    "creature",
    "prop",
    "vehicle",
    "environment",
    "unknown",
)

POSE_CLASSES: tuple[str, ...] = ("T_pose", "A_pose", "other")
AXIS_DIRECTIONS: tuple[str, ...] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")

# Exact 22 canonical humanoid landmarks from AI_3D_PLATFORM.prd Section 5.3.
HUMANOID_LANDMARK_IDS: tuple[str, ...] = (
    "head_top",
    "chin",
    "neck_base",
    "shoulder_L",
    "shoulder_R",
    "elbow_L",
    "elbow_R",
    "wrist_L",
    "wrist_R",
    "hand_tip_L",
    "hand_tip_R",
    "chest",
    "mid_spine",
    "pelvis",
    "hip_L",
    "hip_R",
    "knee_L",
    "knee_R",
    "ankle_L",
    "ankle_R",
    "toe_L",
    "toe_R",
)


@dataclass(frozen=True)
class LandmarkPoint:
    """Single canonical landmark point in meters (PRD Section 5.3)."""

    id: str
    xyz: tuple[float, float, float]
    confidence: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "xyz": [self.xyz[0], self.xyz[1], self.xyz[2]],
            "confidence": self.confidence,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LandmarkPoint:
        coords = data["xyz"]
        return cls(
            id=str(data["id"]),
            xyz=(float(coords[0]), float(coords[1]), float(coords[2])),
            confidence=float(data["confidence"]),
            method=str(data["method"]),
        )


@dataclass(frozen=True)
class OODAssessment:
    """Out-of-distribution assessment combining energy and Mahalanobis scores (P2-19)."""

    is_ood: bool
    energy_score: float
    max_softmax_prob: float
    mahalanobis_distance: float
    combined_score: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_ood": self.is_ood,
            "energy_score": self.energy_score,
            "max_softmax_prob": self.max_softmax_prob,
            "mahalanobis_distance": self.mahalanobis_distance,
            "combined_score": self.combined_score,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OODAssessment:
        return cls(
            is_ood=bool(data["is_ood"]),
            energy_score=float(data["energy_score"]),
            max_softmax_prob=float(data["max_softmax_prob"]),
            mahalanobis_distance=float(data["mahalanobis_distance"]),
            combined_score=float(data["combined_score"]),
            threshold=float(data["threshold"]),
        )


@dataclass(frozen=True)
class ClassificationPrediction:
    """Calibrated 8-class classification prediction with OOD metadata (P2-16, P2-19)."""

    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    temperature: float
    ood: OODAssessment
    model_name: str
    model_version: str
    input_sha256: str
    schema_version: str = INTELLIGENCE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "probabilities": dict(self.probabilities),
            "confidence": self.confidence,
            "temperature": self.temperature,
            "ood": self.ood.to_dict(),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "input_sha256": self.input_sha256,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClassificationPrediction:
        raw_probs = data["probabilities"]
        return cls(
            predicted_class=str(data["predicted_class"]),
            probabilities={str(k): float(v) for k, v in raw_probs.items()},
            confidence=float(data["confidence"]),
            temperature=float(data["temperature"]),
            ood=OODAssessment.from_dict(data["ood"]),
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            input_sha256=str(data["input_sha256"]),
            schema_version=str(data.get("schema_version", INTELLIGENCE_SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class PosePrediction:
    """Humanoid pose, up-axis, and facing orientation prediction (P2-17)."""

    pose: str
    pose_confidence: float
    up_axis: str
    up_axis_confidence: float
    facing: str
    facing_confidence: float
    model_name: str
    model_version: str
    input_sha256: str
    schema_version: str = INTELLIGENCE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": self.pose,
            "pose_confidence": self.pose_confidence,
            "up_axis": self.up_axis,
            "up_axis_confidence": self.up_axis_confidence,
            "facing": self.facing,
            "facing_confidence": self.facing_confidence,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "input_sha256": self.input_sha256,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PosePrediction:
        return cls(
            pose=str(data["pose"]),
            pose_confidence=float(data["pose_confidence"]),
            up_axis=str(data["up_axis"]),
            up_axis_confidence=float(data["up_axis_confidence"]),
            facing=str(data["facing"]),
            facing_confidence=float(data["facing_confidence"]),
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            input_sha256=str(data["input_sha256"]),
            schema_version=str(data.get("schema_version", INTELLIGENCE_SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class LandmarkPredictionSet:
    """Canonical humanoid landmark predictions in world meters (P2-18)."""

    landmarks: list[LandmarkPoint]
    model_name: str
    model_version: str
    input_sha256: str
    schema_version: str = INTELLIGENCE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "landmarks": [pt.to_dict() for pt in self.landmarks],
            "model_name": self.model_name,
            "model_version": self.model_version,
            "input_sha256": self.input_sha256,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LandmarkPredictionSet:
        return cls(
            landmarks=[LandmarkPoint.from_dict(item) for item in data["landmarks"]],
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            input_sha256=str(data["input_sha256"]),
            schema_version=str(data.get("schema_version", INTELLIGENCE_SCHEMA_VERSION)),
        )
