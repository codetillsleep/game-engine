"""Mesh issue detection and 0-100 rig-readiness scoring rubric (P2-06)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from meshcore.analysis.curvature import CurvatureMetrics
from meshcore.analysis.geometry import GeometryMetrics
from meshcore.analysis.topology import TopologyAdjacency, TopologyMetrics
from meshcore.canonical import CanonicalMesh

RUBRIC_VERSION = "1.0.0"

Severity = Literal["error", "warn", "info"]
ReadinessGrade = Literal["ready", "needs_repair", "blocked"]

_MAX_AFFECTED_INDICES = 256


@dataclass(frozen=True)
class MeshIssue:
    """Structured geometry/topology defect detected during mesh analysis."""

    code: str
    severity: Severity
    message: str
    count: int
    repair_op: str | None = None
    affected_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize MeshIssue to JSON-compatible dict."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
            "repair_op": self.repair_op,
            "affected_indices": self.affected_indices,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeshIssue:
        """Reconstruct MeshIssue from JSON dict."""
        sev_raw = str(data["severity"])
        severity: Severity = (
            "error" if sev_raw == "error" else ("warn" if sev_raw == "warn" else "info")
        )
        repair_raw = data.get("repair_op")
        return cls(
            code=str(data["code"]),
            severity=severity,
            message=str(data["message"]),
            count=int(data.get("count", 0)),
            repair_op=str(repair_raw) if repair_raw is not None else None,
            affected_indices=[int(i) for i in data.get("affected_indices", [])],
        )


@dataclass(frozen=True)
class ScoreDeduction:
    """Single point deduction entry from the rig-readiness scoring rubric."""

    code: str
    severity: Severity
    points: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "points": self.points,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreDeduction:
        sev_raw = str(data["severity"])
        severity: Severity = (
            "error" if sev_raw == "error" else ("warn" if sev_raw == "warn" else "info")
        )
        return cls(
            code=str(data["code"]),
            severity=severity,
            points=int(data["points"]),
            reason=str(data["reason"]),
        )


@dataclass(frozen=True)
class RigReadinessScore:
    """Deterministic 0-100 rig-readiness score and rubric breakdown (P2-06)."""

    score: int
    grade: ReadinessGrade
    rubric_version: str = RUBRIC_VERSION
    deductions: list[ScoreDeduction] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "grade": self.grade,
            "rubric_version": self.rubric_version,
            "deductions": [d.to_dict() for d in self.deductions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RigReadinessScore:
        grade_raw = str(data["grade"])
        grade: ReadinessGrade = (
            "ready"
            if grade_raw == "ready"
            else ("needs_repair" if grade_raw == "needs_repair" else "blocked")
        )
        return cls(
            score=int(data["score"]),
            grade=grade,
            rubric_version=str(data.get("rubric_version", RUBRIC_VERSION)),
            deductions=[ScoreDeduction.from_dict(d) for d in data.get("deductions", [])],
        )


def _degenerate_vertex_sample(mesh: CanonicalMesh) -> list[int]:
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces
    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    cross = np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    repeated = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    )
    bad_faces = faces[repeated | (areas <= 1e-12)]
    if bad_faces.size == 0:
        return []
    unique = np.unique(bad_faces.reshape(-1))
    return [int(v) for v in unique[:_MAX_AFFECTED_INDICES]]


def _loose_part_vertex_sample(adjacency: TopologyAdjacency) -> list[int]:
    if adjacency.connected_components <= 1 or adjacency.face_components.size == 0:
        return []
    counts = np.bincount(adjacency.face_components)
    main_comp = int(np.argmax(counts))
    loose = np.flatnonzero(
        (adjacency.vertex_components >= 0) & (adjacency.vertex_components != main_comp)
    )
    return [int(v) for v in loose[:_MAX_AFFECTED_INDICES]]


def _unreferenced_vertex_sample(mesh: CanonicalMesh) -> list[int]:
    n_verts = int(mesh.vertices.shape[0])
    referenced = np.zeros((n_verts,), dtype=bool)
    referenced[mesh.faces.reshape(-1)] = True
    unref = np.flatnonzero(~referenced)
    return [int(v) for v in unref[:_MAX_AFFECTED_INDICES]]


def _non_manifold_edge_vertex_sample(adjacency: TopologyAdjacency) -> list[int]:
    bad_edges = adjacency.unique_edges[adjacency.edge_face_counts > 2]
    if bad_edges.size == 0:
        return []
    unique = np.unique(bad_edges.reshape(-1))
    return [int(v) for v in unique[:_MAX_AFFECTED_INDICES]]


def validate_mesh_analysis(
    mesh: CanonicalMesh,
    topology: TopologyMetrics,
    adjacency: TopologyAdjacency,
    geometry: GeometryMetrics,
    curvature: CurvatureMetrics,
) -> tuple[list[MeshIssue], RigReadinessScore]:
    """Evaluate validation issues and 0-100 rig-readiness score per docs/rig-readiness-rubric.md."""
    issues: list[MeshIssue] = []
    deductions: list[ScoreDeduction] = []

    def add_issue(
        *,
        code: str,
        severity: Severity,
        message: str,
        count: int,
        points: int,
        repair_op: str | None = None,
        affected: list[int] | None = None,
    ) -> None:
        issues.append(
            MeshIssue(
                code=code,
                severity=severity,
                message=message,
                count=count,
                repair_op=repair_op,
                affected_indices=(affected or [])[:_MAX_AFFECTED_INDICES],
            )
        )
        if points > 0:
            deductions.append(
                ScoreDeduction(code=code, severity=severity, points=points, reason=message)
            )

    if topology.non_manifold_edge_count > 0:
        add_issue(
            code="NON_MANIFOLD_EDGES",
            severity="error",
            message=f"{topology.non_manifold_edge_count} non-manifold edge(s) shared by >2 faces.",
            count=topology.non_manifold_edge_count,
            points=25,
            repair_op="split_non_manifold",
            affected=_non_manifold_edge_vertex_sample(adjacency),
        )

    if topology.non_manifold_vertex_count > 0:
        add_issue(
            code="NON_MANIFOLD_VERTICES",
            severity="error",
            message=(
                f"{topology.non_manifold_vertex_count} non-manifold vertex/pinch fan(s) detected."
            ),
            count=topology.non_manifold_vertex_count,
            points=20,
            repair_op="split_non_manifold",
        )

    if topology.inconsistent_winding_edge_count > 0:
        add_issue(
            code="INCONSISTENT_WINDING",
            severity="error",
            message=(
                f"{topology.inconsistent_winding_edge_count} edge(s) have conflicting face winding."
            ),
            count=topology.inconsistent_winding_edge_count,
            points=20,
            repair_op="fix_winding",
        )

    if topology.has_inverted_winding:
        add_issue(
            code="INVERTED_WINDING",
            severity="error",
            message="Closed shell normals point inward (negative signed volume).",
            count=1,
            points=15,
            repair_op="fix_winding",
        )

    if topology.degenerate_face_count > 0:
        add_issue(
            code="DEGENERATE_FACES",
            severity="error",
            message=f"{topology.degenerate_face_count} zero-area or degenerate triangle(s).",
            count=topology.degenerate_face_count,
            points=15,
            repair_op="drop_degenerate",
            affected=_degenerate_vertex_sample(mesh),
        )

    if topology.boundary_edge_count > 0:
        add_issue(
            code="OPEN_BOUNDARIES",
            severity="warn",
            message=(
                f"{topology.boundary_edge_count} boundary edge(s) across "
                f"{topology.boundary_loop_count} open loop(s)."
            ),
            count=topology.boundary_edge_count,
            points=10,
            repair_op="fill_small_holes",
            affected=sorted(adjacency.boundary_vertices)[:_MAX_AFFECTED_INDICES],
        )

    if topology.duplicate_vertex_count > 0:
        add_issue(
            code="DUPLICATE_VERTICES",
            severity="warn",
            message=f"{topology.duplicate_vertex_count} coincident/duplicate vertex position(s).",
            count=topology.duplicate_vertex_count,
            points=10,
            repair_op="merge_duplicates",
        )

    if topology.connected_components > 1:
        add_issue(
            code="LOOSE_PARTS",
            severity="warn",
            message=f"Mesh is split into {topology.connected_components} disconnected shells.",
            count=topology.connected_components - 1,
            points=10,
            repair_op="drop_loose_parts",
            affected=_loose_part_vertex_sample(adjacency),
        )

    non_unit = curvature.non_unit_vertex_normals + curvature.non_unit_face_normals
    if non_unit > 0:
        add_issue(
            code="NON_UNIT_NORMALS",
            severity="warn",
            message=f"{non_unit} non-unit stored vertex/face normal(s) detected.",
            count=non_unit,
            points=5,
            repair_op="fix_winding",
        )

    if geometry.symmetry_score < 0.70:
        add_issue(
            code="LOW_SYMMETRY",
            severity="warn",
            message=f"Low bilateral symmetry score ({geometry.symmetry_score:.2f} < 0.70).",
            count=1,
            points=5,
        )

    if geometry.bbox_diagonal < 0.05 or geometry.bbox_diagonal > 20.0:
        add_issue(
            code="EXTREME_SCALE",
            severity="warn",
            message=f"Bounding box diagonal ({geometry.bbox_diagonal:.3f} m) outside [0.05, 20.0].",
            count=1,
            points=5,
        )

    if topology.unreferenced_vertex_count > 0:
        add_issue(
            code="UNREFERENCED_VERTICES",
            severity="info",
            message=f"{topology.unreferenced_vertex_count} unreferenced vertex/vertices.",
            count=topology.unreferenced_vertex_count,
            points=0,
            repair_op="merge_duplicates",
            affected=_unreferenced_vertex_sample(mesh),
        )

    if topology.face_count > 200_000:
        add_issue(
            code="HIGH_POLY_BUDGET",
            severity="info",
            message=f"High triangle count ({topology.face_count:,}); decimation recommended.",
            count=topology.face_count,
            points=0,
        )

    if mesh.skeleton is not None:
        add_issue(
            code="EXISTING_SKELETON",
            severity="info",
            message="Asset carries an existing skeleton (read-only).",
            count=len(mesh.skeleton.bone_names),
            points=0,
        )

    raw_score = 100 - sum(d.points for d in deductions)
    score = max(0, min(100, raw_score))
    has_error = any(issue.severity == "error" for issue in issues)
    if score < 50 or (has_error and score < 70):
        grade: ReadinessGrade = "blocked"
    elif score < 85 or has_error:
        grade = "needs_repair"
    else:
        grade = "ready"

    return issues, RigReadinessScore(
        score=score,
        grade=grade,
        rubric_version=RUBRIC_VERSION,
        deductions=deductions,
    )
