"""Versioned Analysis Report JSON contract and entrypoint (P2-05)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from meshcore.analysis.curvature import CurvatureMetrics, analyze_curvature
from meshcore.analysis.geometry import GeometryMetrics, analyze_geometry
from meshcore.analysis.topology import TopologyMetrics, analyze_topology
from meshcore.analysis.validation import MeshIssue, RigReadinessScore, validate_mesh_analysis
from meshcore.canonical import CanonicalMesh, compute_canonical_hash

ANALYSIS_SCHEMA_VERSION = "1.1.0"
ANALYSIS_PIPELINE_VERSION = "0.2.0"


@dataclass(frozen=True)
class AnalysisReport:
    """Versioned geometry, topology, curvature, and validation report for a CanonicalMesh."""

    schema_version: str
    pipeline_version: str
    input_sha256: str
    analyzed_at: str
    compute_time_ms: int
    topology: TopologyMetrics
    geometry: GeometryMetrics
    curvature: CurvatureMetrics
    issues: list[MeshIssue]
    rig_readiness: RigReadinessScore

    def to_dict(self) -> dict[str, Any]:
        """Serialize AnalysisReport to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "pipeline_version": self.pipeline_version,
            "input_sha256": self.input_sha256,
            "analyzed_at": self.analyzed_at,
            "compute_time_ms": self.compute_time_ms,
            "topology": self.topology.to_dict(),
            "geometry": self.geometry.to_dict(),
            "curvature": self.curvature.to_dict(),
            "issues": [issue.to_dict() for issue in self.issues],
            "rig_readiness": self.rig_readiness.to_dict(),
        }

    def to_json(self) -> str:
        """Serialize AnalysisReport to formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnalysisReport:
        """Reconstruct AnalysisReport from a parsed JSON dictionary."""
        issues_raw = data.get("issues", [])
        readiness_raw = data.get("rig_readiness")
        rig_readiness = (
            RigReadinessScore.from_dict(readiness_raw)
            if isinstance(readiness_raw, dict)
            else RigReadinessScore(score=100, grade="ready")
        )
        return cls(
            schema_version=str(data["schema_version"]),
            pipeline_version=str(data["pipeline_version"]),
            input_sha256=str(data["input_sha256"]),
            analyzed_at=str(data["analyzed_at"]),
            compute_time_ms=int(data["compute_time_ms"]),
            topology=TopologyMetrics.from_dict(data["topology"]),
            geometry=GeometryMetrics.from_dict(data["geometry"]),
            curvature=CurvatureMetrics.from_dict(data["curvature"]),
            issues=[MeshIssue.from_dict(item) for item in issues_raw],
            rig_readiness=rig_readiness,
        )

    @classmethod
    def from_json(cls, raw: str) -> AnalysisReport:
        """Deserialize AnalysisReport from JSON text."""
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("AnalysisReport JSON must decode to an object.")
        return cls.from_dict(parsed)


def analyze_mesh(
    mesh: CanonicalMesh,
    *,
    pipeline_version: str = ANALYSIS_PIPELINE_VERSION,
) -> AnalysisReport:
    """Run full topology, geometry, and float64 curvature analysis on a CanonicalMesh."""
    start_ns = time.perf_counter_ns()
    input_sha256 = mesh.meta.sha256 or compute_canonical_hash(mesh)
    topology, adjacency = analyze_topology(mesh)
    geometry = analyze_geometry(mesh, is_watertight=topology.is_watertight)
    curvature = analyze_curvature(mesh, boundary_vertices=adjacency.boundary_vertices)
    issues, rig_readiness = validate_mesh_analysis(mesh, topology, adjacency, geometry, curvature)
    elapsed_ms = max(0, (time.perf_counter_ns() - start_ns) // 1_000_000)

    return AnalysisReport(
        schema_version=ANALYSIS_SCHEMA_VERSION,
        pipeline_version=pipeline_version,
        input_sha256=input_sha256,
        analyzed_at=datetime.now(UTC).isoformat(),
        compute_time_ms=int(elapsed_ms),
        topology=topology,
        geometry=geometry,
        curvature=curvature,
        issues=issues,
        rig_readiness=rig_readiness,
    )
