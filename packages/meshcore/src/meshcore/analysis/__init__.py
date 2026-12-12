"""Geometry, topology, curvature, and versioned Analysis Report package (P2-01 to P2-05)."""

from meshcore.analysis.curvature import (
    CurvatureDistribution,
    CurvatureMetrics,
    ScalarHistogram,
    VertexCurvatureFields,
    analyze_curvature,
    compute_vertex_curvatures,
)
from meshcore.analysis.geometry import GeometryMetrics, analyze_geometry
from meshcore.analysis.report import (
    ANALYSIS_PIPELINE_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    AnalysisReport,
    analyze_mesh,
)
from meshcore.analysis.topology import (
    TopologyAdjacency,
    TopologyMetrics,
    analyze_topology,
    build_topology_adjacency,
)
from meshcore.analysis.validation import (
    RUBRIC_VERSION,
    MeshIssue,
    ReadinessGrade,
    RigReadinessScore,
    ScoreDeduction,
    Severity,
    validate_mesh_analysis,
)

__all__ = [
    "ANALYSIS_PIPELINE_VERSION",
    "ANALYSIS_SCHEMA_VERSION",
    "RUBRIC_VERSION",
    "AnalysisReport",
    "CurvatureDistribution",
    "CurvatureMetrics",
    "GeometryMetrics",
    "MeshIssue",
    "ReadinessGrade",
    "RigReadinessScore",
    "ScalarHistogram",
    "ScoreDeduction",
    "Severity",
    "TopologyAdjacency",
    "TopologyMetrics",
    "VertexCurvatureFields",
    "analyze_curvature",
    "analyze_geometry",
    "analyze_mesh",
    "analyze_topology",
    "build_topology_adjacency",
    "compute_vertex_curvatures",
    "validate_mesh_analysis",
]
