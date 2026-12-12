"""Geometry, topology, curvature, and versioned Analysis Report package (P2-01 to P2-05)."""

from meshcore.analysis.curvature import (
    CurvatureDistribution,
    CurvatureMetrics,
    ScalarHistogram,
    analyze_curvature,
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

__all__ = [
    "ANALYSIS_PIPELINE_VERSION",
    "ANALYSIS_SCHEMA_VERSION",
    "AnalysisReport",
    "CurvatureDistribution",
    "CurvatureMetrics",
    "GeometryMetrics",
    "ScalarHistogram",
    "TopologyAdjacency",
    "TopologyMetrics",
    "analyze_curvature",
    "analyze_geometry",
    "analyze_mesh",
    "analyze_topology",
    "build_topology_adjacency",
]
