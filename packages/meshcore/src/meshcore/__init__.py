"""Shared mesh core library (CanonicalMesh, parsers, serializers, geometry features)."""

from meshcore.analysis import (
    ANALYSIS_PIPELINE_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    AnalysisReport,
    CurvatureDistribution,
    CurvatureMetrics,
    GeometryMetrics,
    ScalarHistogram,
    TopologyAdjacency,
    TopologyMetrics,
    analyze_curvature,
    analyze_geometry,
    analyze_mesh,
    analyze_topology,
    build_topology_adjacency,
)

__version__ = "0.1.0"
SCHEMA_VERSION = "0.1.0"

__all__ = [
    "ANALYSIS_PIPELINE_VERSION",
    "ANALYSIS_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "AnalysisReport",
    "CurvatureDistribution",
    "CurvatureMetrics",
    "GeometryMetrics",
    "ScalarHistogram",
    "TopologyAdjacency",
    "TopologyMetrics",
    "__version__",
    "analyze_curvature",
    "analyze_geometry",
    "analyze_mesh",
    "analyze_topology",
    "build_topology_adjacency",
]
