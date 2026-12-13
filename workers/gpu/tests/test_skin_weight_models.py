"""Tests for P3-12 MeshGraphSkinWeightNet & PointMLPSkinBaseline models."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch
import trimesh

from gpu_worker.models import (
    MeshGraphSkinWeightNet,
    PointMLPSkinBaseline,
    load_verified_safetensors,
    save_verified_safetensors,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import apply_affine_points, build_mesh_graph
from meshcore.parsers import SupportedFormat
from rigcore.templates.humanoid import H_CORE_TEMPLATE

GPU_MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "gpu_worker" / "models"


def _sample_canonical_humanoid() -> CanonicalMesh:
    body = trimesh.creation.box(extents=[0.35, 1.5, 0.2]).subdivide()
    body.apply_translation([0.0, 0.85, 0.0])
    verts = np.asarray(body.vertices, dtype=np.float32)
    faces = np.asarray(body.faces, dtype=np.int32)
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=np.arange(faces.shape[0], dtype=np.int32),
        vertex_normals=np.asarray(body.vertex_normals, dtype=np.float32),
        face_normals=np.asarray(body.face_normals, dtype=np.float32),
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(
            source_format=SupportedFormat.GLB.value,
            units="meters",
            sha256="",
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            topology_stats={"vertex_count": int(verts.shape[0]), "face_count": int(faces.shape[0])},
        ),
    )
    mesh.meta.sha256 = compute_canonical_hash(mesh)
    return mesh


def test_mesh_graph_skin_weight_net_forward_and_safetensors_roundtrip(tmp_path: Path) -> None:
    canon = _sample_canonical_humanoid()
    graph = build_mesh_graph(canon, knn_k=6, seed=0)

    heads_w = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails_w = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    heads_n = apply_affine_points(heads_w, graph.forward_transform).astype(np.float32)
    tails_n = apply_affine_points(tails_w, graph.forward_transform).astype(np.float32)

    name_to_idx = {s.name: idx for idx, s in enumerate(H_CORE_TEMPLATE.specs)}
    parents = [-1 if s.parent is None else name_to_idx[s.parent] for s in H_CORE_TEMPLATE.specs]

    node_t = torch.from_numpy(graph.node_features).float()
    edge_idx_t = torch.from_numpy(graph.edge_index).long()
    edge_feat_t = torch.from_numpy(graph.edge_features).float()
    heads_t = torch.from_numpy(heads_n).float()
    tails_t = torch.from_numpy(tails_n).float()
    parents_t = torch.tensor(parents, dtype=torch.long)

    models = [
        (
            "mesh_graph_gnn",
            MeshGraphSkinWeightNet(num_bones=24, d_model=64, num_gnn_layers=2, nhead=4),
        ),
        (
            "point_mlp_baseline",
            PointMLPSkinBaseline(num_bones=24, d_model=64),
        ),
    ]
    n_verts = int(node_t.shape[0])

    for name, model in models:
        model.eval()
        with torch.no_grad():
            weights, logits = model(node_t, edge_idx_t, edge_feat_t, heads_t, tails_t, parents_t)

        assert weights.shape == (n_verts, 24)
        assert logits.shape == (n_verts, 24)
        assert torch.isfinite(weights).all()
        assert torch.all(weights >= 0.0)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(n_verts), atol=1e-5)

        ckpt_path = tmp_path / f"{name}.safetensors"
        digest = save_verified_safetensors(model.state_dict(), ckpt_path, metadata={"model": name})
        loaded = load_verified_safetensors(ckpt_path, expected_sha256=digest)

        reloaded = (
            MeshGraphSkinWeightNet(num_bones=24, d_model=64, num_gnn_layers=2, nhead=4)
            if name == "mesh_graph_gnn"
            else PointMLPSkinBaseline(num_bones=24, d_model=64)
        )
        reloaded.load_state_dict(loaded)
        reloaded.eval()
        with torch.no_grad():
            w2, l2 = reloaded(node_t, edge_idx_t, edge_feat_t, heads_t, tails_t, parents_t)
        assert torch.allclose(w2, weights, atol=1e-5)
        assert torch.allclose(l2, logits, atol=1e-5)


def test_no_ml_imports_in_skin_weights_module() -> None:
    source = (GPU_MODELS_DIR / "skin_weights.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "ml" and not alias.name.startswith("ml.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "ml" and not node.module.startswith("ml.")
