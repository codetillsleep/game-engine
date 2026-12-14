"""GPU worker tests for M8 shadow mode, fallback safety, reweight, and GLB export."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pygltflib
import trimesh

from gpu_worker.tasks.rigging import (
    auto_rig_asset,
    export_rig_asset,
    reweight_rig,
    run_rigging_pipeline,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from rigcore import (
    H_CORE_TEMPLATE,
    BoneRecord,
    Rig,
    SparseSkinWeights,
    build_template_hierarchy_rig,
    compute_classical_skin_weights,
)


def _build_demo_humanoid_mesh() -> CanonicalMesh:
    parts: list[trimesh.Trimesh] = []

    def _box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        m = trimesh.creation.box(extents=extents).subdivide()
        m.apply_translation(center)
        parts.append(m)

    _box((0.30, 0.56, 0.18), (0.0, 1.20, 0.0))
    _box((0.20, 0.22, 0.20), (0.0, 1.61, 0.01))
    _box((0.64, 0.09, 0.09), (0.49, 1.42, 0.0))
    _box((0.64, 0.09, 0.09), (-0.49, 1.42, 0.0))
    _box((0.12, 0.92, 0.12), (0.10, 0.49, 0.0))
    _box((0.12, 0.92, 0.12), (-0.10, 0.49, 0.0))
    _box((0.12, 0.08, 0.22), (0.10, 0.04, 0.08))
    _box((0.12, 0.08, 0.22), (-0.10, 0.04, 0.08))

    combined = trimesh.util.concatenate(parts)
    verts = np.asarray(combined.vertices, dtype=np.float32)
    faces = np.asarray(combined.faces, dtype=np.int32)
    v_norm = np.asarray(combined.vertex_normals, dtype=np.float32)
    f_norm = np.asarray(combined.face_normals, dtype=np.float32)
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=np.arange(faces.shape[0], dtype=np.int32),
        vertex_normals=v_norm,
        face_normals=f_norm,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(source_format="glb", units="meters"),
    )
    mesh.meta.sha256 = compute_canonical_hash(mesh)
    return mesh


class _MemoryS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> dict[str, str]:
        del ContentType
        self.objects[(Bucket, Key)] = Body
        return {"Key": Key}


def test_shadow_mode_serves_classical_and_logs_model_comparison() -> None:
    mesh = _build_demo_humanoid_mesh()
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    learned_rig = build_template_hierarchy_rig(heads, tails, template="H-Core")
    learned_w = compute_classical_skin_weights(mesh.vertices, mesh.faces, learned_rig)

    def _predictor(_m: CanonicalMesh, _tmpl: Any) -> tuple[Rig, SparseSkinWeights, str]:
        return learned_rig, learned_w, "test-model-1.0.0"

    outcome = run_rigging_pipeline(
        mesh,
        template="H-Core",
        rollout_mode="shadow",
        model_predictor=_predictor,
    )
    assert outcome.served_path == "classical"
    assert outcome.classical.validation.passed is True
    assert outcome.comparison is not None
    assert outcome.comparison.model_version == "test-model-1.0.0"
    assert outcome.comparison.fallback_triggered is False
    assert outcome.comparison.joint_cd_j2j >= 0.0


def test_model_mode_serves_valid_model_or_falls_back_when_validators_fail() -> None:
    mesh = _build_demo_humanoid_mesh()
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    valid_rig = build_template_hierarchy_rig(heads, tails, template="H-Core")
    valid_w = compute_classical_skin_weights(mesh.vertices, mesh.faces, valid_rig)

    # Valid model path is served cleanly in 'model' mode
    ok_outcome = run_rigging_pipeline(
        mesh,
        rollout_mode="model",
        model_predictor=lambda _m, _t: (valid_rig, valid_w, "ok-v1"),
    )
    assert ok_outcome.served_path == "model"
    assert ok_outcome.comparison is not None
    assert ok_outcome.comparison.fallback_triggered is False

    # Broken model rig (unweighted vertices / zero weights) triggers automatic classical fallback
    bad_weights = SparseSkinWeights(
        indices=np.zeros((mesh.vertices.shape[0], 4), dtype=np.int32),
        weights=np.zeros((mesh.vertices.shape[0], 4), dtype=np.float32),
    )
    asymmetric_bones = [
        BoneRecord(
            id=b.id,
            name=b.name,
            parent=b.parent,
            head=(b.head[0] + 0.5, b.head[1], b.head[2]) if b.name == "hand_L" else b.head,
            tail=(b.tail[0] + 0.5, b.tail[1], b.tail[2]) if b.name == "hand_L" else b.tail,
            roll_deg=b.roll_deg,
            confidence=b.confidence,
        )
        for b in valid_rig.bones
    ]
    bad_rig = valid_rig.model_copy(update={"bones": asymmetric_bones})
    fb_outcome = run_rigging_pipeline(
        mesh,
        rollout_mode="model",
        model_predictor=lambda _m, _t: (bad_rig, bad_weights, "bad-v1"),
    )
    assert fb_outcome.served_path == "classical"
    assert fb_outcome.comparison is not None
    assert fb_outcome.comparison.model_validator_passed is False
    assert fb_outcome.comparison.fallback_triggered is True
    assert fb_outcome.comparison.fallback_reason is not None


def test_gpu_celery_tasks_auto_rig_reweight_and_export() -> None:
    from meshcore.serializers import serialize_canonical_bytes

    mesh = _build_demo_humanoid_mesh()
    npz_b, json_b = serialize_canonical_bytes(mesh)
    store = _MemoryS3()
    store.objects[("bucket", "org/asset/v1/canonical.npz")] = npz_b
    store.objects[("bucket", "org/asset/v1/canonical.json")] = json_b

    rig_res = auto_rig_asset.run(
        job_id="job-1",
        rig_id="rig-1",
        asset_id="asset-1",
        asset_version_id="v1",
        canonical_npz_key="org/asset/v1/canonical.npz",
        canonical_json_key="org/asset/v1/canonical.json",
        rollout_mode="classical",
        bucket="bucket",
        s3_client=store,
    )
    assert rig_res["served_path"] == "classical"
    assert rig_res["rig_bones"] == 24
    rig_json = store.objects[("bucket", rig_res["rig_json_key"])]

    import json

    parsed_rig = json.loads(rig_json.decode("utf-8"))
    rew_res = reweight_rig.run(
        job_id="job-2",
        rig_id="rig-1",
        canonical_npz_key="org/asset/v1/canonical.npz",
        canonical_json_key="org/asset/v1/canonical.json",
        rig_json=parsed_rig,
        smooth_iterations=2,
        mirror_direction="L_to_R",
        bucket="bucket",
        s3_client=store,
    )
    assert rew_res["validation"]["passed"] is True

    exp_res = export_rig_asset.run(
        job_id="job-3",
        rig_id="rig-1",
        canonical_npz_key="org/asset/v1/canonical.npz",
        canonical_json_key="org/asset/v1/canonical.json",
        rig_json=parsed_rig,
        target="unity",
        bucket="bucket",
        s3_client=store,
    )
    glb_bytes = store.objects[("bucket", exp_res["export_key"])]
    assert glb_bytes[:4] == b"glTF"
    loaded = pygltflib.GLTF2.load_from_bytes(glb_bytes)
    assert len(loaded.skins) == 1


def test_cluster_proxy_mesh_caps_vertices_and_maps_weights_back() -> None:
    from gpu_worker.tasks.rigging import _cluster_proxy_mesh_for_skin_inference

    box = trimesh.creation.box(extents=[1.2, 1.8, 0.4]).subdivide().subdivide().subdivide()
    verts = np.asarray(box.vertices, dtype=np.float32)
    faces = np.asarray(box.faces, dtype=np.int32)
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=np.arange(faces.shape[0], dtype=np.int32),
        vertex_normals=np.asarray(box.vertex_normals, dtype=np.float32),
        face_normals=np.asarray(box.face_normals, dtype=np.float32),
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(source_format="glb", units="meters"),
    )
    mesh.meta.sha256 = compute_canonical_hash(mesh)
    assert int(mesh.vertices.shape[0]) > 150

    proxy, inv_map = _cluster_proxy_mesh_for_skin_inference(mesh, max_verts=150)
    assert int(proxy.vertices.shape[0]) <= 150
    assert int(proxy.faces.shape[0]) >= 4
    assert inv_map.shape == (int(mesh.vertices.shape[0]),)
    assert int(inv_map.max()) < int(proxy.vertices.shape[0])
    proxy_w = np.ones((int(proxy.vertices.shape[0]), 24), dtype=np.float32) / 24.0
    projected = proxy_w[inv_map]
    assert projected.shape == (int(mesh.vertices.shape[0]), 24)
    assert np.allclose(np.sum(projected, axis=1), 1.0, atol=1e-5)


def test_snap_out_of_bounds_joints_pulls_only_outside_joints_inside_aabb() -> None:
    from gpu_worker.tasks.rigging import _snap_out_of_bounds_joints_to_volume

    mesh = _build_demo_humanoid_mesh()
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    hand_idx = list(H_CORE_TEMPLATE.bone_names).index("hand_L")
    lower_idx = list(H_CORE_TEMPLATE.bone_names).index("lower_arm_L")
    # Push hand_L head outside the mesh AABB while leaving other joints unchanged.
    heads[hand_idx, 0] = 2.5
    tails[hand_idx, 0] = 2.6
    tails[lower_idx] = heads[hand_idx]
    rig = build_template_hierarchy_rig(heads, tails, template="H-Core")

    snapped = _snap_out_of_bounds_joints_to_volume(rig, mesh.vertices)
    vmin = np.min(mesh.vertices.astype(np.float64), axis=0)
    vmax = np.max(mesh.vertices.astype(np.float64), axis=0)
    snapped_hand = np.asarray(snapped.bones[hand_idx].head, dtype=np.float64)
    assert bool(np.all(snapped_hand >= vmin) and np.all(snapped_hand <= vmax))
    # Coincident parent tail stays synced with snapped child head.
    assert np.allclose(snapped.bones[lower_idx].tail, snapped_hand, atol=1e-6)
    # In-bounds hips joint stays identical.
    assert np.allclose(snapped.bones[0].head, rig.bones[0].head, atol=1e-6)
