"""Unit tests for CanonicalMesh, normalization, parsers, and preview/thumbnail export."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    UNSIGNED_SHORT,
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Attributes,
    Buffer,
    BufferView,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Skin,
)

from meshcore.canonical import CanonicalMesh, compute_canonical_hash, source_bbox
from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from meshcore.serializers import (
    deserialize_canonical_bytes,
    export_preview_glb,
    load_canonical_mesh,
    render_thumbnail_webp,
    save_canonical_mesh,
    serialize_canonical_bytes,
)


def _make_rigged_glb() -> bytes:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        dtype="<f4",
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype="<u2")
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype="<f4")
    colors = np.array(
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]], dtype="<u1"
    )
    joints = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype="<u2")
    weights = np.array(
        [
            [0.75, 0.25, 0.0, 0.0],
            [0.75, 0.25, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    ibms = np.stack([np.eye(4, dtype="<f4"), np.eye(4, dtype="<f4")], axis=0)
    times = np.array([0.0, 1.0], dtype="<f4")
    rots = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.1, 0.0, 0.994987]], dtype="<f4")

    chunks = [
        verts.tobytes(),
        faces.tobytes(),
        uvs.tobytes(),
        colors.tobytes(),
        joints.tobytes(),
        weights.tobytes(),
        ibms.tobytes(),
        times.tobytes(),
        rots.tobytes(),
    ]
    offsets: list[int] = []
    cur = 0
    for c in chunks:
        offsets.append(cur)
        cur += len(c)
    blob = b"".join(chunks)

    gltf = GLTF2(
        asset=Asset(version="2.0"),
        scene=0,
        scenes=[Scene(nodes=[0, 1])],
        nodes=[
            Node(name="Body", mesh=0, skin=0),
            Node(name="hips", children=[2]),
            Node(name="spine"),
        ],
        meshes=[
            Mesh(
                primitives=[
                    Primitive(
                        attributes=Attributes(
                            POSITION=0,
                            TEXCOORD_0=2,
                            COLOR_0=3,
                            JOINTS_0=4,
                            WEIGHTS_0=5,
                        ),
                        indices=1,
                        material=0,
                    )
                ]
            )
        ],
        materials=[
            Material(
                name="HeroArmor",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorFactor=[0.2, 0.4, 0.9, 1.0],
                    metallicFactor=0.7,
                    roughnessFactor=0.3,
                ),
            )
        ],
        skins=[Skin(joints=[1, 2], inverseBindMatrices=6)],
        animations=[
            Animation(
                name="WalkCycle",
                samplers=[AnimationSampler(input=7, output=8)],
                channels=[
                    AnimationChannel(
                        sampler=0, target=AnimationChannelTarget(node=2, path="rotation")
                    )
                ],
            )
        ],
        bufferViews=[
            BufferView(
                buffer=0, byteOffset=offsets[0], byteLength=len(chunks[0]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0,
                byteOffset=offsets[1],
                byteLength=len(chunks[1]),
                target=ELEMENT_ARRAY_BUFFER,
            ),
            BufferView(
                buffer=0, byteOffset=offsets[2], byteLength=len(chunks[2]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0, byteOffset=offsets[3], byteLength=len(chunks[3]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0, byteOffset=offsets[4], byteLength=len(chunks[4]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0, byteOffset=offsets[5], byteLength=len(chunks[5]), target=ARRAY_BUFFER
            ),
            BufferView(buffer=0, byteOffset=offsets[6], byteLength=len(chunks[6])),
            BufferView(buffer=0, byteOffset=offsets[7], byteLength=len(chunks[7])),
            BufferView(buffer=0, byteOffset=offsets[8], byteLength=len(chunks[8])),
        ],
        accessors=[
            Accessor(bufferView=0, componentType=FLOAT, count=4, type="VEC3"),
            Accessor(bufferView=1, componentType=UNSIGNED_SHORT, count=6, type="SCALAR"),
            Accessor(bufferView=2, componentType=FLOAT, count=4, type="VEC2"),
            Accessor(bufferView=3, componentType=5121, count=4, type="VEC4"),
            Accessor(
                bufferView=4, componentType=FLOAT if False else UNSIGNED_SHORT, count=4, type="VEC4"
            ),
            Accessor(bufferView=5, componentType=FLOAT, count=4, type="VEC4"),
            Accessor(bufferView=6, componentType=FLOAT, count=2, type="MAT4"),
            Accessor(bufferView=7, componentType=FLOAT, count=2, type="SCALAR"),
            Accessor(bufferView=8, componentType=FLOAT, count=2, type="VEC4"),
        ],
        buffers=[Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(blob)
    return b"".join(gltf.save_to_bytes())


def test_canonical_hash_serialization_and_bbox_roundtrip(tmp_path: Path) -> None:
    # Quad + triangle in cm with +Z up -> normalized to meters +Y up
    obj_bytes = (
        b"mtllib test.mtl\n"
        b"usemtl HeroMat\n"
        b"v 0.0 0.0 0.0 1.0 0.0 0.0\n"
        b"v 100.0 0.0 0.0 0.0 1.0 0.0\n"
        b"v 100.0 200.0 0.0 0.0 0.0 1.0\n"
        b"v 0.0 200.0 50.0 1.0 1.0 1.0\n"
        b"vt 0.0 0.0\nvt 1.0 0.0\nvt 1.0 1.0\nvt 0.0 1.0\n"
        b"f 1/1 2/2 3/3 4/4\n"
    )
    mtl_bytes = b"newmtl HeroMat\nKd 0.6 0.3 0.1\nNs 500\nmap_Kd albedo.png\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hero.obj", obj_bytes)
        zf.writestr("test.mtl", mtl_bytes)

    mesh = parse_mesh_bytes(
        buf.getvalue(),
        source_format=SupportedFormat.ZIP,
        source_units="cm",
        source_up="+Z",
    )
    assert isinstance(mesh, CanonicalMesh)
    # 1 quad splits into 2 triangles both pointing to polygon 0
    assert mesh.faces.shape == (2, 3)
    assert mesh.face_to_polygon.tolist() == [0, 0]
    assert mesh.vertex_colors is not None and mesh.vertex_colors.dtype == np.uint8
    assert mesh.uv is not None and mesh.loop_to_vertex is not None
    assert mesh.materials[0].name == "HeroMat"
    assert mesh.materials[0].base_color_texture == "albedo.png"

    # Canonical units: +Z (0..50 cm) becomes +Y (0..0.5 m)
    assert np.isclose(mesh.meta.bbox_max[1], 0.5, atol=1e-5)

    # Round-trip source bbox within 1e-5 relative error
    src_min, src_max = source_bbox(mesh)
    expected_min = np.array([0.0, -200.0, 0.0])  # Wait: check exact source coordinates!
    _ = expected_min
    assert np.allclose(src_min, [0.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(src_max, [100.0, 200.0, 50.0], rtol=1e-5, atol=1e-4)

    # NPZ + JSON round-trip and SHA-256 verification
    save_canonical_mesh(mesh, tmp_path)
    loaded = load_canonical_mesh(tmp_path)
    assert loaded.meta.sha256 == compute_canonical_hash(loaded)
    assert loaded.meta.sha256 == mesh.meta.sha256

    # Tampered NPZ fails SHA-256 check
    npz_bytes, json_bytes = serialize_canonical_bytes(mesh)
    sidecar = json.loads(json_bytes.decode("utf-8"))
    sidecar["meta"]["sha256"] = "0" * 64
    try:
        deserialize_canonical_bytes(npz_bytes, json.dumps(sidecar).encode("utf-8"))
    except ValueError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("Expected checksum mismatch ValueError")


def test_glb_extracts_materials_colors_uvs_skeleton_and_renders_previews() -> None:
    glb_bytes = _make_rigged_glb()
    mesh = parse_mesh_bytes(glb_bytes, source_format=SupportedFormat.GLB)

    assert mesh.materials[0].name == "HeroArmor"
    assert abs(mesh.materials[0].metallic_factor - 0.7) < 1e-5
    assert mesh.vertex_colors is not None
    assert mesh.uv is not None
    assert mesh.meta.has_skeleton is True
    assert mesh.meta.has_animation is True
    assert mesh.meta.animation_names == ["WalkCycle"]
    assert mesh.skeleton is not None
    assert mesh.skeleton.bone_names == ["hips", "spine"]
    assert mesh.skeleton.bone_parents.tolist() == [-1, 0]

    # Preview GLB parses cleanly back
    preview_bytes = export_preview_glb(mesh)
    assert struct.unpack("<I", preview_bytes[:4])[0] == 0x46546C67
    re_parsed = parse_mesh_bytes(preview_bytes, source_format=SupportedFormat.GLB)
    assert re_parsed.faces.shape == mesh.faces.shape

    # 512px WebP thumbnail
    thumb_bytes = render_thumbnail_webp(mesh, size=512)
    with Image.open(io.BytesIO(thumb_bytes)) as img:
        assert img.format == "WEBP"
        assert img.size == (512, 512)
