"""Procedural generator for the Phase 1 M4 conformance corpus (P1-18).

Creates >= 20 valid files per format (glb, gltf, obj, fbx, ply, stl) plus
malformed/ and hostile/ fixtures under tests/conformance_corpus/.
"""

from __future__ import annotations

import base64
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import trimesh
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

CORPUS_ROOT = Path(__file__).resolve().parent


def _sample_trimesh(idx: int) -> trimesh.Trimesh:
    kind = idx % 5
    scale = 0.5 + 0.15 * (idx % 7)
    if kind == 0:
        tm = trimesh.creation.box(extents=(scale, scale * 1.6, scale * 0.7))
    elif kind == 1:
        tm = trimesh.creation.icosphere(subdivisions=1 + (idx % 2), radius=scale * 0.5)
    elif kind == 2:
        tm = trimesh.creation.cylinder(radius=scale * 0.35, height=scale * 1.5, sections=10)
    elif kind == 3:
        tm = trimesh.creation.cone(radius=scale * 0.45, height=scale * 1.2, sections=10)
    else:
        tm = trimesh.creation.capsule(radius=scale * 0.25, height=scale * 1.1, count=(6, 6))
    tm.apply_translation((0.05 * (idx % 3), 0.1 * (idx % 4), 0.0))
    return tm


def _make_rigged_gltf_bytes(*, binary: bool, idx: int) -> bytes:
    verts = np.array(
        [
            [-0.2, 0.0, -0.1],
            [0.2, 0.0, -0.1],
            [0.2, 0.8 + 0.05 * idx, 0.1],
            [-0.2, 0.8 + 0.05 * idx, 0.1],
            [0.0, 1.4, 0.0],
        ],
        dtype="<f4",
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [0, 3, 4]], dtype="<u2")
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 1]], dtype="<f4")
    joints = np.array(
        [[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        dtype="<u2",
    )
    weights = np.array(
        [
            [0.8, 0.2, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    ibms = np.stack([np.eye(4, dtype="<f4"), np.eye(4, dtype="<f4")], axis=0)
    times = np.array([0.0, 1.0], dtype="<f4")
    rots = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.1, 0.0, 0.994987]], dtype="<f4")

    parts = [
        verts.tobytes(),
        faces.tobytes(),
        uvs.tobytes(),
        joints.tobytes(),
        weights.tobytes(),
        ibms.tobytes(),
        times.tobytes(),
        rots.tobytes(),
    ]
    offsets: list[int] = []
    pos = 0
    for chunk in parts:
        offsets.append(pos)
        pos += len(chunk)
    blob = b"".join(parts)

    gltf = GLTF2(
        asset=Asset(version="2.0", generator="ai3d-conformance"),
        scene=0,
        scenes=[Scene(nodes=[0, 1])],
        nodes=[
            Node(name="MeshNode", mesh=0, skin=0),
            Node(name="hips", children=[2]),
            Node(name="spine", translation=[0.0, 0.7, 0.0]),
        ],
        meshes=[
            Mesh(
                name="CharacterMesh",
                primitives=[
                    Primitive(
                        attributes=Attributes(
                            POSITION=0,
                            TEXCOORD_0=2,
                            JOINTS_0=3,
                            WEIGHTS_0=4,
                        ),
                        indices=1,
                        material=0,
                    )
                ],
            )
        ],
        materials=[
            Material(
                name="SkinMat",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorFactor=[0.75, 0.55, 0.45, 1.0],
                    metallicFactor=0.1,
                    roughnessFactor=0.6,
                ),
            )
        ],
        skins=[Skin(joints=[1, 2], inverseBindMatrices=5)],
        animations=[
            Animation(
                name="IdleWave",
                samplers=[AnimationSampler(input=6, output=7)],
                channels=[
                    AnimationChannel(
                        sampler=0,
                        target=AnimationChannelTarget(node=2, path="rotation"),
                    )
                ],
            )
        ],
        bufferViews=[
            BufferView(
                buffer=0, byteOffset=offsets[0], byteLength=len(parts[0]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0,
                byteOffset=offsets[1],
                byteLength=len(parts[1]),
                target=ELEMENT_ARRAY_BUFFER,
            ),
            BufferView(
                buffer=0, byteOffset=offsets[2], byteLength=len(parts[2]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0, byteOffset=offsets[3], byteLength=len(parts[3]), target=ARRAY_BUFFER
            ),
            BufferView(
                buffer=0, byteOffset=offsets[4], byteLength=len(parts[4]), target=ARRAY_BUFFER
            ),
            BufferView(buffer=0, byteOffset=offsets[5], byteLength=len(parts[5])),
            BufferView(buffer=0, byteOffset=offsets[6], byteLength=len(parts[6])),
            BufferView(buffer=0, byteOffset=offsets[7], byteLength=len(parts[7])),
        ],
        accessors=[
            Accessor(
                bufferView=0,
                componentType=FLOAT,
                count=len(verts),
                type="VEC3",
                min=verts.min(axis=0).tolist(),
                max=verts.max(axis=0).tolist(),
            ),
            Accessor(bufferView=1, componentType=UNSIGNED_SHORT, count=faces.size, type="SCALAR"),
            Accessor(bufferView=2, componentType=FLOAT, count=len(uvs), type="VEC2"),
            Accessor(bufferView=3, componentType=UNSIGNED_SHORT, count=len(joints), type="VEC4"),
            Accessor(bufferView=4, componentType=FLOAT, count=len(weights), type="VEC4"),
            Accessor(bufferView=5, componentType=FLOAT, count=2, type="MAT4"),
            Accessor(
                bufferView=6, componentType=FLOAT, count=2, type="SCALAR", min=[0.0], max=[1.0]
            ),
            Accessor(bufferView=7, componentType=FLOAT, count=2, type="VEC4"),
        ],
        buffers=[Buffer(byteLength=len(blob))],
    )

    if binary:
        gltf.set_binary_blob(blob)
        return b"".join(gltf.save_to_bytes())

    b64 = base64.b64encode(blob).decode("ascii")
    gltf.buffers[0].uri = f"data:application/octet-stream;base64,{b64}"
    return gltf.to_json().encode("utf-8")


def _make_ascii_fbx(idx: int) -> bytes:
    scale = 1.0 + 0.1 * idx
    return (
        f"; FBX 7.4.0 project file\n"
        f"; Created by AI 3D Platform conformance generator\n"
        f"FBXHeaderExtension:  {{\n"
        f"  FBXHeaderVersion: 1003\n"
        f"  FBXVersion: 7400\n"
        f"}}\n"
        f"Objects:  {{\n"
        f'  Geometry: 1000{idx}, "Geometry::Mesh_{idx}", "Mesh" {{\n'
        f"    Vertices: *12 {{\n"
        f"      a: 0,0,0,{scale},0,0,{scale},{scale},0,0,{scale},0\n"
        f"    }}\n"
        f"    PolygonVertexIndex: *6 {{\n"
        f"      a: 0,1,-3,0,2,-4\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    ).encode()


def _make_obj(idx: int) -> bytes:
    s = 0.5 + 0.1 * idx
    lines = [
        f"# Conformance OBJ {idx}",
        f"v -{s} 0.0 -{s} 0.8 0.2 0.2",
        f"v {s} 0.0 -{s} 0.2 0.8 0.2",
        f"v {s} 0.0 {s} 0.2 0.2 0.8",
        f"v -{s} 0.0 {s} 0.8 0.8 0.2",
        f"v 0.0 {s * 1.5} 0.0 0.9 0.9 0.9",
        "vt 0.0 0.0",
        "vt 1.0 0.0",
        "vt 1.0 1.0",
        "vt 0.0 1.0",
        "vt 0.5 0.5",
        "f 1/1 2/2 3/3 4/4",
        "f 1/1 2/2 5/5",
        "f 2/2 3/3 5/5",
        "f 3/3 4/4 5/5",
        "f 4/4 1/1 5/5",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_ascii_stl(idx: int) -> bytes:
    s = 1.0 + 0.1 * idx
    return (
        f"solid stl_{idx}\n"
        f"  facet normal 0 0 1\n"
        f"    outer loop\n"
        f"      vertex 0 0 0\n"
        f"      vertex {s} 0 0\n"
        f"      vertex 0 {s} 0\n"
        f"    endloop\n"
        f"  endfacet\n"
        f"endsolid stl_{idx}\n"
    ).encode()


def _make_zip(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content, ext_attr in entries:
            info = zipfile.ZipInfo(name)
            if ext_attr is not None:
                info.external_attr = ext_attr
            zf.writestr(info, content)
    return buf.getvalue()


def _trimesh_to_embedded_gltf(tm: trimesh.Trimesh) -> bytes:
    verts = np.asarray(tm.vertices, dtype="<f4")
    faces = np.asarray(tm.faces, dtype="<u4")
    v_bytes = verts.tobytes()
    f_bytes = faces.tobytes()
    blob = v_bytes + f_bytes
    b64 = base64.b64encode(blob).decode("ascii")
    gltf = GLTF2(
        asset=Asset(version="2.0", generator="ai3d-conformance"),
        scene=0,
        scenes=[Scene(nodes=[0])],
        nodes=[Node(name="MeshNode", mesh=0)],
        meshes=[
            Mesh(
                primitives=[
                    Primitive(
                        attributes=Attributes(POSITION=0),
                        indices=1,
                    )
                ]
            )
        ],
        bufferViews=[
            BufferView(buffer=0, byteOffset=0, byteLength=len(v_bytes), target=ARRAY_BUFFER),
            BufferView(
                buffer=0,
                byteOffset=len(v_bytes),
                byteLength=len(f_bytes),
                target=ELEMENT_ARRAY_BUFFER,
            ),
        ],
        accessors=[
            Accessor(
                bufferView=0,
                componentType=FLOAT,
                count=len(verts),
                type="VEC3",
                min=verts.min(axis=0).tolist(),
                max=verts.max(axis=0).tolist(),
            ),
            Accessor(
                bufferView=1,
                componentType=5125,  # UNSIGNED_INT
                count=faces.size,
                type="SCALAR",
            ),
        ],
        buffers=[
            Buffer(
                byteLength=len(blob),
                uri=f"data:application/octet-stream;base64,{b64}",
            )
        ],
    )
    return gltf.to_json().encode("utf-8")


def generate_corpus(root: Path = CORPUS_ROOT) -> None:
    """Populate valid/, malformed/, and hostile/ conformance fixtures."""
    for fmt in ("glb", "gltf", "obj", "fbx", "ply", "stl"):
        (root / "valid" / fmt).mkdir(parents=True, exist_ok=True)
    (root / "malformed").mkdir(parents=True, exist_ok=True)
    (root / "hostile").mkdir(parents=True, exist_ok=True)

    for i in range(20):
        tm = _sample_trimesh(i)

        # GLB (mix trimesh exports + rigged GLB)
        glb_bytes = (
            _make_rigged_gltf_bytes(binary=True, idx=i)
            if i % 4 == 0
            else bytes(tm.export(file_type="glb"))
        )
        (root / "valid" / "glb" / f"mesh_{i:02d}.glb").write_bytes(glb_bytes)

        # GLTF (mix embedded GLTF + rigged GLTF)
        gltf_bytes = (
            _make_rigged_gltf_bytes(binary=False, idx=i)
            if i % 4 == 0
            else _trimesh_to_embedded_gltf(tm)
        )
        (root / "valid" / "gltf" / f"mesh_{i:02d}.gltf").write_bytes(gltf_bytes)

        # OBJ
        (root / "valid" / "obj" / f"mesh_{i:02d}.obj").write_bytes(_make_obj(i))

        # FBX (ASCII 7.4)
        (root / "valid" / "fbx" / f"mesh_{i:02d}.fbx").write_bytes(_make_ascii_fbx(i))

        # PLY (10 ASCII + 10 binary)
        ply_enc = "ascii" if i < 10 else "binary_little_endian"
        ply_data = tm.export(file_type="ply", encoding=ply_enc)
        ply_bytes = ply_data.encode("utf-8") if isinstance(ply_data, str) else bytes(ply_data)
        (root / "valid" / "ply" / f"mesh_{i:02d}.ply").write_bytes(ply_bytes)

        # STL (10 binary + 10 ASCII)
        stl_bytes = bytes(tm.export(file_type="stl")) if i < 10 else _make_ascii_stl(i)
        (root / "valid" / "stl" / f"mesh_{i:02d}.stl").write_bytes(stl_bytes)

    # Malformed corpus
    (root / "malformed" / "truncated.glb").write_bytes(b"glTF\x02\x00\x00\x00\x20\x00\x00\x00")
    (root / "malformed" / "nan_vertex.obj").write_bytes(
        b"v nan 0.0 0.0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    )
    (root / "malformed" / "oob_index.obj").write_bytes(b"v 0 0 0\nv 1 0 0\nf 1 2 99\n")
    (root / "malformed" / "bad_json.gltf").write_bytes(b"{not valid json")
    (root / "malformed" / "truncated_bin.stl").write_bytes(
        b"\x00" * 80 + struct.pack("<I", 5) + b"\x00" * 10
    )
    (root / "malformed" / "bad_header.ply").write_bytes(b"ply\nformat ascii 1.0\n0 0 0\n")

    # Hostile corpus (on-disk traversal, symlink, >500-entry zip, spoofed payloads)
    (root / "hostile" / "too_many_entries.zip").write_bytes(
        _make_zip([(f"e_{idx}.txt", b"x", None) for idx in range(501)])
    )
    (root / "hostile" / "traversal.zip").write_bytes(
        _make_zip([("../escape.obj", b"v 0 0 0\n", None)])
    )
    (root / "hostile" / "symlink.zip").write_bytes(
        _make_zip([("link.obj", b"/etc/passwd", 0o120777 << 16)])
    )
    (root / "hostile" / "spoofed_html.obj").write_bytes(
        b"<html><body><script>alert(1)</script>v 0 0 0</body></html>"
    )
    (root / "hostile" / "spoofed_elf.glb").write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32)


if __name__ == "__main__":
    generate_corpus()
