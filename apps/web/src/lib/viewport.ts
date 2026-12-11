import * as THREE from "three";

export type ShadingMode =
  | "shaded"
  | "wireframe"
  | "normals"
  | "matcap"
  | "uv-checker"
  | "vertex-color";

export type LodTier = "full" | "preview" | "decimated";

export interface ViewportIssue {
  code: string;
  severity: "error" | "warn" | "info";
  message: string;
}

export interface MeshStats {
  vertexCount: number;
  triangleCount: number;
  meshCount: number;
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  dimensions: [number, number, number];
  format: string;
  fileSizeBytes: number | null;
  hasNormals: boolean;
  hasUVs: boolean;
  hasVertexColors: boolean;
  hasSkeleton: boolean;
  issues: ViewportIssue[];
}

export interface CameraFraming {
  position: [number, number, number];
  target: [number, number, number];
  near: number;
  far: number;
}

export interface LodStrategy {
  tier: LodTier;
  requiresProgressiveLoad: boolean;
  targetRatio: number;
  adaptiveDpr: [number, number];
  reason: string;
}

export const LOD_TRIANGLE_BUDGET = 1_000_000;

export function selectLodStrategy(triangleCount: number): LodStrategy {
  if (triangleCount <= LOD_TRIANGLE_BUDGET) {
    return {
      tier: "full",
      requiresProgressiveLoad: false,
      targetRatio: 1,
      adaptiveDpr: [1, 2],
      reason: "Within 1M triangle full-detail budget.",
    };
  }
  if (triangleCount <= 2_500_000) {
    return {
      tier: "preview",
      requiresProgressiveLoad: true,
      targetRatio: LOD_TRIANGLE_BUDGET / triangleCount,
      adaptiveDpr: [1, 1.25],
      reason: "Above 1M triangles: adaptive DPR and progressive preview active.",
    };
  }
  return {
    tier: "decimated",
    requiresProgressiveLoad: true,
    targetRatio: LOD_TRIANGLE_BUDGET / triangleCount,
    adaptiveDpr: [1, 1],
    reason: "High-poly mesh (>2.5M tris): interactive decimated LOD recommended.",
  };
}

export function computeAutoFrameCamera(
  bboxMin: [number, number, number],
  bboxMax: [number, number, number],
  fovDeg = 45,
): CameraFraming {
  const cx = (bboxMin[0] + bboxMax[0]) * 0.5;
  const cy = (bboxMin[1] + bboxMax[1]) * 0.5;
  const cz = (bboxMin[2] + bboxMax[2]) * 0.5;

  const dx = Math.max(bboxMax[0] - bboxMin[0], 0);
  const dy = Math.max(bboxMax[1] - bboxMin[1], 0);
  const dz = Math.max(bboxMax[2] - bboxMin[2], 0);
  const radius = Math.max(Math.hypot(dx, dy, dz) * 0.5, 0.25);

  const halfFovRad = ((fovDeg * Math.PI) / 180) * 0.5;
  const distance = (radius / Math.sin(halfFovRad)) * 1.45;

  // 3/4 studio angle looking toward +Y up / +Z forward center
  const dir = new THREE.Vector3(0.55, 0.38, 0.74).normalize();
  return {
    position: [
      cx + dir.x * distance,
      cy + dir.y * distance,
      cz + dir.z * distance,
    ],
    target: [cx, cy, cz],
    near: Math.max(distance * 0.002, 0.01),
    far: Math.max(distance * 50, 200),
  };
}

export function inspectThreeObject(
  root: THREE.Object3D,
  meta: { format: string; fileSizeBytes: number | null },
): MeshStats {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  let meshCount = 0;
  let vertexCount = 0;
  let triangleCount = 0;
  let hasNormals = false;
  let hasUVs = false;
  let hasVertexColors = false;
  let hasSkeleton = false;

  root.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh || obj instanceof THREE.Bone) {
      hasSkeleton = true;
    }
    if (!(obj instanceof THREE.Mesh)) {
      return;
    }
    const geom = obj.geometry;
    if (!(geom instanceof THREE.BufferGeometry)) {
      return;
    }
    const pos = geom.getAttribute("position");
    if (!pos) {
      return;
    }
    meshCount += 1;
    vertexCount += pos.count;
    const index = geom.getIndex();
    triangleCount += index ? Math.floor(index.count / 3) : Math.floor(pos.count / 3);

    if (geom.getAttribute("normal")) {
      hasNormals = true;
    }
    if (geom.getAttribute("uv")) {
      hasUVs = true;
    }
    if (geom.getAttribute("color")) {
      hasVertexColors = true;
    }

    geom.computeBoundingBox();
    if (geom.boundingBox) {
      const worldBox = geom.boundingBox.clone().applyMatrix4(obj.matrixWorld);
      box.union(worldBox);
    }
  });

  if (box.isEmpty()) {
    box.set(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, 0));
  }

  const bboxMin: [number, number, number] = [box.min.x, box.min.y, box.min.z];
  const bboxMax: [number, number, number] = [box.max.x, box.max.y, box.max.z];
  const dimensions: [number, number, number] = [
    Math.max(0, box.max.x - box.min.x),
    Math.max(0, box.max.y - box.min.y),
    Math.max(0, box.max.z - box.min.z),
  ];

  const issues: ViewportIssue[] = [];
  if (meshCount === 0 || triangleCount === 0) {
    issues.push({
      code: "EMPTY_GEOMETRY",
      severity: "error",
      message: "No renderable triangle geometry detected.",
    });
  }
  if (meshCount > 0 && !hasNormals) {
    issues.push({
      code: "MISSING_NORMALS",
      severity: "warn",
      message: "Mesh lacks explicit vertex normals; studio shading may look faceted.",
    });
  }
  if (meshCount > 0 && !hasUVs) {
    issues.push({
      code: "MISSING_UV",
      severity: "info",
      message: "No UV coordinates found; UV Checker mode will appear uniform.",
    });
  }
  if (meshCount > 0 && !hasVertexColors) {
    issues.push({
      code: "MISSING_VERTEX_COLORS",
      severity: "info",
      message: "No vertex color attribute present.",
    });
  }
  if (triangleCount > LOD_TRIANGLE_BUDGET) {
    issues.push({
      code: "HIGH_POLY_LOD",
      severity: "warn",
      message: `Mesh has ${triangleCount.toLocaleString()} triangles (>1M); adaptive LOD enabled.`,
    });
  }
  if (hasSkeleton) {
    issues.push({
      code: "EXISTING_SKELETON",
      severity: "info",
      message: "Existing skeleton detected (read-only in Phase 1).",
    });
  }

  return {
    vertexCount,
    triangleCount,
    meshCount,
    bboxMin,
    bboxMax,
    dimensions,
    format: meta.format,
    fileSizeBytes: meta.fileSizeBytes,
    hasNormals,
    hasUVs,
    hasVertexColors,
    hasSkeleton,
    issues,
  };
}

export function createUvCheckerDataTexture(size = 256, cells = 8): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const cellSize = Math.max(1, Math.floor(size / cells));

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const cx = Math.floor(x / cellSize);
      const cy = Math.floor(y / cellSize);
      const isEven = (cx + cy) % 2 === 0;
      const inLeft = x < size / 2;
      const inTop = y < size / 2;

      let r = isEven ? 232 : 48;
      let g = isEven ? 236 : 54;
      let b = isEven ? 242 : 66;

      if (isEven) {
        if (inLeft && inTop) {
          r = 225;
          g = 110;
          b = 100;
        } else if (!inLeft && inTop) {
          r = 105;
          g = 200;
          b = 135;
        } else if (inLeft && !inTop) {
          r = 100;
          g = 155;
          b = 230;
        }
      }

      const idx = (y * size + x) * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

export function createStudioMatcapDataTexture(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const lightDir = new THREE.Vector3(0.45, 0.65, 0.61).normalize();
  const rimDir = new THREE.Vector3(-0.6, 0.35, -0.45).normalize();

  for (let y = 0; y < size; y += 1) {
    const ny = 1 - (2 * (y + 0.5)) / size;
    for (let x = 0; x < size; x += 1) {
      const nx = (2 * (x + 0.5)) / size - 1;
      const r2 = nx * nx + ny * ny;
      const nz = r2 <= 1 ? Math.sqrt(1 - r2) : 0;
      const n = new THREE.Vector3(nx, ny, nz).normalize();

      const key = Math.max(0, n.dot(lightDir));
      const spec = Math.pow(Math.max(0, n.z * 0.4 + key * 0.6), 24) * 0.35;
      const rim = Math.max(0, n.dot(rimDir)) * 0.25;
      const shade = Math.min(1, 0.2 + key * 0.68 + spec + rim);

      const idx = (y * size + x) * 4;
      data[idx] = Math.round(shade * 224);
      data[idx + 1] = Math.round(shade * 192);
      data[idx + 2] = Math.round(shade * 172);
      data[idx + 3] = 255;
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function addVertexColorsToGeometry(
  geometry: THREE.BufferGeometry,
  rgba: [number, number, number, number],
): THREE.BufferGeometry {
  const pos = geometry.getAttribute("position");
  if (!pos) {
    return geometry;
  }
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i += 1) {
    colors[i * 3] = rgba[0];
    colors[i * 3 + 1] = rgba[1];
    colors[i * 3 + 2] = rgba[2];
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geometry;
}

export function createDefaultDemoHumanoidGroup(): THREE.Group {
  const group = new THREE.Group();
  group.name = "CanonicalDemoHumanoid";

  const parts: Array<{
    name: string;
    geometry: THREE.BufferGeometry;
    pos: [number, number, number];
    rot?: [number, number, number];
    color: [number, number, number];
  }> = [
    {
      name: "Pelvis",
      geometry: new THREE.BoxGeometry(0.32, 0.16, 0.2),
      pos: [0, 0.92, 0],
      color: [0.35, 0.55, 0.82],
    },
    {
      name: "Torso",
      geometry: new THREE.BoxGeometry(0.38, 0.44, 0.22),
      pos: [0, 1.24, 0],
      color: [0.42, 0.68, 0.88],
    },
    {
      name: "Head",
      geometry: new THREE.SphereGeometry(0.13, 24, 18),
      pos: [0, 1.63, 0.01],
      color: [0.86, 0.72, 0.62],
    },
    {
      name: "Arm_L",
      geometry: new THREE.CylinderGeometry(0.055, 0.045, 0.58, 16),
      pos: [0.48, 1.38, 0],
      rot: [0, 0, Math.PI * 0.46],
      color: [0.78, 0.46, 0.42],
    },
    {
      name: "Arm_R",
      geometry: new THREE.CylinderGeometry(0.055, 0.045, 0.58, 16),
      pos: [-0.48, 1.38, 0],
      rot: [0, 0, -Math.PI * 0.46],
      color: [0.42, 0.78, 0.56],
    },
    {
      name: "Leg_L",
      geometry: new THREE.CylinderGeometry(0.075, 0.055, 0.84, 16),
      pos: [0.11, 0.42, 0],
      color: [0.38, 0.44, 0.62],
    },
    {
      name: "Leg_R",
      geometry: new THREE.CylinderGeometry(0.075, 0.055, 0.84, 16),
      pos: [-0.11, 0.42, 0],
      color: [0.38, 0.44, 0.62],
    },
  ];

  for (const part of parts) {
    addVertexColorsToGeometry(part.geometry, [part.color[0], part.color[1], part.color[2], 1]);
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(part.color[0], part.color[1], part.color[2]),
      roughness: 0.48,
      metalness: 0.12,
    });
    const mesh = new THREE.Mesh(part.geometry, mat);
    mesh.name = part.name;
    mesh.position.set(part.pos[0], part.pos[1], part.pos[2]);
    if (part.rot) {
      mesh.rotation.set(part.rot[0], part.rot[1], part.rot[2]);
    }
    group.add(mesh);
  }

  return group;
}

export function createStressTestMesh(targetTriangles = 1_000_000): THREE.Mesh {
  // SphereGeometry(w, h) has ~ 2 * w * (h - 1) triangles.
  // 710 x 706 produces ~ 1,001,100 triangles in a single draw call.
  const segW = Math.max(32, Math.round(Math.sqrt(targetTriangles * 0.5)));
  const segH = Math.max(32, Math.round(targetTriangles / (2 * segW)) + 1);
  const geometry = new THREE.SphereGeometry(0.85, segW, segH);
  addVertexColorsToGeometry(geometry, [0.55, 0.72, 0.92, 1]);
  const material = new THREE.MeshStandardMaterial({
    color: 0x8cb8eb,
    roughness: 0.45,
    metalness: 0.15,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = "StressTest_1M";
  mesh.position.set(0, 0.85, 0);
  return mesh;
}

export function formatBytes(bytes: number | null): string {
  if (bytes === null) {
    return "Procedural";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
