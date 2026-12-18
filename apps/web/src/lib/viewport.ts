import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";

export type ShadingMode =
  | "shaded"
  | "wireframe"
  | "normals"
  | "matcap"
  | "uv-checker"
  | "vertex-color";

export type CameraPreset = "front" | "back" | "right" | "left" | "top" | "bottom";
export type ProjectionMode = "perspective" | "orthographic";

export type LodTier = "full" | "preview" | "decimated";

export type RepairOpName =
  | "merge_duplicates"
  | "drop_degenerate"
  | "stitch_t_junctions"
  | "split_non_manifold"
  | "drop_loose_parts"
  | "fill_small_holes"
  | "fix_winding";

export interface NativeFaceCounts {
  triangles: number;
  quads: number;
  ngons: number;
}

export interface DefectHotspot {
  center: [number, number, number];
  radius: number;
  count: number;
}

export interface ViewportIssue {
  code: string;
  severity: "error" | "warn" | "info";
  message: string;
  count?: number;
  repairOp?: RepairOpName | null;
  highlightPoints?: number[];
  highlightEdges?: number[];
  highlightTriangles?: number[];
  highlightColor?: string;
  focusCenter?: [number, number, number];
  focusRadius?: number;
  hotspots?: DefectHotspot[];
}

export interface RigReadinessSummary {
  score: number;
  grade: "ready" | "needs_repair" | "blocked";
}

export interface MeshStats {
  vertexCount: number;
  triangleCount: number;
  quadCount: number;
  ngonCount: number;
  edgeCount: number;
  nativeFaceCounts: NativeFaceCounts | null;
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
  rigReadiness: RigReadinessSummary;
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

export function computeAxisPresetCamera(
  preset: CameraPreset,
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

  const dir = new THREE.Vector3(0, 0, 1);
  if (preset === "front") {
    dir.set(0, 0, 1);
  } else if (preset === "back") {
    dir.set(0, 0, -1);
  } else if (preset === "right") {
    dir.set(1, 0, 0);
  } else if (preset === "left") {
    dir.set(-1, 0, 0);
  } else if (preset === "top") {
    // Tiny +Z tilt prevents OrbitControls polar gimbal lock at exact poles.
    dir.set(0, 1, 0.0001).normalize();
  } else {
    dir.set(0, -1, 0.0001).normalize();
  }

  return {
    position: [cx + dir.x * distance, cy + dir.y * distance, cz + dir.z * distance],
    target: [cx, cy, cz],
    near: Math.max(distance * 0.002, 0.01),
    far: Math.max(distance * 50, 200),
  };
}

export const BLENDER_ORBIT_CONFIG = {
  zoomSpeed: 0.38,
  rotateSpeed: 0.68,
  panSpeed: 0.75,
  dampingFactor: 0.12,
} as const;

export type ViewPieAction =
  | { type: "preset"; preset: CameraPreset }
  | { type: "toggle-projection" }
  | { type: "frame" }
  | { type: "close" };

export function resolveViewPieKey(key: string, code?: string): ViewPieAction | null {
  const lower = key.toLowerCase();
  if (lower === "f") return { type: "preset", preset: "front" };
  if (lower === "b") return { type: "preset", preset: "back" };
  if (lower === "r") return { type: "preset", preset: "right" };
  if (lower === "l") return { type: "preset", preset: "left" };
  if (lower === "t") return { type: "preset", preset: "top" };
  if (lower === "o" || lower === "d") return { type: "preset", preset: "bottom" };
  if (lower === "p" || key === "5" || code === "Numpad5") {
    return { type: "toggle-projection" };
  }
  if (lower === "a" || key === "." || code === "NumpadDecimal") {
    return { type: "frame" };
  }
  if (key === "Escape") return { type: "close" };
  return null;
}

export function computeFocusOnPointFraming(
  hitPoint: [number, number, number],
  currentPos: [number, number, number],
  currentTarget: [number, number, number],
  modelRadius: number,
): CameraFraming {
  const hit = new THREE.Vector3(hitPoint[0], hitPoint[1], hitPoint[2]);
  const pos = new THREE.Vector3(currentPos[0], currentPos[1], currentPos[2]);
  const target = new THREE.Vector3(currentTarget[0], currentTarget[1], currentTarget[2]);

  const dir = pos.clone().sub(target);
  if (dir.lengthSq() < 1e-8) {
    dir.set(0.35, 0.25, 0.9);
  }
  dir.normalize();

  const currDist = Math.max(pos.distanceTo(target), 0.04);
  const shiftDist = hit.distanceTo(target);
  const comfortableClose = Math.max(modelRadius * 0.55, 0.28);
  const minClose = Math.max(modelRadius * 0.12, 0.06);

  const targetDist =
    shiftDist < Math.max(modelRadius * 0.06, 0.03)
      ? Math.max(currDist * 0.6, minClose)
      : Math.min(currDist, comfortableClose);

  const nextPos = hit.clone().addScaledVector(dir, targetDist);
  return {
    position: [nextPos.x, nextPos.y, nextPos.z],
    target: [hit.x, hit.y, hit.z],
    near: Math.max(targetDist * 0.002, 0.002),
    far: Math.max(targetDist * 80, 150),
  };
}

const TOPOLOGY_CHECK_FACE_LIMIT = 100_000;
const MAX_HIGHLIGHT_POINTS_FLOATS = 2_000 * 3;
const MAX_HIGHLIGHT_EDGE_FLOATS = 12_000 * 6;
const MAX_HIGHLIGHT_TRI_FLOATS = 6_000 * 9;

export const ISSUE_COLORS: Record<string, string> = {
  NON_MANIFOLD_EDGES: "#ff2e63",
  DEGENERATE_FACES: "#ef4444",
  OPEN_BOUNDARIES: "#f59e0b",
  T_JUNCTIONS: "#14b8a6",
  LOOSE_PARTS: "#a855f7",
  DUPLICATE_VERTICES: "#22d3ee",
};

export function hasIssueGeometry(issue: ViewportIssue): boolean {
  return Boolean(
    (issue.highlightEdges && issue.highlightEdges.length > 0) ||
      (issue.highlightTriangles && issue.highlightTriangles.length > 0) ||
      (issue.highlightPoints && issue.highlightPoints.length > 0),
  );
}

export function createCircularPointTexture(): THREE.CanvasTexture | null {
  if (typeof document === "undefined") {
    return null;
  }
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return null;
  }
  const half = size * 0.5;
  ctx.clearRect(0, 0, size, size);
  // Crisp white disc with subtle dark outline so points tint cleanly via material color.
  ctx.beginPath();
  ctx.arc(half, half, half - 3, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.lineWidth = 4;
  ctx.strokeStyle = "rgba(10, 12, 18, 0.85)";
  ctx.stroke();

  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  return texture;
}

function computeFocusBounds(
  ...coordArrays: number[][]
): { center: [number, number, number]; radius: number } | undefined {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  let found = false;

  for (const arr of coordArrays) {
    for (let i = 0; i + 2 < arr.length; i += 3) {
      const x = arr[i] ?? 0;
      const y = arr[i + 1] ?? 0;
      const z = arr[i + 2] ?? 0;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
      found = true;
    }
  }
  if (!found) {
    return undefined;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const cz = 0.5 * (minZ + maxZ);
  const halfDiag = 0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  return {
    center: [cx, cy, cz],
    radius: Math.max(halfDiag, 0.04),
  };
}

function pushWorldPoint(
  out: number[],
  geomPos: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
  idx: number,
  worldMatrix: THREE.Matrix4,
  tmp: THREE.Vector3,
  limit: number = MAX_HIGHLIGHT_POINTS_FLOATS,
): void {
  if (out.length >= limit) {
    return;
  }
  tmp.set(geomPos.getX(idx), geomPos.getY(idx), geomPos.getZ(idx)).applyMatrix4(worldMatrix);
  out.push(tmp.x, tmp.y, tmp.z);
}

function pushWorldEdge(
  out: number[],
  geomPos: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
  ia: number,
  ib: number,
  worldMatrix: THREE.Matrix4,
  tmpA: THREE.Vector3,
  tmpB: THREE.Vector3,
): void {
  if (out.length >= MAX_HIGHLIGHT_EDGE_FLOATS) {
    return;
  }
  tmpA.set(geomPos.getX(ia), geomPos.getY(ia), geomPos.getZ(ia)).applyMatrix4(worldMatrix);
  tmpB.set(geomPos.getX(ib), geomPos.getY(ib), geomPos.getZ(ib)).applyMatrix4(worldMatrix);
  out.push(tmpA.x, tmpA.y, tmpA.z, tmpB.x, tmpB.y, tmpB.z);
}

function pushWorldTriangle(
  out: number[],
  geomPos: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
  ia: number,
  ib: number,
  ic: number,
  worldMatrix: THREE.Matrix4,
  tmpA: THREE.Vector3,
  tmpB: THREE.Vector3,
  tmpC: THREE.Vector3,
): void {
  if (out.length >= MAX_HIGHLIGHT_TRI_FLOATS) {
    return;
  }
  tmpA.set(geomPos.getX(ia), geomPos.getY(ia), geomPos.getZ(ia)).applyMatrix4(worldMatrix);
  tmpB.set(geomPos.getX(ib), geomPos.getY(ib), geomPos.getZ(ib)).applyMatrix4(worldMatrix);
  tmpC.set(geomPos.getX(ic), geomPos.getY(ic), geomPos.getZ(ic)).applyMatrix4(worldMatrix);
  out.push(tmpA.x, tmpA.y, tmpA.z, tmpB.x, tmpB.y, tmpB.z, tmpC.x, tmpC.y, tmpC.z);
}

function posKey(x: number, y: number, z: number, scale = 1e5): string {
  return `${Math.round(x * scale)},${Math.round(y * scale)},${Math.round(z * scale)}`;
}

function triangleArea(
  va: [number, number, number],
  vb: [number, number, number],
  vc: [number, number, number],
): number {
  const abx = vb[0] - va[0];
  const aby = vb[1] - va[1];
  const abz = vb[2] - va[2];
  const acx = vc[0] - va[0];
  const acy = vc[1] - va[1];
  const acz = vc[2] - va[2];
  const cx = aby * acz - abz * acy;
  const cy = abz * acx - abx * acz;
  const cz = abx * acy - aby * acx;
  return 0.5 * Math.hypot(cx, cy, cz);
}

function computeFaceNormal(
  va: [number, number, number],
  vb: [number, number, number],
  vc: [number, number, number],
): [number, number, number] {
  const abx = vb[0] - va[0];
  const aby = vb[1] - va[1];
  const abz = vb[2] - va[2];
  const acx = vc[0] - va[0];
  const acy = vc[1] - va[1];
  const acz = vc[2] - va[2];
  const cx = aby * acz - abz * acy;
  const cy = abz * acx - abx * acz;
  const cz = abx * acy - aby * acx;
  const len = Math.hypot(cx, cy, cz);
  if (len <= 1e-12) return [0, 1, 0];
  return [cx / len, cy / len, cz / len];
}

function computeSmoothWeldedNormals(
  verts: Array<[number, number, number]>,
  tris: Array<[number, number, number]>,
  creaseCos = 0.5,
): Array<[number, number, number]> {
  const triNormals: Array<[number, number, number]> = new Array(tris.length);
  const selfSums: Array<[number, number, number]> = verts.map(() => [0, 0, 0]);
  const bucketContribs = new Map<
    string,
    Array<{ nx: number; ny: number; nz: number }>
  >();
  const vertKeys: string[] = verts.map((v) => posKey(v[0], v[1], v[2], 1e5));

  for (let ti = 0; ti < tris.length; ti += 1) {
    const [a, b, c] = tris[ti] as [number, number, number];
    const va = verts[a];
    const vb = verts[b];
    const vc = verts[c];
    if (!va || !vb || !vc) {
      triNormals[ti] = [0, 1, 0];
      continue;
    }

    const e01x = vb[0] - va[0];
    const e01y = vb[1] - va[1];
    const e01z = vb[2] - va[2];
    const e12x = vc[0] - vb[0];
    const e12y = vc[1] - vb[1];
    const e12z = vc[2] - vb[2];
    const e20x = va[0] - vc[0];
    const e20y = va[1] - vc[1];
    const e20z = va[2] - vc[2];

    const cx = e01y * -e20z - e01z * -e20y;
    const cy = e01z * -e20x - e01x * -e20z;
    const cz = e01x * -e20y - e01y * -e20x;
    const cnorm = Math.hypot(cx, cy, cz);
    if (cnorm <= 1e-12) {
      triNormals[ti] = [0, 1, 0];
      continue;
    }
    const fnx = cx / cnorm;
    const fny = cy / cnorm;
    const fnz = cz / cnorm;
    triNormals[ti] = [fnx, fny, fnz];

    const dot0 = e01x * -e20x + e01y * -e20y + e01z * -e20z;
    const dot1 = -e01x * e12x + -e01y * e12y + -e01z * e12z;
    const dot2 = e20x * -e12x + e20y * -e12y + e20z * -e12z;
    const ang0 = Math.max(Math.atan2(cnorm, dot0), 1e-6);
    const ang1 = Math.max(Math.atan2(cnorm, dot1), 1e-6);
    const ang2 = Math.max(Math.atan2(cnorm, dot2), 1e-6);

    const corners: Array<[number, number]> = [
      [a, ang0],
      [b, ang1],
      [c, ang2],
    ];
    for (const [vi, ang] of corners) {
      const s = selfSums[vi];
      if (s) {
        s[0] += fnx * ang;
        s[1] += fny * ang;
        s[2] += fnz * ang;
      }
      const vk = vertKeys[vi] ?? "";
      let list = bucketContribs.get(vk);
      if (!list) {
        list = [];
        bucketContribs.set(vk, list);
      }
      list.push({ nx: fnx * ang, ny: fny * ang, nz: fnz * ang });
    }
  }

  const result: Array<[number, number, number]> = new Array(verts.length);
  for (let vi = 0; vi < verts.length; vi += 1) {
    const s = selfSums[vi] ?? [0, 1, 0];
    const sLen = Math.hypot(s[0], s[1], s[2]);
    if (sLen <= 1e-12) {
      result[vi] = [0, 1, 0];
      continue;
    }
    const refX = s[0] / sLen;
    const refY = s[1] / sLen;
    const refZ = s[2] / sLen;

    let accX = s[0];
    let accY = s[1];
    let accZ = s[2];
    const contribs = bucketContribs.get(vertKeys[vi] ?? "") ?? [];
    for (const contrib of contribs) {
      const cLen = Math.hypot(contrib.nx, contrib.ny, contrib.nz);
      if (cLen <= 1e-12) continue;
      const cosAng =
        (contrib.nx * refX + contrib.ny * refY + contrib.nz * refZ) / cLen;
      if (cosAng >= creaseCos) {
        accX += contrib.nx;
        accY += contrib.ny;
        accZ += contrib.nz;
      }
    }
    const len = Math.hypot(accX, accY, accZ);
    result[vi] = len > 1e-12 ? [accX / len, accY / len, accZ / len] : [refX, refY, refZ];
  }

  return result;
}

function isStrayLooseShell(compFaces: number, maxCompFaces: number): boolean {
  if (maxCompFaces <= 1) return false;
  return compFaces <= 2 && compFaces * 5 <= maxCompFaces;
}

interface BoundaryEdgeRecord {
  cu: number;
  cv: number;
  rawU: number;
  rawV: number;
}

interface TJunctionHit {
  canonVert: number;
  t: number;
}

function findBoundaryTJunctions(
  canonVerts: Array<[number, number, number]>,
  boundaryDirEdges: BoundaryEdgeRecord[],
): {
  splitsByDirEdge: Map<string, TJunctionHit[]>;
  hitEdges: BoundaryEdgeRecord[];
  totalHits: number;
} {
  const splitsByDirEdge = new Map<string, TJunctionHit[]>();
  const hitEdges: BoundaryEdgeRecord[] = [];
  if (boundaryDirEdges.length === 0 || canonVerts.length < 3) {
    return { splitsByDirEdge, hitEdges, totalHits: 0 };
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (const cv of canonVerts) {
    if (cv[0] < minX) minX = cv[0];
    if (cv[1] < minY) minY = cv[1];
    if (cv[2] < minZ) minZ = cv[2];
    if (cv[0] > maxX) maxX = cv[0];
    if (cv[1] > maxY) maxY = cv[1];
    if (cv[2] > maxZ) maxZ = cv[2];
  }
  const bboxDiag = Math.max(Math.hypot(maxX - minX, maxY - minY, maxZ - minZ), 1e-3);

  const boundarySet = new Set<number>();
  for (const e of boundaryDirEdges) {
    boundarySet.add(e.cu);
    boundarySet.add(e.cv);
  }
  const boundaryVerts = Array.from(boundarySet);
  if (boundaryVerts.length < 3) {
    return { splitsByDirEdge, hitEdges, totalHits: 0 };
  }

  const cellSize = Math.max(bboxDiag * 0.03, 1e-3);
  const grid = new Map<string, number[]>();
  for (const cv of boundaryVerts) {
    const p = canonVerts[cv];
    if (!p) continue;
    const gx = Math.floor(p[0] / cellSize);
    const gy = Math.floor(p[1] / cellSize);
    const gz = Math.floor(p[2] / cellSize);
    const gk = `${gx},${gy},${gz}`;
    const bucket = grid.get(gk);
    if (bucket) bucket.push(cv);
    else grid.set(gk, [cv]);
  }

  let totalHits = 0;

  for (const edge of boundaryDirEdges) {
    const va = canonVerts[edge.cu];
    const vb = canonVerts[edge.cv];
    if (!va || !vb) continue;

    const dx = vb[0] - va[0];
    const dy = vb[1] - va[1];
    const dz = vb[2] - va[2];
    const lenSq = dx * dx + dy * dy + dz * dz;
    const len = Math.sqrt(lenSq);
    if (len <= 1e-6) continue;

    const tol = Math.min(
      Math.max(len * 0.015, 1.5e-4),
      Math.max(bboxDiag * 0.0025, 4e-4),
    );
    const tolSq = tol * tol;

    const exMin = Math.min(va[0], vb[0]) - tol;
    const eyMin = Math.min(va[1], vb[1]) - tol;
    const ezMin = Math.min(va[2], vb[2]) - tol;
    const exMax = Math.max(va[0], vb[0]) + tol;
    const eyMax = Math.max(va[1], vb[1]) + tol;
    const ezMax = Math.max(va[2], vb[2]) + tol;

    const cx0 = Math.floor(exMin / cellSize);
    const cy0 = Math.floor(eyMin / cellSize);
    const cz0 = Math.floor(ezMin / cellSize);
    const cx1 = Math.floor(exMax / cellSize);
    const cy1 = Math.floor(eyMax / cellSize);
    const cz1 = Math.floor(ezMax / cellSize);

    const spanMax = Math.max(cx1 - cx0, cy1 - cy0, cz1 - cz0);
    const candidates: number[] = [];
    if (spanMax <= 8) {
      for (let gx = cx0; gx <= cx1; gx += 1) {
        for (let gy = cy0; gy <= cy1; gy += 1) {
          for (let gz = cz0; gz <= cz1; gz += 1) {
            const bucket = grid.get(`${gx},${gy},${gz}`);
            if (bucket) {
              for (const cp of bucket) candidates.push(cp);
            }
          }
        }
      }
    } else {
      for (const cp of boundaryVerts) candidates.push(cp);
    }

    const rawHits: Array<TJunctionHit & { perpSq: number }> = [];
    for (const cp of candidates) {
      if (cp === edge.cu || cp === edge.cv) continue;
      const vp = canonVerts[cp];
      if (!vp) continue;
      if (vp[0] < exMin || vp[0] > exMax || vp[1] < eyMin || vp[1] > eyMax || vp[2] < ezMin || vp[2] > ezMax) {
        continue;
      }

      const px = vp[0] - va[0];
      const py = vp[1] - va[1];
      const pz = vp[2] - va[2];
      const dASq = px * px + py * py + pz * pz;
      const qx = vp[0] - vb[0];
      const qy = vp[1] - vb[1];
      const qz = vp[2] - vb[2];
      const dBSq = qx * qx + qy * qy + qz * qz;
      if (dASq <= 1e-8 || dBSq <= 1e-8) continue;

      const t = (px * dx + py * dy + pz * dz) / lenSq;
      if (t <= 0.01 || t >= 0.99) continue;

      const rx = px - t * dx;
      const ry = py - t * dy;
      const rz = pz - t * dz;
      const perpSq = rx * rx + ry * ry + rz * rz;
      if (perpSq <= tolSq) {
        rawHits.push({ canonVert: cp, t, perpSq });
      }
    }

    if (rawHits.length === 0) continue;
    rawHits.sort((x, y) => x.t - y.t || x.perpSq - y.perpSq);

    const deduped: TJunctionHit[] = [];
    for (const hit of rawHits) {
      const prev = deduped[deduped.length - 1];
      if (prev && Math.abs(hit.t - prev.t) < 1e-4) continue;
      deduped.push({ canonVert: hit.canonVert, t: hit.t });
    }
    if (deduped.length > 0) {
      splitsByDirEdge.set(`${edge.cu}:${edge.cv}`, deduped);
      hitEdges.push(edge);
      totalHits += deduped.length;
    }
  }

  return { splitsByDirEdge, hitEdges, totalHits };
}

function subdivideTriangleByEdgeSplits(
  a: number,
  b: number,
  c: number,
  sAB: number[],
  sBC: number[],
  sCA: number[],
): Array<[number, number, number]> {
  const splitCount = (sAB.length > 0 ? 1 : 0) + (sBC.length > 0 ? 1 : 0) + (sCA.length > 0 ? 1 : 0);
  if (splitCount === 0) {
    return [[a, b, c]];
  }

  if (splitCount === 1) {
    let u = a;
    let v = b;
    let opp = c;
    let splits = sAB;
    if (sBC.length > 0) {
      u = b;
      v = c;
      opp = a;
      splits = sBC;
    } else if (sCA.length > 0) {
      u = c;
      v = a;
      opp = b;
      splits = sCA;
    }
    const chain = [u, ...splits, v];
    const out: Array<[number, number, number]> = [];
    for (let i = 0; i < chain.length - 1; i += 1) {
      out.push([chain[i] as number, chain[i + 1] as number, opp]);
    }
    return out;
  }

  if (splitCount === 2) {
    // Rotate so edge C -> A is the unsplit edge, while A -> B and B -> C have splits.
    let cA = a;
    let cB = b;
    let cC = c;
    let firstSplits = sAB;
    let secondSplits = sBC;
    if (sAB.length === 0) {
      cA = b;
      cB = c;
      cC = a;
      firstSplits = sBC;
      secondSplits = sCA;
    } else if (sBC.length === 0) {
      cA = c;
      cB = a;
      cC = b;
      firstSplits = sCA;
      secondSplits = sAB;
    }

    const out: Array<[number, number, number]> = [];
    const abPrefix = [cA, ...firstSplits];
    for (let i = 0; i < abPrefix.length - 1; i += 1) {
      out.push([abPrefix[i] as number, abPrefix[i + 1] as number, cC]);
    }
    const pivot = firstSplits[firstSplits.length - 1] as number;
    const bcChain = [cB, ...secondSplits, cC];
    for (let i = 0; i < bcChain.length - 1; i += 1) {
      out.push([bcChain[i] as number, bcChain[i + 1] as number, pivot]);
    }
    return out;
  }

  // All 3 edges have splits: split at each edge's middle point and recurse into <=2-split corners.
  const mAB = Math.floor(sAB.length / 2);
  const mBC = Math.floor(sBC.length / 2);
  const mCA = Math.floor(sCA.length / 2);
  const pAB = sAB[mAB] as number;
  const pBC = sBC[mBC] as number;
  const pCA = sCA[mCA] as number;

  return [
    [pAB, pBC, pCA],
    ...subdivideTriangleByEdgeSplits(a, pAB, pCA, sAB.slice(0, mAB), [], sCA.slice(mCA + 1)),
    ...subdivideTriangleByEdgeSplits(b, pBC, pAB, sBC.slice(0, mBC), [], sAB.slice(mAB + 1)),
    ...subdivideTriangleByEdgeSplits(c, pCA, pBC, sCA.slice(0, mCA), [], sBC.slice(mBC + 1)),
  ];
}

export function parseObjFaceCounts(objText: string): NativeFaceCounts {
  let triangles = 0;
  let quads = 0;
  let ngons = 0;
  const lines = objText.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line.startsWith("f ") && !line.startsWith("f\t")) continue;
    const parts = line.slice(1).trim().split(/\s+/).filter(Boolean);
    if (parts.length === 3) {
      triangles += 1;
    } else if (parts.length === 4) {
      quads += 1;
    } else if (parts.length >= 5) {
      ngons += 1;
    }
  }
  return { triangles, quads, ngons };
}

export async function parseLocalModelBuffer(
  buffer: ArrayBuffer,
  filename: string,
): Promise<{
  root: THREE.Object3D;
  format: string;
  nativeFaceCounts?: NativeFaceCounts;
}> {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".obj")) {
    const text = new TextDecoder().decode(buffer);
    const nativeFaceCounts = parseObjFaceCounts(text);
    const objLoader = new OBJLoader();
    const group = objLoader.parse(text);
    group.traverse((child) => {
      if (child instanceof THREE.Mesh && child.geometry instanceof THREE.BufferGeometry) {
        if (!child.geometry.getAttribute("normal")) {
          child.geometry.computeVertexNormals();
        }
        if (
          !child.material ||
          (Array.isArray(child.material) && child.material.length === 0)
        ) {
          child.material = new THREE.MeshStandardMaterial({
            color: 0xc4c4c4,
            roughness: 0.55,
            metalness: 0.08,
          });
        }
      }
    });
    return { root: group, format: "obj", nativeFaceCounts };
  }

  if (!lower.endsWith(".glb") && !lower.endsWith(".gltf")) {
    throw new Error("Supported browser formats: .glb, .gltf, and .obj.");
  }

  const ext = lower.endsWith(".gltf") ? "gltf" : "glb";
  const loader = new GLTFLoader();
  return await new Promise((resolve, reject) => {
    loader.parse(
      buffer,
      "",
      (gltf) => resolve({ root: gltf.scene, format: ext }),
      (err) => reject(err instanceof Error ? err : new Error("Failed to parse GLB/GLTF file.")),
    );
  });
}

export function clusterDefectHotspots(
  coordArrays: number[][],
  mergeRadius: number,
  maxHotspots = 24,
): DefectHotspot[] {
  const clusters: Array<{
    sumX: number;
    sumY: number;
    sumZ: number;
    minX: number;
    minY: number;
    minZ: number;
    maxX: number;
    maxY: number;
    maxZ: number;
    count: number;
  }> = [];

  const mergeSq = Math.max(mergeRadius * mergeRadius, 1e-6);
  for (const arr of coordArrays) {
    for (let i = 0; i + 2 < arr.length; i += 3) {
      const x = arr[i] ?? 0;
      const y = arr[i + 1] ?? 0;
      const z = arr[i + 2] ?? 0;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

      let matched: (typeof clusters)[number] | undefined;
      for (const c of clusters) {
        const cx = c.sumX / c.count;
        const cy = c.sumY / c.count;
        const cz = c.sumZ / c.count;
        const dx = x - cx;
        const dy = y - cy;
        const dz = z - cz;
        if (dx * dx + dy * dy + dz * dz <= mergeSq) {
          matched = c;
          break;
        }
      }

      if (matched) {
        matched.sumX += x;
        matched.sumY += y;
        matched.sumZ += z;
        matched.count += 1;
        if (x < matched.minX) matched.minX = x;
        if (y < matched.minY) matched.minY = y;
        if (z < matched.minZ) matched.minZ = z;
        if (x > matched.maxX) matched.maxX = x;
        if (y > matched.maxY) matched.maxY = y;
        if (z > matched.maxZ) matched.maxZ = z;
      } else if (clusters.length < 96) {
        clusters.push({
          sumX: x,
          sumY: y,
          sumZ: z,
          minX: x,
          minY: y,
          minZ: z,
          maxX: x,
          maxY: y,
          maxZ: z,
          count: 1,
        });
      }
    }
  }

  const maxRadius = Math.max(mergeRadius * 1.4, 0.12);
  return clusters
    .map((c) => {
      const cx = c.sumX / c.count;
      const cy = c.sumY / c.count;
      const cz = c.sumZ / c.count;
      const halfDiag = 0.5 * Math.hypot(c.maxX - c.minX, c.maxY - c.minY, c.maxZ - c.minZ);
      return {
        center: [cx, cy, cz] as [number, number, number],
        radius: Math.min(Math.max(halfDiag, 0.025), maxRadius),
        count: c.count,
      };
    })
    .sort((a, b) => b.count - a.count)
    .slice(0, maxHotspots);
}

export function inspectThreeObject(
  root: THREE.Object3D,
  meta: {
    format: string;
    fileSizeBytes: number | null;
    nativeFaceCounts?: NativeFaceCounts | null;
  },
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

  const meshes: THREE.Mesh[] = [];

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
    meshes.push(obj);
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

  // Lightweight client-side defect scan when within interactive triangle limit.
  let degenerateFaces = 0;
  let nonManifoldEdges = 0;
  let boundaryEdges = 0;
  let tJunctionCount = 0;
  let duplicateVerts = 0;
  let looseShells = 0;
  let edgeCount = 0;

  const degenPoints: number[] = [];
  const degenEdges: number[] = [];
  const degenTris: number[] = [];
  const nmPoints: number[] = [];
  const nmEdges: number[] = [];
  const boundaryEdgesBuf: number[] = [];
  const tjPoints: number[] = [];
  const tjEdges: number[] = [];
  const dupPoints: number[] = [];
  const looseTris: number[] = [];

  if (triangleCount > 0 && triangleCount <= TOPOLOGY_CHECK_FACE_LIMIT) {
    const tmpA = new THREE.Vector3();
    const tmpB = new THREE.Vector3();
    const tmpC = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const cross = new THREE.Vector3();

    for (const meshObj of meshes) {
      const geom = meshObj.geometry as THREE.BufferGeometry;
      const pos = geom.getAttribute("position");
      const uvAttr = geom.getAttribute("uv");
      const index = geom.getIndex();
      if (!pos) continue;

      const triLen = index ? Math.floor(index.count / 3) : Math.floor(pos.count / 3);
      const getIdx = (t: number, corner: number): number =>
        index ? index.getX(t * 3 + corner) : t * 3 + corner;

      const normalAttr = geom.getAttribute("normal");
      // Coincident vertex key -> canonical integer ID per mesh.
      const posKeyToCanon = new Map<string, number>();
      const canonVerts: Array<[number, number, number]> = [];
      const canonToRawVert: number[] = [];
      const vertToCanon = new Int32Array(pos.count);
      const seenDupUvKey = new Set<string>();
      const seenPosNoUv = new Map<string, number[]>();
      for (let vi = 0; vi < pos.count; vi += 1) {
        const x = pos.getX(vi);
        const y = pos.getY(vi);
        const z = pos.getZ(vi);
        const pk = posKey(x, y, z);
        let cid = posKeyToCanon.get(pk);
        if (cid === undefined) {
          cid = canonVerts.length;
          posKeyToCanon.set(pk, cid);
          canonVerts.push([x, y, z]);
          canonToRawVert.push(vi);
        }
        vertToCanon[vi] = cid;

        if (uvAttr) {
          const normPart = normalAttr
            ? `|${Math.round(normalAttr.getX(vi) * 1e2)},${Math.round(normalAttr.getY(vi) * 1e2)},${Math.round(normalAttr.getZ(vi) * 1e2)}`
            : "";
          const uvKey = `${pk}|${Math.round(uvAttr.getX(vi) * 1e4)},${Math.round(uvAttr.getY(vi) * 1e4)}${normPart}`;
          if (seenDupUvKey.has(uvKey)) {
            duplicateVerts += 1;
            pushWorldPoint(dupPoints, pos, vi, meshObj.matrixWorld, tmpA);
          } else {
            seenDupUvKey.add(uvKey);
          }
        } else {
          const bucket = seenPosNoUv.get(pk);
          if (!bucket) {
            seenPosNoUv.set(pk, [vi]);
          } else if (normalAttr) {
            const nx = normalAttr.getX(vi);
            const ny = normalAttr.getY(vi);
            const nz = normalAttr.getZ(vi);
            const nLen = Math.hypot(nx, ny, nz);
            let sameSideDup = false;
            for (const prevIdx of bucket) {
              const px = normalAttr.getX(prevIdx);
              const py = normalAttr.getY(prevIdx);
              const pz = normalAttr.getZ(prevIdx);
              const pLen = Math.hypot(px, py, pz);
              if (nLen <= 1e-9 || pLen <= 1e-9) {
                sameSideDup = true;
                break;
              }
              if ((nx * px + ny * py + nz * pz) / (nLen * pLen) >= -0.5) {
                sameSideDup = true;
                break;
              }
            }
            if (sameSideDup) {
              duplicateVerts += 1;
              pushWorldPoint(dupPoints, pos, vi, meshObj.matrixWorld, tmpA);
            } else {
              bucket.push(vi);
            }
          } else {
            duplicateVerts += 1;
            pushWorldPoint(dupPoints, pos, vi, meshObj.matrixWorld, tmpA);
          }
        }
      }

      const isIndexed = Boolean(index);
      const edgeCounts = new Map<
        string,
        { count: number; cu: number; cv: number; ua: number; ub: number }
      >();
      const topoEdgeCounts = new Map<string, { count: number; ua: number; ub: number }>();
      const canonTriAdj = new Map<number, number[]>();
      const isDegen = new Uint8Array(triLen);

      for (let t = 0; t < triLen; t += 1) {
        const ia = getIdx(t, 0);
        const ib = getIdx(t, 1);
        const ic = getIdx(t, 2);
        const ca = vertToCanon[ia] ?? 0;
        const cb = vertToCanon[ib] ?? 0;
        const cc = vertToCanon[ic] ?? 0;

        tmpA.set(pos.getX(ia), pos.getY(ia), pos.getZ(ia));
        tmpB.set(pos.getX(ib), pos.getY(ib), pos.getZ(ib));
        tmpC.set(pos.getX(ic), pos.getY(ic), pos.getZ(ic));
        e1.subVectors(tmpB, tmpA);
        e2.subVectors(tmpC, tmpA);
        cross.crossVectors(e1, e2);
        const area = 0.5 * cross.length();

        if (ca === cb || cb === cc || ca === cc || area <= 1e-10) {
          isDegen[t] = 1;
          degenerateFaces += 1;
          pushWorldPoint(degenPoints, pos, ia, meshObj.matrixWorld, tmpA);
          pushWorldEdge(degenEdges, pos, ia, ib, meshObj.matrixWorld, tmpA, tmpB);
          pushWorldEdge(degenEdges, pos, ib, ic, meshObj.matrixWorld, tmpA, tmpB);
          pushWorldEdge(degenEdges, pos, ic, ia, meshObj.matrixWorld, tmpA, tmpB);
          pushWorldTriangle(degenTris, pos, ia, ib, ic, meshObj.matrixWorld, tmpA, tmpB, tmpC);
          continue;
        }

        const pairs: Array<[number, number, number, number]> = [
          [ca, cb, ia, ib],
          [cb, cc, ib, ic],
          [cc, ca, ic, ia],
        ];
        for (const [u, v, rawU, rawV] of pairs) {
          const ek = u < v ? `${u}:${v}` : `${v}:${u}`;
          const rec = edgeCounts.get(ek);
          if (rec) {
            rec.count += 1;
          } else {
            edgeCounts.set(ek, { count: 1, cu: u, cv: v, ua: rawU, ub: rawV });
          }

          if (isIndexed && rawU !== rawV) {
            const tek = rawU < rawV ? `${rawU}:${rawV}` : `${rawV}:${rawU}`;
            const trec = topoEdgeCounts.get(tek);
            if (trec) {
              trec.count += 1;
            } else {
              topoEdgeCounts.set(tek, { count: 1, ua: rawU, ub: rawV });
            }
          }
        }

        for (const c of [ca, cb, cc]) {
          let list = canonTriAdj.get(c);
          if (!list) {
            list = [];
            canonTriAdj.set(c, list);
          }
          list.push(t);
        }
      }

      edgeCount += edgeCounts.size;

      const meshBoundaryDirEdges: BoundaryEdgeRecord[] = [];
      for (const rec of edgeCounts.values()) {
        if (rec.count === 1) {
          boundaryEdges += 1;
          meshBoundaryDirEdges.push({ cu: rec.cu, cv: rec.cv, rawU: rec.ua, rawV: rec.ub });
          pushWorldEdge(boundaryEdgesBuf, pos, rec.ua, rec.ub, meshObj.matrixWorld, tmpA, tmpB);
        } else if (!isIndexed && rec.count > 2) {
          nonManifoldEdges += 1;
          pushWorldEdge(nmEdges, pos, rec.ua, rec.ub, meshObj.matrixWorld, tmpA, tmpB);
          pushWorldPoint(nmPoints, pos, rec.ua, meshObj.matrixWorld, tmpA);
          pushWorldPoint(nmPoints, pos, rec.ub, meshObj.matrixWorld, tmpA);
        }
      }
      if (isIndexed) {
        for (const rec of topoEdgeCounts.values()) {
          if (rec.count > 2) {
            nonManifoldEdges += 1;
            pushWorldEdge(nmEdges, pos, rec.ua, rec.ub, meshObj.matrixWorld, tmpA, tmpB);
            pushWorldPoint(nmPoints, pos, rec.ua, meshObj.matrixWorld, tmpA);
            pushWorldPoint(nmPoints, pos, rec.ub, meshObj.matrixWorld, tmpA);
          }
        }
      }
      if (meshBoundaryDirEdges.length > 0) {
        const tj = findBoundaryTJunctions(canonVerts, meshBoundaryDirEdges);
        if (tj.totalHits > 0) {
          tJunctionCount += tj.totalHits;
          for (const hitEdge of tj.hitEdges) {
            pushWorldEdge(
              tjEdges,
              pos,
              hitEdge.rawU,
              hitEdge.rawV,
              meshObj.matrixWorld,
              tmpA,
              tmpB,
            );
            const hits = tj.splitsByDirEdge.get(`${hitEdge.cu}:${hitEdge.cv}`) ?? [];
            for (const hit of hits) {
              const rawV = canonToRawVert[hit.canonVert];
              if (rawV !== undefined) {
                pushWorldPoint(tjPoints, pos, rawV, meshObj.matrixWorld, tmpA);
              }
            }
          }
        }
      }

      // Single-mesh stray loose shard check (ignores degenerate faces and multi-part body/clothing shells)
      const triComp = new Int32Array(triLen).fill(-1);
      const compCounts: number[] = [];
      for (let start = 0; start < triLen; start += 1) {
        if (isDegen[start] || triComp[start] !== -1) continue;
        const cid = compCounts.length;
        let size = 0;
        const queue: number[] = [start];
        triComp[start] = cid;
        while (queue.length > 0) {
          const curr = queue.pop() as number;
          size += 1;
          const ca = vertToCanon[getIdx(curr, 0)] ?? 0;
          const cb = vertToCanon[getIdx(curr, 1)] ?? 0;
          const cc = vertToCanon[getIdx(curr, 2)] ?? 0;
          for (const cv of [ca, cb, cc]) {
            const adjTris = canonTriAdj.get(cv) ?? [];
            for (const nxt of adjTris) {
              if (!isDegen[nxt] && triComp[nxt] === -1) {
                triComp[nxt] = cid;
                queue.push(nxt);
              }
            }
          }
        }
        compCounts.push(size);
      }

      if (compCounts.length > 1) {
        const maxCompFaces = compCounts.reduce((m, c) => (c > m ? c : m), 0);
        const strayCompIds = new Set<number>();
        for (let ci = 0; ci < compCounts.length; ci += 1) {
          if (isStrayLooseShell(compCounts[ci] ?? 0, maxCompFaces)) {
            strayCompIds.add(ci);
          }
        }
        if (strayCompIds.size > 0) {
          looseShells += strayCompIds.size;
          for (let t = 0; t < triLen; t += 1) {
            if (strayCompIds.has(triComp[t] ?? -1)) {
              pushWorldTriangle(
                looseTris,
                pos,
                getIdx(t, 0),
                getIdx(t, 1),
                getIdx(t, 2),
                meshObj.matrixWorld,
                tmpA,
                tmpB,
                tmpC,
              );
            }
          }
        }
      }
    }
  }

  const modelRadius = Math.max(
    Math.hypot(dimensions[0], dimensions[1], dimensions[2]) * 0.5,
    0.25,
  );
  const clusterRadius = Math.max(modelRadius * 0.14, 0.06);

  const issues: ViewportIssue[] = [];
  let deductions = 0;

  if (meshCount === 0 || triangleCount === 0) {
    issues.push({
      code: "EMPTY_GEOMETRY",
      severity: "error",
      count: 1,
      repairOp: null,
      message: "No renderable triangle geometry detected.",
    });
    deductions += 100;
  }
  if (nonManifoldEdges > 0) {
    const hotspots = clusterDefectHotspots([nmEdges, nmPoints], clusterRadius);
    const bounds = computeFocusBounds(nmEdges, nmPoints);
    issues.push({
      code: "NON_MANIFOLD_EDGES",
      severity: "error",
      count: nonManifoldEdges,
      repairOp: "split_non_manifold",
      highlightEdges: nmEdges,
      highlightPoints: nmPoints,
      highlightColor: ISSUE_COLORS.NON_MANIFOLD_EDGES,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${nonManifoldEdges} non-manifold edge(s) shared by >2 triangles.`,
    });
    deductions += 25;
  }
  if (degenerateFaces > 0) {
    const hotspots = clusterDefectHotspots([degenTris, degenPoints], clusterRadius);
    const bounds = computeFocusBounds(degenTris, degenPoints);
    issues.push({
      code: "DEGENERATE_FACES",
      severity: "error",
      count: degenerateFaces,
      repairOp: "drop_degenerate",
      highlightTriangles: degenTris,
      highlightEdges: degenEdges,
      highlightPoints: degenPoints,
      highlightColor: ISSUE_COLORS.DEGENERATE_FACES,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${degenerateFaces} zero-area or degenerate triangle(s) detected.`,
    });
    deductions += 15;
  }
  if (meshCount > 0 && !hasNormals) {
    issues.push({
      code: "MISSING_NORMALS",
      severity: "warn",
      count: 1,
      repairOp: "fix_winding",
      message: "Mesh lacks explicit vertex normals; studio shading may look faceted.",
    });
    deductions += 5;
  }
  if (boundaryEdges > 0) {
    const hotspots = clusterDefectHotspots([boundaryEdgesBuf], clusterRadius);
    const bounds = computeFocusBounds(boundaryEdgesBuf);
    issues.push({
      code: "OPEN_BOUNDARIES",
      severity: "warn",
      count: boundaryEdges,
      repairOp: "fill_small_holes",
      highlightEdges: boundaryEdgesBuf,
      highlightColor: ISSUE_COLORS.OPEN_BOUNDARIES,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${boundaryEdges} open boundary edge(s) detected.`,
    });
    deductions += 10;
  }
  if (tJunctionCount > 0) {
    const hotspots = clusterDefectHotspots([tjPoints, tjEdges], clusterRadius);
    const bounds = computeFocusBounds(tjPoints, tjEdges);
    issues.push({
      code: "T_JUNCTIONS",
      severity: "warn",
      count: tJunctionCount,
      repairOp: "stitch_t_junctions",
      highlightPoints: tjPoints,
      highlightEdges: tjEdges,
      highlightColor: ISSUE_COLORS.T_JUNCTIONS,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${tJunctionCount} T-junction seam vertex/vertices sitting on open edges (unwelded).`,
    });
    deductions += Math.min(15, Math.ceil(tJunctionCount / 2) + 3);
  }
  if (duplicateVerts > 0) {
    const hotspots = clusterDefectHotspots([dupPoints], clusterRadius);
    const bounds = computeFocusBounds(dupPoints);
    issues.push({
      code: "DUPLICATE_VERTICES",
      severity: "warn",
      count: duplicateVerts,
      repairOp: "merge_duplicates",
      highlightPoints: dupPoints,
      highlightColor: ISSUE_COLORS.DUPLICATE_VERTICES,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${duplicateVerts} coincident duplicate vertex/vertices detected.`,
    });
    deductions += 10;
  }
  if (looseShells > 0) {
    const hotspots = clusterDefectHotspots([looseTris], clusterRadius);
    const bounds = computeFocusBounds(looseTris);
    issues.push({
      code: "LOOSE_PARTS",
      severity: "warn",
      count: looseShells,
      repairOp: "drop_loose_parts",
      highlightTriangles: looseTris,
      highlightColor: ISSUE_COLORS.LOOSE_PARTS,
      focusCenter: hotspots[0]?.center ?? bounds?.center,
      focusRadius: hotspots[0]?.radius ?? bounds?.radius,
      hotspots,
      message: `${looseShells} stray loose shard(s) detected inside geometry.`,
    });
    deductions += 10;
  }
  if (meshCount > 0 && !hasUVs) {
    issues.push({
      code: "MISSING_UV",
      severity: "info",
      count: 1,
      repairOp: null,
      message: "No UV coordinates found; UV Checker mode will appear uniform.",
    });
  }
  if (meshCount > 0 && !hasVertexColors) {
    issues.push({
      code: "MISSING_VERTEX_COLORS",
      severity: "info",
      count: 1,
      repairOp: null,
      message: "No vertex color attribute present.",
    });
  }
  if (triangleCount > LOD_TRIANGLE_BUDGET) {
    issues.push({
      code: "HIGH_POLY_LOD",
      severity: "warn",
      count: triangleCount,
      repairOp: null,
      message: `Mesh has ${triangleCount.toLocaleString()} triangles (>1M); adaptive LOD enabled.`,
    });
  }
  if (hasSkeleton) {
    issues.push({
      code: "EXISTING_SKELETON",
      severity: "info",
      count: 1,
      repairOp: null,
      message: "Existing skeleton detected (read-only).",
    });
  }

  const score = Math.max(0, Math.min(100, 100 - deductions));
  const hasError = issues.some((i) => i.severity === "error");
  const grade: RigReadinessSummary["grade"] =
    score < 50 || (hasError && score < 70)
      ? "blocked"
      : score < 85 || hasError
        ? "needs_repair"
        : "ready";

  const nativeCounts = meta.nativeFaceCounts ?? null;
  const resolvedEdgeCount =
    edgeCount > 0 || triangleCount === 0 ? edgeCount : Math.round(triangleCount * 1.5);

  return {
    vertexCount,
    triangleCount,
    quadCount: nativeCounts?.quads ?? 0,
    ngonCount: nativeCounts?.ngons ?? 0,
    edgeCount: resolvedEdgeCount,
    nativeFaceCounts: nativeCounts,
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
    rigReadiness: { score, grade },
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

function weldExactVertices(geom: THREE.BufferGeometry): THREE.BufferGeometry {
  const posAttr = geom.getAttribute("position");
  if (!posAttr) return geom;

  const normalAttr = geom.getAttribute("normal");
  const uvAttr = geom.getAttribute("uv");
  const colorAttr = geom.getAttribute("color");
  const indexAttr = geom.getIndex();

  const keyToNew = new Map<string, number>();
  const remap = new Int32Array(posAttr.count);
  const nextPos: number[] = [];
  const nextNorm: number[] | null = normalAttr ? [] : null;
  const nextUv: number[] | null = uvAttr ? [] : null;
  const nextCol: number[] | null = colorAttr ? [] : null;
  let newCount = 0;

  for (let i = 0; i < posAttr.count; i += 1) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);
    let key = posKey(x, y, z, 1e5);
    if (uvAttr) {
      key = `${key}|${Math.round(uvAttr.getX(i) * 1e4)},${Math.round(uvAttr.getY(i) * 1e4)}`;
    }
    if (normalAttr) {
      key = `${key}|${Math.round(normalAttr.getX(i) * 1e2)},${Math.round(normalAttr.getY(i) * 1e2)},${Math.round(normalAttr.getZ(i) * 1e2)}`;
    }

    let mapped = keyToNew.get(key);
    if (mapped === undefined) {
      mapped = newCount;
      newCount += 1;
      keyToNew.set(key, mapped);
      nextPos.push(x, y, z);
      if (nextNorm && normalAttr) {
        nextNorm.push(normalAttr.getX(i), normalAttr.getY(i), normalAttr.getZ(i));
      }
      if (nextUv && uvAttr) {
        nextUv.push(uvAttr.getX(i), uvAttr.getY(i));
      }
      if (nextCol && colorAttr) {
        nextCol.push(colorAttr.getX(i), colorAttr.getY(i), colorAttr.getZ(i));
      }
    }
    remap[i] = mapped;
  }

  if (newCount === posAttr.count) {
    return geom;
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nextPos), 3));
  if (nextNorm) {
    out.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(nextNorm), 3));
  }
  if (nextUv) {
    out.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(nextUv), 2));
  }
  if (nextCol) {
    out.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nextCol), 3));
  }

  const triCount = indexAttr
    ? Math.floor(indexAttr.count / 3)
    : Math.floor(posAttr.count / 3);
  const indices: number[] = [];
  for (let t = 0; t < triCount; t += 1) {
    const a = remap[indexAttr ? indexAttr.getX(t * 3) : t * 3] ?? 0;
    const b = remap[indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1] ?? 0;
    const c = remap[indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2] ?? 0;
    indices.push(a, b, c);
  }
  out.setIndex(indices);
  geom.dispose();
  return out;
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
    part.geometry = weldExactVertices(part.geometry);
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

export function createDefectiveDemoMesh(): THREE.Mesh {
  // Cube base with 1 missing top face (open boundary), 1 duplicate vertex,
  // 1 degenerate triangle, and 1 disconnected floating triangle shard.
  const positions = new Float32Array([
    // Cube 0..7 centered around y = 0.8
    -0.35, 0.45, -0.35, // 0
    0.35, 0.45, -0.35,  // 1
    0.35, 1.15, -0.35,  // 2
    -0.35, 1.15, -0.35, // 3
    -0.35, 0.45, 0.35,  // 4
    0.35, 0.45, 0.35,   // 5
    0.35, 1.15, 0.35,   // 6
    -0.35, 1.15, 0.35,  // 7
    // Coincident duplicate of vertex 4 (idx 8)
    -0.35, 0.45, 0.35,  // 8
    // Loose disconnected floating shard (idx 9, 10, 11)
    0.82, 1.32, 0.0,    // 9
    0.94, 1.32, 0.0,    // 10
    0.88, 1.44, 0.08,   // 11
  ]);
  const indices = new Uint32Array([
    // Bottom (y=0.45)
    0, 1, 5, 0, 5, 4,
    // Front (z=0.35) using duplicate vertex 8 cleanly
    8, 5, 6, 8, 6, 7,
    // Back (z=-0.35)
    1, 0, 3, 1, 3, 2,
    // Left (x=-0.35)
    0, 4, 7, 0, 7, 3,
    // Right (x=0.35)
    5, 1, 2, 5, 2, 6,
    // NOTE: Top face (3, 7, 6, 2) intentionally left open as boundary loop
    // Degenerate zero-area triangle (collinear on vertex 0-1-0)
    0, 1, 0,
    // Loose floating shard
    9, 10, 11,
  ]);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeVertexNormals();
  addVertexColorsToGeometry(geom, [0.85, 0.62, 0.42, 1]);

  const mat = new THREE.MeshStandardMaterial({
    color: 0xd99b66,
    roughness: 0.55,
    metalness: 0.1,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = "DefectiveDemoMesh";
  return mesh;
}

const originalMaterialMap = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();

export function rememberOriginalMaterial(
  mesh: THREE.Mesh,
  material: THREE.Material | THREE.Material[],
): void {
  if (!originalMaterialMap.has(mesh)) {
    originalMaterialMap.set(mesh, material);
  }
}

export function getOriginalMaterial(
  mesh: THREE.Mesh,
): THREE.Material | THREE.Material[] | undefined {
  return originalMaterialMap.get(mesh);
}

export function cloneThreeObject(obj: THREE.Object3D): THREE.Object3D {
  const origMeshes: THREE.Mesh[] = [];
  obj.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      origMeshes.push(child);
    }
  });

  const cloned = obj.clone(true);
  const clonedMeshes: THREE.Mesh[] = [];
  cloned.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      clonedMeshes.push(child);
    }
  });

  for (let i = 0; i < clonedMeshes.length; i += 1) {
    const child = clonedMeshes[i] as THREE.Mesh;
    const orig = origMeshes[i];
    child.geometry = child.geometry.clone();
    const sourceMat = (orig ? originalMaterialMap.get(orig) : undefined) ?? child.material;
    if (Array.isArray(sourceMat)) {
      child.material = sourceMat.map((m) => m.clone());
      originalMaterialMap.set(child, child.material);
    } else if (sourceMat) {
      child.material = sourceMat.clone();
      originalMaterialMap.set(child, child.material);
    }
  }
  return cloned;
}

function repairBufferGeometry(
  geom: THREE.BufferGeometry,
  ops: Set<RepairOpName>,
  changes: string[],
): THREE.BufferGeometry {
  const posAttr = geom.getAttribute("position");
  if (!posAttr) return geom;

  const normalAttr = geom.getAttribute("normal");
  const hadNormals = Boolean(normalAttr);
  const uvAttr = geom.getAttribute("uv");
  const colorAttr = geom.getAttribute("color");

  let verts: Array<[number, number, number]> = [];
  for (let i = 0; i < posAttr.count; i += 1) {
    verts.push([posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)]);
  }

  let normals: Array<[number, number, number]> | null = null;
  if (normalAttr) {
    normals = [];
    for (let i = 0; i < posAttr.count; i += 1) {
      normals.push([normalAttr.getX(i), normalAttr.getY(i), normalAttr.getZ(i)]);
    }
  }

  let uvs: Array<[number, number]> | null = null;
  if (uvAttr) {
    uvs = [];
    for (let i = 0; i < posAttr.count; i += 1) {
      uvs.push([uvAttr.getX(i), uvAttr.getY(i)]);
    }
  }

  let colors: Array<[number, number, number]> | null = null;
  if (colorAttr) {
    colors = [];
    for (let i = 0; i < posAttr.count; i += 1) {
      colors.push([colorAttr.getX(i), colorAttr.getY(i), colorAttr.getZ(i)]);
    }
  }

  const indexAttr = geom.getIndex();
  const rawTriCount = indexAttr
    ? Math.floor(indexAttr.count / 3)
    : Math.floor(posAttr.count / 3);
  let tris: Array<[number, number, number]> = [];
  for (let t = 0; t < rawTriCount; t += 1) {
    const a = indexAttr ? indexAttr.getX(t * 3) : t * 3;
    const b = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
    const c = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;
    tris.push([a, b, c]);
  }

  const dirtyNormalVerts = new Set<number>();

  if (ops.has("merge_duplicates")) {
    const keyBuckets = new Map<string, number[]>();
    const canonPosBySpatial = new Map<string, [number, number, number]>();
    const remap = new Int32Array(verts.length);
    const weldedVerts: Array<[number, number, number]> = [];
    const weldedNormalsSum: Array<[number, number, number]> | null = normals ? [] : null;
    const weldedUvs: Array<[number, number]> | null = uvs ? [] : null;
    const weldedColors: Array<[number, number, number]> | null = colors ? [] : null;
    let snappedSeamCount = 0;

    for (let i = 0; i < verts.length; i += 1) {
      const v = verts[i] as [number, number, number];
      const spatialKey = posKey(v[0], v[1], v[2], 1e5);
      let canonPos = canonPosBySpatial.get(spatialKey);
      if (!canonPos) {
        canonPos = [v[0], v[1], v[2]];
        canonPosBySpatial.set(spatialKey, canonPos);
      }
      let key = spatialKey;
      if (uvs) {
        const uv = uvs[i] ?? [0, 0];
        key = `${spatialKey}|${Math.round(uv[0] * 1e4)},${Math.round(uv[1] * 1e4)}`;
      }
      const ni = normals ? normals[i] ?? [0, 1, 0] : null;
      const bucket = keyBuckets.get(key);
      let mapped: number | undefined;

      if (bucket) {
        if (ni && weldedNormalsSum) {
          for (const cand of bucket) {
            const cn = weldedNormalsSum[cand] ?? [0, 1, 0];
            const cLen = Math.hypot(cn[0], cn[1], cn[2]);
            const nLen = Math.hypot(ni[0], ni[1], ni[2]);
            if (cLen <= 1e-9 || nLen <= 1e-9) {
              mapped = cand;
              break;
            }
            const dot =
              (cn[0] * ni[0] + cn[1] * ni[1] + cn[2] * ni[2]) / (cLen * nLen);
            // Keep opposite-facing double-sided thin layers separate.
            if (dot >= -0.5) {
              mapped = cand;
              break;
            }
          }
        } else {
          mapped = bucket[0];
        }
      }

      if (mapped === undefined) {
        mapped = weldedVerts.length;
        if (bucket) bucket.push(mapped);
        else keyBuckets.set(key, [mapped]);
        if (v[0] !== canonPos[0] || v[1] !== canonPos[1] || v[2] !== canonPos[2]) {
          snappedSeamCount += 1;
        }
        weldedVerts.push([canonPos[0], canonPos[1], canonPos[2]]);
        if (weldedNormalsSum && ni) {
          weldedNormalsSum.push([ni[0], ni[1], ni[2]]);
        }
        if (weldedUvs && uvs) {
          weldedUvs.push(uvs[i] ?? [0, 0]);
        }
        if (weldedColors && colors) {
          weldedColors.push(colors[i] ?? [1, 1, 1]);
        }
      } else if (weldedNormalsSum && ni) {
        const acc = weldedNormalsSum[mapped] as [number, number, number];
        acc[0] += ni[0];
        acc[1] += ni[1];
        acc[2] += ni[2];
      }
      remap[i] = mapped;
    }

    const mergedCount = verts.length - weldedVerts.length;
    if (mergedCount > 0 || snappedSeamCount > 0) {
      verts = weldedVerts;
      if (weldedNormalsSum) {
        normals = weldedNormalsSum.map(([nx, ny, nz]) => {
          const len = Math.hypot(nx, ny, nz);
          return len > 1e-9 ? [nx / len, ny / len, nz / len] : [0, 1, 0];
        });
      }
      uvs = weldedUvs;
      colors = weldedColors;
      tris = tris.map(([a, b, c]) => [remap[a] ?? 0, remap[b] ?? 0, remap[c] ?? 0]);
      if (mergedCount > 0) {
        changes.push(`Merged ${mergedCount} duplicate vertex/vertices.`);
      } else {
        changes.push(`Unified ${snappedSeamCount} UV-seam coordinate(s).`);
      }
    }
  }

  if (ops.has("drop_degenerate")) {
    const before = tris.length;
    tris = tris.filter(([a, b, c]) => {
      if (a === b || b === c || a === c) return false;
      const va = verts[a] as [number, number, number];
      const vb = verts[b] as [number, number, number];
      const vc = verts[c] as [number, number, number];
      return triangleArea(va, vb, vc) > 1e-10;
    });
    const dropped = before - tris.length;
    if (dropped > 0) {
      changes.push(`Dropped ${dropped} degenerate triangle(s).`);
    }
  }

  if (ops.has("stitch_t_junctions") && tris.length > 0) {
    // Weld micro-gap open-boundary seam corners before running T-junction edge splits.
    {
      let minX = Infinity;
      let minY = Infinity;
      let minZ = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      let maxZ = -Infinity;
      for (const v of verts) {
        if (v[0] < minX) minX = v[0];
        if (v[1] < minY) minY = v[1];
        if (v[2] < minZ) minZ = v[2];
        if (v[0] > maxX) maxX = v[0];
        if (v[1] > maxY) maxY = v[1];
        if (v[2] > maxZ) maxZ = v[2];
      }
      const diag = Math.max(Math.hypot(maxX - minX, maxY - minY, maxZ - minZ), 1e-3);
      const seamTol = Math.min(Math.max(diag * 0.0005, 1e-4), 1e-3);
      const seamTolSq = seamTol * seamTol;

      const sameTriPairs = new Set<string>();
      const bEdgeCounts = new Map<string, { count: number; rawA: number; rawB: number }>();
      const pairKey = (u: number, v: number): string => (u < v ? `${u}:${v}` : `${v}:${u}`);
      const posCanonMap = new Map<string, number>();
      const rawToCanon = verts.map((v) => {
        const k = posKey(v[0], v[1], v[2], 1e5);
        let cid = posCanonMap.get(k);
        if (cid === undefined) {
          cid = posCanonMap.size;
          posCanonMap.set(k, cid);
        }
        return cid;
      });

      for (const [a, b, c] of tris) {
        sameTriPairs.add(pairKey(a, b));
        sameTriPairs.add(pairKey(b, c));
        sameTriPairs.add(pairKey(c, a));
        const ca = rawToCanon[a] ?? 0;
        const cb = rawToCanon[b] ?? 0;
        const cc = rawToCanon[c] ?? 0;
        for (const [cu, cv, ra, rb] of [
          [ca, cb, a, b],
          [cb, cc, b, c],
          [cc, ca, c, a],
        ] as Array<[number, number, number, number]>) {
          if (cu === cv) continue;
          const ek = pairKey(cu, cv);
          const rec = bEdgeCounts.get(ek);
          if (rec) rec.count += 1;
          else bEdgeCounts.set(ek, { count: 1, rawA: ra, rawB: rb });
        }
      }

      const boundaryRawSet = new Set<number>();
      for (const rec of bEdgeCounts.values()) {
        if (rec.count === 1) {
          boundaryRawSet.add(rec.rawA);
          boundaryRawSet.add(rec.rawB);
        }
      }
      const boundaryRawVerts = Array.from(boundaryRawSet);
      if (boundaryRawVerts.length > 1) {
        const bGrid = new Map<string, number[]>();
        for (const vi of boundaryRawVerts) {
          const p = verts[vi] as [number, number, number];
          const gx = Math.floor(p[0] / seamTol);
          const gy = Math.floor(p[1] / seamTol);
          const gz = Math.floor(p[2] / seamTol);
          const gk = `${gx},${gy},${gz}`;
          const bucket = bGrid.get(gk);
          if (bucket) bucket.push(vi);
          else bGrid.set(gk, [vi]);
        }

        const ufParent = new Int32Array(verts.length);
        for (let i = 0; i < verts.length; i += 1) ufParent[i] = i;
        const ufFind = (x: number): number => {
          let curr = x;
          while (ufParent[curr] !== curr) {
            ufParent[curr] = ufParent[ufParent[curr] as number] as number;
            curr = ufParent[curr] as number;
          }
          return curr;
        };

        for (const vi of boundaryRawVerts) {
          const p = verts[vi] as [number, number, number];
          const gx = Math.floor(p[0] / seamTol);
          const gy = Math.floor(p[1] / seamTol);
          const gz = Math.floor(p[2] / seamTol);
          const ni = normals ? normals[vi] ?? [0, 1, 0] : null;
          for (let dx = -1; dx <= 1; dx += 1) {
            for (let dy = -1; dy <= 1; dy += 1) {
              for (let dz = -1; dz <= 1; dz += 1) {
                const bucket = bGrid.get(`${gx + dx},${gy + dy},${gz + dz}`);
                if (!bucket) continue;
                for (const vj of bucket) {
                  if (vj <= vi) continue;
                  if (sameTriPairs.has(pairKey(vi, vj))) continue;
                  const pj = verts[vj] as [number, number, number];
                  const ddx = pj[0] - p[0];
                  const ddy = pj[1] - p[1];
                  const ddz = pj[2] - p[2];
                  if (ddx * ddx + ddy * ddy + ddz * ddz > seamTolSq) continue;
                  if (ni && normals) {
                    const nj = normals[vj] ?? [0, 1, 0];
                    const dot = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2];
                    if (dot < -0.5) continue;
                  }
                  const ra = ufFind(vi);
                  const rb = ufFind(vj);
                  if (ra !== rb) {
                    if (ra < rb) ufParent[rb] = ra;
                    else ufParent[ra] = rb;
                  }
                }
              }
            }
          }
        }

        const clusters = new Map<number, number[]>();
        for (const vi of boundaryRawVerts) {
          const root = ufFind(vi);
          const list = clusters.get(root);
          if (list) list.push(vi);
          else clusters.set(root, [vi]);
        }

        const rawRemap = new Int32Array(verts.length);
        for (let i = 0; i < verts.length; i += 1) rawRemap[i] = i;
        let weldedCorners = 0;
        let snappedCorners = 0;

        for (const members of clusters.values()) {
          if (members.length <= 1) continue;
          let sharesEdge = false;
          for (let i = 0; i < members.length && !sharesEdge; i += 1) {
            for (let j = i + 1; j < members.length; j += 1) {
              if (sameTriPairs.has(pairKey(members[i] as number, members[j] as number))) {
                sharesEdge = true;
                break;
              }
            }
          }
          if (sharesEdge) continue;

          let sx = 0;
          let sy = 0;
          let sz = 0;
          for (const vi of members) {
            const p = verts[vi] as [number, number, number];
            sx += p[0];
            sy += p[1];
            sz += p[2];
          }
          const avgPos: [number, number, number] = [
            sx / members.length,
            sy / members.length,
            sz / members.length,
          ];
          for (const vi of members) {
            const p = verts[vi] as [number, number, number];
            if (p[0] !== avgPos[0] || p[1] !== avgPos[1] || p[2] !== avgPos[2]) {
              verts[vi] = [avgPos[0], avgPos[1], avgPos[2]];
              snappedCorners += 1;
            }
          }

          if (!uvs) {
            const rep = members[0] as number;
            for (let i = 1; i < members.length; i += 1) {
              const m = members[i] as number;
              rawRemap[m] = rep;
              weldedCorners += 1;
              if (normals) {
                const nr = normals[rep] as [number, number, number];
                const nm = normals[m] as [number, number, number];
                const ax = nr[0] + nm[0];
                const ay = nr[1] + nm[1];
                const az = nr[2] + nm[2];
                const len = Math.hypot(ax, ay, az);
                normals[rep] = len > 1e-9 ? [ax / len, ay / len, az / len] : nr;
              }
            }
          } else {
            const reps: number[] = [];
            for (const m of members) {
              const uvm = uvs[m] ?? [0, 0];
              const matchRep = reps.find((r) => {
                const uvr = uvs?.[r] ?? [0, 0];
                return Math.hypot(uvm[0] - uvr[0], uvm[1] - uvr[1]) <= 1e-3;
              });
              if (matchRep === undefined) {
                reps.push(m);
              } else {
                rawRemap[m] = matchRep;
                weldedCorners += 1;
                if (normals) {
                  const nr = normals[matchRep] as [number, number, number];
                  const nm = normals[m] as [number, number, number];
                  const ax = nr[0] + nm[0];
                  const ay = nr[1] + nm[1];
                  const az = nr[2] + nm[2];
                  const len = Math.hypot(ax, ay, az);
                  normals[matchRep] = len > 1e-9 ? [ax / len, ay / len, az / len] : nr;
                }
              }
            }
          }
        }

        if (weldedCorners > 0 || snappedCorners > 0) {
          if (weldedCorners > 0) {
            tris = tris
              .map(
                ([a, b, c]) =>
                  [rawRemap[a] ?? a, rawRemap[b] ?? b, rawRemap[c] ?? c] as [
                    number,
                    number,
                    number,
                  ],
              )
              .filter(([a, b, c]) => a !== b && b !== c && a !== c);
          }
          const cornerCount = Math.max(weldedCorners, Math.floor(snappedCorners / 2));
          if (cornerCount > 0) {
            changes.push(`Welded ${cornerCount} open-boundary seam corner(s).`);
          }
        }
      }
    }

    let totalSplits = 0;
    let totalEdgesSplit = 0;

    for (let pass = 0; pass < 2; pass += 1) {
      const posToCanon = new Map<string, number>();
      const canonVerts: Array<[number, number, number]> = [];
      const canonToOrigVert: number[] = [];
      const oldToCanon = verts.map((v, origIdx) => {
        const k = posKey(v[0], v[1], v[2], 1e5);
        let cid = posToCanon.get(k);
        if (cid === undefined) {
          cid = canonVerts.length;
          posToCanon.set(k, cid);
          canonVerts.push(v);
          canonToOrigVert.push(origIdx);
        }
        return cid;
      });

      const edgeMap = new Map<string, { count: number; rec: BoundaryEdgeRecord }>();
      for (const [a, b, c] of tris) {
        const ca = oldToCanon[a] ?? 0;
        const cb = oldToCanon[b] ?? 0;
        const cc = oldToCanon[c] ?? 0;
        for (const [cu, cv, rawU, rawV] of [
          [ca, cb, a, b],
          [cb, cc, b, c],
          [cc, ca, c, a],
        ] as Array<[number, number, number, number]>) {
          if (cu === cv) continue;
          const ek = cu < cv ? `${cu}:${cv}` : `${cv}:${cu}`;
          const existing = edgeMap.get(ek);
          if (existing) {
            existing.count += 1;
          } else {
            edgeMap.set(ek, { count: 1, rec: { cu, cv, rawU, rawV } });
          }
        }
      }

      const boundaryDirEdges: BoundaryEdgeRecord[] = [];
      for (const item of edgeMap.values()) {
        if (item.count === 1) {
          boundaryDirEdges.push(item.rec);
        }
      }

      const { splitsByDirEdge } = findBoundaryTJunctions(canonVerts, boundaryDirEdges);
      if (splitsByDirEdge.size === 0) break;

      let passSplits = 0;
      const nextTris: Array<[number, number, number]> = [];

      const resolveSplitVertex = (
        uIdx: number,
        vIdx: number,
        hit: TJunctionHit,
      ): number => {
        const origP = canonToOrigVert[hit.canonVert] ?? uIdx;
        if (!uvs) {
          return origP;
        }
        const uvU = uvs[uIdx] ?? [0, 0];
        const uvV = uvs[vIdx] ?? [0, 0];
        const uvOrig = uvs[origP] ?? [0, 0];
        const interpU = uvU[0] + (uvV[0] - uvU[0]) * hit.t;
        const interpV = uvU[1] + (uvV[1] - uvU[1]) * hit.t;
        if (Math.hypot(uvOrig[0] - interpU, uvOrig[1] - interpV) <= 1e-3) {
          return origP;
        }

        const newIdx = verts.length;
        const vp = verts[origP] ?? [0, 0, 0];
        verts.push([vp[0], vp[1], vp[2]]);
        uvs.push([interpU, interpV]);
        if (normals) {
          const nu = normals[uIdx] ?? [0, 1, 0];
          const nv = normals[vIdx] ?? [0, 1, 0];
          const lx = nu[0] + (nv[0] - nu[0]) * hit.t;
          const ly = nu[1] + (nv[1] - nu[1]) * hit.t;
          const lz = nu[2] + (nv[2] - nu[2]) * hit.t;
          const lLen = Math.hypot(lx, ly, lz);
          normals.push(lLen > 1e-9 ? [lx / lLen, ly / lLen, lz / lLen] : [0, 1, 0]);
        }
        if (colors) {
          const colU = colors[uIdx] ?? [1, 1, 1];
          const colV = colors[vIdx] ?? [1, 1, 1];
          colors.push([
            colU[0] + (colV[0] - colU[0]) * hit.t,
            colU[1] + (colV[1] - colU[1]) * hit.t,
            colU[2] + (colV[2] - colU[2]) * hit.t,
          ]);
        }
        return newIdx;
      };

      for (const tri of tris) {
        const [a, b, c] = tri;
        const ca = oldToCanon[a] ?? 0;
        const cb = oldToCanon[b] ?? 0;
        const cc = oldToCanon[c] ?? 0;

        const hitsAB = splitsByDirEdge.get(`${ca}:${cb}`);
        const hitsBC = splitsByDirEdge.get(`${cb}:${cc}`);
        const hitsCA = splitsByDirEdge.get(`${cc}:${ca}`);
        if (!hitsAB && !hitsBC && !hitsCA) {
          nextTris.push(tri);
          continue;
        }

        const savedVertsLen = verts.length;
        const sAB = hitsAB ? hitsAB.map((h) => resolveSplitVertex(a, b, h)) : [];
        const sBC = hitsBC ? hitsBC.map((h) => resolveSplitVertex(b, c, h)) : [];
        const sCA = hitsCA ? hitsCA.map((h) => resolveSplitVertex(c, a, h)) : [];

        const origVa = verts[a] as [number, number, number];
        const origVb = verts[b] as [number, number, number];
        const origVc = verts[c] as [number, number, number];
        const origNorm = computeFaceNormal(origVa, origVb, origVc);

        const subTris = subdivideTriangleByEdgeSplits(a, b, c, sAB, sBC, sCA);
        let allSubValid = true;
        for (const [sa, sb, sc] of subTris) {
          const va = verts[sa];
          const vb = verts[sb];
          const vc = verts[sc];
          if (!va || !vb || !vc || triangleArea(va, vb, vc) <= 1e-10) {
            allSubValid = false;
            break;
          }
          const sn = computeFaceNormal(va, vb, vc);
          const dot = sn[0] * origNorm[0] + sn[1] * origNorm[1] + sn[2] * origNorm[2];
          if (dot <= 0.05) {
            allSubValid = false;
            break;
          }
        }

        if (allSubValid) {
          for (const st of subTris) {
            nextTris.push(st);
          }
          const edgeHitsHere = (hitsAB ? 1 : 0) + (hitsBC ? 1 : 0) + (hitsCA ? 1 : 0);
          totalEdgesSplit += edgeHitsHere;
          const vertHitsHere = sAB.length + sBC.length + sCA.length;
          totalSplits += vertHitsHere;
          passSplits += vertHitsHere;
        } else {
          verts.length = savedVertsLen;
          if (normals) normals.length = savedVertsLen;
          if (uvs) uvs.length = savedVertsLen;
          if (colors) colors.length = savedVertsLen;
          nextTris.push(tri);
        }
      }

      tris = nextTris;
      if (passSplits === 0) break;
    }

    if (totalSplits > 0) {
      changes.push(
        `Stitched ${totalSplits} T-junction vertex/vertices across ${totalEdgesSplit} edge(s).`,
      );
    }
  }

  if (ops.has("split_non_manifold") && tris.length > 0) {
    // Pass A: Remove exact coincident duplicate faces with identical cyclic winding.
    const posToCanon = new Map<string, number>();
    const oldToCanon = verts.map((v) => {
      const k = posKey(v[0], v[1], v[2], 1e5);
      let cid = posToCanon.get(k);
      if (cid === undefined) {
        cid = posToCanon.size;
        posToCanon.set(k, cid);
      }
      return cid;
    });

    const cyclicTriKey = (a: number, b: number, c: number): string => {
      const k0 = `${a}:${b}:${c}`;
      const k1 = `${b}:${c}:${a}`;
      const k2 = `${c}:${a}:${b}`;
      let best = k0;
      if (k1 < best) best = k1;
      if (k2 < best) best = k2;
      return best;
    };

    const seenTriKeys = new Set<string>();
    const nonDupTris: Array<[number, number, number]> = [];
    let droppedDuplicateFaces = 0;
    for (const tri of tris) {
      const ca = oldToCanon[tri[0]] ?? 0;
      const cb = oldToCanon[tri[1]] ?? 0;
      const cc = oldToCanon[tri[2]] ?? 0;
      const triKey = cyclicTriKey(ca, cb, cc);
      if (seenTriKeys.has(triKey)) {
        droppedDuplicateFaces += 1;
        continue;
      }
      seenTriKeys.add(triKey);
      nonDupTris.push(tri);
    }
    if (nonDupTris.length > 0 && droppedDuplicateFaces > 0) {
      tris = nonDupTris;
    } else {
      droppedDuplicateFaces = 0;
    }

    // Pass B: Resolve topological non-manifold edges without ripping connected surfaces.
    const edgeFaces = new Map<string, number[]>();
    const canonVertTriCount = new Map<number, number>();
    const vToTris = new Map<number, Set<number>>();
    const triAreas: number[] = new Array(tris.length);
    const triNorms: Array<[number, number, number]> = new Array(tris.length);
    const edgeKey = (u: number, v: number): string => (u < v ? `${u}:${v}` : `${v}:${u}`);

    for (let fi = 0; fi < tris.length; fi += 1) {
      const [a, b, c] = tris[fi] as [number, number, number];
      const va = verts[a] as [number, number, number];
      const vb = verts[b] as [number, number, number];
      const vc = verts[c] as [number, number, number];
      triAreas[fi] = triangleArea(va, vb, vc);
      triNorms[fi] = computeFaceNormal(va, vb, vc);

      const uniqCanon = new Set<number>([
        oldToCanon[a] ?? -1,
        oldToCanon[b] ?? -1,
        oldToCanon[c] ?? -1,
      ]);
      for (const cid of uniqCanon) {
        if (cid >= 0) {
          canonVertTriCount.set(cid, (canonVertTriCount.get(cid) ?? 0) + 1);
        }
      }

      for (const vi of [a, b, c]) {
        let tset = vToTris.get(vi);
        if (!tset) {
          tset = new Set<number>();
          vToTris.set(vi, tset);
        }
        tset.add(fi);
      }

      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as Array<[number, number]>) {
        if (u === v) continue;
        const ek = edgeKey(u, v);
        const list = edgeFaces.get(ek);
        if (list) list.push(fi);
        else edgeFaces.set(ek, [fi]);
      }
    }

    const dupVertex = (vi: number): number => {
      const nextIdx = verts.length;
      const vp = verts[vi] ?? [0, 0, 0];
      verts.push([vp[0], vp[1], vp[2]]);
      if (normals) {
        const np = normals[vi] ?? [0, 1, 0];
        normals.push([np[0], np[1], np[2]]);
      }
      if (uvs) {
        const up = uvs[vi] ?? [0, 0];
        uvs.push([up[0], up[1]]);
      }
      if (colors) {
        const cp = colors[vi] ?? [1, 1, 1];
        colors.push([cp[0], cp[1], cp[2]]);
      }
      vToTris.set(nextIdx, new Set<number>());
      return nextIdx;
    };

    const triDirOnEdge = (fi: number, u: number, v: number): 1 | -1 | 0 => {
      const [a, b, c] = tris[fi] as [number, number, number];
      if ((a === u && b === v) || (b === u && c === v) || (c === u && a === v)) return 1;
      if ((a === v && b === u) || (b === v && c === u) || (c === v && a === u)) return -1;
      return 0;
    };

    const finDropped = new Set<number>();
    let detachedFaces = 0;

    // Collect connected face fan around anchorVert without crossing edge (anchorVert, skipVert)
    // or merging into bestA / bestB.
    const collectLocalFan = (
      startTri: number,
      anchorVert: number,
      skipVert: number,
      bestA: number,
      bestB: number,
    ): Set<number> => {
      const fan = new Set<number>([startTri]);
      const queue: number[] = [startTri];
      const incident = vToTris.get(anchorVert);
      if (!incident) return fan;

      while (queue.length > 0) {
        const curr = queue.pop() as number;
        const [ta, tb, tc] = tris[curr] as [number, number, number];
        const others = [ta, tb, tc].filter((x) => x !== anchorVert && x !== skipVert);
        for (const ov of others) {
          for (const nxt of incident) {
            if (nxt === bestA || nxt === bestB || finDropped.has(nxt) || fan.has(nxt)) {
              continue;
            }
            const [na, nb, nc] = tris[nxt] as [number, number, number];
            if (na === ov || nb === ov || nc === ov) {
              fan.add(nxt);
              queue.push(nxt);
            }
          }
        }
      }
      return fan;
    };

    const detachVertexFan = (
      fan: Set<number>,
      oldVert: number,
    ): void => {
      const newVert = dupVertex(oldVert);
      const oldSet = vToTris.get(oldVert);
      const newSet = vToTris.get(newVert);
      for (const fi of fan) {
        const tri = tris[fi] as [number, number, number];
        for (let col = 0; col < 3; col += 1) {
          if (tri[col] === oldVert) tri[col] = newVert;
        }
        oldSet?.delete(fi);
        newSet?.add(fi);
      }
    };

    for (const [ek, rawList] of edgeFaces.entries()) {
      if (rawList.length <= 2) continue;
      const parts = ek.split(":");
      const eu = Number(parts[0]);
      const ev = Number(parts[1]);

      const active = rawList.filter(
        (fi) => !finDropped.has(fi) && triDirOnEdge(fi, eu, ev) !== 0,
      );
      if (active.length <= 2) continue;

      let maxPairArea = 1e-12;
      for (let i = 0; i < active.length; i += 1) {
        for (let j = i + 1; j < active.length; j += 1) {
          const sumA = (triAreas[active[i] as number] ?? 0) + (triAreas[active[j] as number] ?? 0);
          if (sumA > maxPairArea) maxPairArea = sumA;
        }
      }

      let bestA = active[0] as number;
      let bestB = active[1] as number;
      let bestScore = -Infinity;

      for (let i = 0; i < active.length; i += 1) {
        const fa = active[i] as number;
        const na = triNorms[fa] as [number, number, number];
        const da = triDirOnEdge(fa, eu, ev);
        for (let j = i + 1; j < active.length; j += 1) {
          const fb = active[j] as number;
          const nb = triNorms[fb] as [number, number, number];
          const db = triDirOnEdge(fb, eu, ev);
          const oppositeBonus = da * db === -1 ? 2.0 : 0.0;
          const smoothDot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
          const areaTie =
            0.1 * (((triAreas[fa] ?? 0) + (triAreas[fb] ?? 0)) / maxPairArea);
          const score = oppositeBonus + smoothDot + areaTie;
          if (score > bestScore) {
            bestScore = score;
            bestA = fa;
            bestB = fb;
          }
        }
      }

      const avgBestArea = 0.5 * ((triAreas[bestA] ?? 0) + (triAreas[bestB] ?? 0));

      for (const fx of active) {
        if (fx === bestA || fx === bestB || finDropped.has(fx)) continue;
        // Re-check because an earlier fan detach may have already freed fx from (eu, ev).
        if (triDirOnEdge(fx, eu, ev) === 0) continue;

        const [ta, tb, tc] = tris[fx] as [number, number, number];
        const otherEdges = [
          [ta, tb],
          [tb, tc],
          [tc, ta],
        ].filter(([x, y]) => edgeKey(x as number, y as number) !== ek);

        const thirdVert = [ta, tb, tc].find((v) => v !== eu && v !== ev);
        const thirdCanonCount =
          thirdVert !== undefined ? (canonVertTriCount.get(oldToCanon[thirdVert] ?? -1) ?? 0) : 0;

        const isIsolatedFin =
          otherEdges.length === 2 &&
          otherEdges.every(
            ([x, y]) => (edgeFaces.get(edgeKey(x as number, y as number))?.length ?? 0) === 1,
          ) &&
          thirdCanonCount === 1 &&
          (triAreas[fx] ?? 0) <= avgBestArea;

        if (isIsolatedFin && tris.length - finDropped.size > 1) {
          finDropped.add(fx);
          for (const vi of [ta, tb, tc]) {
            vToTris.get(vi)?.delete(fx);
          }
        } else {
          // Detach excess sheet fan around eu and ev so connected sheet neighbors stay welded.
          const fanU = collectLocalFan(fx, eu, ev, bestA, bestB);
          const fanV = collectLocalFan(fx, ev, eu, bestA, bestB);
          detachVertexFan(fanU, eu);
          detachVertexFan(fanV, ev);
          detachedFaces += 1;
        }
      }
    }

    if (finDropped.size > 0 && tris.length - finDropped.size > 0) {
      tris = tris.filter((_tri, idx) => !finDropped.has(idx));
    }

    const totalRemoved = droppedDuplicateFaces + finDropped.size;
    if (totalRemoved > 0 && detachedFaces > 0) {
      changes.push(
        `Removed ${totalRemoved} duplicate/fin triangle(s) and detached ${detachedFaces} non-manifold seam face(s).`,
      );
    } else if (totalRemoved > 0) {
      changes.push(`Removed ${totalRemoved} duplicate/fin triangle(s).`);
    } else if (detachedFaces > 0) {
      changes.push(
        `Detached ${detachedFaces} non-manifold seam face(s) without removing surface geometry.`,
      );
    }
  }

  if (ops.has("drop_loose_parts") && tris.length > 0) {
    const vToTris = new Map<string, number[]>();
    for (let ti = 0; ti < tris.length; ti += 1) {
      const tri = tris[ti] as [number, number, number];
      for (const vi of tri) {
        const v = verts[vi] as [number, number, number];
        const k = posKey(v[0], v[1], v[2], 1e5);
        const list = vToTris.get(k);
        if (list) list.push(ti);
        else vToTris.set(k, [ti]);
      }
    }
    const comp = new Int32Array(tris.length).fill(-1);
    const comps: number[][] = [];
    for (let s = 0; s < tris.length; s += 1) {
      if (comp[s] !== -1) continue;
      const cid = comps.length;
      const members: number[] = [];
      const queue = [s];
      comp[s] = cid;
      while (queue.length > 0) {
        const curr = queue.pop() as number;
        members.push(curr);
        const tri = tris[curr] as [number, number, number];
        for (const vi of tri) {
          const v = verts[vi] as [number, number, number];
          const nbrs = vToTris.get(posKey(v[0], v[1], v[2], 1e5)) ?? [];
          for (const nxt of nbrs) {
            if (comp[nxt] === -1) {
              comp[nxt] = cid;
              queue.push(nxt);
            }
          }
        }
      }
      comps.push(members);
    }
    if (comps.length > 1) {
      const maxCompFaces = comps.reduce((m, c) => (c.length > m ? c.length : m), 0);
      const keepSet = new Set<number>();
      let droppedComps = 0;
      for (const members of comps) {
        if (isStrayLooseShell(members.length, maxCompFaces)) {
          droppedComps += 1;
        } else {
          for (const ti of members) {
            keepSet.add(ti);
          }
        }
      }
      if (droppedComps > 0 && keepSet.size > 0) {
        const droppedTris = tris.length - keepSet.size;
        tris = tris.filter((_tri, idx) => keepSet.has(idx));
        changes.push(`Removed ${droppedComps} stray loose shard(s) (${droppedTris} tris).`);
      }
    }
  }

  if (ops.has("fill_small_holes") && tris.length > 0) {
    // Weld spatially when detecting boundary edges, then trace closed loops up to 16 edges.
    const posToCanon = new Map<string, number>();
    const canonVerts: Array<[number, number, number]> = [];
    const canonToOrigVert: number[] = [];
    const oldToCanon = verts.map((v, origIdx) => {
      const k = posKey(v[0], v[1], v[2], 1e5);
      let cid = posToCanon.get(k);
      if (cid === undefined) {
        cid = canonVerts.length;
        posToCanon.set(k, cid);
        canonVerts.push(v);
        canonToOrigVert.push(origIdx);
      }
      return cid;
    });

    const edgeDirs = new Map<string, Array<[number, number]>>();
    for (const [a, b, c] of tris) {
      const ca = oldToCanon[a] ?? 0;
      const cb = oldToCanon[b] ?? 0;
      const cc = oldToCanon[c] ?? 0;
      for (const [u, v] of [
        [ca, cb],
        [cb, cc],
        [cc, ca],
      ] as Array<[number, number]>) {
        if (u === v) continue;
        const ek = u < v ? `${u}:${v}` : `${v}:${u}`;
        const list = edgeDirs.get(ek);
        if (list) list.push([u, v]);
        else edgeDirs.set(ek, [[u, v]]);
      }
    }

    const boundaryEdges: Array<[number, number]> = [];
    const outgoing = new Map<number, number[]>();
    for (const list of edgeDirs.values()) {
      if (list.length === 1) {
        const [u, v] = list[0] as [number, number];
        const edgeIdx = boundaryEdges.length;
        boundaryEdges.push([u, v]);
        const out = outgoing.get(u);
        if (out) out.push(edgeIdx);
        else outgoing.set(u, [edgeIdx]);
      }
    }

    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;
    for (const cv of canonVerts) {
      if (cv[0] < cMinX) cMinX = cv[0];
      if (cv[1] < cMinY) cMinY = cv[1];
      if (cv[2] < cMinZ) cMinZ = cv[2];
      if (cv[0] > cMaxX) cMaxX = cv[0];
      if (cv[1] > cMaxY) cMaxY = cv[1];
      if (cv[2] > cMaxZ) cMaxZ = cv[2];
    }
    const canonDiag = Math.max(Math.hypot(cMaxX - cMinX, cMaxY - cMinY, cMaxZ - cMinZ), 1e-3);
    const gridCellSize = Math.max(canonDiag * 0.04, 1e-3);
    const canonGrid = new Map<string, number[]>();
    for (let ci = 0; ci < canonVerts.length; ci += 1) {
      const cv = canonVerts[ci] as [number, number, number];
      const gx = Math.floor(cv[0] / gridCellSize);
      const gy = Math.floor(cv[1] / gridCellSize);
      const gz = Math.floor(cv[2] / gridCellSize);
      const gk = `${gx},${gy},${gz}`;
      const list = canonGrid.get(gk);
      if (list) list.push(ci);
      else canonGrid.set(gk, [ci]);
    }

    const hasInteriorOccupancy = (
      loopSet: Set<number>,
      center: [number, number, number],
      maxRadSq: number,
    ): boolean => {
      const thresholdSq = 0.5625 * maxRadSq;
      if (thresholdSq <= 1e-12) return false;
      const rad = Math.sqrt(thresholdSq);
      const span = Math.ceil(rad / gridCellSize);
      if (span <= 6) {
        const cx0 = Math.floor((center[0] - rad) / gridCellSize);
        const cx1 = Math.floor((center[0] + rad) / gridCellSize);
        const cy0 = Math.floor((center[1] - rad) / gridCellSize);
        const cy1 = Math.floor((center[1] + rad) / gridCellSize);
        const cz0 = Math.floor((center[2] - rad) / gridCellSize);
        const cz1 = Math.floor((center[2] + rad) / gridCellSize);
        for (let gx = cx0; gx <= cx1; gx += 1) {
          for (let gy = cy0; gy <= cy1; gy += 1) {
            for (let gz = cz0; gz <= cz1; gz += 1) {
              const bucket = canonGrid.get(`${gx},${gy},${gz}`);
              if (!bucket) continue;
              for (const ci of bucket) {
                if (loopSet.has(ci)) continue;
                const pv = canonVerts[ci] as [number, number, number];
                const dx = pv[0] - center[0];
                const dy = pv[1] - center[1];
                const dz = pv[2] - center[2];
                if (dx * dx + dy * dy + dz * dz < thresholdSq) return true;
              }
            }
          }
        }
        return false;
      }
      for (let ci = 0; ci < canonVerts.length; ci += 1) {
        if (loopSet.has(ci)) continue;
        const pv = canonVerts[ci] as [number, number, number];
        const dx = pv[0] - center[0];
        const dy = pv[1] - center[1];
        const dz = pv[2] - center[2];
        if (dx * dx + dy * dy + dz * dz < thresholdSq) return true;
      }
      return false;
    };

    const used = new Array<boolean>(boundaryEdges.length).fill(false);
    let filled = 0;
    for (let si = 0; si < boundaryEdges.length; si += 1) {
      if (used[si]) continue;
      used[si] = true;
      const [su, firstV] = boundaryEdges[si] as [number, number];
      const loop: number[] = [su];
      let currV = firstV;
      while (currV !== su) {
        loop.push(currV);
        const candidates = outgoing.get(currV) ?? [];
        const nextIdx = candidates.find((idx) => !used[idx]);
        if (nextIdx === undefined) break;
        used[nextIdx] = true;
        currV = (boundaryEdges[nextIdx] as [number, number])[1];
      }
      if (currV === su && loop.length >= 3 && loop.length <= 16) {
        if (loop.length === 3) {
          const o0 = canonToOrigVert[loop[0] as number] ?? 0;
          const o1 = canonToOrigVert[loop[1] as number] ?? 0;
          const o2 = canonToOrigVert[loop[2] as number] ?? 0;
          const va = verts[o1];
          const vb = verts[o0];
          const vc = verts[o2];
          if (
            o0 !== o1 &&
            o1 !== o2 &&
            o0 !== o2 &&
            va &&
            vb &&
            vc &&
            triangleArea(va, vb, vc) > 1e-10
          ) {
            tris.push([o1, o0, o2]);
            filled += 1;
          }
        } else {
          const origLoop = loop.map((ci) => canonToOrigVert[ci] ?? 0);
          if (new Set(origLoop).size !== origLoop.length) {
            continue;
          }
          const cx =
            loop.reduce((acc, ci) => acc + (canonVerts[ci]?.[0] ?? 0), 0) / loop.length;
          const cy =
            loop.reduce((acc, ci) => acc + (canonVerts[ci]?.[1] ?? 0), 0) / loop.length;
          const cz =
            loop.reduce((acc, ci) => acc + (canonVerts[ci]?.[2] ?? 0), 0) / loop.length;
          const center: [number, number, number] = [cx, cy, cz];

          let maxLoopRadSq = 0;
          for (const ci of loop) {
            const pv = canonVerts[ci] as [number, number, number];
            const dx = pv[0] - cx;
            const dy = pv[1] - cy;
            const dz = pv[2] - cz;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > maxLoopRadSq) maxLoopRadSq = d2;
          }
          if (hasInteriorOccupancy(new Set(loop), center, maxLoopRadSq)) {
            continue;
          }

          let allFanValid = true;
          for (let li = 0; li < origLoop.length; li += 1) {
            const u = origLoop[li] as number;
            const v = origLoop[(li + 1) % origLoop.length] as number;
            const vu = verts[u];
            const vv = verts[v];
            if (u === v || !vu || !vv || triangleArea(center, vv, vu) <= 1e-10) {
              allFanValid = false;
              break;
            }
          }

          if (allFanValid) {
            const base = verts.length;
            verts.push(center);

            if (normals) {
              let anx = 0;
              let any = 0;
              let anz = 0;
              for (const vi of origLoop) {
                const n = normals[vi] ?? [0, 1, 0];
                anx += n[0];
                any += n[1];
                anz += n[2];
              }
              const nLen = Math.hypot(anx, any, anz);
              if (nLen > 1e-6) {
                normals.push([anx / nLen, any / nLen, anz / nLen]);
              } else {
                normals.push([0, 1, 0]);
                dirtyNormalVerts.add(base);
              }
            }
            if (uvs) {
              const avgU =
                origLoop.reduce((acc, vi) => acc + (uvs?.[vi]?.[0] ?? 0), 0) / origLoop.length;
              const avgV =
                origLoop.reduce((acc, vi) => acc + (uvs?.[vi]?.[1] ?? 0), 0) / origLoop.length;
              uvs.push([avgU, avgV]);
            }
            if (colors) {
              const avgR =
                origLoop.reduce((acc, vi) => acc + (colors?.[vi]?.[0] ?? 1), 0) / origLoop.length;
              const avgG =
                origLoop.reduce((acc, vi) => acc + (colors?.[vi]?.[1] ?? 1), 0) / origLoop.length;
              const avgB =
                origLoop.reduce((acc, vi) => acc + (colors?.[vi]?.[2] ?? 1), 0) / origLoop.length;
              colors.push([avgR, avgG, avgB]);
            }

            for (let li = 0; li < origLoop.length; li += 1) {
              const u = origLoop[li] as number;
              const v = origLoop[(li + 1) % origLoop.length] as number;
              tris.push([base, v, u]);
            }
            filled += 1;
          }
        }
      }
    }
    if (filled > 0) {
      changes.push(`Filled ${filled} small open boundary loop(s).`);
    }
  }

  if (ops.has("drop_degenerate") && tris.length > 0) {
    const beforePost = tris.length;
    tris = tris.filter(([a, b, c]) => {
      if (a === b || b === c || a === c) return false;
      const va = verts[a];
      const vb = verts[b];
      const vc = verts[c];
      return Boolean(va && vb && vc && triangleArea(va, vb, vc) > 1e-10);
    });
    const droppedPost = beforePost - tris.length;
    if (droppedPost > 0) {
      changes.push(`Dropped ${droppedPost} post-repair degenerate triangle(s).`);
    }
  }

  if (ops.has("fix_winding") && tris.length > 0) {
    const posToCanon = new Map<string, number>();
    const oldToCanon = verts.map((v) => {
      const k = posKey(v[0], v[1], v[2], 1e5);
      let cid = posToCanon.get(k);
      if (cid === undefined) {
        cid = posToCanon.size;
        posToCanon.set(k, cid);
      }
      return cid;
    });

    const triAreas: number[] = tris.map(([a, b, c]) => {
      const va = verts[a];
      const vb = verts[b];
      const vc = verts[c];
      return va && vb && vc ? triangleArea(va, vb, vc) : 0;
    });

    const edgeToTris = new Map<string, number[]>();
    const edgeKey = (u: number, v: number): string => (u < v ? `${u}:${v}` : `${v}:${u}`);
    const triEdges = (ti: number): Array<{ ek: string; u: number; v: number }> => {
      const tri = tris[ti] as [number, number, number];
      const ca = oldToCanon[tri[0]] ?? 0;
      const cb = oldToCanon[tri[1]] ?? 0;
      const cc = oldToCanon[tri[2]] ?? 0;
      return [
        { ek: edgeKey(ca, cb), u: ca, v: cb },
        { ek: edgeKey(cb, cc), u: cb, v: cc },
        { ek: edgeKey(cc, ca), u: cc, v: ca },
      ];
    };

    for (let ti = 0; ti < tris.length; ti += 1) {
      for (const e of triEdges(ti)) {
        if (e.u === e.v) continue;
        const list = edgeToTris.get(e.ek);
        if (list) list.push(ti);
        else edgeToTris.set(e.ek, [ti]);
      }
    }

    const triOrder = Array.from({ length: tris.length }, (_unused, idx) => idx).sort(
      (a, b) => (triAreas[b] ?? 0) - (triAreas[a] ?? 0),
    );
    const visited = new Uint8Array(tris.length);
    const flippedFlags = new Uint8Array(tris.length);

    for (const start of triOrder) {
      if (visited[start]) continue;
      visited[start] = 1;
      const queue: number[] = [start];
      const componentTris: number[] = [];
      let isClosed = true;

      while (queue.length > 0) {
        const curr = queue.pop() as number;
        componentTris.push(curr);
        const currDirected = triEdges(curr);
        for (const ce of currDirected) {
          if (ce.u === ce.v) continue;
          const adj = edgeToTris.get(ce.ek) ?? [];
          if (adj.length !== 2) {
            isClosed = false;
            continue;
          }
          const other = adj[0] === curr ? adj[1] : adj[0];
          if (other === undefined || visited[other]) continue;

          // Match consistent orientation: shared manifold edge must run in opposite direction.
          const otherDirected = triEdges(other);
          const matching = otherDirected.find((oe) => oe.ek === ce.ek);
          if (matching && matching.u === ce.u && matching.v === ce.v) {
            const tri = tris[other] as [number, number, number];
            tris[other] = [tri[0], tri[2], tri[1]];
            flippedFlags[other] = flippedFlags[other] ? 0 : 1;
          }
          visited[other] = 1;
          queue.push(other);
        }
      }

      if (isClosed && componentTris.length >= 4) {
        let vol6 = 0;
        for (const ti of componentTris) {
          const [a, b, c] = tris[ti] as [number, number, number];
          const v0 = verts[a] as [number, number, number];
          const v1 = verts[b] as [number, number, number];
          const v2 = verts[c] as [number, number, number];
          const cx = v1[1] * v2[2] - v1[2] * v2[1];
          const cy = v1[2] * v2[0] - v1[0] * v2[2];
          const cz = v1[0] * v2[1] - v1[1] * v2[0];
          vol6 += v0[0] * cx + v0[1] * cy + v0[2] * cz;
        }
        if (vol6 < -1e-12) {
          for (const ti of componentTris) {
            const tri = tris[ti] as [number, number, number];
            tris[ti] = [tri[0], tri[2], tri[1]];
            flippedFlags[ti] = flippedFlags[ti] ? 0 : 1;
          }
        }
      } else if (!isClosed && componentTris.length > 1) {
        // Open shell safeguard: keep majority surface orientation, flip only minority inverted faces.
        let flippedArea = 0;
        let keptArea = 0;
        for (const ti of componentTris) {
          const area = triAreas[ti] ?? 0;
          if (flippedFlags[ti]) flippedArea += area;
          else keptArea += area;
        }
        if (flippedArea > keptArea + 1e-12) {
          for (const ti of componentTris) {
            const tri = tris[ti] as [number, number, number];
            tris[ti] = [tri[0], tri[2], tri[1]];
            flippedFlags[ti] = flippedFlags[ti] ? 0 : 1;
          }
        }
      }
    }

    let flippedCount = 0;
    for (let i = 0; i < flippedFlags.length; i += 1) {
      if (flippedFlags[i]) {
        flippedCount += 1;
        const tri = tris[i] as [number, number, number];
        dirtyNormalVerts.add(tri[0]);
        dirtyNormalVerts.add(tri[1]);
        dirtyNormalVerts.add(tri[2]);
      }
    }
    if (flippedCount > 0) {
      changes.push(`Reoriented ${flippedCount} triangle(s) for consistent outward winding.`);
    }
  }

  // Fast-path when zero topology/winding modifications occurred and source already has normals.
  if (changes.length === 0 && hadNormals) {
    const cleanClone = geom.clone();
    geom.dispose();
    return cleanClone;
  }

  // Compact unreferenced vertices cleanly while preserving artist attributes.
  const usedMap = new Map<number, number>();
  const finalVerts: Array<[number, number, number]> = [];
  const finalNormals: Array<[number, number, number]> | null = normals ? [] : null;
  const finalUvs: Array<[number, number]> | null = uvs ? [] : null;
  const finalColors: Array<[number, number, number]> | null = colors ? [] : null;
  const finalTriTuples: Array<[number, number, number]> = [];
  const finalTris: number[] = [];
  const compactedDirty = new Set<number>();

  for (const [a, b, c] of tris) {
    const mappedTri: [number, number, number] = [0, 0, 0];
    const cornerSrc: [number, number, number] = [a, b, c];
    for (let ci = 0; ci < 3; ci += 1) {
      const oldIdx = cornerSrc[ci] as number;
      let mapped = usedMap.get(oldIdx);
      if (mapped === undefined) {
        mapped = finalVerts.length;
        usedMap.set(oldIdx, mapped);
        finalVerts.push(verts[oldIdx] ?? [0, 0, 0]);
        if (finalNormals && normals) {
          finalNormals.push(normals[oldIdx] ?? [0, 1, 0]);
        }
        if (finalUvs && uvs) {
          finalUvs.push(uvs[oldIdx] ?? [0, 0]);
        }
        if (finalColors && colors) {
          finalColors.push(colors[oldIdx] ?? [1, 1, 1]);
        }
        if (dirtyNormalVerts.has(oldIdx)) {
          compactedDirty.add(mapped);
        }
      }
      mappedTri[ci] = mapped;
      finalTris.push(mapped);
    }
    finalTriTuples.push(mappedTri);
  }

  let outputNormals: Array<[number, number, number]>;
  if (!finalNormals) {
    outputNormals = computeSmoothWeldedNormals(finalVerts, finalTriTuples, 0.5);
  } else if (compactedDirty.size > 0) {
    const smoothNormals = computeSmoothWeldedNormals(finalVerts, finalTriTuples, 0.5);
    outputNormals = finalNormals.map((n, vi) =>
      compactedDirty.has(vi) ? smoothNormals[vi] ?? n : n,
    );
  } else {
    outputNormals = finalNormals;
  }

  const outGeom = new THREE.BufferGeometry();
  const flatPos = new Float32Array(finalVerts.length * 3);
  const flatNormal = new Float32Array(finalVerts.length * 3);
  for (let i = 0; i < finalVerts.length; i += 1) {
    const p = finalVerts[i] as [number, number, number];
    flatPos[i * 3] = p[0];
    flatPos[i * 3 + 1] = p[1];
    flatPos[i * 3 + 2] = p[2];

    const n = outputNormals[i] as [number, number, number];
    flatNormal[i * 3] = n[0];
    flatNormal[i * 3 + 1] = n[1];
    flatNormal[i * 3 + 2] = n[2];
  }
  outGeom.setAttribute("position", new THREE.BufferAttribute(flatPos, 3));
  outGeom.setAttribute("normal", new THREE.BufferAttribute(flatNormal, 3));
  outGeom.setIndex(finalTris);

  if (finalUvs) {
    const flatUv = new Float32Array(finalUvs.length * 2);
    for (let i = 0; i < finalUvs.length; i += 1) {
      const uv = finalUvs[i] as [number, number];
      flatUv[i * 2] = uv[0];
      flatUv[i * 2 + 1] = uv[1];
    }
    outGeom.setAttribute("uv", new THREE.BufferAttribute(flatUv, 2));
  }

  if (finalColors) {
    const flatColor = new Float32Array(finalColors.length * 3);
    for (let i = 0; i < finalColors.length; i += 1) {
      const col = finalColors[i] as [number, number, number];
      flatColor[i * 3] = col[0];
      flatColor[i * 3 + 1] = col[1];
      flatColor[i * 3 + 2] = col[2];
    }
    outGeom.setAttribute("color", new THREE.BufferAttribute(flatColor, 3));
  }

  geom.dispose();
  return outGeom;
}

export function applyClientSideRepair(
  root: THREE.Object3D,
  operations: RepairOpName[],
): { repairedRoot: THREE.Object3D; changes: string[] } {
  const repairedRoot = cloneThreeObject(root);
  const ops = new Set<RepairOpName>(operations);
  const changes: string[] = [];

  repairedRoot.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry instanceof THREE.BufferGeometry) {
      child.geometry = repairBufferGeometry(child.geometry, ops, changes);
    }
  });

  if (ops.has("fix_winding") && changes.length === 0) {
    changes.push("Recomputed vertex normals.");
  }

  return { repairedRoot, changes };
}

export type ExportFormat = "glb" | "obj";

export function buildExportFilename(title: string, format: ExportFormat): string {
  const withoutExt = title.replace(/\.(glb|gltf|obj)\b/gi, "");
  const slug = withoutExt
    .trim()
    .replace(/[^a-z0-9]+/gi, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase();
  const base = slug.length > 0 ? slug : "mesh";
  return `${base}.${format}`;
}

function disposeObjectMaterialsAndGeoms(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      if (Array.isArray(child.material)) {
        for (const m of child.material) m.dispose();
      } else if (child.material) {
        child.material.dispose();
      }
    }
  });
}

function buildCleanExportClone(root: THREE.Object3D): THREE.Object3D {
  return cloneThreeObject(root);
}

export async function exportThreeObjectToGlb(root: THREE.Object3D): Promise<ArrayBuffer> {
  const exportRoot = buildCleanExportClone(root);
  const exporter = new GLTFExporter();
  try {
    const result = await new Promise<ArrayBuffer | Record<string, unknown>>(
      (resolve, reject) => {
        exporter.parse(
          exportRoot,
          (output) => resolve(output as ArrayBuffer | Record<string, unknown>),
          (err) => reject(err instanceof Error ? err : new Error("Failed to export GLB.")),
          { binary: true },
        );
      },
    );
    if (result instanceof ArrayBuffer) {
      return result;
    }
    const jsonBytes = new TextEncoder().encode(JSON.stringify(result));
    return jsonBytes.buffer;
  } finally {
    disposeObjectMaterialsAndGeoms(exportRoot);
  }
}

export function exportThreeObjectToObj(root: THREE.Object3D): string {
  const exportRoot = buildCleanExportClone(root);
  try {
    exportRoot.updateMatrixWorld(true);
    const lines: string[] = ["# Exported by AI 3D Platform (welded vertex positions)"];
    let vOffset = 0;
    let vtOffset = 0;
    let vnOffset = 0;
    let meshIdx = 0;

    const tmpPos = new THREE.Vector3();
    const tmpNorm = new THREE.Vector3();
    const normalMatrixWorld = new THREE.Matrix3();

    exportRoot.traverse((child) => {
      if (!(child instanceof THREE.Mesh) || !(child.geometry instanceof THREE.BufferGeometry)) {
        return;
      }
      const geom = child.geometry;
      const posAttr = geom.getAttribute("position");
      if (!posAttr || posAttr.count === 0) return;

      meshIdx += 1;
      const meshName = child.name && child.name.trim().length > 0 ? child.name.trim() : `Mesh_${meshIdx}`;
      lines.push(`o ${meshName.replace(/\s+/g, "_")}`);

      const uvAttr = geom.getAttribute("uv");
      const normAttr = geom.getAttribute("normal");
      const indexAttr = geom.getIndex();

      // Deduplicate world-space vertex positions so UV/normal splits never rip faces apart in OBJ.
      const posToObjIdx = new Map<string, number>();
      const vertToObjPos = new Int32Array(posAttr.count);
      let localPosCount = 0;

      for (let i = 0; i < posAttr.count; i += 1) {
        tmpPos.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(child.matrixWorld);
        const pk = posKey(tmpPos.x, tmpPos.y, tmpPos.z, 1e5);
        let objIdx = posToObjIdx.get(pk);
        if (objIdx === undefined) {
          localPosCount += 1;
          objIdx = vOffset + localPosCount;
          posToObjIdx.set(pk, objIdx);
          lines.push(`v ${tmpPos.x} ${tmpPos.y} ${tmpPos.z}`);
        }
        vertToObjPos[i] = objIdx;
      }

      if (uvAttr) {
        for (let i = 0; i < uvAttr.count; i += 1) {
          lines.push(`vt ${uvAttr.getX(i)} ${uvAttr.getY(i)}`);
        }
      }

      if (normAttr) {
        normalMatrixWorld.getNormalMatrix(child.matrixWorld);
        for (let i = 0; i < normAttr.count; i += 1) {
          tmpNorm
            .set(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i))
            .applyMatrix3(normalMatrixWorld)
            .normalize();
          lines.push(`vn ${tmpNorm.x} ${tmpNorm.y} ${tmpNorm.z}`);
        }
      }

      const triCount = indexAttr
        ? Math.floor(indexAttr.count / 3)
        : Math.floor(posAttr.count / 3);
      for (let t = 0; t < triCount; t += 1) {
        const ia = indexAttr ? indexAttr.getX(t * 3) : t * 3;
        const ib = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
        const ic = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;
        const pa = vertToObjPos[ia] ?? 0;
        const pb = vertToObjPos[ib] ?? 0;
        const pc = vertToObjPos[ic] ?? 0;
        if (pa === 0 || pb === 0 || pc === 0 || pa === pb || pb === pc || pa === pc) {
          continue;
        }
        const fmt = (rawIdx: number, pIdx: number): string => {
          if (!uvAttr && !normAttr) return `${pIdx}`;
          const vtStr = uvAttr ? `${vtOffset + rawIdx + 1}` : "";
          const vnStr = normAttr ? `/${vnOffset + rawIdx + 1}` : "";
          return `${pIdx}/${vtStr}${vnStr}`;
        };
        lines.push(`f ${fmt(ia, pa)} ${fmt(ib, pb)} ${fmt(ic, pc)}`);
      }

      vOffset += localPosCount;
      if (uvAttr) vtOffset += uvAttr.count;
      if (normAttr) vnOffset += normAttr.count;
    });

    return `${lines.join("\n")}\n`;
  } finally {
    disposeObjectMaterialsAndGeoms(exportRoot);
  }
}

export interface MeshIntelligenceSummary {
  symmetryPct: number;
  upAxisStatus: "+Y Up" | "Check Up-Axis (Try Rot X 90°)";
  poseEstimate: "T-Pose" | "A-Pose" | "Custom / Compact";
  assetHint: "Humanoid Candidate" | "Check Orientation" | "Non-Humanoid / Prop";
  actionHint: string | null;
}

export function bakeTransformIntoObject(
  root: THREE.Object3D,
  worldTransform: THREE.Matrix4,
): THREE.Object3D {
  const cloned = cloneThreeObject(root);
  cloned.updateMatrixWorld(true);
  const invWorld = new THREE.Matrix4();
  const localMat = new THREE.Matrix4();

  cloned.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry instanceof THREE.BufferGeometry) {
      invWorld.copy(child.matrixWorld).invert();
      localMat.copy(invWorld).multiply(worldTransform).multiply(child.matrixWorld);
      child.geometry.applyMatrix4(localMat);
      child.geometry.computeBoundingBox();
      child.geometry.computeBoundingSphere();
    }
  });
  return cloned;
}

export function rotateObject90(
  root: THREE.Object3D,
  axis: "x" | "y" | "z",
  quarterTurns: 1 | -1 | 2,
): THREE.Object3D {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const center = box.isEmpty() ? new THREE.Vector3() : box.getCenter(new THREE.Vector3());
  const angle = quarterTurns * (Math.PI * 0.5);

  const toOrigin = new THREE.Matrix4().makeTranslation(-center.x, -center.y, -center.z);
  const rot =
    axis === "x"
      ? new THREE.Matrix4().makeRotationX(angle)
      : axis === "y"
        ? new THREE.Matrix4().makeRotationY(angle)
        : new THREE.Matrix4().makeRotationZ(angle);
  const back = new THREE.Matrix4().makeTranslation(center.x, center.y, center.z);

  const worldTransform = back.multiply(rot).multiply(toOrigin);
  const rotated = bakeTransformIntoObject(root, worldTransform);
  rotated.updateMatrixWorld(true);
  const postBox = new THREE.Box3().setFromObject(rotated);
  if (!postBox.isEmpty() && Math.abs(postBox.min.y) > 1e-4) {
    return bakeTransformIntoObject(rotated, new THREE.Matrix4().makeTranslation(0, -postBox.min.y, 0));
  }
  return rotated;
}

export function centerObjectXZ(root: THREE.Object3D): THREE.Object3D {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  if (box.isEmpty()) {
    return cloneThreeObject(root);
  }
  const center = box.getCenter(new THREE.Vector3());
  const worldTransform = new THREE.Matrix4().makeTranslation(-center.x, -box.min.y, -center.z);
  return bakeTransformIntoObject(root, worldTransform);
}

export function normalizeAndFloorCharacter(root: THREE.Object3D): {
  object: THREE.Object3D;
  scaleFactor: number;
  originalHeight: number;
  finalHeight: number;
} {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  if (box.isEmpty()) {
    return {
      object: cloneThreeObject(root),
      scaleFactor: 1,
      originalHeight: 0,
      finalHeight: 0,
    };
  }
  const size = box.getSize(new THREE.Vector3());
  const originalHeight = Math.max(size.y, 0);
  const maxExtent = Math.max(size.x, size.y, size.z);
  const scaleFactor =
    maxExtent > 1e-4 && (maxExtent < 0.4 || maxExtent > 4.0)
      ? 1.7 / maxExtent
      : 1.0;

  let hasSkinned = false;
  root.traverse((child) => {
    if (child instanceof THREE.SkinnedMesh) hasSkinned = true;
  });

  if (hasSkinned) {
    const out = root;
    if (scaleFactor !== 1) {
      out.scale.multiplyScalar(scaleFactor);
      out.updateMatrixWorld(true);
    }
    const post = new THREE.Box3().setFromObject(out);
    const c = post.getCenter(new THREE.Vector3());
    out.position.x -= c.x;
    out.position.z -= c.z;
    out.position.y -= post.min.y;
    out.updateMatrixWorld(true);
    return {
      object: out,
      scaleFactor,
      originalHeight,
      finalHeight: originalHeight * scaleFactor,
    };
  }

  const center = box.getCenter(new THREE.Vector3());
  const shiftToOrigin = new THREE.Matrix4().makeTranslation(-center.x, -box.min.y, -center.z);
  const scaleMat = new THREE.Matrix4().makeScale(scaleFactor, scaleFactor, scaleFactor);
  const worldTransform = scaleMat.multiply(shiftToOrigin);
  const out = bakeTransformIntoObject(root, worldTransform);
  return {
    object: out,
    scaleFactor,
    originalHeight,
    finalHeight: originalHeight * scaleFactor,
  };
}

export function computeMeshIntelligence(
  root: THREE.Object3D,
  stats: MeshStats,
): MeshIntelligenceSummary {
  const [minX, minY, minZ] = stats.bboxMin;
  const [maxX, , maxZ] = stats.bboxMax;
  const [width, height, depth] = stats.dimensions;
  const diag = Math.max(Math.hypot(width, height, depth), 1e-3);
  const centerX = 0.5 * (minX + maxX);
  const centerZ = 0.5 * (minZ + maxZ);

  root.updateMatrixWorld(true);
  const worldPts: number[] = [];
  const tmp = new THREE.Vector3();
  const maxStoredVerts = 25_000;
  const vertStride = stats.vertexCount > maxStoredVerts ? Math.ceil(stats.vertexCount / maxStoredVerts) : 1;
  let globalIdx = 0;

  root.traverse((child) => {
    if (!(child instanceof THREE.Mesh) || !(child.geometry instanceof THREE.BufferGeometry)) {
      return;
    }
    const pos = child.geometry.getAttribute("position");
    if (!pos) return;
    for (let i = 0; i < pos.count; i += 1) {
      if (globalIdx % vertStride === 0) {
        tmp.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(child.matrixWorld);
        worldPts.push(tmp.x, tmp.y, tmp.z);
      }
      globalIdx += 1;
    }
  });

  const numPts = Math.floor(worldPts.length / 3);
  if (numPts === 0 || stats.triangleCount === 0) {
    return {
      symmetryPct: 0,
      upAxisStatus: "+Y Up",
      poseEstimate: "Custom / Compact",
      assetHint: "Non-Humanoid / Prop",
      actionHint: null,
    };
  }

  const cellSize = Math.max(diag * 0.04, 0.015);
  const grid = new Map<string, number[]>();
  const cellKey = (cx: number, cy: number, cz: number): string => `${cx},${cy},${cz}`;
  for (let i = 0; i < numPts; i += 1) {
    const x = worldPts[i * 3] as number;
    const y = worldPts[i * 3 + 1] as number;
    const z = worldPts[i * 3 + 2] as number;
    const cx = Math.floor(x / cellSize);
    const cy = Math.floor(y / cellSize);
    const cz = Math.floor(z / cellSize);
    const k = cellKey(cx, cy, cz);
    const list = grid.get(k);
    if (list) list.push(i);
    else grid.set(k, [i]);
  }

  const sampleStep = Math.max(1, Math.floor(numPts / 1_500));
  let symErrSum = 0;
  let symCount = 0;
  let wingYSum = 0;
  let wingCount = 0;
  const halfW = Math.max(width * 0.5, 1e-4);
  const safeH = Math.max(height, 1e-4);

  for (let i = 0; i < numPts; i += sampleStep) {
    const x = worldPts[i * 3] as number;
    const y = worldPts[i * 3 + 1] as number;
    const z = worldPts[i * 3 + 2] as number;

    const relY = (y - minY) / safeH;
    if (Math.abs(x - centerX) > halfW * 0.55 && relY > 0.35) {
      wingYSum += relY;
      wingCount += 1;
    }

    const mx = 2 * centerX - x;
    const mcx = Math.floor(mx / cellSize);
    const mcy = Math.floor(y / cellSize);
    const mcz = Math.floor(z / cellSize);

    let bestDistSq = cellSize * cellSize * 9;
    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const bucket = grid.get(cellKey(mcx + dx, mcy + dy, mcz + dz));
          if (!bucket) continue;
          for (const j of bucket) {
            const qx = (worldPts[j * 3] as number) - mx;
            const qy = (worldPts[j * 3 + 1] as number) - y;
            const qz = (worldPts[j * 3 + 2] as number) - z;
            const d2 = qx * qx + qy * qy + qz * qz;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
            }
          }
        }
      }
    }
    symErrSum += Math.sqrt(bestDistSq) / diag;
    symCount += 1;
  }

  const avgSymErr = symCount > 0 ? symErrSum / symCount : 0.1;
  const symmetryPct = Math.round(Math.max(0, Math.min(100, (1 - avgSymErr / 0.08) * 100)));

  const isUpright = height >= Math.max(width, depth) * 0.85;
  const upAxisStatus: MeshIntelligenceSummary["upAxisStatus"] = isUpright
    ? "+Y Up"
    : "Check Up-Axis (Try Rot X 90°)";

  const aspectW = width / safeH;
  const meanWingY = wingCount > 0 ? wingYSum / wingCount : 0;
  const poseEstimate: MeshIntelligenceSummary["poseEstimate"] =
    aspectW >= 0.48 && meanWingY >= 0.68
      ? "T-Pose"
      : aspectW >= 0.35 && meanWingY >= 0.44
        ? "A-Pose"
        : "Custom / Compact";

  const offCenter =
    Math.hypot(centerX, centerZ) > Math.max(width, depth, 0.1) * 0.25;

  let assetHint: MeshIntelligenceSummary["assetHint"] = "Non-Humanoid / Prop";
  if (!isUpright) {
    assetHint = "Check Orientation";
  } else if (symmetryPct >= 55 && height >= depth * 1.1) {
    assetHint = "Humanoid Candidate";
  }

  let actionHint: string | null = null;
  if (!isUpright) {
    actionHint = "Model looks horizontal — click Rot X +90° (or Rotate Y/Z) to stand upright.";
  } else if (offCenter) {
    actionHint = "Model is off X/Z origin — click Center XZ before auto-rigging.";
  }

  return {
    symmetryPct,
    upAxisStatus,
    poseEstimate,
    assetHint,
    actionHint,
  };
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
