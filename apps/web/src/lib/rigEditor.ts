import * as THREE from "three";

export type Vec3 = [number, number, number];
export type BoneSide = "C" | "L" | "R";
export type WeightMirrorDirection = "L_to_R" | "R_to_L";
export type FkPoseMap = Record<string, Vec3>;

export type RigMarkerId =
  | "chin"
  | "groin"
  | "shoulder_L"
  | "shoulder_R"
  | "elbow_L"
  | "elbow_R"
  | "wrist_L"
  | "wrist_R"
  | "knee_L"
  | "knee_R"
  | "ankle_L"
  | "ankle_R";

export interface RigMarkerSpec {
  id: RigMarkerId;
  label: string;
  color: string;
  side: BoneSide;
  mirroredId: RigMarkerId | null;
  hint: string;
}

export type RigMarkerSet = Record<RigMarkerId, Vec3>;

export const RIG_MARKER_SPECS: readonly RigMarkerSpec[] = [
  {
    id: "chin",
    label: "Chin",
    color: "#14b8a6",
    side: "C",
    mirroredId: null,
    hint: "Bottom center of the chin / jawline",
  },
  {
    id: "shoulder_L",
    label: "Shoulder (L)",
    color: "#3b82f6",
    side: "L",
    mirroredId: "shoulder_R",
    hint: "Outer deltoid / upper-arm pivot",
  },
  {
    id: "shoulder_R",
    label: "Shoulder (R)",
    color: "#3b82f6",
    side: "R",
    mirroredId: "shoulder_L",
    hint: "Outer deltoid / upper-arm pivot",
  },
  {
    id: "elbow_L",
    label: "Elbow (L)",
    color: "#a855f7",
    side: "L",
    mirroredId: "elbow_R",
    hint: "Mid-arm elbow bend center",
  },
  {
    id: "elbow_R",
    label: "Elbow (R)",
    color: "#a855f7",
    side: "R",
    mirroredId: "elbow_L",
    hint: "Mid-arm elbow bend center",
  },
  {
    id: "wrist_L",
    label: "Wrist (L)",
    color: "#f59e0b",
    side: "L",
    mirroredId: "wrist_R",
    hint: "Narrow wrist crease before the hand",
  },
  {
    id: "wrist_R",
    label: "Wrist (R)",
    color: "#f59e0b",
    side: "R",
    mirroredId: "wrist_L",
    hint: "Narrow wrist crease before the hand",
  },
  {
    id: "groin",
    label: "Groin",
    color: "#f43f5e",
    side: "C",
    mirroredId: null,
    hint: "Pelvis root center between inner thighs",
  },
  {
    id: "knee_L",
    label: "Knee (L)",
    color: "#22c55e",
    side: "L",
    mirroredId: "knee_R",
    hint: "Center of the kneecap",
  },
  {
    id: "knee_R",
    label: "Knee (R)",
    color: "#22c55e",
    side: "R",
    mirroredId: "knee_L",
    hint: "Center of the kneecap",
  },
  {
    id: "ankle_L",
    label: "Ankle (L)",
    color: "#06b6d4",
    side: "L",
    mirroredId: "ankle_R",
    hint: "Ankle joint above heel / foot top",
  },
  {
    id: "ankle_R",
    label: "Ankle (R)",
    color: "#06b6d4",
    side: "R",
    mirroredId: "ankle_L",
    hint: "Ankle joint above heel / foot top",
  },
] as const;

export const MAX_UNDO_STEPS = 100;

export interface HCoreBoneSpec {
  id: number;
  name: string;
  parent: string | null;
  side: BoneSide;
  region: "torso" | "head" | "arm" | "leg";
  defaultHead: Vec3;
  defaultTail: Vec3;
  defaultConfidence: number;
}

export interface RigBone {
  id: number;
  name: string;
  displayName: string;
  parent: string | null;
  side: BoneSide;
  region: "torso" | "head" | "arm" | "leg";
  head: Vec3;
  tail: Vec3;
  rollDeg: number;
  confidence: number;
}

export interface EditorRig {
  template: "H-Core";
  bones: RigBone[];
}

export interface EditorSkinWeights {
  vertexCount: number;
  maxInfluences: 4;
  indices: Int32Array; // length = vertexCount * 4
  weights: Float32Array; // length = vertexCount * 4
}

export interface CachedMeshSlice {
  meshIndex: number;
  vertexOffset: number;
  vertexCount: number;
}

export interface CachedRigMesh {
  vertexCount: number;
  restPositions: Float32Array; // [V * 3]
  bboxMin: Vec3;
  bboxMax: Vec3;
  bboxDiag: number;
  edgeSrc: Int32Array;
  edgeDst: Int32Array;
  vertexDegree: Float32Array;
  weldGroups: number[][];
  slices: CachedMeshSlice[];
}

export interface RigEditorSnapshot {
  rig: EditorRig;
  weights: EditorSkinWeights;
}

export interface RigVersionEntry {
  versionId: string;
  createdAt: string;
  note: string;
  rig: EditorRig;
  weights: EditorSkinWeights;
  serializedCanonical: string;
  hashSha: string;
}

export interface RigVersionDiff {
  fromVersion: string;
  toVersion: string;
  movedBones: Array<{ boneName: string; displacement: number }>;
  rollChangedBones: Array<{ boneName: string; deltaDeg: number }>;
  reparentedBones: Array<{ boneName: string; fromParent: string | null; toParent: string | null }>;
  renamedBones: Array<{ boneName: string; fromLabel: string; toLabel: string }>;
  meanWeightL1: number;
}

export const HCORE_BONE_SPECS: readonly HCoreBoneSpec[] = [
  { id: 0, name: "hips", parent: null, side: "C", region: "torso", defaultHead: [0.0, 0.96, 0.0], defaultTail: [0.0, 1.07, 0.0], defaultConfidence: 0.96 },
  { id: 1, name: "spine", parent: "hips", side: "C", region: "torso", defaultHead: [0.0, 1.07, 0.0], defaultTail: [0.0, 1.21, 0.0], defaultConfidence: 0.95 },
  { id: 2, name: "chest", parent: "spine", side: "C", region: "torso", defaultHead: [0.0, 1.21, 0.0], defaultTail: [0.0, 1.35, 0.0], defaultConfidence: 0.95 },
  { id: 3, name: "upper_chest", parent: "chest", side: "C", region: "torso", defaultHead: [0.0, 1.35, 0.0], defaultTail: [0.0, 1.46, 0.0], defaultConfidence: 0.94 },
  { id: 4, name: "neck", parent: "upper_chest", side: "C", region: "head", defaultHead: [0.0, 1.46, 0.0], defaultTail: [0.0, 1.54, 0.0], defaultConfidence: 0.92 },
  { id: 5, name: "head", parent: "neck", side: "C", region: "head", defaultHead: [0.0, 1.54, 0.0], defaultTail: [0.0, 1.72, 0.01], defaultConfidence: 0.95 },
  { id: 6, name: "eye_L", parent: "head", side: "L", region: "head", defaultHead: [0.035, 1.63, 0.075], defaultTail: [0.035, 1.63, 0.11], defaultConfidence: 0.64 },
  { id: 7, name: "eye_R", parent: "head", side: "R", region: "head", defaultHead: [-0.035, 1.63, 0.075], defaultTail: [-0.035, 1.63, 0.11], defaultConfidence: 0.64 },
  { id: 8, name: "shoulder_L", parent: "upper_chest", side: "L", region: "arm", defaultHead: [0.05, 1.41, 0.0], defaultTail: [0.16, 1.42, 0.0], defaultConfidence: 0.89 },
  { id: 9, name: "shoulder_R", parent: "upper_chest", side: "R", region: "arm", defaultHead: [-0.05, 1.41, 0.0], defaultTail: [-0.16, 1.42, 0.0], defaultConfidence: 0.89 },
  { id: 10, name: "upper_arm_L", parent: "shoulder_L", side: "L", region: "arm", defaultHead: [0.16, 1.42, 0.0], defaultTail: [0.43, 1.42, 0.0], defaultConfidence: 0.91 },
  { id: 11, name: "upper_arm_R", parent: "shoulder_R", side: "R", region: "arm", defaultHead: [-0.16, 1.42, 0.0], defaultTail: [-0.43, 1.42, 0.0], defaultConfidence: 0.91 },
  { id: 12, name: "lower_arm_L", parent: "upper_arm_L", side: "L", region: "arm", defaultHead: [0.43, 1.42, 0.0], defaultTail: [0.68, 1.42, 0.0], defaultConfidence: 0.86 },
  { id: 13, name: "lower_arm_R", parent: "upper_arm_R", side: "R", region: "arm", defaultHead: [-0.43, 1.42, 0.0], defaultTail: [-0.68, 1.42, 0.0], defaultConfidence: 0.86 },
  { id: 14, name: "hand_L", parent: "lower_arm_L", side: "L", region: "arm", defaultHead: [0.68, 1.42, 0.0], defaultTail: [0.79, 1.42, 0.0], defaultConfidence: 0.61 },
  { id: 15, name: "hand_R", parent: "lower_arm_R", side: "R", region: "arm", defaultHead: [-0.68, 1.42, 0.0], defaultTail: [-0.79, 1.42, 0.0], defaultConfidence: 0.61 },
  { id: 16, name: "upper_leg_L", parent: "hips", side: "L", region: "leg", defaultHead: [0.10, 0.94, 0.0], defaultTail: [0.10, 0.50, 0.01], defaultConfidence: 0.92 },
  { id: 17, name: "upper_leg_R", parent: "hips", side: "R", region: "leg", defaultHead: [-0.10, 0.94, 0.0], defaultTail: [-0.10, 0.50, 0.01], defaultConfidence: 0.92 },
  { id: 18, name: "lower_leg_L", parent: "upper_leg_L", side: "L", region: "leg", defaultHead: [0.10, 0.50, 0.01], defaultTail: [0.10, 0.08, 0.0], defaultConfidence: 0.89 },
  { id: 19, name: "lower_leg_R", parent: "upper_leg_R", side: "R", region: "leg", defaultHead: [-0.10, 0.50, 0.01], defaultTail: [-0.10, 0.08, 0.0], defaultConfidence: 0.89 },
  { id: 20, name: "foot_L", parent: "lower_leg_L", side: "L", region: "leg", defaultHead: [0.10, 0.08, 0.0], defaultTail: [0.10, 0.03, 0.12], defaultConfidence: 0.78 },
  { id: 21, name: "foot_R", parent: "lower_leg_R", side: "R", region: "leg", defaultHead: [-0.10, 0.08, 0.0], defaultTail: [-0.10, 0.03, 0.12], defaultConfidence: 0.78 },
  { id: 22, name: "toe_L", parent: "foot_L", side: "L", region: "leg", defaultHead: [0.10, 0.03, 0.12], defaultTail: [0.10, 0.02, 0.18], defaultConfidence: 0.57 },
  { id: 23, name: "toe_R", parent: "foot_R", side: "R", region: "leg", defaultHead: [-0.10, 0.03, 0.12], defaultTail: [-0.10, 0.02, 0.18], defaultConfidence: 0.57 },
] as const;

export const FK_PRESET_POSES: Array<{ id: string; label: string; rotations: FkPoseMap }> = [
  { id: "rest", label: "Rest Pose", rotations: {} },
  {
    id: "arm_raise_L",
    label: "Arm Raise L",
    rotations: { upper_arm_L: [0, 0, 65], shoulder_L: [0, 0, 14] },
  },
  {
    id: "elbow_bend_90",
    label: "Elbows 90",
    rotations: { lower_arm_L: [0, 85, 0], lower_arm_R: [0, -85, 0] },
  },
  {
    id: "knee_bend",
    label: "Knee Flex",
    rotations: { upper_leg_L: [-48, 0, 0], lower_leg_L: [72, 0, 0] },
  },
  {
    id: "squat",
    label: "Squat Check",
    rotations: {
      spine: [16, 0, 0],
      upper_leg_L: [-55, 0, 0],
      lower_leg_L: [70, 0, 0],
      upper_leg_R: [-55, 0, 0],
      lower_leg_R: [70, 0, 0],
    },
  },
  {
    id: "spine_twist",
    label: "Spine Twist",
    rotations: { spine: [0, 22, 0], chest: [0, 22, 0], head: [0, -14, 0] },
  },
];

export function wrapAngleDeg(angle: number): number {
  const wrapped = ((((angle + 180) % 360) + 360) % 360) - 180;
  return Math.abs(wrapped - 180) < 1e-6 ? -180 : wrapped;
}

export function canonicalMirrorBoneName(name: string): string {
  if (name.endsWith("_L")) return `${name.slice(0, -2)}_R`;
  if (name.endsWith("_R")) return `${name.slice(0, -2)}_L`;
  return name;
}

export function cloneEditorRig(rig: EditorRig): EditorRig {
  return {
    template: rig.template,
    bones: rig.bones.map((b) => ({
      ...b,
      head: [b.head[0], b.head[1], b.head[2]],
      tail: [b.tail[0], b.tail[1], b.tail[2]],
    })),
  };
}

export function cloneEditorWeights(w: EditorSkinWeights): EditorSkinWeights {
  return {
    vertexCount: w.vertexCount,
    maxInfluences: 4,
    indices: new Int32Array(w.indices),
    weights: new Float32Array(w.weights),
  };
}

interface VertexCloudStats {
  pts: Float32Array;
  count: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

function sampleWorldVertices(rootObject: THREE.Object3D, maxSamples = 12000): VertexCloudStats | null {
  rootObject.updateMatrixWorld(true);
  const meshes: Array<{ pos: THREE.BufferAttribute | THREE.InterleavedBufferAttribute; mat: THREE.Matrix4 }> = [];
  let totalVerts = 0;

  rootObject.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const posAttr = child.geometry.getAttribute("position");
      if (posAttr && posAttr.count > 0) {
        meshes.push({ pos: posAttr, mat: child.matrixWorld });
        totalVerts += posAttr.count;
      }
    }
  });

  if (totalVerts === 0) return null;
  const stride = Math.max(1, Math.floor(totalVerts / maxSamples));
  const estCount = Math.ceil(totalVerts / stride) + meshes.length;
  const pts = new Float32Array(estCount * 3);
  const v = new THREE.Vector3();

  let writeIdx = 0;
  let globalIdx = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (const item of meshes) {
    for (let i = 0; i < item.pos.count; i += 1) {
      if (globalIdx % stride === 0) {
        v.fromBufferAttribute(item.pos, i).applyMatrix4(item.mat);
        if (Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)) {
          pts[writeIdx * 3] = v.x;
          pts[writeIdx * 3 + 1] = v.y;
          pts[writeIdx * 3 + 2] = v.z;
          writeIdx += 1;
          if (v.x < minX) minX = v.x;
          if (v.x > maxX) maxX = v.x;
          if (v.y < minY) minY = v.y;
          if (v.y > maxY) maxY = v.y;
          if (v.z < minZ) minZ = v.z;
          if (v.z > maxZ) maxZ = v.z;
        }
      }
      globalIdx += 1;
    }
  }

  if (writeIdx === 0 || !Number.isFinite(minY)) return null;
  return {
    pts: pts.subarray(0, writeIdx * 3),
    count: writeIdx,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
  };
}

const DEFAULT_MARKERS: RigMarkerSet = {
  chin: [0.0, 1.54, 0.02],
  groin: [0.0, 0.92, 0.0],
  shoulder_L: [0.16, 1.42, 0.0],
  shoulder_R: [-0.16, 1.42, 0.0],
  elbow_L: [0.43, 1.38, 0.0],
  elbow_R: [-0.43, 1.38, 0.0],
  wrist_L: [0.68, 1.35, 0.0],
  wrist_R: [-0.68, 1.35, 0.0],
  knee_L: [0.11, 0.50, 0.01],
  knee_R: [-0.11, 0.50, 0.01],
  ankle_L: [0.11, 0.09, 0.0],
  ankle_R: [-0.11, 0.09, 0.0],
};

function cloneMarkers(markers: RigMarkerSet): RigMarkerSet {
  return {
    chin: [...markers.chin],
    groin: [...markers.groin],
    shoulder_L: [...markers.shoulder_L],
    shoulder_R: [...markers.shoulder_R],
    elbow_L: [...markers.elbow_L],
    elbow_R: [...markers.elbow_R],
    wrist_L: [...markers.wrist_L],
    wrist_R: [...markers.wrist_R],
    knee_L: [...markers.knee_L],
    knee_R: [...markers.knee_R],
    ankle_L: [...markers.ankle_L],
    ankle_R: [...markers.ankle_R],
  };
}

export function updateRigMarker(
  markers: RigMarkerSet,
  id: RigMarkerId,
  position: Vec3,
  options?: { mirrorSymmetry?: boolean; centerX?: number },
): RigMarkerSet {
  const mirrorSym = options?.mirrorSymmetry ?? true;
  const centerX = options?.centerX ?? markers.groin[0];
  const next = cloneMarkers(markers);
  next[id] = [position[0], position[1], position[2]];
  const spec = RIG_MARKER_SPECS.find((m) => m.id === id);
  if (mirrorSym && spec?.mirroredId) {
    next[spec.mirroredId] = [2 * centerX - position[0], position[1], position[2]];
  }
  return next;
}

export function estimateInitialRigMarkers(rootObject: THREE.Object3D): RigMarkerSet {
  const cloud = sampleWorldVertices(rootObject);
  if (!cloud) return cloneMarkers(DEFAULT_MARKERS);

  const { pts, count, minX, maxX, minY, maxY, minZ, maxZ } = cloud;
  const h = Math.max(maxY - minY, 0.2);
  const rawCx = 0.5 * (minX + maxX);
  const rawCz = 0.5 * (minZ + maxZ);

  const sampleBand = (
    yLo: number,
    yHi: number,
    xFilter: (x: number) => boolean,
  ): { count: number; mx: number; my: number; mz: number; minZ: number; maxZ: number; maxAbsDx: number } => {
    let n = 0;
    let sx = 0;
    let sy = 0;
    let sz = 0;
    let bandMinZ = Infinity;
    let bandMaxZ = -Infinity;
    let maxDx = 0;
    for (let i = 0; i < count; i += 1) {
      const x = pts[i * 3] ?? 0;
      const y = pts[i * 3 + 1] ?? 0;
      const z = pts[i * 3 + 2] ?? 0;
      if (y >= yLo && y <= yHi && xFilter(x)) {
        n += 1;
        sx += x;
        sy += y;
        sz += z;
        if (z < bandMinZ) bandMinZ = z;
        if (z > bandMaxZ) bandMaxZ = z;
        const dx = Math.abs(x - rawCx);
        if (dx > maxDx) maxDx = dx;
      }
    }
    return {
      count: n,
      mx: n > 0 ? sx / n : rawCx,
      my: n > 0 ? sy / n : 0.5 * (yLo + yHi),
      mz: n > 0 ? sz / n : rawCz,
      minZ: n > 0 ? bandMinZ : rawCz - 0.05 * h,
      maxZ: n > 0 ? bandMaxZ : rawCz + 0.05 * h,
      maxAbsDx: maxDx,
    };
  };

  const torsoCore = sampleBand(
    minY + 0.52 * h,
    minY + 0.80 * h,
    (x) => Math.abs(x - rawCx) <= 0.20 * h,
  );
  const cx = torsoCore.count > 0 ? torsoCore.mx : rawCx;
  const cz = torsoCore.count > 0 ? torsoCore.mz : rawCz;

  const midTorso = sampleBand(
    minY + 0.56 * h,
    minY + 0.76 * h,
    (x) => Math.abs(x - cx) <= 0.16 * h,
  );
  let torsoHalfW = midTorso.count > 0 ? midTorso.maxAbsDx : 0.105 * h;
  torsoHalfW = Math.min(Math.max(torsoHalfW, 0.07 * h), 0.145 * h);

  const headBand = sampleBand(
    minY + 0.86 * h,
    minY + 0.95 * h,
    (x) => Math.abs(x - cx) <= Math.max(0.11 * h, torsoHalfW * 0.75),
  );
  const headCx = headBand.count > 0 ? headBand.mx : cx;
  const headCz = headBand.count > 0 ? headBand.mz : cz;

  const groinBand = sampleBand(
    minY + 0.48 * h,
    minY + 0.55 * h,
    (x) => Math.abs(x - cx) <= torsoHalfW * 0.75,
  );

  const chinPt: Vec3 = [headCx, minY + 0.875 * h, headCz];
  const groinPt: Vec3 = [cx, minY + 0.515 * h, groinBand.count > 0 ? groinBand.mz : cz];

  // Shoulders anchored cleanly at upper-chest deltoid socket height (~0.81 * H)
  const shoulderY = minY + 0.81 * h;
  const traceArmMarkers = (
    sign: 1 | -1,
  ): { shoulder: Vec3; elbow: Vec3; wrist: Vec3; valid: boolean } => {
    const upperDeltoid = sampleBand(
      minY + 0.77 * h,
      minY + 0.85 * h,
      (x) => {
        const dx = (x - cx) * sign;
        return dx >= torsoHalfW * 0.75 && dx <= torsoHalfW * 1.45;
      },
    );
    const shR = upperDeltoid.count >= 3 ? Math.abs(upperDeltoid.mx - cx) : Math.max(torsoHalfW * 0.96, 0.098 * h);
    const shPt: Vec3 = [
      cx + sign * shR,
      upperDeltoid.count >= 3 ? upperDeltoid.my : shoulderY,
      upperDeltoid.count >= 3 ? upperDeltoid.mz : cz,
    ];

    const rInnerThreshold = torsoHalfW * 0.96;
    const rOuterThreshold = torsoHalfW * 1.08;
    const armIndices: number[] = [];
    let rMin = Infinity;
    let rMax = -Infinity;
    for (let i = 0; i < count; i += 1) {
      const x = pts[i * 3] ?? 0;
      const y = pts[i * 3 + 1] ?? 0;
      const dx = (x - cx) * sign;
      const inArmBand =
        dx > rOuterThreshold
          ? y >= minY + 0.30 * h && y <= minY + 0.92 * h
          : dx > rInnerThreshold && y >= minY + 0.72 * h && y <= minY + 0.88 * h;
      if (inArmBand) {
        armIndices.push(i);
        if (dx < rMin) rMin = dx;
        if (dx > rMax) rMax = dx;
      }
    }

    const rSpan = rMax - rMin;
    if (armIndices.length < 4 || rSpan < 0.08 * h) {
      const rEnd = Math.max(shR + 0.30 * h, 0.38 * h);
      return {
        shoulder: shPt,
        elbow: [cx + sign * (shR + 0.52 * (rEnd - shR)), shPt[1] - 0.02 * h, shPt[2]],
        wrist: [cx + sign * rEnd, shPt[1] - 0.04 * h, shPt[2]],
        valid: false,
      };
    }

    // Estimate wrist centroid near the outer end of the arm span
    const wrLo = rMin + 0.76 * rSpan;
    const wrHi = rMin + 0.93 * rSpan;
    let wn = 0;
    let wx = 0;
    let wy = 0;
    let wz = 0;
    let outerN = 0;
    let outerX = 0;
    let outerY = 0;
    let outerZ = 0;
    for (const idx of armIndices) {
      const vx = pts[idx * 3] ?? 0;
      const vy = pts[idx * 3 + 1] ?? 0;
      const vz = pts[idx * 3 + 2] ?? 0;
      const dx = (vx - cx) * sign;
      if (dx >= wrLo && dx <= wrHi) {
        wn += 1;
        wx += vx;
        wy += vy;
        wz += vz;
      }
      if (dx >= rMin + 0.86 * rSpan) {
        outerN += 1;
        outerX += vx;
        outerY += vy;
        outerZ += vz;
      }
    }
    const wristPt: Vec3 =
      wn >= 4
        ? [wx / wn, wy / wn, wz / wn]
        : outerN > 0
          ? [
              shPt[0] + 0.83 * (outerX / outerN - shPt[0]),
              shPt[1] + 0.83 * (outerY / outerN - shPt[1]),
              shPt[2] + 0.83 * (outerZ / outerN - shPt[2]),
            ]
          : [cx + sign * (rMin + 0.83 * rSpan), shPt[1], shPt[2]];

    // Trace elbow along the shoulder -> wrist segment corridor (handles sloped A-pose!)
    const segX = wristPt[0] - shPt[0];
    const segY = wristPt[1] - shPt[1];
    const segZ = wristPt[2] - shPt[2];
    const segLenSq = Math.max(segX * segX + segY * segY + segZ * segZ, 1e-6);
    const maxTubeDistSq = Math.pow(0.11 * h, 2);
    let en = 0;
    let ex = 0;
    let ey = 0;
    let ez = 0;
    for (const idx of armIndices) {
      const vx = pts[idx * 3] ?? 0;
      const vy = pts[idx * 3 + 1] ?? 0;
      const vz = pts[idx * 3 + 2] ?? 0;
      const rx = vx - shPt[0];
      const ry = vy - shPt[1];
      const rz = vz - shPt[2];
      const t = (rx * segX + ry * segY + rz * segZ) / segLenSq;
      if (t >= 0.38 && t <= 0.60) {
        const px = shPt[0] + t * segX;
        const py = shPt[1] + t * segY;
        const pz = shPt[2] + t * segZ;
        const d2 = (vx - px) * (vx - px) + (vy - py) * (vy - py) + (vz - pz) * (vz - pz);
        if (d2 <= maxTubeDistSq) {
          en += 1;
          ex += vx;
          ey += vy;
          ez += vz;
        }
      }
    }
    const elbowPt: Vec3 =
      en >= 4
        ? [ex / en, ey / en, ez / en]
        : [
            shPt[0] + 0.48 * segX,
            shPt[1] + 0.48 * segY,
            shPt[2] + 0.48 * segZ,
          ];

    return { shoulder: shPt, elbow: elbowPt, wrist: wristPt, valid: true };
  };

  let armL = traceArmMarkers(1);
  let armR = traceArmMarkers(-1);
  if (armL.valid && armR.valid) {
    const symVec = (a: Vec3, b: Vec3, sign: 1 | -1): Vec3 => {
      const rAvg = 0.5 * (Math.abs(a[0] - cx) + Math.abs(b[0] - cx));
      const yVal = Math.abs(a[1] - b[1]) <= 0.06 * h ? 0.5 * (a[1] + b[1]) : (sign === 1 ? a[1] : b[1]);
      const zVal = Math.abs(a[2] - b[2]) <= 0.06 * h ? 0.5 * (a[2] + b[2]) : (sign === 1 ? a[2] : b[2]);
      return [cx + sign * rAvg, yVal, zVal];
    };
    armL = {
      ...armL,
      shoulder: symVec(armL.shoulder, armR.shoulder, 1),
      elbow: symVec(armL.elbow, armR.elbow, 1),
      wrist: symVec(armL.wrist, armR.wrist, 1),
    };
    armR = {
      ...armR,
      shoulder: symVec(armL.shoulder, armR.shoulder, -1),
      elbow: symVec(armL.elbow, armR.elbow, -1),
      wrist: symVec(armL.wrist, armR.wrist, -1),
    };
  }

  // Legs: strictly follow outward thigh -> knee -> ankle stance when splayed
  const sampleLegSide = (sign: 1 | -1): { thighX: number; knee: Vec3; ankle: Vec3 } => {
    const legFilter = (x: number) => (sign === 1 ? x > cx + 0.008 * h : x < cx - 0.008 * h);
    const thigh = sampleBand(minY + 0.40 * h, minY + 0.50 * h, legFilter);
    const knee = sampleBand(minY + 0.24 * h, minY + 0.32 * h, legFilter);
    const ankle = sampleBand(minY + 0.045 * h, minY + 0.11 * h, legFilter);
    const foot = sampleBand(minY, minY + 0.06 * h, legFilter);

    const thighX = thigh.count > 0 ? thigh.mx : cx + sign * 0.062 * h;
    const kneeX = knee.count > 0 ? knee.mx : thighX;
    const kneeZ = knee.count > 0 ? knee.mz : (thigh.count > 0 ? thigh.mz : cz);
    const ankleSrc = ankle.count >= 2 ? ankle : foot;
    const ankleX = ankleSrc.count > 0 ? ankleSrc.mx : kneeX;
    const ankleZ = ankleSrc.count > 0 ? ankleSrc.mz : kneeZ;

    return {
      thighX,
      knee: [kneeX, minY + 0.275 * h, kneeZ],
      ankle: [ankleX, minY + 0.06 * h, ankleZ],
    };
  };

  const legL = sampleLegSide(1);
  const legR = sampleLegSide(-1);
  const symKneeR = 0.5 * (Math.abs(legL.knee[0] - cx) + Math.abs(legR.knee[0] - cx));
  const symAnkleR = 0.5 * (Math.abs(legL.ankle[0] - cx) + Math.abs(legR.ankle[0] - cx));
  const avgKneeZ = 0.5 * (legL.knee[2] + legR.knee[2]);
  const avgAnkleZ = 0.5 * (legL.ankle[2] + legR.ankle[2]);

  return {
    chin: chinPt,
    groin: groinPt,
    shoulder_L: armL.shoulder,
    shoulder_R: armR.shoulder,
    elbow_L: armL.elbow,
    elbow_R: armR.elbow,
    wrist_L: armL.wrist,
    wrist_R: armR.wrist,
    knee_L: [cx + symKneeR, legL.knee[1], avgKneeZ],
    knee_R: [cx - symKneeR, legR.knee[1], avgKneeZ],
    ankle_L: [cx + symAnkleR, legL.ankle[1], avgAnkleZ],
    ankle_R: [cx - symAnkleR, legR.ankle[1], avgAnkleZ],
  };
}

export function fitRigFromMarkers(markers: RigMarkerSet, rootObject: THREE.Object3D): EditorRig {
  const cloud = sampleWorldVertices(rootObject);
  const minY = cloud ? cloud.minY : 0;
  const maxY = cloud ? cloud.maxY : 1.76;
  const h = Math.max(maxY - minY, 0.2);

  const cx = 0.5 * (markers.groin[0] + markers.chin[0]);
  const cz = 0.5 * (markers.groin[2] + markers.chin[2]);

  // Helper to inspect torso/head/foot thickness around markers
  const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);

  const headBandMaxZ = (() => {
    if (!cloud) return markers.chin[2] + 0.09 * h;
    let mz = markers.chin[2] + 0.06 * h;
    for (let i = 0; i < cloud.count; i += 1) {
      const vx = cloud.pts[i * 3] ?? 0;
      const vy = cloud.pts[i * 3 + 1] ?? 0;
      const vz = cloud.pts[i * 3 + 2] ?? 0;
      if (vy >= markers.chin[1] && Math.abs(vx - markers.chin[0]) <= 0.12 * h && vz > mz) {
        mz = vz;
      }
    }
    return mz;
  })();

  const footReachAt = (ankle: Vec3, sign: 1 | -1): number => {
    if (!cloud) return 0.06 * h;
    let fMaxZ = ankle[2] + 0.04 * h;
    for (let i = 0; i < cloud.count; i += 1) {
      const vx = cloud.pts[i * 3] ?? 0;
      const vy = cloud.pts[i * 3 + 1] ?? 0;
      const vz = cloud.pts[i * 3 + 2] ?? 0;
      const sameSide = sign === 1 ? vx > cx : vx < cx;
      if (sameSide && vy <= minY + 0.08 * h && vz > fMaxZ) {
        fMaxZ = vz;
      }
    }
    return clamp(fMaxZ - ankle[2], 0.025 * h, 0.12 * h);
  };

  const groin = markers.groin;
  const chin = markers.chin;
  const shMidY = 0.5 * (markers.shoulder_L[1] + markers.shoulder_R[1]);
  const neckBaseY = Math.max(groin[1] + 0.12 * h, Math.min(chin[1] - 0.02 * h, shMidY + 0.03 * h));
  const lerpSpine = (t: number): Vec3 => [
    groin[0] + t * (chin[0] - groin[0]),
    groin[1] + t * (neckBaseY - groin[1]),
    groin[2] + t * (chin[2] - groin[2]),
  ];

  const pelvisPt: Vec3 = [groin[0], groin[1] + 0.01 * h, groin[2]];
  const spineTailPt = lerpSpine(0.28);
  const chestTailPt = lerpSpine(0.60);
  const upperChestTailPt = lerpSpine(0.96);
  const neckTailPt: Vec3 = [chin[0], Math.max(neckBaseY + 0.02 * h, chin[1] - 0.01 * h), chin[2]];
  const headTipY = Math.max(maxY - 0.02 * h, chin[1] + 0.06 * h);
  const headTipPt: Vec3 = [chin[0], headTipY, chin[2]];

  const eyeY = chin[1] + 0.45 * (headTipY - chin[1]);
  const eyeDepth = Math.max(headBandMaxZ - chin[2], 0.04 * h);
  const eyeHeadZ = chin[2] + 0.42 * eyeDepth;
  const eyeTailZ = chin[2] + 0.76 * eyeDepth;
  const eyeOffsetX = Math.min(0.022 * h, eyeDepth * 0.35);

  const extendHandTip = (elbow: Vec3, wrist: Vec3): Vec3 => {
    const dx = wrist[0] - elbow[0];
    const dy = wrist[1] - elbow[1];
    const dz = wrist[2] - elbow[2];
    const len = Math.max(Math.hypot(dx, dy, dz), 0.05 * h);
    const handLen = clamp(len * 0.40, 0.04 * h, 0.095 * h);
    return [
      wrist[0] + (dx / len) * handLen,
      Math.max(minY + 0.15 * h, wrist[1] + (dy / len) * handLen),
      wrist[2] + (dz / len) * handLen,
    ];
  };

  const hipOffsetL = Math.max(0.045 * h, Math.min(Math.abs(markers.knee_L[0] - groin[0]) * 0.65, 0.095 * h));
  const hipOffsetR = Math.max(0.045 * h, Math.min(Math.abs(markers.knee_R[0] - groin[0]) * 0.65, 0.095 * h));
  const hipY = Math.max(markers.knee_L[1] + 0.08 * h, groin[1] + 0.015 * h);

  const footReachL = footReachAt(markers.ankle_L, 1);
  const footReachR = footReachAt(markers.ankle_R, -1);
  const footY = Math.max(minY + 0.020 * h, markers.ankle_L[1] - 0.032 * h);
  const toeY = Math.max(minY + 0.012 * h, footY - 0.008 * h);

  const segments: Record<string, { head: Vec3; tail: Vec3 }> = {
    hips: { head: pelvisPt, tail: spineTailPt },
    spine: { head: spineTailPt, tail: chestTailPt },
    chest: { head: chestTailPt, tail: upperChestTailPt },
    upper_chest: { head: upperChestTailPt, tail: neckTailPt },
    neck: { head: neckTailPt, tail: chin },
    head: { head: chin, tail: headTipPt },
    eye_L: { head: [chin[0] + eyeOffsetX, eyeY, eyeHeadZ], tail: [chin[0] + eyeOffsetX, eyeY, eyeTailZ] },
    eye_R: { head: [chin[0] - eyeOffsetX, eyeY, eyeHeadZ], tail: [chin[0] - eyeOffsetX, eyeY, eyeTailZ] },
    shoulder_L: {
      head: [
        upperChestTailPt[0] + 0.35 * (markers.shoulder_L[0] - upperChestTailPt[0]),
        Math.min(
          neckTailPt[1] - 0.015 * h,
          Math.max(upperChestTailPt[1], 0.55 * upperChestTailPt[1] + 0.45 * markers.shoulder_L[1]),
        ),
        0.5 * (upperChestTailPt[2] + markers.shoulder_L[2]),
      ],
      tail: markers.shoulder_L,
    },
    shoulder_R: {
      head: [
        upperChestTailPt[0] + 0.35 * (markers.shoulder_R[0] - upperChestTailPt[0]),
        Math.min(
          neckTailPt[1] - 0.015 * h,
          Math.max(upperChestTailPt[1], 0.55 * upperChestTailPt[1] + 0.45 * markers.shoulder_R[1]),
        ),
        0.5 * (upperChestTailPt[2] + markers.shoulder_R[2]),
      ],
      tail: markers.shoulder_R,
    },
    upper_arm_L: { head: markers.shoulder_L, tail: markers.elbow_L },
    upper_arm_R: { head: markers.shoulder_R, tail: markers.elbow_R },
    lower_arm_L: { head: markers.elbow_L, tail: markers.wrist_L },
    lower_arm_R: { head: markers.elbow_R, tail: markers.wrist_R },
    hand_L: { head: markers.wrist_L, tail: extendHandTip(markers.elbow_L, markers.wrist_L) },
    hand_R: { head: markers.wrist_R, tail: extendHandTip(markers.elbow_R, markers.wrist_R) },
    upper_leg_L: { head: [groin[0] + hipOffsetL, hipY, groin[2]], tail: markers.knee_L },
    upper_leg_R: { head: [groin[0] - hipOffsetR, hipY, groin[2]], tail: markers.knee_R },
    lower_leg_L: { head: markers.knee_L, tail: markers.ankle_L },
    lower_leg_R: { head: markers.knee_R, tail: markers.ankle_R },
    foot_L: {
      head: markers.ankle_L,
      tail: [markers.ankle_L[0], footY, markers.ankle_L[2] + 0.58 * footReachL],
    },
    foot_R: {
      head: markers.ankle_R,
      tail: [markers.ankle_R[0], footY, markers.ankle_R[2] + 0.58 * footReachR],
    },
    toe_L: {
      head: [markers.ankle_L[0], footY, markers.ankle_L[2] + 0.58 * footReachL],
      tail: [markers.ankle_L[0], toeY, markers.ankle_L[2] + 0.92 * footReachL],
    },
    toe_R: {
      head: [markers.ankle_R[0], footY, markers.ankle_R[2] + 0.58 * footReachR],
      tail: [markers.ankle_R[0], toeY, markers.ankle_R[2] + 0.92 * footReachR],
    },
  };

  void cz;
  return {
    template: "H-Core",
    bones: HCORE_BONE_SPECS.map((s) => {
      const seg = segments[s.name];
      return {
        id: s.id,
        name: s.name,
        displayName: s.name,
        parent: s.parent,
        side: s.side,
        region: s.region,
        head: seg ? [...seg.head] : [...s.defaultHead],
        tail: seg ? [...seg.tail] : [...s.defaultTail],
        rollDeg: 0,
        confidence: s.defaultConfidence,
      };
    }),
  };
}

export function fitInitialHCoreRig(rootObject: THREE.Object3D): EditorRig {
  const markers = estimateInitialRigMarkers(rootObject);
  return fitRigFromMarkers(markers, rootObject);
}

export function buildCachedRigMesh(rootObject: THREE.Object3D): CachedRigMesh {
  rootObject.updateMatrixWorld(true);
  const slices: CachedMeshSlice[] = [];
  const meshes: THREE.Mesh[] = [];
  let totalVerts = 0;

  rootObject.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const posAttr = child.geometry.getAttribute("position");
      if (posAttr && posAttr.count > 0) {
        slices.push({
          meshIndex: meshes.length,
          vertexOffset: totalVerts,
          vertexCount: posAttr.count,
        });
        meshes.push(child);
        totalVerts += posAttr.count;
      }
    }
  });

  const restPositions = new Float32Array(totalVerts * 3);
  const minPt: Vec3 = [Infinity, Infinity, Infinity];
  const maxPt: Vec3 = [-Infinity, -Infinity, -Infinity];
  const vTmp = new THREE.Vector3();

  // Map welded spatial key -> list of global vertex indices sharing that exact position
  const posKeyToVerts = new Map<string, number[]>();
  const edgeSet = new Set<string>();
  const addEdge = (a: number, b: number) => {
    if (a === b) return;
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    edgeSet.add(key);
  };

  for (let mIdx = 0; mIdx < meshes.length; mIdx += 1) {
    const mesh = meshes[mIdx];
    const slice = slices[mIdx];
    if (!mesh || !slice) continue;
    const posAttr = mesh.geometry.getAttribute("position");
    const offset = slice.vertexOffset;

    for (let i = 0; i < slice.vertexCount; i += 1) {
      vTmp.fromBufferAttribute(posAttr, i).applyMatrix4(mesh.matrixWorld);
      const gi = offset + i;
      restPositions[gi * 3] = vTmp.x;
      restPositions[gi * 3 + 1] = vTmp.y;
      restPositions[gi * 3 + 2] = vTmp.z;
      if (vTmp.x < minPt[0]) minPt[0] = vTmp.x;
      if (vTmp.y < minPt[1]) minPt[1] = vTmp.y;
      if (vTmp.z < minPt[2]) minPt[2] = vTmp.z;
      if (vTmp.x > maxPt[0]) maxPt[0] = vTmp.x;
      if (vTmp.y > maxPt[1]) maxPt[1] = vTmp.y;
      if (vTmp.z > maxPt[2]) maxPt[2] = vTmp.z;

      const pk = `${Math.round(vTmp.x * 1e4)}_${Math.round(vTmp.y * 1e4)}_${Math.round(vTmp.z * 1e4)}`;
      const bucket = posKeyToVerts.get(pk);
      if (bucket) {
        bucket.push(gi);
      } else {
        posKeyToVerts.set(pk, [gi]);
      }
    }

    const idxAttr = mesh.geometry.getIndex();
    const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(slice.vertexCount / 3);
    for (let f = 0; f < triCount; f += 1) {
      const a = offset + (idxAttr ? idxAttr.getX(f * 3) : f * 3);
      const b = offset + (idxAttr ? idxAttr.getX(f * 3 + 1) : f * 3 + 1);
      const c = offset + (idxAttr ? idxAttr.getX(f * 3 + 2) : f * 3 + 2);
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }
  }

  // Link coincident seam vertices cleanly so smoothing bridges UV/normal splits
  const weldGroups: number[][] = [];
  for (const group of posKeyToVerts.values()) {
    const g0 = group[0];
    if (group.length > 1 && g0 !== undefined) {
      weldGroups.push(group);
      for (let i = 1; i < group.length; i += 1) {
        const gi = group[i];
        if (gi !== undefined) addEdge(g0, gi);
      }
    }
  }

  const edgeSrc = new Int32Array(edgeSet.size * 2);
  const edgeDst = new Int32Array(edgeSet.size * 2);
  const vertexDegree = new Float32Array(totalVerts);
  let ePtr = 0;
  for (const k of edgeSet) {
    const sep = k.indexOf(":");
    const a = Number(k.slice(0, sep));
    const b = Number(k.slice(sep + 1));
    edgeSrc[ePtr] = a;
    edgeDst[ePtr] = b;
    vertexDegree[b] = (vertexDegree[b] ?? 0) + 1;
    ePtr += 1;
    edgeSrc[ePtr] = b;
    edgeDst[ePtr] = a;
    vertexDegree[a] = (vertexDegree[a] ?? 0) + 1;
    ePtr += 1;
  }

  const safeMin: Vec3 = Number.isFinite(minPt[0]) ? minPt : [0, 0, 0];
  const safeMax: Vec3 = Number.isFinite(maxPt[0]) ? maxPt : [0, 0, 0];
  const dx = safeMax[0] - safeMin[0];
  const dy = safeMax[1] - safeMin[1];
  const dz = safeMax[2] - safeMin[2];
  const bboxDiag = Math.max(Math.hypot(dx, dy, dz), 1e-3);

  return {
    vertexCount: totalVerts,
    restPositions,
    bboxMin: safeMin,
    bboxMax: safeMax,
    bboxDiag,
    edgeSrc,
    edgeDst,
    vertexDegree,
    weldGroups,
    slices,
  };
}

function unifyCoincidentDenseWeights(
  dense: Float32Array,
  nBones: number,
  weldGroups: number[][],
): void {
  if (weldGroups.length === 0) return;
  const meanRow = new Float32Array(nBones);
  for (const group of weldGroups) {
    const m = group.length;
    if (m <= 1) continue;
    meanRow.fill(0);
    for (const v of group) {
      const base = v * nBones;
      for (let j = 0; j < nBones; j += 1) {
        meanRow[j] = (meanRow[j] ?? 0) + (dense[base + j] ?? 0);
      }
    }
    let rowSum = 0;
    for (let j = 0; j < nBones; j += 1) {
      const val = (meanRow[j] ?? 0) / m;
      meanRow[j] = val;
      rowSum += val;
    }
    const inv = rowSum > 1e-12 ? 1 / rowSum : 1 / nBones;
    for (let j = 0; j < nBones; j += 1) {
      meanRow[j] = (meanRow[j] ?? 0) * inv;
    }
    for (const v of group) {
      const base = v * nBones;
      for (let j = 0; j < nBones; j += 1) {
        dense[base + j] = meanRow[j] ?? 0;
      }
    }
  }
}

function denseToTop4Sparse(
  dense: Float32Array,
  nVerts: number,
  nBones: number,
  minWeight = 0.01,
): EditorSkinWeights {
  const indices = new Int32Array(nVerts * 4);
  const weights = new Float32Array(nVerts * 4);
  const candOrder = Array.from({ length: nBones }, (_, j) => j);

  for (let v = 0; v < nVerts; v += 1) {
    const base = v * nBones;
    candOrder.sort((a, b) => (dense[base + b] ?? 0) - (dense[base + a] ?? 0));
    let keptSum = 0;
    for (let k = 0; k < 4; k += 1) {
      const bId = candOrder[k] ?? 0;
      const wVal = dense[base + bId] ?? 0;
      const finalW = k === 0 || wVal >= minWeight ? wVal : 0;
      indices[v * 4 + k] = bId;
      weights[v * 4 + k] = finalW;
      keptSum += finalW;
    }
    const invK = keptSum > 1e-12 ? 1 / keptSum : 1;
    for (let k = 0; k < 4; k += 1) {
      weights[v * 4 + k] = (weights[v * 4 + k] ?? 0) * invK;
    }
  }
  return { vertexCount: nVerts, maxInfluences: 4, indices, weights };
}

function resolveCanonicalHCoreBoneName(rawName: string): string | null {
  const cleaned = rawName.trim().replace(/^mixamorig\d*[:._-]?/i, "").replace(/^DEF-/i, "");
  const low = cleaned.toLowerCase();
  const exactAliases: Record<string, string> = {
    hips: "hips",
    pelvis: "hips",
    root_hips: "hips",
    spine: "spine",
    spine_01: "spine",
    spine01: "spine",
    chest: "chest",
    spine1: "chest",
    spine_02: "chest",
    spine02: "chest",
    upper_chest: "upper_chest",
    upperchest: "upper_chest",
    spine2: "upper_chest",
    spine_03: "upper_chest",
    spine03: "upper_chest",
    neck: "neck",
    neck_01: "neck",
    head: "head",
    eye_l: "eye_L",
    lefteye: "eye_L",
    "eye.l": "eye_L",
    eye_r: "eye_R",
    righteye: "eye_R",
    "eye.r": "eye_R",
    shoulder_l: "shoulder_L",
    leftshoulder: "shoulder_L",
    clavicle_l: "shoulder_L",
    "shoulder.l": "shoulder_L",
    shoulder_r: "shoulder_R",
    rightshoulder: "shoulder_R",
    clavicle_r: "shoulder_R",
    "shoulder.r": "shoulder_R",
    upper_arm_l: "upper_arm_L",
    upperarm_l: "upper_arm_L",
    leftupperarm: "upper_arm_L",
    leftarm: "upper_arm_L",
    "upper_arm.l": "upper_arm_L",
    upper_arm_r: "upper_arm_R",
    upperarm_r: "upper_arm_R",
    rightupperarm: "upper_arm_R",
    rightarm: "upper_arm_R",
    "upper_arm.r": "upper_arm_R",
    lower_arm_l: "lower_arm_L",
    lowerarm_l: "lower_arm_L",
    leftlowerarm: "lower_arm_L",
    leftforearm: "lower_arm_L",
    "forearm.l": "lower_arm_L",
    lower_arm_r: "lower_arm_R",
    lowerarm_r: "lower_arm_R",
    rightlowerarm: "lower_arm_R",
    rightforearm: "lower_arm_R",
    "forearm.r": "lower_arm_R",
    hand_l: "hand_L",
    lefthand: "hand_L",
    "hand.l": "hand_L",
    hand_r: "hand_R",
    righthand: "hand_R",
    "hand.r": "hand_R",
    upper_leg_l: "upper_leg_L",
    leftupperleg: "upper_leg_L",
    leftupleg: "upper_leg_L",
    thigh_l: "upper_leg_L",
    "thigh.l": "upper_leg_L",
    upper_leg_r: "upper_leg_R",
    rightupperleg: "upper_leg_R",
    rightupleg: "upper_leg_R",
    thigh_r: "upper_leg_R",
    "thigh.r": "upper_leg_R",
    lower_leg_l: "lower_leg_L",
    leftlowerleg: "lower_leg_L",
    leftleg: "lower_leg_L",
    calf_l: "lower_leg_L",
    "shin.l": "lower_leg_L",
    lower_leg_r: "lower_leg_R",
    rightlowerleg: "lower_leg_R",
    rightleg: "lower_leg_R",
    calf_r: "lower_leg_R",
    "shin.r": "lower_leg_R",
    foot_l: "foot_L",
    leftfoot: "foot_L",
    "foot.l": "foot_L",
    foot_r: "foot_R",
    rightfoot: "foot_R",
    "foot.r": "foot_R",
    toe_l: "toe_L",
    lefttoebase: "toe_L",
    lefttoes: "toe_L",
    ball_l: "toe_L",
    "toe.l": "toe_L",
    toe_r: "toe_R",
    righttoebase: "toe_R",
    righttoes: "toe_R",
    ball_r: "toe_R",
    "toe.r": "toe_R",
  };
  return exactAliases[low] ?? null;
}

export function extractEmbeddedRigFromObject(
  rootObject: THREE.Object3D,
  cached: CachedRigMesh,
): { rig: EditorRig; weights: EditorSkinWeights } | null {
  rootObject.updateMatrixWorld(true);

  const skinnedMeshes: THREE.SkinnedMesh[] = [];
  rootObject.traverse((child) => {
    if (child instanceof THREE.SkinnedMesh && child.skeleton && child.skeleton.bones.length >= 10) {
      skinnedMeshes.push(child);
    }
  });
  if (skinnedMeshes.length === 0) return null;

  const hcoreNameToId = new Map(HCORE_BONE_SPECS.map((s) => [s.name, s.id]));
  const primaryMesh = skinnedMeshes[0];
  if (!primaryMesh) return null;

  const boneHeadsWorld = new Map<number, Vec3>();
  const boneObjByHCoreId = new Map<number, THREE.Bone>();
  const worldPos = new THREE.Vector3();

  for (const skMesh of skinnedMeshes) {
    for (const b of skMesh.skeleton.bones) {
      const canonName = resolveCanonicalHCoreBoneName(b.name);
      if (!canonName) continue;
      const hId = hcoreNameToId.get(canonName);
      if (hId === undefined || boneHeadsWorld.has(hId)) continue;
      b.getWorldPosition(worldPos);
      boneHeadsWorld.set(hId, [worldPos.x, worldPos.y, worldPos.z]);
      boneObjByHCoreId.set(hId, b);
    }
  }

  // Must cover core humanoid hierarchy to adopt embedded rig cleanly
  const requiredNames = ["hips", "spine", "head", "upper_arm_L", "upper_arm_R", "upper_leg_L", "upper_leg_R"];
  for (const req of requiredNames) {
    const reqId = hcoreNameToId.get(req);
    if (reqId === undefined || !boneHeadsWorld.has(reqId)) {
      return null;
    }
  }

  // Direct children lookup for deriving joint tails from connected child heads
  const childrenMap = new Map<string, string[]>();
  for (const spec of HCORE_BONE_SPECS) {
    if (spec.parent) {
      const list = childrenMap.get(spec.parent) ?? [];
      list.push(spec.name);
      childrenMap.set(spec.parent, list);
    }
  }

  const headOfName = (name: string): Vec3 | null => {
    const id = hcoreNameToId.get(name);
    return id !== undefined ? (boneHeadsWorld.get(id) ?? null) : null;
  };

  // Fill any missing optional bones (e.g. eye_L/R or upper_chest) gracefully
  const hipsHead = headOfName("hips") ?? [0, 0.96, 0];
  const headHead = headOfName("head") ?? [0, 1.54, 0];
  const h = Math.max(cached.bboxMax[1] - cached.bboxMin[1], 0.5);

  const resolvedHeads: Vec3[] = HCORE_BONE_SPECS.map((spec) => {
    const direct = boneHeadsWorld.get(spec.id);
    if (direct) return direct;
    if (spec.name === "eye_L" || spec.name === "eye_R") {
      const sign = spec.side === "L" ? 1 : -1;
      return [headHead[0] + sign * 0.02 * h, headHead[1] + 0.04 * h, headHead[2] + 0.05 * h];
    }
    const parentPt = spec.parent ? headOfName(spec.parent) : null;
    if (parentPt) return [...parentPt];
    return [...hipsHead];
  });

  const resolvedTails: Vec3[] = HCORE_BONE_SPECS.map((spec, idx) => {
    const myHead = resolvedHeads[idx] ?? [...spec.defaultHead];
    const directChildren = childrenMap.get(spec.name) ?? [];
    for (const childName of directChildren) {
      if (childName.startsWith("eye_")) continue;
      const cId = hcoreNameToId.get(childName);
      if (cId !== undefined && boneHeadsWorld.has(cId)) {
        const cHead = resolvedHeads[cId] ?? myHead;
        const d = Math.hypot(cHead[0] - myHead[0], cHead[1] - myHead[1], cHead[2] - myHead[2]);
        if (d > 1e-4) return cHead;
      }
    }
    // Leaf bone tail along parent->head direction (or bone local +Y axis)
    if (spec.name === "eye_L" || spec.name === "eye_R") {
      return [myHead[0], myHead[1], myHead[2] + 0.025 * h];
    }
    const bObj = boneObjByHCoreId.get(spec.id);
    if (spec.parent) {
      const pId = hcoreNameToId.get(spec.parent);
      const pHead = pId !== undefined ? resolvedHeads[pId] : undefined;
      if (pHead) {
        const dx = myHead[0] - pHead[0];
        const dy = myHead[1] - pHead[1];
        const dz = myHead[2] - pHead[2];
        const len = Math.hypot(dx, dy, dz);
        if (len > 1e-4) {
          const ext = spec.name === "head" ? 0.085 * h : spec.name.startsWith("toe_") ? 0.035 * h : 0.05 * h;
          return [myHead[0] + (dx / len) * ext, myHead[1] + (dy / len) * ext, myHead[2] + (dz / len) * ext];
        }
      }
    }
    if (bObj) {
      const q = new THREE.Quaternion();
      bObj.getWorldQuaternion(q);
      const yAxis = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
      const ext = 0.05 * h;
      return [myHead[0] + yAxis.x * ext, myHead[1] + yAxis.y * ext, myHead[2] + yAxis.z * ext];
    }
    return [myHead[0], myHead[1] + 0.05 * h, myHead[2]];
  });

  const rig: EditorRig = {
    template: "H-Core",
    bones: HCORE_BONE_SPECS.map((spec, idx) => ({
      id: spec.id,
      name: spec.name,
      displayName: spec.name,
      parent: spec.parent,
      side: spec.side,
      region: spec.region,
      head: resolvedHeads[idx] ?? [...spec.defaultHead],
      tail: resolvedTails[idx] ?? [...spec.defaultTail],
      rollDeg: 0,
      confidence: 0.96,
    })),
  };

  // Map per-vertex skinIndex + skinWeight across slices into dense [V, 24], bridging unmapped children to ancestors
  const nVerts = cached.vertexCount;
  const nBones = HCORE_BONE_SPECS.length;
  const dense = new Float32Array(nVerts * nBones);

  const meshByIndex = new Map<THREE.Mesh, number>();
  let mPtr = 0;
  rootObject.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry?.getAttribute("position")) {
      meshByIndex.set(child, mPtr);
      mPtr += 1;
    }
  });

  const sliceByMeshIdx = new Map(cached.slices.map((s) => [s.meshIndex, s]));
  for (const skMesh of skinnedMeshes) {
    const mIdx = meshByIndex.get(skMesh);
    const slice = mIdx !== undefined ? sliceByMeshIdx.get(mIdx) : undefined;
    if (!slice) continue;

    const skinIdxAttr = skMesh.geometry.getAttribute("skinIndex");
    const skinWAttr = skMesh.geometry.getAttribute("skinWeight");
    if (!skinIdxAttr || !skinWAttr) continue;

    const skBones = skMesh.skeleton.bones;
    const boneToHCore = new Int32Array(skBones.length);
    for (let j = 0; j < skBones.length; j += 1) {
      let cur: THREE.Object3D | null = skBones[j] ?? null;
      let mappedId = 0; // root hips fallback
      while (cur) {
        if (cur instanceof THREE.Bone) {
          const canon = resolveCanonicalHCoreBoneName(cur.name);
          if (canon) {
            const cId = hcoreNameToId.get(canon);
            if (cId !== undefined) {
              mappedId = cId;
              break;
            }
          }
        }
        cur = cur.parent;
      }
      boneToHCore[j] = mappedId;
    }

    for (let i = 0; i < slice.vertexCount; i += 1) {
      const gi = slice.vertexOffset + i;
      const base = gi * nBones;
      const idx4 = [
        Math.round(skinIdxAttr.getX(i)),
        Math.round(skinIdxAttr.getY(i)),
        Math.round(skinIdxAttr.getZ(i)),
        Math.round(skinIdxAttr.getW(i)),
      ];
      const w4 = [
        Math.max(0, skinWAttr.getX(i)),
        Math.max(0, skinWAttr.getY(i)),
        Math.max(0, skinWAttr.getZ(i)),
        Math.max(0, skinWAttr.getW(i)),
      ];
      let sum = 0;
      for (let k = 0; k < 4; k += 1) {
        const wVal = w4[k] ?? 0;
        const jRaw = idx4[k] ?? 0;
        if (wVal > 0 && jRaw >= 0 && jRaw < boneToHCore.length) {
          const hId = boneToHCore[jRaw] ?? 0;
          dense[base + hId] = (dense[base + hId] ?? 0) + wVal;
          sum += wVal;
        }
      }
      if (sum > 1e-12) {
        const inv = 1 / sum;
        for (let hId = 0; hId < nBones; hId += 1) {
          dense[base + hId] = (dense[base + hId] ?? 0) * inv;
        }
      } else {
        dense[base] = 1;
      }
    }
  }

  unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
  const weights = denseToTop4Sparse(dense, nVerts, nBones, 0.005);
  return { rig, weights };
}

export function resolveSkinWeightsCached(
  cached: CachedRigMesh,
  rig: EditorRig,
  options?: { smoothIters?: number; falloffPower?: number },
): { weights: EditorSkinWeights; elapsedMs: number } {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const nVerts = cached.vertexCount;
  const nBones = rig.bones.length;
  const smoothIters = options?.smoothIters ?? 3;
  const power = options?.falloffPower ?? 4.0;
  const eps = cached.bboxDiag * 0.025;

  const dense = new Float32Array(nVerts * nBones);
  const segX = new Float64Array(nBones);
  const segY = new Float64Array(nBones);
  const segZ = new Float64Array(nBones);
  const segLenSq = new Float64Array(nBones);

  for (let j = 0; j < nBones; j += 1) {
    const b = rig.bones[j];
    if (!b) continue;
    const sx = b.tail[0] - b.head[0];
    const sy = b.tail[1] - b.head[1];
    const sz = b.tail[2] - b.head[2];
    segX[j] = sx;
    segY[j] = sy;
    segZ[j] = sz;
    segLenSq[j] = Math.max(sx * sx + sy * sy + sz * sz, 1e-10);
  }

  for (let v = 0; v < nVerts; v += 1) {
    const vx = cached.restPositions[v * 3] ?? 0;
    const vy = cached.restPositions[v * 3 + 1] ?? 0;
    const vz = cached.restPositions[v * 3 + 2] ?? 0;
    let sum = 0;
    const base = v * nBones;
    for (let j = 0; j < nBones; j += 1) {
      const b = rig.bones[j];
      if (!b) continue;
      const rx = vx - b.head[0];
      const ry = vy - b.head[1];
      const rz = vz - b.head[2];
      const sx = segX[j] ?? 0;
      const sy = segY[j] ?? 0;
      const sz = segZ[j] ?? 0;
      const lenSq = segLenSq[j] ?? 1;
      const dot = rx * sx + ry * sy + rz * sz;
      const t = Math.min(1, Math.max(0, dot / lenSq));
      const cx = b.head[0] + t * sx;
      const cy = b.head[1] + t * sy;
      const cz = b.head[2] + t * sz;
      const dist = Math.hypot(vx - cx, vy - cy, vz - cz);
      const raw = Math.pow(dist + eps, -power);
      dense[base + j] = raw;
      sum += raw;
    }
    const inv = sum > 1e-12 ? 1 / sum : 1 / nBones;
    for (let j = 0; j < nBones; j += 1) {
      dense[base + j] = (dense[base + j] ?? 0) * inv;
    }
  }

  if (smoothIters > 0 && cached.edgeSrc.length > 0) {
    const accum = new Float32Array(nVerts * nBones);
    unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
    for (let it = 0; it < smoothIters; it += 1) {
      accum.fill(0);
      for (let e = 0; e < cached.edgeSrc.length; e += 1) {
        const s = (cached.edgeSrc[e] ?? 0) * nBones;
        const d = (cached.edgeDst[e] ?? 0) * nBones;
        for (let j = 0; j < nBones; j += 1) {
          accum[d + j] = (accum[d + j] ?? 0) + (dense[s + j] ?? 0);
        }
      }
      for (let v = 0; v < nVerts; v += 1) {
        const deg = cached.vertexDegree[v] ?? 0;
        if (deg <= 0) continue;
        const invDeg = 1 / deg;
        const base = v * nBones;
        let rowSum = 0;
        for (let j = 0; j < nBones; j += 1) {
          const nxt = 0.58 * (dense[base + j] ?? 0) + 0.42 * ((accum[base + j] ?? 0) * invDeg);
          dense[base + j] = nxt;
          rowSum += nxt;
        }
        const invSum = rowSum > 1e-12 ? 1 / rowSum : 1 / nBones;
        for (let j = 0; j < nBones; j += 1) {
          dense[base + j] = (dense[base + j] ?? 0) * invSum;
        }
      }
      unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
    }
  } else {
    unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
  }

  const sparse = denseToTop4Sparse(dense, nVerts, nBones, 0.01);
  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    weights: sparse,
    elapsedMs: Math.max(0, t1 - t0),
  };
}

export function moveRigJoint(
  rig: EditorRig,
  boneName: string,
  endpoint: "head" | "tail",
  newPosition: Vec3,
  options?: { mirrorSymmetry?: boolean },
): EditorRig {
  const mirrorSym = options?.mirrorSymmetry ?? true;
  const centerX = rig.bones.find((b) => b.name === "hips")?.head[0] ?? 0;
  const mirrorName = canonicalMirrorBoneName(boneName);
  const mirroredPos: Vec3 = [2 * centerX - newPosition[0], newPosition[1], newPosition[2]];

  return {
    ...rig,
    bones: rig.bones.map((bone) => {
      if (bone.name === boneName) {
        return {
          ...bone,
          [endpoint]: [newPosition[0], newPosition[1], newPosition[2]],
        };
      }
      if (mirrorSym && mirrorName !== boneName && bone.name === mirrorName) {
        return {
          ...bone,
          [endpoint]: [...mirroredPos],
        };
      }
      return bone;
    }),
  };
}

export function setRigBoneRoll(
  rig: EditorRig,
  boneName: string,
  rollDeg: number,
  options?: { mirrorSymmetry?: boolean },
): EditorRig {
  const mirrorSym = options?.mirrorSymmetry ?? true;
  const wrapped = wrapAngleDeg(rollDeg);
  const mirrorName = canonicalMirrorBoneName(boneName);
  const mirrorWrapped = wrapAngleDeg(-wrapped);

  return {
    ...rig,
    bones: rig.bones.map((bone) => {
      if (bone.name === boneName) {
        return { ...bone, rollDeg: wrapped };
      }
      if (mirrorSym && mirrorName !== boneName && bone.name === mirrorName) {
        return { ...bone, rollDeg: mirrorWrapped };
      }
      return bone;
    }),
  };
}

export function renameRigBone(rig: EditorRig, boneName: string, newDisplayName: string): EditorRig {
  const cleaned = newDisplayName.trim();
  if (!cleaned) {
    throw new Error("Bone display name cannot be empty.");
  }
  const conflict = rig.bones.find(
    (b) => b.name !== boneName && (b.displayName === cleaned || b.name === cleaned),
  );
  if (conflict) {
    throw new Error(`Display name '${cleaned}' conflicts with existing bone '${conflict.name}'.`);
  }
  return {
    ...rig,
    bones: rig.bones.map((b) => (b.name === boneName ? { ...b, displayName: cleaned } : b)),
  };
}

function isDescendantOf(rig: EditorRig, candidateName: string, rootName: string): boolean {
  const byName = new Map(rig.bones.map((b) => [b.name, b]));
  let curr: string | null | undefined = candidateName;
  let guard = 0;
  while (curr && guard <= rig.bones.length + 1) {
    if (curr === rootName) return true;
    curr = byName.get(curr)?.parent;
    guard += 1;
  }
  return false;
}

export function getAllowedParentNames(rig: EditorRig, boneName: string): string[] {
  const bone = rig.bones.find((b) => b.name === boneName);
  if (!bone || bone.parent === null) return [];

  return rig.bones
    .filter((cand) => {
      if (cand.name === boneName) return false;
      if (isDescendantOf(rig, cand.name, boneName)) return false;
      // Template rule: central bones stay on central spine/head; _L/_R only attach to same side or C
      if (bone.side === "C" && cand.side !== "C") return false;
      if (bone.side !== "C" && cand.side !== "C" && cand.side !== bone.side) return false;
      return true;
    })
    .map((b) => b.name);
}

export function reparentRigBone(rig: EditorRig, boneName: string, newParent: string): EditorRig {
  const allowed = getAllowedParentNames(rig, boneName);
  if (!allowed.includes(newParent)) {
    throw new Error(`Reparenting '${boneName}' under '${newParent}' violates H-Core template rules.`);
  }
  return {
    ...rig,
    bones: rig.bones.map((b) => (b.name === boneName ? { ...b, parent: newParent } : b)),
  };
}

export function normalizeRigWeights(skin: EditorSkinWeights): EditorSkinWeights {
  const outIdx = new Int32Array(skin.indices);
  const outW = new Float32Array(skin.weights);
  const nVerts = skin.vertexCount;
  for (let v = 0; v < nVerts; v += 1) {
    let sum = 0;
    for (let k = 0; k < 4; k += 1) {
      const val = Math.max(0, outW[v * 4 + k] ?? 0);
      outW[v * 4 + k] = val;
      sum += val;
    }
    if (sum <= 1e-12) {
      outW[v * 4] = 1.0;
      for (let k = 1; k < 4; k += 1) outW[v * 4 + k] = 0.0;
    } else {
      const inv = 1 / sum;
      for (let k = 0; k < 4; k += 1) outW[v * 4 + k] = (outW[v * 4 + k] ?? 0) * inv;
    }
  }
  return { vertexCount: nVerts, maxInfluences: 4, indices: outIdx, weights: outW };
}

export function smoothRigWeights(
  skin: EditorSkinWeights,
  cached: CachedRigMesh,
  options?: { boneId?: number; iterations?: number; alpha?: number },
): EditorSkinWeights {
  const nVerts = skin.vertexCount;
  const nBones = 24;
  const iters = options?.iterations ?? 2;
  const alpha = Math.min(1, Math.max(0, options?.alpha ?? 0.35));
  const targetBone = options?.boneId;

  const dense = new Float32Array(nVerts * nBones);
  for (let v = 0; v < nVerts; v += 1) {
    for (let k = 0; k < 4; k += 1) {
      const b = skin.indices[v * 4 + k] ?? -1;
      if (b >= 0 && b < nBones) {
        dense[v * nBones + b] = (dense[v * nBones + b] ?? 0) + (skin.weights[v * 4 + k] ?? 0);
      }
    }
  }

  const accum = new Float32Array(nVerts * nBones);
  for (let it = 0; it < iters; it += 1) {
    accum.fill(0);
    for (let e = 0; e < cached.edgeSrc.length; e += 1) {
      const s = (cached.edgeSrc[e] ?? 0) * nBones;
      const d = (cached.edgeDst[e] ?? 0) * nBones;
      for (let j = 0; j < nBones; j += 1) {
        accum[d + j] = (accum[d + j] ?? 0) + (dense[s + j] ?? 0);
      }
    }
    for (let v = 0; v < nVerts; v += 1) {
      const deg = cached.vertexDegree[v] ?? 0;
      if (deg <= 0) continue;
      const invDeg = 1 / deg;
      const base = v * nBones;
      let sum = 0;
      for (let j = 0; j < nBones; j += 1) {
        if (targetBone === undefined || j === targetBone) {
          dense[base + j] = (1 - alpha) * (dense[base + j] ?? 0) + alpha * ((accum[base + j] ?? 0) * invDeg);
        }
        sum += dense[base + j] ?? 0;
      }
      const invSum = sum > 1e-12 ? 1 / sum : 1;
      for (let j = 0; j < nBones; j += 1) {
        dense[base + j] = (dense[base + j] ?? 0) * invSum;
      }
      unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
    }
    unifyCoincidentDenseWeights(dense, nBones, cached.weldGroups);
  }
  return denseToTop4Sparse(dense, nVerts, nBones, 0.005);
}

export function mirrorRigWeights(
  skin: EditorSkinWeights,
  cached: CachedRigMesh,
  rig: EditorRig,
  direction: WeightMirrorDirection,
): EditorSkinWeights {
  const nVerts = skin.vertexCount;
  const centerX = rig.bones.find((b) => b.name === "hips")?.head[0] ?? 0;
  const nameToId = new Map(rig.bones.map((b) => [b.name, b.id]));
  const mirrorBoneMap = rig.bones.map((b) => nameToId.get(canonicalMirrorBoneName(b.name)) ?? b.id);

  const srcVerts: number[] = [];
  const dstVerts: number[] = [];
  for (let v = 0; v < nVerts; v += 1) {
    const rx = (cached.restPositions[v * 3] ?? 0) - centerX;
    if (direction === "L_to_R") {
      if (rx > 1e-4) srcVerts.push(v);
      else if (rx < -1e-4) dstVerts.push(v);
    } else {
      if (rx < -1e-4) srcVerts.push(v);
      else if (rx > 1e-4) dstVerts.push(v);
    }
  }

  const outIdx = new Int32Array(skin.indices);
  const outW = new Float32Array(skin.weights);
  if (srcVerts.length === 0 || dstVerts.length === 0) {
    return { vertexCount: nVerts, maxInfluences: 4, indices: outIdx, weights: outW };
  }

  const cell = Math.max(cached.bboxDiag / 36, 1e-4);
  const buckets = new Map<string, number[]>();
  for (const sv of srcVerts) {
    const x = cached.restPositions[sv * 3] ?? 0;
    const y = cached.restPositions[sv * 3 + 1] ?? 0;
    const z = cached.restPositions[sv * 3 + 2] ?? 0;
    const key = `${Math.floor(x / cell)}_${Math.floor(y / cell)}_${Math.floor(z / cell)}`;
    const list = buckets.get(key);
    if (list) list.push(sv);
    else buckets.set(key, [sv]);
  }

  for (const dv of dstVerts) {
    const mx = 2 * centerX - (cached.restPositions[dv * 3] ?? 0);
    const my = cached.restPositions[dv * 3 + 1] ?? 0;
    const mz = cached.restPositions[dv * 3 + 2] ?? 0;
    const cx = Math.floor(mx / cell);
    const cy = Math.floor(my / cell);
    const cz = Math.floor(mz / cell);

    let bestSrc = srcVerts[0] ?? 0;
    let bestDistSq = Infinity;
    let foundInCell = false;

    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const candList = buckets.get(`${cx + dx}_${cy + dy}_${cz + dz}`);
          if (!candList) continue;
          foundInCell = true;
          for (const sv of candList) {
            const ddx = (cached.restPositions[sv * 3] ?? 0) - mx;
            const ddy = (cached.restPositions[sv * 3 + 1] ?? 0) - my;
            const ddz = (cached.restPositions[sv * 3 + 2] ?? 0) - mz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
              bestSrc = sv;
            }
          }
        }
      }
    }

    if (!foundInCell) {
      for (const sv of srcVerts) {
        const ddx = (cached.restPositions[sv * 3] ?? 0) - mx;
        const ddy = (cached.restPositions[sv * 3 + 1] ?? 0) - my;
        const ddz = (cached.restPositions[sv * 3 + 2] ?? 0) - mz;
        const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestSrc = sv;
        }
      }
    }

    for (let k = 0; k < 4; k += 1) {
      const rawBone = skin.indices[bestSrc * 4 + k] ?? -1;
      outIdx[dv * 4 + k] =
        rawBone >= 0 && rawBone < mirrorBoneMap.length ? (mirrorBoneMap[rawBone] ?? 0) : 0;
      outW[dv * 4 + k] = skin.weights[bestSrc * 4 + k] ?? 0;
    }
  }

  return normalizeRigWeights({ vertexCount: nVerts, maxInfluences: 4, indices: outIdx, weights: outW });
}

function heatGradientRgb(val: number): Vec3 {
  const t = Math.min(1, Math.max(0, val));
  if (t < 0.01) return [0.14, 0.22, 0.48]; // deep blue (0 weight)
  if (t < 0.35) {
    const s = (t - 0.01) / 0.34;
    return [0.10 * (1 - s) + 0.06 * s, 0.35 * (1 - s) + 0.78 * s, 0.85];
  }
  if (t < 0.70) {
    const s = (t - 0.35) / 0.35;
    return [0.06 * (1 - s) + 0.96 * s, 0.78 * (1 - s) + 0.80 * s, 0.85 * (1 - s) + 0.12 * s];
  }
  const s = (t - 0.70) / 0.30;
  return [0.96, 0.80 * (1 - s) + 0.18 * s, 0.12 * (1 - s) + 0.14 * s];
}

export function computeWeightHeatmapColors(
  skin: EditorSkinWeights,
  selectedBoneId: number,
): Float32Array {
  const colors = new Float32Array(skin.vertexCount * 3);
  for (let v = 0; v < skin.vertexCount; v += 1) {
    let w = 0;
    for (let k = 0; k < 4; k += 1) {
      if (skin.indices[v * 4 + k] === selectedBoneId) {
        w += skin.weights[v * 4 + k] ?? 0;
      }
    }
    const [r, g, b] = heatGradientRgb(w);
    colors[v * 3] = r;
    colors[v * 3 + 1] = g;
    colors[v * 3 + 2] = b;
  }
  return colors;
}

export function getLowConfidenceBones(rig: EditorRig, threshold: number): RigBone[] {
  return rig.bones
    .filter((b) => b.confidence < threshold)
    .sort((a, b) => a.confidence - b.confidence);
}

export function computeConfidenceHeatmapColors(
  rig: EditorRig,
  skin: EditorSkinWeights,
  threshold: number,
): Float32Array {
  const colors = new Float32Array(skin.vertexCount * 3);
  for (let v = 0; v < skin.vertexCount; v += 1) {
    let blendedConf = 0;
    for (let k = 0; k < 4; k += 1) {
      const bId = skin.indices[v * 4 + k] ?? -1;
      const w = skin.weights[v * 4 + k] ?? 0;
      const bConf = bId >= 0 ? (rig.bones[bId]?.confidence ?? 1.0) : 1.0;
      blendedConf += w * bConf;
    }
    if (blendedConf >= threshold) {
      colors[v * 3] = 0.30;
      colors[v * 3 + 1] = 0.42;
      colors[v * 3 + 2] = 0.56;
    } else {
      const severity = Math.min(1, (threshold - blendedConf) / Math.max(threshold, 0.1));
      colors[v * 3] = 0.92;
      colors[v * 3 + 1] = 0.62 * (1 - severity) + 0.18 * severity;
      colors[v * 3 + 2] = 0.14;
    }
  }
  return colors;
}

export function evaluateFkPose(
  cached: CachedRigMesh,
  rig: EditorRig,
  skin: EditorSkinWeights,
  poseRotations: FkPoseMap,
): {
  deformedPositions: Float32Array;
  posedHeads: Vec3[];
  posedTails: Vec3[];
} {
  const nBones = rig.bones.length;
  const nameToId = new Map(rig.bones.map((b) => [b.name, b.id]));
  const children = new Map<string | null, number[]>();
  for (const b of rig.bones) {
    const arr = children.get(b.parent);
    if (arr) arr.push(b.id);
    else children.set(b.parent, [b.id]);
  }
  const order: number[] = [];
  const queue = [...(children.get(null) ?? [])];
  while (queue.length > 0) {
    const id = queue.shift();
    if (id === undefined) continue;
    const bone = rig.bones[id];
    if (!bone) continue;
    order.push(id);
    const ch = children.get(bone.name);
    if (ch) queue.push(...ch);
  }

  const worldPose = Array.from({ length: nBones }, () => new THREE.Matrix4());
  const skinMats = Array.from({ length: nBones }, () => new THREE.Matrix4());
  const localMat = new THREE.Matrix4();
  const invRest = new THREE.Matrix4();
  const euler = new THREE.Euler();
  const quat = new THREE.Quaternion();
  const scaleOne = new THREE.Vector3(1, 1, 1);
  const posVec = new THREE.Vector3();

  const posedHeads: Vec3[] = Array.from({ length: nBones }, () => [0, 0, 0]);
  const posedTails: Vec3[] = Array.from({ length: nBones }, () => [0, 0, 0]);

  for (const bid of order) {
    const b = rig.bones[bid];
    if (!b) continue;
    if (b.parent === null) {
      posVec.set(b.head[0], b.head[1], b.head[2]);
    } else {
      const pid = nameToId.get(b.parent) ?? 0;
      const pb = rig.bones[pid];
      if (pb) {
        posVec.set(b.head[0] - pb.head[0], b.head[1] - pb.head[1], b.head[2] - pb.head[2]);
      } else {
        posVec.set(b.head[0], b.head[1], b.head[2]);
      }
    }
    const rotDeg = poseRotations[b.name] ?? [0, 0, 0];
    euler.set(
      THREE.MathUtils.degToRad(rotDeg[0]),
      THREE.MathUtils.degToRad(rotDeg[1]),
      THREE.MathUtils.degToRad(rotDeg[2]),
      "XYZ",
    );
    quat.setFromEuler(euler);
    localMat.compose(posVec, quat, scaleOne);

    const wMat = worldPose[bid];
    const sMat = skinMats[bid];
    if (!wMat || !sMat) continue;

    if (b.parent === null) {
      wMat.copy(localMat);
    } else {
      const pid = nameToId.get(b.parent) ?? 0;
      const pwMat = worldPose[pid];
      if (pwMat) wMat.multiplyMatrices(pwMat, localMat);
      else wMat.copy(localMat);
    }

    invRest.makeTranslation(-b.head[0], -b.head[1], -b.head[2]);
    sMat.multiplyMatrices(wMat, invRest);

    const hPosed = new THREE.Vector3(b.head[0], b.head[1], b.head[2]).applyMatrix4(sMat);
    const tPosed = new THREE.Vector3(b.tail[0], b.tail[1], b.tail[2]).applyMatrix4(sMat);
    posedHeads[bid] = [hPosed.x, hPosed.y, hPosed.z];
    posedTails[bid] = [tPosed.x, tPosed.y, tPosed.z];
  }

  const deformed = new Float32Array(cached.vertexCount * 3);
  const elements = skinMats.map((m) => m.elements);

  for (let v = 0; v < cached.vertexCount; v += 1) {
    const rx = cached.restPositions[v * 3] ?? 0;
    const ry = cached.restPositions[v * 3 + 1] ?? 0;
    const rz = cached.restPositions[v * 3 + 2] ?? 0;
    let px = 0;
    let py = 0;
    let pz = 0;
    for (let k = 0; k < 4; k += 1) {
      const w = skin.weights[v * 4 + k] ?? 0;
      if (w <= 0) continue;
      const bIdx = skin.indices[v * 4 + k] ?? -1;
      const e = bIdx >= 0 ? elements[bIdx] : undefined;
      if (!e) continue;
      px += w * ((e[0] ?? 0) * rx + (e[4] ?? 0) * ry + (e[8] ?? 0) * rz + (e[12] ?? 0));
      py += w * ((e[1] ?? 0) * rx + (e[5] ?? 0) * ry + (e[9] ?? 0) * rz + (e[13] ?? 0));
      pz += w * ((e[2] ?? 0) * rx + (e[6] ?? 0) * ry + (e[10] ?? 0) * rz + (e[14] ?? 0));
    }
    deformed[v * 3] = px;
    deformed[v * 3 + 1] = py;
    deformed[v * 3 + 2] = pz;
  }

  return { deformedPositions: deformed, posedHeads, posedTails };
}

export function serializeRigCanonical(rig: EditorRig, weights: EditorSkinWeights): string {
  const payload = {
    template: rig.template,
    bones: rig.bones.map((b) => ({
      id: b.id,
      name: b.name,
      displayName: b.displayName,
      parent: b.parent,
      head: b.head.map((v) => Number(v.toFixed(6))),
      tail: b.tail.map((v) => Number(v.toFixed(6))),
      rollDeg: Number(b.rollDeg.toFixed(5)),
      confidence: Number(b.confidence.toFixed(5)),
    })),
    skin: {
      vertexCount: weights.vertexCount,
      indices: Array.from(weights.indices),
      weights: Array.from(weights.weights, (w) => Number(w.toFixed(5))),
    },
  };
  return JSON.stringify(payload);
}

export function computeTextHash(text: string): string {
  // Deterministic FNV-1a 64-bit hex digest in pure JS for synchronous client snapshot checks
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch ^ (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`;
}

export function diffRigVersions(from: RigVersionEntry, to: RigVersionEntry): RigVersionDiff {
  const movedBones: RigVersionDiff["movedBones"] = [];
  const rollChangedBones: RigVersionDiff["rollChangedBones"] = [];
  const reparentedBones: RigVersionDiff["reparentedBones"] = [];
  const renamedBones: RigVersionDiff["renamedBones"] = [];

  for (let i = 0; i < from.rig.bones.length; i += 1) {
    const ba = from.rig.bones[i];
    const bb = to.rig.bones[i];
    if (!ba || !bb) continue;
    const hDisp = Math.hypot(ba.head[0] - bb.head[0], ba.head[1] - bb.head[1], ba.head[2] - bb.head[2]);
    const tDisp = Math.hypot(ba.tail[0] - bb.tail[0], ba.tail[1] - bb.tail[1], ba.tail[2] - bb.tail[2]);
    const disp = Math.max(hDisp, tDisp);
    if (disp > 1e-5) movedBones.push({ boneName: bb.name, displacement: disp });

    const rDelta = wrapAngleDeg(bb.rollDeg - ba.rollDeg);
    if (Math.abs(rDelta) > 1e-4) rollChangedBones.push({ boneName: bb.name, deltaDeg: rDelta });
    if (ba.parent !== bb.parent) {
      reparentedBones.push({ boneName: bb.name, fromParent: ba.parent, toParent: bb.parent });
    }
    if (ba.displayName !== bb.displayName) {
      renamedBones.push({ boneName: bb.name, fromLabel: ba.displayName, toLabel: bb.displayName });
    }
  }

  let l1 = 0;
  if (from.weights.vertexCount === to.weights.vertexCount && from.weights.vertexCount > 0) {
    const nBones = from.rig.bones.length;
    const rowA = new Float64Array(nBones);
    const rowB = new Float64Array(nBones);
    for (let v = 0; v < from.weights.vertexCount; v += 1) {
      rowA.fill(0);
      rowB.fill(0);
      for (let k = 0; k < 4; k += 1) {
        const idxA = from.weights.indices[v * 4 + k] ?? -1;
        const idxB = to.weights.indices[v * 4 + k] ?? -1;
        if (idxA >= 0 && idxA < nBones) {
          rowA[idxA] = (rowA[idxA] ?? 0) + (from.weights.weights[v * 4 + k] ?? 0);
        }
        if (idxB >= 0 && idxB < nBones) {
          rowB[idxB] = (rowB[idxB] ?? 0) + (to.weights.weights[v * 4 + k] ?? 0);
        }
      }
      for (let j = 0; j < nBones; j += 1) {
        l1 += Math.abs((rowA[j] ?? 0) - (rowB[j] ?? 0));
      }
    }
    l1 /= from.weights.vertexCount;
  }

  return {
    fromVersion: from.versionId,
    toVersion: to.versionId,
    movedBones,
    rollChangedBones,
    reparentedBones,
    renamedBones,
    meanWeightL1: l1,
  };
}

export class RigHistoryManager {
  private readonly stack: RigEditorSnapshot[];
  private cursor: number;
  private readonly maxUndoSteps: number;

  constructor(initial: RigEditorSnapshot, maxUndoSteps = MAX_UNDO_STEPS) {
    this.maxUndoSteps = Math.max(50, maxUndoSteps);
    this.stack = [
      { rig: cloneEditorRig(initial.rig), weights: cloneEditorWeights(initial.weights) },
    ];
    this.cursor = 0;
  }

  get current(): RigEditorSnapshot {
    const item = this.stack[this.cursor];
    if (!item) {
      throw new Error("RigHistoryManager stack is empty");
    }
    return { rig: cloneEditorRig(item.rig), weights: cloneEditorWeights(item.weights) };
  }

  get canUndo(): boolean {
    return this.cursor > 0;
  }

  get canRedo(): boolean {
    return this.cursor < this.stack.length - 1;
  }

  get undoDepth(): number {
    return this.cursor;
  }

  get redoDepth(): number {
    return this.stack.length - 1 - this.cursor;
  }

  push(next: RigEditorSnapshot): void {
    this.stack.splice(this.cursor + 1);
    this.stack.push({ rig: cloneEditorRig(next.rig), weights: cloneEditorWeights(next.weights) });
    if (this.stack.length > this.maxUndoSteps + 1) {
      const overflow = this.stack.length - (this.maxUndoSteps + 1);
      this.stack.splice(0, overflow);
    }
    this.cursor = this.stack.length - 1;
  }

  undo(): RigEditorSnapshot | null {
    if (!this.canUndo) return null;
    this.cursor -= 1;
    return this.current;
  }

  redo(): RigEditorSnapshot | null {
    if (!this.canRedo) return null;
    this.cursor += 1;
    return this.current;
  }

  reset(snapshot: RigEditorSnapshot): void {
    this.stack.length = 0;
    this.stack.push({
      rig: cloneEditorRig(snapshot.rig),
      weights: cloneEditorWeights(snapshot.weights),
    });
    this.cursor = 0;
  }
}
