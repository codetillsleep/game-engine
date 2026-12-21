import * as THREE from "three";
import { cloneThreeObject } from "./viewport";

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

export const MIXAMO_MARKER_IDS: readonly RigMarkerId[] = [
  "chin",
  "wrist_L",
  "wrist_R",
  "elbow_L",
  "elbow_R",
  "knee_L",
  "knee_R",
  "groin",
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
  restPitchDeg?: number;
}

export type MixamoSkeletonLod = "standard_65" | "no_fingers_22";

export interface EditorRig {
  template: "H-Core" | "Mixamo-22" | "Mixamo-65";
  bones: RigBone[];
}

export interface RiggabilityCheckItem {
  id: string;
  label: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface RiggabilityReport {
  isRiggable: boolean;
  vertexCount: number;
  triangleCount: number;
  height: number;
  width: number;
  depth: number;
  symmetryScore: number;
  needsOrientationFix: boolean;
  summary: string;
  checks: RiggabilityCheckItem[];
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
  weldedVertexCount: number;
  restPositions: Float32Array; // [V * 3]
  restNormals: Float32Array; // [V * 3]
  triIndices: Int32Array; // [F * 3]
  vertToWeld: Int32Array; // [V] -> [0..W-1]
  weldPositions: Float32Array; // [W * 3]
  weldNormals: Float32Array; // [W * 3]
  weldTriIndices: Int32Array; // [Fw * 3]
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

export const MIXAMO_BONE_SPECS: readonly HCoreBoneSpec[] = HCORE_BONE_SPECS.filter(
  (b) => b.name !== "eye_L" && b.name !== "eye_R",
).map((b, idx) => ({ ...b, id: idx }));

const FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"] as const;

export const MIXAMO_FINGER_SPECS: readonly HCoreBoneSpec[] = (() => {
  const out: HCoreBoneSpec[] = [];
  let nextId = MIXAMO_BONE_SPECS.length;
  for (const [side, prefix, sign] of [
    ["L", "left_hand", 1],
    ["R", "right_hand", -1],
  ] as const) {
    const baseWrist: Vec3 = [sign * 0.68, 1.42, 0.0];
    for (let fIdx = 0; fIdx < FINGER_NAMES.length; fIdx += 1) {
      const fName = FINGER_NAMES[fIdx]!;
      const zOff = (2 - fIdx) * 0.012;
      for (const ph of [1, 2, 3] as const) {
        const boneName = `${prefix}_${fName}_${ph}`;
        const parentName = ph === 1 ? `hand_${side}` : `${prefix}_${fName}_${ph - 1}`;
        out.push({
          id: nextId,
          name: boneName,
          parent: parentName,
          side,
          region: "arm",
          defaultHead: [baseWrist[0] + sign * (0.04 + ph * 0.018), baseWrist[1], zOff],
          defaultTail: [baseWrist[0] + sign * (0.055 + ph * 0.018), baseWrist[1], zOff],
          defaultConfidence: 0.72,
        });
        nextId += 1;
      }
    }
  }
  return out;
})();

export const MIXAMO_65_BONE_SPECS: readonly HCoreBoneSpec[] = [
  ...MIXAMO_BONE_SPECS,
  ...MIXAMO_FINGER_SPECS,
];

const MIXAMO_DISPLAY_NAMES: Record<string, string> = {
  hips: "Hips",
  spine: "Spine",
  chest: "Spine1",
  upper_chest: "Spine2",
  neck: "Neck",
  head: "Head",
  shoulder_L: "LeftShoulder",
  shoulder_R: "RightShoulder",
  upper_arm_L: "LeftArm",
  upper_arm_R: "RightArm",
  lower_arm_L: "LeftForeArm",
  lower_arm_R: "RightForeArm",
  hand_L: "LeftHand",
  hand_R: "RightHand",
  upper_leg_L: "LeftUpLeg",
  upper_leg_R: "RightUpLeg",
  lower_leg_L: "LeftLeg",
  lower_leg_R: "RightLeg",
  foot_L: "LeftFoot",
  foot_R: "RightFoot",
  toe_L: "LeftToeBase",
  toe_R: "RightToeBase",
};

function capitalizeFinger(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

for (const [prefix, sideLabel] of [
  ["left_hand", "LeftHand"],
  ["right_hand", "RightHand"],
] as const) {
  for (const fName of FINGER_NAMES) {
    for (const ph of [1, 2, 3] as const) {
      MIXAMO_DISPLAY_NAMES[`${prefix}_${fName}_${ph}`] = `${sideLabel}${capitalizeFinger(fName)}${ph}`;
    }
  }
}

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
  if (name.startsWith("left_hand_")) return `right_hand_${name.slice(10)}`;
  if (name.startsWith("right_hand_")) return `left_hand_${name.slice(11)}`;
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
    minY + 0.70 * h,
    (x) => Math.abs(x - cx) <= 0.145 * h,
  );
  let torsoHalfW = midTorso.count > 0 ? midTorso.maxAbsDx : 0.105 * h;
  torsoHalfW = Math.min(Math.max(torsoHalfW, 0.07 * h), 0.135 * h);

  const upperChestBand = sampleBand(
    minY + 0.71 * h,
    minY + 0.77 * h,
    (x) => Math.abs(x - cx) <= 0.122 * h,
  );
  const chestHalfW = Math.min(
    Math.max(torsoHalfW, upperChestBand.count >= 4 ? upperChestBand.maxAbsDx * 0.96 : torsoHalfW),
    0.122 * h,
  );

  const headBand = sampleBand(
    minY + 0.86 * h,
    minY + 0.95 * h,
    (x) => Math.abs(x - cx) <= Math.max(0.11 * h, torsoHalfW * 0.75),
  );
  const headCx = headBand.count > 0 ? headBand.mx : cx;
  const headCz = headBand.count > 0 ? headBand.mz : cz;

  // True physical crotch (perineum) detection for bilateral legs; avoids waist/navel hip placement
  const perineumY = (() => {
    const bandStep = 0.008 * h;
    let lowerMidCount = 0;
    let prevMidCount = 0;
    for (let by = minY + 0.26 * h; by <= minY + 0.62 * h; by += bandStep) {
      let bCount = 0;
      for (let i = 0; i < count; i += 1) {
        const vx = pts[i * 3] ?? 0;
        const vy = pts[i * 3 + 1] ?? 0;
        if (Math.abs(vx - cx) <= 0.024 * h && vy >= by && vy < by + bandStep) {
          bCount += 1;
        }
      }
      if (by < minY + 0.36 * h) {
        lowerMidCount += bCount;
      } else if (lowerMidCount < 8 && bCount >= 3 && prevMidCount >= 3) {
        return by - bandStep;
      }
      prevMidCount = bCount;
    }
    return null;
  })();

  const groinBand =
    perineumY !== null
      ? sampleBand(perineumY, perineumY + 0.045 * h, (x) => Math.abs(x - cx) <= torsoHalfW * 0.65)
      : sampleBand(minY + 0.48 * h, minY + 0.55 * h, (x) => Math.abs(x - cx) <= torsoHalfW * 0.75);

  const chinPt: Vec3 = [headCx, minY + 0.875 * h, headCz];
  const groinPt: Vec3 = [
    cx,
    perineumY !== null ? perineumY + 0.014 * h : minY + 0.495 * h,
    groinBand.count > 0 ? groinBand.mz : cz,
  ];

  // Shoulders anchored inside glenohumeral socket on both T-pose and A-pose
  const traceArmMarkers = (
    sign: 1 | -1,
  ): { shoulder: Vec3; elbow: Vec3; wrist: Vec3; valid: boolean } => {
    const shR = Math.min(Math.max(chestHalfW * 1.02, 0.098 * h), 0.122 * h);
    const armRoot = sampleBand(
      minY + 0.72 * h,
      minY + 0.89 * h,
      (x) => {
        const dx = (x - cx) * sign;
        return dx >= shR && dx <= shR + 0.08 * h;
      },
    );
    const shPt: Vec3 = [
      cx + sign * shR,
      armRoot.count >= 4 ? Math.min(Math.max(armRoot.my, minY + 0.785 * h), minY + 0.845 * h) : minY + 0.805 * h,
      armRoot.count >= 4 ? armRoot.mz : cz,
    ];

    const rInnerThreshold = torsoHalfW * 0.96;
    const rOuterThreshold = torsoHalfW * 1.08;
    const lowerArmWallX = Math.max(rOuterThreshold, shR * 1.12);
    const armIndices: number[] = [];
    let rMin = Infinity;
    let rMax = -Infinity;
    for (let i = 0; i < count; i += 1) {
      const x = pts[i * 3] ?? 0;
      const y = pts[i * 3 + 1] ?? 0;
      const dx = (x - cx) * sign;
      const inArmBand =
        y >= minY + 0.70 * h && y <= minY + 0.92 * h
          ? dx > rOuterThreshold || (dx > rInnerThreshold && y <= minY + 0.88 * h)
          : y >= minY + 0.30 * h && y < minY + 0.70 * h && dx > lowerArmWallX;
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

    // Locate wrist crease centroid reliably along outer arm span (with lowerArmWallX keeping hips/thighs out)
    const wrLo = rMin + 0.69 * rSpan;
    const wrHi = rMin + 0.78 * rSpan;
    const outerCut = rMin + 0.86 * rSpan;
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
      if (dx >= outerCut) {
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
              shPt[0] + 0.74 * (outerX / outerN - shPt[0]),
              shPt[1] + 0.74 * (outerY / outerN - shPt[1]),
              shPt[2] + 0.74 * (outerZ / outerN - shPt[2]),
            ]
          : [cx + sign * (rMin + 0.74 * rSpan), shPt[1], shPt[2]];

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

    if (Math.abs(wristPt[0] - elbowPt[0]) > 0.04 * h && elbowPt[1] < shPt[1] - 0.02 * h) {
      const tSh = (shPt[0] - elbowPt[0]) / (wristPt[0] - elbowPt[0]);
      const extrapY = elbowPt[1] + tSh * (wristPt[1] - elbowPt[1]);
      shPt[1] = Math.min(Math.max(0.5 * shPt[1] + 0.5 * extrapY, minY + 0.775 * h), minY + 0.840 * h);
    }

    // For sloped A-pose arms, recess shoulder pivot slightly inward & lower into true humeral socket
    const armDropSlope =
      (shPt[1] - wristPt[1]) / Math.max(Math.abs(wristPt[0] - shPt[0]), 0.05 * h);
    if (armDropSlope > 0.25) {
      shPt[0] = cx + sign * Math.max(torsoHalfW * 0.86, shR - 0.012 * h);
      shPt[1] = Math.max(minY + 0.775 * h, shPt[1] - 0.008 * h);
    }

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

  // Legs: strictly follow outward thigh -> knee -> ankle stance and detect lifted heels (tiptoe/high-heel sculpts)
  const sampleLegSide = (sign: 1 | -1): { thighX: number; knee: Vec3; ankle: Vec3 } => {
    const legFilter = (x: number) => (sign === 1 ? x > cx + 0.008 * h : x < cx - 0.008 * h);
    const thigh = sampleBand(minY + 0.40 * h, minY + 0.50 * h, legFilter);
    const knee = sampleBand(minY + 0.24 * h, minY + 0.32 * h, legFilter);

    let heelMinZ = Infinity;
    let heelBackY = minY;
    let heelSoleY = Infinity;
    for (let i = 0; i < count; i += 1) {
      const vx = pts[i * 3] ?? 0;
      const vy = pts[i * 3 + 1] ?? 0;
      const vz = pts[i * 3 + 2] ?? 0;
      if (legFilter(vx) && vy <= minY + 0.14 * h && vz < heelMinZ) {
        heelMinZ = vz;
        heelBackY = vy;
      }
    }
    if (Number.isFinite(heelMinZ)) {
      for (let i = 0; i < count; i += 1) {
        const vx = pts[i * 3] ?? 0;
        const vy = pts[i * 3 + 1] ?? 0;
        const vz = pts[i * 3 + 2] ?? 0;
        if (legFilter(vx) && vy <= minY + 0.14 * h && vz <= heelMinZ + 0.03 * h && vy < heelSoleY) {
          heelSoleY = vy;
        }
      }
    }
    const elevatedHeel = Number.isFinite(heelSoleY) && heelSoleY > minY + 0.022 * h;
    let ankleY = minY + 0.06 * h;
    let detectedNeckZ: number | null = null;
    if (elevatedHeel) {
      // Scan upward from calcaneus ridge to find the narrowest front-to-back malleolus ankle neck
      const scanStart = Math.max(heelBackY, heelSoleY) + 0.008 * h;
      const scanEnd = minY + 0.19 * h;
      const bandStep = 0.006 * h;
      let bestDepthZ = Infinity;
      let bestNeckY: number | null = null;
      let bestNeckCenterZ: number | null = null;
      for (let by = scanStart; by <= scanEnd; by += bandStep) {
        let bCount = 0;
        let bandMinZ = Infinity;
        let bandMaxZ = -Infinity;
        for (let i = 0; i < count; i += 1) {
          const vx = pts[i * 3] ?? 0;
          const vy = pts[i * 3 + 1] ?? 0;
          const vz = pts[i * 3 + 2] ?? 0;
          if (legFilter(vx) && vy >= by && vy < by + bandStep) {
            bCount += 1;
            if (vz < bandMinZ) bandMinZ = vz;
            if (vz > bandMaxZ) bandMaxZ = vz;
          }
        }
        if (bCount >= 4 && bandMinZ >= heelMinZ + 0.012 * h) {
          const depthZ = bandMaxZ - bandMinZ;
          if (depthZ < bestDepthZ) {
            bestDepthZ = depthZ;
            bestNeckY = by + 0.5 * bandStep;
            bestNeckCenterZ = 0.5 * (bandMinZ + bandMaxZ);
          } else if (bestNeckY !== null && depthZ > bestDepthZ * 1.18 && by > bestNeckY + 0.018 * h) {
            break;
          }
        }
      }
      const floorClamp = Math.max(heelBackY + 0.008 * h, minY + 0.075 * h);
      const rawNeckY = bestNeckY ?? heelSoleY + 0.042 * h;
      ankleY = Math.min(minY + 0.165 * h, Math.max(floorClamp, rawNeckY));
      detectedNeckZ = bestNeckCenterZ;
    }

    const ankle = elevatedHeel
      ? sampleBand(ankleY - 0.012 * h, ankleY + 0.025 * h, legFilter)
      : sampleBand(ankleY - 0.015 * h, ankleY + 0.045 * h, legFilter);
    const foot = sampleBand(minY, ankleY + 0.01 * h, legFilter);

    const thighX = thigh.count > 0 ? thigh.mx : cx + sign * 0.062 * h;
    const kneeX = knee.count > 0 ? knee.mx : thighX;
    const kneeZ = knee.count > 0 ? knee.mz : (thigh.count > 0 ? thigh.mz : cz);
    const ankleSrc = ankle.count >= 2 ? ankle : foot;
    const ankleX = ankleSrc.count > 0 ? ankleSrc.mx : kneeX;
    const ankleZ = detectedNeckZ ?? (ankleSrc.count > 0 ? ankleSrc.mz : kneeZ);

    return {
      thighX,
      knee: [kneeX, minY + 0.275 * h, kneeZ],
      ankle: [ankleX, ankleY, ankleZ],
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

interface MeasuredFootGeometry {
  heelZ: number;
  heelSoleY: number;
  ballZ: number;
  ballY: number;
  ballSoleY: number;
  toeTipZ: number;
  toeTipY: number;
  rawToePitchDeg: number;
  footSolePitchDeg: number;
  toeCounterPitchDeg: number;
}

function measureFootGeometryFromCloud(
  cloud: VertexCloudStats | null,
  cx: number,
  minY: number,
  h: number,
  ankle: Vec3,
  sign: 1 | -1,
): MeasuredFootGeometry {
  const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
  if (!cloud || cloud.count === 0) {
    const fz = ankle[2] + 0.06 * h;
    return {
      heelZ: ankle[2] - 0.02 * h,
      heelSoleY: minY,
      ballZ: ankle[2] + 0.72 * 0.06 * h,
      ballY: minY + 0.016 * h,
      ballSoleY: minY,
      toeTipZ: fz,
      toeTipY: minY + 0.014 * h,
      rawToePitchDeg: 0,
      footSolePitchDeg: 0,
      toeCounterPitchDeg: 0,
    };
  }

  const footPts: Array<{ y: number; z: number }> = [];
  let heelZ = Infinity;
  let toeTipZ = -Infinity;
  for (let i = 0; i < cloud.count; i += 1) {
    const vx = cloud.pts[i * 3] ?? 0;
    const vy = cloud.pts[i * 3 + 1] ?? 0;
    const vz = cloud.pts[i * 3 + 2] ?? 0;
    const sameSide = sign === 1 ? vx > cx - 0.01 * h : vx < cx + 0.01 * h;
    if (!sameSide || vy > ankle[1] + 0.015 * h || Math.abs(vx - ankle[0]) > 0.11 * h) continue;
    footPts.push({ y: vy, z: vz });
    if (vz < heelZ) heelZ = vz;
    if (vz > toeTipZ) toeTipZ = vz;
  }

  if (footPts.length < 6 || toeTipZ - heelZ < 0.025 * h) {
    const reach = clamp(toeTipZ > ankle[2] ? toeTipZ - ankle[2] : 0.06 * h, 0.025 * h, 0.115 * h);
    return {
      heelZ: Number.isFinite(heelZ) ? heelZ : ankle[2] - 0.02 * h,
      heelSoleY: minY,
      ballZ: ankle[2] + 0.72 * reach,
      ballY: minY + 0.016 * h,
      ballSoleY: minY,
      toeTipZ: ankle[2] + 0.96 * reach,
      toeTipY: minY + 0.014 * h,
      rawToePitchDeg: 0,
      footSolePitchDeg: 0,
      toeCounterPitchDeg: 0,
    };
  }

  let footMinY = Infinity;
  for (const p of footPts) {
    if (p.y < footMinY) footMinY = p.y;
  }
  let toeContactZ = -Infinity;
  for (const p of footPts) {
    if (p.y <= footMinY + 0.015 * h && p.z > toeContactZ) {
      toeContactZ = p.z;
    }
  }
  if (!Number.isFinite(toeContactZ) || toeContactZ <= heelZ + 0.02 * h) {
    toeContactZ = toeTipZ;
  }

  const soleSpanZ = Math.max(toeContactZ - heelZ, 0.03 * h);
  // 6-bin lower-envelope sampling separates arch pitch (s=0..3) from plantar toe pad (s=4..5)
  const nSoleBins = 6;
  const binBestY = new Array<number>(nSoleBins).fill(Infinity);
  const binBestZ = new Array<number>(nSoleBins).fill(0);
  for (const p of footPts) {
    if (p.z > toeContactZ + 1e-4) continue;
    const bi = Math.min(nSoleBins - 1, Math.max(0, Math.floor(((p.z - heelZ) / soleSpanZ) * nSoleBins)));
    if (p.y < (binBestY[bi] ?? Infinity)) {
      binBestY[bi] = p.y;
      binBestZ[bi] = p.z;
    }
  }

  const pickBin = (indices: number[]) => {
    for (const bi of indices) {
      if (Number.isFinite(binBestY[bi])) {
        return { y: binBestY[bi]!, z: binBestZ[bi]! };
      }
    }
    return null;
  };

  const heelRef = pickBin([0, 1]) ?? { y: footMinY, z: heelZ };
  const midRef = pickBin([3, 2]);
  const ballRef = pickBin([4, 3]) ?? { y: footMinY, z: heelZ + 0.72 * soleSpanZ };
  const toeRef = pickBin([5, 4]) ?? { y: footMinY, z: toeContactZ };

  const toeBaseFromSpan = heelZ + 0.72 * soleSpanZ;
  const toeBaseFromAnkle =
    toeContactZ > ankle[2]
      ? ankle[2] + 0.55 * Math.max(toeContactZ - ankle[2], 0.02 * h)
      : toeBaseFromSpan;
  const ballZ = clamp(
    Math.max(toeBaseFromSpan, toeBaseFromAnkle),
    heelZ + 0.60 * soleSpanZ,
    toeContactZ - Math.max(0.010 * h, 0.12 * soleSpanZ),
  );
  const ballSoleY = ballRef.y;
  const toeTipSoleY = toeRef.y;

  const archTarget =
    midRef && midRef.z > heelRef.z + 0.02 * h
      ? midRef
      : ballRef.z > heelRef.z + 0.02 * h
        ? ballRef
        : toeRef;
  const rawSolePitchDeg = THREE.MathUtils.radToDeg(
    Math.atan2(heelRef.y - archTarget.y, Math.max(archTarget.z - heelRef.z, 0.03 * h)),
  );
  const footSolePitchDeg = rawSolePitchDeg >= 6 ? clamp(rawSolePitchDeg, 0, 65) : 0;
  const rawToePitchDeg = THREE.MathUtils.radToDeg(
    Math.atan2(ballRef.y - toeRef.y, Math.max(toeRef.z - ballRef.z, 0.010 * h)),
  );
  // Keep toes flat against floor pitch whenever the midfoot arches noticeably steeper than the toe pad
  const toeCounterPitchDeg =
    footSolePitchDeg >= 10 && footSolePitchDeg - Math.max(0, rawToePitchDeg) >= 8
      ? clamp(footSolePitchDeg - Math.max(0, rawToePitchDeg), 0, 55)
      : 0;

  return {
    heelZ,
    heelSoleY: heelRef.y,
    ballZ,
    ballY: Math.max(minY + 0.016 * h, ballSoleY + 0.014 * h),
    ballSoleY,
    toeTipZ: Math.max(ballZ + 0.012 * h, Math.max(toeContactZ, toeTipZ - 0.004 * h)),
    toeTipY: Math.max(minY + 0.012 * h, toeTipSoleY + 0.012 * h),
    rawToePitchDeg,
    footSolePitchDeg,
    toeCounterPitchDeg,
  };
}

function buildRigSegmentsFromMarkers(
  markers: RigMarkerSet,
  rootObject: THREE.Object3D,
  options?: { levelTiptoeFeet?: boolean },
): Record<string, { head: Vec3; tail: Vec3; restPitchDeg?: number }> {
  const levelTiptoeFeet = options?.levelTiptoeFeet ?? true;
  const cloud = sampleWorldVertices(rootObject);
  const minY = cloud ? cloud.minY : 0;
  const maxY = cloud ? cloud.maxY : 1.76;
  const h = Math.max(maxY - minY, 0.2);

  const cx = 0.5 * (markers.groin[0] + markers.chin[0]);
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

  const measureFootGeometry = (ankle: Vec3, sign: 1 | -1) =>
    measureFootGeometryFromCloud(cloud, cx, minY, h, ankle, sign);

  const groin = markers.groin;
  const chin = markers.chin;
  const shMidY = 0.5 * (markers.shoulder_L[1] + markers.shoulder_R[1]);
  const neckNarrowY = (() => {
    if (!cloud || cloud.count < 24) return null;
    const stepY = 0.008 * h;
    let bestW = Infinity;
    let bestY: number | null = null;
    for (let by = shMidY + 0.005 * h; by <= chin[1] - 0.01 * h; by += stepY) {
      let bMinX = Infinity;
      let bMaxX = -Infinity;
      let bCnt = 0;
      for (let i = 0; i < cloud.count; i += 1) {
        const vx = cloud.pts[i * 3] ?? 0;
        const vy = cloud.pts[i * 3 + 1] ?? 0;
        if (Math.abs(vx - chin[0]) <= 0.09 * h && vy >= by && vy < by + stepY) {
          bCnt += 1;
          if (vx < bMinX) bMinX = vx;
          if (vx > bMaxX) bMaxX = vx;
        }
      }
      if (bCnt >= 4) {
        const width = bMaxX - bMinX;
        if (width < bestW) {
          bestW = width;
          bestY = by + 0.5 * stepY;
        }
      }
    }
    return bestY;
  })();
  const neckBaseY =
    neckNarrowY !== null
      ? clamp(neckNarrowY - 0.012 * h, shMidY + 0.018 * h, chin[1] - 0.036 * h)
      : clamp(shMidY + 0.012 * h, groin[1] + 0.18 * h, chin[1] - 0.048 * h);
  const pelvisHeadY = groin[1] + 0.068 * h;
  const lerpSpine = (t: number): Vec3 => [
    groin[0] + t * (chin[0] - groin[0]),
    pelvisHeadY + t * (neckBaseY - pelvisHeadY),
    groin[2] + t * (chin[2] - groin[2]),
  ];

  const pelvisPt: Vec3 = [groin[0], pelvisHeadY, groin[2]];
  const spineTailPt = lerpSpine(0.28);
  const chestTailPt = lerpSpine(0.55);
  const upperChestTailPt = lerpSpine(0.80);
  const neckHeadPt: Vec3 = [chin[0], neckBaseY, chin[2]];
  const neckTailPt: Vec3 = [chin[0], Math.min(maxY - 0.06 * h, chin[1] + 0.010 * h), chin[2]];
  const headTipY = Math.max(maxY - 0.015 * h, neckTailPt[1] + 0.06 * h);
  const headTipPt: Vec3 = [chin[0], headTipY, chin[2]];

  const eyeY = chin[1] + 0.45 * (headTipY - chin[1]);
  const eyeDepth = Math.max(headBandMaxZ - chin[2], 0.04 * h);
  const eyeHeadZ = chin[2] + 0.42 * eyeDepth;
  const eyeTailZ = chin[2] + 0.76 * eyeDepth;
  const eyeOffsetX = Math.min(0.022 * h, eyeDepth * 0.35);

  const extendHandTip = (elbow: Vec3, wrist: Vec3, sign: 1 | -1): Vec3 => {
    const dx = wrist[0] - elbow[0];
    const dy = wrist[1] - elbow[1];
    const dz = wrist[2] - elbow[2];
    const len = Math.max(Math.hypot(dx, dy, dz), 0.05 * h);
    const ux = dx / len;
    const uy = dy / len;
    const uz = dz / len;

    let maxReach = 0.065 * h;
    if (cloud) {
      let foundReach = 0;
      const perpLim = 0.075 * h;
      for (let i = 0; i < cloud.count; i += 1) {
        const vx = cloud.pts[i * 3] ?? 0;
        const vy = cloud.pts[i * 3 + 1] ?? 0;
        const vz = cloud.pts[i * 3 + 2] ?? 0;
        if ((vx - cx) * sign <= 0) continue;
        const rx = vx - wrist[0];
        const ry = vy - wrist[1];
        const rz = vz - wrist[2];
        const proj = rx * ux + ry * uy + rz * uz;
        if (proj <= 0 || proj > 0.16 * h) continue;
        const px = rx - proj * ux;
        const py = ry - proj * uy;
        const pz = rz - proj * uz;
        if (px * px + py * py + pz * pz <= perpLim * perpLim && proj > foundReach) {
          foundReach = proj;
        }
      }
      if (foundReach > 0.02 * h) {
        maxReach = foundReach;
      }
    }

    const handLen = clamp(maxReach * 0.52, 0.024 * h, 0.056 * h);
    return [
      wrist[0] + ux * handLen,
      Math.max(minY + 0.12 * h, wrist[1] + uy * handLen),
      wrist[2] + uz * handLen,
    ];
  };

  const hipOffsetL = clamp(Math.abs(markers.knee_L[0] - groin[0]) * 0.62, 0.045 * h, 0.092 * h);
  const hipOffsetR = clamp(Math.abs(markers.knee_R[0] - groin[0]) * 0.62, 0.045 * h, 0.092 * h);
  const hipY = Math.max(markers.knee_L[1] + 0.08 * h, groin[1] + 0.056 * h);

  const footGeoL = measureFootGeometry(markers.ankle_L, 1);
  const footGeoR = measureFootGeometry(markers.ankle_R, -1);

  return {
    hips: { head: pelvisPt, tail: spineTailPt },
    spine: { head: spineTailPt, tail: chestTailPt },
    chest: { head: chestTailPt, tail: upperChestTailPt },
    upper_chest: { head: upperChestTailPt, tail: neckHeadPt },
    neck: { head: neckHeadPt, tail: neckTailPt },
    head: { head: neckTailPt, tail: headTipPt },
    eye_L: { head: [chin[0] + eyeOffsetX, eyeY, eyeHeadZ], tail: [chin[0] + eyeOffsetX, eyeY, eyeTailZ] },
    eye_R: { head: [chin[0] - eyeOffsetX, eyeY, eyeHeadZ], tail: [chin[0] - eyeOffsetX, eyeY, eyeTailZ] },
    shoulder_L: {
      head: [
        upperChestTailPt[0] + 0.24 * (markers.shoulder_L[0] - upperChestTailPt[0]),
        Math.min(
          neckHeadPt[1] - 0.008 * h,
          Math.max(upperChestTailPt[1], 0.52 * upperChestTailPt[1] + 0.48 * markers.shoulder_L[1]),
        ),
        0.5 * (upperChestTailPt[2] + markers.shoulder_L[2]),
      ],
      tail: markers.shoulder_L,
    },
    shoulder_R: {
      head: [
        upperChestTailPt[0] + 0.24 * (markers.shoulder_R[0] - upperChestTailPt[0]),
        Math.min(
          neckHeadPt[1] - 0.008 * h,
          Math.max(upperChestTailPt[1], 0.52 * upperChestTailPt[1] + 0.48 * markers.shoulder_R[1]),
        ),
        0.5 * (upperChestTailPt[2] + markers.shoulder_R[2]),
      ],
      tail: markers.shoulder_R,
    },
    upper_arm_L: { head: markers.shoulder_L, tail: markers.elbow_L },
    upper_arm_R: { head: markers.shoulder_R, tail: markers.elbow_R },
    lower_arm_L: { head: markers.elbow_L, tail: markers.wrist_L },
    lower_arm_R: { head: markers.elbow_R, tail: markers.wrist_R },
    hand_L: { head: markers.wrist_L, tail: extendHandTip(markers.elbow_L, markers.wrist_L, 1) },
    hand_R: { head: markers.wrist_R, tail: extendHandTip(markers.elbow_R, markers.wrist_R, -1) },
    upper_leg_L: { head: [groin[0] + hipOffsetL, hipY, groin[2]], tail: markers.knee_L },
    upper_leg_R: { head: [groin[0] - hipOffsetR, hipY, groin[2]], tail: markers.knee_R },
    lower_leg_L: { head: markers.knee_L, tail: markers.ankle_L },
    lower_leg_R: { head: markers.knee_R, tail: markers.ankle_R },
    foot_L: {
      head: markers.ankle_L,
      tail: [markers.ankle_L[0], footGeoL.ballY, footGeoL.ballZ],
      restPitchDeg: levelTiptoeFeet ? footGeoL.footSolePitchDeg : 0,
    },
    foot_R: {
      head: markers.ankle_R,
      tail: [markers.ankle_R[0], footGeoR.ballY, footGeoR.ballZ],
      restPitchDeg: levelTiptoeFeet ? footGeoR.footSolePitchDeg : 0,
    },
    toe_L: {
      head: [markers.ankle_L[0], footGeoL.ballY, footGeoL.ballZ],
      tail: [markers.ankle_L[0], footGeoL.toeTipY, footGeoL.toeTipZ],
      restPitchDeg: levelTiptoeFeet ? footGeoL.toeCounterPitchDeg : 0,
    },
    toe_R: {
      head: [markers.ankle_R[0], footGeoR.ballY, footGeoR.ballZ],
      tail: [markers.ankle_R[0], footGeoR.toeTipY, footGeoR.toeTipZ],
      restPitchDeg: levelTiptoeFeet ? footGeoR.toeCounterPitchDeg : 0,
    },
  };
}

export function fitRigFromMarkers(
  markers: RigMarkerSet,
  rootObject: THREE.Object3D,
  options?: { levelTiptoeFeet?: boolean },
): EditorRig {
  const segments = buildRigSegmentsFromMarkers(markers, rootObject, {
    levelTiptoeFeet: options?.levelTiptoeFeet,
  });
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
        ...(seg?.restPitchDeg !== undefined ? { restPitchDeg: seg.restPitchDeg } : {}),
      };
    }),
  };
}

export function checkCharacterRiggability(rootObject: THREE.Object3D): RiggabilityReport {
  rootObject.updateMatrixWorld(true);
  let triCount = 0;
  rootObject.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const pos = child.geometry.getAttribute("position");
      if (!pos) return;
      const idx = child.geometry.getIndex();
      triCount += idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
    }
  });

  const cloud = sampleWorldVertices(rootObject);
  if (!cloud || cloud.count < 50 || triCount < 20) {
    return {
      isRiggable: false,
      vertexCount: cloud?.count ?? 0,
      triangleCount: triCount,
      height: 0,
      width: 0,
      depth: 0,
      symmetryScore: 0,
      needsOrientationFix: false,
      summary: "Mesh has too few vertices/triangles to auto-rig.",
      checks: [
        {
          id: "geometry",
          label: "Geometry Density",
          status: "fail",
          detail: `Found ${cloud?.count ?? 0} vertices and ${triCount} triangles (need >= 50 verts, >= 20 tris).`,
        },
      ],
    };
  }

  const width = Math.max(cloud.maxX - cloud.minX, 0);
  const height = Math.max(cloud.maxY - cloud.minY, 0);
  const depth = Math.max(cloud.maxZ - cloud.minZ, 0);
  const maxSpan = Math.max(width, height, depth);
  if (maxSpan < 1e-4) {
    return {
      isRiggable: false,
      vertexCount: cloud.count,
      triangleCount: triCount,
      height,
      width,
      depth,
      symmetryScore: 0,
      needsOrientationFix: false,
      summary: "Degenerate zero-size bounding box cannot be auto-rigged.",
      checks: [
        {
          id: "bounds",
          label: "Bounding Volume",
          status: "fail",
          detail: "Mesh bounds are collapsed to a single point.",
        },
      ],
    };
  }

  // Quick sampled bilateral X-symmetry score relative to bbox center X
  const cx = 0.5 * (cloud.minX + cloud.maxX);
  const step = Math.max(1, Math.floor(cloud.count / 600));
  const cell = Math.max(maxSpan * 0.04, 1e-3);
  const occupied = new Set<string>();
  for (let i = 0; i < cloud.count; i += step) {
    const gx = Math.round(((cloud.pts[i * 3] ?? 0) - cx) / cell);
    const gy = Math.round((cloud.pts[i * 3 + 1] ?? 0) / cell);
    const gz = Math.round((cloud.pts[i * 3 + 2] ?? 0) / cell);
    occupied.add(`${gx}:${gy}:${gz}`);
  }
  let matched = 0;
  let sampled = 0;
  for (let i = 0; i < cloud.count; i += step) {
    const x = cloud.pts[i * 3] ?? 0;
    const gx = Math.round((-(x - cx)) / cell);
    const gy = Math.round((cloud.pts[i * 3 + 1] ?? 0) / cell);
    const gz = Math.round((cloud.pts[i * 3 + 2] ?? 0) / cell);
    sampled += 1;
    let found = false;
    for (let dx = -1; dx <= 1 && !found; dx += 1) {
      for (let dy = -1; dy <= 1 && !found; dy += 1) {
        if (occupied.has(`${gx + dx}:${gy + dy}:${gz}`)) found = true;
      }
    }
    if (found) matched += 1;
  }
  const symmetryScore = sampled > 0 ? Math.round((matched / sampled) * 100) : 0;
  const needsOrientationFix = height < Math.max(depth, width) * 0.85;

  const checks: RiggabilityCheckItem[] = [
    {
      id: "geometry",
      label: "Mesh Topology",
      status: cloud.count > 250_000 ? "warn" : "pass",
      detail: `${cloud.count.toLocaleString()} verts • ${triCount.toLocaleString()} tris`,
    },
    {
      id: "orientation",
      label: "Up-Axis Alignment",
      status: needsOrientationFix ? "warn" : "pass",
      detail: needsOrientationFix
        ? "Character appears tilted or lying flat — use Rotate +90 X in Orient step."
        : `Standing upright (${height.toFixed(2)}m H x ${width.toFixed(2)}m W)`,
    },
    {
      id: "symmetry",
      label: "Bilateral Symmetry",
      status: symmetryScore >= 55 ? "pass" : "warn",
      detail: `${symmetryScore}% left/right match`,
    },
  ];

  return {
    isRiggable: true,
    vertexCount: cloud.count,
    triangleCount: triCount,
    height,
    width,
    depth,
    symmetryScore,
    needsOrientationFix,
    summary: needsOrientationFix
      ? "Riggable humanoid mesh (needs +90 deg orientation check)."
      : "Riggable humanoid mesh ready for Mixamo marker placement.",
    checks,
  };
}

export function fitMixamoRigFromMarkers(
  markers: RigMarkerSet,
  rootObject: THREE.Object3D,
  options?: { skeletonLod?: MixamoSkeletonLod; levelTiptoeFeet?: boolean },
): EditorRig {
  const skeletonLod = options?.skeletonLod ?? "no_fingers_22";
  const refined = cloneMarkers(markers);

  const segments = buildRigSegmentsFromMarkers(refined, rootObject, {
    levelTiptoeFeet: options?.levelTiptoeFeet,
  });

  if (skeletonLod === "standard_65") {
    const hEst = Math.max(
      Math.abs(markers.chin[1] - markers.groin[1]) * 2.5,
      0.5,
    );
    const cloud = sampleWorldVertices(rootObject);
    const cx = cloud ? 0.5 * (cloud.minX + cloud.maxX) : markers.groin[0];
    const clampHand = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

    for (const [side, prefix] of [
      ["L", "left_hand"],
      ["R", "right_hand"],
    ] as const) {
      const sSign = side === "L" ? 1 : -1;
      const elbow = refined[`elbow_${side}`];
      const wrist = refined[`wrist_${side}`];
      const handSeg = segments[`hand_${side}`];
      const armDx = wrist[0] - elbow[0];
      const armDy = wrist[1] - elbow[1];
      const armDz = wrist[2] - elbow[2];
      const armLen = Math.hypot(armDx, armDy, armDz);
      const handDx = (handSeg ? handSeg.tail[0] : wrist[0]) - wrist[0];
      const handDy = (handSeg ? handSeg.tail[1] : wrist[1]) - wrist[1];
      const handDz = (handSeg ? handSeg.tail[2] : wrist[2]) - wrist[2];
      const hLen = Math.max(Math.hypot(handDx, handDy, handDz), 0.03 * hEst);
      const armFwd =
        armLen > 1e-4
          ? new THREE.Vector3(armDx / armLen, armDy / armLen, armDz / armLen)
          : new THREE.Vector3(handDx / hLen, handDy / hLen, handDz / hLen);

      // Gather actual hand vertices near wrist along forearm ray
      type HandVert = { rx: number; ry: number; rz: number; proj: number; lat: number; back: number };
      const handVerts: HandVert[] = [];
      let handMaxProj = 0;

      if (cloud && cloud.count > 0) {
        const perpLimitSq = Math.pow(0.068 * hEst, 2);
        const maxHandProjSearch = 0.145 * hEst;
        for (let i = 0; i < cloud.count; i += 1) {
          const vx = cloud.pts[i * 3] ?? 0;
          if ((vx - cx) * sSign <= 0) continue;
          const rx = vx - wrist[0];
          const ry = (cloud.pts[i * 3 + 1] ?? 0) - wrist[1];
          const rz = (cloud.pts[i * 3 + 2] ?? 0) - wrist[2];
          const proj0 = rx * armFwd.x + ry * armFwd.y + rz * armFwd.z;
          if (proj0 <= 0.004 * hEst || proj0 > maxHandProjSearch) continue;
          const perpSq = rx * rx + ry * ry + rz * rz - proj0 * proj0;
          if (perpSq > perpLimitSq) continue;
          handVerts.push({ rx, ry, rz, proj: proj0, lat: 0, back: 0 });
          if (proj0 > handMaxProj) handMaxProj = proj0;
        }
      }
      if (handMaxProj < 0.04 * hEst) {
        handMaxProj = hLen * 1.9;
      }

      // Refine handFwd using actual palm+finger centroid direction
      const fwd = armFwd.clone();
      if (handVerts.length >= 12) {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        let cnt = 0;
        const pLo = 0.30 * handMaxProj;
        const pHi = 0.85 * handMaxProj;
        for (const hv of handVerts) {
          if (hv.proj >= pLo && hv.proj <= pHi) {
            sx += hv.rx;
            sy += hv.ry;
            sz += hv.rz;
            cnt += 1;
          }
        }
        if (cnt >= 8) {
          const cLen = Math.hypot(sx, sy, sz);
          if (cLen > 1e-4) {
            fwd.set(0.55 * armFwd.x + 0.45 * (sx / cLen), 0.55 * armFwd.y + 0.45 * (sy / cLen), 0.55 * armFwd.z + 0.45 * (sz / cLen)).normalize();
            handMaxProj = 0;
            for (const hv of handVerts) {
              hv.proj = hv.rx * fwd.x + hv.ry * fwd.y + hv.rz * fwd.z;
              if (hv.proj > handMaxProj) handMaxProj = hv.proj;
            }
            if (handMaxProj < 0.04 * hEst) handMaxProj = hLen * 1.9;
          }
        }
      }

      // Pose-invariant 2D PCA in plane perpendicular to fwd (finds exact palm width axis vs thickness)
      const refAxis = Math.abs(fwd.z) < 0.85 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
      const e1 = new THREE.Vector3().crossVectors(refAxis, fwd).normalize();
      const e2 = new THREE.Vector3().crossVectors(fwd, e1).normalize();
      const pcaVerts = handVerts.filter((hv) => hv.proj >= 0.22 * handMaxProj && hv.proj <= 0.65 * handMaxProj);
      let thumbDir = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0));
      if (thumbDir.lengthSq() < 1e-5) thumbDir.set(0, 0, 1);
      thumbDir.normalize();

      if (pcaVerts.length >= 12) {
        let m1 = 0;
        let m2 = 0;
        const coords: Array<[number, number]> = [];
        for (const hv of pcaVerts) {
          const u1 = hv.rx * e1.x + hv.ry * e1.y + hv.rz * e1.z;
          const u2 = hv.rx * e2.x + hv.ry * e2.y + hv.rz * e2.z;
          coords.push([u1, u2]);
          m1 += u1;
          m2 += u2;
        }
        m1 /= coords.length;
        m2 /= coords.length;
        let c11 = 0;
        let c12 = 0;
        let c22 = 0;
        for (const [u1, u2] of coords) {
          const d1 = u1 - m1;
          const d2 = u2 - m2;
          c11 += d1 * d1;
          c12 += d1 * d2;
          c22 += d2 * d2;
        }
        if (c11 + c22 > 1e-8) {
          const theta = 0.5 * Math.atan2(2 * c12, c11 - c22);
          thumbDir.copy(e1).multiplyScalar(Math.cos(theta)).addScaledVector(e2, Math.sin(theta)).normalize();
        }
      }
      // Anatomically for facing +Z: thumb lies toward +Z (T/A-pose) or +Y (palms-forward) on BOTH hands
      if (thumbDir.z + 0.55 * thumbDir.y < 0) {
        thumbDir.negate();
      }
      const backDir =
        side === "L"
          ? new THREE.Vector3().crossVectors(thumbDir, fwd).normalize()
          : new THREE.Vector3().crossVectors(fwd, thumbDir).normalize();
      thumbDir =
        side === "L"
          ? new THREE.Vector3().crossVectors(fwd, backDir).normalize()
          : new THREE.Vector3().crossVectors(backDir, fwd).normalize();

      // Project all hand vertices into (proj, lat along thumbDir [+ = thumb side], back along backDir)
      let latMin = Infinity;
      let latMax = -Infinity;
      let backSum = 0;
      let knuckleCount = 0;
      for (const hv of handVerts) {
        hv.lat = hv.rx * thumbDir.x + hv.ry * thumbDir.y + hv.rz * thumbDir.z;
        hv.back = hv.rx * backDir.x + hv.ry * backDir.y + hv.rz * backDir.z;
        if (hv.proj >= 0.28 * handMaxProj && hv.proj <= 0.62 * handMaxProj) {
          if (hv.lat < latMin) latMin = hv.lat;
          if (hv.lat > latMax) latMax = hv.lat;
          backSum += hv.back;
          knuckleCount += 1;
        }
      }

      const palmMidLat = knuckleCount >= 6 ? 0.5 * (latMin + latMax) : 0;
      const palmHalfW =
        knuckleCount >= 6
          ? clampHand(0.45 * (latMax - latMin), 0.013 * hEst, 0.028 * hEst)
          : clampHand(hLen * 0.45, 0.015 * hEst, 0.028 * hEst);
      const backMid =
        knuckleCount >= 6 ? clampHand(backSum / knuckleCount, -0.02 * hEst, 0.02 * hEst) : 0;

      // Center hand_L / hand_R tip cleanly inside the palm
      if (handSeg) {
        const palmEnd = clampHand(0.48 * handMaxProj, 0.024 * hEst, 0.056 * hEst);
        handSeg.tail = [
          wrist[0] + fwd.x * palmEnd + thumbDir.x * palmMidLat * 0.35 + backDir.x * backMid,
          wrist[1] + fwd.y * palmEnd + thumbDir.y * palmMidLat * 0.35 + backDir.y * backMid,
          wrist[2] + fwd.z * palmEnd + thumbDir.z * palmMidLat * 0.35 + backDir.z * backMid,
        ];
      }

      // Separate thumb vs 4-finger cluster directly from distal geometry
      const farTips = handVerts.filter((hv) => hv.proj > 0.72 * handMaxProj);
      let indexOuterLat = palmMidLat + 0.78 * palmHalfW;
      if (farTips.length >= 12) {
        const sortedLat = farTips.map((hv) => hv.lat).sort((a, b) => a - b);
        indexOuterLat = sortedLat[Math.min(sortedLat.length - 1, Math.floor(sortedLat.length * 0.96))] ?? indexOuterLat;
      }

      const thumbVerts = handVerts.filter(
        (hv) => hv.proj >= 0.16 * handMaxProj && hv.proj <= 0.60 * handMaxProj && hv.lat > indexOuterLat + 0.002 * hEst,
      );
      const fourVerts = handVerts.filter(
        (hv) => hv.proj >= 0.54 * handMaxProj && hv.lat <= indexOuterLat + 0.002 * hEst,
      );

      // Locate 3 inter-digital air-gap valleys along thumbDir across [lat4Min, lat4Max] (Pinky -> Ring -> Middle -> Index)
      const fourDistal = fourVerts.filter((hv) => hv.proj >= 0.62 * handMaxProj);
      let lat4Min = palmMidLat - 0.90 * palmHalfW;
      let lat4Max = indexOuterLat;
      let cutPinkyRing = lat4Min + 0.25 * (lat4Max - lat4Min);
      let cutRingMiddle = lat4Min + 0.50 * (lat4Max - lat4Min);
      let cutMiddleIndex = lat4Min + 0.75 * (lat4Max - lat4Min);
      let hasGapSplit = false;

      if (fourDistal.length >= 24) {
        let fMin = Infinity;
        let fMax = -Infinity;
        for (const hv of fourDistal) {
          if (hv.lat < fMin) fMin = hv.lat;
          if (hv.lat > fMax) fMax = hv.lat;
        }
        const span = fMax - fMin;
        if (span > 0.015 * hEst) {
          lat4Min = fMin;
          lat4Max = fMax;
          const nBins = 36;
          const bins = new Int32Array(nBins);
          for (const hv of fourDistal) {
            const bi = Math.min(nBins - 1, Math.max(0, Math.floor(((hv.lat - fMin) / span) * nBins)));
            bins[bi] = (bins[bi] ?? 0) + 1;
          }
          const peakBin = Math.max(1, ...Array.from(bins));
          const findValley = (targetFrac: number): { val: number; isValley: boolean } => {
            const bLo = Math.max(2, Math.floor((targetFrac - 0.11) * nBins));
            const bHi = Math.min(nBins - 3, Math.ceil((targetFrac + 0.11) * nBins));
            let bestB = Math.round(targetFrac * nBins);
            let bestC = Infinity;
            for (let b = bLo; b <= bHi; b += 1) {
              const score = (bins[b] ?? 0) + 0.35 * ((bins[b - 1] ?? 0) + (bins[b + 1] ?? 0));
              if (score < bestC) {
                bestC = score;
                bestB = b;
              }
            }
            const centerVal = fMin + ((bestB + 0.5) / nBins) * span;
            return { val: centerVal, isValley: (bins[bestB] ?? peakBin) <= peakBin * 0.45 };
          };
          const v1 = findValley(0.25);
          const v2 = findValley(0.50);
          const v3 = findValley(0.75);
          if (v1.val < v2.val && v2.val < v3.val && (v1.isValley || v2.isValley || v3.isValley)) {
            cutPinkyRing = v1.val;
            cutRingMiddle = v2.val;
            cutMiddleIndex = v3.val;
            hasGapSplit = true;
          }
        }
      }

      const toHandWorld = (proj: number, lat: number, back: number): THREE.Vector3 =>
        new THREE.Vector3(wrist[0], wrist[1], wrist[2])
          .addScaledVector(fwd, proj)
          .addScaledVector(thumbDir, lat)
          .addScaledVector(backDir, back);

      const fingerStartFrac = [0.26, 0.50, 0.52, 0.50, 0.49];
      const fingerLatFactors = [0.88, 0.66, 0.18, -0.30, -0.74];
      const fingerSpanFrac = [0.38, 0.44, 0.47, 0.43, 0.35];
      const fingerFanFactors = [0.28, 0.04, 0.0, -0.02, -0.05];

      const fourRanges: Array<[number, number] | null> = [
        null,
        [cutMiddleIndex, lat4Max + 0.005 * hEst], // index
        [cutRingMiddle, cutMiddleIndex], // middle
        [cutPinkyRing, cutRingMiddle], // ring
        [lat4Min - 0.005 * hEst, cutPinkyRing], // pinky
      ];

      for (let fIdx = 0; fIdx < FINGER_NAMES.length; fIdx += 1) {
        const fName = FINGER_NAMES[fIdx]!;
        let knuckle: THREE.Vector3 | null = null;
        let tipPos: THREE.Vector3 | null = null;

        if (fIdx === 0 && thumbVerts.length >= 6) {
          const thumbProgress = (hv: HandVert) => 0.55 * hv.proj + 0.835 * (hv.lat - indexOuterLat);
          const sortedThumb = [...thumbVerts].sort((a, b) => thumbProgress(a) - thumbProgress(b));
          const endIdx = Math.max(4, Math.ceil(sortedThumb.length * 0.96));
          const trimmed = sortedThumb.slice(0, endIdx);
          const minU = thumbProgress(trimmed[0]!);
          const maxU = thumbProgress(trimmed[trimmed.length - 1]!);
          if (maxU - minU > 0.012 * hEst) {
            const proxVerts = trimmed.slice(0, Math.max(3, Math.ceil(trimmed.length * 0.22)));
            const distVerts = trimmed.slice(Math.floor(trimmed.length * 0.72));
            const avg = (arr: HandVert[], sel: (v: HandVert) => number) =>
              arr.reduce((s, v) => s + sel(v), 0) / Math.max(1, arr.length);
            knuckle = toHandWorld(
              avg(proxVerts, (v) => v.proj),
              avg(proxVerts, (v) => v.lat),
              avg(proxVerts, (v) => v.back),
            );
            const rawTip = toHandWorld(
              avg(distVerts, (v) => v.proj),
              avg(distVerts, (v) => v.lat),
              avg(distVerts, (v) => v.back),
            );
            const delta = rawTip.clone().sub(knuckle);
            const rawLen = delta.length();
            if (rawLen > 1e-5) {
              const clampedLen = clampHand(rawLen * 0.82, 0.011 * hEst, 0.036 * hEst);
              tipPos = knuckle.clone().addScaledVector(delta.divideScalar(rawLen), clampedLen);
            }
          }
        } else if (fIdx > 0 && hasGapSplit) {
          const range = fourRanges[fIdx];
          if (range) {
            const segVerts = fourVerts.filter((hv) => hv.lat >= range[0] && hv.lat <= range[1]);
            const shaftVerts = segVerts.filter((hv) => hv.proj >= 0.60 * handMaxProj);
            if (shaftVerts.length >= 5) {
              const sorted = [...shaftVerts].sort((a, b) => a.proj - b.proj);
              const tipSlice = sorted.slice(Math.floor(sorted.length * 0.72));
              const avg = (arr: HandVert[], sel: (v: HandVert) => number) =>
                arr.reduce((s, v) => s + sel(v), 0) / Math.max(1, arr.length);
              const shaftLat = avg(shaftVerts, (v) => v.lat);
              const baseBackVerts = segVerts.filter((hv) => hv.proj >= 0.54 * handMaxProj && hv.proj <= 0.70 * handMaxProj);
              const kBack = baseBackVerts.length >= 3 ? avg(baseBackVerts, (v) => v.back) : avg(shaftVerts, (v) => v.back);
              const kProj = (fingerStartFrac[fIdx] ?? 0.50) * handMaxProj;
              const maxP = sorted[sorted.length - 1]!.proj;
              const tProj = Math.max(kProj + 0.025 * hEst, maxP - 0.003 * hEst);
              knuckle = toHandWorld(kProj, shaftLat, kBack);
              tipPos = toHandWorld(tProj, avg(tipSlice, (v) => v.lat), avg(tipSlice, (v) => v.back));
            }
          }
        }

        if (!knuckle || !tipPos) {
          const latOff = palmMidLat + (fingerLatFactors[fIdx] ?? 0) * palmHalfW;
          const fStart = (fingerStartFrac[fIdx] ?? 0.5) * handMaxProj;
          const fArch = backMid + (fIdx === 0 ? -0.004 * hEst : (2 - Math.abs(2 - fIdx)) * 0.0018 * hEst);
          const fSpan = (fingerSpanFrac[fIdx] ?? 0.42) * handMaxProj;
          const fDir = fwd
            .clone()
            .addScaledVector(backDir, fIdx === 0 ? -0.12 : 0)
            .addScaledVector(thumbDir, fingerFanFactors[fIdx] ?? 0)
            .normalize();
          knuckle = toHandWorld(fStart, latOff, fArch);
          tipPos = knuckle.clone().addScaledVector(fDir, fSpan);
        }

        const totalVec = tipPos.clone().sub(knuckle);
        const totalLen = Math.max(totalVec.length(), (fIdx === 0 ? 0.011 : 0.015) * hEst);
        const chainDir = totalVec.normalize();
        const segLens = fIdx === 0 ? [0.36, 0.34, 0.30] : [0.42, 0.32, 0.26];
        let cursor = knuckle.clone();
        for (let pIdx = 0; pIdx < 3; pIdx += 1) {
          const next = cursor.clone().addScaledVector(chainDir, (segLens[pIdx] ?? 0.3) * totalLen);
          segments[`${prefix}_${fName}_${pIdx + 1}`] = {
            head: [cursor.x, cursor.y, cursor.z],
            tail: [next.x, next.y, next.z],
          };
          cursor = next;
        }
      }
    }
  }

  const specs = skeletonLod === "standard_65" ? MIXAMO_65_BONE_SPECS : MIXAMO_BONE_SPECS;
  return {
    template: skeletonLod === "standard_65" ? "Mixamo-65" : "Mixamo-22",
    bones: specs.map((s) => {
      const seg = segments[s.name];
      return {
        id: s.id,
        name: s.name,
        displayName: MIXAMO_DISPLAY_NAMES[s.name] ?? s.name,
        parent: s.parent,
        side: s.side,
        region: s.region,
        head: seg ? [...seg.head] : [...s.defaultHead],
        tail: seg ? [...seg.tail] : [...s.defaultTail],
        rollDeg: 0,
        confidence: s.defaultConfidence,
        ...(seg?.restPitchDeg !== undefined ? { restPitchDeg: seg.restPitchDeg } : {}),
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
  const restNormals = new Float32Array(totalVerts * 3);
  const minPt: Vec3 = [Infinity, Infinity, Infinity];
  const maxPt: Vec3 = [-Infinity, -Infinity, -Infinity];
  const vTmp = new THREE.Vector3();

  // Map welded spatial key -> list of global vertex indices sharing that exact position
  const posKeyToVerts = new Map<string, number[]>();
  const triList: number[] = [];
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
      triList.push(a, b, c);
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }
  }

  // Build canonical welded vertex indices [0..W-1] & weld seam groups
  const vertToWeld = new Int32Array(totalVerts);
  const weldGroups: number[][] = [];
  let wCount = 0;
  for (const group of posKeyToVerts.values()) {
    const wId = wCount;
    wCount += 1;
    for (let i = 0; i < group.length; i += 1) {
      const gi = group[i]!;
      vertToWeld[gi] = wId;
    }
    const g0 = group[0];
    if (group.length > 1 && g0 !== undefined) {
      weldGroups.push(group);
      for (let i = 1; i < group.length; i += 1) {
        const gi = group[i];
        if (gi !== undefined) addEdge(g0, gi);
      }
    }
  }

  const weldPositions = new Float32Array(wCount * 3);
  for (const group of posKeyToVerts.values()) {
    const g0 = group[0];
    if (g0 === undefined) continue;
    const wId = vertToWeld[g0] ?? 0;
    weldPositions[wId * 3] = restPositions[g0 * 3] ?? 0;
    weldPositions[wId * 3 + 1] = restPositions[g0 * 3 + 1] ?? 0;
    weldPositions[wId * 3 + 2] = restPositions[g0 * 3 + 2] ?? 0;
  }

  const triIndices = new Int32Array(triList);
  const weldTriList: number[] = [];
  const rawTriCount = Math.floor(triIndices.length / 3);
  for (let f = 0; f < rawTriCount; f += 1) {
    const wa = vertToWeld[triIndices[f * 3] ?? 0] ?? 0;
    const wb = vertToWeld[triIndices[f * 3 + 1] ?? 0] ?? 0;
    const wc = vertToWeld[triIndices[f * 3 + 2] ?? 0] ?? 0;
    if (wa !== wb && wb !== wc && wc !== wa) {
      weldTriList.push(wa, wb, wc);
    }
  }
  const weldTriIndices = new Int32Array(weldTriList);
  const weldNormals = new Float32Array(wCount * 3);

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

  const cached: CachedRigMesh = {
    vertexCount: totalVerts,
    weldedVertexCount: wCount,
    restPositions,
    restNormals,
    triIndices,
    vertToWeld,
    weldPositions,
    weldNormals,
    weldTriIndices,
    bboxMin: safeMin,
    bboxMax: safeMax,
    bboxDiag,
    edgeSrc,
    edgeDst,
    vertexDegree,
    weldGroups,
    slices,
  };
  computeSmoothWeldedNormals(restPositions, cached, restNormals, weldNormals);
  return cached;
}

export function computeSmoothWeldedNormals(
  positions: Float32Array,
  cached: CachedRigMesh,
  outNormals: Float32Array,
  weldScratch?: Float32Array,
): void {
  const wCount = cached.weldedVertexCount;
  const nVerts = cached.vertexCount;
  if (wCount <= 0 || nVerts <= 0) return;

  const wNorm = weldScratch && weldScratch.length >= wCount * 3 ? weldScratch : new Float32Array(wCount * 3);
  wNorm.fill(0, 0, wCount * 3);

  const tris = cached.triIndices;
  const v2w = cached.vertToWeld;
  const nTris = Math.floor(tris.length / 3);

  for (let f = 0; f < nTris; f += 1) {
    const a = tris[f * 3] ?? 0;
    const b = tris[f * 3 + 1] ?? 0;
    const c = tris[f * 3 + 2] ?? 0;
    const ax = positions[a * 3] ?? 0;
    const ay = positions[a * 3 + 1] ?? 0;
    const az = positions[a * 3 + 2] ?? 0;
    const abx = (positions[b * 3] ?? 0) - ax;
    const aby = (positions[b * 3 + 1] ?? 0) - ay;
    const abz = (positions[b * 3 + 2] ?? 0) - az;
    const acx = (positions[c * 3] ?? 0) - ax;
    const acy = (positions[c * 3 + 1] ?? 0) - ay;
    const acz = (positions[c * 3 + 2] ?? 0) - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    const wa = (v2w[a] ?? 0) * 3;
    const wb = (v2w[b] ?? 0) * 3;
    const wc = (v2w[c] ?? 0) * 3;
    wNorm[wa] = (wNorm[wa] ?? 0) + nx;
    wNorm[wa + 1] = (wNorm[wa + 1] ?? 0) + ny;
    wNorm[wa + 2] = (wNorm[wa + 2] ?? 0) + nz;
    wNorm[wb] = (wNorm[wb] ?? 0) + nx;
    wNorm[wb + 1] = (wNorm[wb + 1] ?? 0) + ny;
    wNorm[wb + 2] = (wNorm[wb + 2] ?? 0) + nz;
    wNorm[wc] = (wNorm[wc] ?? 0) + nx;
    wNorm[wc + 1] = (wNorm[wc + 1] ?? 0) + ny;
    wNorm[wc + 2] = (wNorm[wc + 2] ?? 0) + nz;
  }

  for (let w = 0; w < wCount; w += 1) {
    const off = w * 3;
    const nx = wNorm[off] ?? 0;
    const ny = wNorm[off + 1] ?? 0;
    const nz = wNorm[off + 2] ?? 0;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      const inv = 1 / len;
      wNorm[off] = nx * inv;
      wNorm[off + 1] = ny * inv;
      wNorm[off + 2] = nz * inv;
    } else {
      wNorm[off] = 0;
      wNorm[off + 1] = 0;
      wNorm[off + 2] = 1;
    }
  }

  for (let v = 0; v < nVerts; v += 1) {
    const wOff = (v2w[v] ?? 0) * 3;
    const vOff = v * 3;
    outNormals[vOff] = wNorm[wOff] ?? 0;
    outNormals[vOff + 1] = wNorm[wOff + 1] ?? 0;
    outNormals[vOff + 2] = wNorm[wOff + 2] ?? 1;
  }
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

export function resolveCanonicalHCoreBoneName(rawName: string): string | null {
  const cleaned = rawName
    .trim()
    .replace(/^Armature[|:/._-]/i, "")
    .replace(/^mixamorig\d*[:._-]?/i, "")
    .replace(/^DEF-/i, "")
    .replace(/^ORG-/i, "")
    .replace(/^MCH-/i, "")
    .replace(/^Bip01[\s_-]*/i, "")
    .replace(/^Character1_/i, "")
    .replace(/^CC_Base_/i, "")
    .replace(/^ValveBiped_/i, "");
  const low = cleaned.toLowerCase();
  const exactAliases: Record<string, string> = {
    hips: "hips",
    hip: "hips",
    pelvis: "hips",
    root_hips: "hips",
    spine: "spine",
    spine_01: "spine",
    spine01: "spine",
    lowerback: "spine",
    abdomen: "spine",
    waist: "spine",
    chest: "chest",
    chest1: "chest",
    thorax: "chest",
    upperback: "chest",
    spine1: "chest",
    spine_02: "chest",
    spine02: "chest",
    upper_chest: "upper_chest",
    upperchest: "upper_chest",
    chest2: "upper_chest",
    spine2: "upper_chest",
    spine_03: "upper_chest",
    spine03: "upper_chest",
    spine3: "upper_chest",
    neck: "neck",
    neck1: "neck",
    lowerneck: "neck",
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
    lcollar: "shoulder_L",
    leftcollar: "shoulder_L",
    lclavicle: "shoulder_L",
    leftclavicle: "shoulder_L",
    collar_l: "shoulder_L",
    clavicle_l: "shoulder_L",
    "clavicle.l": "shoulder_L",
    "shoulder.l": "shoulder_L",
    shoulder_r: "shoulder_R",
    rightshoulder: "shoulder_R",
    rcollar: "shoulder_R",
    rightcollar: "shoulder_R",
    rclavicle: "shoulder_R",
    rightclavicle: "shoulder_R",
    collar_r: "shoulder_R",
    clavicle_r: "shoulder_R",
    "clavicle.r": "shoulder_R",
    "shoulder.r": "shoulder_R",
    upper_arm_l: "upper_arm_L",
    upperarm_l: "upper_arm_L",
    leftupperarm: "upper_arm_L",
    leftarm: "upper_arm_L",
    lshldr: "upper_arm_L",
    lhumerus: "upper_arm_L",
    lupperarm: "upper_arm_L",
    larm: "upper_arm_L",
    l_upperarm: "upper_arm_L",
    "upperarm.l": "upper_arm_L",
    "upper_arm.l": "upper_arm_L",
    upper_arm_r: "upper_arm_R",
    upperarm_r: "upper_arm_R",
    rightupperarm: "upper_arm_R",
    rightarm: "upper_arm_R",
    rshldr: "upper_arm_R",
    rhumerus: "upper_arm_R",
    rupperarm: "upper_arm_R",
    rarm: "upper_arm_R",
    r_upperarm: "upper_arm_R",
    "upperarm.r": "upper_arm_R",
    "upper_arm.r": "upper_arm_R",
    lower_arm_l: "lower_arm_L",
    lowerarm_l: "lower_arm_L",
    leftlowerarm: "lower_arm_L",
    leftforearm: "lower_arm_L",
    lforearm: "lower_arm_L",
    lradius: "lower_arm_L",
    llowerarm: "lower_arm_L",
    l_forearm: "lower_arm_L",
    "lowerarm.l": "lower_arm_L",
    "forearm.l": "lower_arm_L",
    lower_arm_r: "lower_arm_R",
    lowerarm_r: "lower_arm_R",
    rightlowerarm: "lower_arm_R",
    rightforearm: "lower_arm_R",
    rforearm: "lower_arm_R",
    rradius: "lower_arm_R",
    rlowerarm: "lower_arm_R",
    r_forearm: "lower_arm_R",
    "lowerarm.r": "lower_arm_R",
    "forearm.r": "lower_arm_R",
    hand_l: "hand_L",
    lefthand: "hand_L",
    lhand: "hand_L",
    lwrist: "hand_L",
    l_hand: "hand_L",
    "hand.l": "hand_L",
    hand_r: "hand_R",
    righthand: "hand_R",
    rhand: "hand_R",
    rwrist: "hand_R",
    r_hand: "hand_R",
    "hand.r": "hand_R",
    upper_leg_l: "upper_leg_L",
    leftupperleg: "upper_leg_L",
    leftupleg: "upper_leg_L",
    lhipjoint: "upper_leg_L",
    lthigh: "upper_leg_L",
    lfemur: "upper_leg_L",
    lupperleg: "upper_leg_L",
    l_thigh: "upper_leg_L",
    thigh_l: "upper_leg_L",
    "thigh.l": "upper_leg_L",
    upper_leg_r: "upper_leg_R",
    rightupperleg: "upper_leg_R",
    rightupleg: "upper_leg_R",
    rhipjoint: "upper_leg_R",
    rthigh: "upper_leg_R",
    rfemur: "upper_leg_R",
    rupperleg: "upper_leg_R",
    r_thigh: "upper_leg_R",
    thigh_r: "upper_leg_R",
    "thigh.r": "upper_leg_R",
    lower_leg_l: "lower_leg_L",
    leftlowerleg: "lower_leg_L",
    leftleg: "lower_leg_L",
    lshin: "lower_leg_L",
    ltibia: "lower_leg_L",
    lknee: "lower_leg_L",
    llowerleg: "lower_leg_L",
    l_calf: "lower_leg_L",
    l_shin: "lower_leg_L",
    calf_l: "lower_leg_L",
    "shin.l": "lower_leg_L",
    lower_leg_r: "lower_leg_R",
    rightlowerleg: "lower_leg_R",
    rightleg: "lower_leg_R",
    rshin: "lower_leg_R",
    rtibia: "lower_leg_R",
    rknee: "lower_leg_R",
    rlowerleg: "lower_leg_R",
    r_calf: "lower_leg_R",
    r_shin: "lower_leg_R",
    calf_r: "lower_leg_R",
    "shin.r": "lower_leg_R",
    foot_l: "foot_L",
    leftfoot: "foot_L",
    lfoot: "foot_L",
    lankle: "foot_L",
    l_foot: "foot_L",
    "foot.l": "foot_L",
    foot_r: "foot_R",
    rightfoot: "foot_R",
    rfoot: "foot_R",
    rankle: "foot_R",
    r_foot: "foot_R",
    "foot.r": "foot_R",
    toe_l: "toe_L",
    lefttoebase: "toe_L",
    lefttoes: "toe_L",
    ltoe: "toe_L",
    ltoes: "toe_L",
    lfoottoe: "toe_L",
    l_toe: "toe_L",
    ball_l: "toe_L",
    "toe.l": "toe_L",
    toe_r: "toe_R",
    righttoebase: "toe_R",
    righttoes: "toe_R",
    rtoe: "toe_R",
    rtoes: "toe_R",
    rfoottoe: "toe_R",
    r_toe: "toe_R",
    ball_r: "toe_R",
    "toe.r": "toe_R",
  };
  const fingerPairs: Array<[string, string, string]> = [
    ["thumb", "thumb", "thumb"],
    ["index", "index", "index"],
    ["middle", "middle", "middle"],
    ["ring", "ring", "ring"],
    ["pinky", "little", "pinky"],
  ];
  const unityPh = ["proximal", "intermediate", "distal"] as const;
  for (const [fCanon, fUnity, fUe] of fingerPairs) {
    for (const ph of [1, 2, 3] as const) {
      for (const [sideC, sideMix, sideUe] of [
        ["left_hand", "left", "l"],
        ["right_hand", "right", "r"],
      ] as const) {
        const target = `${sideC}_${fCanon}_${ph}`;
        exactAliases[target] = target;
        exactAliases[`${sideMix}hand${fCanon}${ph}`] = target;
        exactAliases[`${sideMix}${fCanon}${ph}`] = target;
        exactAliases[`${sideUe}${fCanon}${ph}`] = target;
        exactAliases[`${sideUe}hand${fCanon}${ph}`] = target;
        exactAliases[`${sideUe}_${fCanon}_${ph}`] = target;
        exactAliases[`${sideMix}${fUnity}${unityPh[ph - 1]}`] = target;
        exactAliases[`${fUe}_0${ph}_${sideUe}`] = target;
        exactAliases[`${fUe}${ph}.${sideUe}`] = target;
        exactAliases[`${fCanon}.${ph}.${sideUe}`] = target;
        exactAliases[`${fCanon}.0${ph}.${sideUe}`] = target;
        exactAliases[`f_${fCanon}.0${ph}.${sideUe}`] = target;
      }
    }
  }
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

  const primaryMesh = skinnedMeshes[0];
  if (!primaryMesh) return null;

  let hasEmbeddedFingers = false;
  for (const skMesh of skinnedMeshes) {
    for (const b of skMesh.skeleton.bones) {
      const canonName = resolveCanonicalHCoreBoneName(b.name);
      if (canonName && canonName.includes("_hand_")) {
        hasEmbeddedFingers = true;
        break;
      }
    }
    if (hasEmbeddedFingers) break;
  }

  const targetSpecs = hasEmbeddedFingers ? MIXAMO_65_BONE_SPECS : HCORE_BONE_SPECS;
  const targetNameToId = new Map(targetSpecs.map((s) => [s.name, s.id]));

  const boneHeadsWorld = new Map<number, Vec3>();
  const boneObjByTargetId = new Map<number, THREE.Bone>();
  const worldPos = new THREE.Vector3();

  for (const skMesh of skinnedMeshes) {
    for (const b of skMesh.skeleton.bones) {
      const canonName = resolveCanonicalHCoreBoneName(b.name);
      if (!canonName) continue;
      const hId = targetNameToId.get(canonName);
      if (hId === undefined || boneHeadsWorld.has(hId)) continue;
      b.getWorldPosition(worldPos);
      boneHeadsWorld.set(hId, [worldPos.x, worldPos.y, worldPos.z]);
      boneObjByTargetId.set(hId, b);
    }
  }

  // Must cover core humanoid hierarchy to adopt embedded rig cleanly
  const requiredNames = ["hips", "spine", "head", "upper_arm_L", "upper_arm_R", "upper_leg_L", "upper_leg_R"];
  for (const req of requiredNames) {
    const reqId = targetNameToId.get(req);
    if (reqId === undefined || !boneHeadsWorld.has(reqId)) {
      return null;
    }
  }

  // Direct children lookup for deriving joint tails from connected child heads
  const childrenMap = new Map<string, string[]>();
  for (const spec of targetSpecs) {
    if (spec.parent) {
      const list = childrenMap.get(spec.parent) ?? [];
      list.push(spec.name);
      childrenMap.set(spec.parent, list);
    }
  }

  const headOfName = (name: string): Vec3 | null => {
    const id = targetNameToId.get(name);
    return id !== undefined ? (boneHeadsWorld.get(id) ?? null) : null;
  };

  // Fill any missing optional bones (e.g. eye_L/R or upper_chest) gracefully
  const hipsHead = headOfName("hips") ?? [0, 0.96, 0];
  const headHead = headOfName("head") ?? [0, 1.54, 0];
  const h = Math.max(cached.bboxMax[1] - cached.bboxMin[1], 0.5);

  const resolvedHeads: Vec3[] = targetSpecs.map((spec) => {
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

  const resolvedTails: Vec3[] = targetSpecs.map((spec, idx) => {
    const myHead = resolvedHeads[idx] ?? [...spec.defaultHead];
    const directChildren = childrenMap.get(spec.name) ?? [];
    for (const childName of directChildren) {
      if (childName.startsWith("eye_")) continue;
      const cId = targetNameToId.get(childName);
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
    const bObj = boneObjByTargetId.get(spec.id);
    if (spec.parent) {
      const pId = targetNameToId.get(spec.parent);
      const pHead = pId !== undefined ? resolvedHeads[pId] : undefined;
      if (pHead) {
        const dx = myHead[0] - pHead[0];
        const dy = myHead[1] - pHead[1];
        const dz = myHead[2] - pHead[2];
        const len = Math.hypot(dx, dy, dz);
        if (len > 1e-4) {
          const ext =
            spec.name === "head"
              ? 0.085 * h
              : spec.name.startsWith("toe_")
                ? 0.035 * h
                : spec.name.includes("_hand_")
                  ? 0.014 * h
                  : 0.05 * h;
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
    template: hasEmbeddedFingers ? "Mixamo-65" : "H-Core",
    bones: targetSpecs.map((spec, idx) => ({
      id: spec.id,
      name: spec.name,
      displayName: hasEmbeddedFingers ? (MIXAMO_DISPLAY_NAMES[spec.name] ?? spec.name) : spec.name,
      parent: spec.parent,
      side: spec.side,
      region: spec.region,
      head: resolvedHeads[idx] ?? [...spec.defaultHead],
      tail: resolvedTails[idx] ?? [...spec.defaultTail],
      rollDeg: 0,
      confidence: 0.96,
    })),
  };

  // Map per-vertex skinIndex + skinWeight across slices into dense [V, nBones], bridging unmapped children to ancestors
  const nVerts = cached.vertexCount;
  const nBones = targetSpecs.length;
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
    const boneToTarget = new Int32Array(skBones.length);
    for (let j = 0; j < skBones.length; j += 1) {
      let cur: THREE.Object3D | null = skBones[j] ?? null;
      let mappedId = 0; // root hips fallback
      while (cur) {
        if (cur instanceof THREE.Bone) {
          const canon = resolveCanonicalHCoreBoneName(cur.name);
          if (canon) {
            const cId = targetNameToId.get(canon);
            if (cId !== undefined) {
              mappedId = cId;
              break;
            }
          }
        }
        cur = cur.parent;
      }
      boneToTarget[j] = mappedId;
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
        if (wVal > 0 && jRaw >= 0 && jRaw < boneToTarget.length) {
          const hId = boneToTarget[jRaw] ?? 0;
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
  const wCount = cached.weldedVertexCount;
  const nBones = rig.bones.length;
  const diag = Math.max(cached.bboxDiag, 1e-3);
  const hipsHead = rig.bones.find((b) => b.name === "hips")?.head ?? null;
  const cx = hipsHead ? hipsHead[0] : 0.5 * (cached.bboxMin[0] + cached.bboxMax[0]);

  if (nVerts === 0 || wCount === 0 || nBones === 0) {
    return {
      weights: denseToTop4Sparse(new Float32Array(nVerts * Math.max(nBones, 1)), nVerts, Math.max(nBones, 1), 0.01),
      elapsedMs: 0,
    };
  }

  const wPos = cached.weldPositions;
  const wNorm = cached.weldNormals;
  const wTris = cached.weldTriIndices;
  const nWTris = Math.floor(wTris.length / 3);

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

  const lowerArmLBone = rig.bones.find((b) => b.name === "lower_arm_L") ?? null;
  const lowerArmRBone = rig.bones.find((b) => b.name === "lower_arm_R") ?? null;
  const forearmProjT = (side: "L" | "R" | "C", vx: number, vy: number, vz: number): number | null => {
    const fb = side === "L" ? lowerArmLBone : side === "R" ? lowerArmRBone : null;
    if (!fb) return null;
    const fx = fb.tail[0] - fb.head[0];
    const fy = fb.tail[1] - fb.head[1];
    const fz = fb.tail[2] - fb.head[2];
    const lenSq = fx * fx + fy * fy + fz * fz;
    if (lenSq < 1e-8) return null;
    return ((vx - fb.head[0]) * fx + (vy - fb.head[1]) * fy + (vz - fb.head[2]) * fz) / lenSq;
  };
  const handL = rig.bones.find((b) => b.name === "hand_L")?.head ?? null;
  const handR = rig.bones.find((b) => b.name === "hand_R")?.head ?? null;
  const elbowL = rig.bones.find((b) => b.name === "lower_arm_L")?.head ?? null;
  const elbowR = rig.bones.find((b) => b.name === "lower_arm_R")?.head ?? null;
  const uaHeadL = rig.bones.find((b) => b.name === "upper_arm_L")?.head ?? null;
  const uaHeadR = rig.bones.find((b) => b.name === "upper_arm_R")?.head ?? null;
  const ulHeadL = rig.bones.find((b) => b.name === "upper_leg_L")?.head ?? null;
  const ulHeadR = rig.bones.find((b) => b.name === "upper_leg_R")?.head ?? null;
  const kneeHeadL = rig.bones.find((b) => b.name === "lower_leg_L")?.head ?? null;
  const shoulderXL = uaHeadL ? uaHeadL[0] : cx + 0.13 * diag;
  const shoulderYL = uaHeadL ? uaHeadL[1] : cached.bboxMin[1] + 0.78 * diag;
  const shoulderXR = uaHeadR ? uaHeadR[0] : cx - 0.13 * diag;
  const shoulderYR = uaHeadR ? uaHeadR[1] : cached.bboxMin[1] + 0.78 * diag;
  const armFloorL = Math.min(handL?.[1] ?? Infinity, elbowL?.[1] ?? Infinity) - 0.08 * diag;
  const armFloorR = Math.min(handR?.[1] ?? Infinity, elbowR?.[1] ?? Infinity) - 0.08 * diag;
  const pelvisY = hipsHead ? hipsHead[1] : 0.5 * (cached.bboxMin[1] + cached.bboxMax[1]);
  const legHeadY = ulHeadL ? ulHeadL[1] : pelvisY - 0.01 * diag;
  const kneeY = kneeHeadL ? kneeHeadL[1] : cached.bboxMin[1] + 0.25 * (pelvisY - cached.bboxMin[1]);
  const cz = 0.5 * (cached.bboxMin[2] + cached.bboxMax[2]);
  const hasBilateralLegs = (() => {
    if (!ulHeadL || !ulHeadR || Math.abs(ulHeadL[0] - ulHeadR[0]) < 0.03 * diag) return false;
    let bandCount = 0;
    let centerCount = 0;
    const bandLo = cached.bboxMin[1] + 0.08 * (pelvisY - cached.bboxMin[1]);
    const bandHi = kneeY + 0.04 * diag;
    for (let w = 0; w < wCount; w += 1) {
      const vy = wPos[w * 3 + 1] ?? 0;
      if (vy < bandLo || vy > bandHi) continue;
      bandCount += 1;
      if (Math.abs((wPos[w * 3] ?? 0) - cx) < 0.012 * diag) centerCount += 1;
    }
    return bandCount >= 20 && centerCount / bandCount < 0.025;
  })();
  const hasFingerBones = rig.bones.some((b) => b.name.includes("_hand_"));
  const neckBone = rig.bones.find((b) => b.name === "neck") ?? null;
  const headBone = rig.bones.find((b) => b.name === "head") ?? null;
  const toeLBone = rig.bones.find((b) => b.name === "toe_L") ?? null;
  const toeRBone = rig.bones.find((b) => b.name === "toe_R") ?? null;
  const neckHeadY = neckBone ? neckBone.head[1] : Math.max(shoulderYL, shoulderYR) + 0.02 * diag;
  const headHeadY = headBone ? headBone.head[1] : neckHeadY + 0.045 * diag;
  const neckHalfW = Math.max(0.032 * diag, 0.34 * Math.abs(shoulderXL - shoulderXR));
  const handLBoneId = rig.bones.find((b) => b.name === "hand_L")?.id ?? -1;
  const handRBoneId = rig.bones.find((b) => b.name === "hand_R")?.id ?? -1;
  const ankleL = rig.bones.find((b) => b.name === "foot_L")?.head ?? null;
  const ankleR = rig.bones.find((b) => b.name === "foot_R")?.head ?? null;
  const toeHeadZL = toeLBone ? toeLBone.head[2] : cached.bboxMin[2] + 0.72 * (cached.bboxMax[2] - cached.bboxMin[2]);
  const toeHeadZR = toeRBone ? toeRBone.head[2] : toeHeadZL;
  const toeMaxYL = Math.max(cached.bboxMin[1] + 0.055 * diag, (toeLBone?.head[1] ?? cached.bboxMin[1]) + 0.025 * diag);
  const toeMaxYR = Math.max(cached.bboxMin[1] + 0.055 * diag, (toeRBone?.head[1] ?? cached.bboxMin[1]) + 0.025 * diag);

  const FINGER_GROUPS = ["thumb", "index", "middle", "ring", "pinky"] as const;
  const boneFingerGroup = new Int8Array(nBones);
  const bonePhalanxIdx = new Int8Array(nBones);
  const boneIsDistalPhalanx = new Uint8Array(nBones);
  for (let j = 0; j < nBones; j += 1) {
    const bName = rig.bones[j]?.name ?? "";
    if (!bName.includes("_hand_")) continue;
    const sOff = bName.startsWith("left_hand_") ? 1 : bName.startsWith("right_hand_") ? 6 : 0;
    if (sOff > 0) {
      for (let fi = 0; fi < FINGER_GROUPS.length; fi += 1) {
        if (bName.includes(`_${FINGER_GROUPS[fi]}_`)) {
          boneFingerGroup[j] = sOff + fi;
          break;
        }
      }
    }
    if (bName.endsWith("_1")) bonePhalanxIdx[j] = 1;
    else if (bName.endsWith("_2")) {
      bonePhalanxIdx[j] = 2;
      boneIsDistalPhalanx[j] = 1;
    } else if (bName.endsWith("_3")) {
      bonePhalanxIdx[j] = 3;
      boneIsDistalPhalanx[j] = 1;
    }
  }

  const dropFactorL = (() => {
    if (!uaHeadL || !elbowL) return 0;
    const ax = elbowL[0] - uaHeadL[0];
    const ay = elbowL[1] - uaHeadL[1];
    const az = elbowL[2] - uaHeadL[2];
    const len = Math.max(Math.hypot(ax, ay, az), 1e-5);
    return Math.max(0, -ay / len);
  })();
  const dropFactorR = (() => {
    if (!uaHeadR || !elbowR) return 0;
    const ax = elbowR[0] - uaHeadR[0];
    const ay = elbowR[1] - uaHeadR[1];
    const az = elbowR[2] - uaHeadR[2];
    const len = Math.max(Math.hypot(ax, ay, az), 1e-5);
    return Math.max(0, -ay / len);
  })();

  // Region guards used ONLY for initial bone seed ownership (never as hard zero walls inside smoothing!)
  const isBoneAllowedForSeed = (j: number, vx: number, vy: number, vz: number): boolean => {
    const b = rig.bones[j];
    if (!b) return false;
    const legMidTol = vy < pelvisY - 0.015 * diag ? 0.004 * diag : 0.008 * diag;
    if (b.side === "L" && (b.region === "arm" || b.region === "leg")) {
      if (vx < cx - (b.region === "leg" ? legMidTol : 0.008 * diag)) return false;
    }
    if (b.side === "R" && (b.region === "arm" || b.region === "leg")) {
      if (vx > cx + (b.region === "leg" ? legMidTol : 0.008 * diag)) return false;
    }
    if (b.region === "arm") {
      if (b.name.startsWith("shoulder_")) {
        const shY = b.side === "L" ? shoulderYL : shoulderYR;
        const shX = b.side === "L" ? shoulderXL : shoulderXR;
        if (vy < shY - 0.028 * diag) return false;
        if (vy > neckHeadY + 0.015 * diag) return false;
        if (b.side === "L" && (vx < cx + 0.014 * diag || vx > shX + 0.014 * diag)) return false;
        if (b.side === "R" && (vx > cx - 0.014 * diag || vx < shX - 0.014 * diag)) return false;
        if (Math.abs(vx - cx) < neckHalfW * 1.15 && vy > neckHeadY - 0.004 * diag) return false;
      } else {
        if (b.name.startsWith("upper_arm_")) {
          const tFa = forearmProjT(b.side, vx, vy, vz);
          if (tFa !== null && tFa > 0.35) return false;
        }
        if (b.name.startsWith("hand_")) {
          const tFa = forearmProjT(b.side, vx, vy, vz);
          if (tFa !== null && tFa < 0.55) return false;
        }
        if (b.side === "L") {
          const wallShift = Math.min(0.045 * diag, Math.max(0, shoulderYL - vy) * dropFactorL * 0.22);
          const armWallX =
            vy < shoulderYL - 0.012 * diag
              ? shoulderXL + 0.010 * diag + wallShift
              : shoulderXL - 0.004 * diag;
          if (vx < armWallX || vy < armFloorL) return false;
        }
        if (b.side === "R") {
          const wallShift = Math.min(0.045 * diag, Math.max(0, shoulderYR - vy) * dropFactorR * 0.22);
          const armWallX =
            vy < shoulderYR - 0.012 * diag
              ? shoulderXR - 0.010 * diag - wallShift
              : shoulderXR + 0.004 * diag;
          if (vx > armWallX || vy < armFloorR) return false;
        }
      }
    }
    if (b.region === "torso" || b.region === "head") {
      if (vx > shoulderXL + 0.015 * diag || vx < shoulderXR - 0.015 * diag) return false;
      if (b.region === "torso") {
        if (vy > neckHeadY + 0.015 * diag) return false;
        const torsoFloor = hasBilateralLegs ? pelvisY + 0.005 * diag : pelvisY - 0.04 * diag;
        if (b.name !== "hips" && vy < torsoFloor) return false;
      } else if (b.name === "neck") {
        if (vy > headHeadY + 0.014 * diag || vy < neckHeadY - 0.025 * diag) return false;
        if (Math.abs(vx - cx) > neckHalfW * 0.95) return false;
      } else if (b.name === "head") {
        if (vy < headHeadY - 0.024 * diag) return false;
      }
    }
    if (b.region === "leg") {
      if (vy > pelvisY + 0.025 * diag) return false;
      if (hasBilateralLegs && b.name.startsWith("upper_leg_")) {
        if (vy > legHeadY + 0.012 * diag) return false;
        if (vy >= legHeadY - 0.036 * diag && Math.abs(vx - cx) < 0.030 * diag) return false;
      }
      if (b.name.startsWith("lower_leg_")) {
        const ankY = b.side === "L" ? ankleL?.[1] : ankleR?.[1];
        if (ankY !== undefined && vy < ankY - 0.025 * diag) return false;
        if (hasBilateralLegs && vy > legHeadY - 0.020 * diag) return false;
      }
      if (b.name === "toe_L" && (vz < toeHeadZL - 0.004 * diag || vy > toeMaxYL)) {
        return false;
      }
      if (b.name === "toe_R" && (vz < toeHeadZR - 0.004 * diag || vy > toeMaxYR)) {
        return false;
      }
    }
    if (b.name.includes("_hand_")) {
      const wrist = b.side === "L" ? handL : handR;
      if (wrist) {
        const dist = Math.hypot(vx - wrist[0], vy - wrist[1], vz - wrist[2]);
        if (dist > 0.13 * diag) return false;
      }
      const tFa = forearmProjT(b.side, vx, vy, vz);
      if (tFa !== null && tFa < 0.96) return false;
      const rx = vx - b.head[0];
      const ry = vy - b.head[1];
      const rz = vz - b.head[2];
      const fLenSq = segLenSq[j] ?? 1;
      const ft =
        (rx * (segX[j] ?? 0) + ry * (segY[j] ?? 0) + rz * (segZ[j] ?? 0)) / fLenSq;
      const ph = bonePhalanxIdx[j] ?? 0;
      if (ph >= 2 && ft < -0.15) return false;
      if (ph === 1 && ft < -0.60) return false;
      const ftClamped = Math.min(1.4, Math.max(-0.60, ft));
      const perpDist = Math.hypot(
        rx - ftClamped * (segX[j] ?? 0),
        ry - ftClamped * (segY[j] ?? 0),
        rz - ftClamped * (segZ[j] ?? 0),
      );
      if (perpDist > Math.max(0.024 * diag, 1.5 * Math.sqrt(fLenSq))) return false;
    }
    return true;
  };

  // Build 3D CSR uniform triangle grid on welded triangles for fast visibility queries
  const gMinX = cached.bboxMin[0];
  const gMinY = cached.bboxMin[1];
  const gMinZ = cached.bboxMin[2];
  const gridCell = Math.max(diag / 26, 1e-3);
  const gxCount = Math.min(48, Math.max(1, Math.ceil((cached.bboxMax[0] - gMinX) / gridCell)));
  const gyCount = Math.min(48, Math.max(1, Math.ceil((cached.bboxMax[1] - gMinY) / gridCell)));
  const gzCount = Math.min(48, Math.max(1, Math.ceil((cached.bboxMax[2] - gMinZ) / gridCell)));
  const nCells = gxCount * gyCount * gzCount;
  const cellCounts = nWTris > 0 ? new Int32Array(nCells) : new Int32Array(0);

  const clampCell = (val: number, lo: number, maxC: number) =>
    Math.min(maxC - 1, Math.max(0, Math.floor((val - lo) / gridCell)));

  if (nWTris > 0) {
    for (let f = 0; f < nWTris; f += 1) {
      const a = wTris[f * 3] ?? 0;
      const b = wTris[f * 3 + 1] ?? 0;
      const c = wTris[f * 3 + 2] ?? 0;
      const ax = wPos[a * 3] ?? 0;
      const ay = wPos[a * 3 + 1] ?? 0;
      const az = wPos[a * 3 + 2] ?? 0;
      const bx = wPos[b * 3] ?? 0;
      const by = wPos[b * 3 + 1] ?? 0;
      const bz = wPos[b * 3 + 2] ?? 0;
      const cxp = wPos[c * 3] ?? 0;
      const cyp = wPos[c * 3 + 1] ?? 0;
      const czp = wPos[c * 3 + 2] ?? 0;
      const ix0 = clampCell(Math.min(ax, bx, cxp), gMinX, gxCount);
      const ix1 = clampCell(Math.max(ax, bx, cxp), gMinX, gxCount);
      const iy0 = clampCell(Math.min(ay, by, cyp), gMinY, gyCount);
      const iy1 = clampCell(Math.max(ay, by, cyp), gMinY, gyCount);
      const iz0 = clampCell(Math.min(az, bz, czp), gMinZ, gzCount);
      const iz1 = clampCell(Math.max(az, bz, czp), gMinZ, gzCount);
      for (let iz = iz0; iz <= iz1; iz += 1) {
        for (let iy = iy0; iy <= iy1; iy += 1) {
          const rowBase = (iz * gyCount + iy) * gxCount;
          for (let ix = ix0; ix <= ix1; ix += 1) {
            cellCounts[rowBase + ix] = (cellCounts[rowBase + ix] ?? 0) + 1;
          }
        }
      }
    }
  }

  const cellPtr = new Int32Array(nWTris > 0 ? nCells + 1 : 0);
  if (nWTris > 0) {
    for (let i = 0; i < nCells; i += 1) {
      cellPtr[i + 1] = (cellPtr[i] ?? 0) + (cellCounts[i] ?? 0);
    }
  }
  const cellTris = new Int32Array(nWTris > 0 ? (cellPtr[nCells] ?? 0) : 0);
  if (nWTris > 0) {
    const cWrite = new Int32Array(cellPtr);
    for (let f = 0; f < nWTris; f += 1) {
      const a = wTris[f * 3] ?? 0;
      const b = wTris[f * 3 + 1] ?? 0;
      const c = wTris[f * 3 + 2] ?? 0;
      const ax = wPos[a * 3] ?? 0;
      const ay = wPos[a * 3 + 1] ?? 0;
      const az = wPos[a * 3 + 2] ?? 0;
      const bx = wPos[b * 3] ?? 0;
      const by = wPos[b * 3 + 1] ?? 0;
      const bz = wPos[b * 3 + 2] ?? 0;
      const cxp = wPos[c * 3] ?? 0;
      const cyp = wPos[c * 3 + 1] ?? 0;
      const czp = wPos[c * 3 + 2] ?? 0;
      const ix0 = clampCell(Math.min(ax, bx, cxp), gMinX, gxCount);
      const ix1 = clampCell(Math.max(ax, bx, cxp), gMinX, gxCount);
      const iy0 = clampCell(Math.min(ay, by, cyp), gMinY, gyCount);
      const iy1 = clampCell(Math.max(ay, by, cyp), gMinY, gyCount);
      const iz0 = clampCell(Math.min(az, bz, czp), gMinZ, gzCount);
      const iz1 = clampCell(Math.max(az, bz, czp), gMinZ, gzCount);
      for (let iz = iz0; iz <= iz1; iz += 1) {
        for (let iy = iy0; iy <= iy1; iy += 1) {
          const rowBase = (iz * gyCount + iy) * gxCount;
          for (let ix = ix0; ix <= ix1; ix += 1) {
            const p = cWrite[rowBase + ix] ?? 0;
            cWrite[rowBase + ix] = p + 1;
            cellTris[p] = f;
          }
        }
      }
    }
  }

  const seenTri = new Int32Array(nWTris);
  let queryStamp = 0;
  const rayBias = 0.0025 * diag;

  const isSegmentOccluded = (
    vx: number,
    vy: number,
    vz: number,
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
  ): boolean => {
    if (nWTris === 0) return false;
    const ox = vx - rayBias * nx;
    const oy = vy - rayBias * ny;
    const oz = vz - rayBias * nz;
    const dx = px - ox;
    const dy = py - oy;
    const dz = pz - oz;
    if (dx * dx + dy * dy + dz * dz < 1e-8) return false;

    queryStamp += 1;
    const stamp = queryStamp;

    let ix = clampCell(ox, gMinX, gxCount);
    let iy = clampCell(oy, gMinY, gyCount);
    let iz = clampCell(oz, gMinZ, gzCount);
    const ex = clampCell(px, gMinX, gxCount);
    const ey = clampCell(py, gMinY, gyCount);
    const ez = clampCell(pz, gMinZ, gzCount);

    const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
    const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
    const stepZ = dz > 0 ? 1 : dz < 0 ? -1 : 0;
    const tDeltaX = Math.abs(dx) > 1e-12 ? gridCell / Math.abs(dx) : Infinity;
    const tDeltaY = Math.abs(dy) > 1e-12 ? gridCell / Math.abs(dy) : Infinity;
    const tDeltaZ = Math.abs(dz) > 1e-12 ? gridCell / Math.abs(dz) : Infinity;

    const nextBx = gMinX + (stepX > 0 ? ix + 1 : ix) * gridCell;
    const nextBy = gMinY + (stepY > 0 ? iy + 1 : iy) * gridCell;
    const nextBz = gMinZ + (stepZ > 0 ? iz + 1 : iz) * gridCell;
    let tMaxX = stepX !== 0 ? (nextBx - ox) / dx : Infinity;
    let tMaxY = stepY !== 0 ? (nextBy - oy) / dy : Infinity;
    let tMaxZ = stepZ !== 0 ? (nextBz - oz) / dz : Infinity;

    for (let step = 0; step < 48; step += 1) {
      const cIdx = (iz * gyCount + iy) * gxCount + ix;
      const start = cellPtr[cIdx] ?? 0;
      const end = cellPtr[cIdx + 1] ?? start;
      for (let p = start; p < end; p += 1) {
        const f = cellTris[p] ?? 0;
        if (seenTri[f] === stamp) continue;
        seenTri[f] = stamp;

        const ia = (wTris[f * 3] ?? 0) * 3;
        const ib = (wTris[f * 3 + 1] ?? 0) * 3;
        const ic = (wTris[f * 3 + 2] ?? 0) * 3;
        const v0x = wPos[ia] ?? 0;
        const v0y = wPos[ia + 1] ?? 0;
        const v0z = wPos[ia + 2] ?? 0;
        const e1x = (wPos[ib] ?? 0) - v0x;
        const e1y = (wPos[ib + 1] ?? 0) - v0y;
        const e1z = (wPos[ib + 2] ?? 0) - v0z;
        const e2x = (wPos[ic] ?? 0) - v0x;
        const e2y = (wPos[ic + 1] ?? 0) - v0y;
        const e2z = (wPos[ic + 2] ?? 0) - v0z;

        const hx = dy * e2z - dz * e2y;
        const hy = dz * e2x - dx * e2z;
        const hz = dx * e2y - dy * e2x;
        const det = e1x * hx + e1y * hy + e1z * hz;
        if (Math.abs(det) < 1e-8) continue;
        const invDet = 1 / det;

        const sx = ox - v0x;
        const sy = oy - v0y;
        const sz = oz - v0z;
        const u = invDet * (sx * hx + sy * hy + sz * hz);
        if (u < 0 || u > 1) continue;

        const qx = sy * e1z - sz * e1y;
        const qy = sz * e1x - sx * e1z;
        const qz = sx * e1y - sy * e1x;
        const v = invDet * (dx * qx + dy * qy + dz * qz);
        if (v < 0 || u + v > 1) continue;

        const tHit = invDet * (e2x * qx + e2y * qy + e2z * qz);
        if (tHit > 0.04 && tHit < 0.93) {
          return true;
        }
      }

      if (ix === ex && iy === ey && iz === ez) break;
      if (tMaxX < tMaxY && tMaxX < tMaxZ) {
        tMaxX += tDeltaX;
        ix += stepX;
      } else if (tMaxY < tMaxZ) {
        tMaxY += tDeltaY;
        iy += stepY;
      } else {
        tMaxZ += tDeltaZ;
        iz += stepZ;
      }
      if (ix < 0 || ix >= gxCount || iy < 0 || iy >= gyCount || iz < 0 || iz >= gzCount) break;
    }
    return false;
  };

  // Visibility-gated nearest bone seed per welded vertex
  const owner = new Int32Array(wCount);
  owner.fill(0);
  const ownerMargin = new Float32Array(wCount);
  const seedBuckets: number[][] = Array.from({ length: nBones }, () => []);
  const nearHandMask = new Uint8Array(wCount);
  const candIdx = new Int32Array(4);
  const candDist = new Float64Array(4);
  const candPx = new Float64Array(4);
  const candPy = new Float64Array(4);
  const candPz = new Float64Array(4);

  for (let w = 0; w < wCount; w += 1) {
    const vx = wPos[w * 3] ?? 0;
    const vy = wPos[w * 3 + 1] ?? 0;
    const vz = wPos[w * 3 + 2] ?? 0;
    const nx = wNorm[w * 3] ?? 0;
    const ny = wNorm[w * 3 + 1] ?? 0;
    const nz = wNorm[w * 3 + 2] ?? 1;

    if (
      (handL && Math.hypot(vx - handL[0], vy - handL[1], vz - handL[2]) <= 0.16 * diag) ||
      (handR && Math.hypot(vx - handR[0], vy - handR[1], vz - handR[2]) <= 0.16 * diag)
    ) {
      nearHandMask[w] = 1;
    }

    candIdx.fill(-1);
    candDist.fill(Infinity);

    for (let j = 0; j < nBones; j += 1) {
      if (!isBoneAllowedForSeed(j, vx, vy, vz)) continue;
      const b = rig.bones[j];
      if (!b) continue;
      const rx = vx - b.head[0];
      const ry = vy - b.head[1];
      const rz = vz - b.head[2];
      const sx = segX[j] ?? 0;
      const sy = segY[j] ?? 0;
      const sz = segZ[j] ?? 0;
      const t = Math.min(1, Math.max(0, (rx * sx + ry * sy + rz * sz) / (segLenSq[j] ?? 1)));
      const px = b.head[0] + t * sx;
      const py = b.head[1] + t * sy;
      const pz = b.head[2] + t * sz;
      const d = Math.hypot(vx - px, vy - py, vz - pz);

      if (d < (candDist[3] ?? Infinity)) {
        let ins = 3;
        while (ins > 0 && d < (candDist[ins - 1] ?? Infinity)) {
          candDist[ins] = candDist[ins - 1] ?? Infinity;
          candIdx[ins] = candIdx[ins - 1] ?? -1;
          candPx[ins] = candPx[ins - 1] ?? 0;
          candPy[ins] = candPy[ins - 1] ?? 0;
          candPz[ins] = candPz[ins - 1] ?? 0;
          ins -= 1;
        }
        candDist[ins] = d;
        candIdx[ins] = j;
        candPx[ins] = px;
        candPy[ins] = py;
        candPz[ins] = pz;
      }
    }

    let chosenJ = Math.max(0, candIdx[0] ?? 0);
    const minCandDist = Math.max(candDist[0] ?? 0, 1e-4);
    for (let c = 0; c < 4; c += 1) {
      const cj = candIdx[c] ?? -1;
      if (cj < 0) break;
      const cd = candDist[c] ?? Infinity;
      if (c > 0 && (cd > minCandDist * 2.5 || cd > 0.16 * diag)) break;
      const px = candPx[c] ?? 0;
      const py = candPy[c] ?? 0;
      const pz = candPz[c] ?? 0;
      const invD = 1 / Math.max(cd, 1e-6);
      const facing = ((px - vx) * nx + (py - vy) * ny + (pz - vz) * nz) * invD;
      if (facing > 0.35) continue;
      if (isSegmentOccluded(vx, vy, vz, px, py, pz, nx, ny, nz)) continue;
      chosenJ = cj;
      break;
    }

    owner[w] = chosenJ;
    const d0 = candDist[0] ?? 0;
    const d1 = candDist[1] ?? d0;
    ownerMargin[w] = Number.isFinite(d1 - d0) ? Math.max(0, d1 - d0) : 0;
    seedBuckets[chosenJ]?.push(w);
  }

  // Build welded undirected CSR graph with edge lengths and clamped cotangent weights
  const edgeCotMap = new Map<number, number>();
  const addCot = (u: number, wv: number, opp: number) => {
    if (u === wv) return;
    const ux = (wPos[u * 3] ?? 0) - (wPos[opp * 3] ?? 0);
    const uy = (wPos[u * 3 + 1] ?? 0) - (wPos[opp * 3 + 1] ?? 0);
    const uz = (wPos[u * 3 + 2] ?? 0) - (wPos[opp * 3 + 2] ?? 0);
    const wx = (wPos[wv * 3] ?? 0) - (wPos[opp * 3] ?? 0);
    const wy = (wPos[wv * 3 + 1] ?? 0) - (wPos[opp * 3 + 1] ?? 0);
    const wz = (wPos[wv * 3 + 2] ?? 0) - (wPos[opp * 3 + 2] ?? 0);
    const cxv = uy * wz - uz * wy;
    const cyv = uz * wx - ux * wz;
    const czv = ux * wy - uy * wx;
    const area2 = Math.hypot(cxv, cyv, czv);
    const cot = area2 > 1e-12 ? Math.max(0, (ux * wx + uy * wy + uz * wz) / area2) : 0;
    const lo = u < wv ? u : wv;
    const hi = u < wv ? wv : u;
    const key = lo * wCount + hi;
    edgeCotMap.set(key, (edgeCotMap.get(key) ?? 0) + 0.5 * cot);
  };

  if (nWTris > 0) {
    for (let f = 0; f < nWTris; f += 1) {
      const a = wTris[f * 3] ?? 0;
      const b = wTris[f * 3 + 1] ?? 0;
      const c = wTris[f * 3 + 2] ?? 0;
      addCot(a, b, c);
      addCot(b, c, a);
      addCot(c, a, b);
    }
  } else {
    const v2w = cached.vertToWeld;
    for (let e = 0; e < cached.edgeSrc.length; e += 1) {
      const wa = v2w[cached.edgeSrc[e] ?? 0] ?? 0;
      const wb = v2w[cached.edgeDst[e] ?? 0] ?? 0;
      if (wa === wb) continue;
      const lo = wa < wb ? wa : wb;
      const hi = wa < wb ? wb : wa;
      const key = lo * wCount + hi;
      if (!edgeCotMap.has(key)) edgeCotMap.set(key, 1.0);
    }
  }

  const wCounts = new Int32Array(wCount);
  for (const key of edgeCotMap.keys()) {
    const lo = Math.floor(key / wCount);
    const hi = key - lo * wCount;
    wCounts[lo] = (wCounts[lo] ?? 0) + 1;
    wCounts[hi] = (wCounts[hi] ?? 0) + 1;
  }

  const rowPtr = new Int32Array(wCount + 1);
  for (let w = 0; w < wCount; w += 1) {
    rowPtr[w + 1] = (rowPtr[w] ?? 0) + (wCounts[w] ?? 0);
  }
  const nDirEdges = rowPtr[wCount] ?? 0;
  const colIdx = new Int32Array(nDirEdges);
  const edgeLen = new Float32Array(nDirEdges);
  const edgeCot = new Float32Array(nDirEdges);
  const cotSum = new Float32Array(wCount);
  const writePtr = new Int32Array(rowPtr);

  for (const [key, cotVal] of edgeCotMap.entries()) {
    const lo = Math.floor(key / wCount);
    const hi = key - lo * wCount;
    const dx = (wPos[hi * 3] ?? 0) - (wPos[lo * 3] ?? 0);
    const dy = (wPos[hi * 3 + 1] ?? 0) - (wPos[lo * 3 + 1] ?? 0);
    const dz = (wPos[hi * 3 + 2] ?? 0) - (wPos[lo * 3 + 2] ?? 0);
    const len = Math.max(Math.hypot(dx, dy, dz), 1e-6);
    const cw = Math.max(0.15, cotVal + 0.25 * ((diag * 0.05) / len));

    const p1 = writePtr[lo] ?? 0;
    writePtr[lo] = p1 + 1;
    colIdx[p1] = hi;
    edgeLen[p1] = len;
    edgeCot[p1] = cw;
    cotSum[lo] = (cotSum[lo] ?? 0) + cw;

    const p2 = writePtr[hi] ?? 0;
    writePtr[hi] = p2 + 1;
    colIdx[p2] = lo;
    edgeLen[p2] = len;
    edgeCot[p2] = cw;
    cotSum[hi] = (cotSum[hi] ?? 0) + cw;
  }

  // Topological inter-digital webbing anchor: bridge ONLY proximal (_1) saddle vertices near the palm to the palm
  if (hasFingerBones && (handLBoneId >= 0 || handRBoneId >= 0)) {
    const webbingMask = new Uint8Array(wCount);
    for (let w = 0; w < wCount; w += 1) {
      const ow = owner[w] ?? 0;
      const fgW = boneFingerGroup[ow] ?? 0;
      if (fgW <= 0 || (bonePhalanxIdx[ow] ?? 0) !== 1) continue;
      const wrist = rig.bones[ow]?.side === "L" ? handL : handR;
      if (
        wrist &&
        Math.hypot(
          (wPos[w * 3] ?? 0) - wrist[0],
          (wPos[w * 3 + 1] ?? 0) - wrist[1],
          (wPos[w * 3 + 2] ?? 0) - wrist[2],
        ) >
          0.075 * diag
      ) {
        continue;
      }
      const startE = rowPtr[w] ?? 0;
      const endE = rowPtr[w + 1] ?? startE;
      for (let e = startE; e < endE; e += 1) {
        const u = colIdx[e] ?? 0;
        const ou = owner[u] ?? 0;
        const fgU = boneFingerGroup[ou] ?? 0;
        if (fgU > 0 && fgU !== fgW && (bonePhalanxIdx[ou] ?? 0) === 1) {
          webbingMask[w] = 1;
          break;
        }
      }
    }
    let reassigned = false;
    for (let w = 0; w < wCount; w += 1) {
      if (!webbingMask[w]) continue;
      const side = rig.bones[owner[w] ?? 0]?.side;
      const palmId = side === "L" ? handLBoneId : side === "R" ? handRBoneId : -1;
      if (palmId >= 0) {
        owner[w] = palmId;
        ownerMargin[w] = Math.max(ownerMargin[w] ?? 0, 0.012 * diag);
        reassigned = true;
      }
    }
    if (reassigned) {
      for (const b of seedBuckets) b.length = 0;
      for (let w = 0; w < wCount; w += 1) {
        seedBuckets[owner[w] ?? 0]?.push(w);
      }
    }
  }

  // Bounded Multi-Source Surface Geodesic Dijkstra per bone (resolution-independent world meters)
  const denseWeld = new Float32Array(wCount * nBones);
  const geoDist = new Float64Array(wCount);
  let heapDist = new Float64Array(Math.max(wCount * 2, 256));
  let heapNode = new Int32Array(Math.max(wCount * 2, 256));

  const maxRadiusForBone = (name: string, boneLen: number): number => {
    if (name.includes("_hand_")) {
      if (name.endsWith("_1")) {
        return Math.min(0.017 * diag, Math.max(0.006 * diag, 0.90 * boneLen));
      }
      return Math.min(0.012 * diag, Math.max(0.004 * diag, 0.65 * boneLen));
    }
    if (name.startsWith("hand_")) {
      if (!hasFingerBones) {
        return Math.min(0.095 * diag, Math.max(0.040 * diag, 1.8 * boneLen));
      }
      return Math.min(0.030 * diag, Math.max(0.015 * diag, 0.48 * boneLen));
    }
    if (name.startsWith("toe_")) {
      return Math.min(0.028 * diag, Math.max(0.012 * diag, 0.70 * boneLen));
    }
    if (name.startsWith("foot_")) {
      return Math.min(0.042 * diag, Math.max(0.018 * diag, 0.42 * boneLen));
    }
    if (name.startsWith("shoulder_")) {
      return Math.min(0.064 * diag, Math.max(0.030 * diag, 0.56 * boneLen));
    }
    if (name.startsWith("upper_arm_")) {
      return Math.min(0.062 * diag, Math.max(0.024 * diag, 0.34 * boneLen));
    }
    if (name.startsWith("lower_arm_")) {
      return Math.min(0.054 * diag, Math.max(0.020 * diag, 0.28 * boneLen));
    }
    if (name === "neck") {
      return Math.min(0.036 * diag, Math.max(0.018 * diag, 0.72 * boneLen));
    }
    if (name === "head") {
      return 0.068 * diag;
    }
    if (name.startsWith("lower_leg_")) {
      return 0.112 * diag;
    }
    if (name === "hips") {
      return hasBilateralLegs ? 0.135 * diag : 0.115 * diag;
    }
    if (name === "spine" || name === "chest" || name === "upper_chest") {
      return 0.084 * diag;
    }
    return 0.118 * diag;
  };

  const coreMarginForBone = (name: string, boneLen: number): number => {
    if (name.includes("_hand_")) return Math.min(0.002 * diag, 0.08 * boneLen);
    if (name.startsWith("hand_")) return Math.min(0.006 * diag, 0.08 * boneLen);
    if (name.startsWith("toe_")) return Math.min(0.004 * diag, 0.10 * boneLen);
    if (name.startsWith("foot_")) return Math.min(0.007 * diag, 0.08 * boneLen);
    if (name.startsWith("shoulder_")) return Math.min(0.010 * diag, 0.08 * boneLen);
    if (name.startsWith("upper_arm_") || name.startsWith("lower_arm_")) {
      return Math.min(0.010 * diag, 0.06 * boneLen);
    }
    if (name === "neck") return Math.min(0.006 * diag, 0.12 * boneLen);
    if (name === "hips") return 0.006 * diag;
    if (name === "head") return 0.012 * diag;
    if (name === "spine" || name === "chest" || name === "upper_chest") {
      return 0.014 * diag;
    }
    return 0.020 * diag;
  };

  for (let j = 0; j < nBones; j += 1) {
    const seeds = seedBuckets[j];
    const bone = rig.bones[j];
    if (!seeds || seeds.length === 0 || !bone) continue;

    const boneLen = Math.sqrt(segLenSq[j] ?? 1e-6);
    const maxR = maxRadiusForBone(bone.name, boneLen);
    const invMaxR = 1 / Math.max(maxR, 1e-6);

    // Seed from interior core vertices (back from joint seam planes) so weights taper smoothly to 50% at seams
    const coreMarginCut = coreMarginForBone(bone.name, boneLen);
    let maxBoneMargin = 0;
    const coreSeeds: number[] = [];
    for (const s of seeds) {
      const m = ownerMargin[s] ?? 0;
      if (m > maxBoneMargin) maxBoneMargin = m;
      if (m >= coreMarginCut) coreSeeds.push(s);
    }
    const activeSeeds =
      coreSeeds.length > 0
        ? coreSeeds
        : seeds.filter((s) => (ownerMargin[s] ?? 0) >= 0.55 * maxBoneMargin);

    geoDist.fill(Infinity);
    let hSize = 0;
    const pushHeap = (d: number, u: number) => {
      if (hSize >= heapDist.length) {
        const newCap = heapDist.length * 2;
        const nextDist = new Float64Array(newCap);
        const nextNode = new Int32Array(newCap);
        nextDist.set(heapDist);
        nextNode.set(heapNode);
        heapDist = nextDist;
        heapNode = nextNode;
      }
      let i = hSize;
      hSize += 1;
      heapDist[i] = d;
      heapNode[i] = u;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if ((heapDist[p] ?? 0) <= (heapDist[i] ?? 0)) break;
        const td = heapDist[p] ?? 0;
        const tn = heapNode[p] ?? 0;
        heapDist[p] = heapDist[i] ?? 0;
        heapNode[p] = heapNode[i] ?? 0;
        heapDist[i] = td;
        heapNode[i] = tn;
        i = p;
      }
    };

    const touched: number[] = [];
    for (const s of activeSeeds.length > 0 ? activeSeeds : seeds) {
      if (geoDist[s] === Infinity) {
        geoDist[s] = 0;
        touched.push(s);
        pushHeap(0, s);
      }
    }

    while (hSize > 0) {
      const d = heapDist[0] ?? 0;
      const u = heapNode[0] ?? 0;
      hSize -= 1;
      if (hSize > 0) {
        heapDist[0] = heapDist[hSize] ?? 0;
        heapNode[0] = heapNode[hSize] ?? 0;
        let i = 0;
        while (true) {
          const l = i * 2 + 1;
          const r = l + 1;
          let sm = i;
          if (l < hSize && (heapDist[l] ?? Infinity) < (heapDist[sm] ?? Infinity)) sm = l;
          if (r < hSize && (heapDist[r] ?? Infinity) < (heapDist[sm] ?? Infinity)) sm = r;
          if (sm === i) break;
          const td = heapDist[i] ?? 0;
          const tn = heapNode[i] ?? 0;
          heapDist[i] = heapDist[sm] ?? 0;
          heapNode[i] = heapNode[sm] ?? 0;
          heapDist[sm] = td;
          heapNode[sm] = tn;
          i = sm;
        }
      }
      if (d > (geoDist[u] ?? Infinity)) continue;
      if (d > maxR) break;

      const startE = rowPtr[u] ?? 0;
      const endE = rowPtr[u + 1] ?? startE;
      for (let e = startE; e < endE; e += 1) {
        const v = colIdx[e] ?? 0;
        const nd = d + (edgeLen[e] ?? 0);
        if (nd <= maxR && nd < (geoDist[v] ?? Infinity)) {
          if (geoDist[v] === Infinity) touched.push(v);
          geoDist[v] = nd;
          pushHeap(nd, v);
        }
      }
    }

    const isLegBone = bone.region === "leg";
    const isClavicle = bone.name.startsWith("shoulder_");
    const isOuterArmBone = bone.region === "arm" && !isClavicle;
    const isTorsoBone = bone.region === "torso";
    const isTorsoOrHead = bone.region !== "arm" && bone.region !== "leg";
    const fgJ = boneFingerGroup[j] ?? 0;
    const isFingerBone = fgJ > 0;
    const isHandPalmBone = bone.name.startsWith("hand_") && hasFingerBones;
    const wristPt = isFingerBone ? (bone.side === "L" ? handL : handR) : null;
    const clavicleShoulderY = bone.side === "L" ? shoulderYL : shoulderYR;

    for (const w of touched) {
      const g = geoDist[w] ?? Infinity;
      if (g > maxR) continue;
      const vx = wPos[w * 3] ?? 0;
      const vy = wPos[w * 3 + 1] ?? 0;
      const vz = wPos[w * 3 + 2] ?? 0;
      if (isLegBone) {
        if (vy > pelvisY + 0.028 * diag) continue;
        if (hasBilateralLegs && bone.name.startsWith("upper_leg_") && vy > legHeadY + 0.030 * diag) {
          continue;
        }
        const legWriteTol = hasBilateralLegs
          ? vy < legHeadY - 0.025 * diag
            ? 0.003 * diag
            : 0.007 * diag
          : vy < pelvisY - 0.020 * diag
            ? 0.008 * diag
            : 0.015 * diag;
        if (bone.side === "L" && vx < cx - legWriteTol) continue;
        if (bone.side === "R" && vx > cx + legWriteTol) continue;
        if (bone.name.startsWith("lower_leg_")) {
          const ankY = bone.side === "L" ? ankleL?.[1] : ankleR?.[1];
          if (ankY !== undefined && vy < ankY - 0.028 * diag) continue;
          if (hasBilateralLegs && vy > legHeadY - 0.015 * diag) continue;
        }
        if (bone.name === "toe_L" && (vz < toeHeadZL - 0.006 * diag || vy > toeMaxYL)) {
          continue;
        }
        if (bone.name === "toe_R" && (vz < toeHeadZR - 0.006 * diag || vy > toeMaxYR)) {
          continue;
        }
      }
      if (isClavicle) {
        if (vy < clavicleShoulderY - 0.028 * diag) continue;
        if (vy > neckHeadY + 0.015 * diag) continue;
        if (bone.side === "L" && (vx < cx + 0.004 * diag || vx > shoulderXL + 0.032 * diag)) continue;
        if (bone.side === "R" && (vx > cx - 0.004 * diag || vx < shoulderXR - 0.032 * diag)) continue;
        if (Math.abs(vx - cx) < neckHalfW * 1.10 && vy > neckHeadY - 0.002 * diag) continue;
      }
      if (isTorsoOrHead) {
        if (vx > shoulderXL + 0.020 * diag || vx < shoulderXR - 0.020 * diag) continue;
        if (isTorsoBone && vy > neckHeadY + 0.015 * diag) continue;
        if (bone.name === "neck") {
          if (vy > headHeadY + 0.016 * diag || vy < neckHeadY - 0.028 * diag) continue;
          if (Math.abs(vx - cx) > neckHalfW * 1.20) continue;
        }
        if (bone.name === "head" && vy < headHeadY - 0.028 * diag) continue;
      }
      if (isOuterArmBone) {
        if (bone.side === "L" && vy < shoulderYL - 0.026 * diag && vx < shoulderXL - 0.006 * diag) {
          continue;
        }
        if (bone.side === "R" && vy < shoulderYR - 0.026 * diag && vx > shoulderXR + 0.006 * diag) {
          continue;
        }
        if (bone.name.startsWith("upper_arm_")) {
          const tFa = forearmProjT(bone.side, vx, vy, vz);
          if (tFa !== null && tFa > 0.45) continue;
        }
        if (bone.name.startsWith("lower_arm_")) {
          if (hasFingerBones && (boneFingerGroup[owner[w] ?? 0] ?? 0) > 0) continue;
          const tFa = forearmProjT(bone.side, vx, vy, vz);
          if (tFa !== null && tFa > 1.12) continue;
        }
        if (bone.name.startsWith("hand_")) {
          const tFa = forearmProjT(bone.side, vx, vy, vz);
          if (tFa !== null && tFa < 0.52) continue;
        }
      }
      const ownerJ = owner[w] ?? 0;
      if (isHandPalmBone) {
        if (boneIsDistalPhalanx[ownerJ]) {
          continue;
        }
        if ((bonePhalanxIdx[ownerJ] ?? 0) === 1) {
          const ob = rig.bones[ownerJ];
          if (ob) {
            const ofLenSq = segLenSq[ownerJ] ?? 1e-10;
            const ftOwner =
              ((vx - ob.head[0]) * (segX[ownerJ] ?? 0) +
                (vy - ob.head[1]) * (segY[ownerJ] ?? 0) +
                (vz - ob.head[2]) * (segZ[ownerJ] ?? 0)) /
              ofLenSq;
            if (ftOwner > 0.45) continue;
          }
        }
      }
      if (isFingerBone) {
        const fgW = boneFingerGroup[ownerJ] ?? 0;
        if (fgW > 0 && fgW !== fgJ) continue;
        if (wristPt && Math.hypot(vx - wristPt[0], vy - wristPt[1], vz - wristPt[2]) > 0.14 * diag) {
          continue;
        }
        const fx = segX[j] ?? 0;
        const fy = segY[j] ?? 0;
        const fz = segZ[j] ?? 0;
        const fLenSq = segLenSq[j] ?? 1e-10;
        const rx = vx - bone.head[0];
        const ry = vy - bone.head[1];
        const rz = vz - bone.head[2];
        const ftRaw = (rx * fx + ry * fy + rz * fz) / fLenSq;
        const phJ = bonePhalanxIdx[j] ?? 0;
        if (phJ >= 2 && (ownerJ === handLBoneId || ownerJ === handRBoneId)) {
          continue;
        }
        if (phJ === 2 && ftRaw < -0.22) {
          continue;
        }
        if (phJ === 3 && (ftRaw < -0.25 || (bonePhalanxIdx[ownerJ] ?? 0) === 1)) {
          continue;
        }
        if (phJ === 1 && ftRaw < -0.65) {
          continue;
        }
        const ft = Math.min(1.35, Math.max(-0.35, ftRaw));
        const perpDist = Math.hypot(rx - ft * fx, ry - ft * fy, rz - ft * fz);
        if (perpDist > Math.max(0.011 * diag, 0.85 * boneLen)) continue;
      }
      // Smooth C2 Wendland radial basis kernel (1 - u)^3 * (1 + 3u)
      const uNorm = g * invMaxR;
      const oneMinusU = 1 - uNorm;
      const falloff = oneMinusU * oneMinusU * oneMinusU * (1 + 3 * uNorm);
      denseWeld[w * nBones + j] = (denseWeld[w * nBones + j] ?? 0) + falloff;
    }
  }

  // Fallback for vertices with zero row sum (e.g. completely unedged isolated point sets)
  for (let w = 0; w < wCount; w += 1) {
    const base = w * nBones;
    let sum = 0;
    for (let j = 0; j < nBones; j += 1) sum += denseWeld[base + j] ?? 0;
    if (sum <= 1e-12) {
      denseWeld[base + (owner[w] ?? 0)] = 1.0;
    } else {
      const inv = 1 / sum;
      for (let j = 0; j < nBones; j += 1) denseWeld[base + j] = (denseWeld[base + j] ?? 0) * inv;
    }
  }

  // Clamped-cotangent Laplacian polish with smooth anatomical transitions & strict finger isolation
  const smoothPasses =
    options?.smoothIters !== undefined
      ? options.smoothIters <= 0
        ? 0
        : Math.max(4, options.smoothIters * 3)
      : 12;

  if (smoothPasses > 0 && nDirEdges > 0) {
    const minShoulderYAll = Math.min(shoulderYL, shoulderYR);
    const isHandOrFingerBone = new Uint8Array(nBones);
    const outerArmBoneMask = new Uint8Array(nBones);
    const clavicleBoneMask = new Uint8Array(nBones);
    const torsoBoneMask = new Uint8Array(nBones);
    const neckBoneMask = new Uint8Array(nBones);
    for (let j = 0; j < nBones; j += 1) {
      const b = rig.bones[j];
      if (!b) continue;
      if (b.name.startsWith("hand_") || b.name.includes("_hand_")) {
        isHandOrFingerBone[j] = 1;
      }
      if (b.region === "arm" && !b.name.startsWith("shoulder_")) {
        outerArmBoneMask[j] = 1;
      }
      if (b.name.startsWith("shoulder_")) clavicleBoneMask[j] = 1;
      if (b.region === "torso") torsoBoneMask[j] = 1;
      if (b.name === "neck") neckBoneMask[j] = 1;
    }
    const smoothstep = (edge0: number, edge1: number, val: number) => {
      const t = Math.min(1, Math.max(0, (val - edge0) / Math.max(edge1 - edge0, 1e-6)));
      return t * t * (3 - 2 * t);
    };
    const isHandOrFingerVert = new Uint8Array(wCount);
    const axillaDamp = new Float32Array(wCount);
    const antChestClavDamp = new Float32Array(wCount);
    const isHeadCoreVert = new Uint8Array(wCount);
    const legLBoneMask = new Uint8Array(nBones);
    const legRBoneMask = new Uint8Array(nBones);
    const legMidDampL = new Float32Array(wCount);
    const legMidDampR = new Float32Array(wCount);
    const clavLBoneMask = new Uint8Array(nBones);
    const clavRBoneMask = new Uint8Array(nBones);
    const clavMidDampL = new Float32Array(wCount);
    const clavMidDampR = new Float32Array(wCount);

    for (let j = 0; j < nBones; j += 1) {
      const b = rig.bones[j];
      if (!b) continue;
      if (b.name === "shoulder_L") clavLBoneMask[j] = 1;
      else if (b.name === "shoulder_R") clavRBoneMask[j] = 1;
      if (b.region !== "leg") continue;
      if (b.side === "L") legLBoneMask[j] = 1;
      if (b.side === "R") legRBoneMask[j] = 1;
    }

    for (let w = 0; w < wCount; w += 1) {
      const vx = wPos[w * 3] ?? 0;
      const vy = wPos[w * 3 + 1] ?? 0;
      const vz = wPos[w * 3 + 2] ?? 0;
      if (
        isHandOrFingerBone[owner[w] ?? 0] ||
        (handL && Math.hypot(vx - handL[0], vy - handL[1], vz - handL[2]) <= 0.11 * diag) ||
        (handR && Math.hypot(vx - handR[0], vy - handR[1], vz - handR[2]) <= 0.11 * diag)
      ) {
        isHandOrFingerVert[w] = 1;
      }
      // Smooth axilla transition over ~4.5cm at armpit crease so lifted A-pose arms don't form an underarm lump
      const medBand =
        smoothstep(shoulderXR - 0.012 * diag, shoulderXR + 0.020 * diag, vx) *
        (1 - smoothstep(shoulderXL - 0.020 * diag, shoulderXL + 0.012 * diag, vx));
      const vertBand = 1 - smoothstep(minShoulderYAll - 0.042 * diag, minShoulderYAll + 0.006 * diag, vy);
      axillaDamp[w] = medBand * vertBand;

      // Prevent downward clavicle bleed onto anterior chest / breast surface
      const shYLocal = vx >= cx ? shoulderYL : shoulderYR;
      if (vy < shYLocal - 0.014 * diag && vz > cz + 0.022 * diag) {
        antChestClavDamp[w] = 0.85;
      }
      if (vy >= headHeadY + 0.018 * diag) {
        isHeadCoreVert[w] = 1;
      }
      if (hasBilateralLegs && vy < legHeadY - 0.015 * diag) {
        // Prevent opposite-thigh diffusion below perineum bridge while keeping smooth blend at midline
        if (vx < cx - 0.004 * diag) {
          legMidDampL[w] = smoothstep(cx - 0.012 * diag, cx - 0.004 * diag, vx);
          legMidDampR[w] = 1;
        } else if (vx > cx + 0.004 * diag) {
          legMidDampR[w] = 1 - smoothstep(cx + 0.004 * diag, cx + 0.012 * diag, vx);
          legMidDampL[w] = 1;
        } else {
          legMidDampL[w] = 1;
          legMidDampR[w] = 1;
        }
      } else {
        legMidDampL[w] = 1;
        legMidDampR[w] = 1;
      }

      // Suppress opposite-clavicle midline crossing and nape/upper-neck clavicle creep
      let cL = smoothstep(cx - 0.002 * diag, cx + 0.022 * diag, vx);
      let cR = 1 - smoothstep(cx - 0.022 * diag, cx + 0.002 * diag, vx);
      if (vy >= neckHeadY + 0.004 * diag && Math.abs(vx - cx) <= neckHalfW * 1.0) {
        const neckFade = 1 - smoothstep(neckHeadY + 0.004 * diag, neckHeadY + 0.020 * diag, vy);
        cL *= neckFade;
        cR *= neckFade;
      }
      clavMidDampL[w] = cL;
      clavMidDampR[w] = cR;
    }

    const handFreezeIter = hasFingerBones ? 5 : 4;

    const nextWeld = new Float32Array(wCount * nBones);
    for (let it = 0; it < smoothPasses; it += 1) {
      nextWeld.fill(0);
      for (let w = 0; w < wCount; w += 1) {
        const startE = rowPtr[w] ?? 0;
        const endE = rowPtr[w + 1] ?? startE;
        const totalC = cotSum[w] ?? 0;
        const wBase = w * nBones;
        const activeCols = nearHandMask[w] ? nBones : Math.min(nBones, 22);
        const fgW = boneFingerGroup[owner[w] ?? 0] ?? 0;

        if ((isHandOrFingerVert[w] && it >= handFreezeIter) || endE <= startE || totalC <= 1e-12) {
          for (let j = 0; j < activeCols; j += 1) {
            nextWeld[wBase + j] = denseWeld[wBase + j] ?? 0;
          }
          continue;
        }

        let usedCot = 0;
        for (let e = startE; e < endE; e += 1) {
          const u = colIdx[e] ?? 0;
          if (fgW > 0) {
            const fgU = boneFingerGroup[owner[u] ?? 0] ?? 0;
            if (fgU > 0 && fgU !== fgW) continue;
          }
          const cw = edgeCot[e] ?? 0;
          usedCot += cw;
          const uBase = u * nBones;
          for (let j = 0; j < activeCols; j += 1) {
            nextWeld[wBase + j] = (nextWeld[wBase + j] ?? 0) + (denseWeld[uBase + j] ?? 0) * cw;
          }
        }
        const invUsed = usedCot > 1e-12 ? 1 / usedCot : 0;

        const dampAx = axillaDamp[w] ?? 0;
        const dampClav = antChestClavDamp[w] ?? 0;
        const headCore = isHeadCoreVert[w] === 1;
        const lFactor = legMidDampL[w] ?? 1;
        const rFactor = legMidDampR[w] ?? 1;
        const cLFactor = clavMidDampL[w] ?? 1;
        const cRFactor = clavMidDampR[w] ?? 1;
        const ownW = owner[w] ?? 0;
        const ownIsPalm = ownW === handLBoneId || ownW === handRBoneId;
        const ownIsDistal = boneIsDistalPhalanx[ownW] === 1;
        let rSum = 0;
        for (let j = 0; j < activeCols; j += 1) {
          const fgJ = boneFingerGroup[j] ?? 0;
          if (fgW > 0 && fgJ > 0 && fgJ !== fgW) {
            nextWeld[wBase + j] = 0;
            continue;
          }
          const isPalmJ = j === handLBoneId || j === handRBoneId;
          if ((ownIsPalm && boneIsDistalPhalanx[j]) || (ownIsDistal && isPalmJ)) {
            nextWeld[wBase + j] = 0;
            continue;
          }
          const selfW = denseWeld[wBase + j] ?? 0;
          const avgW = (nextWeld[wBase + j] ?? 0) * invUsed;
          let alpha = 0.5;
          if (outerArmBoneMask[j] && dampAx > 0) {
            alpha *= 1 - dampAx;
          } else if (clavicleBoneMask[j] && dampClav > 0) {
            alpha *= 1 - dampClav;
          }
          if (headCore) {
            if (torsoBoneMask[j] || clavicleBoneMask[j]) alpha = 0;
            else if (neckBoneMask[j]) alpha = 0.12;
          }
          let val = (1 - alpha) * selfW + alpha * avgW;
          if (legLBoneMask[j]) val *= lFactor;
          else if (legRBoneMask[j]) val *= rFactor;
          if (clavLBoneMask[j]) val *= cLFactor;
          else if (clavRBoneMask[j]) val *= cRFactor;
          nextWeld[wBase + j] = val;
          rSum += val;
        }
        const invR = rSum > 1e-12 ? 1 / rSum : 1;
        for (let j = 0; j < activeCols; j += 1) {
          nextWeld[wBase + j] = (nextWeld[wBase + j] ?? 0) * invR;
        }
      }
      denseWeld.set(nextWeld);
    }
  }

  const sparseWeld = denseToTop4Sparse(denseWeld, wCount, nBones, 0.01);
  const outIdx = new Int32Array(nVerts * 4);
  const outW = new Float32Array(nVerts * 4);
  const v2w = cached.vertToWeld;
  for (let v = 0; v < nVerts; v += 1) {
    const w = v2w[v] ?? 0;
    const sOff = w * 4;
    const dOff = v * 4;
    outIdx[dOff] = sparseWeld.indices[sOff] ?? 0;
    outIdx[dOff + 1] = sparseWeld.indices[sOff + 1] ?? 0;
    outIdx[dOff + 2] = sparseWeld.indices[sOff + 2] ?? 0;
    outIdx[dOff + 3] = sparseWeld.indices[sOff + 3] ?? 0;
    outW[dOff] = sparseWeld.weights[sOff] ?? 0;
    outW[dOff + 1] = sparseWeld.weights[sOff + 1] ?? 0;
    outW[dOff + 2] = sparseWeld.weights[sOff + 2] ?? 0;
    outW[dOff + 3] = sparseWeld.weights[sOff + 3] ?? 0;
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    weights: { vertexCount: nVerts, maxInfluences: 4, indices: outIdx, weights: outW },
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
  options?: { boneId?: number; iterations?: number; alpha?: number; boneCount?: number },
): EditorSkinWeights {
  const nVerts = skin.vertexCount;
  let maxIdx = 0;
  for (let i = 0; i < skin.indices.length; i += 1) {
    const b = skin.indices[i] ?? 0;
    if (b > maxIdx) maxIdx = b;
  }
  const nBones = Math.max(options?.boneCount ?? 22, maxIdx + 1);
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
  rootOffset?: Vec3,
  options?: { lockGroundToRestMinY?: boolean; clampFloorToRestMinY?: boolean; dqsBlend?: number },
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
      posVec.set(
        b.head[0] + (rootOffset?.[0] ?? 0),
        b.head[1] + (rootOffset?.[1] ?? 0),
        b.head[2] + (rootOffset?.[2] ?? 0),
      );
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

  // Hybrid Volume-Preserving Skinning: defaults to pure LBS (dqsBlend=0) for 1:1 GLB parity,
  // with optional Dual-Quaternion blending (e.g. dqsBlend=0.30) when Preserve Volume is enabled
  const dqsW = Math.min(1, Math.max(0, options?.dqsBlend ?? 0));
  const lbsW = 1 - dqsW;
  const dqReal = new Float64Array(dqsW > 1e-6 ? nBones * 4 : 0);
  const dqDual = new Float64Array(dqsW > 1e-6 ? nBones * 4 : 0);
  const dqRotQ = new THREE.Quaternion();
  if (dqsW > 1e-6) {
    for (let b = 0; b < nBones; b += 1) {
      const sMat = skinMats[b];
      if (!sMat) {
        dqReal[b * 4 + 3] = 1;
        continue;
      }
      dqRotQ.setFromRotationMatrix(sMat);
      const drx = dqRotQ.x;
      const dry = dqRotQ.y;
      const drz = dqRotQ.z;
      const drw = dqRotQ.w;
      const e = sMat.elements;
      const tx = e[12] ?? 0;
      const ty = e[13] ?? 0;
      const tz = e[14] ?? 0;

      dqReal[b * 4] = drx;
      dqReal[b * 4 + 1] = dry;
      dqReal[b * 4 + 2] = drz;
      dqReal[b * 4 + 3] = drw;
      dqDual[b * 4] = 0.5 * (tx * drw + ty * drz - tz * dry);
      dqDual[b * 4 + 1] = 0.5 * (-tx * drz + ty * drw + tz * drx);
      dqDual[b * 4 + 2] = 0.5 * (tx * dry - ty * drx + tz * drw);
      dqDual[b * 4 + 3] = 0.5 * (-tx * drx - ty * dry - tz * drz);
    }
  }

  const deformed = new Float32Array(cached.vertexCount * 3);
  for (let v = 0; v < cached.vertexCount; v += 1) {
    const rx = cached.restPositions[v * 3] ?? 0;
    const ry = cached.restPositions[v * 3 + 1] ?? 0;
    const rz = cached.restPositions[v * 3 + 2] ?? 0;

    let ox = 0;
    let oy = 0;
    let oz = 0;
    let totalW = 0;
    let activeCount = 0;

    let brx = 0;
    let bry = 0;
    let brz = 0;
    let brw = 0;
    let bdx = 0;
    let bdy = 0;
    let bdz = 0;
    let bdw = 0;
    let hasRef = false;
    let refX = 0;
    let refY = 0;
    let refZ = 0;
    let refW = 1;

    for (let k = 0; k < 4; k += 1) {
      const w = skin.weights[v * 4 + k] ?? 0;
      if (w <= 0) continue;
      const bIdx = skin.indices[v * 4 + k] ?? -1;
      if (bIdx < 0 || bIdx >= nBones) continue;
      const sMat = skinMats[bIdx];
      if (!sMat) continue;
      activeCount += 1;

      const e = sMat.elements;
      ox += w * ((e[0] ?? 1) * rx + (e[4] ?? 0) * ry + (e[8] ?? 0) * rz + (e[12] ?? 0));
      oy += w * ((e[1] ?? 0) * rx + (e[5] ?? 1) * ry + (e[9] ?? 0) * rz + (e[13] ?? 0));
      oz += w * ((e[2] ?? 0) * rx + (e[6] ?? 0) * ry + (e[10] ?? 1) * rz + (e[14] ?? 0));
      totalW += w;

      if (dqsW > 1e-6) {
        const off = bIdx * 4;
        const qrx = dqReal[off] ?? 0;
        const qry = dqReal[off + 1] ?? 0;
        const qrz = dqReal[off + 2] ?? 0;
        const qrw = dqReal[off + 3] ?? 1;
        let signW = w;
        if (!hasRef) {
          hasRef = true;
          refX = qrx;
          refY = qry;
          refZ = qrz;
          refW = qrw;
        } else if (qrx * refX + qry * refY + qrz * refZ + qrw * refW < 0) {
          signW = -w;
        }
        brx += signW * qrx;
        bry += signW * qry;
        brz += signW * qrz;
        brw += signW * qrw;
        bdx += signW * (dqDual[off] ?? 0);
        bdy += signW * (dqDual[off + 1] ?? 0);
        bdz += signW * (dqDual[off + 2] ?? 0);
        bdw += signW * (dqDual[off + 3] ?? 0);
      }
    }

    if (totalW <= 1e-8) {
      deformed[v * 3] = rx;
      deformed[v * 3 + 1] = ry;
      deformed[v * 3 + 2] = rz;
    } else if (activeCount <= 1 || dqsW <= 1e-6) {
      deformed[v * 3] = ox;
      deformed[v * 3 + 1] = oy;
      deformed[v * 3 + 2] = oz;
    } else {
      const dqNorm = Math.hypot(brx, bry, brz, brw);
      if (dqNorm <= 1e-12) {
        deformed[v * 3] = ox;
        deformed[v * 3 + 1] = oy;
        deformed[v * 3 + 2] = oz;
      } else {
        const inv = 1 / dqNorm;
        const x = brx * inv;
        const y = bry * inv;
        const z = brz * inv;
        const w = brw * inv;
        const ux = bdx * inv;
        const uy = bdy * inv;
        const uz = bdz * inv;
        const uw = bdw * inv;
        const tx = 2 * (-uw * x + ux * w - uy * z + uz * y);
        const ty = 2 * (-uw * y + ux * z + uy * w - uz * x);
        const tz = 2 * (-uw * z - ux * y + uy * x + uz * w);
        const cx0 = 2 * (y * rz - z * ry);
        const cy0 = 2 * (z * rx - x * rz);
        const cz0 = 2 * (x * ry - y * rx);
        const dx = rx + w * cx0 + (y * cz0 - z * cy0) + tx;
        const dy = ry + w * cy0 + (z * cx0 - x * cz0) + ty;
        const dz = rz + w * cz0 + (x * cy0 - y * cx0) + tz;
        deformed[v * 3] = lbsW * ox + dqsW * dx;
        deformed[v * 3 + 1] = lbsW * oy + dqsW * dy;
        deformed[v * 3 + 2] = lbsW * oz + dqsW * dz;
      }
    }
  }

  if ((options?.lockGroundToRestMinY || options?.clampFloorToRestMinY) && cached.vertexCount > 0) {
    let minDeformedY = Infinity;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const py = deformed[v * 3 + 1] ?? 0;
      if (py < minDeformedY) minDeformedY = py;
    }
    if (Number.isFinite(minDeformedY)) {
      const dy = cached.bboxMin[1] - minDeformedY;
      const shouldShift = options?.lockGroundToRestMinY ? Math.abs(dy) > 1e-6 : dy > 1e-6;
      if (shouldShift) {
        for (let v = 0; v < cached.vertexCount; v += 1) {
          deformed[v * 3 + 1] = (deformed[v * 3 + 1] ?? 0) + dy;
        }
        for (let b = 0; b < nBones; b += 1) {
          const ph = posedHeads[b];
          const pt = posedTails[b];
          if (ph) ph[1] += dy;
          if (pt) pt[1] += dy;
        }
      }
    }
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

export interface TiptoeDetectionResult {
  isTiptoe: boolean;
  pitchDegL: number;
  pitchDegR: number;
  maxPitchDeg: number;
}

export interface FlattenTiptoeBakeResult {
  object: THREE.Object3D;
  markers: RigMarkerSet;
  baked: boolean;
  appliedRollDegL: number;
  appliedRollDegR: number;
  appliedToeCounterDegL: number;
  appliedToeCounterDegR: number;
}

function clamp01Smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - edge0) / Math.max(edge1 - edge0, 1e-6)));
  return t * t * (3 - 2 * t);
}

interface RigidDualQuat {
  qr: [number, number, number, number];
  qd: [number, number, number, number];
}

function matrixToRigidDualQuat(mat: THREE.Matrix4): RigidDualQuat {
  const q = new THREE.Quaternion().setFromRotationMatrix(mat);
  const rx = q.x;
  const ry = q.y;
  const rz = q.z;
  const rw = q.w;
  const e = mat.elements;
  const tx = e[12] ?? 0;
  const ty = e[13] ?? 0;
  const tz = e[14] ?? 0;
  return {
    qr: [rx, ry, rz, rw],
    qd: [
      0.5 * (tx * rw + ty * rz - tz * ry),
      0.5 * (-tx * rz + ty * rw + tz * rx),
      0.5 * (tx * ry - ty * rx + tz * rw),
      0.5 * (-tx * rx - ty * ry - tz * rz),
    ],
  };
}

function evalThreeDualQuatSkin(
  vx: number,
  vy: number,
  vz: number,
  dqs: readonly [RigidDualQuat, RigidDualQuat, RigidDualQuat],
  weights: readonly [number, number, number],
): Vec3 {
  let brx = 0;
  let bry = 0;
  let brz = 0;
  let brw = 0;
  let bdx = 0;
  let bdy = 0;
  let bdz = 0;
  let bdw = 0;
  let hasRef = false;
  let refX = 0;
  let refY = 0;
  let refZ = 0;
  let refW = 1;

  for (let k = 0; k < 3; k += 1) {
    const w = weights[k] ?? 0;
    if (w <= 1e-8) continue;
    const dq = dqs[k];
    if (!dq) continue;
    const [qrx, qry, qrz, qrw] = dq.qr;
    const [qdx, qdy, qdz, qdw] = dq.qd;
    let signW = w;
    if (!hasRef) {
      hasRef = true;
      refX = qrx;
      refY = qry;
      refZ = qrz;
      refW = qrw;
    } else if (qrx * refX + qry * refY + qrz * refZ + qrw * refW < 0) {
      signW = -w;
    }
    brx += signW * qrx;
    bry += signW * qry;
    brz += signW * qrz;
    brw += signW * qrw;
    bdx += signW * qdx;
    bdy += signW * qdy;
    bdz += signW * qdz;
    bdw += signW * qdw;
  }

  const dqNorm = Math.hypot(brx, bry, brz, brw);
  if (dqNorm <= 1e-12) return [vx, vy, vz];
  const inv = 1 / dqNorm;
  const x = brx * inv;
  const y = bry * inv;
  const z = brz * inv;
  const w = brw * inv;
  const ux = bdx * inv;
  const uy = bdy * inv;
  const uz = bdz * inv;
  const uw = bdw * inv;
  const tx = 2 * (-uw * x + ux * w - uy * z + uz * y);
  const ty = 2 * (-uw * y + ux * z + uy * w - uz * x);
  const tz = 2 * (-uw * z - ux * y + uy * x + uz * w);
  const cx0 = 2 * (y * vz - z * vy);
  const cy0 = 2 * (z * vx - x * vz);
  const cz0 = 2 * (x * vy - y * vx);
  return [
    vx + w * cx0 + (y * cz0 - z * cy0) + tx,
    vy + w * cy0 + (z * cx0 - x * cz0) + ty,
    vz + w * cz0 + (x * cy0 - y * cx0) + tz,
  ];
}

function buildFootRollPairMatrices(
  pAnk: Vec3,
  pBall: Vec3,
  bodyDropY: number,
  rollDeg: number,
  rawToePitchDeg: number,
  rollFactor: number,
): { footMat: THREE.Matrix4; toeMat: THREE.Matrix4; netToeCounterDeg: number } {
  const rxFoot = new THREE.Matrix4().makeRotationX(-THREE.MathUtils.degToRad(rollDeg));
  const footMat = new THREE.Matrix4()
    .makeTranslation(pAnk[0], pAnk[1] + bodyDropY, pAnk[2])
    .multiply(rxFoot)
    .multiply(new THREE.Matrix4().makeTranslation(-pAnk[0], -pAnk[1], -pAnk[2]));
  const pBallPrime = new THREE.Vector3(pBall[0], pBall[1], pBall[2]).applyMatrix4(footMat);
  const clampedRawToe = Math.min(28, Math.max(-20, rawToePitchDeg)) * rollFactor;
  const rxToe = new THREE.Matrix4().makeRotationX(-THREE.MathUtils.degToRad(clampedRawToe));
  const toeMat = new THREE.Matrix4()
    .makeTranslation(pBallPrime.x, pBallPrime.y, pBallPrime.z)
    .multiply(rxToe)
    .multiply(new THREE.Matrix4().makeTranslation(-pBall[0], -pBall[1], -pBall[2]));
  const netToeCounterDeg = Math.min(65, Math.max(0, rollDeg - clampedRawToe));
  return { footMat, toeMat, netToeCounterDeg };
}

/**
 * Inspect planted/arched sole pitch on left and right feet to detect sculpted tiptoe poses.
 */
export function detectTiptoeFootPitch(
  rootObject: THREE.Object3D,
  markers?: RigMarkerSet,
): TiptoeDetectionResult {
  const cloud = sampleWorldVertices(rootObject);
  if (!cloud || cloud.count === 0) {
    return { isTiptoe: false, pitchDegL: 0, pitchDegR: 0, maxPitchDeg: 0 };
  }
  const m = markers ?? estimateInitialRigMarkers(rootObject);
  const minY = cloud.minY;
  const h = Math.max(cloud.maxY - minY, 0.2);
  const cx = 0.5 * (m.groin[0] + m.chin[0]);
  const geoL = measureFootGeometryFromCloud(cloud, cx, minY, h, m.ankle_L, 1);
  const geoR = measureFootGeometryFromCloud(cloud, cx, minY, h, m.ankle_R, -1);
  const maxPitchDeg = Math.max(geoL.footSolePitchDeg, geoR.footSolePitchDeg);
  return {
    isTiptoe: maxPitchDeg >= 8,
    pitchDegL: geoL.footSolePitchDeg,
    pitchDegR: geoR.footSolePitchDeg,
    maxPitchDeg,
  };
}

/**
 * Rigify-style reverse foot-roll deformation: rolls elevated heels down around the ankle/ball pivots,
 * keeps toes flat on the floor, relaxes ankle/ball creases with Dual-Quaternion Skinning, and permanently
 * bakes the flattened pose into a cloned mesh & updated marker set.
 */
export function bakeFlattenTiptoePose(
  sourceObject: THREE.Object3D,
  markers: RigMarkerSet,
  options?: { rollFactor?: number; minPitchDeg?: number },
): FlattenTiptoeBakeResult {
  const rollFactor = options?.rollFactor ?? 1;
  const minPitchDeg = options?.minPitchDeg ?? 8;
  const cloned = cloneThreeObject(sourceObject);
  cloned.updateMatrixWorld(true);

  const cloud = sampleWorldVertices(cloned);
  const cached = buildCachedRigMesh(cloned);
  if (!cloud || cloud.count === 0 || cached.vertexCount === 0) {
    return {
      object: sourceObject,
      markers,
      baked: false,
      appliedRollDegL: 0,
      appliedRollDegR: 0,
      appliedToeCounterDegL: 0,
      appliedToeCounterDegR: 0,
    };
  }

  const minY = cloud.minY;
  const h = Math.max(cloud.maxY - minY, 0.2);
  const cx = 0.5 * (markers.groin[0] + markers.chin[0]);
  const geoL = measureFootGeometryFromCloud(cloud, cx, minY, h, markers.ankle_L, 1);
  const geoR = measureFootGeometryFromCloud(cloud, cx, minY, h, markers.ankle_R, -1);
  const rollL = geoL.footSolePitchDeg * rollFactor;
  const rollR = geoR.footSolePitchDeg * rollFactor;

  if (Math.max(rollL, rollR) < minPitchDeg) {
    return {
      object: sourceObject,
      markers,
      baked: false,
      appliedRollDegL: 0,
      appliedRollDegR: 0,
      appliedToeCounterDegL: 0,
      appliedToeCounterDegR: 0,
    };
  }

  const pAnkL = markers.ankle_L;
  const pAnkR = markers.ankle_R;
  const pBallL: Vec3 = [pAnkL[0], geoL.ballSoleY, geoL.ballZ];
  const pBallR: Vec3 = [pAnkR[0], geoR.ballSoleY, geoR.ballZ];

  const computeAnkleDrop = (pAnk: Vec3, pBall: Vec3, rollDeg: number): number => {
    if (rollDeg < 1e-3) return 0;
    const rel = new THREE.Vector3(pAnk[0] - pBall[0], pAnk[1] - pBall[1], pAnk[2] - pBall[2]);
    rel.applyAxisAngle(new THREE.Vector3(1, 0, 0), -THREE.MathUtils.degToRad(rollDeg));
    return pBall[1] + rel.y - pAnk[1];
  };
  const dyAnkleL = computeAnkleDrop(pAnkL, pBallL, rollL);
  const dyAnkleR = computeAnkleDrop(pAnkR, pBallR, rollR);
  const bodyDropY =
    rollL >= 4 && rollR >= 4
      ? 0.5 * (dyAnkleL + dyAnkleR)
      : rollL >= rollR
        ? dyAnkleL
        : dyAnkleR;

  const bodyMat = new THREE.Matrix4().makeTranslation(0, bodyDropY, 0);
  const pairL = buildFootRollPairMatrices(
    pAnkL,
    pBallL,
    bodyDropY,
    rollL,
    geoL.rawToePitchDeg,
    rollFactor,
  );
  const pairR = buildFootRollPairMatrices(
    pAnkR,
    pBallR,
    bodyDropY,
    rollR,
    geoR.rawToePitchDeg,
    rollFactor,
  );

  const dqBody = matrixToRigidDualQuat(bodyMat);
  const dqsL: readonly [RigidDualQuat, RigidDualQuat, RigidDualQuat] = [
    dqBody,
    matrixToRigidDualQuat(pairL.footMat),
    matrixToRigidDualQuat(pairL.toeMat),
  ];
  const dqsR: readonly [RigidDualQuat, RigidDualQuat, RigidDualQuat] = [
    dqBody,
    matrixToRigidDualQuat(pairR.footMat),
    matrixToRigidDualQuat(pairR.toeMat),
  ];

  // Tilted ~32 deg ankle transition plane keeps entire rear calcaneus heel inside foot weight
  const nAnkY = Math.cos(THREE.MathUtils.degToRad(32));
  const nAnkZ = -Math.sin(THREE.MathUtils.degToRad(32));

  const wCount = cached.weldedVertexCount;
  const wPos = cached.weldPositions;
  const weldCur = new Float32Array(wCount * 3);
  const creaseMask = new Float32Array(wCount);

  for (let w = 0; w < wCount; w += 1) {
    const vx = wPos[w * 3] ?? 0;
    const vy = wPos[w * 3 + 1] ?? 0;
    const vz = wPos[w * 3 + 2] ?? 0;
    const isL = vx >= cx;
    const pAnk = isL ? pAnkL : pAnkR;
    const pBall = isL ? pBallL : pBallR;
    const dqs = isL ? dqsL : dqsR;

    let footMask = 0;
    if (vy <= pAnk[1] + 0.06 * h && Math.abs(vx - pAnk[0]) <= 0.14 * h) {
      const sAnk = (vy - pAnk[1]) * nAnkY + (vz - pAnk[2]) * nAnkZ;
      footMask = 1 - clamp01Smoothstep(-0.022 * h, 0.026 * h, sAnk);
    }
    const toeFrac =
      vy <= pAnk[1] + 0.01 * h
        ? clamp01Smoothstep(pBall[2] - 0.012 * h, pBall[2] + 0.016 * h, vz)
        : 0;
    const wBody = 1 - footMask;
    const wFoot = footMask * (1 - toeFrac);
    const wToe = footMask * toeFrac;
    creaseMask[w] = Math.min(1, 4 * wBody * wFoot + 3 * wFoot * wToe);

    const [dx, dy, dz] = evalThreeDualQuatSkin(vx, vy, vz, dqs, [wBody, wFoot, wToe]);
    weldCur[w * 3] = dx;
    weldCur[w * 3 + 1] = dy;
    weldCur[w * 3 + 2] = dz;
  }

  // Localized 2-pass neighbor relaxation strictly over ankle/ball crease bands
  if (cached.edgeSrc.length > 0 && wCount > 0) {
    const adjSets = Array.from({ length: wCount }, () => new Set<number>());
    const v2w = cached.vertToWeld;
    for (let e = 0; e < cached.edgeSrc.length; e += 1) {
      const wa = v2w[cached.edgeSrc[e] ?? 0] ?? 0;
      const wb = v2w[cached.edgeDst[e] ?? 0] ?? 0;
      if (wa !== wb) {
        adjSets[wa]?.add(wb);
        adjSets[wb]?.add(wa);
      }
    }
    const adj = adjSets.map((s) => Array.from(s));
    const weldNext = new Float32Array(wCount * 3);
    for (let pass = 0; pass < 2; pass += 1) {
      weldNext.set(weldCur);
      for (let w = 0; w < wCount; w += 1) {
        const cm = creaseMask[w] ?? 0;
        const nbrs = adj[w];
        if (cm <= 1e-4 || !nbrs || nbrs.length === 0) continue;
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (const u of nbrs) {
          sx += weldCur[u * 3] ?? 0;
          sy += weldCur[u * 3 + 1] ?? 0;
          sz += weldCur[u * 3 + 2] ?? 0;
        }
        const invN = 1 / nbrs.length;
        const alpha = 0.32 * cm;
        weldNext[w * 3] = (1 - alpha) * (weldCur[w * 3] ?? 0) + alpha * (sx * invN);
        weldNext[w * 3 + 1] = (1 - alpha) * (weldCur[w * 3 + 1] ?? 0) + alpha * (sy * invN);
        weldNext[w * 3 + 2] = (1 - alpha) * (weldCur[w * 3 + 2] ?? 0) + alpha * (sz * invN);
      }
      weldCur.set(weldNext);
    }
  }

  // Floor snap flattened pose cleanly onto y = 0
  let newMinY = Infinity;
  for (let w = 0; w < wCount; w += 1) {
    const wy = weldCur[w * 3 + 1] ?? 0;
    if (wy < newMinY) newMinY = wy;
  }
  const floorShift = Number.isFinite(newMinY) ? -newMinY : 0;
  if (Math.abs(floorShift) > 1e-7) {
    for (let w = 0; w < wCount; w += 1) {
      weldCur[w * 3 + 1] = (weldCur[w * 3 + 1] ?? 0) + floorShift;
    }
  }

  // Write deformed world vertices and recomputed smooth welded normals back into cloned mesh geometries
  const meshes: THREE.Mesh[] = [];
  cloned.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const posAttr = child.geometry.getAttribute("position");
      if (posAttr && posAttr.count > 0) {
        meshes.push(child);
      }
    }
  });

  const worldRenderPos = new Float32Array(cached.vertexCount * 3);
  const tmpV = new THREE.Vector3();
  const invWorld = new THREE.Matrix4();
  for (let mIdx = 0; mIdx < cached.slices.length; mIdx += 1) {
    const slice = cached.slices[mIdx];
    const mesh = meshes[mIdx];
    if (!slice || !mesh) continue;
    const posAttr = mesh.geometry.getAttribute("position");
    if (!posAttr) continue;
    invWorld.copy(mesh.matrixWorld).invert();
    for (let i = 0; i < slice.vertexCount; i += 1) {
      const gi = slice.vertexOffset + i;
      const w = cached.vertToWeld[gi] ?? 0;
      const wx = weldCur[w * 3] ?? 0;
      const wy = weldCur[w * 3 + 1] ?? 0;
      const wz = weldCur[w * 3 + 2] ?? 0;
      worldRenderPos[gi * 3] = wx;
      worldRenderPos[gi * 3 + 1] = wy;
      worldRenderPos[gi * 3 + 2] = wz;
      tmpV.set(wx, wy, wz).applyMatrix4(invWorld);
      posAttr.setXYZ(i, tmpV.x, tmpV.y, tmpV.z);
    }
    posAttr.needsUpdate = true;
    mesh.geometry.computeBoundingBox();
    mesh.geometry.computeBoundingSphere();
  }

  const worldNormals = new Float32Array(cached.vertexCount * 3);
  computeSmoothWeldedNormals(worldRenderPos, cached, worldNormals);
  const tmpN = new THREE.Vector3();
  const invNormalMat = new THREE.Matrix3();
  for (let mIdx = 0; mIdx < cached.slices.length; mIdx += 1) {
    const slice = cached.slices[mIdx];
    const mesh = meshes[mIdx];
    if (!slice || !mesh) continue;
    let normAttr = mesh.geometry.getAttribute("normal");
    if (!normAttr) {
      normAttr = new THREE.BufferAttribute(new Float32Array(slice.vertexCount * 3), 3);
      mesh.geometry.setAttribute("normal", normAttr);
    }
    invNormalMat.getNormalMatrix(mesh.matrixWorld).invert();
    for (let i = 0; i < slice.vertexCount; i += 1) {
      const gi = slice.vertexOffset + i;
      tmpN
        .set(
          worldNormals[gi * 3] ?? 0,
          worldNormals[gi * 3 + 1] ?? 0,
          worldNormals[gi * 3 + 2] ?? 1,
        )
        .applyMatrix3(invNormalMat)
        .normalize();
      normAttr.setXYZ(i, tmpN.x, tmpN.y, tmpN.z);
    }
    normAttr.needsUpdate = true;
  }

  const markerShiftY = bodyDropY + floorShift;
  const shiftVec = (v: Vec3): Vec3 => [v[0], v[1] + markerShiftY, v[2]];
  const nextMarkers: RigMarkerSet = {
    chin: shiftVec(markers.chin),
    groin: shiftVec(markers.groin),
    shoulder_L: shiftVec(markers.shoulder_L),
    shoulder_R: shiftVec(markers.shoulder_R),
    elbow_L: shiftVec(markers.elbow_L),
    elbow_R: shiftVec(markers.elbow_R),
    wrist_L: shiftVec(markers.wrist_L),
    wrist_R: shiftVec(markers.wrist_R),
    knee_L: shiftVec(markers.knee_L),
    knee_R: shiftVec(markers.knee_R),
    ankle_L: shiftVec(markers.ankle_L),
    ankle_R: shiftVec(markers.ankle_R),
  };

  return {
    object: cloned,
    markers: nextMarkers,
    baked: true,
    appliedRollDegL: rollL,
    appliedRollDegR: rollR,
    appliedToeCounterDegL: pairL.netToeCounterDeg,
    appliedToeCounterDegR: pairR.netToeCounterDeg,
  };
}
