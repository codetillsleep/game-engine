import * as THREE from "three";

export type Vec3 = [number, number, number];
export type BoneSide = "C" | "L" | "R";
export type WeightMirrorDirection = "L_to_R" | "R_to_L";
export type FkPoseMap = Record<string, Vec3>;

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

export function fitInitialHCoreRig(rootObject: THREE.Object3D): EditorRig {
  rootObject.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rootObject);
  if (box.isEmpty()) {
    return {
      template: "H-Core",
      bones: HCORE_BONE_SPECS.map((s) => ({
        id: s.id,
        name: s.name,
        displayName: s.name,
        parent: s.parent,
        side: s.side,
        region: s.region,
        head: [...s.defaultHead],
        tail: [...s.defaultTail],
        rollDeg: 0,
        confidence: s.defaultConfidence,
      })),
    };
  }

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const scaleY = Math.max(size.y, 0.2) / 1.72;
  const scaleX = Math.max(size.x, 0.2) / 1.60;
  const scaleZ = Math.max(size.z, 0.12) / 0.26;
  const minY = box.min.y;

  const mapPt = (pt: Vec3): Vec3 => [
    center.x + pt[0] * scaleX,
    minY + pt[1] * scaleY,
    center.z + pt[2] * scaleZ,
  ];

  return {
    template: "H-Core",
    bones: HCORE_BONE_SPECS.map((s) => ({
      id: s.id,
      name: s.name,
      displayName: s.name,
      parent: s.parent,
      side: s.side,
      region: s.region,
      head: mapPt(s.defaultHead),
      tail: mapPt(s.defaultTail),
      rollDeg: 0,
      confidence: s.defaultConfidence,
    })),
  };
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

  // Link coincident seam vertices cleanly so smoothing bridges UV splits
  for (const group of posKeyToVerts.values()) {
    const g0 = group[0];
    if (group.length > 1 && g0 !== undefined) {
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
    slices,
  };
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
    }
  }

  const indices = new Int32Array(nVerts * 4);
  const weights = new Float32Array(nVerts * 4);
  const candOrder = new Array<number>(nBones);
  for (let j = 0; j < nBones; j += 1) candOrder[j] = j;

  for (let v = 0; v < nVerts; v += 1) {
    const base = v * nBones;
    candOrder.sort((a, b) => (dense[base + b] ?? 0) - (dense[base + a] ?? 0));
    let keptSum = 0;
    for (let k = 0; k < 4; k += 1) {
      const bId = candOrder[k] ?? 0;
      const wVal = dense[base + bId] ?? 0;
      const finalW = k === 0 || wVal >= 0.01 ? wVal : 0;
      indices[v * 4 + k] = bId;
      weights[v * 4 + k] = finalW;
      keptSum += finalW;
    }
    const invK = keptSum > 1e-12 ? 1 / keptSum : 1;
    for (let k = 0; k < 4; k += 1) {
      weights[v * 4 + k] = (weights[v * 4 + k] ?? 0) * invK;
    }
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    weights: { vertexCount: nVerts, maxInfluences: 4, indices, weights },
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
    }
  }

  const outIdx = new Int32Array(nVerts * 4);
  const outW = new Float32Array(nVerts * 4);
  const order = Array.from({ length: nBones }, (_, j) => j);
  for (let v = 0; v < nVerts; v += 1) {
    const base = v * nBones;
    order.sort((a, b) => (dense[base + b] ?? 0) - (dense[base + a] ?? 0));
    let s = 0;
    for (let k = 0; k < 4; k += 1) {
      const ordK = order[k] ?? 0;
      const wOrd = dense[base + ordK] ?? 0;
      outIdx[v * 4 + k] = ordK;
      outW[v * 4 + k] = wOrd;
      s += wOrd;
    }
    const inv = s > 1e-12 ? 1 / s : 1;
    for (let k = 0; k < 4; k += 1) outW[v * 4 + k] = (outW[v * 4 + k] ?? 0) * inv;
  }
  return normalizeRigWeights({ vertexCount: nVerts, maxInfluences: 4, indices: outIdx, weights: outW });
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
