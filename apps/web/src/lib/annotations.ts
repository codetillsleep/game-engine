import * as THREE from "three";

export type AnnotationMode = "landmarks" | "joints" | "weights" | "qa";
export type AnnotationMethod = "manual" | "mirrored" | "predicted";
export type QaVerdict = "pending" | "approved" | "needs_revision" | "rejected";

export interface LandmarkSpec {
  id: string;
  label: string;
  side: "center" | "left" | "right";
  mirrorId: string | null;
  defaultXyz: [number, number, number];
}

// Exact PRD Section 5.3 humanoid landmark identifiers.
export const CANONICAL_HUMANOID_LANDMARKS: LandmarkSpec[] = [
  { id: "head_top", label: "Head Top", side: "center", mirrorId: null, defaultXyz: [0, 1.76, 0.01] },
  { id: "chin", label: "Chin", side: "center", mirrorId: null, defaultXyz: [0, 1.50, 0.11] },
  { id: "neck_base", label: "Neck Base", side: "center", mirrorId: null, defaultXyz: [0, 1.45, 0.01] },
  { id: "chest", label: "Chest", side: "center", mirrorId: null, defaultXyz: [0, 1.32, 0.04] },
  { id: "mid_spine", label: "Mid Spine", side: "center", mirrorId: null, defaultXyz: [0, 1.10, 0.0] },
  { id: "pelvis", label: "Pelvis", side: "center", mirrorId: null, defaultXyz: [0, 0.92, 0.0] },
  { id: "shoulder_L", label: "Shoulder L", side: "left", mirrorId: "shoulder_R", defaultXyz: [0.20, 1.40, 0.0] },
  { id: "shoulder_R", label: "Shoulder R", side: "right", mirrorId: "shoulder_L", defaultXyz: [-0.20, 1.40, 0.0] },
  { id: "elbow_L", label: "Elbow L", side: "left", mirrorId: "elbow_R", defaultXyz: [0.46, 1.38, 0.0] },
  { id: "elbow_R", label: "Elbow R", side: "right", mirrorId: "elbow_L", defaultXyz: [-0.46, 1.38, 0.0] },
  { id: "wrist_L", label: "Wrist L", side: "left", mirrorId: "wrist_R", defaultXyz: [0.70, 1.35, 0.0] },
  { id: "wrist_R", label: "Wrist R", side: "right", mirrorId: "wrist_L", defaultXyz: [-0.70, 1.35, 0.0] },
  { id: "hand_tip_L", label: "Hand Tip L", side: "left", mirrorId: "hand_tip_R", defaultXyz: [0.78, 1.34, 0.0] },
  { id: "hand_tip_R", label: "Hand Tip R", side: "right", mirrorId: "hand_tip_L", defaultXyz: [-0.78, 1.34, 0.0] },
  { id: "hip_L", label: "Hip L", side: "left", mirrorId: "hip_R", defaultXyz: [0.11, 0.86, 0.0] },
  { id: "hip_R", label: "Hip R", side: "right", mirrorId: "hip_L", defaultXyz: [-0.11, 0.86, 0.0] },
  { id: "knee_L", label: "Knee L", side: "left", mirrorId: "knee_R", defaultXyz: [0.11, 0.46, 0.02] },
  { id: "knee_R", label: "Knee R", side: "right", mirrorId: "knee_L", defaultXyz: [-0.11, 0.46, 0.02] },
  { id: "ankle_L", label: "Ankle L", side: "left", mirrorId: "ankle_R", defaultXyz: [0.11, 0.06, 0.0] },
  { id: "ankle_R", label: "Ankle R", side: "right", mirrorId: "ankle_L", defaultXyz: [-0.11, 0.06, 0.0] },
  { id: "toe_L", label: "Toe L", side: "left", mirrorId: "toe_R", defaultXyz: [0.11, 0.01, 0.12] },
  { id: "toe_R", label: "Toe R", side: "right", mirrorId: "toe_L", defaultXyz: [-0.11, 0.01, 0.12] },
];

export const CANONICAL_JOINT_PARENTS: Array<{ id: string; parent: string | null }> = [
  { id: "pelvis", parent: null },
  { id: "mid_spine", parent: "pelvis" },
  { id: "chest", parent: "mid_spine" },
  { id: "neck_base", parent: "chest" },
  { id: "chin", parent: "neck_base" },
  { id: "head_top", parent: "chin" },
  { id: "shoulder_L", parent: "chest" },
  { id: "elbow_L", parent: "shoulder_L" },
  { id: "wrist_L", parent: "elbow_L" },
  { id: "hand_tip_L", parent: "wrist_L" },
  { id: "shoulder_R", parent: "chest" },
  { id: "elbow_R", parent: "shoulder_R" },
  { id: "wrist_R", parent: "elbow_R" },
  { id: "hand_tip_R", parent: "wrist_R" },
  { id: "hip_L", parent: "pelvis" },
  { id: "knee_L", parent: "hip_L" },
  { id: "ankle_L", parent: "knee_L" },
  { id: "toe_L", parent: "ankle_L" },
  { id: "hip_R", parent: "pelvis" },
  { id: "knee_R", parent: "hip_R" },
  { id: "ankle_R", parent: "knee_R" },
  { id: "toe_R", parent: "ankle_R" },
];

export interface LandmarkAnnotation {
  id: string;
  xyz: [number, number, number];
  confidence: number;
  method: AnnotationMethod;
}

export interface JointAnnotation {
  id: string;
  parent: string | null;
  head: [number, number, number];
  rollDeg: number;
}

export interface SkinWeightEntry {
  boneId: string;
  weight: number;
}

export interface QaReviewRecord {
  verdict: QaVerdict;
  reviewer: string;
  notes: string;
}

export interface AnnotationDocument {
  schema_version: string;
  assetName: string;
  landmarks: Record<string, LandmarkAnnotation>;
  joints: Record<string, JointAnnotation>;
  weights: Record<number, SkinWeightEntry[]>;
  qa: QaReviewRecord;
}

export interface QaCheckResult {
  passed: boolean;
  landmarkCoverage: string;
  maxSymmetryErrorM: number;
  jointCycleDetected: boolean;
  unnormalizedWeightVertices: number;
  issues: string[];
}

export function computeObjectBounds(root: THREE.Object3D): {
  min: [number, number, number];
  max: [number, number, number];
} {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
      obj.geometry.computeBoundingBox();
      if (obj.geometry.boundingBox) {
        box.union(obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld));
      }
    }
  });
  if (box.isEmpty()) {
    return { min: [-0.5, 0, -0.25], max: [0.5, 1.76, 0.25] };
  }
  return {
    min: [box.min.x, box.min.y, box.min.z],
    max: [box.max.x, box.max.y, box.max.z],
  };
}

export function createInitialAnnotationDocument(
  assetName = "Canonical Demo Humanoid",
  seedTemplate = false,
): AnnotationDocument {
  const landmarks: Record<string, LandmarkAnnotation> = {};
  const joints: Record<string, JointAnnotation> = {};

  if (seedTemplate) {
    for (const spec of CANONICAL_HUMANOID_LANDMARKS) {
      landmarks[spec.id] = {
        id: spec.id,
        xyz: [...spec.defaultXyz],
        confidence: 0.9,
        method: "predicted",
      };
    }
    for (const link of CANONICAL_JOINT_PARENTS) {
      const lm = landmarks[link.id];
      if (lm) {
        joints[link.id] = {
          id: link.id,
          parent: link.parent,
          head: [...lm.xyz],
          rollDeg: 0,
        };
      }
    }
  }

  return {
    schema_version: "1.0.0",
    assetName,
    landmarks,
    joints,
    weights: {},
    qa: { verdict: "pending", reviewer: "", notes: "" },
  };
}

export function seedLandmarksForBounds(
  assetName: string,
  bboxMin: [number, number, number],
  bboxMax: [number, number, number],
  existing?: AnnotationDocument,
): AnnotationDocument {
  const centerX = 0.5 * (bboxMin[0] + bboxMax[0]);
  const centerZ = 0.5 * (bboxMin[2] + bboxMax[2]);
  const halfW = Math.max(0.5 * (bboxMax[0] - bboxMin[0]), 0.1);
  const height = Math.max(bboxMax[1] - bboxMin[1], 0.2);
  const halfD = Math.max(0.5 * (bboxMax[2] - bboxMin[2]), 0.04);

  const landmarks: Record<string, LandmarkAnnotation> = {};
  const joints: Record<string, JointAnnotation> = {};

  for (const spec of CANONICAL_HUMANOID_LANDMARKS) {
    const tx = spec.defaultXyz[0] / 0.78;
    const ty = (spec.defaultXyz[1] - 0.01) / 1.75;
    const tz = spec.defaultXyz[2] / 0.12;
    const xyz: [number, number, number] = [
      Number((centerX + tx * halfW).toFixed(4)),
      Number((bboxMin[1] + ty * height).toFixed(4)),
      Number((centerZ + tz * halfD).toFixed(4)),
    ];
    landmarks[spec.id] = {
      id: spec.id,
      xyz,
      confidence: 0.9,
      method: "predicted",
    };
  }

  for (const link of CANONICAL_JOINT_PARENTS) {
    const lm = landmarks[link.id];
    if (lm) {
      joints[link.id] = {
        id: link.id,
        parent: link.parent,
        head: [...lm.xyz],
        rollDeg: existing?.joints[link.id]?.rollDeg ?? 0,
      };
    }
  }

  return {
    schema_version: existing?.schema_version ?? "1.0.0",
    assetName,
    landmarks,
    joints,
    weights: existing?.weights ?? {},
    qa: existing?.qa ?? { verdict: "pending", reviewer: "", notes: "" },
  };
}

export const MIXAMO_KEY_LANDMARK_IDS: readonly string[] = [
  "chin",
  "pelvis",
  "elbow_L",
  "elbow_R",
  "wrist_L",
  "wrist_R",
  "knee_L",
  "knee_R",
];

function roundXyz(xyz: [number, number, number]): [number, number, number] {
  return [
    Number(xyz[0].toFixed(4)),
    Number(xyz[1].toFixed(4)),
    Number(xyz[2].toFixed(4)),
  ];
}

export function syncJointsFromLandmarks(
  landmarks: Record<string, LandmarkAnnotation>,
  existingJoints: Record<string, JointAnnotation>,
): Record<string, JointAnnotation> {
  const next: Record<string, JointAnnotation> = { ...existingJoints };
  for (const link of CANONICAL_JOINT_PARENTS) {
    const lm = landmarks[link.id];
    if (lm) {
      next[link.id] = {
        id: link.id,
        parent: link.parent,
        head: [...lm.xyz],
        rollDeg: next[link.id]?.rollDeg ?? 0,
      };
    }
  }
  return next;
}

export function placeLandmarkWithSymmetry(
  doc: AnnotationDocument,
  landmarkId: string,
  xyz: [number, number, number],
  symmetryCenterX = 0,
  liveSymmetry = true,
): AnnotationDocument {
  const placed = roundXyz(xyz);
  const prevLm = doc.landmarks[landmarkId];
  const nextLandmarks: Record<string, LandmarkAnnotation> = {
    ...doc.landmarks,
    [landmarkId]: {
      id: landmarkId,
      xyz: placed,
      confidence: prevLm?.confidence ?? 0.95,
      method: "manual",
    },
  };

  if (liveSymmetry) {
    const spec = CANONICAL_HUMANOID_LANDMARKS.find((s) => s.id === landmarkId);
    if (spec?.mirrorId) {
      nextLandmarks[spec.mirrorId] = {
        id: spec.mirrorId,
        xyz: mirrorLandmarkPosition(placed, symmetryCenterX),
        confidence: nextLandmarks[landmarkId]?.confidence ?? 0.95,
        method: "mirrored",
      };
    }
  }

  return {
    ...doc,
    landmarks: nextLandmarks,
    joints: syncJointsFromLandmarks(nextLandmarks, doc.joints),
  };
}

export function deriveFullLandmarksFromKeyPins(
  doc: AnnotationDocument,
  bboxMin: [number, number, number],
  bboxMax: [number, number, number],
): AnnotationDocument {
  const seeded = seedLandmarksForBounds(doc.assetName, bboxMin, bboxMax, doc);
  const nextLandmarks: Record<string, LandmarkAnnotation> = { ...seeded.landmarks };

  // Preserve user-placed / mirrored landmarks on top of the bounds template
  for (const [id, lm] of Object.entries(doc.landmarks)) {
    nextLandmarks[id] = { ...lm, xyz: [...lm.xyz] };
  }

  const h = Math.max(bboxMax[1] - bboxMin[1], 0.2);
  const centerZ = 0.5 * (bboxMin[2] + bboxMax[2]);
  const isUserPlaced = (id: string): boolean => {
    const m = doc.landmarks[id]?.method;
    return m === "manual" || m === "mirrored";
  };

  const chin = nextLandmarks.chin?.xyz;
  const pelvis = nextLandmarks.pelvis?.xyz;
  const chest = nextLandmarks.chest?.xyz;

  if (chin) {
    if (!isUserPlaced("head_top")) {
      nextLandmarks.head_top = {
        id: "head_top",
        xyz: roundXyz([chin[0], bboxMax[1], centerZ]),
        confidence: 0.9,
        method: "predicted",
      };
    }
    if (!isUserPlaced("neck_base")) {
      nextLandmarks.neck_base = {
        id: "neck_base",
        xyz: roundXyz([
          chin[0],
          Math.max(bboxMin[1], chin[1] - 0.03 * h),
          chin[2] * 0.35 + centerZ * 0.65,
        ]),
        confidence: 0.9,
        method: "predicted",
      };
    }
  }

  if (pelvis && chest && !isUserPlaced("mid_spine")) {
    nextLandmarks.mid_spine = {
      id: "mid_spine",
      xyz: roundXyz([
        0.5 * (pelvis[0] + chest[0]),
        0.5 * (pelvis[1] + chest[1]),
        0.5 * (pelvis[2] + chest[2]),
      ]),
      confidence: 0.9,
      method: "predicted",
    };
  }

  const neckBase = nextLandmarks.neck_base?.xyz;
  for (const side of ["L", "R"] as const) {
    const elbow = nextLandmarks[`elbow_${side}`]?.xyz;
    const wrist = nextLandmarks[`wrist_${side}`]?.xyz;
    const knee = nextLandmarks[`knee_${side}`]?.xyz;

    if (elbow && neckBase && !isUserPlaced(`shoulder_${side}`)) {
      nextLandmarks[`shoulder_${side}`] = {
        id: `shoulder_${side}`,
        xyz: roundXyz([
          neckBase[0] + (elbow[0] - neckBase[0]) * 0.42,
          neckBase[1] * 0.55 + elbow[1] * 0.45,
          neckBase[2] + (elbow[2] - neckBase[2]) * 0.35,
        ]),
        confidence: 0.9,
        method: "predicted",
      };
    }
    if (elbow && wrist && !isUserPlaced(`hand_tip_${side}`)) {
      nextLandmarks[`hand_tip_${side}`] = {
        id: `hand_tip_${side}`,
        xyz: roundXyz([
          wrist[0] + (wrist[0] - elbow[0]) * 0.22,
          wrist[1] + (wrist[1] - elbow[1]) * 0.22,
          wrist[2] + (wrist[2] - elbow[2]) * 0.22,
        ]),
        confidence: 0.9,
        method: "predicted",
      };
    }
    if (knee && pelvis && !isUserPlaced(`hip_${side}`)) {
      nextLandmarks[`hip_${side}`] = {
        id: `hip_${side}`,
        xyz: roundXyz([knee[0], pelvis[1] - 0.035 * h, pelvis[2]]),
        confidence: 0.9,
        method: "predicted",
      };
    }
    if (knee && !isUserPlaced(`ankle_${side}`)) {
      nextLandmarks[`ankle_${side}`] = {
        id: `ankle_${side}`,
        xyz: roundXyz([knee[0], bboxMin[1] + 0.03 * h, knee[2]]),
        confidence: 0.9,
        method: "predicted",
      };
    }
    const ankle = nextLandmarks[`ankle_${side}`]?.xyz;
    if (ankle && !isUserPlaced(`toe_${side}`)) {
      nextLandmarks[`toe_${side}`] = {
        id: `toe_${side}`,
        xyz: roundXyz([ankle[0], bboxMin[1] + 0.005 * h, ankle[2] + 0.06 * h]),
        confidence: 0.9,
        method: "predicted",
      };
    }
  }

  return {
    ...doc,
    landmarks: nextLandmarks,
    joints: syncJointsFromLandmarks(nextLandmarks, doc.joints),
  };
}

export function mirrorLandmarkPosition(
  xyz: [number, number, number],
  symmetryCenterX = 0,
): [number, number, number] {
  const mirroredX =
    symmetryCenterX === 0
      ? -xyz[0]
      : Number((2 * symmetryCenterX - xyz[0]).toFixed(4));
  return [mirroredX, xyz[1], xyz[2]];
}

export function mirrorLeftToRight(
  landmarks: Record<string, LandmarkAnnotation>,
  symmetryCenterX = 0,
): Record<string, LandmarkAnnotation> {
  const next: Record<string, LandmarkAnnotation> = { ...landmarks };
  for (const spec of CANONICAL_HUMANOID_LANDMARKS) {
    if (spec.side !== "left" || !spec.mirrorId) continue;
    const src = next[spec.id];
    if (!src) continue;
    next[spec.mirrorId] = {
      id: spec.mirrorId,
      xyz: mirrorLandmarkPosition(src.xyz, symmetryCenterX),
      confidence: src.confidence,
      method: "mirrored",
    };
  }
  return next;
}

export function normalizeSkinWeights(
  entries: SkinWeightEntry[],
  maxInfluences = 4,
  pruneBelow = 0.01,
): SkinWeightEntry[] {
  const merged = new Map<string, number>();
  for (const item of entries) {
    if (item.weight <= 0 || !Number.isFinite(item.weight)) continue;
    merged.set(item.boneId, (merged.get(item.boneId) ?? 0) + item.weight);
  }

  const kept = Array.from(merged.entries())
    .map(([boneId, weight]) => ({ boneId, weight }))
    .filter((item) => item.weight >= pruneBelow)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, maxInfluences);

  if (kept.length === 0) return [];
  const total = kept.reduce((sum, item) => sum + item.weight, 0);
  if (total <= 1e-8) return [];
  return kept.map((item) => ({
    boneId: item.boneId,
    weight: Number((item.weight / total).toFixed(6)),
  }));
}

export function paintMeshWeights(
  root: THREE.Object3D,
  hitPoint: THREE.Vector3,
  radius: number,
  boneId: string,
  strength: number,
  existing: Record<number, SkinWeightEntry[]>,
): Record<number, SkinWeightEntry[]> {
  root.updateMatrixWorld(true);
  const next: Record<number, SkinWeightEntry[]> = { ...existing };
  const worldPos = new THREE.Vector3();
  const rSq = Math.max(radius * radius, 1e-6);
  let globalOffset = 0;

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !(obj.geometry instanceof THREE.BufferGeometry)) return;
    const pos = obj.geometry.getAttribute("position");
    if (!pos) return;
    for (let i = 0; i < pos.count; i += 1) {
      worldPos.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(obj.matrixWorld);
      const dSq = worldPos.distanceToSquared(hitPoint);
      if (dSq <= rSq) {
        const falloff = 1 - Math.sqrt(dSq) / radius;
        const delta = Math.max(0.02, strength * falloff);
        const vid = globalOffset + i;
        const curr = next[vid] ?? [];
        const updated = [...curr, { boneId, weight: delta }];
        next[vid] = normalizeSkinWeights(updated, 4, 0.01);
      }
    }
    globalOffset += pos.count;
  });

  return next;
}

export function runAnnotationQaChecks(
  doc: AnnotationDocument,
  symmetryCenterX = 0,
): QaCheckResult {
  const issues: string[] = [];
  const placedCount = CANONICAL_HUMANOID_LANDMARKS.filter((s) => Boolean(doc.landmarks[s.id])).length;
  const totalCount = CANONICAL_HUMANOID_LANDMARKS.length;
  if (placedCount < totalCount) {
    issues.push(`Placed ${placedCount}/${totalCount} canonical landmarks.`);
  }

  let maxSymmetryErrorM = 0;
  for (const spec of CANONICAL_HUMANOID_LANDMARKS) {
    if (spec.side !== "left" || !spec.mirrorId) continue;
    const left = doc.landmarks[spec.id];
    const right = doc.landmarks[spec.mirrorId];
    if (!left || !right) continue;
    const errX = Math.abs((left.xyz[0] - symmetryCenterX) + (right.xyz[0] - symmetryCenterX));
    const errY = Math.abs(left.xyz[1] - right.xyz[1]);
    const errZ = Math.abs(left.xyz[2] - right.xyz[2]);
    maxSymmetryErrorM = Math.max(maxSymmetryErrorM, errX, errY, errZ);
  }
  if (maxSymmetryErrorM > 0.05) {
    issues.push(`Bilateral symmetry error ${maxSymmetryErrorM.toFixed(3)} m exceeds 0.050 m.`);
  }

  // Joint cycle check
  let jointCycleDetected = false;
  for (const jid of Object.keys(doc.joints)) {
    const seen = new Set<string>();
    let curr: string | null = jid;
    while (curr !== null) {
      if (seen.has(curr)) {
        jointCycleDetected = true;
        break;
      }
      seen.add(curr);
      curr = doc.joints[curr]?.parent ?? null;
    }
    if (jointCycleDetected) break;
  }
  if (jointCycleDetected) {
    issues.push("Cycle detected in joint hierarchy.");
  }

  let unnormalized = 0;
  for (const entries of Object.values(doc.weights)) {
    if (entries.length === 0) continue;
    const sum = entries.reduce((acc, e) => acc + e.weight, 0);
    if (entries.length > 4 || Math.abs(sum - 1.0) > 1e-3 || entries.some((e) => e.weight < 0.01)) {
      unnormalized += 1;
    }
  }
  if (unnormalized > 0) {
    issues.push(`${unnormalized} vertex/vertices violate PRD 5.4 skin weight rules.`);
  }

  return {
    passed: issues.length === 0,
    landmarkCoverage: `${placedCount}/${totalCount}`,
    maxSymmetryErrorM,
    jointCycleDetected,
    unnormalizedWeightVertices: unnormalized,
    issues,
  };
}

export function serializeAnnotationDocument(doc: AnnotationDocument): string {
  return JSON.stringify(doc, null, 2);
}

export function parseAnnotationDocument(raw: string): AnnotationDocument {
  const parsed = JSON.parse(raw) as Partial<AnnotationDocument>;
  if (!parsed || typeof parsed !== "object" || typeof parsed.schema_version !== "string") {
    throw new Error("Invalid annotation JSON document.");
  }
  return {
    schema_version: parsed.schema_version,
    assetName: typeof parsed.assetName === "string" ? parsed.assetName : "Annotated Asset",
    landmarks: parsed.landmarks ?? {},
    joints: parsed.joints ?? {},
    weights: parsed.weights ?? {},
    qa: parsed.qa ?? { verdict: "pending", reviewer: "", notes: "" },
  };
}
