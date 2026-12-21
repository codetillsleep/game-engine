import * as THREE from "three";
import { BVHLoader } from "three/examples/jsm/loaders/BVHLoader.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type {
  RawAnimationSample,
  RigAnimationClip,
  RigRestProfile,
} from "./rigAnimations";
import {
  type FkPoseMap,
  MIXAMO_65_BONE_SPECS,
  resolveCanonicalHCoreBoneName,
  type Vec3,
} from "./rigEditor";

export type RetargetGroundOverride = "auto" | "lock" | "clamp" | "free";

export interface MotionRetargetSettings {
  trimStart01: number; // [0 .. 0.95]
  trimEnd01: number; // [0.05 .. 1.0]
  loopBlendSec: number; // [0 .. 0.6]
  smoothStrength: number; // [0 .. 1] Gaussian quaternion + root denoising
  yawOffsetDeg: 0 | 90 | 180 | 270;
  clavicleAssist: boolean; // auto scapulo-humeral lift when source lacks clavicle motion
  groundMode: RetargetGroundOverride;
  hipHeightOffsetM: number; // [-0.25 .. 0.25]
}

export const DEFAULT_RETARGET_SETTINGS: MotionRetargetSettings = {
  trimStart01: 0,
  trimEnd01: 1,
  loopBlendSec: 0.15,
  smoothStrength: 0,
  yawOffsetDeg: 0,
  clavicleAssist: true,
  groundMode: "auto",
  hipHeightOffsetM: 0,
};

export interface SourceBoneDescriptor {
  rawName: string;
  defaultCanonical: string | null;
  activeCanonical: string | null;
}

export interface ImportedMotionSession {
  id: string;
  clip: RigAnimationClip;
  sourceFormat: "bvh" | "glb";
  sourceFileName: string;
  rawDurationSec: number;
  sampleFps: number;
  sourceBones: SourceBoneDescriptor[];
  mappedBoneNames: string[];
  unmappedSourceNames: string[];
  autoFacingYawDeg: number;
  isZUp: boolean;
  settings: MotionRetargetSettings;
  customBoneMap: Record<string, string>;
  warnings: string[];
  _sourceRoot: THREE.Object3D;
  _rawClip: THREE.AnimationClip;
  _rawNameMap?: Map<string, string>;
  _clipIndex?: number;
}

export interface RetargetedMotionResult {
  clips: RigAnimationClip[];
  sessions: ImportedMotionSession[];
  mappedBoneNames: string[];
  sourceFormat: "bvh" | "glb";
  sourceFileName: string;
  warnings: string[];
}

export const CANONICAL_RETARGET_BONE_OPTIONS: ReadonlyArray<{
  name: string;
  label: string;
  group: string;
}> = MIXAMO_65_BONE_SPECS.map((s) => ({
  name: s.name,
  label: s.name
    .replace(/^left_hand_/, "L ")
    .replace(/^right_hand_/, "R ")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase()),
  group: s.region,
}));

const CANONICAL_PARENT = new Map<string, string | null>();
const CANONICAL_BONE_ORDER: string[] = [];

{
  const childrenMap = new Map<string | null, string[]>();
  for (const spec of MIXAMO_65_BONE_SPECS) {
    CANONICAL_PARENT.set(spec.name, spec.parent);
    const list = childrenMap.get(spec.parent);
    if (list) list.push(spec.name);
    else childrenMap.set(spec.parent, [spec.name]);
  }
  const queue = [...(childrenMap.get(null) ?? [])];
  while (queue.length > 0) {
    const cur = queue.shift();
    if (!cur) continue;
    CANONICAL_BONE_ORDER.push(cur);
    const ch = childrenMap.get(cur);
    if (ch) queue.push(...ch);
  }
}

const LEFT_ARM_CHAIN = new Set([
  "upper_arm_L",
  "lower_arm_L",
  "hand_L",
  ...MIXAMO_65_BONE_SPECS.filter((s) => s.name.startsWith("left_hand_")).map((s) => s.name),
]);
const RIGHT_ARM_CHAIN = new Set([
  "upper_arm_R",
  "lower_arm_R",
  "hand_R",
  ...MIXAMO_65_BONE_SPECS.filter((s) => s.name.startsWith("right_hand_")).map((s) => s.name),
]);
const LEFT_LEG_CHAIN = new Set(["upper_leg_L", "lower_leg_L", "foot_L", "toe_L"]);
const RIGHT_LEG_CHAIN = new Set(["upper_leg_R", "lower_leg_R", "foot_R", "toe_R"]);

function clampDeg(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function smooth01(u: number): number {
  const c = Math.min(1, Math.max(0, u));
  return c * c * (3 - 2 * c);
}

function slugifyId(text: string): string {
  const s = text
    .trim()
    .toLowerCase()
    .replace(/\.(bvh|glb|gltf)\b/gi, "")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return s.length > 0 ? s : "motion";
}

function cleanDisplayTitle(fileName: string, clipName?: string): string {
  const base = fileName.replace(/\.(bvh|glb|gltf)\b/gi, "").replace(/[_-]+/g, " ").trim();
  const cName = clipName?.trim();
  if (
    cName &&
    cName.length > 0 &&
    cName.toLowerCase() !== "animation" &&
    cName.toLowerCase() !== "take 001"
  ) {
    return cName;
  }
  return base.length > 0 ? base : "Imported Motion";
}

function normalizeSettings(partial?: Partial<MotionRetargetSettings>): MotionRetargetSettings {
  const s = { ...DEFAULT_RETARGET_SETTINGS, ...(partial ?? {}) };
  let trimStart01 = Math.min(0.95, Math.max(0, Number.isFinite(s.trimStart01) ? s.trimStart01 : 0));
  let trimEnd01 = Math.min(1, Math.max(0.05, Number.isFinite(s.trimEnd01) ? s.trimEnd01 : 1));
  if (trimEnd01 - trimStart01 < 0.05) {
    if (trimStart01 <= 0.95) trimEnd01 = Math.min(1, trimStart01 + 0.05);
    else trimStart01 = Math.max(0, trimEnd01 - 0.05);
  }
  const yawRaw = ((Math.round((s.yawOffsetDeg ?? 0) / 90) * 90) % 360 + 360) % 360;
  const yawOffsetDeg = (yawRaw === 90 || yawRaw === 180 || yawRaw === 270 ? yawRaw : 0) as
    | 0
    | 90
    | 180
    | 270;
  return {
    trimStart01,
    trimEnd01,
    loopBlendSec: Math.min(0.6, Math.max(0, Number.isFinite(s.loopBlendSec) ? s.loopBlendSec : 0.15)),
    smoothStrength: Math.min(
      1,
      Math.max(0, Number.isFinite(s.smoothStrength) ? s.smoothStrength : 0),
    ),
    yawOffsetDeg,
    clavicleAssist: Boolean(s.clavicleAssist),
    groundMode:
      s.groundMode === "lock" || s.groundMode === "clamp" || s.groundMode === "free"
        ? s.groundMode
        : "auto",
    hipHeightOffsetM: Math.min(
      0.25,
      Math.max(-0.25, Number.isFinite(s.hipHeightOffsetM) ? s.hipHeightOffsetM : 0),
    ),
  };
}

function collectSourceBonesAndMapping(
  sourceRoot: THREE.Object3D,
  rawNameMap?: Map<string, string>,
  customBoneMap?: Record<string, string>,
): {
  mapped: Map<string, THREE.Object3D>;
  sourceBones: SourceBoneDescriptor[];
  unmappedSourceNames: string[];
} {
  const bones: THREE.Object3D[] = [];
  const otherNodes: THREE.Object3D[] = [];
  sourceRoot.traverse((node) => {
    if (node === sourceRoot) return;
    if (node instanceof THREE.Bone) bones.push(node);
    else if (!(node instanceof THREE.Mesh)) otherNodes.push(node);
  });

  const candidates = bones.length >= 4 ? bones : [...bones, ...otherNodes];
  const seenRaw = new Set<string>();
  const sourceBones: SourceBoneDescriptor[] = [];
  const mapped = new Map<string, THREE.Object3D>();
  const unmappedSourceNames: string[] = [];

  for (const node of candidates) {
    const rawName = rawNameMap?.get(node.name) ?? node.name;
    if (!rawName || rawName === "ENDSITE" || seenRaw.has(rawName)) continue;
    seenRaw.add(rawName);

    const defaultCanonical = resolveCanonicalHCoreBoneName(rawName);
    const hasOverride =
      customBoneMap !== undefined && Object.prototype.hasOwnProperty.call(customBoneMap, rawName);
    const chosen = hasOverride ? (customBoneMap[rawName] || null) : defaultCanonical;

    let activeCanonical: string | null = null;
    if (chosen && CANONICAL_PARENT.has(chosen) && !mapped.has(chosen)) {
      mapped.set(chosen, node);
      activeCanonical = chosen;
    } else if (!chosen) {
      unmappedSourceNames.push(rawName);
    }

    sourceBones.push({ rawName, defaultCanonical, activeCanonical });
  }

  return { mapped, sourceBones, unmappedSourceNames };
}

function detectBasisRotation(
  restPosRaw: Map<string, THREE.Vector3>,
  manualYawDeg: number,
): {
  basisQ: THREE.Quaternion;
  basisQInv: THREE.Quaternion;
  isZUp: boolean;
  autoFacingYawDeg: number;
} {
  const hips = restPosRaw.get("hips");
  const top =
    restPosRaw.get("head") ??
    restPosRaw.get("neck") ??
    restPosRaw.get("upper_chest") ??
    restPosRaw.get("chest") ??
    restPosRaw.get("spine");

  let isZUp = false;
  const basisUpQ = new THREE.Quaternion();
  if (hips && top) {
    const dy = top.y - hips.y;
    const dz = top.z - hips.z;
    if (Math.abs(dz) > Math.abs(dy) * 1.25 && dz > 0) {
      basisUpQ.setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
      isZUp = true;
    }
  }

  // Estimate horizontal facing direction from L->R limb axis after up-axis conversion
  const getUpPos = (name: string): THREE.Vector3 | null => {
    const p = restPosRaw.get(name);
    return p ? p.clone().applyQuaternion(basisUpQ) : null;
  };
  let autoFacingYawDeg = 0;
  const pairs: ReadonlyArray<[string, string]> = [
    ["upper_arm_L", "upper_arm_R"],
    ["upper_leg_L", "upper_leg_R"],
    ["shoulder_L", "shoulder_R"],
  ];
  for (const [lName, rName] of pairs) {
    const pl = getUpPos(lName);
    const pr = getUpPos(rName);
    if (!pl || !pr) continue;
    const lx = pl.x - pr.x;
    const lz = pl.z - pr.z;
    if (Math.hypot(lx, lz) < 1e-4) continue;
    // In right-handed +Y up, forward = left x up = (-lz, 0, lx)
    const fx = -lz;
    const fz = lx;
    const rawYawDeg = THREE.MathUtils.radToDeg(Math.atan2(fx, fz));
    const nearest90 = Math.round(rawYawDeg / 90) * 90;
    const err = Math.abs(rawYawDeg - nearest90);
    if (err <= 25) {
      autoFacingYawDeg = ((nearest90 % 360) + 360) % 360;
    }
    break;
  }

  const totalYawDeg = autoFacingYawDeg + manualYawDeg;
  const yawQ = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 1, 0),
    THREE.MathUtils.degToRad(-totalYawDeg),
  );
  const basisQ = yawQ.multiply(basisUpQ).normalize();
  return {
    basisQ,
    basisQInv: basisQ.clone().invert(),
    isZUp,
    autoFacingYawDeg,
  };
}

function gaussianSmoothQuatBuffer(
  buf: Float32Array,
  frameCount: number,
  strength: number,
): Float32Array {
  if (strength <= 1e-4 || frameCount < 3) return buf;
  const radius = Math.max(1, Math.round(strength * 4));
  const sigma = Math.max(0.6, strength * 2.2);
  const out = new Float32Array(buf.length);
  const kernel: number[] = [];
  for (let k = -radius; k <= radius; k += 1) {
    kernel.push(Math.exp(-(k * k) / (2 * sigma * sigma)));
  }

  for (let f = 0; f < frameCount; f += 1) {
    const refX = buf[f * 4] ?? 0;
    const refY = buf[f * 4 + 1] ?? 0;
    const refZ = buf[f * 4 + 2] ?? 0;
    const refW = buf[f * 4 + 3] ?? 1;
    let sx = 0;
    let sy = 0;
    let sz = 0;
    let sw = 0;
    let wSum = 0;
    for (let k = -radius; k <= radius; k += 1) {
      const idx = Math.min(frameCount - 1, Math.max(0, f + k));
      let qx = buf[idx * 4] ?? 0;
      let qy = buf[idx * 4 + 1] ?? 0;
      let qz = buf[idx * 4 + 2] ?? 0;
      let qw = buf[idx * 4 + 3] ?? 1;
      if (refX * qx + refY * qy + refZ * qz + refW * qw < 0) {
        qx = -qx;
        qy = -qy;
        qz = -qz;
        qw = -qw;
      }
      const w = kernel[k + radius] ?? 0;
      sx += qx * w;
      sy += qy * w;
      sz += qz * w;
      sw += qw * w;
      wSum += w;
    }
    const len = Math.hypot(sx, sy, sz, sw);
    const inv = len > 1e-12 ? 1 / len : 1 / Math.max(wSum, 1);
    out[f * 4] = sx * inv;
    out[f * 4 + 1] = sy * inv;
    out[f * 4 + 2] = sz * inv;
    out[f * 4 + 3] = sw * inv;
  }
  return out;
}

function gaussianSmoothVec3Buffer(
  buf: Float32Array,
  frameCount: number,
  strength: number,
): Float32Array {
  if (strength <= 1e-4 || frameCount < 3) return buf;
  const radius = Math.max(1, Math.round(strength * 4));
  const sigma = Math.max(0.6, strength * 2.2);
  const out = new Float32Array(buf.length);
  const kernel: number[] = [];
  for (let k = -radius; k <= radius; k += 1) {
    kernel.push(Math.exp(-(k * k) / (2 * sigma * sigma)));
  }

  for (let f = 0; f < frameCount; f += 1) {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    let wSum = 0;
    for (let k = -radius; k <= radius; k += 1) {
      const idx = Math.min(frameCount - 1, Math.max(0, f + k));
      const w = kernel[k + radius] ?? 0;
      sx += (buf[idx * 3] ?? 0) * w;
      sy += (buf[idx * 3 + 1] ?? 0) * w;
      sz += (buf[idx * 3 + 2] ?? 0) * w;
      wSum += w;
    }
    const inv = wSum > 1e-12 ? 1 / wSum : 1;
    out[f * 3] = sx * inv;
    out[f * 3 + 1] = sy * inv;
    out[f * 3 + 2] = sz * inv;
  }
  return out;
}

function buildMotionSessionInternal(
  sourceRoot: THREE.Object3D,
  rawClip: THREE.AnimationClip,
  options: {
    id: string;
    fileName: string;
    sourceFormat: "bvh" | "glb";
    rawNameMap?: Map<string, string>;
    sampleFps?: number;
    clipIndex?: number;
    settings?: Partial<MotionRetargetSettings>;
    customBoneMap?: Record<string, string>;
  },
): ImportedMotionSession {
  const warnings: string[] = [];
  if (!Number.isFinite(rawClip.duration) || rawClip.duration <= 1e-4) {
    throw new Error(`Animation clip '${rawClip.name || options.fileName}' has zero duration.`);
  }

  const settings = normalizeSettings(options.settings);
  const customBoneMap: Record<string, string> = { ...(options.customBoneMap ?? {}) };
  const { mapped, sourceBones, unmappedSourceNames } = collectSourceBonesAndMapping(
    sourceRoot,
    options.rawNameMap,
    customBoneMap,
  );
  if (mapped.size < 4) {
    const sampleStr = unmappedSourceNames.slice(0, 8).join(", ") || "(none)";
    throw new Error(
      `Could not map enough humanoid bones from '${options.fileName}' (mapped ${mapped.size}, need at least 4). Sample bone names: ${sampleStr}.`,
    );
  }

  // Ensure rest pose evaluation starts cleanly from frame-agnostic rest transform
  sourceRoot.updateMatrixWorld(true);
  const restPosRaw = new Map<string, THREE.Vector3>();
  const restQuatRaw = new Map<string, THREE.Quaternion>();
  for (const [canon, node] of mapped.entries()) {
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    node.getWorldPosition(p);
    node.getWorldQuaternion(q);
    restPosRaw.set(canon, p);
    restQuatRaw.set(canon, q);
  }

  const { basisQ, basisQInv, isZUp, autoFacingYawDeg } = detectBasisRotation(
    restPosRaw,
    settings.yawOffsetDeg,
  );
  if (isZUp) {
    warnings.push("Detected Z-up source skeleton; converted to Y-up canonical space.");
  }
  if (autoFacingYawDeg !== 0) {
    warnings.push(`Auto-aligned source facing by ${autoFacingYawDeg}° to +Z forward.`);
  }

  const restPosBasis = new Map<string, THREE.Vector3>();
  let minMappedY = Infinity;
  for (const [canon, p] of restPosRaw.entries()) {
    const pb = p.clone().applyQuaternion(basisQ);
    restPosBasis.set(canon, pb);
    if (pb.y < minMappedY) minMappedY = pb.y;
  }

  const computeArmElev = (side: "L" | "R"): number => {
    const ua = restPosBasis.get(`upper_arm_${side}`);
    const tip = restPosBasis.get(`lower_arm_${side}`) ?? restPosBasis.get(`hand_${side}`);
    if (!ua || !tip) return 0;
    const dx = tip.x - ua.x;
    const dy = tip.y - ua.y;
    return THREE.MathUtils.radToDeg(Math.atan2(dy, Math.max(Math.abs(dx), 0.15)));
  };
  const computeLegSplay = (side: "L" | "R"): number => {
    const ul = restPosBasis.get(`upper_leg_${side}`);
    const ll = restPosBasis.get(`lower_leg_${side}`) ?? restPosBasis.get(`foot_${side}`);
    if (!ul || !ll) return 0;
    const dx = side === "L" ? ll.x - ul.x : -(ll.x - ul.x);
    const dy = ll.y - ul.y;
    return THREE.MathUtils.radToDeg(Math.atan2(dx, Math.max(-dy, 0.25)));
  };

  const srcArmElevL = computeArmElev("L");
  const srcArmElevR = computeArmElev("R");
  const srcLegSplayL = computeLegSplay("L");
  const srcLegSplayR = computeLegSplay("R");

  const hipsRestBasis = restPosBasis.get("hips");
  const srcHipHeight =
    hipsRestBasis && Number.isFinite(minMappedY)
      ? Math.max(0.05, hipsRestBasis.y - minMappedY)
      : 0.95;
  const hipScale = 0.95 / srcHipHeight;

  const restQuatInv = new Map<string, THREE.Quaternion>();
  for (const [canon, q] of restQuatRaw.entries()) {
    restQuatInv.set(canon, q.clone().invert());
  }

  const sampleFps = options.sampleFps ?? 30;
  const rawFrameCount = Math.min(600, Math.max(2, Math.round(rawClip.duration * sampleFps) + 1));
  const mappedBoneNames = CANONICAL_BONE_ORDER.filter((b) => mapped.has(b));

  // Snapshot local transforms so repeated rebuilds always start from identical rest state
  const savedLocalPos = new Map<THREE.Object3D, THREE.Vector3>();
  const savedLocalQuat = new Map<THREE.Object3D, THREE.Quaternion>();
  sourceRoot.traverse((node) => {
    savedLocalPos.set(node, node.position.clone());
    savedLocalQuat.set(node, node.quaternion.clone());
  });

  const rawBoneQuats = new Map<string, Float32Array>();
  for (const bName of mappedBoneNames) {
    rawBoneQuats.set(bName, new Float32Array(rawFrameCount * 4));
  }
  const rawHipPos = new Float32Array(rawFrameCount * 3);

  const mixer = new THREE.AnimationMixer(sourceRoot);
  const action = mixer.clipAction(rawClip);
  action.setLoop(THREE.LoopOnce, 1);
  action.clampWhenFinished = true;
  action.play();

  const tmpPos = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpDeltaQ = new THREE.Quaternion();

  try {
    for (let f = 0; f < rawFrameCount; f += 1) {
      const t = (f / Math.max(1, rawFrameCount - 1)) * rawClip.duration;
      mixer.setTime(t);
      sourceRoot.updateMatrixWorld(true);

      for (const bName of mappedBoneNames) {
        const node = mapped.get(bName)!;
        const qRestInv = restQuatInv.get(bName)!;
        node.getWorldQuaternion(tmpQuat);
        tmpDeltaQ.copy(tmpQuat).multiply(qRestInv).premultiply(basisQ).multiply(basisQInv);
        tmpDeltaQ.normalize();

        const buf = rawBoneQuats.get(bName)!;
        let qx = tmpDeltaQ.x;
        let qy = tmpDeltaQ.y;
        let qz = tmpDeltaQ.z;
        let qw = tmpDeltaQ.w;
        if (f > 0) {
          const px = buf[(f - 1) * 4] ?? 0;
          const py = buf[(f - 1) * 4 + 1] ?? 0;
          const pz = buf[(f - 1) * 4 + 2] ?? 0;
          const pw = buf[(f - 1) * 4 + 3] ?? 1;
          if (px * qx + py * qy + pz * qz + pw * qw < 0) {
            qx = -qx;
            qy = -qy;
            qz = -qz;
            qw = -qw;
          }
        }
        buf[f * 4] = qx;
        buf[f * 4 + 1] = qy;
        buf[f * 4 + 2] = qz;
        buf[f * 4 + 3] = qw;
      }

      const hipsNode = mapped.get("hips");
      if (hipsNode && hipsRestBasis) {
        hipsNode.getWorldPosition(tmpPos);
        tmpPos.applyQuaternion(basisQ);
        rawHipPos[f * 3] = (tmpPos.x - hipsRestBasis.x) * hipScale;
        rawHipPos[f * 3 + 1] = (tmpPos.y - hipsRestBasis.y) * hipScale;
        rawHipPos[f * 3 + 2] = (tmpPos.z - hipsRestBasis.z) * hipScale;
      }
    }
  } finally {
    mixer.stopAllAction();
    mixer.uncacheRoot(sourceRoot);
    // Restore rest transforms so subsequent rebuilds never drift
    for (const [node, pos] of savedLocalPos.entries()) node.position.copy(pos);
    for (const [node, quat] of savedLocalQuat.entries()) node.quaternion.copy(quat);
    sourceRoot.updateMatrixWorld(true);
  }

  // Non-destructive Trim slice
  const startIdx = Math.min(rawFrameCount - 2, Math.max(0, Math.round(settings.trimStart01 * (rawFrameCount - 1))));
  const endIdx = Math.min(
    rawFrameCount - 1,
    Math.max(startIdx + 1, Math.round(settings.trimEnd01 * (rawFrameCount - 1))),
  );
  const frameCount = endIdx - startIdx + 1;

  const boneDeltaQuats = new Map<string, Float32Array>();
  for (const bName of mappedBoneNames) {
    const srcBuf = rawBoneQuats.get(bName)!;
    const sliced = srcBuf.slice(startIdx * 4, (endIdx + 1) * 4);
    boneDeltaQuats.set(
      bName,
      settings.smoothStrength > 0
        ? gaussianSmoothQuatBuffer(sliced, frameCount, settings.smoothStrength)
        : sliced,
    );
  }

  const slicedHip = rawHipPos.slice(startIdx * 3, (endIdx + 1) * 3);
  const smoothedHip =
    settings.smoothStrength > 0
      ? gaussianSmoothVec3Buffer(slicedHip, frameCount, settings.smoothStrength)
      : slicedHip;
  const hipDeltaPos = smoothedHip;

  // Re-center root X/Z to start cleanly at origin on trimmed frame 0 + apply user hipHeightOffsetM
  const startX = hipDeltaPos[0] ?? 0;
  const startZ = hipDeltaPos[2] ?? 0;
  let minY = Infinity;
  let maxY = -Infinity;
  let maxXZSpan = 0;
  for (let f = 0; f < frameCount; f += 1) {
    const cx = (hipDeltaPos[f * 3] ?? 0) - startX;
    const cy = (hipDeltaPos[f * 3 + 1] ?? 0) + settings.hipHeightOffsetM;
    const cz = (hipDeltaPos[f * 3 + 2] ?? 0) - startZ;
    hipDeltaPos[f * 3] = cx;
    hipDeltaPos[f * 3 + 1] = cy;
    hipDeltaPos[f * 3 + 2] = cz;
    if (cy < minY) minY = cy;
    if (cy > maxY) maxY = cy;
    maxXZSpan = Math.max(maxXZSpan, Math.hypot(cx, cz));
  }

  const hasNativeRootMotion = maxXZSpan > 0.05;

  // Seamless Loop Crossfade: blend tail frames smoothly toward frame 0
  if (settings.loopBlendSec > 0 && frameCount >= 4) {
    const maxBlend = Math.floor((frameCount - 1) / 3);
    const blendFrames = Math.min(maxBlend, Math.round(settings.loopBlendSec * sampleFps));
    if (blendFrames >= 1) {
      const qTail = new THREE.Quaternion();
      const qStart = new THREE.Quaternion();
      for (let k = 0; k < blendFrames; k += 1) {
        const fIdx = frameCount - blendFrames + k;
        const u = smooth01((k + 1) / blendFrames);
        for (const bName of mappedBoneNames) {
          const buf = boneDeltaQuats.get(bName)!;
          qStart.set(buf[0] ?? 0, buf[1] ?? 0, buf[2] ?? 0, buf[3] ?? 1);
          qTail.set(
            buf[fIdx * 4] ?? 0,
            buf[fIdx * 4 + 1] ?? 0,
            buf[fIdx * 4 + 2] ?? 0,
            buf[fIdx * 4 + 3] ?? 1,
          );
          if (qTail.dot(qStart) < 0) {
            qStart.set(-qStart.x, -qStart.y, -qStart.z, -qStart.w);
          }
          qTail.slerp(qStart, u).normalize();
          buf[fIdx * 4] = qTail.x;
          buf[fIdx * 4 + 1] = qTail.y;
          buf[fIdx * 4 + 2] = qTail.z;
          buf[fIdx * 4 + 3] = qTail.w;
        }
        const y0 = hipDeltaPos[1] ?? 0;
        hipDeltaPos[fIdx * 3 + 1] = (hipDeltaPos[fIdx * 3 + 1] ?? 0) * (1 - u) + y0 * u;
        if (!hasNativeRootMotion) {
          const x0 = hipDeltaPos[0] ?? 0;
          const z0 = hipDeltaPos[2] ?? 0;
          hipDeltaPos[fIdx * 3] = (hipDeltaPos[fIdx * 3] ?? 0) * (1 - u) + x0 * u;
          hipDeltaPos[fIdx * 3 + 2] = (hipDeltaPos[fIdx * 3 + 2] ?? 0) * (1 - u) + z0 * u;
        }
      }
    }
  }

  // Detect whether source clavicles actually animate (>3 deg max deflection)
  const isClavicleStatic = (side: "L" | "R"): boolean => {
    const buf = boneDeltaQuats.get(`shoulder_${side}`);
    if (!buf) return true;
    let maxDeg = 0;
    for (let f = 0; f < frameCount; f += 1) {
      const w = Math.min(1, Math.abs(buf[f * 4 + 3] ?? 1));
      const deg = THREE.MathUtils.radToDeg(2 * Math.acos(w));
      if (deg > maxDeg) maxDeg = deg;
    }
    return maxDeg < 3;
  };
  const staticClavL = isClavicleStatic("L");
  const staticClavR = isClavicleStatic("R");

  const verticalRange = Number.isFinite(minY) && Number.isFinite(maxY) ? maxY - minY : 0;
  const autoGroundMode: "lock" | "clamp" = verticalRange > 0.1 ? "clamp" : "lock";
  const resolvedGroundMode: "lock" | "clamp" | "free" =
    settings.groundMode === "auto" ? autoGroundMode : settings.groundMode;

  const trimmedFraction = (endIdx - startIdx) / Math.max(1, rawFrameCount - 1);
  const durationSec = Math.max(0.2, rawClip.duration * trimmedFraction);

  const evalEuler = new THREE.Euler(0, 0, 0, "XYZ");
  const qA = new THREE.Quaternion();
  const qB = new THREE.Quaternion();
  const qDelta = new THREE.Quaternion();
  const qTargetW = new THREE.Quaternion();
  const qLocal = new THREE.Quaternion();
  const qParentInv = new THREE.Quaternion();
  const qClavAssist = new THREE.Quaternion();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const armProbeDir = new THREE.Vector3();
  const compArmL = new THREE.Quaternion();
  const compArmR = new THREE.Quaternion();
  const compLegL = new THREE.Quaternion();
  const compLegR = new THREE.Quaternion();
  const identityQ = new THREE.Quaternion();
  const worldQMap = new Map<string, THREE.Quaternion>();

  const sampleBoneDelta = (bName: string, f0: number, f1: number, alpha: number, outQ: THREE.Quaternion): boolean => {
    const buf = boneDeltaQuats.get(bName);
    if (!buf) return false;
    qA.set(buf[f0 * 4] ?? 0, buf[f0 * 4 + 1] ?? 0, buf[f0 * 4 + 2] ?? 0, buf[f0 * 4 + 3] ?? 1);
    if (alpha > 1e-5 && f1 !== f0) {
      qB.set(buf[f1 * 4] ?? 0, buf[f1 * 4 + 1] ?? 0, buf[f1 * 4 + 2] ?? 0, buf[f1 * 4 + 3] ?? 1);
      if (qA.dot(qB) < 0) qB.set(-qB.x, -qB.y, -qB.z, -qB.w);
      outQ.copy(qA).slerp(qB, alpha).normalize();
    } else {
      outQ.copy(qA);
    }
    return true;
  };

  const displayName = cleanDisplayTitle(options.fileName, rawClip.name);
  const clip: RigAnimationClip = {
    id: options.id,
    name: displayName,
    category: "imported",
    durationSec,
    loop: true,
    badge: options.sourceFormat.toUpperCase(),
    description: `Imported ${options.sourceFormat.toUpperCase()} (${mappedBoneNames.length} mapped bones, ${durationSec.toFixed(2)}s).`,
    hasNativeRootMotion,
    groundMode: resolvedGroundMode,
    isImported: true,
    sourceFormat: options.sourceFormat,
    mappedBoneCount: mappedBoneNames.length,
    evaluate: (phase01: number, targetRest: RigRestProfile): RawAnimationSample => {
      const p = ((phase01 % 1) + 1) % 1;
      const fFloat = p * (frameCount - 1);
      const f0 = Math.floor(fFloat);
      const f1 = Math.min(frameCount - 1, f0 + 1);
      const alpha = fFloat - f0;

      const rootOffset: Vec3 = [
        (hipDeltaPos[f0 * 3] ?? 0) + ((hipDeltaPos[f1 * 3] ?? 0) - (hipDeltaPos[f0 * 3] ?? 0)) * alpha,
        (hipDeltaPos[f0 * 3 + 1] ?? 0) +
          ((hipDeltaPos[f1 * 3 + 1] ?? 0) - (hipDeltaPos[f0 * 3 + 1] ?? 0)) * alpha,
        (hipDeltaPos[f0 * 3 + 2] ?? 0) +
          ((hipDeltaPos[f1 * 3 + 2] ?? 0) - (hipDeltaPos[f0 * 3 + 2] ?? 0)) * alpha,
      ];

      compArmL.setFromAxisAngle(zAxis, THREE.MathUtils.degToRad(srcArmElevL - targetRest.restArmElevL));
      compArmR.setFromAxisAngle(zAxis, THREE.MathUtils.degToRad(-(srcArmElevR - targetRest.restArmElevR)));
      compLegL.setFromAxisAngle(
        zAxis,
        THREE.MathUtils.degToRad((srcLegSplayL - targetRest.restLegSplayL) * 0.45),
      );
      compLegR.setFromAxisAngle(
        zAxis,
        THREE.MathUtils.degToRad(-(srcLegSplayR - targetRest.restLegSplayR) * 0.45),
      );

      worldQMap.clear();
      const rotations: FkPoseMap = {};

      for (const boneName of CANONICAL_BONE_ORDER) {
        const parentName = CANONICAL_PARENT.get(boneName) ?? null;
        const parentW = parentName ? (worldQMap.get(parentName) ?? identityQ) : identityQ;

        // Automatic biomechanical clavicle sharing when source lacks clavicle elevation
        if (
          settings.clavicleAssist &&
          ((boneName === "shoulder_L" && staticClavL) || (boneName === "shoulder_R" && staticClavR))
        ) {
          const side = boneName === "shoulder_L" ? "L" : "R";
          const s = side === "L" ? 1 : -1;
          const armName = `upper_arm_${side}`;
          if (sampleBoneDelta(armName, f0, f1, alpha, qDelta)) {
            const chainComp = side === "L" ? compArmL : compArmR;
            qTargetW.copy(qDelta).multiply(chainComp);
            const restElev = side === "L" ? targetRest.restArmElevL : targetRest.restArmElevR;
            const rRad = THREE.MathUtils.degToRad(restElev);
            armProbeDir.set(s * Math.cos(rRad), Math.sin(rRad), 0).applyQuaternion(qTargetW);
            const targetWorldElevDeg = THREE.MathUtils.radToDeg(
              Math.atan2(armProbeDir.y, Math.max(Math.abs(armProbeDir.x), 0.15)),
            );
            const excessDelta = Math.max(0, targetWorldElevDeg - restElev);
            const assistDeg =
              smooth01((targetWorldElevDeg + 20) / 45) *
              Math.min(24, Math.max(0, (excessDelta - 25) * 0.28));
            if (assistDeg > 0.05) {
              qClavAssist.setFromAxisAngle(zAxis, THREE.MathUtils.degToRad(s * assistDeg));
              const clavWorld = parentW.clone().multiply(qClavAssist);
              rotations[boneName] = [0, 0, s * assistDeg];
              worldQMap.set(boneName, clavWorld);
              continue;
            }
          }
        }

        if (!sampleBoneDelta(boneName, f0, f1, alpha, qDelta)) {
          worldQMap.set(boneName, parentW.clone());
          continue;
        }

        const chainComp = LEFT_ARM_CHAIN.has(boneName)
          ? compArmL
          : RIGHT_ARM_CHAIN.has(boneName)
            ? compArmR
            : LEFT_LEG_CHAIN.has(boneName)
              ? compLegL
              : RIGHT_LEG_CHAIN.has(boneName)
                ? compLegR
                : null;

        qTargetW.copy(qDelta);
        if (chainComp) qTargetW.multiply(chainComp);

        qParentInv.copy(parentW).invert();
        qLocal.copy(qParentInv).multiply(qTargetW);
        evalEuler.setFromQuaternion(qLocal, "XYZ");

        let rx = THREE.MathUtils.radToDeg(evalEuler.x);
        const ry = THREE.MathUtils.radToDeg(evalEuler.y);
        const rz = THREE.MathUtils.radToDeg(evalEuler.z);

        // Preserve foot leveling for unbaked tiptoe rest profiles
        if (boneName === "foot_L" && Math.abs(targetRest.restFootPitchL) > 1e-4) {
          rx = clampDeg(rx - targetRest.restFootPitchL, -88, 45);
        } else if (boneName === "foot_R" && Math.abs(targetRest.restFootPitchR) > 1e-4) {
          rx = clampDeg(rx - targetRest.restFootPitchR, -88, 45);
        } else if (boneName === "toe_L" && Math.abs(targetRest.restToeCounterL) > 1e-4) {
          rx += targetRest.restToeCounterL;
        } else if (boneName === "toe_R" && Math.abs(targetRest.restToeCounterR) > 1e-4) {
          rx += targetRest.restToeCounterR;
        }

        rotations[boneName] = [rx, ry, rz];
        worldQMap.set(boneName, qTargetW.clone());
      }

      return { rotations, rootOffset };
    },
  };

  return {
    id: options.id,
    clip,
    sourceFormat: options.sourceFormat,
    sourceFileName: options.fileName,
    rawDurationSec: rawClip.duration,
    sampleFps,
    sourceBones,
    mappedBoneNames,
    unmappedSourceNames,
    autoFacingYawDeg,
    isZUp,
    settings,
    customBoneMap,
    warnings,
    _sourceRoot: sourceRoot,
    _rawClip: rawClip,
    _rawNameMap: options.rawNameMap,
    _clipIndex: options.clipIndex,
  };
}

export function retargetThreeAnimationClip(
  sourceRoot: THREE.Object3D,
  clip: THREE.AnimationClip,
  options: {
    fileName: string;
    sourceFormat: "bvh" | "glb";
    rawNameMap?: Map<string, string>;
    sampleFps?: number;
    clipIndex?: number;
    settings?: Partial<MotionRetargetSettings>;
    customBoneMap?: Record<string, string>;
  },
): {
  clip: RigAnimationClip;
  session: ImportedMotionSession;
  mappedBoneNames: string[];
  warnings: string[];
} {
  const idSuffix = options.clipIndex !== undefined && options.clipIndex > 0 ? `_${options.clipIndex}` : "";
  const id = `imported_${options.sourceFormat}_${slugifyId(options.fileName)}${idSuffix}_${Math.floor(Date.now() % 100000)}`;
  const session = buildMotionSessionInternal(sourceRoot, clip, { ...options, id });
  return {
    clip: session.clip,
    session,
    mappedBoneNames: session.mappedBoneNames,
    warnings: session.warnings,
  };
}

export function rebuildImportedMotionSession(
  session: ImportedMotionSession,
  updates: {
    settings?: Partial<MotionRetargetSettings>;
    customBoneMap?: Record<string, string>;
  },
): ImportedMotionSession {
  return buildMotionSessionInternal(session._sourceRoot, session._rawClip, {
    id: session.id,
    fileName: session.sourceFileName,
    sourceFormat: session.sourceFormat,
    rawNameMap: session._rawNameMap,
    sampleFps: session.sampleFps,
    clipIndex: session._clipIndex,
    settings: updates.settings ? { ...session.settings, ...updates.settings } : session.settings,
    customBoneMap: updates.customBoneMap ?? session.customBoneMap,
  });
}

export function importMotionFromBvhText(
  bvhText: string,
  fileName: string,
  settings?: Partial<MotionRetargetSettings>,
): RetargetedMotionResult {
  if (!/\bHIERARCHY\b/i.test(bvhText) || !/\bMOTION\b/i.test(bvhText) || !/\bFrames\s*:/i.test(bvhText)) {
    throw new Error(`'${fileName}' is not a valid BVH file (missing HIERARCHY, MOTION, or Frames header).`);
  }

  const parsed = new BVHLoader().parse(bvhText);
  const rootBone = parsed.skeleton.bones[0];
  if (!rootBone) {
    throw new Error(`BVH file '${fileName}' contains no skeleton root bone.`);
  }

  const wrapper = new THREE.Group();
  wrapper.name = "BVHRetargetRoot";
  wrapper.add(rootBone);

  // Sanitize BVH bone names to safe track identifiers so ':', '.', or spaces don't break PropertyBinding
  const rawNameMap = new Map<string, string>();
  const origToSafe = new Map<string, string>();
  parsed.skeleton.bones.forEach((bone, idx) => {
    const origName = bone.name;
    const safeName = `bvh_${idx}`;
    rawNameMap.set(safeName, origName);
    if (origName && origName !== "ENDSITE" && !origToSafe.has(origName)) {
      origToSafe.set(origName, safeName);
    }
    bone.name = safeName;
  });

  const rewrittenTracks: THREE.KeyframeTrack[] = [];
  for (const track of parsed.clip.tracks) {
    const lastDot = track.name.lastIndexOf(".");
    if (lastDot <= 0) {
      rewrittenTracks.push(track);
      continue;
    }
    const trackNodeName = track.name.slice(0, lastDot);
    const propSuffix = track.name.slice(lastDot);
    const safe = origToSafe.get(trackNodeName);
    if (!safe) continue;
    const cloned = track.clone();
    cloned.name = `${safe}${propSuffix}`;
    rewrittenTracks.push(cloned);
  }

  const sanitizedClip = new THREE.AnimationClip(
    parsed.clip.name || fileName,
    parsed.clip.duration,
    rewrittenTracks,
  );

  const res = retargetThreeAnimationClip(wrapper, sanitizedClip, {
    fileName,
    sourceFormat: "bvh",
    rawNameMap,
    settings,
  });

  return {
    clips: [res.clip],
    sessions: [res.session],
    mappedBoneNames: res.mappedBoneNames,
    sourceFormat: "bvh",
    sourceFileName: fileName,
    warnings: res.warnings,
  };
}

export async function importMotionFromGlbBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  settings?: Partial<MotionRetargetSettings>,
): Promise<RetargetedMotionResult> {
  const loader = new GLTFLoader();
  const gltf = await new Promise<{
    scene: THREE.Group;
    animations: THREE.AnimationClip[];
  }>((resolve, reject) => {
    loader.parse(
      buffer,
      "",
      (result) => resolve(result as { scene: THREE.Group; animations: THREE.AnimationClip[] }),
      (err) => reject(err instanceof Error ? err : new Error(`Failed to parse GLB '${fileName}'.`)),
    );
  });

  if (!gltf.animations || gltf.animations.length === 0) {
    throw new Error(`'${fileName}' contains no animation clips to retarget.`);
  }

  const clips: RigAnimationClip[] = [];
  const sessions: ImportedMotionSession[] = [];
  const allMapped = new Set<string>();
  const allWarnings = new Set<string>();

  for (let i = 0; i < gltf.animations.length; i += 1) {
    const rawClip = gltf.animations[i];
    if (!rawClip || !Number.isFinite(rawClip.duration) || rawClip.duration <= 1e-4) continue;
    const res = retargetThreeAnimationClip(gltf.scene, rawClip, {
      fileName,
      sourceFormat: "glb",
      clipIndex: i,
      settings,
    });
    clips.push(res.clip);
    sessions.push(res.session);
    for (const b of res.mappedBoneNames) allMapped.add(b);
    for (const w of res.warnings) allWarnings.add(w);
  }

  if (clips.length === 0) {
    throw new Error(`No non-empty animation clips found in '${fileName}'.`);
  }

  return {
    clips,
    sessions,
    mappedBoneNames: Array.from(allMapped),
    sourceFormat: "glb",
    sourceFileName: fileName,
    warnings: Array.from(allWarnings),
  };
}

export async function importMotionFromFile(
  file: File,
  settings?: Partial<MotionRetargetSettings>,
): Promise<RetargetedMotionResult> {
  const low = file.name.toLowerCase();
  if (low.endsWith(".bvh")) {
    const text = await file.text();
    return importMotionFromBvhText(text, file.name, settings);
  }
  if (low.endsWith(".glb") || low.endsWith(".gltf")) {
    const buf = await file.arrayBuffer();
    return importMotionFromGlbBuffer(buf, file.name, settings);
  }
  throw new Error(`Unsupported motion format '${file.name}'. Upload a .BVH, .GLB, or .GLTF file.`);
}

/**
 * Generates an expressive 19-bone centimeter-unit CMU-style sample BVH
 * (overhead victory salute, torso groove twist, knee bounce, arm sway) for instant demoing.
 */
export function createSampleBvhMotion(): { fileName: string; bvhText: string } {
  const jointsOrder = [
    "Hips",
    "LowerBack",
    "Thorax",
    "Spine2",
    "Neck",
    "Head",
    "lCollar",
    "lShldr",
    "lForeArm",
    "lHand",
    "rCollar",
    "rShldr",
    "rForeArm",
    "rHand",
    "lThigh",
    "lShin",
    "lFoot",
    "rThigh",
    "rShin",
    "rFoot",
  ] as const;

  const chOffset = (name: (typeof jointsOrder)[number]): number => {
    const idx = jointsOrder.indexOf(name);
    return idx === 0 ? 0 : 6 + (idx - 1) * 3;
  };

  const headerLines = [
    "HIERARCHY",
    "ROOT Hips",
    "{",
    "  OFFSET 0.0 95.0 0.0",
    "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
    "  JOINT LowerBack",
    "  {",
    "    OFFSET 0.0 13.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    "    JOINT Thorax",
    "    {",
    "      OFFSET 0.0 15.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    "      JOINT Spine2",
    "      {",
    "        OFFSET 0.0 14.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    "        JOINT Neck",
    "        {",
    "          OFFSET 0.0 12.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    "          JOINT Head",
    "          {",
    "            OFFSET 0.0 10.0 0.0",
    "            CHANNELS 3 Zrotation Xrotation Yrotation",
    "            End Site",
    "            {",
    "              OFFSET 0.0 18.0 0.0",
    "            }",
    "          }",
    "        }",
    "        JOINT lCollar",
    "        {",
    "          OFFSET 6.0 8.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    "          JOINT lShldr",
    "          {",
    "            OFFSET 13.0 0.0 0.0",
    "            CHANNELS 3 Zrotation Xrotation Yrotation",
    "            JOINT lForeArm",
    "            {",
    "              OFFSET 28.0 0.0 0.0",
    "              CHANNELS 3 Zrotation Xrotation Yrotation",
    "              JOINT lHand",
    "              {",
    "                OFFSET 25.0 0.0 0.0",
    "                CHANNELS 3 Zrotation Xrotation Yrotation",
    "                End Site",
    "                {",
    "                  OFFSET 12.0 0.0 0.0",
    "                }",
    "              }",
    "            }",
    "          }",
    "        }",
    "        JOINT rCollar",
    "        {",
    "          OFFSET -6.0 8.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    "          JOINT rShldr",
    "          {",
    "            OFFSET -13.0 0.0 0.0",
    "            CHANNELS 3 Zrotation Xrotation Yrotation",
    "            JOINT rForeArm",
    "            {",
    "              OFFSET -28.0 0.0 0.0",
    "              CHANNELS 3 Zrotation Xrotation Yrotation",
    "              JOINT rHand",
    "              {",
    "                OFFSET -25.0 0.0 0.0",
    "                CHANNELS 3 Zrotation Xrotation Yrotation",
    "                End Site",
    "                {",
    "                  OFFSET -12.0 0.0 0.0",
    "                }",
    "              }",
    "            }",
    "          }",
    "        }",
    "      }",
    "    }",
    "  }",
    "  JOINT lThigh",
    "  {",
    "    OFFSET 10.0 -5.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    "    JOINT lShin",
    "    {",
    "      OFFSET 0.0 -45.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    "      JOINT lFoot",
    "      {",
    "        OFFSET 0.0 -45.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    "        End Site",
    "        {",
    "          OFFSET 0.0 0.0 16.0",
    "        }",
    "      }",
    "    }",
    "  }",
    "  JOINT rThigh",
    "  {",
    "    OFFSET -10.0 -5.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    "    JOINT rShin",
    "    {",
    "      OFFSET 0.0 -45.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    "      JOINT rFoot",
    "      {",
    "        OFFSET 0.0 -45.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    "        End Site",
    "        {",
    "          OFFSET 0.0 0.0 16.0",
    "        }",
    "      }",
    "    }",
    "  }",
    "}",
    "MOTION",
    "Frames: 61",
    "Frame Time: 0.033333",
  ];

  const totalFloats = 6 + (jointsOrder.length - 1) * 3;
  const rows: string[] = [];
  for (let f = 0; f < 61; f += 1) {
    const p = f / 60;
    const s = Math.sin(p * Math.PI * 2);
    const s2 = Math.sin(p * Math.PI * 4);
    const pulse = 0.5 * (1 - Math.cos(p * Math.PI * 2));
    const vals = new Array<number>(totalFloats).fill(0);

    // Root translation (cm) with gentle sway and bounce
    vals[0] = s * 3.5;
    vals[1] = 95 - Math.abs(s2) * 3.0;
    vals[2] = 0;
    // Hips rotation (Z, X, Y)
    vals[3] = s * 3.0;
    vals[4] = 3.0 + Math.abs(s2) * 2.5;
    vals[5] = s * 10.0;

    // 3-segment spine groove & counter-twist
    const lb = chOffset("LowerBack");
    vals[lb] = -s * 2.0;
    vals[lb + 1] = -2.0;
    vals[lb + 2] = -s * 5.0;
    const th = chOffset("Thorax");
    vals[th] = -s * 2.0;
    vals[th + 1] = -2.5;
    vals[th + 2] = -s * 4.5;
    const s2b = chOffset("Spine2");
    vals[s2b] = -s * 1.5;
    vals[s2b + 1] = -2.0;
    vals[s2b + 2] = -s * 3.5;

    // Head tracks viewer gently
    const hd = chOffset("Head");
    vals[hd + 1] = -3.0 + s2 * 2.0;
    vals[hd + 2] = s * 4.0;

    // Left arm raises gracefully into an open greeting wave salute
    const lc = chOffset("lCollar");
    vals[lc] = 4 + pulse * 6;
    const ls = chOffset("lShldr");
    vals[ls] = -26 + pulse * 36; // sweeps from relaxed A-pose (-26) up to shoulder-height salute (+10)
    vals[ls + 2] = 12 + s * 6;
    const lfa = chOffset("lForeArm");
    vals[lfa] = 28 + pulse * 48; // bends forearm UP cleanly toward sky (textbook wave)
    vals[lfa + 2] = -14 + s2 * 10;
    const lh = chOffset("lHand");
    vals[lh] = s2 * 12;

    // Right arm relaxes comfortably and counter-swings
    const rc = chOffset("rCollar");
    vals[rc] = -3 - Math.max(0, -s) * 4;
    const rs = chOffset("rShldr");
    vals[rs] = 58 - Math.max(0, -s) * 14; // relaxed lowered angle on -X axis
    vals[rs + 2] = -6 + s * 8;
    const rfa = chOffset("rForeArm");
    vals[rfa] = -(16 + pulse * 14);
    vals[rfa + 2] = 12;

    // Alternating knee bounce
    const lt = chOffset("lThigh");
    const lsh = chOffset("lShin");
    const lf = chOffset("lFoot");
    const rt = chOffset("rThigh");
    const rsh = chOffset("rShin");
    const rf = chOffset("rFoot");
    const kneeL = 8 + Math.max(0, s2) * 14;
    const kneeR = 8 + Math.max(0, -s2) * 14;
    vals[lt + 1] = -kneeL * 0.55;
    vals[lsh + 1] = kneeL;
    vals[lf + 1] = -kneeL * 0.45;
    vals[rt + 1] = -kneeR * 0.55;
    vals[rsh + 1] = kneeR;
    vals[rf + 1] = -kneeR * 0.45;

    rows.push(vals.map((v) => v.toFixed(3)).join(" "));
  }

  return {
    fileName: "studio_sample_salute.bvh",
    bvhText: [...headerLines, ...rows].join("\n"),
  };
}
