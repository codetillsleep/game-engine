import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import {
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  type AnimationPlaybackParams,
  type RigAnimationClip,
} from "./rigAnimations";
import {
  type CachedRigMesh,
  computeSmoothWeldedNormals,
  type EditorRig,
  type EditorSkinWeights,
  evaluateFkPose,
  type FkPoseMap,
  type Vec3,
} from "./rigEditor";
import { cloneThreeObject, exportThreeObjectToObj } from "./viewport";

export type TargetBoneNaming = "mixamo" | "canonical" | "unity" | "unreal";

const BONE_NAME_MAPS: Record<TargetBoneNaming, Record<string, string>> = {
  canonical: {},
  mixamo: {
    hips: "mixamorigHips",
    spine: "mixamorigSpine",
    chest: "mixamorigSpine1",
    upper_chest: "mixamorigSpine2",
    neck: "mixamorigNeck",
    head: "mixamorigHead",
    eye_L: "mixamorigLeftEye",
    eye_R: "mixamorigRightEye",
    shoulder_L: "mixamorigLeftShoulder",
    shoulder_R: "mixamorigRightShoulder",
    upper_arm_L: "mixamorigLeftArm",
    upper_arm_R: "mixamorigRightArm",
    lower_arm_L: "mixamorigLeftForeArm",
    lower_arm_R: "mixamorigRightForeArm",
    hand_L: "mixamorigLeftHand",
    hand_R: "mixamorigRightHand",
    upper_leg_L: "mixamorigLeftUpLeg",
    upper_leg_R: "mixamorigRightUpLeg",
    lower_leg_L: "mixamorigLeftLeg",
    lower_leg_R: "mixamorigRightLeg",
    foot_L: "mixamorigLeftFoot",
    foot_R: "mixamorigRightFoot",
    toe_L: "mixamorigLeftToeBase",
    toe_R: "mixamorigRightToeBase",
  },
  unity: {
    hips: "Hips",
    spine: "Spine",
    chest: "Chest",
    upper_chest: "UpperChest",
    neck: "Neck",
    head: "Head",
    eye_L: "LeftEye",
    eye_R: "RightEye",
    shoulder_L: "LeftShoulder",
    shoulder_R: "RightShoulder",
    upper_arm_L: "LeftUpperArm",
    upper_arm_R: "RightUpperArm",
    lower_arm_L: "LeftLowerArm",
    lower_arm_R: "RightLowerArm",
    hand_L: "LeftHand",
    hand_R: "RightHand",
    upper_leg_L: "LeftUpperLeg",
    upper_leg_R: "RightUpperLeg",
    lower_leg_L: "LeftLowerLeg",
    lower_leg_R: "RightLowerLeg",
    foot_L: "LeftFoot",
    foot_R: "RightFoot",
    toe_L: "LeftToes",
    toe_R: "RightToes",
  },
  unreal: {
    hips: "pelvis",
    spine: "spine_01",
    chest: "spine_02",
    upper_chest: "spine_03",
    neck: "neck_01",
    head: "head",
    eye_L: "eye_l",
    eye_R: "eye_r",
    shoulder_L: "clavicle_l",
    shoulder_R: "clavicle_r",
    upper_arm_L: "upperarm_l",
    upper_arm_R: "upperarm_r",
    lower_arm_L: "lowerarm_l",
    lower_arm_R: "lowerarm_r",
    hand_L: "hand_l",
    hand_R: "hand_r",
    upper_leg_L: "thigh_l",
    upper_leg_R: "thigh_r",
    lower_leg_L: "calf_l",
    lower_leg_R: "calf_r",
    foot_L: "foot_l",
    foot_R: "foot_r",
    toe_L: "ball_l",
    toe_R: "ball_r",
  },
};

const MIXAMO_FINGER_BASE: Array<[string, string, string]> = [
  ["thumb", "Thumb", "thumb"],
  ["index", "Index", "index"],
  ["middle", "Middle", "middle"],
  ["ring", "Ring", "ring"],
  ["pinky", "Pinky", "pinky"],
];

const UNITY_FINGER_BASE: Array<[string, string]> = [
  ["thumb", "Thumb"],
  ["index", "Index"],
  ["middle", "Middle"],
  ["ring", "Ring"],
  ["pinky", "Little"],
];

const UNITY_PHALANX = ["Proximal", "Intermediate", "Distal"] as const;

for (const [canonPrefix, mixSide, unitySide, ueSide] of [
  ["left_hand", "LeftHand", "Left", "l"],
  ["right_hand", "RightHand", "Right", "r"],
] as const) {
  for (let i = 0; i < MIXAMO_FINGER_BASE.length; i += 1) {
    const [fCanon, mixFinger, ueFinger] = MIXAMO_FINGER_BASE[i]!;
    const [, unityFinger] = UNITY_FINGER_BASE[i]!;
    for (const ph of [1, 2, 3] as const) {
      const key = `${canonPrefix}_${fCanon}_${ph}`;
      BONE_NAME_MAPS.mixamo[key] = `mixamorig${mixSide}${mixFinger}${ph}`;
      BONE_NAME_MAPS.unity[key] = `${unitySide}${unityFinger}${UNITY_PHALANX[ph - 1]}`;
      BONE_NAME_MAPS.unreal[key] = `${ueFinger}_0${ph}_${ueSide}`;
    }
  }
}

export function mapBoneName(canonicalName: string, naming: TargetBoneNaming): string {
  if (naming === "canonical") return canonicalName;
  return BONE_NAME_MAPS[naming][canonicalName] ?? canonicalName;
}

export function buildRigExportFilename(
  title: string,
  format: "glb" | "obj" | "json",
  suffix?: string,
): string {
  const withoutExt = title.replace(/\.(glb|gltf|obj|json)\b/gi, "");
  const slug = withoutExt
    .trim()
    .replace(/[^a-z0-9]+/gi, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase();
  const base = slug.length > 0 ? slug : "character";
  const cleanSuffix = suffix
    ? `_${suffix.trim().replace(/[^a-z0-9]+/gi, "_").replace(/^_+|_+$/g, "").toLowerCase()}`
    : "";
  return `${base}${cleanSuffix}.${format}`;
}

export interface BuiltSkinnedExport {
  exportGroup: THREE.Group;
  jointBones: THREE.Bone[];
  bonesByCanonicalName: Map<string, THREE.Bone>;
  dispose: () => void;
}

export function buildSkinnedExportGroup(
  sourceObject: THREE.Object3D,
  cachedMesh: CachedRigMesh,
  rig: EditorRig,
  weights: EditorSkinWeights,
  options?: { naming?: TargetBoneNaming },
): BuiltSkinnedExport {
  const naming = options?.naming ?? "mixamo";
  const exportGroup = new THREE.Group();
  exportGroup.name = "CharacterRigRoot";

  const byName = new Map(rig.bones.map((b) => [b.name, b]));
  const hasChildren = new Set<string>();
  for (const b of rig.bones) {
    if (b.parent) hasChildren.add(b.parent);
  }

  const jointBones: THREE.Bone[] = [];
  const bonesByCanonicalName = new Map<string, THREE.Bone>();
  const boneInverses: THREE.Matrix4[] = [];

  for (const b of rig.bones) {
    const bone = new THREE.Bone();
    bone.name = mapBoneName(b.name, naming);
    jointBones.push(bone);
    bonesByCanonicalName.set(b.name, bone);
    boneInverses.push(new THREE.Matrix4().makeTranslation(-b.head[0], -b.head[1], -b.head[2]));
  }

  const rootBones: THREE.Bone[] = [];
  for (const b of rig.bones) {
    const bone = bonesByCanonicalName.get(b.name);
    if (!bone) continue;
    const parentRecord = b.parent ? byName.get(b.parent) : undefined;
    const parentBone = b.parent ? bonesByCanonicalName.get(b.parent) : undefined;
    if (parentRecord && parentBone) {
      bone.position.set(
        b.head[0] - parentRecord.head[0],
        b.head[1] - parentRecord.head[1],
        b.head[2] - parentRecord.head[2],
      );
      parentBone.add(bone);
    } else {
      bone.position.set(b.head[0], b.head[1], b.head[2]);
      rootBones.push(bone);
    }

    // Add explicit leaf tip node so Blender renders clean connected leaf bones instead of stubs
    if (!hasChildren.has(b.name)) {
      const tip = new THREE.Bone();
      tip.name = `${bone.name}_End`;
      const dx = b.tail[0] - b.head[0];
      const dy = b.tail[1] - b.head[1];
      const dz = b.tail[2] - b.head[2];
      const len = Math.hypot(dx, dy, dz);
      if (len >= 0.01) {
        tip.position.set(dx, dy, dz);
      } else {
        tip.position.set(0, 0.04, 0);
      }
      bone.add(tip);
    }
  }

  for (const rb of rootBones) {
    exportGroup.add(rb);
  }

  const skeleton = new THREE.Skeleton(jointBones, boneInverses);

  sourceObject.updateMatrixWorld(true);
  const srcMeshes: THREE.Mesh[] = [];
  sourceObject.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const posAttr = child.geometry.getAttribute("position");
      if (posAttr && posAttr.count > 0) {
        srcMeshes.push(child);
      }
    }
  });

  const dedupPos: number[] = [];
  const dedupNorm: number[] = [];
  const dedupUv: number[] = [];
  const dedupSkinIndices: number[] = [];
  const dedupSkinWeights: number[] = [];
  const dedupMap = new Map<string, number>();
  let outVertCount = 0;
  const mergedIndices: number[] = [];
  let hasAnyUv = false;

  const vTmp = new THREE.Vector3();
  const nTmp = new THREE.Vector3();
  const normMat = new THREE.Matrix3();
  const materials: THREE.Material[] = [];
  const srcMatToOutIdx = new Map<THREE.Material, number>();
  let fallbackMatIdx: number | null = null;
  const sliceGroups: Array<{ start: number; count: number; matIndex: number }> = [];

  const getSliceMaterialIndex = (srcMat: THREE.Material | THREE.Material[] | undefined): number => {
    const base = Array.isArray(srcMat) ? srcMat[0] : srcMat;
    if (
      base &&
      (base instanceof THREE.MeshStandardMaterial ||
        base instanceof THREE.MeshPhysicalMaterial ||
        base instanceof THREE.MeshPhongMaterial ||
        base instanceof THREE.MeshBasicMaterial)
    ) {
      const stdLike = base as THREE.MeshStandardMaterial;
      const hasMaps =
        Boolean(stdLike.map) ||
        Boolean(stdLike.normalMap) ||
        Boolean(stdLike.roughnessMap) ||
        Boolean(stdLike.metalnessMap) ||
        Boolean(stdLike.emissiveMap) ||
        base.vertexColors;
      const nonDefaultColor =
        base.color instanceof THREE.Color &&
        (Math.abs(base.color.r - 0.85) > 0.06 ||
          Math.abs(base.color.g - 0.85) > 0.06 ||
          Math.abs(base.color.b - 0.85) > 0.06);
      if (hasMaps || nonDefaultColor) {
        const existing = srcMatToOutIdx.get(base);
        if (existing !== undefined) return existing;
        const cloned = base.clone();
        cloned.side = THREE.DoubleSide;
        const idx = materials.length;
        materials.push(cloned);
        srcMatToOutIdx.set(base, idx);
        return idx;
      }
    }
    if (fallbackMatIdx === null) {
      fallbackMatIdx = materials.length;
      materials.push(
        new THREE.MeshStandardMaterial({
          color: 0xd0d4dc,
          roughness: 0.52,
          metalness: 0.05,
          side: THREE.DoubleSide,
        }),
      );
    }
    return fallbackMatIdx;
  };

  for (const slice of cachedMesh.slices) {
    const srcMesh = srcMeshes[slice.meshIndex];
    if (!srcMesh) continue;

    const srcGeo = srcMesh.geometry;
    const srcPos = srcGeo.getAttribute("position");
    if (!srcPos) continue;
    const srcNorm = srcGeo.getAttribute("normal");
    const srcUv = srcGeo.getAttribute("uv");
    const srcIdx = srcGeo.getIndex();
    if (srcUv) hasAnyUv = true;
    normMat.getNormalMatrix(srcMesh.matrixWorld);
    const matIdx = getSliceMaterialIndex(srcMesh.material);
    const groupStart = mergedIndices.length;
    const localToOut = new Int32Array(slice.vertexCount);
    const q = (val: number, scale: number) => Math.round(val * scale);

    for (let i = 0; i < slice.vertexCount; i += 1) {
      const gi = slice.vertexOffset + i;
      vTmp.fromBufferAttribute(srcPos, i).applyMatrix4(srcMesh.matrixWorld);
      const px = vTmp.x;
      const py = vTmp.y;
      const pz = vTmp.z;

      let nx = 0;
      let ny = 1;
      let nz = 0;
      if (cachedMesh.restNormals.length >= (gi + 1) * 3) {
        nx = cachedMesh.restNormals[gi * 3] ?? 0;
        ny = cachedMesh.restNormals[gi * 3 + 1] ?? 1;
        nz = cachedMesh.restNormals[gi * 3 + 2] ?? 0;
      } else if (srcNorm && srcIdx) {
        nTmp.fromBufferAttribute(srcNorm, i).applyMatrix3(normMat).normalize();
        nx = nTmp.x;
        ny = nTmp.y;
        nz = nTmp.z;
      }

      const u = srcUv ? srcUv.getX(i) : 0;
      const v = srcUv ? srcUv.getY(i) : 0;

      const si = [0, 0, 0, 0];
      const sw = [0, 0, 0, 0];
      let sum = 0;
      for (let k = 0; k < 4; k += 1) {
        const bIdx = Math.max(0, Math.min(jointBones.length - 1, weights.indices[gi * 4 + k] ?? 0));
        const w = Math.max(0, weights.weights[gi * 4 + k] ?? 0);
        si[k] = bIdx;
        sw[k] = w;
        sum += w;
      }
      if (sum <= 1e-8) {
        si[0] = 0;
        sw[0] = 1;
      } else if (Math.abs(sum - 1) > 1e-5) {
        const inv = 1 / sum;
        for (let k = 0; k < 4; k += 1) {
          sw[k] = (sw[k] ?? 0) * inv;
        }
      }

      const uvKey = srcUv ? `${q(u, 1e4)},${q(v, 1e4)}` : "n";
      const key =
        `${matIdx}|${q(px, 1e4)},${q(py, 1e4)},${q(pz, 1e4)}` +
        `|${q(nx, 1e3)},${q(ny, 1e3)},${q(nz, 1e3)}|${uvKey}` +
        `|${si[0]},${si[1]},${si[2]},${si[3]}|${q(sw[0]!, 1e3)},${q(sw[1]!, 1e3)},${q(sw[2]!, 1e3)},${q(sw[3]!, 1e3)}`;
      let outIdx = dedupMap.get(key);
      if (outIdx === undefined) {
        outIdx = outVertCount;
        outVertCount += 1;
        dedupMap.set(key, outIdx);
        dedupPos.push(px, py, pz);
        dedupNorm.push(nx, ny, nz);
        dedupUv.push(u, v);
        dedupSkinIndices.push(si[0]!, si[1]!, si[2]!, si[3]!);
        dedupSkinWeights.push(sw[0]!, sw[1]!, sw[2]!, sw[3]!);
      }
      localToOut[i] = outIdx;
    }

    if (srcIdx) {
      for (let f = 0; f < srcIdx.count; f += 1) {
        mergedIndices.push(localToOut[srcIdx.getX(f)] ?? 0);
      }
    } else {
      for (let f = 0; f < slice.vertexCount; f += 1) {
        mergedIndices.push(localToOut[f] ?? 0);
      }
    }
    const groupCount = mergedIndices.length - groupStart;
    if (groupCount > 0) {
      sliceGroups.push({ start: groupStart, count: groupCount, matIndex: matIdx });
    }
  }

  if (materials.length === 0) {
    materials.push(
      new THREE.MeshStandardMaterial({
        color: 0xd0d4dc,
        roughness: 0.52,
        metalness: 0.05,
        side: THREE.DoubleSide,
      }),
    );
  }

  const mergedGeom = new THREE.BufferGeometry();
  mergedGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(dedupPos), 3));
  mergedGeom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(dedupNorm), 3));
  if (hasAnyUv) {
    mergedGeom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(dedupUv), 2));
  }
  mergedGeom.setAttribute(
    "skinIndex",
    new THREE.Uint16BufferAttribute(new Uint16Array(dedupSkinIndices), 4),
  );
  mergedGeom.setAttribute(
    "skinWeight",
    new THREE.Float32BufferAttribute(new Float32Array(dedupSkinWeights), 4),
  );
  mergedGeom.setIndex(mergedIndices);
  if (materials.length > 1) {
    for (const g of sliceGroups) {
      mergedGeom.addGroup(g.start, g.count, g.matIndex);
    }
  }
  if (!mergedGeom.getAttribute("normal")) {
    mergedGeom.computeVertexNormals();
  }

  const skinned = new THREE.SkinnedMesh(
    mergedGeom,
    materials.length === 1 ? materials[0]! : materials,
  );
  skinned.name = "SkinnedCharacter";
  skinned.bind(skeleton, new THREE.Matrix4());
  exportGroup.add(skinned);

  exportGroup.updateMatrixWorld(true);

  const dispose = () => {
    skeleton.dispose();
    mergedGeom.dispose();
    for (const m of materials) m.dispose();
  };

  return { exportGroup, jointBones, bonesByCanonicalName, dispose };
}

export function buildThreeAnimationClip(
  rig: EditorRig,
  clip: RigAnimationClip,
  params: AnimationPlaybackParams = DEFAULT_ANIMATION_PARAMS,
  options?: {
    naming?: TargetBoneNaming;
    fps?: number;
    cachedMesh?: CachedRigMesh;
    weights?: EditorSkinWeights;
  },
): THREE.AnimationClip {
  const naming = options?.naming ?? "mixamo";
  const fps = Math.max(12, Math.min(60, options?.fps ?? 30));
  const speed = Math.max(0.25, params.overdrive);
  const duration = Math.max(0.25, clip.durationSec / speed);
  const frameCount = Math.max(8, Math.round(duration * fps));
  const times = new Float32Array(frameCount + 1);

  const hipsBone = rig.bones.find((b) => b.parent === null) ?? rig.bones[0];
  const hipsIdx = hipsBone ? rig.bones.findIndex((b) => b.id === hipsBone.id) : -1;
  const rigHeight = (() => {
    if (options?.cachedMesh) {
      return Math.max(0.25, options.cachedMesh.bboxMax[1] - options.cachedMesh.bboxMin[1]);
    }
    const headB = rig.bones.find((b) => b.name === "head");
    const footLB = rig.bones.find((b) => b.name === "foot_L");
    const footRB = rig.bones.find((b) => b.name === "foot_R");
    if (headB && (footLB || footRB)) {
      const minFootY = Math.min(footLB?.tail[1] ?? Infinity, footRB?.tail[1] ?? Infinity);
      if (Number.isFinite(minFootY)) {
        return Math.max(0.25, headB.tail[1] - minFootY);
      }
    }
    return 1.7;
  })();
  const rigHeightScale = Math.max(0.25, rigHeight / 1.7);

  const restProfile = computeRigRestProfile(rig);
  const euler = new THREE.Euler();
  const quat = new THREE.Quaternion();

  const quatBuffers = new Map<string, Float32Array>();
  const hipsPosBuffer = new Float32Array((frameCount + 1) * 3);

  for (let f = 0; f <= frameCount; f += 1) {
    const phase = f / frameCount;
    times[f] = phase * duration;
    const sample = evaluateRigAnimationPose(clip, phase, params, restProfile);
    const scaledOffset: Vec3 = [
      sample.rootOffset[0] * rigHeightScale,
      sample.rootOffset[1] * rigHeightScale,
      sample.rootOffset[2] * rigHeightScale,
    ];

    if (options?.cachedMesh && options?.weights && hipsBone && hipsIdx >= 0) {
      const fk = evaluateFkPose(
        options.cachedMesh,
        rig,
        options.weights,
        sample.rotations,
        scaledOffset,
        {
          lockGroundToRestMinY: clip.groundMode
            ? clip.groundMode === "lock"
            : clip.id !== "t_pose" && clip.id !== "jump_loop",
          clampFloorToRestMinY: clip.groundMode
            ? clip.groundMode === "clamp"
            : clip.id === "jump_loop",
        },
      );
      const hp = fk.posedHeads[hipsIdx] ?? hipsBone.head;
      hipsPosBuffer[f * 3] = hp[0];
      hipsPosBuffer[f * 3 + 1] = hp[1];
      hipsPosBuffer[f * 3 + 2] = hp[2];
    } else if (hipsBone) {
      hipsPosBuffer[f * 3] = hipsBone.head[0] + scaledOffset[0];
      hipsPosBuffer[f * 3 + 1] = hipsBone.head[1] + scaledOffset[1];
      hipsPosBuffer[f * 3 + 2] = hipsBone.head[2] + scaledOffset[2];
    }

    for (const b of rig.bones) {
      const rot = sample.rotations[b.name];
      if (!rot) continue;
      let buf = quatBuffers.get(b.name);
      if (!buf) {
        buf = new Float32Array((frameCount + 1) * 4);
        // Fill prior frames with identity quaternion in case bone wasn't in earlier frame
        for (let pf = 0; pf < f; pf += 1) {
          buf[pf * 4 + 3] = 1;
        }
        quatBuffers.set(b.name, buf);
      }
      euler.set(
        THREE.MathUtils.degToRad(rot[0] ?? 0),
        THREE.MathUtils.degToRad(rot[1] ?? 0),
        THREE.MathUtils.degToRad(rot[2] ?? 0),
        "XYZ",
      );
      quat.setFromEuler(euler);
      let qx = quat.x;
      let qy = quat.y;
      let qz = quat.z;
      let qw = quat.w;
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

    // Backfill shortest-hemisphere identity for bones absent in the current frame
    for (const [bName, buf] of quatBuffers.entries()) {
      if (!sample.rotations[bName]) {
        const pw = f > 0 ? (buf[(f - 1) * 4 + 3] ?? 1) : 1;
        buf[f * 4] = 0;
        buf[f * 4 + 1] = 0;
        buf[f * 4 + 2] = 0;
        buf[f * 4 + 3] = pw < 0 ? -1 : 1;
      }
    }
  }

  const tracks: THREE.KeyframeTrack[] = [];
  if (hipsBone) {
    const mappedHips = mapBoneName(hipsBone.name, naming);
    tracks.push(
      new THREE.VectorKeyframeTrack(`${mappedHips}.position`, Array.from(times), Array.from(hipsPosBuffer)),
    );
  }
  for (const [bName, buf] of quatBuffers.entries()) {
    const mapped = mapBoneName(bName, naming);
    tracks.push(
      new THREE.QuaternionKeyframeTrack(`${mapped}.quaternion`, Array.from(times), Array.from(buf)),
    );
  }

  return new THREE.AnimationClip(clip.name, duration, tracks);
}

export async function exportRiggedCharacterToGlb(
  sourceObject: THREE.Object3D,
  cachedMesh: CachedRigMesh,
  rig: EditorRig,
  weights: EditorSkinWeights,
  options?: {
    naming?: TargetBoneNaming;
    clip?: RigAnimationClip | null;
    clips?: RigAnimationClip[];
    params?: AnimationPlaybackParams;
    fps?: number;
  },
): Promise<ArrayBuffer> {
  const naming = options?.naming ?? "mixamo";
  const built = buildSkinnedExportGroup(sourceObject, cachedMesh, rig, weights, { naming });
  const exporter = new GLTFExporter();
  const animations: THREE.AnimationClip[] = [];
  const params = options?.params ?? DEFAULT_ANIMATION_PARAMS;
  const fps = options?.fps ?? 30;

  if (options?.clips && options.clips.length > 0) {
    for (const c of options.clips) {
      if (c.id === "t_pose") continue;
      animations.push(
        buildThreeAnimationClip(rig, c, params, {
          naming,
          fps,
          cachedMesh,
          weights,
        }),
      );
    }
  } else if (options?.clip && options.clip.id !== "t_pose") {
    animations.push(
      buildThreeAnimationClip(rig, options.clip, params, {
        naming,
        fps,
        cachedMesh,
        weights,
      }),
    );
  }

  try {
    const result = await new Promise<ArrayBuffer | Record<string, unknown>>((resolve, reject) => {
      exporter.parse(
        built.exportGroup,
        (output) => resolve(output as ArrayBuffer | Record<string, unknown>),
        (err) => reject(err instanceof Error ? err : new Error("Failed to export rigged GLB.")),
        { binary: true, animations },
      );
    });
    if (result instanceof ArrayBuffer) {
      return result;
    }
    const jsonBytes = new TextEncoder().encode(JSON.stringify(result));
    return jsonBytes.buffer;
  } finally {
    built.dispose();
  }
}

export function exportRiggedCharacterToObj(
  sourceObject: THREE.Object3D,
  cachedMesh: CachedRigMesh,
  rig: EditorRig,
  weights: EditorSkinWeights,
  options?: {
    poseMode?: "rest" | "current";
    poseRotations?: FkPoseMap;
    rootOffset?: Vec3;
    lockGroundToRestMinY?: boolean;
    clampFloorToRestMinY?: boolean;
    dqsBlend?: number;
  },
): string {
  const poseMode = options?.poseMode ?? "rest";
  if (poseMode === "rest") {
    return exportThreeObjectToObj(sourceObject);
  }

  const fk = evaluateFkPose(
    cachedMesh,
    rig,
    weights,
    options?.poseRotations ?? {},
    options?.rootOffset,
    {
      lockGroundToRestMinY: options?.lockGroundToRestMinY ?? true,
      clampFloorToRestMinY: options?.clampFloorToRestMinY ?? false,
      dqsBlend: options?.dqsBlend,
    },
  );
  const smoothNormals = new Float32Array(cachedMesh.vertexCount * 3);
  computeSmoothWeldedNormals(fk.deformedPositions, cachedMesh, smoothNormals);

  const posedClone = cloneThreeObject(sourceObject);
  try {
    posedClone.updateMatrixWorld(true);
    const meshes: THREE.Mesh[] = [];
    posedClone.traverse((child) => {
      if (child instanceof THREE.Mesh && child.geometry) {
        const pos = child.geometry.getAttribute("position");
        if (pos && pos.count > 0) meshes.push(child);
      }
    });

    const tmp = new THREE.Vector3();
    const tmpN = new THREE.Vector3();
    const invMat = new THREE.Matrix4();
    const invNormMat = new THREE.Matrix3();
    for (const slice of cachedMesh.slices) {
      const m = meshes[slice.meshIndex];
      if (!m) continue;
      invMat.copy(m.matrixWorld).invert();
      invNormMat.getNormalMatrix(invMat);
      const posAttr = m.geometry.getAttribute("position") as THREE.BufferAttribute;
      let normAttr = m.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
      if (!normAttr || normAttr.count !== slice.vertexCount) {
        normAttr = new THREE.BufferAttribute(new Float32Array(slice.vertexCount * 3), 3);
        m.geometry.setAttribute("normal", normAttr);
      }
      for (let i = 0; i < slice.vertexCount; i += 1) {
        const gi = slice.vertexOffset + i;
        tmp.set(
          fk.deformedPositions[gi * 3] ?? 0,
          fk.deformedPositions[gi * 3 + 1] ?? 0,
          fk.deformedPositions[gi * 3 + 2] ?? 0,
        );
        tmp.applyMatrix4(invMat);
        posAttr.setXYZ(i, tmp.x, tmp.y, tmp.z);

        tmpN
          .set(
            smoothNormals[gi * 3] ?? 0,
            smoothNormals[gi * 3 + 1] ?? 0,
            smoothNormals[gi * 3 + 2] ?? 1,
          )
          .applyMatrix3(invNormMat)
          .normalize();
        normAttr.setXYZ(i, tmpN.x, tmpN.y, tmpN.z);
      }
      posAttr.needsUpdate = true;
      normAttr.needsUpdate = true;
    }
    return exportThreeObjectToObj(posedClone);
  } finally {
    posedClone.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) {
          for (const mat of child.material) mat.dispose();
        } else if (child.material) {
          child.material.dispose();
        }
      }
    });
  }
}
