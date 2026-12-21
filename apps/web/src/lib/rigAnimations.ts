import * as THREE from "three";
import {
  canonicalMirrorBoneName,
  type EditorRig,
  type FkPoseMap,
  type Vec3,
} from "./rigEditor";

export type AnimationCategory = "idle" | "locomotion" | "combat" | "action" | "pose" | "imported";

export interface AnimationPlaybackParams {
  overdrive: number; // speed multiplier [0.25 .. 2.0]
  armSpaceDeg: number; // shoulder Z spacing [-25 .. 25]
  energy: number; // motion amplitude multiplier [0.25 .. 1.6]
  mirror: boolean; // mirror L/R animation
  inPlace: boolean; // lock X/Z root translation while preserving vertical bounce
}

export const DEFAULT_ANIMATION_PARAMS: AnimationPlaybackParams = {
  overdrive: 1.0,
  armSpaceDeg: 0,
  energy: 1.0,
  mirror: false,
  inPlace: true,
};

export interface RigRestProfile {
  restArmElevL: number; // degrees: 0 = horizontal T-pose, -45 = A-pose
  restArmElevR: number;
  restArmDirL: Vec3;
  restArmDirR: Vec3;
  forearmDirL: Vec3;
  forearmDirR: Vec3;
  restElbowFlexL: number; // degrees pre-bent forward in rest pose (0 = straight arm)
  restElbowFlexR: number;
  fingerCurlAxisL: Vec3;
  fingerCurlAxisR: Vec3;
  thumbCurlAxisL: Vec3;
  thumbCurlAxisR: Vec3;
  fingerDorsalAxisL: Vec3;
  fingerDorsalAxisR: Vec3;
  restLegSplayL: number; // degrees outward from straight vertical -Y
  restLegSplayR: number;
  restFootPitchL: number; // degrees plantarflexed in rest pose (>0 = lifted heel / tiptoe)
  restFootPitchR: number;
  restToeCounterL: number; // degrees toes are bent back toward floor in rest pose
  restToeCounterR: number;
}

export const DEFAULT_T_POSE_REST_PROFILE: RigRestProfile = {
  restArmElevL: 0,
  restArmElevR: 0,
  restArmDirL: [1, 0, 0],
  restArmDirR: [-1, 0, 0],
  forearmDirL: [1, 0, 0],
  forearmDirR: [-1, 0, 0],
  restElbowFlexL: 0,
  restElbowFlexR: 0,
  fingerCurlAxisL: [0, 0, -1],
  fingerCurlAxisR: [0, 0, 1],
  thumbCurlAxisL: [0.55, 0.45, -0.65],
  thumbCurlAxisR: [0.55, -0.45, 0.65],
  fingerDorsalAxisL: [0, 1, 0],
  fingerDorsalAxisR: [0, 1, 0],
  restLegSplayL: 0,
  restLegSplayR: 0,
  restFootPitchL: 0,
  restFootPitchR: 0,
  restToeCounterL: 0,
  restToeCounterR: 0,
};

export interface RawAnimationSample {
  rotations: FkPoseMap;
  rootOffset?: Vec3;
}

export interface EvaluatedAnimationPose {
  rotations: FkPoseMap;
  rootOffset: Vec3;
}

export interface RigAnimationClip {
  id: string;
  name: string;
  category: AnimationCategory;
  durationSec: number;
  loop: boolean;
  description: string;
  badge: string;
  hasNativeRootMotion?: boolean;
  groundMode?: "lock" | "clamp" | "free";
  isImported?: boolean;
  sourceFormat?: "bvh" | "glb";
  mappedBoneCount?: number;
  evaluate: (phase01: number, rest: RigRestProfile) => RawAnimationSample;
}

const TAU = Math.PI * 2;
const _tmpEuler = new THREE.Euler();
const _tmpQ1 = new THREE.Quaternion();
const _tmpQ2 = new THREE.Quaternion();
const _tmpQ3 = new THREE.Quaternion();
const _tmpQ4 = new THREE.Quaternion();
const _tmpV1 = new THREE.Vector3();
const _tmpV2 = new THREE.Vector3();
const _fwdZ = new THREE.Vector3(0, 0, 1);

function sinp(phase01: number, harmonics = 1, shift = 0): number {
  return Math.sin(phase01 * TAU * harmonics + shift);
}

function cosp(phase01: number, harmonics = 1, shift = 0): number {
  return Math.cos(phase01 * TAU * harmonics + shift);
}

function smoothPulse(phase01: number, center: number, width: number): number {
  let d = Math.abs(phase01 - center);
  if (d > 0.5) d = 1 - d;
  const t = Math.max(0, 1 - d / Math.max(width, 1e-4));
  return t * t * (3 - 2 * t);
}

export function computeRigRestProfile(rig: EditorRig): RigRestProfile {
  const byName = new Map(rig.bones.map((b) => [b.name, b]));
  const unitBoneDir = (name: string, fallback: Vec3): Vec3 => {
    const b = byName.get(name);
    if (!b) return fallback;
    const dx = b.tail[0] - b.head[0];
    const dy = b.tail[1] - b.head[1];
    const dz = b.tail[2] - b.head[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-5) return fallback;
    return [dx / len, dy / len, dz / len];
  };

  const uaL = unitBoneDir("upper_arm_L", [1, 0, 0]);
  const uaR = unitBoneDir("upper_arm_R", [-1, 0, 0]);
  const laL = unitBoneDir("lower_arm_L", uaL);
  const laR = unitBoneDir("lower_arm_R", uaR);
  const ulL = unitBoneDir("upper_leg_L", [0, -1, 0]);
  const ulR = unitBoneDir("upper_leg_R", [0, -1, 0]);

  const restArmElevL = THREE.MathUtils.radToDeg(Math.atan2(uaL[1], Math.max(Math.abs(uaL[0]), 0.15)));
  const restArmElevR = THREE.MathUtils.radToDeg(Math.atan2(uaR[1], Math.max(Math.abs(uaR[0]), 0.15)));
  const restLegSplayL = THREE.MathUtils.radToDeg(Math.atan2(ulL[0], Math.max(-ulL[1], 0.25)));
  const restLegSplayR = THREE.MathUtils.radToDeg(Math.atan2(-ulR[0], Math.max(-ulR[1], 0.25)));

  const computeFingerAxes = (side: "L" | "R"): { curl: Vec3; thumb: Vec3; dorsal: Vec3 } => {
    const s = side === "L" ? 1 : -1;
    const fallbackCurl: Vec3 = [0, 0, -s];
    const fallbackThumb: Vec3 = [0, -s * 0.77, -s * 0.64];
    const fallbackDorsal: Vec3 = [0, 1, 0];
    const pfx = side === "L" ? "left_hand" : "right_hand";
    const fwdArr = unitBoneDir(`${pfx}_middle_1`, unitBoneDir(`hand_${side}`, side === "L" ? laL : laR));
    const idxHead = byName.get(`${pfx}_index_1`)?.head;
    const pkyHead = byName.get(`${pfx}_pinky_1`)?.head;
    if (!idxHead || !pkyHead) {
      return { curl: fallbackCurl, thumb: fallbackThumb, dorsal: fallbackDorsal };
    }
    const wdx = idxHead[0] - pkyHead[0];
    const wdy = idxHead[1] - pkyHead[1];
    const wdz = idxHead[2] - pkyHead[2];
    const wLen = Math.hypot(wdx, wdy, wdz);
    if (wLen < 1e-5) {
      return { curl: fallbackCurl, thumb: fallbackThumb, dorsal: fallbackDorsal };
    }

    const fwdV = new THREE.Vector3(fwdArr[0], fwdArr[1], fwdArr[2]).normalize();
    const widthV = new THREE.Vector3(wdx / wLen, wdy / wLen, wdz / wLen);
    const dorsalV =
      side === "L"
        ? new THREE.Vector3().crossVectors(widthV, fwdV)
        : new THREE.Vector3().crossVectors(fwdV, widthV);
    if (dorsalV.lengthSq() < 1e-6) {
      return { curl: fallbackCurl, thumb: fallbackThumb, dorsal: fallbackDorsal };
    }
    dorsalV.normalize();
    const curlV = new THREE.Vector3().crossVectors(dorsalV, fwdV);
    if (curlV.lengthSq() < 1e-6) {
      return { curl: fallbackCurl, thumb: fallbackThumb, dorsal: fallbackDorsal };
    }
    curlV.normalize();

    const thumbV = new THREE.Vector3()
      .copy(curlV)
      .multiplyScalar(0.65)
      .addScaledVector(fwdV, s * 0.55)
      .addScaledVector(dorsalV, s * 0.45)
      .normalize();
    return {
      curl: [curlV.x, curlV.y, curlV.z],
      thumb: [thumbV.x, thumbV.y, thumbV.z],
      dorsal: [dorsalV.x, dorsalV.y, dorsalV.z],
    };
  };

  const fAxesL = computeFingerAxes("L");
  const fAxesR = computeFingerAxes("R");

  const readFootPitch = (name: string): number => {
    const bone = byName.get(name);
    if (typeof bone?.restPitchDeg === "number" && Number.isFinite(bone.restPitchDeg)) {
      return bone.restPitchDeg;
    }
    if (!bone) return 0;
    const dx = bone.tail[0] - bone.head[0];
    const dy = bone.tail[1] - bone.head[1];
    const dz = bone.tail[2] - bone.head[2];
    const hLen = Math.hypot(dx, dz);
    if (hLen < 1e-5) return 0;
    const rawDeg = THREE.MathUtils.radToDeg(Math.atan2(-dy, hLen));
    return rawDeg > 18 ? Math.min(52, rawDeg - 18) : 0;
  };

  const readToeCounter = (name: string): number => {
    const bone = byName.get(name);
    if (typeof bone?.restPitchDeg === "number" && Number.isFinite(bone.restPitchDeg)) {
      return bone.restPitchDeg;
    }
    return 0;
  };

  const computeRestElbowFlex = (ua: Vec3, la: Vec3): number => {
    const dot = Math.max(-1, Math.min(1, ua[0] * la[0] + ua[1] * la[1] + ua[2] * la[2]));
    const angDeg = THREE.MathUtils.radToDeg(Math.acos(dot));
    return la[2] > ua[2] + 0.04 ? Math.min(60, angDeg) : 0;
  };
  const restElbowFlexL = computeRestElbowFlex(uaL, laL);
  const restElbowFlexR = computeRestElbowFlex(uaR, laR);

  return {
    restArmElevL,
    restArmElevR,
    restArmDirL: uaL,
    restArmDirR: uaR,
    forearmDirL: laL,
    forearmDirR: laR,
    restElbowFlexL,
    restElbowFlexR,
    fingerCurlAxisL: fAxesL.curl,
    fingerCurlAxisR: fAxesR.curl,
    thumbCurlAxisL: fAxesL.thumb,
    thumbCurlAxisR: fAxesR.thumb,
    fingerDorsalAxisL: fAxesL.dorsal,
    fingerDorsalAxisR: fAxesR.dorsal,
    restLegSplayL,
    restLegSplayR,
    restFootPitchL: readFootPitch("foot_L"),
    restFootPitchR: readFootPitch("foot_R"),
    restToeCounterL: readToeCounter("toe_L"),
    restToeCounterR: readToeCounter("toe_R"),
  };
}

/**
 * Retarget an upper arm from any T-pose or A-pose rest elevation to an anatomical pose:
 * - targetElevDeg: -90 = straight down beside hip, 0 = horizontal T-pose, +90 = straight up
 * - forwardSwingDeg: + swings arm forward (+Z), - swings backward (-Z)
 * - yawInwardDeg: + rotates raised/lowered arm forward/inward across chest
 * - axialRollDeg: - external shoulder rotation (points bent forearm UP +Y instead of forward +Z)
 * - clavicleLiftDeg: upward clavicle elevation already applied on parent shoulder_L/R bone
 */
function armRot(
  side: "L" | "R",
  rest: RigRestProfile,
  targetElevDeg: number,
  forwardSwingDeg = 0,
  yawInwardDeg = 0,
  axialRollDeg = 0,
  clavicleLiftDeg = 0,
): Vec3 {
  const s = side === "L" ? 1 : -1;
  const restElev = side === "L" ? rest.restArmElevL : rest.restArmElevR;
  const armAxis = side === "L" ? rest.restArmDirL : rest.restArmDirR;
  const deltaZ = s * (targetElevDeg - clavicleLiftDeg - restElev);

  _tmpQ4.setFromAxisAngle(
    _tmpV1.set(armAxis[0], armAxis[1], armAxis[2]).normalize(),
    THREE.MathUtils.degToRad(s * axialRollDeg),
  );
  _tmpQ1.setFromAxisAngle(_tmpV1.set(0, 0, 1), THREE.MathUtils.degToRad(deltaZ));
  _tmpQ2.setFromAxisAngle(_tmpV1.set(0, 1, 0), THREE.MathUtils.degToRad(-s * yawInwardDeg));
  // Lowered arm hangs along -Y, so negative Rx pushes -Y into +Z forward
  _tmpQ3.setFromAxisAngle(_tmpV1.set(1, 0, 0), THREE.MathUtils.degToRad(-forwardSwingDeg));

  _tmpQ4.premultiply(_tmpQ1).premultiply(_tmpQ2).premultiply(_tmpQ3);
  _tmpEuler.setFromQuaternion(_tmpQ4, "XYZ");
  return [
    THREE.MathUtils.radToDeg(_tmpEuler.x),
    THREE.MathUtils.radToDeg(_tmpEuler.y),
    THREE.MathUtils.radToDeg(_tmpEuler.z),
  ];
}

const FINGER_CHAIN_NAMES = ["thumb", "index", "middle", "ring", "pinky"] as const;

/**
 * Clavicle helper distributing lift, yaw, and shared axial roll cleanly across the shoulder girdle.
 */
function shoulderPose(
  side: "L" | "R",
  liftDeg = 0,
  yawFwdDeg = 0,
  axialRollDeg = 0,
): Vec3 {
  const s = side === "L" ? 1 : -1;
  return [axialRollDeg, -s * yawFwdDeg, s * liftDeg];
}

/**
 * C1-smooth biomechanical scapulo-humeral rhythm: lifts the clavicle slightly further
 * when an A-pose character raises an arm high overhead so the deltoid/axilla stays open.
 */
function adaptiveClavicleLift(
  restElevDeg: number,
  baseLiftDeg: number,
  targetElevDeg: number,
): number {
  const aPoseFactor = smooth01((-18 - restElevDeg) / 22);
  const raiseFactor = smooth01((targetElevDeg + 20) / 35);
  const delta = Math.max(0, targetElevDeg - restElevDeg);
  const boost = aPoseFactor * raiseFactor * Math.min(7, Math.max(0, (delta - 40) * 0.18));
  return Math.min(24, baseLiftDeg + boost);
}

interface FingerArticulationOptions {
  splayDeg?: number;
  cascade?: number;
  wavePhase?: number;
  waveAmpDeg?: number;
  thumbCurlScale?: number;
  mcpOnly?: boolean;
}

const FINGER_SPLAY_WEIGHTS: Record<(typeof FINGER_CHAIN_NAMES)[number], number> = {
  thumb: 1.15,
  index: 0.70,
  middle: 0.10,
  ring: -0.50,
  pinky: -1.05,
};

/**
 * Populate natural finger curl, anatomical cascade, overlapping waves, and MCP splay
 * for Mixamo-65 skeletons around each hand's true flexion and dorsal axes.
 */
function addFingerCurl(
  rotations: FkPoseMap,
  side: "L" | "R",
  curlDeg: number,
  rest: RigRestProfile = DEFAULT_T_POSE_REST_PROFILE,
  options?: FingerArticulationOptions,
): void {
  const s = side === "L" ? 1 : -1;
  const prefix = side === "L" ? "left_hand" : "right_hand";
  const fingerAxis = side === "L" ? rest.fingerCurlAxisL : rest.fingerCurlAxisR;
  const thumbAxis = side === "L" ? rest.thumbCurlAxisL : rest.thumbCurlAxisR;
  const dorsalAxis = side === "L" ? rest.fingerDorsalAxisL : rest.fingerDorsalAxisR;
  const splayDeg = options?.splayDeg ?? 0;
  const cascade = options?.cascade ?? 1.0;
  const wavePhase = options?.wavePhase ?? 0;
  const waveAmpDeg = options?.waveAmpDeg ?? 0;
  const thumbCurlScale = options?.thumbCurlScale ?? 1.0;
  const mcpOnly = options?.mcpOnly ?? false;

  _tmpV2.set(dorsalAxis[0], dorsalAxis[1], dorsalAxis[2]).normalize();

  for (let fIdx = 0; fIdx < FINGER_CHAIN_NAMES.length; fIdx += 1) {
    const fName = FINGER_CHAIN_NAMES[fIdx]!;
    const axis = fName === "thumb" ? thumbAxis : fingerAxis;
    _tmpV1.set(axis[0], axis[1], axis[2]).normalize();

    const cascadeMult =
      fName === "thumb"
        ? thumbCurlScale
        : fName === "index"
          ? 1 - 0.22 * cascade
          : fName === "middle"
            ? 1 - 0.04 * cascade
            : fName === "ring"
              ? 1 + 0.12 * cascade
              : 1 + 0.26 * cascade;

    const waveOffset =
      fName === "thumb" || Math.abs(waveAmpDeg) <= 1e-4
        ? 0
        : waveAmpDeg * Math.sin((wavePhase - (fIdx - 1) * 0.09) * TAU);

    const effectiveCurl = curlDeg * cascadeMult + waveOffset;
    const splayWeight = FINGER_SPLAY_WEIGHTS[fName];

    for (const ph of [1, 2, 3] as const) {
      const k = `${prefix}_${fName}_${ph}`;
      if (mcpOnly && ph > 1) {
        rotations[k] = [0, 0, 0];
        continue;
      }
      const scale =
        fName === "thumb"
          ? ph === 1
            ? 0.40
            : ph === 2
              ? 0.55
              : 0.45
          : ph === 1
            ? 0.60
            : ph === 2
              ? 0.98
              : 0.62;
      _tmpQ1.setFromAxisAngle(_tmpV1, THREE.MathUtils.degToRad(effectiveCurl * scale));
      if (ph === 1 && Math.abs(splayDeg) > 1e-4) {
        // dorsalV x fwdV points pinky-ward on L and thumb-ward on R, so -s fans both hands symmetrically outward
        _tmpQ2.setFromAxisAngle(
          _tmpV2,
          THREE.MathUtils.degToRad(-s * splayWeight * splayDeg),
        );
        _tmpQ1.premultiply(_tmpQ2);
      }
      _tmpEuler.setFromQuaternion(_tmpQ1, "XYZ");
      rotations[k] = [
        THREE.MathUtils.radToDeg(_tmpEuler.x),
        THREE.MathUtils.radToDeg(_tmpEuler.y),
        THREE.MathUtils.radToDeg(_tmpEuler.z),
      ];
    }
  }
}

/**
 * Target anatomical total elbow flexion (compensating for pre-bent rest arms so
 * sculpted A-pose/T-pose elbows don't stack past 110+ deg) and optional forearm twist.
 */
function forearmPose(
  rest: RigRestProfile,
  side: "L" | "R",
  flexDeg: number,
  twistDeg = 0,
): Vec3 {
  const restFlex = side === "L" ? rest.restElbowFlexL : rest.restElbowFlexR;
  const deltaFlex = Math.max(-restFlex * 0.65, flexDeg - restFlex);
  const f = side === "L" ? rest.forearmDirL : rest.forearmDirR;
  _tmpV1.set(f[0], f[1], f[2]).normalize();
  if (Math.abs(deltaFlex) <= 1e-4 && Math.abs(twistDeg) <= 1e-4) return [0, 0, 0];

  _tmpQ2.identity();
  if (Math.abs(twistDeg) > 1e-4) {
    const s = side === "L" ? 1 : -1;
    _tmpQ2.setFromAxisAngle(_tmpV1, THREE.MathUtils.degToRad(s * twistDeg));
  }

  if (Math.abs(deltaFlex) > 1e-4) {
    let useUaPlane = false;
    if (restFlex > 5) {
      const u = side === "L" ? rest.restArmDirL : rest.restArmDirR;
      _tmpV2.set(u[0], u[1], u[2]).normalize().cross(_tmpV1);
      if (_tmpV2.lengthSq() > 1e-5) {
        _tmpV2.normalize();
        useUaPlane = true;
      }
    }
    if (!useUaPlane) {
      _tmpV2.crossVectors(_tmpV1, _fwdZ);
      if (_tmpV2.lengthSq() < 1e-5) {
        _tmpV2.set(0, side === "L" ? -1 : 1, 0);
      } else {
        _tmpV2.normalize();
      }
      const probe = _tmpV1.clone().applyAxisAngle(_tmpV2, 0.15);
      if (probe.z < _tmpV1.z) {
        _tmpV2.negate();
      }
    }
    _tmpQ1.setFromAxisAngle(_tmpV2, THREE.MathUtils.degToRad(deltaFlex));
    _tmpQ2.premultiply(_tmpQ1);
  }

  _tmpEuler.setFromQuaternion(_tmpQ2, "XYZ");
  return [
    THREE.MathUtils.radToDeg(_tmpEuler.x),
    THREE.MathUtils.radToDeg(_tmpEuler.y),
    THREE.MathUtils.radToDeg(_tmpEuler.z),
  ];
}

/**
 * Flex the elbow strictly forward toward anatomical +Z in the forearm's exact perpendicular hinge plane.
 */
function elbowFlex(rest: RigRestProfile, side: "L" | "R", flexDeg: number): Vec3 {
  return forearmPose(rest, side, flexDeg, 0);
}

/**
 * Positive forwardDeg raises knee forward (+Z); positive adduction pulls splayed thigh inward.
 */
function legRot(
  side: "L" | "R",
  rest: RigRestProfile,
  forwardDeg: number,
  abductDeg = 0,
): Vec3 {
  const s = side === "L" ? 1 : -1;
  const splay = side === "L" ? rest.restLegSplayL : rest.restLegSplayR;
  const rz = s * (abductDeg - splay * 0.45);
  return [-forwardDeg, 0, rz];
}

function clampDeg(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function smooth01(u: number): number {
  const c = Math.min(1, Math.max(0, u));
  return c * c * (3 - 2 * c);
}

function footPitchForWorld(
  targetWorldPitchDeg: number,
  hipsX: number,
  upperLegX: number,
  lowerLegX: number,
  restFootPitchDeg = 0,
): Vec3 {
  const anatomicalLocal = clampDeg(targetWorldPitchDeg - (hipsX + upperLegX + lowerLegX), -34, 42);
  return [clampDeg(anatomicalLocal - restFootPitchDeg, -88, 45), 0, 0];
}

function toeCounterBend(footWorldPitchDeg: number, restToeCounterDeg = 0): Vec3 {
  const desiredToeWorld =
    footWorldPitchDeg > 0 ? Math.max(0, footWorldPitchDeg - 35) : footWorldPitchDeg;
  const localX = desiredToeWorld - (footWorldPitchDeg - restToeCounterDeg);
  return [clampDeg(localX, -45, 55), 0, 0];
}

function evalWalkLeg(
  t01: number,
  rest: RigRestProfile,
  side: "L" | "R",
  hipsX: number,
  strideDeg: number,
  swingKneeDeg: number,
  pushOffDeg = 26,
  abductDeg = 1.0,
): { upperLeg: Vec3; lowerLeg: Vec3; foot: Vec3; toe: Vec3 } {
  const t = ((t01 % 1) + 1) % 1;
  const restFootPitch = side === "L" ? rest.restFootPitchL : rest.restFootPitchR;
  const restToeCounter = side === "L" ? rest.restToeCounterL : rest.restToeCounterR;
  let hipFwd: number;
  let knee: number;

  if (t < 0.58 || t >= 0.88) {
    let footWorld: number;
    if (t < 0.12) {
      // Heel-strike loading onto flat foot
      const u = smooth01(t / 0.12);
      hipFwd = strideDeg * (1.0 - 0.28 * u);
      knee = 5 + 7 * u;
      footWorld = -10 * (1 - u);
    } else if (t < 0.28) {
      // Early flat mid-stance
      const u = smooth01((t - 0.12) / 0.16);
      hipFwd = strideDeg * (0.72 - 0.70 * u);
      knee = 12 - 8 * u;
      footWorld = 0;
    } else if (t < 0.44) {
      // Late flat mid-stance
      const u = smooth01((t - 0.28) / 0.16);
      hipFwd = strideDeg * (0.02 - 0.70 * u);
      knee = 4 + 4 * u;
      footWorld = 0;
    } else if (t < 0.58) {
      // Push-off while toes counter-bend flat on floor
      const u = smooth01((t - 0.44) / 0.14);
      hipFwd = strideDeg * (-0.68 - 0.14 * u);
      knee = 8 + 20 * u;
      footWorld = pushOffDeg * u;
    } else {
      // Terminal swing: dorsiflex ankle for heel strike
      const u = smooth01((t - 0.88) / 0.12);
      hipFwd = strideDeg * (1.05 - 0.05 * u);
      knee = 12 - 7 * u;
      footWorld = -4 - 6 * u;
    }
    const upperLeg = legRot(side, rest, hipFwd, abductDeg);
    const lowerLeg: Vec3 = [knee, 0, 0];
    return {
      upperLeg,
      lowerLeg,
      foot: footPitchForWorld(footWorld, hipsX, upperLeg[0], lowerLeg[0], restFootPitch),
      toe: toeCounterBend(footWorld, restToeCounter),
    };
  }

  // Airborne swing: drive ankle smoothly in local shin frame so trailing foot clears ground without shin crush
  const startAnkle = clampDeg(pushOffDeg - (hipsX + strideDeg * 0.82 + 28), -34, 42);
  const endAnkle = clampDeg(-4 - (hipsX - strideDeg * 1.05 + 12), -34, 42);
  const midSwingAnkle = -14;
  const startToe = toeCounterBend(pushOffDeg, restToeCounter)[0];

  let ankleLocal: number;
  let toeLocal: number;
  if (t < 0.76) {
    const u = smooth01((t - 0.58) / 0.18);
    hipFwd = strideDeg * (-0.82 + 1.02 * u);
    knee = 28 + (swingKneeDeg - 28) * u;
    ankleLocal = startAnkle + (midSwingAnkle - startAnkle) * u;
    toeLocal = startToe + (restToeCounter - startToe) * u;
  } else {
    const u = smooth01((t - 0.76) / 0.12);
    hipFwd = strideDeg * (0.20 + 0.85 * u);
    knee = swingKneeDeg + (12 - swingKneeDeg) * u;
    ankleLocal = midSwingAnkle + (endAnkle - midSwingAnkle) * u;
    toeLocal = restToeCounter;
  }

  return {
    upperLeg: legRot(side, rest, hipFwd, abductDeg),
    lowerLeg: [knee, 0, 0],
    foot: [clampDeg(ankleLocal - restFootPitch, -88, 45), 0, 0],
    toe: [clampDeg(toeLocal, -45, 55), 0, 0],
  };
}

export const RIG_ANIMATION_CLIPS: readonly RigAnimationClip[] = [
  {
    id: "t_pose",
    name: "T-Pose / Rest",
    category: "pose",
    durationSec: 1.0,
    loop: true,
    badge: "Bind",
    description: "Clean canonical rest pose for inspection and neutral mesh export.",
    evaluate: () => ({ rotations: {}, rootOffset: [0, 0, 0] }),
  },
  {
    id: "breathing_idle",
    name: "Breathing Idle",
    category: "idle",
    durationSec: 2.8,
    loop: true,
    badge: "Idle",
    description: "Subtle chest breathing, weight shift, and relaxed arms hanging beside hips.",
    evaluate: (p, rest) => {
      const bLow = sinp(p);
      const bMid = sinp(p, 1, -0.35);
      const bHigh = sinp(p, 1, -0.70);
      const sway = sinp(p, 1, 0.7);
      const upperLegL = legRot("L", rest, 2, 1.5);
      const upperLegR = legRot("R", rest, 2, 1.5);
      const rotations: FkPoseMap = {
        hips: [0, sway * 2.0, sway * 1.2],
        spine: [bLow * 1.8, -sway * 1.2, -sway * 0.8],
        chest: [bMid * 2.8, -sway * 0.8, -sway * 0.8],
        upper_chest: [bHigh * 3.4, sway * 0.6, sway * 0.5],
        neck: [-bHigh * 1.8, sway * 1.6, 0],
        head: [-bMid * 1.4, sway * 2.2, sway * 1.0],
        shoulder_L: [0, 0, -4 + bMid * 1.8],
        shoulder_R: [0, 0, 4 - bMid * 1.8],
        upper_arm_L: armRot("L", rest, -72 + bMid * 1.4, 4 + sway * 1.5, 4, 0, -4 + bMid * 1.8),
        upper_arm_R: armRot("R", rest, -72 + bMid * 1.4, 4 - sway * 1.5, 4, 0, -4 + bMid * 1.8),
        lower_arm_L: elbowFlex(rest, "L", 16 + bMid * 2.5),
        lower_arm_R: elbowFlex(rest, "R", 16 + bMid * 2.5),
        hand_L: [0, 0, -4],
        hand_R: [0, 0, 4],
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [4 + sway * 1.8, 0, 0],
        lower_leg_R: [4 - sway * 1.8, 0, 0],
        foot_L: footPitchForWorld(0, 0, upperLegL[0], 4 + sway * 1.8, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, 0, upperLegR[0], 4 - sway * 1.8, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 12 + bMid * 3.5, rest, {
        splayDeg: 2 + bHigh * 1.5,
        cascade: 1.0,
      });
      addFingerCurl(rotations, "R", 12 + bMid * 3.5, rest, {
        splayDeg: 2 + bHigh * 1.5,
        cascade: 1.0,
      });
      return {
        rootOffset: [sway * 0.010, bLow * 0.006, 0],
        rotations,
      };
    },
  },
  {
    id: "happy_idle",
    name: "Happy Idle",
    category: "idle",
    durationSec: 2.4,
    loop: true,
    badge: "Expressive",
    description: "Upbeat bouncing stance with expressive shoulder and head rhythm.",
    evaluate: (p, rest) => {
      const bounce = 0.5 * (1 - cosp(p, 2));
      const bounceMid = 0.5 * (1 - cosp(p, 2, -0.35));
      const sway = sinp(p);
      const shL = -2 + bounce * 4;
      const shR = -2 + bounce * 4;
      const upperLegL = legRot("L", rest, 10 - sway * 4, 2);
      const upperLegR = legRot("R", rest, 10 + sway * 4, 2);
      const lowerLegLX = 18 - sway * 5;
      const lowerLegRX = 18 + sway * 5;
      const rotations: FkPoseMap = {
        hips: [2, sway * 6, sway * 4],
        spine: [-1.5 - bounce * 1.2, -sway * 3.5, -sway * 2.0],
        chest: [-1.5 - bounce * 3.2, -sway * 4.0, -sway * 2.0],
        upper_chest: [-1.0 - bounceMid * 3.8, -sway * 3.5, sway * 1.5],
        neck: [-bounce * 1.5, sway * 3, sway * 2],
        head: [-bounce * 2, sway * 5, sway * 3],
        shoulder_L: shoulderPose("L", shL),
        shoulder_R: shoulderPose("R", shR),
        upper_arm_L: armRot("L", rest, -68 + sway * 4, 8 + sway * 6, 8, 0, shL),
        upper_arm_R: armRot("R", rest, -68 - sway * 4, 8 - sway * 6, 8, 0, shR),
        lower_arm_L: elbowFlex(rest, "L", 34 + bounce * 8),
        lower_arm_R: elbowFlex(rest, "R", 34 + bounce * 8),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [lowerLegLX, 0, 0],
        lower_leg_R: [lowerLegRX, 0, 0],
        foot_L: footPitchForWorld(0, 2, upperLegL[0], lowerLegLX, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, 2, upperLegR[0], lowerLegRX, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 14 + (1 - bounce) * 8, rest, {
        splayDeg: 3 + bounce * 4,
        cascade: 1.0,
        wavePhase: p * 2,
        waveAmpDeg: 4.5,
      });
      addFingerCurl(rotations, "R", 14 + (1 - bounce) * 8, rest, {
        splayDeg: 3 + bounce * 4,
        cascade: 1.0,
        wavePhase: p * 2,
        waveAmpDeg: 4.5,
      });
      return {
        rootOffset: [sway * 0.014, bounce * 0.016 - 0.01, 0],
        rotations,
      };
    },
  },
  {
    id: "standard_walk",
    name: "Standard Walk",
    category: "locomotion",
    durationSec: 1.15,
    loop: true,
    badge: "Walk",
    description: "Balanced stride cycle with natural opposite arm swing and clean knee clearance.",
    evaluate: (p, rest) => {
      const s = sinp(p);
      const c = cosp(p);
      const cLag = cosp(p, 1, -0.55);
      const bounce = 0.5 * (1 - cosp(p, 2));
      const legL = evalWalkLeg(p, rest, "L", 2, 22, 56, 26);
      const legR = evalWalkLeg(p + 0.5, rest, "R", 2, 22, 56, 26);
      const rotations: FkPoseMap = {
        hips: [2, -c * 7, -c * 3.5],
        spine: [1.5 + bounce * 0.8, c * 4.5, c * 1.8],
        chest: [1.2 - bounce * 1.4, c * 4.5, c * 1.2],
        upper_chest: [0.5 - bounce * 1.6, c * 3.0, -c * 0.8],
        neck: [-1.5, -c * 1.5, 0],
        head: [-2, -c * 2, c * 1.2],
        shoulder_L: shoulderPose("L", -3, c * 4),
        shoulder_R: shoulderPose("R", -3, -c * 4),
        // Arms swing in strict opposite phase to legs in sagittal plane (+Z / -Z)
        upper_arm_L: armRot("L", rest, -74, -c * 16, 4, 0, -3),
        upper_arm_R: armRot("R", rest, -74, c * 16, 4, 0, -3),
        lower_arm_L: elbowFlex(rest, "L", 12 + 12 * 0.5 * (1 - cLag)),
        lower_arm_R: elbowFlex(rest, "R", 12 + 12 * 0.5 * (1 + cLag)),
        hand_L: [0, 0, -4 + cLag * 4],
        hand_R: [0, 0, 4 + cLag * 4],
        upper_leg_L: legL.upperLeg,
        upper_leg_R: legR.upperLeg,
        lower_leg_L: legL.lowerLeg,
        lower_leg_R: legR.lowerLeg,
        foot_L: legL.foot,
        foot_R: legR.foot,
        toe_L: legL.toe,
        toe_R: legR.toe,
      };
      addFingerCurl(rotations, "L", 11 + 0.5 * (1 - c) * 6, rest, { splayDeg: 1.5, cascade: 1.0 });
      addFingerCurl(rotations, "R", 11 + 0.5 * (1 + c) * 6, rest, { splayDeg: 1.5, cascade: 1.0 });
      return {
        rootOffset: [c * 0.012, bounce * 0.024 - 0.014, s * 0.06],
        rotations,
      };
    },
  },
  {
    id: "runway_stride",
    name: "Runway Stride",
    category: "locomotion",
    durationSec: 1.25,
    loop: true,
    badge: "Style",
    description: "Confident hip-led catwalk stride with smooth counter-shoulder twist.",
    evaluate: (p, rest) => {
      const s = sinp(p);
      const c = cosp(p);
      const cLag = cosp(p, 1, -0.55);
      const bounce = 0.5 * (1 - cosp(p, 2));
      const legL = evalWalkLeg(p, rest, "L", -2, 24, 52, 24, -2.5);
      const legR = evalWalkLeg(p + 0.5, rest, "R", -2, 24, 52, 24, -2.5);
      const rotations: FkPoseMap = {
        hips: [-2, -c * 11, -c * 6],
        spine: [2.0, c * 6.5, c * 3.5],
        chest: [-1.2 - bounce * 1.5, c * 5.5, c * 2.8],
        upper_chest: [-1.5 - bounce * 1.2, c * 4.0, -c * 1.5],
        neck: [-2, -c * 2, -c * 1],
        head: [-2.5, -c * 3, c * 1.2],
        shoulder_L: shoulderPose("L", -3, c * 4),
        shoulder_R: shoulderPose("R", -3, -c * 4),
        upper_arm_L: armRot("L", rest, -74, -c * 14, 2, 0, -3),
        upper_arm_R: armRot("R", rest, -74, c * 14, 2, 0, -3),
        lower_arm_L: elbowFlex(rest, "L", 12 + 12 * 0.5 * (1 - cLag)),
        lower_arm_R: elbowFlex(rest, "R", 12 + 12 * 0.5 * (1 + cLag)),
        hand_L: [0, 0, -4 + cLag * 4],
        hand_R: [0, 0, 4 + cLag * 4],
        upper_leg_L: legL.upperLeg,
        upper_leg_R: legR.upperLeg,
        lower_leg_L: legL.lowerLeg,
        lower_leg_R: legR.lowerLeg,
        foot_L: legL.foot,
        foot_R: legR.foot,
        toe_L: legL.toe,
        toe_R: legR.toe,
      };
      addFingerCurl(rotations, "L", 10 + 0.5 * (1 - c) * 5, rest, { splayDeg: 3.0, cascade: 1.15 });
      addFingerCurl(rotations, "R", 10 + 0.5 * (1 + c) * 5, rest, { splayDeg: 3.0, cascade: 1.15 });
      return {
        rootOffset: [c * 0.018, bounce * 0.02 - 0.01, s * 0.08],
        rotations,
      };
    },
  },
  {
    id: "athletic_run",
    name: "Athletic Run",
    category: "locomotion",
    durationSec: 0.72,
    loop: true,
    badge: "Sprint",
    description: "Forward-leaning sprint with high knee drive and 85-degree bent elbows.",
    evaluate: (p, rest) => {
      const s = sinp(p);
      const c = cosp(p);
      const cLag = cosp(p, 1, -0.40);
      const runBreath = 0.5 * (1 - cosp(p, 2));
      const flight = runBreath * 0.065 - 0.03;
      const legL = evalWalkLeg(p, rest, "L", 10, 38, 72, 32);
      const legR = evalWalkLeg(p + 0.5, rest, "R", 10, 38, 72, 32);
      const rotations: FkPoseMap = {
        hips: [10, -c * 12, -c * 5],
        spine: [6.0, c * 7.5, -c * 2.2],
        chest: [5.0 - runBreath * 2.2, c * 8.0, c * 2.0],
        upper_chest: [3.0 - runBreath * 2.4, c * 5.5, c * 1.4],
        neck: [-6, -c * 3, 0],
        head: [-8, -c * 3, 0],
        shoulder_L: shoulderPose("L", 2, c * 8),
        shoulder_R: shoulderPose("R", 2, -c * 8),
        upper_arm_L: armRot("L", rest, -66, -c * 38 - 4, 10, -4, 2),
        upper_arm_R: armRot("R", rest, -66, c * 38 - 4, 10, -4, 2),
        lower_arm_L: forearmPose(rest, "L", 72 + 12 * 0.5 * (1 - cLag), -4),
        lower_arm_R: forearmPose(rest, "R", 72 + 12 * 0.5 * (1 + cLag), -4),
        hand_L: [0, 0, -3 + cLag * 3],
        hand_R: [0, 0, 3 + cLag * 3],
        upper_leg_L: legL.upperLeg,
        upper_leg_R: legR.upperLeg,
        lower_leg_L: legL.lowerLeg,
        lower_leg_R: legR.lowerLeg,
        foot_L: legL.foot,
        foot_R: legR.foot,
        toe_L: legL.toe,
        toe_R: legR.toe,
      };
      addFingerCurl(rotations, "L", 26 + 0.5 * (1 - c) * 12, rest, { splayDeg: -1.5, cascade: 0.6 });
      addFingerCurl(rotations, "R", 26 + 0.5 * (1 + c) * 12, rest, { splayDeg: -1.5, cascade: 0.6 });
      return {
        rootOffset: [0, flight, s * 0.09],
        rotations,
      };
    },
  },
  {
    id: "jump_loop",
    name: "Jump & Land",
    category: "action",
    durationSec: 1.25,
    loop: true,
    badge: "Jump",
    description: "Anticipation crouch, airborne tuck apex, and absorbed knee landing.",
    evaluate: (p, rest) => {
      const crouch = smoothPulse(p, 0.14, 0.16) + smoothPulse(p, 0.86, 0.16);
      const air = smoothPulse(p, 0.5, 0.28);
      const takeoff = smoothPulse(p, 0.30, 0.09);
      const y = -crouch * 0.14 + air * 0.28;
      const kneeBend = crouch * 54 + air * 44;
      const hipBend = crouch * 36 + air * 30;
      const hipsX = crouch * 16 - air * 8;
      const isAirborne = air > 0.08;
      const clavLift = air * 20 - crouch * 4;
      const armElev = -66 + air * 94 - crouch * 8;
      const clavLiftL = adaptiveClavicleLift(rest.restArmElevL, clavLift, armElev);
      const clavLiftR = adaptiveClavicleLift(rest.restArmElevR, clavLift, armElev);
      const armSwing = isAirborne ? air * 16 : -crouch * 32;
      const armYaw = isAirborne ? 6 : 0;
      const upperLegL = legRot("L", rest, hipBend, 3);
      const upperLegR = legRot("R", rest, hipBend, 3);
      const footWorldPitch = isAirborne ? air * 14 + takeoff * 16 : takeoff * 12;
      const rotations: FkPoseMap = {
        hips: [hipsX, 0, 0],
        spine: [crouch * 9 - air * 5, 0, 0],
        chest: [crouch * 7 - air * 6.5, 0, 0],
        upper_chest: [crouch * 4 - air * 6.5, 0, 0],
        neck: [-crouch * 5 + air * 3, 0, 0],
        head: [-crouch * 7 + air * 3, 0, 0],
        shoulder_L: shoulderPose("L", clavLiftL, 0, -air * 12),
        shoulder_R: shoulderPose("R", clavLiftR, 0, -air * 12),
        upper_arm_L: armRot("L", rest, armElev, armSwing, armYaw, -air * 30, clavLiftL),
        upper_arm_R: armRot("R", rest, armElev, armSwing, armYaw, -air * 30, clavLiftR),
        lower_arm_L: forearmPose(rest, "L", 20 + air * 6, -air * 10),
        lower_arm_R: forearmPose(rest, "R", 20 + air * 6, -air * 10),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [kneeBend, 0, 0],
        lower_leg_R: [kneeBend, 0, 0],
        foot_L: footPitchForWorld(footWorldPitch, hipsX, upperLegL[0], kneeBend, rest.restFootPitchL),
        foot_R: footPitchForWorld(footWorldPitch, hipsX, upperLegR[0], kneeBend, rest.restFootPitchR),
        toe_L: toeCounterBend(footWorldPitch, rest.restToeCounterL),
        toe_R: toeCounterBend(footWorldPitch, rest.restToeCounterR),
      };
      const fingerOpts: FingerArticulationOptions = {
        splayDeg: 2 + air * 9 - crouch * 2,
        cascade: 0.9,
      };
      addFingerCurl(rotations, "L", 10 + crouch * 16 - air * 4, rest, fingerOpts);
      addFingerCurl(rotations, "R", 10 + crouch * 16 - air * 4, rest, fingerOpts);
      return {
        rootOffset: [0, y, 0],
        rotations,
      };
    },
  },
  {
    id: "friendly_wave",
    name: "Friendly Wave",
    category: "action",
    durationSec: 1.7,
    loop: true,
    badge: "Gesture",
    description: "Natural raised-hand greeting wave with relaxed left posture.",
    evaluate: (p, rest) => {
      const wave = sinp(p, 2);
      const waveLag = sinp(p, 2, -0.55);
      const breathe = sinp(p);
      const upperLegL = legRot("L", rest, 3, 2);
      const upperLegR = legRot("R", rest, 3, 2);
      const waveArmElev = -10 + wave * 4;
      const clavLiftL = adaptiveClavicleLift(rest.restArmElevL, 8, waveArmElev);
      const rotations: FkPoseMap = {
        hips: [0, -6 + breathe * 2, 2],
        spine: [breathe * 1.2, 4.5, -2.2 - wave * 0.8],
        chest: [-1.5 + breathe * 2.0, 5.5 + wave * 1.2, -2.5 - wave * 1.2],
        upper_chest: [-2.0 + breathe * 2.4, 6.0 + wave * 1.5, -2.0 - wave * 1.4],
        neck: [-2, 4, 2],
        head: [-2, 6, 2 + wave * 3],
        shoulder_L: shoulderPose("L", clavLiftL, 0, -20),
        shoulder_R: shoulderPose("R", -4, 0, 0),
        upper_arm_L: armRot("L", rest, waveArmElev, 0, 14, -44, clavLiftL),
        lower_arm_L: forearmPose(rest, "L", 80 + wave * 10, -14),
        hand_L: [0, waveLag * 6, -waveLag * 14],
        upper_arm_R: armRot("R", rest, -76, 4, 6, 0, -4),
        lower_arm_R: elbowFlex(rest, "R", 18),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [6, 0, 0],
        lower_leg_R: [6, 0, 0],
        foot_L: footPitchForWorld(0, 0, upperLegL[0], 6, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, 0, upperLegR[0], 6, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      // Keep waving left hand open & straight (0 deg distal curl) with subtle MCP splay; natural relaxed cascade on right hand
      addFingerCurl(rotations, "L", 0, rest, { splayDeg: 7 + wave * 2.5, mcpOnly: true });
      addFingerCurl(rotations, "R", 13 + breathe * 3, rest, { splayDeg: 2, cascade: 1.0 });
      return {
        rootOffset: [0, breathe * 0.005, 0],
        rotations,
      };
    },
  },
  {
    id: "boxing_combo",
    name: "Boxing Jab-Cross",
    category: "combat",
    durationSec: 1.3,
    loop: true,
    badge: "Combat",
    description: "Athletic guard stance throwing crisp alternating left jab and cross.",
    evaluate: (p, rest) => {
      const jab = smoothPulse(p, 0.25, 0.21);
      const cross = smoothPulse(p, 0.68, 0.22);
      const bounce = 0.5 * (1 - cosp(p, 2));
      const twist = cross * 26 - jab * 14;
      const guardCrunch = 1 - Math.max(jab, cross);
      const upperLegL = legRot("L", rest, 24, 6);
      const upperLegR = legRot("R", rest, 16, 6);
      const rotations: FkPoseMap = {
        hips: [6, -18 + twist * 0.6, 0],
        spine: [5.5 + guardCrunch * 2, twist * 0.45, -twist * 0.08],
        chest: [4.5 + guardCrunch * 2.5, twist * 0.50, -twist * 0.10],
        upper_chest: [2.5 + guardCrunch * 2.0, twist * 0.45, twist * 0.08],
        neck: [-4, -twist * 0.4, 0],
        head: [-7, -twist * 0.55, 0],
        shoulder_L: [0, jab * 8, 4],
        shoulder_R: [0, -cross * 8, -4],
        upper_arm_L: armRot("L", rest, -54 + jab * 46, 14 - jab * 14, 38 + jab * 42, -22 + jab * 8, 4),
        lower_arm_L: forearmPose(rest, "L", 84 - jab * 66, -4),
        upper_arm_R: armRot("R", rest, -54 + cross * 46, 14 - cross * 14, 38 + cross * 42, -22 + cross * 8, 4),
        lower_arm_R: forearmPose(rest, "R", 84 - cross * 66, -4),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [42, 0, 0],
        lower_leg_R: [34, 0, 0],
        foot_L: footPitchForWorld(0, 6, upperLegL[0], 42, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, 6, upperLegR[0], 34, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 60 + jab * 10, rest, {
        splayDeg: -1.5,
        cascade: 0.15,
        thumbCurlScale: 1.05,
      });
      addFingerCurl(rotations, "R", 60 + cross * 10, rest, {
        splayDeg: -1.5,
        cascade: 0.15,
        thumbCurlScale: 1.05,
      });
      return {
        rootOffset: [0, bounce * 0.015 - 0.03, 0],
        rotations,
      };
    },
  },
  {
    id: "hero_squat",
    name: "Power Squat",
    category: "action",
    durationSec: 1.85,
    loop: true,
    badge: "Fitness",
    description: "Full-range squat depth test highlighting hip, knee, and spine skinning.",
    evaluate: (p, rest) => {
      const d = 0.5 * (1 - cosp(p));
      const hipsX = d * 24;
      const shD = d * 3;
      const upperLegL = legRot("L", rest, d * 78 + 4, 6 + d * 6);
      const upperLegR = legRot("R", rest, d * 78 + 4, 6 + d * 6);
      const lowerLegX = d * 84 + 6;
      const rotations: FkPoseMap = {
        hips: [hipsX, 0, 0],
        spine: [d * 16, 0, 0],
        chest: [d * 5, 0, 0],
        upper_chest: [-d * 2, 0, 0],
        neck: [-d * 9, 0, 0],
        head: [-d * 11, 0, 0],
        shoulder_L: shoulderPose("L", shD, 0),
        shoulder_R: shoulderPose("R", shD, 0),
        upper_arm_L: armRot("L", rest, -72 + d * 68, 0, d * 58, -12 * d, shD),
        upper_arm_R: armRot("R", rest, -72 + d * 68, 0, d * 58, -12 * d, shD),
        lower_arm_L: elbowFlex(rest, "L", 14 + d * 18),
        lower_arm_R: elbowFlex(rest, "R", 14 + d * 18),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [lowerLegX, 0, 0],
        lower_leg_R: [lowerLegX, 0, 0],
        foot_L: footPitchForWorld(0, hipsX, upperLegL[0], lowerLegX, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, hipsX, upperLegR[0], lowerLegX, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 12 + d * 6, rest, { splayDeg: 2 + d * 4, cascade: 1.0 });
      addFingerCurl(rotations, "R", 12 + d * 6, rest, { splayDeg: 2 + d * 4, cascade: 1.0 });
      return {
        rootOffset: [0, -d * 0.28, -d * 0.04],
        rotations,
      };
    },
  },
  {
    id: "victory_cheer",
    name: "Victory Cheer",
    category: "action",
    durationSec: 1.6,
    loop: true,
    badge: "Emote",
    description: "Dual-arm celebration pump with upbeat torso arch.",
    evaluate: (p, rest) => {
      const pump = 0.5 * (1 + sinp(p, 2));
      const sway = sinp(p);
      const clavLift = 13 + pump * 3;
      const cheerArmElev = 22 + pump * 12;
      const clavLiftL = adaptiveClavicleLift(rest.restArmElevL, clavLift, cheerArmElev);
      const clavLiftR = adaptiveClavicleLift(rest.restArmElevR, clavLift, cheerArmElev);
      const upperLegL = legRot("L", rest, 8 - pump * 4, 4);
      const upperLegR = legRot("R", rest, 8 - pump * 4, 4);
      const lowerLegX = 14 - pump * 6;
      const rotations: FkPoseMap = {
        hips: [-4, sway * 5, sway * 3],
        spine: [-3.0 - pump * 1.5, -sway * 3.0, -sway * 1.2],
        chest: [-3.0 - pump * 2.5, -sway * 2.0, sway * 1.0],
        upper_chest: [-1.5 - pump * 2.5, sway * 1.5, sway * 1.2],
        neck: [-3 - pump * 2, sway * 2, 0],
        head: [-4 - pump * 2, sway * 4, 0],
        shoulder_L: shoulderPose("L", clavLiftL, 0, -14),
        shoulder_R: shoulderPose("R", clavLiftR, 0, -14),
        upper_arm_L: armRot("L", rest, cheerArmElev, 0, 14, -36, clavLiftL),
        upper_arm_R: armRot("R", rest, cheerArmElev, 0, 14, -36, clavLiftR),
        lower_arm_L: forearmPose(rest, "L", 42 - pump * 12, -10),
        lower_arm_R: forearmPose(rest, "R", 42 - pump * 12, -10),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [lowerLegX, 0, 0],
        lower_leg_R: [lowerLegX, 0, 0],
        foot_L: footPitchForWorld(0, -4, upperLegL[0], lowerLegX, rest.restFootPitchL),
        foot_R: footPitchForWorld(0, -4, upperLegR[0], lowerLegX, rest.restFootPitchR),
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 10 + (1 - pump) * 16, rest, {
        splayDeg: 3 + pump * 8,
        cascade: 0.85,
        wavePhase: p * 2,
        waveAmpDeg: 3,
      });
      addFingerCurl(rotations, "R", 10 + (1 - pump) * 16, rest, {
        splayDeg: 3 + pump * 8,
        cascade: 0.85,
        wavePhase: p * 2,
        waveAmpDeg: 3,
      });
      return {
        rootOffset: [0, pump * 0.03, 0],
        rotations,
      };
    },
  },
  {
    id: "hip_hop_groove",
    name: "Hip-Hop Groove",
    category: "action",
    durationSec: 1.4,
    loop: true,
    badge: "Dance",
    description: "Rhythmic downbeat groove with shoulder pop and knee bounce.",
    evaluate: (p, rest) => {
      const groove = 0.5 * (1 + sinp(p, 2));
      const chestPop = 0.5 * (1 + sinp(p, 2, -0.45));
      const side = sinp(p);
      const hipsRoll = side * 7;
      const shL = 2.5 + 5.5 * Math.tanh(side * 2.5);
      const shR = 2.5 - 5.5 * Math.tanh(side * 2.5);
      const hipBend = 14 + groove * 10;
      const kneeBend = 26 + groove * 18;
      const upperLegL = legRot("L", rest, hipBend, 4);
      const upperLegR = legRot("R", rest, hipBend, 4);
      const footLX = footPitchForWorld(0, 8, upperLegL[0], kneeBend, rest.restFootPitchL)[0];
      const footRX = footPitchForWorld(0, 8, upperLegR[0], kneeBend, rest.restFootPitchR)[0];
      const rotations: FkPoseMap = {
        hips: [8, side * 14, hipsRoll],
        spine: [5.0 + groove * 2.0, -side * 8.0, -side * 4.5],
        chest: [2.0 - chestPop * 6.5, -side * 6.0, side * 3.5],
        upper_chest: [3.0 + chestPop * 5.5, -side * 5.0, side * 4.0],
        neck: [groove * 2.5, side * 4, -side * 2],
        head: [groove * 3.5, side * 6, -side * 3],
        shoulder_L: shoulderPose("L", shL),
        shoulder_R: shoulderPose("R", shR),
        upper_arm_L: armRot("L", rest, -58 + groove * 10, 18 + side * 8, 12, 0, shL),
        upper_arm_R: armRot("R", rest, -58 + groove * 10, 18 - side * 8, 12, 0, shR),
        lower_arm_L: elbowFlex(rest, "L", 46 + groove * 10),
        lower_arm_R: elbowFlex(rest, "R", 46 + groove * 10),
        upper_leg_L: upperLegL,
        upper_leg_R: upperLegR,
        lower_leg_L: [kneeBend, 0, 0],
        lower_leg_R: [kneeBend, 0, 0],
        foot_L: [footLX, 0, -hipsRoll],
        foot_R: [footRX, 0, -hipsRoll],
        toe_L: toeCounterBend(0, rest.restToeCounterL),
        toe_R: toeCounterBend(0, rest.restToeCounterR),
      };
      addFingerCurl(rotations, "L", 14 + groove * 14, rest, {
        splayDeg: 3 + (1 - groove) * 5,
        cascade: 1.05,
        wavePhase: p * 2,
        waveAmpDeg: 6,
      });
      addFingerCurl(rotations, "R", 14 + groove * 14, rest, {
        splayDeg: 3 + (1 - groove) * 5,
        cascade: 1.05,
        wavePhase: p * 2,
        waveAmpDeg: 6,
      });
      return {
        rootOffset: [side * 0.022, -groove * 0.04, 0],
        rotations,
      };
    },
  },
];

export function evaluateRigAnimationPose(
  clip: RigAnimationClip,
  phase01: number,
  params: AnimationPlaybackParams,
  restProfile: RigRestProfile = DEFAULT_T_POSE_REST_PROFILE,
): EvaluatedAnimationPose {
  const wrappedPhase = ((phase01 % 1) + 1) % 1;
  const raw = clip.evaluate(wrappedPhase, restProfile);
  const energy = Number.isFinite(params.energy) ? Math.max(0.1, params.energy) : 1.0;

  const rotations: FkPoseMap = {};
  for (const [boneName, rot] of Object.entries(raw.rotations)) {
    const targetName = params.mirror ? canonicalMirrorBoneName(boneName) : boneName;
    const mirrorSign = params.mirror ? -1 : 1;
    let rx = (rot[0] ?? 0) * energy;
    let ry = (rot[1] ?? 0) * energy * mirrorSign;
    let rz = (rot[2] ?? 0) * energy * mirrorSign;

    // Keep anatomically neutral arm drop & leveled tiptoe foot offsets full-strength even at low energy
    if (
      (targetName === "upper_arm_L" || targetName === "upper_arm_R") &&
      clip.id !== "t_pose" &&
      Math.abs(energy - 1) > 1e-4
    ) {
      const neutral = armRot(targetName === "upper_arm_L" ? "L" : "R", restProfile, -72, 0, 0);
      const my = (rot[1] ?? 0) * mirrorSign;
      const mz = (rot[2] ?? 0) * mirrorSign;
      rx = neutral[0] + ((rot[0] ?? 0) - neutral[0]) * energy;
      ry = neutral[1] + (my - neutral[1]) * energy;
      rz = neutral[2] + (mz - neutral[2]) * energy;
    } else if (
      (targetName === "foot_L" || targetName === "foot_R") &&
      clip.id !== "t_pose" &&
      Math.abs(energy - 1) > 1e-4
    ) {
      const restFoot =
        targetName === "foot_L" ? restProfile.restFootPitchL : restProfile.restFootPitchR;
      if (Math.abs(restFoot) > 1e-4) {
        const neutralFoot = -restFoot;
        rx = neutralFoot + ((rot[0] ?? 0) - neutralFoot) * energy;
      }
    } else if (
      (targetName === "toe_L" || targetName === "toe_R") &&
      clip.id !== "t_pose" &&
      Math.abs(energy - 1) > 1e-4
    ) {
      const restToe =
        targetName === "toe_L" ? restProfile.restToeCounterL : restProfile.restToeCounterR;
      if (Math.abs(restToe) > 1e-4) {
        rx = restToe + ((rot[0] ?? 0) - restToe) * energy;
      }
    }

    rotations[targetName] = [rx, ry, rz];
  }

  // Mixamo-style Character Arm-Space offset via local-Z quaternion postmultiply (matches armRot abduction plane without gimbal twist)
  if (Math.abs(params.armSpaceDeg) > 1e-4 && clip.id !== "t_pose") {
    const rad = THREE.MathUtils.degToRad(params.armSpaceDeg);
    for (const [bKey, dir] of [
      ["upper_arm_L", 1],
      ["upper_arm_R", -1],
    ] as const) {
      const cur = rotations[bKey] ?? [0, 0, 0];
      _tmpEuler.set(
        THREE.MathUtils.degToRad(cur[0] ?? 0),
        THREE.MathUtils.degToRad(cur[1] ?? 0),
        THREE.MathUtils.degToRad(cur[2] ?? 0),
        "XYZ",
      );
      _tmpQ2.setFromEuler(_tmpEuler);
      _tmpQ1.setFromAxisAngle(_fwdZ, dir * rad);
      _tmpQ2.multiply(_tmpQ1);
      _tmpEuler.setFromQuaternion(_tmpQ2, "XYZ");
      rotations[bKey] = [
        THREE.MathUtils.radToDeg(_tmpEuler.x),
        THREE.MathUtils.radToDeg(_tmpEuler.y),
        THREE.MathUtils.radToDeg(_tmpEuler.z),
      ];
    }
  }

  const rawOff = raw.rootOffset ?? [0, 0, 0];
  const offX = (rawOff[0] ?? 0) * energy * (params.mirror ? -1 : 1);
  const offY = (rawOff[1] ?? 0) * energy;
  let offZ = (rawOff[2] ?? 0) * energy;
  if (!params.inPlace && clip.category === "locomotion" && !clip.hasNativeRootMotion) {
    const strideMeters = clip.id === "athletic_run" ? 2.2 : clip.id === "runway_stride" ? 1.25 : 1.35;
    const linearPhase = phase01 >= 1 && Math.abs(phase01 - 1) < 1e-6 ? 1 : wrappedPhase;
    offZ += (linearPhase - 0.5) * strideMeters * energy;
  }
  const rootOffset: Vec3 = params.inPlace ? [0, offY, 0] : [offX, offY, offZ];

  return { rotations, rootOffset };
}

/**
 * Smoothly crossfade between two evaluated animation poses using smoothstep root-offset
 * interpolation and shortest-arc quaternion slerp across all present bones.
 */
export function blendEvaluatedPoses(
  from: EvaluatedAnimationPose,
  to: EvaluatedAnimationPose,
  alpha01: number,
): EvaluatedAnimationPose {
  const t = smooth01(alpha01);
  const rootOffset: Vec3 = [
    from.rootOffset[0] + (to.rootOffset[0] - from.rootOffset[0]) * t,
    from.rootOffset[1] + (to.rootOffset[1] - from.rootOffset[1]) * t,
    from.rootOffset[2] + (to.rootOffset[2] - from.rootOffset[2]) * t,
  ];
  const rotations: FkPoseMap = {};
  const boneNames = new Set([...Object.keys(from.rotations), ...Object.keys(to.rotations)]);

  for (const boneName of boneNames) {
    const rA = from.rotations[boneName] ?? [0, 0, 0];
    const rB = to.rotations[boneName] ?? [0, 0, 0];
    if (t <= 0) {
      rotations[boneName] = [rA[0], rA[1], rA[2]];
      continue;
    }
    if (t >= 1) {
      rotations[boneName] = [rB[0], rB[1], rB[2]];
      continue;
    }
    _tmpEuler.set(
      THREE.MathUtils.degToRad(rA[0]),
      THREE.MathUtils.degToRad(rA[1]),
      THREE.MathUtils.degToRad(rA[2]),
      "XYZ",
    );
    _tmpQ1.setFromEuler(_tmpEuler);
    _tmpEuler.set(
      THREE.MathUtils.degToRad(rB[0]),
      THREE.MathUtils.degToRad(rB[1]),
      THREE.MathUtils.degToRad(rB[2]),
      "XYZ",
    );
    _tmpQ2.setFromEuler(_tmpEuler);
    if (_tmpQ1.dot(_tmpQ2) < 0) {
      _tmpQ2.set(-_tmpQ2.x, -_tmpQ2.y, -_tmpQ2.z, -_tmpQ2.w);
    }
    _tmpQ1.slerp(_tmpQ2, t);
    _tmpEuler.setFromQuaternion(_tmpQ1, "XYZ");
    rotations[boneName] = [
      THREE.MathUtils.radToDeg(_tmpEuler.x),
      THREE.MathUtils.radToDeg(_tmpEuler.y),
      THREE.MathUtils.radToDeg(_tmpEuler.z),
    ];
  }

  return { rotations, rootOffset };
}
