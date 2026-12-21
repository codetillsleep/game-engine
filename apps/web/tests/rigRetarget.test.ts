import * as THREE from "three";
import { beforeAll, describe, expect, it } from "vitest";
import {
  DEFAULT_ANIMATION_PARAMS,
  DEFAULT_T_POSE_REST_PROFILE,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
  type RigRestProfile,
} from "../src/lib/rigAnimations";
import {
  buildCachedRigMesh,
  estimateInitialRigMarkers,
  fitMixamoRigFromMarkers,
  resolveCanonicalHCoreBoneName,
  resolveSkinWeightsCached,
} from "../src/lib/rigEditor";
import { exportRiggedCharacterToGlb } from "../src/lib/rigExport";
import {
  createSampleBvhMotion,
  importMotionFromBvhText,
  importMotionFromGlbBuffer,
  rebuildImportedMotionSession,
} from "../src/lib/rigRetarget";
import { createDefaultDemoHumanoidGroup } from "../src/lib/viewport";

beforeAll(() => {
  if (typeof globalThis.FileReader === "undefined") {
    class NodeFileReaderPolyfill {
      result: string | ArrayBuffer | null = null;
      onloadend: (() => void) | null = null;
      onerror: ((err: unknown) => void) | null = null;

      readAsArrayBuffer(blob: Blob): void {
        blob
          .arrayBuffer()
          .then((buf) => {
            this.result = buf;
            this.onloadend?.();
          })
          .catch((err) => {
            this.onerror?.(err);
          });
      }
    }
    (globalThis as unknown as { FileReader: unknown }).FileReader = NodeFileReaderPolyfill;
  }
});

/**
 * Minimal T-pose humanoid BVH in centimeter units (hips Y=95cm),
 * raising LeftArm by +45 deg around Z while translating hips +80cm forward along +Z.
 */
function makeSampleBvh(names?: Partial<Record<string, string>>): string {
  const n = (k: string, def: string) => names?.[k] ?? def;
  const lines = [
    "HIERARCHY",
    `ROOT ${n("hips", "Hips")}`,
    "{",
    "  OFFSET 0.0 95.0 0.0",
    "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
    `  JOINT ${n("spine", "LowerBack")}`,
    "  {",
    "    OFFSET 0.0 15.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    `    JOINT ${n("chest", "Thorax")}`,
    "    {",
    "      OFFSET 0.0 20.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    `      JOINT ${n("neck", "Neck")}`,
    "      {",
    "        OFFSET 0.0 18.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    `        JOINT ${n("head", "Head")}`,
    "        {",
    "          OFFSET 0.0 12.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    "          End Site",
    "          {",
    "            OFFSET 0.0 18.0 0.0",
    "          }",
    "        }",
    "      }",
    `      JOINT ${n("upper_arm_L", "lShldr")}`,
    "      {",
    "        OFFSET 18.0 12.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    `        JOINT ${n("lower_arm_L", "lForeArm")}`,
    "        {",
    "          OFFSET 28.0 0.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    `          JOINT ${n("hand_L", "lHand")}`,
    "          {",
    "            OFFSET 25.0 0.0 0.0",
    "            CHANNELS 3 Zrotation Xrotation Yrotation",
    "            End Site",
    "            {",
    "              OFFSET 12.0 0.0 0.0",
    "            }",
    "          }",
    "        }",
    "      }",
    `      JOINT ${n("upper_arm_R", "rShldr")}`,
    "      {",
    "        OFFSET -18.0 12.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    `        JOINT ${n("lower_arm_R", "rForeArm")}`,
    "        {",
    "          OFFSET -28.0 0.0 0.0",
    "          CHANNELS 3 Zrotation Xrotation Yrotation",
    "          End Site",
    "          {",
    "            OFFSET -25.0 0.0 0.0",
    "          }",
    "        }",
    "      }",
    "    }",
    "  }",
    `  JOINT ${n("upper_leg_L", "lThigh")}`,
    "  {",
    "    OFFSET 10.0 -5.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    `    JOINT ${n("lower_leg_L", "lShin")}`,
    "    {",
    "      OFFSET 0.0 -45.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    `      JOINT ${n("foot_L", "lFoot")}`,
    "      {",
    "        OFFSET 0.0 -45.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    "        End Site",
    "        {",
    "          OFFSET 0.0 0.0 15.0",
    "        }",
    "      }",
    "    }",
    "  }",
    `  JOINT ${n("upper_leg_R", "rThigh")}`,
    "  {",
    "    OFFSET -10.0 -5.0 0.0",
    "    CHANNELS 3 Zrotation Xrotation Yrotation",
    `    JOINT ${n("lower_leg_R", "rShin")}`,
    "    {",
    "      OFFSET 0.0 -45.0 0.0",
    "      CHANNELS 3 Zrotation Xrotation Yrotation",
    `      JOINT ${n("foot_R", "rFoot")}`,
    "      {",
    "        OFFSET 0.0 -45.0 0.0",
    "        CHANNELS 3 Zrotation Xrotation Yrotation",
    "        End Site",
    "        {",
    "          OFFSET 0.0 0.0 15.0",
    "        }",
    "      }",
    "    }",
    "  }",
    "}",
    "MOTION",
    "Frames: 5",
    "Frame Time: 0.1",
  ];

  // 16 joints total: root(6) + 15 joints(3 each) = 51 floats per frame
  const zero15 = new Array<number>(15 * 3).fill(0);
  for (let f = 0; f < 5; f += 1) {
    const t = f / 4;
    const vals = [0, 95, t * 80, 0, 0, 0, ...zero15];
    // lShldr is joint index 5 (hips=0, spine=1, chest=2, neck=3, head=4, lShldr=5) -> offset 6 + 4*3 = 18
    vals[18] = t * 45; // Zrotation raises left arm +45 deg
    // lForeArm bend around Y -> offset 6 + 5*3 = 21
    vals[21 + 2] = -t * 30;
    // lThigh forward swing Xrotation -> joint index 10 -> offset 6 + 9*3 = 33
    vals[34] = -t * 25;
    lines.push(vals.join(" "));
  }
  return lines.join("\n");
}

function degEulerToWorldDir(rotDeg: readonly [number, number, number], restDir: [number, number, number]): THREE.Vector3 {
  const e = new THREE.Euler(
    THREE.MathUtils.degToRad(rotDeg[0]),
    THREE.MathUtils.degToRad(rotDeg[1]),
    THREE.MathUtils.degToRad(rotDeg[2]),
    "XYZ",
  );
  return new THREE.Vector3(restDir[0], restDir[1], restDir[2]).normalize().applyEuler(e);
}

describe("rigRetarget BYO motion (.BVH / .GLB)", () => {
  it("resolves CMU, Mixamo, Rigify, and Unreal bone aliases cleanly", () => {
    expect(resolveCanonicalHCoreBoneName("mixamorig:Hips")).toBe("hips");
    expect(resolveCanonicalHCoreBoneName("mixamorig:LeftArm")).toBe("upper_arm_L");
    expect(resolveCanonicalHCoreBoneName("mixamorig:LeftShoulder")).toBe("shoulder_L");
    expect(resolveCanonicalHCoreBoneName("DEF-upper_arm.L")).toBe("upper_arm_L");
    expect(resolveCanonicalHCoreBoneName("Armature|lShldr")).toBe("upper_arm_L");
    expect(resolveCanonicalHCoreBoneName("LowerBack")).toBe("spine");
    expect(resolveCanonicalHCoreBoneName("Thorax")).toBe("chest");
    expect(resolveCanonicalHCoreBoneName("rThigh")).toBe("upper_leg_R");
    expect(resolveCanonicalHCoreBoneName("Bip01_Pelvis")).toBe("hips");
  });

  it("retargets centimeter BVH motion onto T-pose and A-pose characters with normalized meter root motion", () => {
    const res = importMotionFromBvhText(makeSampleBvh(), "cmu_walk_raise.bvh", {
      loopBlendSec: 0,
      clavicleAssist: false,
    });
    expect(res.sourceFormat).toBe("bvh");
    expect(res.clips.length).toBe(1);
    expect(res.mappedBoneNames.length).toBeGreaterThanOrEqual(14);

    const clip = res.clips[0]!;
    expect(clip.isImported).toBe(true);
    expect(clip.hasNativeRootMotion).toBe(true);
    expect(clip.category).toBe("imported");
    expect(clip.durationSec).toBeCloseTo(0.4, 2);

    const aPoseRest: RigRestProfile = {
      ...DEFAULT_T_POSE_REST_PROFILE,
      restArmElevL: -47,
      restArmElevR: -47,
    };

    const tEnd = evaluateRigAnimationPose(
      clip,
      0.999,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: false },
      DEFAULT_T_POSE_REST_PROFILE,
    );
    const aEnd = evaluateRigAnimationPose(
      clip,
      0.999,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: false },
      aPoseRest,
    );
    const tInPlace = evaluateRigAnimationPose(
      clip,
      0.999,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: true },
      DEFAULT_T_POSE_REST_PROFILE,
    );

    // Root motion scaled from 80cm (~0.80m) down to meter space (NOT ~80m!)
    expect(tEnd.rootOffset[2]).toBeGreaterThan(0.5);
    expect(tEnd.rootOffset[2]).toBeLessThan(1.5);
    expect(tInPlace.rootOffset[2]).toBe(0);

    // World-space left arm direction matches between T-pose target and -47 deg A-pose target
    const radA = THREE.MathUtils.degToRad(-47);
    const aRestDir: [number, number, number] = [Math.cos(radA), Math.sin(radA), 0];
    const wDirT = degEulerToWorldDir(tEnd.rotations.upper_arm_L ?? [0, 0, 0], [1, 0, 0]);
    const wDirA = degEulerToWorldDir(aEnd.rotations.upper_arm_L ?? [0, 0, 0], aRestDir);
    expect(wDirT.y).toBeGreaterThan(0.5);
    expect(wDirT.distanceTo(wDirA)).toBeLessThan(0.05);

    // All rotations finite
    for (const rot of Object.values(aEnd.rotations)) {
      expect(Number.isFinite(rot[0])).toBe(true);
      expect(Number.isFinite(rot[1])).toBe(true);
      expect(Number.isFinite(rot[2])).toBe(true);
    }
  });

  it("handles BVH bone names containing colons and dots (mixamorig:Hips, upper_arm.L)", () => {
    const bvh = makeSampleBvh({
      hips: "mixamorig:Hips",
      spine: "mixamorig:Spine",
      chest: "mixamorig:Spine1",
      neck: "mixamorig:Neck",
      head: "mixamorig:Head",
      upper_arm_L: "upper_arm.L",
      lower_arm_L: "forearm.L",
      hand_L: "hand.L",
      upper_arm_R: "upper_arm.R",
      lower_arm_R: "forearm.R",
      upper_leg_L: "thigh.L",
      lower_leg_L: "shin.L",
      foot_L: "foot.L",
      upper_leg_R: "thigh.R",
      lower_leg_R: "shin.R",
      foot_R: "foot.R",
    });
    const res = importMotionFromBvhText(bvh, "colon_dots.bvh", { loopBlendSec: 0 });
    expect(res.mappedBoneNames).toContain("hips");
    expect(res.mappedBoneNames).toContain("upper_arm_L");
    const endPose = evaluateRigAnimationPose(res.clips[0]!, 0.999, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    expect(Math.abs(endPose.rotations.upper_arm_L?.[2] ?? 0)).toBeGreaterThan(30);
  });

  it("round-trips a rigged GLB animation clip through retargeting and re-export", async () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(group), group, {
      skeletonLod: "standard_65",
    });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const walk = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk")!;

    const exportedGlb = await exportRiggedCharacterToGlb(group, cached, rig, weights, {
      naming: "mixamo",
      clip: walk,
      fps: 24,
    });

    const retargeted = await importMotionFromGlbBuffer(exportedGlb, "walk_roundtrip.glb");
    expect(retargeted.sourceFormat).toBe("glb");
    expect(retargeted.clips.length).toBe(1);
    expect(retargeted.mappedBoneNames.length).toBeGreaterThanOrEqual(18);

    const importedWalk = retargeted.clips[0]!;
    const p0 = evaluateRigAnimationPose(importedWalk, 0.0, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    const p25 = evaluateRigAnimationPose(importedWalk, 0.25, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    const legDelta = Math.abs((p25.rotations.upper_leg_L?.[0] ?? 0) - (p0.rotations.upper_leg_L?.[0] ?? 0));
    expect(legDelta).toBeGreaterThan(5);

    const reexportedGlb = await exportRiggedCharacterToGlb(group, cached, rig, weights, {
      naming: "unity",
      clip: importedWalk,
      fps: 24,
    });
    expect(reexportedGlb.byteLength).toBeGreaterThan(1000);
  });

  it("throws descriptive errors on malformed BVH and animation-less GLB files", async () => {
    expect(() => importMotionFromBvhText("NOT A BVH FILE", "broken.bvh")).toThrow(/valid BVH/i);

    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(group), group, {
      skeletonLod: "no_fingers_22",
    });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const staticGlb = await exportRiggedCharacterToGlb(group, cached, rig, weights, {
      naming: "mixamo",
      clip: null,
    });
    await expect(importMotionFromGlbBuffer(staticGlb, "static.glb")).rejects.toThrow(/no animation clips/i);
  });

  it("auto-aligns backward-facing (-Z) BVH skeletons to +Z forward and applies manual yawOffsetDeg", () => {
    // Flip all non-zero X offsets atomically to represent a character facing -Z (Left arm on -X, Right arm on +X)
    const flippedBvh = makeSampleBvh().replace(
      /OFFSET (-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)/g,
      (_, x: string, y: string, z: string) => `OFFSET ${-Number(x)} ${y} ${z}`,
    );

    const res = importMotionFromBvhText(flippedBvh, "backward_facing.bvh", { loopBlendSec: 0 });
    const session = res.sessions[0]!;
    expect(session.autoFacingYawDeg).toBe(180);

    const endAuto = evaluateRigAnimationPose(
      session.clip,
      0.999,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: false },
      DEFAULT_T_POSE_REST_PROFILE,
    );
    // Original +80cm Z travel rotated by 180 deg becomes negative Z
    expect(endAuto.rootOffset[2]).toBeLessThan(-0.5);

    const rotated90 = rebuildImportedMotionSession(session, {
      settings: { yawOffsetDeg: 90, loopBlendSec: 0 },
    });
    const end90 = evaluateRigAnimationPose(
      rotated90.clip,
      0.999,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: false },
      DEFAULT_T_POSE_REST_PROFILE,
    );
    expect(Math.abs(end90.rootOffset[0])).toBeGreaterThan(0.5);
  });

  it("supports non-destructive trimming and seamless loop crossfading", () => {
    const res = importMotionFromBvhText(makeSampleBvh(), "trim_loop.bvh", {
      loopBlendSec: 0,
    });
    const session = res.sessions[0]!;
    expect(session.rawDurationSec).toBeCloseTo(0.4, 2);

    const trimmed = rebuildImportedMotionSession(session, {
      settings: { trimStart01: 0.25, trimEnd01: 0.75, loopBlendSec: 0 },
    });
    expect(trimmed.clip.durationSec).toBeCloseTo(0.2, 2);

    const looped = rebuildImportedMotionSession(session, {
      settings: { trimStart01: 0, trimEnd01: 1, loopBlendSec: 0.2 },
    });
    const pStart = evaluateRigAnimationPose(
      looped.clip,
      0.0,
      DEFAULT_ANIMATION_PARAMS,
      DEFAULT_T_POSE_REST_PROFILE,
    );
    const pEnd = evaluateRigAnimationPose(
      looped.clip,
      0.999,
      DEFAULT_ANIMATION_PARAMS,
      DEFAULT_T_POSE_REST_PROFILE,
    );
    const qOf = (r: readonly [number, number, number] | undefined) =>
      new THREE.Quaternion().setFromEuler(
        new THREE.Euler(
          THREE.MathUtils.degToRad(r?.[0] ?? 0),
          THREE.MathUtils.degToRad(r?.[1] ?? 0),
          THREE.MathUtils.degToRad(r?.[2] ?? 0),
          "XYZ",
        ),
      );
    const qA = qOf(pStart.rotations.upper_arm_L);
    const qB = qOf(pEnd.rotations.upper_arm_L);
    const gapDeg = THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, Math.abs(qA.dot(qB)))));
    expect(gapDeg).toBeLessThan(3);
  });

  it("denoises high-frequency jitter with Gaussian smoothing", () => {
    const baseLines = makeSampleBvh().split("\n");
    const headerEnd = baseLines.findIndex((l) => l.startsWith("Frame Time:"));
    const header = baseLines.slice(0, headerEnd + 1);
    header[header.length - 2] = "Frames: 15";
    const jitterRows: string[] = [];
    for (let f = 0; f < 15; f += 1) {
      const vals = new Array<number>(6 + 15 * 3).fill(0);
      vals[1] = 95;
      // Inject alternating +/-15 deg jitter onto lShldr Zrotation
      vals[18] = f % 2 === 0 ? 15 : -15;
      jitterRows.push(vals.join(" "));
    }
    const noisyBvh = [...header, ...jitterRows].join("\n");
    const rawRes = importMotionFromBvhText(noisyBvh, "noisy.bvh", {
      smoothStrength: 0,
      loopBlendSec: 0,
      clavicleAssist: false,
    });
    const smoothRes = rebuildImportedMotionSession(rawRes.sessions[0]!, {
      settings: { smoothStrength: 0.85 },
    });

    const measureJitter = (clip: typeof rawRes.clips[number]) => {
      let sum = 0;
      let prev = 0;
      for (let f = 0; f < 15; f += 1) {
        const p = evaluateRigAnimationPose(
          clip,
          f / 14.01,
          DEFAULT_ANIMATION_PARAMS,
          DEFAULT_T_POSE_REST_PROFILE,
        );
        const z = p.rotations.upper_arm_L?.[2] ?? 0;
        if (f > 0) sum += Math.abs(z - prev);
        prev = z;
      }
      return sum;
    };

    const rawJitter = measureJitter(rawRes.clips[0]!);
    const smoothJitter = measureJitter(smoothRes.clip);
    expect(rawJitter).toBeGreaterThan(100);
    expect(smoothJitter).toBeLessThan(rawJitter * 0.5);
  });

  it("shares overhead A-pose arm lift across clavicles while preserving world arm direction", () => {
    const resNoAssist = importMotionFromBvhText(makeSampleBvh(), "assist_test.bvh", {
      clavicleAssist: false,
      loopBlendSec: 0,
    });
    const resAssist = rebuildImportedMotionSession(resNoAssist.sessions[0]!, {
      settings: { clavicleAssist: true },
    });

    const aPoseRest: RigRestProfile = {
      ...DEFAULT_T_POSE_REST_PROFILE,
      restArmElevL: -47,
      restArmElevR: -47,
    };
    const poseOff = evaluateRigAnimationPose(
      resNoAssist.clips[0]!,
      0.999,
      DEFAULT_ANIMATION_PARAMS,
      aPoseRest,
    );
    const poseOn = evaluateRigAnimationPose(
      resAssist.clip,
      0.999,
      DEFAULT_ANIMATION_PARAMS,
      aPoseRest,
    );

    expect(poseOn.rotations.shoulder_L?.[2] ?? 0).toBeGreaterThan(5);

    const radA = THREE.MathUtils.degToRad(-47);
    const restDir = new THREE.Vector3(Math.cos(radA), Math.sin(radA), 0);
    const eul = (r: readonly [number, number, number] | undefined) =>
      new THREE.Quaternion().setFromEuler(
        new THREE.Euler(
          THREE.MathUtils.degToRad(r?.[0] ?? 0),
          THREE.MathUtils.degToRad(r?.[1] ?? 0),
          THREE.MathUtils.degToRad(r?.[2] ?? 0),
          "XYZ",
        ),
      );
    const dirOff = restDir.clone().applyQuaternion(eul(poseOff.rotations.upper_arm_L));
    const qClavArm = eul(poseOn.rotations.shoulder_L).multiply(eul(poseOn.rotations.upper_arm_L));
    const dirOn = restDir.clone().applyQuaternion(qClavArm);
    expect(dirOff.distanceTo(dirOn)).toBeLessThan(0.05);
  });

  it("remaps unknown source bones live via rebuildImportedMotionSession and loads the built-in sample BVH", () => {
    const customBvh = makeSampleBvh({ upper_arm_L: "MY_CUSTOM_ARM_L" });
    const res = importMotionFromBvhText(customBvh, "custom_bone.bvh", { loopBlendSec: 0 });
    const session = res.sessions[0]!;
    expect(session.mappedBoneNames).not.toContain("upper_arm_L");
    expect(session.unmappedSourceNames).toContain("MY_CUSTOM_ARM_L");

    const remapped = rebuildImportedMotionSession(session, {
      customBoneMap: { MY_CUSTOM_ARM_L: "upper_arm_L" },
    });
    expect(remapped.mappedBoneNames).toContain("upper_arm_L");
    const endPose = evaluateRigAnimationPose(
      remapped.clip,
      0.999,
      DEFAULT_ANIMATION_PARAMS,
      DEFAULT_T_POSE_REST_PROFILE,
    );
    expect(Math.abs(endPose.rotations.upper_arm_L?.[2] ?? 0)).toBeGreaterThan(25);

    const sample = createSampleBvhMotion();
    const sampleRes = importMotionFromBvhText(sample.bvhText, sample.fileName);
    expect(sampleRes.mappedBoneNames.length).toBeGreaterThanOrEqual(18);
    expect(sampleRes.clips[0]!.durationSec).toBeCloseTo(2.0, 1);
    const mid = evaluateRigAnimationPose(
      sampleRes.clips[0]!,
      0.5,
      DEFAULT_ANIMATION_PARAMS,
      DEFAULT_T_POSE_REST_PROFILE,
    );
    for (const rot of Object.values(mid.rotations)) {
      expect(Number.isFinite(rot[0])).toBe(true);
      expect(Number.isFinite(rot[1])).toBe(true);
      expect(Number.isFinite(rot[2])).toBe(true);
    }
  });
});
