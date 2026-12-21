import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  blendEvaluatedPoses,
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  DEFAULT_T_POSE_REST_PROFILE,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
} from "../src/lib/rigAnimations";
import {
  buildCachedRigMesh,
  estimateInitialRigMarkers,
  evaluateFkPose,
  fitMixamoRigFromMarkers,
  resolveSkinWeightsCached,
} from "../src/lib/rigEditor";
import { createDefaultDemoHumanoidGroup } from "../src/lib/viewport";

describe("rigAnimations Mixamo procedural library", () => {
  it("evaluates all 12 procedural clips cleanly with finite rotations and offsets across [0..1]", () => {
    expect(RIG_ANIMATION_CLIPS.length).toBeGreaterThanOrEqual(12);
    const phases = [0, 0.25, 0.5, 0.75, 1.0];

    for (const clip of RIG_ANIMATION_CLIPS) {
      expect(clip.durationSec).toBeGreaterThan(0);
      for (const ph of phases) {
        const res = evaluateRigAnimationPose(clip, ph, DEFAULT_ANIMATION_PARAMS);
        for (const v of res.rootOffset) {
          expect(Number.isFinite(v)).toBe(true);
        }
        for (const vec of Object.values(res.rotations)) {
          expect(Number.isFinite(vec[0])).toBe(true);
          expect(Number.isFinite(vec[1])).toBe(true);
          expect(Number.isFinite(vec[2])).toBe(true);
        }
      }
    }
  });

  it("mirrors bone names and flips Ry/Rz signs when mirror=true", () => {
    const wave = RIG_ANIMATION_CLIPS.find((c) => c.id === "friendly_wave");
    expect(wave).toBeDefined();
    if (!wave) return;

    const base = evaluateRigAnimationPose(wave, 0.25, {
      ...DEFAULT_ANIMATION_PARAMS,
      mirror: false,
    });
    const mirrored = evaluateRigAnimationPose(wave, 0.25, {
      ...DEFAULT_ANIMATION_PARAMS,
      mirror: true,
    });

    const baseL = base.rotations.lower_arm_L;
    const mirrorR = mirrored.rotations.lower_arm_R;
    expect(baseL).toBeDefined();
    expect(mirrorR).toBeDefined();
    if (baseL && mirrorR) {
      expect(mirrorR[0]).toBeCloseTo(baseL[0], 5);
      expect(mirrorR[1]).toBeCloseTo(-baseL[1], 5);
      expect(mirrorR[2]).toBeCloseTo(-baseL[2], 5);
    }
  });

  it("applies symmetric Character Arm-Space offset to upper arms and locks X/Z when inPlace=true", () => {
    const walk = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk");
    expect(walk).toBeDefined();
    if (!walk) return;

    const base = evaluateRigAnimationPose(walk, 0.25, {
      ...DEFAULT_ANIMATION_PARAMS,
      inPlace: true,
      armSpaceDeg: 0,
    });
    const wide = evaluateRigAnimationPose(walk, 0.25, {
      ...DEFAULT_ANIMATION_PARAMS,
      inPlace: true,
      armSpaceDeg: 14,
    });
    const travel = evaluateRigAnimationPose(walk, 0.25, {
      ...DEFAULT_ANIMATION_PARAMS,
      inPlace: false,
      armSpaceDeg: 0,
    });

    expect(wide.rotations.upper_arm_L?.[2]).toBeCloseTo((base.rotations.upper_arm_L?.[2] ?? 0) + 14, 5);
    expect(wide.rotations.upper_arm_R?.[2]).toBeCloseTo((base.rotations.upper_arm_R?.[2] ?? 0) - 14, 5);

    expect(base.rootOffset[0]).toBe(0);
    expect(base.rootOffset[2]).toBe(0);
    expect(Math.hypot(travel.rootOffset[0], travel.rootOffset[2])).toBeGreaterThan(0.01);
  });

  it("maintains anatomically valid hand clearance, forward elbow flexion, and knee flexion on T-pose and A-pose rigs", () => {
    const buildAPoseGroup = (): THREE.Group => {
      const g = new THREE.Group();
      const addPart = (geo: THREE.BufferGeometry, pos: [number, number, number], rz = 0) => {
        const m = new THREE.Mesh(geo);
        m.position.set(pos[0], pos[1], pos[2]);
        m.rotation.z = rz;
        g.add(m);
      };
      addPart(new THREE.BoxGeometry(0.30, 0.56, 0.18), [0, 1.18, 0]);
      addPart(new THREE.SphereGeometry(0.11, 12, 10), [0, 1.60, 0]);
      // Sloped A-pose arms (~ -48 deg)
      addPart(new THREE.CylinderGeometry(0.045, 0.038, 0.56, 12, 6), [0.35, 1.20, 0], 0.72);
      addPart(new THREE.CylinderGeometry(0.045, 0.038, 0.56, 12, 6), [-0.35, 1.20, 0], -0.72);
      // Legs
      addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [0.12, 0.43, 0], 0.05);
      addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [-0.12, 0.43, 0], -0.05);
      return g;
    };

    const rigsToTest = [
      { label: "T-Pose", group: createDefaultDemoHumanoidGroup() },
      { label: "A-Pose", group: buildAPoseGroup() },
    ];

    for (const item of rigsToTest) {
      const cached = buildCachedRigMesh(item.group);
      const markers = estimateInitialRigMarkers(item.group);
      const rig = fitMixamoRigFromMarkers(markers, item.group);
      const { weights } = resolveSkinWeightsCached(cached, rig);
      const rest = computeRigRestProfile(rig);
      const idByName = new Map(rig.bones.map((b) => [b.name, b.id]));

      const checkPose = (clipId: string, phase: number) => {
        const clip = RIG_ANIMATION_CLIPS.find((c) => c.id === clipId);
        expect(clip).toBeDefined();
        if (!clip) throw new Error("missing clip");
        const ev = evaluateRigAnimationPose(clip, phase, DEFAULT_ANIMATION_PARAMS, rest);
        return evaluateFkPose(cached, rig, weights, ev.rotations, ev.rootOffset);
      };

      // 1. Hands stay outside torso/thighs in idle & walk
      for (const clipId of ["breathing_idle", "standard_walk"]) {
        for (const ph of [0, 0.25, 0.5, 0.75]) {
          const fk = checkPose(clipId, ph);
          const handL = fk.posedHeads[idByName.get("hand_L") ?? 0];
          const handR = fk.posedHeads[idByName.get("hand_R") ?? 0];
          expect(handL?.[0] ?? 0, `${item.label} ${clipId} ph=${ph} handL.x`).toBeGreaterThan(0.12);
          expect(handR?.[0] ?? 0, `${item.label} ${clipId} ph=${ph} handR.x`).toBeLessThan(-0.12);
        }
      }

      // 2. Elbows flex forward (+Z), never backward in athletic_run & boxing_combo
      for (const clipId of ["athletic_run", "boxing_combo"]) {
        const fk = checkPose(clipId, 0.25);
        const elbowL = fk.posedHeads[idByName.get("lower_arm_L") ?? 0];
        const handL = fk.posedHeads[idByName.get("hand_L") ?? 0];
        expect((handL?.[2] ?? 0) - (elbowL?.[2] ?? 0), `${item.label} ${clipId} elbow flexion Z`).toBeGreaterThan(0.08);
      }

      // 3. Knees bend backward (knee Z stays in front of ankle Z) during swing lift & squat
      for (const [clipId, ph] of [
        ["standard_walk", 0.5],
        ["athletic_run", 0.5],
        ["hero_squat", 0.5],
      ] as const) {
        const fk = checkPose(clipId, ph);
        const kneeL = fk.posedHeads[idByName.get("lower_leg_L") ?? 0];
        const ankleL = fk.posedHeads[idByName.get("foot_L") ?? 0];
        expect((kneeL?.[2] ?? 0) - (ankleL?.[2] ?? 0), `${item.label} ${clipId} knee-ankle Z`).toBeGreaterThan(-0.03);
      }

      // 4. Friendly wave holds forearm raised upward beside the head (never folded into neck/face)
      {
        const fk = checkPose("friendly_wave", 0.25);
        const elbowL = fk.posedHeads[idByName.get("lower_arm_L") ?? 0];
        const handL = fk.posedHeads[idByName.get("hand_L") ?? 0];
        const head = fk.posedHeads[idByName.get("head") ?? 0];
        expect(
          (handL?.[1] ?? 0) - (elbowL?.[1] ?? 0),
          `${item.label} friendly_wave handL above elbowL`,
        ).toBeGreaterThan(0.12);
        expect(
          (handL?.[0] ?? 0) - (head?.[0] ?? 0),
          `${item.label} friendly_wave handL outside head`,
        ).toBeGreaterThan(0.1);
      }

      // 5. Victory cheer elevates both hands cleanly above shoulders on both T-pose and A-pose via clavicle coupling
      {
        const fk = checkPose("victory_cheer", 0.25);
        const shoulderL = fk.posedHeads[idByName.get("upper_arm_L") ?? 0];
        const shoulderR = fk.posedHeads[idByName.get("upper_arm_R") ?? 0];
        const handL = fk.posedHeads[idByName.get("hand_L") ?? 0];
        const handR = fk.posedHeads[idByName.get("hand_R") ?? 0];
        expect((handL?.[1] ?? 0) - (shoulderL?.[1] ?? 0), `${item.label} victory_cheer handL above shoulder`).toBeGreaterThan(0.2);
        expect((handR?.[1] ?? 0) - (shoulderR?.[1] ?? 0), `${item.label} victory_cheer handR above shoulder`).toBeGreaterThan(0.2);
      }
    }

    // 6. Mixamo-65 finger chains curl into a fist during boxing_combo and stay open in friendly_wave
    const boxClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "boxing_combo")!;
    const waveClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "friendly_wave")!;
    const boxPose = evaluateRigAnimationPose(boxClip, 0.25, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    const wavePose = evaluateRigAnimationPose(waveClip, 0.25, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    expect(boxPose.rotations.left_hand_index_2?.[2] ?? 0).toBeLessThan(-40);
    expect(boxPose.rotations.right_hand_index_2?.[2] ?? 0).toBeGreaterThan(40);
    expect(Math.abs(wavePose.rotations.left_hand_index_2?.[2] ?? 0)).toBeLessThanOrEqual(1);

    // 7. Regression gates: non-crossing Power Squat, low Hip-Hop hands, InPlace=false linear Z travel, Mirror+Energy symmetry, quaternion Arm-Space
    const obj = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(obj);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(obj), obj, { skeletonLod: "standard_65" });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const restProf = computeRigRestProfile(rig);
    const bIdx = new Map(rig.bones.map((b) => [b.name, b.id]));

    const squatClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "hero_squat")!;
    const squatPose = evaluateRigAnimationPose(squatClip, 0.5, DEFAULT_ANIMATION_PARAMS, restProf);
    const squatFk = evaluateFkPose(cached, rig, weights, squatPose.rotations, squatPose.rootOffset);
    expect(squatFk.posedHeads[bIdx.get("hand_L")!]?.[0] ?? 0).toBeGreaterThan(0.06);
    expect(squatFk.posedHeads[bIdx.get("hand_R")!]?.[0] ?? 0).toBeLessThan(-0.06);

    const hiphopClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "hip_hop_groove")!;
    for (const ph of [0, 0.25, 0.5, 0.75]) {
      const hhPose = evaluateRigAnimationPose(hiphopClip, ph, DEFAULT_ANIMATION_PARAMS, restProf);
      const hhFk = evaluateFkPose(cached, rig, weights, hhPose.rotations, hhPose.rootOffset);
      const headY = hhFk.posedHeads[bIdx.get("head")!]?.[1] ?? 1.5;
      expect(hhFk.posedHeads[bIdx.get("hand_L")!]?.[1] ?? 0).toBeLessThan(headY);
      expect(hhFk.posedHeads[bIdx.get("hand_R")!]?.[1] ?? 0).toBeLessThan(headY);
    }

    const walkClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk")!;
    const walkStart = evaluateRigAnimationPose(walkClip, 0.1, { ...DEFAULT_ANIMATION_PARAMS, inPlace: false }, restProf);
    const walkEnd = evaluateRigAnimationPose(walkClip, 0.9, { ...DEFAULT_ANIMATION_PARAMS, inPlace: false }, restProf);
    expect(walkEnd.rootOffset[2] - walkStart.rootOffset[2]).toBeGreaterThan(0.75);

    const armWideBox = evaluateRigAnimationPose(boxClip, 0.25, { ...DEFAULT_ANIMATION_PARAMS, armSpaceDeg: 20 }, restProf);
    const armWideFk = evaluateFkPose(cached, rig, weights, armWideBox.rotations, armWideBox.rootOffset);
    const armBaseBox = evaluateRigAnimationPose(boxClip, 0.25, DEFAULT_ANIMATION_PARAMS, restProf);
    const armBaseFk = evaluateFkPose(cached, rig, weights, armBaseBox.rotations, armBaseBox.rootOffset);
    const elbowSpanWide = Math.abs((armWideFk.posedHeads[bIdx.get("lower_arm_L")!]?.[0] ?? 0) - (armWideFk.posedHeads[bIdx.get("lower_arm_R")!]?.[0] ?? 0));
    const elbowSpanBase = Math.abs((armBaseFk.posedHeads[bIdx.get("lower_arm_L")!]?.[0] ?? 0) - (armBaseFk.posedHeads[bIdx.get("lower_arm_R")!]?.[0] ?? 0));
    expect(elbowSpanWide).toBeGreaterThan(elbowSpanBase - 0.05);

    const mirLow = evaluateRigAnimationPose(waveClip, 0.25, { ...DEFAULT_ANIMATION_PARAMS, mirror: true, energy: 0.5 }, restProf);
    expect(Number.isFinite(mirLow.rotations.upper_arm_R?.[2] ?? NaN)).toBe(true);
    expect(Number.isFinite(mirLow.rotations.upper_arm_L?.[2] ?? NaN)).toBe(true);

    // Trailing swing leg during sprint must stay relaxed behind shin without crunched dorsiflexion into shin
    const runClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "athletic_run")!;
    const runPose = evaluateRigAnimationPose(runClip, 0.25, DEFAULT_ANIMATION_PARAMS, restProf);
    expect(runPose.rotations.foot_R?.[0] ?? -999).toBeGreaterThan(-20);
  });

  it("detects plantarflexed tiptoe rest feet and levels them flat during idle and walk animations", () => {
    const tiptoeObj = createDefaultDemoHumanoidGroup();
    const legGeo = new THREE.CylinderGeometry(0.075, 0.052, 0.72, 16);
    const pitchRad = THREE.MathUtils.degToRad(38);
    for (const side of ["L", "R"] as const) {
      const sign = side === "L" ? 1 : -1;
      const existingLeg = tiptoeObj.getObjectByName(`Leg_${side}`);
      if (existingLeg instanceof THREE.Mesh) {
        existingLeg.geometry.dispose();
        existingLeg.geometry = legGeo.clone();
        existingLeg.position.set(sign * 0.11, 0.5, 0);
      }
      const footGeo = new THREE.BoxGeometry(0.09, 0.055, 0.24, 4, 2, 12);
      footGeo.translate(0, -0.025, 0.07);
      const footMesh = new THREE.Mesh(footGeo, new THREE.MeshStandardMaterial());
      footMesh.name = `Foot_${side}`;
      footMesh.position.set(sign * 0.11, 0.16, 0);
      footMesh.rotation.set(pitchRad, 0, 0);
      tiptoeObj.add(footMesh);
    }
    tiptoeObj.updateMatrixWorld(true);

    const markers = estimateInitialRigMarkers(tiptoeObj);
    const rig = fitMixamoRigFromMarkers(markers, tiptoeObj, { skeletonLod: "standard_65" });
    const cached = buildCachedRigMesh(tiptoeObj);
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const restProf = computeRigRestProfile(rig);

    expect(restProf.restFootPitchL).toBeGreaterThan(25);
    expect(restProf.restFootPitchR).toBeGreaterThan(25);
    expect(restProf.restToeCounterL).toBeLessThan(5);
    expect(restProf.restToeCounterR).toBeLessThan(5);

    const boneIdx = new Map(rig.bones.map((b) => [b.name, b.id]));
    const footLId = boneIdx.get("foot_L")!;
    const toeLId = boneIdx.get("toe_L")!;

    const tPoseClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "t_pose")!;
    const tPoseSample = evaluateRigAnimationPose(tPoseClip, 0, DEFAULT_ANIMATION_PARAMS, restProf);
    expect(Object.keys(tPoseSample.rotations).length).toBe(0);

    const idleClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle")!;
    const idlePose = evaluateRigAnimationPose(idleClip, 0.25, DEFAULT_ANIMATION_PARAMS, restProf);
    const idleFk = evaluateFkPose(cached, rig, weights, idlePose.rotations, idlePose.rootOffset, {
      lockGroundToRestMinY: true,
    });
    const idlePosedFootPos = idleFk.deformedPositions;

    // Measure actual lowest deformed sole vertices at heel (z <= 0.02) vs forefoot/toes (z >= 0.08) for left foot
    let restHeelMinY = Infinity;
    let idleHeelMinY = Infinity;
    let idleBallMinY = Infinity;
    for (let vi = 0; vi < cached.vertexCount; vi++) {
      const vx = cached.restPositions[vi * 3] ?? 0;
      const vy = cached.restPositions[vi * 3 + 1] ?? 0;
      const vz = cached.restPositions[vi * 3 + 2] ?? 0;
      if (vx <= 0.01 || vy > 0.22) continue;
      let footTotalW = 0;
      for (let k = 0; k < 4; k++) {
        const bi = weights.indices[vi * 4 + k] ?? 0;
        const w = weights.weights[vi * 4 + k] ?? 0;
        if (bi === footLId || bi === toeLId) footTotalW += w;
      }
      if (footTotalW < 0.4) continue;
      if (vz <= 0.02) {
        restHeelMinY = Math.min(restHeelMinY, vy);
        idleHeelMinY = Math.min(idleHeelMinY, idlePosedFootPos[vi * 3 + 1] ?? 0);
      } else if (vz >= 0.08) {
        idleBallMinY = Math.min(idleBallMinY, idlePosedFootPos[vi * 3 + 1] ?? 0);
      }
    }

    // Rest heel was elevated above floor; idle heel + ball should both sit flat on y ~ 0
    expect(restHeelMinY).toBeGreaterThan(0.05);
    expect(idleHeelMinY).toBeLessThan(0.035);
    expect(Math.abs(idleHeelMinY - idleBallMinY)).toBeLessThan(0.035);

    const walkClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk")!;
    const walkPose = evaluateRigAnimationPose(walkClip, 0.28, DEFAULT_ANIMATION_PARAMS, restProf);
    const walkFk = evaluateFkPose(cached, rig, weights, walkPose.rotations, walkPose.rootOffset, {
      lockGroundToRestMinY: true,
    });
    let walkHeelMinY = Infinity;
    let walkBallMinY = Infinity;
    for (let vi = 0; vi < cached.vertexCount; vi++) {
      const vx = cached.restPositions[vi * 3] ?? 0;
      const vy = cached.restPositions[vi * 3 + 1] ?? 0;
      const vz = cached.restPositions[vi * 3 + 2] ?? 0;
      if (vx <= 0.01 || vy > 0.22) continue;
      let footTotalW = 0;
      for (let k = 0; k < 4; k++) {
        const bi = weights.indices[vi * 4 + k] ?? 0;
        const w = weights.weights[vi * 4 + k] ?? 0;
        if (bi === footLId || bi === toeLId) footTotalW += w;
      }
      if (footTotalW < 0.4) continue;
      if (vz <= 0.02) {
        walkHeelMinY = Math.min(walkHeelMinY, walkFk.deformedPositions[vi * 3 + 1] ?? 0);
      } else if (vz >= 0.08) {
        walkBallMinY = Math.min(walkBallMinY, walkFk.deformedPositions[vi * 3 + 1] ?? 0);
      }
    }
    expect(walkHeelMinY).toBeLessThan(0.04);
    expect(Math.abs(walkHeelMinY - walkBallMinY)).toBeLessThan(0.04);
  });

  it("maintains smooth frame-to-frame velocity and C0 loop wrap continuity across all looping clips", () => {
    const N = 60;
    const obj = createDefaultDemoHumanoidGroup();
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(obj), obj, {
      skeletonLod: "standard_65",
    });
    const rest = computeRigRestProfile(rig);
    const eulA = new THREE.Euler(0, 0, 0, "XYZ");
    const eulB = new THREE.Euler(0, 0, 0, "XYZ");
    const qA = new THREE.Quaternion();
    const qB = new THREE.Quaternion();
    const geodesicDeg = (a: readonly [number, number, number], b: readonly [number, number, number]) => {
      eulA.set(
        THREE.MathUtils.degToRad(a[0]),
        THREE.MathUtils.degToRad(a[1]),
        THREE.MathUtils.degToRad(a[2]),
        "XYZ",
      );
      eulB.set(
        THREE.MathUtils.degToRad(b[0]),
        THREE.MathUtils.degToRad(b[1]),
        THREE.MathUtils.degToRad(b[2]),
        "XYZ",
      );
      qA.setFromEuler(eulA);
      qB.setFromEuler(eulB);
      return THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, Math.abs(qA.dot(qB)))));
    };

    for (const clip of RIG_ANIMATION_CLIPS) {
      if (!clip.loop) continue;
      const samples = Array.from({ length: N }, (_, i) =>
        evaluateRigAnimationPose(clip, i / N, DEFAULT_ANIMATION_PARAMS, rest),
      );
      for (let i = 0; i < N; i += 1) {
        const cur = samples[i]!;
        const prev = samples[(i - 1 + N) % N]!;
        const rootStep = Math.hypot(
          cur.rootOffset[0] - prev.rootOffset[0],
          cur.rootOffset[1] - prev.rootOffset[1],
          cur.rootOffset[2] - prev.rootOffset[2],
        );
        expect(rootStep, `${clip.id} step ${i} rootOffset jump`).toBeLessThanOrEqual(0.06);

        const boneNames = new Set([
          ...Object.keys(cur.rotations),
          ...Object.keys(prev.rotations),
        ]);
        for (const bName of boneNames) {
          const rA = cur.rotations[bName] ?? ([0, 0, 0] as const);
          const rB = prev.rotations[bName] ?? ([0, 0, 0] as const);
          const deg = geodesicDeg(rA, rB);
          const limit = bName === "shoulder_L" || bName === "shoulder_R" ? 10 : 18;
          expect(deg, `${clip.id} step ${i} bone=${bName}`).toBeLessThanOrEqual(limit);
        }
      }
    }
  });

  it("articulates anatomical finger cascade, dorsal splay, and 3-segment spine/chest/upper_chest across all non-bind clips", () => {
    const obj = createDefaultDemoHumanoidGroup();
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(obj), obj, {
      skeletonLod: "standard_65",
    });
    const rest = computeRigRestProfile(rig);
    const totalMag = (v: readonly [number, number, number] | undefined) =>
      v ? Math.hypot(v[0], v[1], v[2]) : 0;

    // 1. Every non-bind clip articulates all 3 thoracic segments dynamically across its cycle
    for (const clip of RIG_ANIMATION_CLIPS) {
      if (clip.id === "t_pose") continue;
      for (const boneName of ["spine", "chest", "upper_chest"] as const) {
        let maxRot = 0;
        for (let i = 0; i < 8; i += 1) {
          const ev = evaluateRigAnimationPose(clip, i / 8, DEFAULT_ANIMATION_PARAMS, rest);
          expect(ev.rotations[boneName], `${clip.id} missing ${boneName}`).toBeDefined();
          maxRot = Math.max(maxRot, totalMag(ev.rotations[boneName]));
        }
        expect(maxRot, `${clip.id} ${boneName} static`).toBeGreaterThan(1.0);
      }
    }

    // 2. Relaxed cascade on breathing_idle: pinky ph2 curl > ring > middle > index
    const idleClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle")!;
    const idlePose = evaluateRigAnimationPose(idleClip, 0.25, DEFAULT_ANIMATION_PARAMS, rest);
    const idx2 = totalMag(idlePose.rotations.left_hand_index_2);
    const mid2 = totalMag(idlePose.rotations.left_hand_middle_2);
    const rng2 = totalMag(idlePose.rotations.left_hand_ring_2);
    const pky2 = totalMag(idlePose.rotations.left_hand_pinky_2);
    expect(pky2).toBeGreaterThan(rng2);
    expect(rng2).toBeGreaterThan(mid2);
    expect(mid2).toBeGreaterThan(idx2);

    // 3. Friendly wave: left hand gets MCP splay (ph1 > 1 deg) while distal phalanges stay open (<= 1 deg)
    const waveClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "friendly_wave")!;
    const wavePose = evaluateRigAnimationPose(waveClip, 0.25, DEFAULT_ANIMATION_PARAMS, rest);
    expect(totalMag(wavePose.rotations.left_hand_index_1)).toBeGreaterThan(2);
    expect(totalMag(wavePose.rotations.left_hand_pinky_1)).toBeGreaterThan(3);
    expect(totalMag(wavePose.rotations.left_hand_index_2)).toBeLessThanOrEqual(1);

    // 4. Jump apex spreads dorsal MCP splay wider than idle, while crouch curls phalanges tighter than air apex
    const jumpClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "jump_loop")!;
    const jumpAir = evaluateRigAnimationPose(jumpClip, 0.5, DEFAULT_ANIMATION_PARAMS, rest);
    const jumpCrouch = evaluateRigAnimationPose(jumpClip, 0.14, DEFAULT_ANIMATION_PARAMS, rest);
    expect(Math.abs(jumpAir.rotations.left_hand_pinky_1?.[1] ?? 0)).toBeGreaterThan(
      Math.abs(idlePose.rotations.left_hand_pinky_1?.[1] ?? 0) * 2,
    );
    expect(totalMag(jumpCrouch.rotations.left_hand_middle_2)).toBeGreaterThan(
      totalMag(jumpAir.rotations.left_hand_middle_2) + 8,
    );

    // 5. Boxing jab tightens punching left fist tighter than guard phase
    const boxClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "boxing_combo")!;
    const boxJab = evaluateRigAnimationPose(boxClip, 0.25, DEFAULT_ANIMATION_PARAMS, rest);
    const boxGuard = evaluateRigAnimationPose(boxClip, 0.0, DEFAULT_ANIMATION_PARAMS, rest);
    expect(totalMag(boxJab.rotations.left_hand_middle_2)).toBeGreaterThan(
      totalMag(boxGuard.rotations.left_hand_middle_2) + 5,
    );
  });

  it("crossfades evaluated poses smoothly along shortest quaternion arc and boosts A-pose clavicle lift", () => {
    const idleClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle")!;
    const cheerClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "victory_cheer")!;
    const fromPose = evaluateRigAnimationPose(idleClip, 0.25, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);
    const toPose = evaluateRigAnimationPose(cheerClip, 0.25, DEFAULT_ANIMATION_PARAMS, DEFAULT_T_POSE_REST_PROFILE);

    // 1. Endpoints match exactly
    const atStart = blendEvaluatedPoses(fromPose, toPose, 0);
    const atEnd = blendEvaluatedPoses(fromPose, toPose, 1);
    expect(atStart.rootOffset[1]).toBeCloseTo(fromPose.rootOffset[1], 5);
    expect(atEnd.rootOffset[1]).toBeCloseTo(toPose.rootOffset[1], 5);
    expect(atStart.rotations.chest?.[0]).toBeCloseTo(fromPose.rotations.chest?.[0] ?? 0, 4);
    expect(atEnd.rotations.chest?.[0]).toBeCloseTo(toPose.rotations.chest?.[0] ?? 0, 4);

    // 2. Midpoint interpolates root offset and shortest-arc bone rotation between from and to
    const atMid = blendEvaluatedPoses(fromPose, toPose, 0.5);
    const expectedMidY = 0.5 * (fromPose.rootOffset[1] + toPose.rootOffset[1]);
    expect(atMid.rootOffset[1]).toBeCloseTo(expectedMidY, 4);

    const qFrom = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(
        THREE.MathUtils.degToRad(fromPose.rotations.upper_arm_L?.[0] ?? 0),
        THREE.MathUtils.degToRad(fromPose.rotations.upper_arm_L?.[1] ?? 0),
        THREE.MathUtils.degToRad(fromPose.rotations.upper_arm_L?.[2] ?? 0),
        "XYZ",
      ),
    );
    const qTo = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(
        THREE.MathUtils.degToRad(toPose.rotations.upper_arm_L?.[0] ?? 0),
        THREE.MathUtils.degToRad(toPose.rotations.upper_arm_L?.[1] ?? 0),
        THREE.MathUtils.degToRad(toPose.rotations.upper_arm_L?.[2] ?? 0),
        "XYZ",
      ),
    );
    const qMid = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(
        THREE.MathUtils.degToRad(atMid.rotations.upper_arm_L?.[0] ?? 0),
        THREE.MathUtils.degToRad(atMid.rotations.upper_arm_L?.[1] ?? 0),
        THREE.MathUtils.degToRad(atMid.rotations.upper_arm_L?.[2] ?? 0),
        "XYZ",
      ),
    );
    const fullAngle = 2 * Math.acos(Math.min(1, Math.abs(qFrom.dot(qTo))));
    const halfFrom = 2 * Math.acos(Math.min(1, Math.abs(qFrom.dot(qMid))));
    const halfTo = 2 * Math.acos(Math.min(1, Math.abs(qMid.dot(qTo))));
    expect(halfFrom).toBeCloseTo(fullAngle * 0.5, 3);
    expect(halfTo).toBeCloseTo(fullAngle * 0.5, 3);

    // 3. Adaptive scapulo-humeral rhythm boosts clavicle lift more on A-pose (-47 deg) than T-pose (-4.7 deg)
    const aPoseRest = {
      ...DEFAULT_T_POSE_REST_PROFILE,
      restArmElevL: -47,
      restArmElevR: -47,
    };
    const tPoseRest = {
      ...DEFAULT_T_POSE_REST_PROFILE,
      restArmElevL: -4.7,
      restArmElevR: -4.7,
    };
    const cheerAPose = evaluateRigAnimationPose(cheerClip, 0.25, DEFAULT_ANIMATION_PARAMS, aPoseRest);
    const cheerTPose = evaluateRigAnimationPose(cheerClip, 0.25, DEFAULT_ANIMATION_PARAMS, tPoseRest);
    expect(cheerAPose.rotations.shoulder_L?.[2] ?? 0).toBeGreaterThan(
      (cheerTPose.rotations.shoulder_L?.[2] ?? 0) + 5,
    );
    expect(cheerAPose.rotations.shoulder_R?.[2] ?? 0).toBeLessThan(
      (cheerTPose.rotations.shoulder_R?.[2] ?? 0) - 5,
    );
  });

  it("compensates pre-bent rest elbows and adds wrist follow-through lag on wave", () => {
    const straightObj = createDefaultDemoHumanoidGroup();
    const straightRig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(straightObj), straightObj, {
      skeletonLod: "standard_65",
    });
    const straightRest = computeRigRestProfile(straightRig);
    expect(straightRest.restElbowFlexL).toBe(0);
    expect(straightRest.restElbowFlexR).toBe(0);

    // Build a pre-bent ~40 deg forward elbow rest profile
    const bentAngleRad = THREE.MathUtils.degToRad(40);
    const preBentRig = {
      ...straightRig,
      bones: straightRig.bones.map((b) => {
        if (b.name === "upper_arm_L") {
          return { ...b, tail: [b.head[0] + 0.28, b.head[1], b.head[2]] as [number, number, number] };
        }
        if (b.name === "lower_arm_L") {
          return {
            ...b,
            tail: [
              b.head[0] + Math.cos(bentAngleRad) * 0.26,
              b.head[1],
              b.head[2] + Math.sin(bentAngleRad) * 0.26,
            ] as [number, number, number],
          };
        }
        return b;
      }),
    };
    const bentRest = computeRigRestProfile(preBentRig);
    expect(bentRest.restElbowFlexL).toBeGreaterThan(35);

    const boxClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "boxing_combo")!;
    const guardStraight = evaluateRigAnimationPose(boxClip, 0.0, DEFAULT_ANIMATION_PARAMS, straightRest);
    const guardBent = evaluateRigAnimationPose(boxClip, 0.0, DEFAULT_ANIMATION_PARAMS, bentRest);
    const mag = (v: readonly [number, number, number] | undefined) =>
      v ? Math.hypot(v[0], v[1], v[2]) : 0;
    // Pre-bent arm needs far LESS delta flexion to reach the same 84 deg guard
    expect(mag(guardBent.rotations.lower_arm_L)).toBeLessThan(
      mag(guardStraight.rotations.lower_arm_L) - 20,
    );

    // On jab extension (target ~18 deg < 40 deg rest), forearm swings BACK toward straight (+Y = moves +Z toward +X)
    const jabBent = evaluateRigAnimationPose(boxClip, 0.25, DEFAULT_ANIMATION_PARAMS, bentRest);
    expect(jabBent.rotations.lower_arm_L?.[1] ?? 0).toBeGreaterThan(10);

    // Friendly wave drives lagged wrist follow-through (hand_L non-zero when elbow wave crosses peak)
    const waveClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "friendly_wave")!;
    const wavePeak = evaluateRigAnimationPose(waveClip, 0.125, DEFAULT_ANIMATION_PARAMS, straightRest);
    expect(mag(wavePeak.rotations.hand_L)).toBeGreaterThan(5);
  });
});
