import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  bakeFlattenTiptoePose,
  buildCachedRigMesh,
  checkCharacterRiggability,
  computeConfidenceHeatmapColors,
  computeSmoothWeldedNormals,
  computeTextHash,
  computeWeightHeatmapColors,
  detectTiptoeFootPitch,
  diffRigVersions,
  estimateInitialRigMarkers,
  evaluateFkPose,
  extractEmbeddedRigFromObject,
  fitInitialHCoreRig,
  fitMixamoRigFromMarkers,
  fitRigFromMarkers,
  getAllowedParentNames,
  getLowConfidenceBones,
  HCORE_BONE_SPECS,
  MAX_UNDO_STEPS,
  mirrorRigWeights,
  moveRigJoint,
  normalizeRigWeights,
  renameRigBone,
  reparentRigBone,
  resolveSkinWeightsCached,
  RIG_MARKER_SPECS,
  RigHistoryManager,
  serializeRigCanonical,
  setRigBoneRoll,
  smoothRigWeights,
  updateRigMarker,
} from "../src/lib/rigEditor";
import {
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
} from "../src/lib/rigAnimations";
import { createDefaultDemoHumanoidGroup } from "../src/lib/viewport";

describe("rigEditor P3-21..P3-26 engine", () => {
  it("fits 24 H-Core bones to actual mesh limbs/spine and resolves normalized weights from cache", () => {
    const group = createDefaultDemoHumanoidGroup();
    const rig = fitInitialHCoreRig(group);
    expect(rig.template).toBe("H-Core");
    expect(rig.bones).toHaveLength(24);
    expect(rig.bones[0]?.name).toBe("hips");
    expect(rig.bones[0]?.parent).toBeNull();

    // Verify geometry-aware fitting traces sloped arms and keeps toes above floor (minY=0)
    const uaL = rig.bones.find((b) => b.name === "upper_arm_L");
    const elbowL = rig.bones.find((b) => b.name === "lower_arm_L");
    const handL = rig.bones.find((b) => b.name === "hand_L");
    const toeL = rig.bones.find((b) => b.name === "toe_L");
    expect(elbowL?.head[1] ?? 0).toBeGreaterThan(1.34);
    expect(elbowL?.head[1] ?? 0).toBeLessThan(1.42);
    expect(handL?.head[1] ?? 9).toBeLessThan(uaL?.head[1] ?? 0);
    expect(toeL?.tail[1] ?? -1).toBeGreaterThan(0);

    const cached = buildCachedRigMesh(group);
    expect(cached.vertexCount).toBeGreaterThan(50);

    const first = resolveSkinWeightsCached(cached, rig);
    expect(first.weights.vertexCount).toBe(cached.vertexCount);
    expect(first.weights.maxInfluences).toBe(4);
    for (let v = 0; v < cached.vertexCount; v += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) {
        const w = first.weights.weights[v * 4 + k] ?? 0;
        expect(w).toBeGreaterThanOrEqual(0);
        sum += w;
      }
      expect(sum).toBeCloseTo(1.0, 4);
    }

    const moved = moveRigJoint(rig, "upper_arm_L", "head", [0.35, 1.48, 0.05], {
      mirrorSymmetry: false,
    });
    const second = resolveSkinWeightsCached(cached, moved);
    let anyDiff = false;
    for (let i = 0; i < first.weights.weights.length; i += 1) {
      if (Math.abs((first.weights.weights[i] ?? 0) - (second.weights.weights[i] ?? 0)) > 1e-4) {
        anyDiff = true;
        break;
      }
    }
    expect(anyDiff).toBe(true);
  });

  it("supports joint move with X-mirror, roll edit, rename, and template-guarded reparent", () => {
    const group = createDefaultDemoHumanoidGroup();
    const rig = fitInitialHCoreRig(group);

    // Move upper_arm_L with mirrorSymmetry -> mirrors upper_arm_R across X
    const moved = moveRigJoint(rig, "upper_arm_L", "head", [0.24, 1.46, 0.03], {
      mirrorSymmetry: true,
    });
    const armL = moved.bones.find((b) => b.name === "upper_arm_L");
    const armR = moved.bones.find((b) => b.name === "upper_arm_R");
    expect(armL?.head).toEqual([0.24, 1.46, 0.03]);
    expect(armR?.head[0]).toBeCloseTo(-0.24, 5);
    expect(armR?.head[1]).toBeCloseTo(1.46, 5);
    expect(armR?.head[2]).toBeCloseTo(0.03, 5);

    // Roll edit with X-mirror flips opposite side roll
    const rolled = setRigBoneRoll(moved, "hand_L", 28, { mirrorSymmetry: true });
    expect(rolled.bones.find((b) => b.name === "hand_L")?.rollDeg).toBeCloseTo(28, 4);
    expect(rolled.bones.find((b) => b.name === "hand_R")?.rollDeg).toBeCloseTo(-28, 4);

    // Rename display label & guard duplicates
    const renamed = renameRigBone(rolled, "hand_L", "Left Wrist Control");
    expect(renamed.bones.find((b) => b.name === "hand_L")?.displayName).toBe("Left Wrist Control");
    expect(() => renameRigBone(renamed, "hand_R", "Left Wrist Control")).toThrow();

    // Reparenting respects template boundaries (hand_L -> upper_arm_L allowed; hips/cycles/_R rejected)
    const allowed = getAllowedParentNames(renamed, "hand_L");
    expect(allowed).toContain("lower_arm_L");
    expect(allowed).toContain("upper_arm_L");
    expect(allowed).not.toContain("upper_arm_R");
    expect(getAllowedParentNames(renamed, "hips")).toHaveLength(0);

    const reparented = reparentRigBone(renamed, "hand_L", "upper_arm_L");
    expect(reparented.bones.find((b) => b.name === "hand_L")?.parent).toBe("upper_arm_L");
    expect(() => reparentRigBone(reparented, "hand_L", "upper_arm_R")).toThrow();
    expect(() => reparentRigBone(reparented, "spine", "hand_L")).toThrow();
  });

  it("provides heatmap, smooth, normalize, and L/R mirror weight tools", () => {
    const group = createDefaultDemoHumanoidGroup();
    const rig = fitInitialHCoreRig(group);
    const cached = buildCachedRigMesh(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);

    const armLIdx = rig.bones.findIndex((b) => b.name === "upper_arm_L");
    const armRIdx = rig.bones.findIndex((b) => b.name === "upper_arm_R");
    const heat = computeWeightHeatmapColors(weights, armLIdx);
    expect(heat.length).toBe(cached.vertexCount * 3);

    // Corrupt weight distribution heavily on left side, mirror L->R, smooth, and normalize
    const customIdx = new Int32Array(cached.vertexCount * 4);
    const customW = new Float32Array(cached.vertexCount * 4);
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const x = cached.restPositions[v * 3] ?? 0;
      customIdx[v * 4] = x > 0.15 ? armLIdx : 0;
      customW[v * 4] = 2.5; // unnormalized intentionally
    }
    const raw = {
      vertexCount: cached.vertexCount,
      maxInfluences: 4 as const,
      indices: customIdx,
      weights: customW,
    };
    const norm = normalizeRigWeights(raw);
    expect(norm.weights[0]).toBeCloseTo(1.0, 5);

    const smoothed = smoothRigWeights(norm, cached, { boneId: armLIdx, iterations: 2, alpha: 0.4 });
    const mirrored = mirrorRigWeights(smoothed, cached, rig, "L_to_R");
    let mirroredArmRHits = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      if ((cached.restPositions[v * 3] ?? 0) < -0.2 && mirrored.indices[v * 4] === armRIdx) {
        mirroredArmRHits += 1;
      }
    }
    expect(mirroredArmRHits).toBeGreaterThan(0);
  });

  it("deforms vertices and skeleton joints cleanly under FK posing", () => {
    const group = createDefaultDemoHumanoidGroup();
    const rig = fitInitialHCoreRig(group);
    const cached = buildCachedRigMesh(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);

    const restPose = evaluateFkPose(cached, rig, weights, {});
    const raisedPose = evaluateFkPose(cached, rig, weights, {
      upper_arm_L: [0, 0, 70],
    });

    // Left hand vertices must rise strongly in +Y while ankle stays nearly unchanged
    const handLIdx = rig.bones.findIndex((b) => b.name === "hand_L");
    const ankleLIdx = rig.bones.findIndex((b) => b.name === "lower_leg_L");
    expect(raisedPose.posedTails[handLIdx]?.[1] ?? -999).toBeGreaterThan(
      (restPose.posedTails[handLIdx]?.[1] ?? 999) + 0.15,
    );
    expect(raisedPose.posedTails[ankleLIdx]?.[1] ?? -999).toBeCloseTo(
      restPose.posedTails[ankleLIdx]?.[1] ?? 999,
      4,
    );
  });

  it("maintains >=50 undo/redo steps and byte-identical version diff & revert", () => {
    const group = createDefaultDemoHumanoidGroup();
    const baseRig = fitInitialHCoreRig(group);
    const cached = buildCachedRigMesh(group);
    const { weights: baseW } = resolveSkinWeightsCached(cached, baseRig);

    expect(MAX_UNDO_STEPS).toBeGreaterThanOrEqual(50);
    const history = new RigHistoryManager({ rig: baseRig, weights: baseW });

    let currRig = baseRig;
    for (let step = 1; step <= 60; step += 1) {
      currRig = moveRigJoint(currRig, "hand_L", "tail", [0.7 + step * 0.002, 1.4, 0], {
        mirrorSymmetry: false,
      });
      history.push({ rig: currRig, weights: baseW });
    }
    expect(history.undoDepth).toBeGreaterThanOrEqual(50);

    let undoCount = 0;
    while (history.canUndo) {
      const prev = history.undo();
      expect(prev).not.toBeNull();
      undoCount += 1;
    }
    expect(undoCount).toBe(60);
    expect(history.current.rig.bones.find((b) => b.name === "hand_L")?.tail[0]).toBeCloseTo(
      baseRig.bones.find((b) => b.name === "hand_L")?.tail[0] ?? 0,
      6,
    );

    const redoState = history.redo();
    expect(redoState).not.toBeNull();
    expect(redoState?.rig.bones.find((b) => b.name === "hand_L")?.tail[0]).toBeCloseTo(0.702, 5);

    // Byte-identical version snapshot, diff, and revert
    const v1Json = serializeRigCanonical(baseRig, baseW);
    const v1Hash = computeTextHash(v1Json);
    const editedRig = setRigBoneRoll(
      moveRigJoint(baseRig, "upper_arm_L", "head", [0.22, 1.5, 0.04], { mirrorSymmetry: false }),
      "upper_arm_L",
      18,
      { mirrorSymmetry: false },
    );
    const v2Json = serializeRigCanonical(editedRig, baseW);
    const v1Entry = {
      versionId: "v1",
      createdAt: "2026-12-14T00:00:00Z",
      note: "initial",
      rig: baseRig,
      weights: baseW,
      serializedCanonical: v1Json,
      hashSha: v1Hash,
    };
    const v2Entry = {
      versionId: "v2",
      createdAt: "2026-12-14T00:01:00Z",
      note: "arm edit",
      rig: editedRig,
      weights: baseW,
      serializedCanonical: v2Json,
      hashSha: computeTextHash(v2Json),
    };

    const diff = diffRigVersions(v1Entry, v2Entry);
    expect(diff.movedBones.length).toBeGreaterThan(0);
    expect(diff.rollChangedBones.some((r) => r.boneName === "upper_arm_L")).toBe(true);

    // Reverting restores identical canonical JSON byte-for-byte
    const revertedJson = serializeRigCanonical(v1Entry.rig, v1Entry.weights);
    expect(revertedJson).toBe(v1Entry.serializedCanonical);
    expect(computeTextHash(revertedJson)).toBe(v1Entry.hashSha);
  });

  it("highlights low-confidence joints and low-confidence mesh regions", () => {
    const group = createDefaultDemoHumanoidGroup();
    const rig = fitInitialHCoreRig(group);
    const cached = buildCachedRigMesh(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);

    const tweakedRig = {
      ...rig,
      bones: rig.bones.map((b) =>
        b.name === "hand_L" ? { ...b, confidence: 0.35 } : { ...b, confidence: 0.94 },
      ),
    };
    const lowJoints = getLowConfidenceBones(tweakedRig, 0.7);
    expect(lowJoints.map((b) => b.name)).toContain("hand_L");

    const confColors = computeConfidenceHeatmapColors(tweakedRig, weights, 0.7);
    expect(confColors.length).toBe(cached.vertexCount * 3);
    // Vertices weighted strongly to hand_L have red component > blue component (warning highlight)
    const handIdx = tweakedRig.bones.findIndex((b) => b.name === "hand_L");
    let foundLowVertex = false;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      if (weights.indices[v * 4] === handIdx && (weights.weights[v * 4] ?? 0) > 0.6) {
        expect(confColors[v * 3] ?? 0).toBeGreaterThan(confColors[v * 3 + 2] ?? 1);
        foundLowVertex = true;
      }
    }
    expect(foundLowVertex).toBe(true);
  });

  it("estimates Mixamo markers accurately on A-pose splayed-leg humanoids and mirrors marker edits", () => {
    // Build synthetic sculpted A-pose character with 40-deg sloped arms & outward splayed legs
    const group = new THREE.Group();
    const addPart = (
      geo: THREE.BufferGeometry,
      pos: [number, number, number],
      rotZ = 0,
    ) => {
      const m = new THREE.Mesh(geo);
      m.position.set(pos[0], pos[1], pos[2]);
      m.rotation.z = rotZ;
      group.add(m);
    };
    addPart(new THREE.BoxGeometry(0.32, 0.56, 0.2), [0, 1.18, 0]); // Torso (y: 0.90..1.46)
    addPart(new THREE.SphereGeometry(0.12, 16, 12), [0, 1.60, 0.01]); // Head (top 1.72)
    // Arms sloped down ~40 deg from shoulders (x=±0.16, y=1.39) -> hands at (x=±0.54, y=1.06)
    addPart(new THREE.CylinderGeometry(0.05, 0.04, 0.56, 12, 6), [0.35, 1.22, 0], 0.92);
    addPart(new THREE.CylinderGeometry(0.05, 0.04, 0.56, 12, 6), [-0.35, 1.22, 0], -0.92);
    // Legs splayed outward: hips x=±0.11 y=0.86 -> ankles x=±0.24 y=0.04
    addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [0.175, 0.43, 0], 0.16);
    addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [-0.175, 0.43, 0], -0.16);

    const markers = estimateInitialRigMarkers(group);
    expect(RIG_MARKER_SPECS).toHaveLength(12);
    expect(markers.shoulder_L[1]).toBeGreaterThan(1.32);
    expect(markers.elbow_L[1]).toBeLessThan(markers.shoulder_L[1]);
    expect(markers.wrist_L[1]).toBeLessThan(markers.elbow_L[1]);
    // Splayed legs: ankle sits farther outward than knee, knee farther than groin
    expect(markers.knee_L[0]).toBeGreaterThan(0.12);
    expect(markers.ankle_L[0]).toBeGreaterThan(markers.knee_L[0]);

    // Mirror edit updates both sides symmetrically across groin X
    const moved = updateRigMarker(markers, "wrist_L", [0.62, 1.12, 0.04], {
      mirrorSymmetry: true,
    });
    expect(moved.wrist_R[0]).toBeCloseTo(2 * markers.groin[0] - 0.62, 5);
    expect(moved.wrist_R[1]).toBeCloseTo(1.12, 5);

    const rig = fitRigFromMarkers(moved, group);
    expect(rig.bones).toHaveLength(24);
    const upperLegL = rig.bones.find((b) => b.name === "upper_leg_L");
    expect(upperLegL?.tail[0] ?? 0).toBeCloseTo(moved.knee_L[0], 5);
  });

  it("unifies coincident split-normal vertices so flat-shaded meshes deform without tearing", () => {
    const rawGeo = new THREE.BoxGeometry(0.4, 1.4, 0.3, 4, 8, 4).toNonIndexed();
    const mesh = new THREE.Mesh(rawGeo);
    const group = new THREE.Group();
    group.add(mesh);

    const rig = fitInitialHCoreRig(group);
    const cached = buildCachedRigMesh(group);
    expect(cached.weldGroups.length).toBeGreaterThan(0);

    const { weights } = resolveSkinWeightsCached(cached, rig, { smoothIters: 3 });
    for (const grp of cached.weldGroups.slice(0, 20)) {
      const ref = grp[0] ?? 0;
      for (const idx of grp.slice(1)) {
        for (let k = 0; k < 4; k += 1) {
          expect(weights.indices[idx * 4 + k]).toBe(weights.indices[ref * 4 + k]);
          expect(weights.weights[idx * 4 + k] ?? 0).toBeCloseTo(weights.weights[ref * 4 + k] ?? 0, 5);
        }
      }
    }
  });

  it("extracts embedded SkinnedMesh skeleton and weights instead of discarding rigged GLBs", () => {
    const geo = new THREE.BoxGeometry(0.4, 1.6, 0.25, 2, 6, 2);
    const count = geo.getAttribute("position").count;
    const skinIdx = new Uint16Array(count * 4);
    const skinW = new Float32Array(count * 4);
    for (let v = 0; v < count; v += 1) {
      skinIdx[v * 4] = 10; // upper_arm_L
      skinIdx[v * 4 + 1] = 2; // chest
      skinW[v * 4] = 0.7;
      skinW[v * 4 + 1] = 0.3;
    }
    geo.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(skinIdx, 4));
    geo.setAttribute("skinWeight", new THREE.Float32BufferAttribute(skinW, 4));

    const bones: THREE.Bone[] = HCORE_BONE_SPECS.map((spec) => {
      const b = new THREE.Bone();
      b.name = spec.name;
      b.position.set(spec.defaultHead[0], spec.defaultHead[1], spec.defaultHead[2]);
      return b;
    });
    const root = new THREE.Group();
    for (const b of bones) root.add(b);
    const skMesh = new THREE.SkinnedMesh(geo, new THREE.MeshStandardMaterial());
    skMesh.bind(new THREE.Skeleton(bones));
    root.add(skMesh);

    const cached = buildCachedRigMesh(root);
    const extracted = extractEmbeddedRigFromObject(root, cached);
    expect(extracted).not.toBeNull();
    expect(extracted?.rig.bones).toHaveLength(24);
    const upperArmL = extracted?.rig.bones.find((b) => b.name === "upper_arm_L");
    expect(upperArmL?.head[0] ?? 0).toBeCloseTo(0.16, 4);
    expect(extracted?.weights.indices[0]).toBe(10);
    expect(extracted?.weights.weights[0] ?? 0).toBeCloseTo(0.7, 4);
  });

  it("fits 22-bone Mixamo rig without eye bones and isolates L/R thighs via geodesic skinning", () => {
    const group = createDefaultDemoHumanoidGroup();
    // Subdivide leg geometries cleanly so mid-thigh & shin vertices exist for geodesic testing
    group.traverse((c) => {
      if (c instanceof THREE.Mesh && c.name.startsWith("Leg_")) {
        c.geometry.dispose();
        c.geometry = new THREE.CylinderGeometry(0.075, 0.055, 0.84, 16, 8);
      }
    });
    const cached = buildCachedRigMesh(group);
    const markers = estimateInitialRigMarkers(group);
    const mixamoRig = fitMixamoRigFromMarkers(markers, group);

    expect(mixamoRig.template).toBe("Mixamo-22");
    expect(mixamoRig.bones).toHaveLength(22);
    expect(mixamoRig.bones.some((b) => b.name.startsWith("eye_"))).toBe(false);

    const hips = mixamoRig.bones.find((b) => b.name === "hips");
    const legL = mixamoRig.bones.find((b) => b.name === "upper_leg_L");
    const handL = mixamoRig.bones.find((b) => b.name === "hand_L");
    expect((hips?.head[1] ?? 0) > (legL?.head[1] ?? 99)).toBe(true);
    const handLen = Math.hypot(
      (handL?.tail[0] ?? 0) - (handL?.head[0] ?? 0),
      (handL?.tail[1] ?? 0) - (handL?.head[1] ?? 0),
      (handL?.tail[2] ?? 0) - (handL?.head[2] ?? 0),
    );
    expect(handLen).toBeLessThan(0.12);

    const { weights } = resolveSkinWeightsCached(cached, mixamoRig);
    const legLBones = new Set(
      mixamoRig.bones.filter((b) => b.side === "L" && b.region === "leg").map((b) => b.id),
    );
    const legRBones = new Set(
      mixamoRig.bones.filter((b) => b.side === "R" && b.region === "leg").map((b) => b.id),
    );

    let checkedLeftLegVerts = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const x = cached.restPositions[v * 3] ?? 0;
      const y = cached.restPositions[v * 3 + 1] ?? 0;
      if (x > 0.04 && y < 0.72 && y > 0.14) {
        checkedLeftLegVerts += 1;
        let wL = 0;
        let wR = 0;
        for (let k = 0; k < 4; k += 1) {
          const id = weights.indices[v * 4 + k] ?? -1;
          const w = weights.weights[v * 4 + k] ?? 0;
          if (legLBones.has(id)) wL += w;
          if (legRBones.has(id)) wR += w;
        }
        expect(wL).toBeGreaterThan(0.85);
        expect(wR).toBeLessThan(0.05);
      }
    }
    expect(checkedLeftLegVerts).toBeGreaterThan(10);
  });

  it("evaluates character riggability and builds Mixamo Standard Skeleton (65) with 52 deforming bones", () => {
    const group = createDefaultDemoHumanoidGroup();
    const report = checkCharacterRiggability(group);
    expect(report.isRiggable).toBe(true);
    expect(report.needsOrientationFix).toBe(false);
    expect(report.symmetryScore).toBeGreaterThan(70);

    // Lying flat on back should flag needsOrientationFix=true while remaining riggable
    const flatGroup = group.clone();
    flatGroup.rotation.x = Math.PI / 2;
    const flatReport = checkCharacterRiggability(flatGroup);
    expect(flatReport.isRiggable).toBe(true);
    expect(flatReport.needsOrientationFix).toBe(true);

    // Degenerate tiny mesh fails riggability
    const tiny = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1));
    expect(checkCharacterRiggability(tiny).isRiggable).toBe(false);

    // Mixamo-65 Standard Skeleton: 22 core + 30 finger bones = 52 deforming bones, zero eye bones
    const cached = buildCachedRigMesh(group);
    const markers = estimateInitialRigMarkers(group);
    const rig65 = fitMixamoRigFromMarkers(markers, group, { skeletonLod: "standard_65" });
    expect(rig65.template).toBe("Mixamo-65");
    expect(rig65.bones).toHaveLength(52);
    expect(rig65.bones.some((b) => b.name.startsWith("eye_"))).toBe(false);
    expect(rig65.bones.some((b) => b.name === "left_hand_thumb_1")).toBe(true);
    expect(rig65.bones.some((b) => b.name === "right_hand_pinky_3")).toBe(true);

    const { weights } = resolveSkinWeightsCached(cached, rig65);
    expect(weights.vertexCount).toBe(cached.vertexCount);
    for (let v = 0; v < cached.vertexCount; v += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) sum += weights.weights[v * 4 + k] ?? 0;
      expect(sum).toBeCloseTo(1.0, 4);
    }
  });

  it("respects custom shoulder/ankle markers, isolates ribcage from arm heat diffusion, and preserves DQS rest/raised pose", () => {
    const group = createDefaultDemoHumanoidGroup();
    const markers = estimateInitialRigMarkers(group);
    const customMarkers = {
      ...markers,
      shoulder_L: [markers.shoulder_L[0] + 0.025, markers.shoulder_L[1] + 0.02, markers.shoulder_L[2] + 0.01] as [number, number, number],
      shoulder_R: [markers.shoulder_R[0] - 0.025, markers.shoulder_R[1] + 0.02, markers.shoulder_R[2] + 0.01] as [number, number, number],
      ankle_L: [markers.ankle_L[0] + 0.015, markers.ankle_L[1] + 0.01, markers.ankle_L[2]] as [number, number, number],
      ankle_R: [markers.ankle_R[0] - 0.015, markers.ankle_R[1] + 0.01, markers.ankle_R[2]] as [number, number, number],
    };
    const customRig = fitMixamoRigFromMarkers(customMarkers, group);
    const byName = new Map(customRig.bones.map((b) => [b.name, b]));
    expect(byName.get("upper_arm_L")?.head[0]).toBeCloseTo(customMarkers.shoulder_L[0], 4);
    expect(byName.get("upper_arm_L")?.head[1]).toBeCloseTo(customMarkers.shoulder_L[1], 4);
    expect(byName.get("upper_arm_R")?.head[0]).toBeCloseTo(customMarkers.shoulder_R[0], 4);
    expect(byName.get("foot_L")?.head[0]).toBeCloseTo(customMarkers.ankle_L[0], 4);
    expect(byName.get("foot_R")?.head[0]).toBeCloseTo(customMarkers.ankle_R[0], 4);

    // Subdivide torso so interior ribcage vertices exist to verify heat diffusion isolation
    group.traverse((c) => {
      if (c instanceof THREE.Mesh && c.name === "Torso") {
        c.geometry.dispose();
        c.geometry = new THREE.BoxGeometry(0.34, 0.44, 0.22, 6, 8, 4);
      }
    });

    // Screened heat diffusion: interior torso ribcage vertices keep < 0.08 arm weight
    const cached = buildCachedRigMesh(group);
    const rig = fitMixamoRigFromMarkers(markers, group);
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const armIds = new Set(
      rig.bones
        .filter((b) => b.name === "upper_arm_L" || b.name === "upper_arm_R")
        .map((b) => b.id),
    );
    const hipsY = rig.bones.find((b) => b.name === "hips")?.head[1] ?? 0.9;
    const shoulderY = rig.bones.find((b) => b.name === "upper_arm_L")?.head[1] ?? 1.4;
    let checkedRibcageVerts = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const x = cached.restPositions[v * 3] ?? 0;
      const y = cached.restPositions[v * 3 + 1] ?? 0;
      if (Math.abs(x) < 0.09 && y > hipsY + 0.05 && y < shoulderY - 0.04) {
        checkedRibcageVerts += 1;
        let armW = 0;
        for (let k = 0; k < 4; k += 1) {
          const id = weights.indices[v * 4 + k] ?? -1;
          if (armIds.has(id)) armW += weights.weights[v * 4 + k] ?? 0;
        }
        expect(armW).toBeLessThan(0.08);
      }
    }
    expect(checkedRibcageVerts).toBeGreaterThan(4);

    // Dual Quaternion Skinning: identity rest pose reproduces rest vertices within 1e-4,
    // and raising upper_arm_L by 90 deg keeps ribcage anchored & deformed mesh finite
    const restFk = evaluateFkPose(cached, rig, weights, {});
    let maxRestErr = 0;
    for (let i = 0; i < cached.restPositions.length; i += 1) {
      maxRestErr = Math.max(
        maxRestErr,
        Math.abs((restFk.deformedPositions[i] ?? 0) - (cached.restPositions[i] ?? 0)),
      );
    }
    expect(maxRestErr).toBeLessThan(1e-4);

    const raisedFk = evaluateFkPose(cached, rig, weights, { upper_arm_L: [0, 0, 90] });
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const rx = cached.restPositions[v * 3] ?? 0;
      const ry = cached.restPositions[v * 3 + 1] ?? 0;
      const dx = raisedFk.deformedPositions[v * 3] ?? 0;
      const dy = raisedFk.deformedPositions[v * 3 + 1] ?? 0;
      const dz = raisedFk.deformedPositions[v * 3 + 2] ?? 0;
      expect(Number.isFinite(dx) && Number.isFinite(dy) && Number.isFinite(dz)).toBe(true);
      if (Math.abs(rx) < 0.08 && ry > hipsY + 0.05 && ry < shoulderY - 0.05) {
        expect(Math.hypot(dx - rx, dy - ry, dz - (cached.restPositions[v * 3 + 2] ?? 0))).toBeLessThan(0.02);
      }
    }
  });

  it("uses visibility-gated cotangent bone heat so A-pose arms never pull adjacent ribcage vertices", () => {
    const group = new THREE.Group();
    const addPart = (geo: THREE.BufferGeometry, pos: [number, number, number], rotZ = 0) => {
      const m = new THREE.Mesh(geo);
      m.position.set(pos[0], pos[1], pos[2]);
      m.rotation.z = rotZ;
      group.add(m);
    };
    addPart(new THREE.BoxGeometry(0.32, 0.56, 0.2, 6, 8, 4), [0, 1.18, 0]);
    addPart(new THREE.SphereGeometry(0.12, 16, 12), [0, 1.60, 0.01]);
    addPart(new THREE.CylinderGeometry(0.05, 0.04, 0.56, 12, 6), [0.35, 1.22, 0], 0.92);
    addPart(new THREE.CylinderGeometry(0.05, 0.04, 0.56, 12, 6), [-0.35, 1.22, 0], -0.92);
    addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [0.175, 0.43, 0], 0.16);
    addPart(new THREE.CylinderGeometry(0.075, 0.055, 0.86, 12, 6), [-0.175, 0.43, 0], -0.16);

    const cached = buildCachedRigMesh(group);
    expect(cached.restNormals.length).toBe(cached.vertexCount * 3);
    expect(cached.triIndices.length).toBeGreaterThan(100);

    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(group), group);
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const armIds = new Set(
      rig.bones
        .filter((b) => (b.region === "arm" && !b.name.startsWith("shoulder_")))
        .map((b) => b.id),
    );
    const torsoOrClavicleIds = new Set(
      rig.bones
        .filter((b) => b.region === "torso" || b.name.startsWith("shoulder_"))
        .map((b) => b.id),
    );

    // Side ribcage wall of torso box at x = ±0.16, y in [1.08, 1.26] (below armpit) sits very close to the drooping A-pose humerus
    let sideChestVerts = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const x = cached.restPositions[v * 3] ?? 0;
      const y = cached.restPositions[v * 3 + 1] ?? 0;
      if (Math.abs(Math.abs(x) - 0.16) < 0.025 && y >= 1.08 && y <= 1.26) {
        sideChestVerts += 1;
        let armW = 0;
        let torsoW = 0;
        for (let k = 0; k < 4; k += 1) {
          const id = weights.indices[v * 4 + k] ?? -1;
          const w = weights.weights[v * 4 + k] ?? 0;
          if (armIds.has(id)) armW += w;
          if (torsoOrClavicleIds.has(id)) torsoW += w;
        }
        expect(armW).toBeLessThan(0.02);
        expect(torsoW).toBeGreaterThan(0.86);
      }
    }
    expect(sideChestVerts).toBeGreaterThan(4);
  });

  it("computes identical smooth welded normals on unindexed OBJ-style geometry and continuous shoulder geodesic weights", () => {
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.35, 16, 12).toNonIndexed());
    const sphereCached = buildCachedRigMesh(sphere);
    expect(sphereCached.weldedVertexCount).toBeLessThan(sphereCached.vertexCount);
    const outNormals = new Float32Array(sphereCached.vertexCount * 3);
    computeSmoothWeldedNormals(sphereCached.restPositions, sphereCached, outNormals);

    let checkedWelds = 0;
    for (const grp of sphereCached.weldGroups) {
      if (grp.length < 2) continue;
      checkedWelds += 1;
      const g0 = grp[0]!;
      const n0x = outNormals[g0 * 3] ?? 0;
      const n0y = outNormals[g0 * 3 + 1] ?? 0;
      const n0z = outNormals[g0 * 3 + 2] ?? 0;
      for (const gi of grp) {
        const dot =
          n0x * (outNormals[gi * 3] ?? 0) +
          n0y * (outNormals[gi * 3 + 1] ?? 0) +
          n0z * (outNormals[gi * 3 + 2] ?? 0);
        expect(dot).toBeGreaterThan(0.999);
      }
    }
    expect(checkedWelds).toBeGreaterThan(10);

    // Connected manifold leg cylinder at bench scale: no sharp weight cliffs (> 0.35) across edges
    const bench = createDefaultDemoHumanoidGroup();
    const legGeo = new THREE.CylinderGeometry(0.08, 0.06, 0.86, 16, 16).toNonIndexed();
    const legMesh = new THREE.Mesh(legGeo);
    legMesh.position.set(0.12, 0.43, 0);
    const bodyCached = buildCachedRigMesh(bench);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(legMesh), legMesh);
    const legOnlyCached = buildCachedRigMesh(legMesh);
    const { weights } = resolveSkinWeightsCached(legOnlyCached, rig);
    const uaBoneId = rig.bones.find((b) => b.name === "upper_leg_L")?.id ?? 0;
    let maxEdgeJump = 0;
    const boneWeightOf = (v: number) => {
      let s = 0;
      for (let k = 0; k < 4; k += 1) {
        if (weights.indices[v * 4 + k] === uaBoneId) s += weights.weights[v * 4 + k] ?? 0;
      }
      return s;
    };
    for (let e = 0; e < legOnlyCached.edgeSrc.length; e += 1) {
      const a = legOnlyCached.edgeSrc[e] ?? 0;
      const b = legOnlyCached.edgeDst[e] ?? 0;
      maxEdgeJump = Math.max(maxEdgeJump, Math.abs(boneWeightOf(a) - boneWeightOf(b)));
    }
    expect(bodyCached.weldedVertexCount).toBeGreaterThan(0);
    expect(maxEdgeJump).toBeLessThan(0.35);
  });

  it("isolates 5 articulated fingers per hand, keeps neck active with head rigidity, covers No-Fingers hands, and preserves 52-bone embedded rigs", () => {
    // Build a humanoid with 5 distinct separated finger geometry lobes per hand + sculpted feet
    const group = createDefaultDemoHumanoidGroup();
    const palmGeo = new THREE.BoxGeometry(0.08, 0.025, 0.085, 2, 2, 2);
    for (const s of [1, -1] as const) {
      const palm = new THREE.Mesh(palmGeo);
      palm.position.set(s * 0.72, 1.38, 0);
      group.add(palm);

      const fingerConfigs: Array<{ z: number; dx: number; len: number; dz?: number }> = [
        { z: 0.048, dx: 0.045, len: 0.055, dz: 0.02 }, // thumb
        { z: 0.032, dx: 0.085, len: 0.075 },           // index
        { z: 0.011, dx: 0.090, len: 0.085 },           // middle
        { z: -0.010, dx: 0.085, len: 0.075 },          // ring
        { z: -0.032, dx: 0.078, len: 0.062 },          // pinky
      ];
      for (const fc of fingerConfigs) {
        const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.006, fc.len, 8, 6));
        cyl.position.set(s * (0.72 + fc.dx), 1.38, fc.z + (fc.dz ?? 0) * 0.5);
        cyl.rotation.z = Math.PI / 2;
        if (fc.dz) cyl.rotation.y = -s * 0.35;
        group.add(cyl);
      }
    }

    const cached = buildCachedRigMesh(group);
    const markers = estimateInitialRigMarkers(group);
    const rig65 = fitMixamoRigFromMarkers(markers, group, { skeletonLod: "standard_65" });
    const { weights } = resolveSkinWeightsCached(cached, rig65);

    const idByName = new Map(rig65.bones.map((b) => [b.name, b.id]));
    const neckId = idByName.get("neck")!;
    const headId = idByName.get("head")!;
    const torsoAndClavIds = new Set(
      rig65.bones.filter((b) => b.region === "torso" || b.name.startsWith("shoulder_")).map((b) => b.id),
    );

    let neckPrimaryCount = 0;
    const headHeadY = rig65.bones.find((b) => b.name === "head")!.head[1];
    for (let v = 0; v < cached.vertexCount; v += 1) {
      let bestId = 0;
      let bestW = -1;
      let nonHeadW = 0;
      for (let k = 0; k < 4; k += 1) {
        const id = weights.indices[v * 4 + k] ?? 0;
        const w = weights.weights[v * 4 + k] ?? 0;
        if (w > bestW) {
          bestW = w;
          bestId = id;
        }
        if (torsoAndClavIds.has(id)) nonHeadW += w;
      }
      if (bestId === neckId) neckPrimaryCount += 1;
      const vy = cached.restPositions[v * 3 + 1] ?? 0;
      if (vy > headHeadY + 0.04) {
        expect(nonHeadW).toBeLessThan(0.02);
        expect(bestId === headId || bestId === neckId).toBe(true);
      }
    }
    expect(neckPrimaryCount).toBeGreaterThan(0);

    // Check Index vs Pinky isolation
    const leftIndexIds = new Set(rig65.bones.filter((b) => b.name.startsWith("left_hand_index_")).map((b) => b.id));
    const leftPinkyIds = new Set(rig65.bones.filter((b) => b.name.startsWith("left_hand_pinky_")).map((b) => b.id));
    let checkedIndexTips = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      const vx = cached.restPositions[v * 3] ?? 0;
      const vz = cached.restPositions[v * 3 + 2] ?? 0;
      if (vx > 0.79 && Math.abs(vz - 0.032) < 0.008) {
        checkedIndexTips += 1;
        let idxW = 0;
        let pkyW = 0;
        for (let k = 0; k < 4; k += 1) {
          const id = weights.indices[v * 4 + k] ?? -1;
          const w = weights.weights[v * 4 + k] ?? 0;
          if (leftIndexIds.has(id)) idxW += w;
          if (leftPinkyIds.has(id)) pkyW += w;
        }
        expect(pkyW).toBeLessThan(0.02);
        expect(idxW).toBeGreaterThan(0.6);
      }
    }
    expect(checkedIndexTips).toBeGreaterThan(3);

    // No-Fingers (22) covers distal hand vertices instead of cutting them off at wrist
    const rig22 = fitMixamoRigFromMarkers(markers, group, { skeletonLod: "no_fingers_22" });
    const { weights: w22 } = resolveSkinWeightsCached(cached, rig22);
    const hand22Id = rig22.bones.find((b) => b.name === "hand_L")!.id;
    let tipChecked22 = 0;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      if ((cached.restPositions[v * 3] ?? 0) > 0.81) {
        tipChecked22 += 1;
        let hw = 0;
        for (let k = 0; k < 4; k += 1) {
          if (w22.indices[v * 4 + k] === hand22Id) hw += w22.weights[v * 4 + k] ?? 0;
        }
        expect(hw).toBeGreaterThan(0.7);
      }
    }
    expect(tipChecked22).toBeGreaterThan(3);

    // 52-bone embedded extraction preserves Mixamo-65 skeleton instead of flattening to H-Core 24
    const skGeo = new THREE.BoxGeometry(0.3, 1.5, 0.2, 1, 2, 1);
    const cnt = skGeo.getAttribute("position").count;
    const sIdx = new Uint16Array(cnt * 4);
    const sW = new Float32Array(cnt * 4);
    const idx1Pos = rig65.bones.findIndex((b) => b.name === "left_hand_index_1");
    for (let v = 0; v < cnt; v += 1) {
      sIdx[v * 4] = idx1Pos;
      sW[v * 4] = 1;
    }
    skGeo.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(sIdx, 4));
    skGeo.setAttribute("skinWeight", new THREE.Float32BufferAttribute(sW, 4));
    const skBones = rig65.bones.map((b) => {
      const bone = new THREE.Bone();
      bone.name = b.name;
      bone.position.set(b.head[0], b.head[1], b.head[2]);
      return bone;
    });
    const skRoot = new THREE.Group();
    for (const b of skBones) skRoot.add(b);
    const skMesh = new THREE.SkinnedMesh(skGeo, new THREE.MeshStandardMaterial());
    skMesh.bind(new THREE.Skeleton(skBones));
    skRoot.add(skMesh);
    const extracted = extractEmbeddedRigFromObject(skRoot, buildCachedRigMesh(skRoot));
    expect(extracted?.rig.template).toBe("Mixamo-65");
    expect(extracted?.rig.bones).toHaveLength(52);
    expect(extracted?.weights.indices[0]).toBe(idx1Pos);
  });

  it("detects sculpted tiptoe poses and permanently bakes Rigify reverse foot-roll flat rest geometry", () => {
    // Verify already-flat characters skip baking cleanly
    const flatGroup = createDefaultDemoHumanoidGroup();
    const flatMarkers = estimateInitialRigMarkers(flatGroup);
    expect(detectTiptoeFootPitch(flatGroup, flatMarkers).isTiptoe).toBe(false);
    const noOp = bakeFlattenTiptoePose(flatGroup, flatMarkers);
    expect(noOp.baked).toBe(false);
    expect(noOp.object).toBe(flatGroup);

    // Build a synthetic ~1.72m biped with 45 deg elevated heels and flat planted toes
    const tipGroup = new THREE.Group();
    const addMesh = (geo: THREE.BufferGeometry, pos: [number, number, number], rx = 0, rz = 0) => {
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
      m.position.set(pos[0], pos[1], pos[2]);
      m.rotation.set(rx, 0, rz);
      m.updateMatrixWorld(true);
      tipGroup.add(m);
    };
    addMesh(new THREE.BoxGeometry(0.30, 0.56, 0.20, 4, 6, 4), [0, 1.18, 0]);
    addMesh(new THREE.SphereGeometry(0.11, 12, 10), [0, 1.60, 0.01]);
    addMesh(new THREE.CylinderGeometry(0.045, 0.04, 0.54, 10, 4), [0.36, 1.24, 0], 0, 0.92);
    addMesh(new THREE.CylinderGeometry(0.045, 0.04, 0.54, 10, 4), [-0.36, 1.24, 0], 0, -0.92);
    for (const sx of [0.13, -0.13]) {
      // Straight thigh + shin down to elevated ankle around y = 0.16, z = -0.02
      addMesh(new THREE.CylinderGeometry(0.065, 0.045, 0.74, 12, 8), [sx, 0.53, -0.01]);
      // Arched foot descending ~42 deg from heel/ankle (z=-0.04, y=0.10) to ball (z=0.11, y=0.015)
      addMesh(new THREE.BoxGeometry(0.08, 0.04, 0.18, 3, 2, 6), [sx, 0.075, 0.035], 0.70, 0);
      // Flat planted toes from ball (z=0.11) forward to toe tip (z=0.19) resting on y=0.01
      addMesh(new THREE.BoxGeometry(0.08, 0.025, 0.085, 3, 2, 3), [sx, 0.0125, 0.15]);
    }
    tipGroup.updateMatrixWorld(true);

    const origCached = buildCachedRigMesh(tipGroup);
    const tipMarkers = estimateInitialRigMarkers(tipGroup);
    const detected = detectTiptoeFootPitch(tipGroup, tipMarkers);
    expect(detected.isTiptoe).toBe(true);
    expect(detected.maxPitchDeg).toBeGreaterThanOrEqual(24);

    const baked = bakeFlattenTiptoePose(tipGroup, tipMarkers);
    expect(baked.baked).toBe(true);
    expect(baked.appliedRollDegL).toBeGreaterThanOrEqual(24);
    expect(baked.appliedRollDegR).toBeGreaterThanOrEqual(24);

    const bakedCached = buildCachedRigMesh(baked.object);
    expect(bakedCached.vertexCount).toBe(origCached.vertexCount);

    // Welded seams must remain coincident after foot-roll bake
    for (const grp of bakedCached.weldGroups) {
      const a = grp[0] ?? 0;
      for (let i = 1; i < grp.length; i += 1) {
        const b = grp[i] ?? 0;
        const d = Math.hypot(
          (bakedCached.restPositions[a * 3] ?? 0) - (bakedCached.restPositions[b * 3] ?? 0),
          (bakedCached.restPositions[a * 3 + 1] ?? 0) - (bakedCached.restPositions[b * 3 + 1] ?? 0),
          (bakedCached.restPositions[a * 3 + 2] ?? 0) - (bakedCached.restPositions[b * 3 + 2] ?? 0),
        );
        expect(d).toBeLessThan(1e-4);
      }
    }

    // Both heel and toe tips must rest near floor y=0 without curling toes upward
    let heelMinY = Infinity;
    let toeMinY = Infinity;
    for (let v = 0; v < bakedCached.vertexCount; v += 1) {
      const y = bakedCached.restPositions[v * 3 + 1] ?? 0;
      const z = bakedCached.restPositions[v * 3 + 2] ?? 0;
      if (y < 0.25 && z < 0.0) heelMinY = Math.min(heelMinY, y);
      if (y < 0.25 && z > 0.14) toeMinY = Math.min(toeMinY, y);
    }
    expect(heelMinY).toBeLessThan(0.035);
    expect(toeMinY).toBeLessThan(0.035);

    const bakedRig = fitMixamoRigFromMarkers(baked.markers, baked.object, { skeletonLod: "standard_65" });
    const bakedProfile = computeRigRestProfile(bakedRig);
    expect(bakedProfile.restFootPitchL).toBeLessThan(10);
    expect(bakedProfile.restToeCounterL).toBe(0);
  });

  it("respects levelTiptoeFeet: false without fallback foot leveling in rig profile or animations", () => {
    const tipGroup = new THREE.Group();
    const addMesh = (geo: THREE.BufferGeometry, pos: [number, number, number], rx = 0, rz = 0) => {
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
      m.position.set(pos[0], pos[1], pos[2]);
      m.rotation.set(rx, 0, rz);
      m.updateMatrixWorld(true);
      tipGroup.add(m);
    };
    addMesh(new THREE.BoxGeometry(0.30, 0.56, 0.20, 4, 6, 4), [0, 1.18, 0]);
    addMesh(new THREE.SphereGeometry(0.11, 12, 10), [0, 1.60, 0.01]);
    addMesh(new THREE.CylinderGeometry(0.045, 0.04, 0.54, 10, 4), [0.36, 1.24, 0], 0, 0.92);
    addMesh(new THREE.CylinderGeometry(0.045, 0.04, 0.54, 10, 4), [-0.36, 1.24, 0], 0, -0.92);
    for (const sx of [0.13, -0.13]) {
      addMesh(new THREE.CylinderGeometry(0.065, 0.045, 0.74, 12, 8), [sx, 0.53, -0.01]);
      addMesh(new THREE.BoxGeometry(0.08, 0.04, 0.18, 3, 2, 6), [sx, 0.075, 0.035], 0.70, 0);
      addMesh(new THREE.BoxGeometry(0.08, 0.025, 0.085, 3, 2, 3), [sx, 0.0125, 0.15]);
    }
    tipGroup.updateMatrixWorld(true);

    const tipMarkers = estimateInitialRigMarkers(tipGroup);
    const idleClip = RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle")!;

    const rigDisabled = fitMixamoRigFromMarkers(tipMarkers, tipGroup, {
      skeletonLod: "standard_65",
      levelTiptoeFeet: false,
    });
    expect(rigDisabled.bones.find((b) => b.name === "foot_L")?.restPitchDeg).toBe(0);
    expect(rigDisabled.bones.find((b) => b.name === "foot_R")?.restPitchDeg).toBe(0);
    expect(rigDisabled.bones.find((b) => b.name === "toe_L")?.restPitchDeg).toBe(0);
    expect(rigDisabled.bones.find((b) => b.name === "toe_R")?.restPitchDeg).toBe(0);

    const profDisabled = computeRigRestProfile(rigDisabled);
    expect(profDisabled.restFootPitchL).toBe(0);
    expect(profDisabled.restFootPitchR).toBe(0);
    expect(profDisabled.restToeCounterL).toBe(0);
    expect(profDisabled.restToeCounterR).toBe(0);

    const poseDisabled = evaluateRigAnimationPose(idleClip, 0.25, DEFAULT_ANIMATION_PARAMS, profDisabled);
    expect(Math.abs(poseDisabled.rotations.foot_L?.[0] ?? 0)).toBeLessThan(15);

    const rigEnabled = fitMixamoRigFromMarkers(tipMarkers, tipGroup, {
      skeletonLod: "standard_65",
      levelTiptoeFeet: true,
    });
    const profEnabled = computeRigRestProfile(rigEnabled);
    expect(profEnabled.restFootPitchL).toBeGreaterThanOrEqual(20);
    const poseEnabled = evaluateRigAnimationPose(idleClip, 0.25, DEFAULT_ANIMATION_PARAMS, profEnabled);
    expect(poseEnabled.rotations.foot_L?.[0] ?? 0).toBeLessThanOrEqual(-20);
  });
});
