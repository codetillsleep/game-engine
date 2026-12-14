import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  buildCachedRigMesh,
  computeConfidenceHeatmapColors,
  computeTextHash,
  computeWeightHeatmapColors,
  diffRigVersions,
  estimateInitialRigMarkers,
  evaluateFkPose,
  extractEmbeddedRigFromObject,
  fitInitialHCoreRig,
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
});
