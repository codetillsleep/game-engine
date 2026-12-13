import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  CANONICAL_HUMANOID_LANDMARKS,
  createInitialAnnotationDocument,
  deriveFullLandmarksFromKeyPins,
  mirrorLandmarkPosition,
  mirrorLeftToRight,
  MIXAMO_KEY_LANDMARK_IDS,
  normalizeSkinWeights,
  paintMeshWeights,
  parseAnnotationDocument,
  placeLandmarkWithSymmetry,
  runAnnotationQaChecks,
  seedLandmarksForBounds,
  serializeAnnotationDocument,
} from "../src/lib/annotations";

describe("PRD 5.3/5.4 annotation data helpers and QA checks", () => {
  it("defines all canonical Section 5.3 humanoid landmarks with L/R mirror pairs", () => {
    const ids = CANONICAL_HUMANOID_LANDMARKS.map((s) => s.id);
    expect(ids.length).toBe(22);
    expect(ids).toEqual([
      "head_top",
      "chin",
      "neck_base",
      "chest",
      "mid_spine",
      "pelvis",
      "shoulder_L",
      "shoulder_R",
      "elbow_L",
      "elbow_R",
      "wrist_L",
      "wrist_R",
      "hand_tip_L",
      "hand_tip_R",
      "hip_L",
      "hip_R",
      "knee_L",
      "knee_R",
      "ankle_L",
      "ankle_R",
      "toe_L",
      "toe_R",
    ]);

    expect(mirrorLandmarkPosition([0.46, 1.38, 0.05])).toEqual([-0.46, 1.38, 0.05]);
  });

  it("mirrors left landmarks to right and passes symmetry QA checks", () => {
    const doc = createInitialAnnotationDocument("Hero", true);
    doc.landmarks.shoulder_L = {
      id: "shoulder_L",
      xyz: [0.24, 1.42, -0.01],
      confidence: 1,
      method: "manual",
    };
    doc.landmarks = mirrorLeftToRight(doc.landmarks);
    expect(doc.landmarks.shoulder_R?.xyz).toEqual([-0.24, 1.42, -0.01]);
    expect(doc.landmarks.shoulder_R?.method).toBe("mirrored");

    const qa = runAnnotationQaChecks(doc);
    expect(qa.passed).toBe(true);
    expect(qa.landmarkCoverage).toBe("22/22");
    expect(qa.jointCycleDetected).toBe(false);
  });

  it("enforces max 4 influences, >= 0.01 prune, and sum=1.0 on skin weights", () => {
    const normalized = normalizeSkinWeights([
      { boneId: "pelvis", weight: 0.5 },
      { boneId: "mid_spine", weight: 0.3 },
      { boneId: "hip_L", weight: 0.15 },
      { boneId: "hip_R", weight: 0.04 },
      { boneId: "chest", weight: 0.005 }, // pruned < 0.01
      { boneId: "neck_base", weight: 0.02 }, // 5th exceeds top-4
    ]);
    expect(normalized.length).toBe(4);
    const total = normalized.reduce((acc, item) => acc + item.weight, 0);
    expect(Math.abs(total - 1)).toBeLessThan(1e-4);
    expect(normalized.every((item) => item.weight >= 0.01)).toBe(true);

    // Brush painting against a box geometry writes normalized weights cleanly
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5));
    const painted = paintMeshWeights(box, new THREE.Vector3(0.25, 0.25, 0.25), 0.3, "pelvis", 0.8, {});
    expect(Object.keys(painted).length).toBeGreaterThan(0);

    const doc = createInitialAnnotationDocument("Painted", true);
    doc.weights = painted;
    const roundtrip = parseAnnotationDocument(serializeAnnotationDocument(doc));
    expect(roundtrip.assetName).toBe("Painted");
    expect(runAnnotationQaChecks(roundtrip).passed).toBe(true);
  });

  it("seeds canonical 22 landmarks scaled cleanly inside arbitrary mesh bounds", () => {
    const min: [number, number, number] = [-0.33, -0.5, -0.09];
    const max: [number, number, number] = [0.33, 0.58, 0.09];
    const seeded = seedLandmarksForBounds("Untitled.glb", min, max);
    expect(seeded.assetName).toBe("Untitled.glb");
    expect(Object.keys(seeded.landmarks)).toHaveLength(22);

    for (const spec of CANONICAL_HUMANOID_LANDMARKS) {
      const lm = seeded.landmarks[spec.id];
      const joint = seeded.joints[spec.id];
      expect(lm).toBeDefined();
      expect(joint).toBeDefined();
      expect(lm!.xyz[0]).toBeGreaterThanOrEqual(min[0] - 1e-4);
      expect(lm!.xyz[0]).toBeLessThanOrEqual(max[0] + 1e-4);
      expect(lm!.xyz[1]).toBeGreaterThanOrEqual(min[1] - 1e-4);
      expect(lm!.xyz[1]).toBeLessThanOrEqual(max[1] + 1e-4);
      expect(lm!.xyz[2]).toBeGreaterThanOrEqual(min[2] - 1e-4);
      expect(lm!.xyz[2]).toBeLessThanOrEqual(max[2] + 1e-4);
      expect(joint!.head).toEqual(lm!.xyz);
    }

    const qa = runAnnotationQaChecks(seeded, 0);
    expect(qa.passed).toBe(true);
    expect(qa.maxSymmetryErrorM).toBeCloseTo(0, 4);
  });

  it("mirrors landmarks around an off-center symmetry plane", () => {
    const mirrored = mirrorLandmarkPosition([1.25, 0.5, 0.1], 1.0);
    expect(mirrored).toEqual([0.75, 0.5, 0.1]);
  });

  it("places Mixamo key pins with live symmetry and expands all 22 landmarks + joints cleanly", () => {
    expect(MIXAMO_KEY_LANDMARK_IDS).toHaveLength(8);
    let doc = createInitialAnnotationDocument("MixamoHero.glb", false);

    doc = placeLandmarkWithSymmetry(doc, "chin", [0, 1.52, 0.1], 0, true);
    doc = placeLandmarkWithSymmetry(doc, "pelvis", [0, 0.94, 0.0], 0, true);
    doc = placeLandmarkWithSymmetry(doc, "elbow_L", [0.42, 1.38, -0.02], 0, true);
    doc = placeLandmarkWithSymmetry(doc, "wrist_L", [0.68, 1.34, 0.0], 0, true);
    doc = placeLandmarkWithSymmetry(doc, "knee_L", [0.12, 0.48, 0.02], 0, true);

    expect(doc.landmarks.elbow_R?.xyz).toEqual([-0.42, 1.38, -0.02]);
    expect(doc.landmarks.wrist_R?.xyz).toEqual([-0.68, 1.34, 0]);
    expect(doc.joints.wrist_R?.head).toEqual([-0.68, 1.34, 0]);

    const expanded = deriveFullLandmarksFromKeyPins(doc, [-0.75, 0, -0.15], [0.75, 1.78, 0.15]);
    expect(Object.keys(expanded.landmarks)).toHaveLength(22);
    expect(Object.keys(expanded.joints)).toHaveLength(22);
    expect(expanded.landmarks.wrist_L?.xyz).toEqual([0.68, 1.34, 0]);
    expect(expanded.landmarks.hand_tip_L?.xyz[0]).toBeGreaterThan(0.68);
    const qa = runAnnotationQaChecks(expanded, 0);
    expect(qa.passed).toBe(true);
    expect(qa.landmarkCoverage).toBe("22/22");
  });
});
