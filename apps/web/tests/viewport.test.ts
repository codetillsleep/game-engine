import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  applyClientSideRepair,
  computeAutoFrameCamera,
  computeAxisPresetCamera,
  createDefaultDemoHumanoidGroup,
  createDefectiveDemoMesh,
  createStressTestMesh,
  createStudioMatcapDataTexture,
  createUvCheckerDataTexture,
  formatBytes,
  inspectThreeObject,
  selectLodStrategy,
} from "../src/lib/viewport";

describe("viewport camera framing and LOD strategy", () => {
  it("computes centered auto-frame camera outside bounding sphere", () => {
    const framing = computeAutoFrameCamera([-1, 0, -0.5], [1, 2, 0.5]);
    expect(framing.target).toEqual([0, 1, 0]);
    const dist = Math.hypot(
      framing.position[0] - framing.target[0],
      framing.position[1] - framing.target[1],
      framing.position[2] - framing.target[2],
    );
    expect(dist).toBeGreaterThan(2);
    expect(framing.near).toBeGreaterThan(0);
    expect(framing.far).toBeGreaterThan(dist);

    // Degenerate zero-size bbox remains safe
    const zeroFraming = computeAutoFrameCamera([0, 0, 0], [0, 0, 0]);
    expect(zeroFraming.position[2]).toBeGreaterThan(0);

    // Blender axis presets place camera along canonical axis looking at bbox center
    const front = computeAxisPresetCamera("front", [-1, 0, -1], [1, 2, 1]);
    expect(front.target).toEqual([0, 1, 0]);
    expect(front.position[0]).toBeCloseTo(0, 5);
    expect(front.position[1]).toBeCloseTo(1, 5);
    expect(front.position[2]).toBeGreaterThan(1);

    const right = computeAxisPresetCamera("right", [-1, 0, -1], [1, 2, 1]);
    expect(right.position[0]).toBeGreaterThan(1);
    expect(right.position[1]).toBeCloseTo(1, 5);

    const top = computeAxisPresetCamera("top", [-1, 0, -1], [1, 2, 1]);
    expect(top.position[1]).toBeGreaterThan(2);
    expect(Number.isFinite(top.position[2])).toBe(true);
  });

  it("selects full, preview, and decimated LOD tiers around 1M triangles", () => {
    expect(selectLodStrategy(250_000).tier).toBe("full");
    expect(selectLodStrategy(1_000_000).requiresProgressiveLoad).toBe(false);

    const preview = selectLodStrategy(1_500_000);
    expect(preview.tier).toBe("preview");
    expect(preview.requiresProgressiveLoad).toBe(true);

    const decimated = selectLodStrategy(3_000_000);
    expect(decimated.tier).toBe("decimated");
    expect(decimated.targetRatio).toBeCloseTo(1 / 3, 5);
  });
});

describe("mesh inspector and procedural shading textures", () => {
  it("inspects demo humanoid counts, bounds, and attributes", () => {
    const humanoid = createDefaultDemoHumanoidGroup();
    const stats = inspectThreeObject(humanoid, { format: "canonical", fileSizeBytes: null });

    expect(stats.meshCount).toBe(7);
    expect(stats.triangleCount).toBeGreaterThan(100);
    expect(stats.vertexCount).toBeGreaterThan(100);
    expect(stats.dimensions[1]).toBeGreaterThan(1.5);
    expect(stats.hasNormals).toBe(true);
    expect(stats.hasUVs).toBe(true);
    expect(stats.hasVertexColors).toBe(true);
    expect(stats.issues).toEqual([]);
  });

  it("reports missing UV, vertex color, and >1M LOD warnings", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3),
    );
    const bareMesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
    const bareStats = inspectThreeObject(bareMesh, { format: "stl", fileSizeBytes: 2048 });
    const codes = bareStats.issues.map((i) => i.code);
    expect(codes).toContain("MISSING_NORMALS");
    expect(codes).toContain("MISSING_UV");
    expect(codes).toContain("MISSING_VERTEX_COLORS");

    const stress = createStressTestMesh(1_000_500);
    const stressStats = inspectThreeObject(stress, { format: "benchmark", fileSizeBytes: null });
    expect(stressStats.triangleCount).toBeGreaterThanOrEqual(1_000_000);
  });

  it("detects defects on defective demo mesh and fixes them non-destructively via Auto-fix", () => {
    const dirty = createDefectiveDemoMesh();
    const before = inspectThreeObject(dirty, { format: "defect-demo", fileSizeBytes: null });
    const codes = before.issues.map((i) => i.code);
    expect(codes).toContain("DEGENERATE_FACES");
    expect(codes).toContain("OPEN_BOUNDARIES");
    expect(codes).toContain("LOOSE_PARTS");
    expect(before.rigReadiness.score).toBeLessThan(85);

    const boundaryIssue = before.issues.find((i) => i.code === "OPEN_BOUNDARIES");
    expect(boundaryIssue?.highlightEdges?.length).toBeGreaterThan(0);
    expect(boundaryIssue?.highlightColor).toBe("#f59e0b");
    expect(boundaryIssue?.focusCenter).toHaveLength(3);
    expect(boundaryIssue?.focusRadius).toBeGreaterThan(0);

    const looseIssue = before.issues.find((i) => i.code === "LOOSE_PARTS");
    expect(looseIssue?.highlightTriangles?.length).toBeGreaterThan(0);
    expect(looseIssue?.highlightColor).toBe("#a855f7");

    const { repairedRoot, changes } = applyClientSideRepair(dirty, [
      "merge_duplicates",
      "drop_degenerate",
      "drop_loose_parts",
      "fill_small_holes",
      "fix_winding",
    ]);
    expect(changes.length).toBeGreaterThan(0);

    const after = inspectThreeObject(repairedRoot, { format: "defect-demo", fileSizeBytes: null });
    expect(after.rigReadiness.score).toBeGreaterThan(before.rigReadiness.score);
    expect(after.issues.map((i) => i.code)).not.toContain("DEGENERATE_FACES");
    expect(after.issues.map((i) => i.code)).not.toContain("LOOSE_PARTS");
    expect(after.issues.map((i) => i.code)).not.toContain("OPEN_BOUNDARIES");
  });

  it("generates valid RGBA procedural UV checker and matcap DataTextures", () => {
    const uv = createUvCheckerDataTexture(64, 8);
    expect(uv.image.width).toBe(64);
    expect(uv.image.height).toBe(64);
    expect((uv.image.data as Uint8Array).length).toBe(64 * 64 * 4);

    const matcap = createStudioMatcapDataTexture(64);
    expect(matcap.image.width).toBe(64);
    expect((matcap.image.data as Uint8Array).length).toBe(64 * 64 * 4);
  });

  it("formats byte sizes cleanly", () => {
    expect(formatBytes(null)).toBe("Procedural");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.00 MB");
  });
});
