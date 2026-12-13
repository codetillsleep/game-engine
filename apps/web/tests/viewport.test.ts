import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  applyClientSideRepair,
  BLENDER_ORBIT_CONFIG,
  buildExportFilename,
  centerObjectXZ,
  cloneThreeObject,
  clusterDefectHotspots,
  computeAutoFrameCamera,
  computeAxisPresetCamera,
  computeFocusOnPointFraming,
  computeMeshIntelligence,
  createDefaultDemoHumanoidGroup,
  createDefectiveDemoMesh,
  createStressTestMesh,
  createStudioMatcapDataTexture,
  createUvCheckerDataTexture,
  exportThreeObjectToObj,
  formatBytes,
  inspectThreeObject,
  parseObjFaceCounts,
  rememberOriginalMaterial,
  resolveViewPieKey,
  rotateObject90,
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

  it("removes non-manifold fins via split_non_manifold", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0, // 0
          1, 0, 0, // 1
          0, 1, 0, // 2
          0, -1, 0, // 3
          0, 0.2, 0.2, // 4 (small fin sharing 0-1)
        ]),
        3,
      ),
    );
    geom.setIndex([0, 1, 2, 1, 0, 3, 0, 1, 4]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    expect(before.issues.map((i) => i.code)).toContain("NON_MANIFOLD_EDGES");

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["split_non_manifold"]);
    expect(changes.length).toBeGreaterThan(0);

    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.issues.map((i) => i.code)).not.toContain("NON_MANIFOLD_EDGES");
    expect(after.triangleCount).toBe(2);
  });

  it("preserves UVs and does not fabricate vertex colors during repair", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,
          1, 0, 0,
          0, 1, 0,
        ]),
        3,
      ),
    );
    geom.setAttribute(
      "uv",
      new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2),
    );
    geom.setIndex([0, 1, 2, 0, 1, 0]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, ["drop_degenerate", "fix_winding"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.hasUVs).toBe(true);
    expect(after.hasVertexColors).toBe(false);
    expect(after.triangleCount).toBe(1);
  });

  it("fills 4-edge open boundary holes without creating duplicate vertices", () => {
    const geom = new THREE.BufferGeometry();
    const positions = new Float32Array([
      -0.5, 0, -0.5, // 0
      0.5, 0, -0.5, // 1
      0.5, 1, -0.5, // 2
      -0.5, 1, -0.5, // 3
      -0.5, 0, 0.5, // 4
      0.5, 0, 0.5, // 5
      0.5, 1, 0.5, // 6
      -0.5, 1, 0.5, // 7
    ]);
    // Open box missing top face (3, 7, 6, 2)
    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setIndex([
      0, 1, 5, 0, 5, 4,
      4, 5, 6, 4, 6, 7,
      1, 0, 3, 1, 3, 2,
      0, 4, 7, 0, 7, 3,
      5, 1, 2, 5, 2, 6,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    expect(before.issues.map((i) => i.code)).toContain("OPEN_BOUNDARIES");

    const { repairedRoot } = applyClientSideRepair(mesh, ["fill_small_holes"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    const afterCodes = after.issues.map((i) => i.code);
    expect(afterCodes).not.toContain("OPEN_BOUNDARIES");
    expect(afterCodes).not.toContain("DUPLICATE_VERTICES");
  });

  it("fixes inverted triangle winding on closed manifold meshes", () => {
    const geom = new THREE.BufferGeometry();
    // Single-indexed unit cube with triangle 0 intentionally inverted
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0, // 0
          1, 0, 0, // 1
          1, 1, 0, // 2
          0, 1, 0, // 3
          0, 0, 1, // 4
          1, 0, 1, // 5
          1, 1, 1, // 6
          0, 1, 1, // 7
        ]),
        3,
      ),
    );
    geom.setIndex([
      // Front (+Z) — first triangle inverted ([4, 6, 5] instead of [4, 5, 6])
      4, 6, 5, 4, 6, 7,
      // Back (-Z)
      1, 0, 3, 1, 3, 2,
      // Left (-X)
      0, 4, 7, 0, 7, 3,
      // Right (+X)
      5, 1, 2, 5, 2, 6,
      // Bottom (-Y)
      0, 1, 5, 0, 5, 4,
      // Top (+Y)
      3, 7, 6, 3, 6, 2,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["fix_winding"]);
    expect(changes.some((msg) => msg.includes("Reoriented"))).toBe(true);

    const repairedMesh = repairedRoot as THREE.Mesh;
    const pos = repairedMesh.geometry.getAttribute("position");
    const idx = repairedMesh.geometry.getIndex();
    expect(pos).toBeDefined();
    expect(idx).toBeDefined();

    // Verify positive signed volume (outward normals) after repair
    let vol6 = 0;
    const triCount = (idx?.count ?? 0) / 3;
    for (let t = 0; t < triCount; t += 1) {
      const a = idx!.getX(t * 3);
      const b = idx!.getX(t * 3 + 1);
      const c = idx!.getX(t * 3 + 2);
      const v0x = pos.getX(a), v0y = pos.getY(a), v0z = pos.getZ(a);
      const v1x = pos.getX(b), v1y = pos.getY(b), v1z = pos.getZ(b);
      const v2x = pos.getX(c), v2y = pos.getY(c), v2z = pos.getZ(c);
      vol6 +=
        v0x * (v1y * v2z - v1z * v2y) +
        v0y * (v1z * v2x - v1x * v2z) +
        v0z * (v1x * v2y - v1y * v2x);
    }
    expect(vol6).toBeGreaterThan(0.9);
  });

  it("preserves large multi-part body shells while dropping only tiny stray loose shards", () => {
    const appendGeom = (
      targetPos: number[],
      targetIdx: number[],
      g: THREE.BufferGeometry,
      offsetY: number,
    ): number => {
      const p = g.getAttribute("position");
      const idx = g.getIndex();
      const base = targetPos.length / 3;
      for (let i = 0; i < p.count; i += 1) {
        targetPos.push(p.getX(i), p.getY(i) + offsetY, p.getZ(i));
      }
      const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(p.count / 3);
      for (let t = 0; t < triCount; t += 1) {
        targetIdx.push(
          base + (idx ? idx.getX(t * 3) : t * 3),
          base + (idx ? idx.getX(t * 3 + 1) : t * 3 + 1),
          base + (idx ? idx.getX(t * 3 + 2) : t * 3 + 2),
        );
      }
      return triCount;
    };

    const positions: number[] = [];
    const indices: number[] = [];
    const upper = new THREE.SphereGeometry(0.35, 14, 12);
    const lower = new THREE.SphereGeometry(0.3, 12, 10);
    const upperTris = appendGeom(positions, indices, upper, 1.2);
    const lowerTris = appendGeom(positions, indices, lower, 0.35);
    upper.dispose();
    lower.dispose();

    // Add 1 stray 1-triangle floating shard
    const shardBase = positions.length / 3;
    positions.push(2.0, 2.0, 2.0, 2.1, 2.0, 2.0, 2.0, 2.1, 2.0);
    indices.push(shardBase, shardBase + 1, shardBase + 2);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geom.setIndex(indices);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    const looseBefore = before.issues.find((i) => i.code === "LOOSE_PARTS");
    expect(looseBefore?.count).toBe(1);

    const { repairedRoot } = applyClientSideRepair(mesh, ["drop_loose_parts"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(upperTris + lowerTris);
    expect(after.issues.map((i) => i.code)).not.toContain("LOOSE_PARTS");
  });

  it("skips collinear slit holes in fill_small_holes instead of creating degenerate triangles", () => {
    const geom = new THREE.BufferGeometry();
    // 6-vertex, 7-triangle closed shell whose ONLY open boundary is the 3-edge collinear slit (0-2-1)
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0, // 0
          0.5, 0, 0, // 1
          1, 0, 0, // 2
          0.5, 1, 0, // 3
          0.5, -1, 0, // 4
          0.5, 0, 1, // 5
        ]),
        3,
      ),
    );
    geom.setIndex([
      3, 0, 5,
      0, 4, 5,
      2, 3, 5,
      4, 2, 5,
      0, 3, 1,
      1, 3, 2,
      0, 2, 4,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot, changes } = applyClientSideRepair(mesh, [
      "drop_degenerate",
      "fill_small_holes",
    ]);
    expect(changes).toEqual([]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.issues.map((i) => i.code)).not.toContain("DEGENERATE_FACES");
    expect(after.issues.map((i) => i.code)).not.toContain("LOOSE_PARTS");
    expect(after.triangleCount).toBe(7);
  });

  it("maps Blender Backtick View Pie keys (`+f/`+r/`+l/`+t/`+b/`+o/p/a/Esc) accurately", () => {
    expect(BLENDER_ORBIT_CONFIG.zoomSpeed).toBeLessThan(0.5);
    expect(resolveViewPieKey("f")).toEqual({ type: "preset", preset: "front" });
    expect(resolveViewPieKey("F")).toEqual({ type: "preset", preset: "front" });
    expect(resolveViewPieKey("r")).toEqual({ type: "preset", preset: "right" });
    expect(resolveViewPieKey("l")).toEqual({ type: "preset", preset: "left" });
    expect(resolveViewPieKey("t")).toEqual({ type: "preset", preset: "top" });
    expect(resolveViewPieKey("b")).toEqual({ type: "preset", preset: "back" });
    expect(resolveViewPieKey("o")).toEqual({ type: "preset", preset: "bottom" });
    expect(resolveViewPieKey("d")).toEqual({ type: "preset", preset: "bottom" });
    expect(resolveViewPieKey("p")).toEqual({ type: "toggle-projection" });
    expect(resolveViewPieKey("5", "Numpad5")).toEqual({ type: "toggle-projection" });
    expect(resolveViewPieKey("a")).toEqual({ type: "frame" });
    expect(resolveViewPieKey(".", "NumpadDecimal")).toEqual({ type: "frame" });
    expect(resolveViewPieKey("Escape")).toEqual({ type: "close" });
    expect(resolveViewPieKey("q")).toBeNull();
  });

  it("focuses camera onto clicked edge/surface point via computeFocusOnPointFraming", () => {
    const clicked: [number, number, number] = [0.22, 1.45, 0.08];
    const farPos: [number, number, number] = [0, 1.0, 4.0];
    const oldTarget: [number, number, number] = [0, 0.9, 0];

    const firstFocus = computeFocusOnPointFraming(clicked, farPos, oldTarget, 1.0);
    expect(firstFocus.target).toEqual(clicked);
    const distFirst = Math.hypot(
      firstFocus.position[0] - firstFocus.target[0],
      firstFocus.position[1] - firstFocus.target[1],
      firstFocus.position[2] - firstFocus.target[2],
    );
    expect(distFirst).toBeLessThan(1.0);
    expect(distFirst).toBeCloseTo(0.55, 2);

    // Repeating Alt+RMB at the same point tightens closer smoothly
    const secondFocus = computeFocusOnPointFraming(
      clicked,
      firstFocus.position,
      firstFocus.target,
      1.0,
    );
    const distSecond = Math.hypot(
      secondFocus.position[0] - secondFocus.target[0],
      secondFocus.position[1] - secondFocus.target[1],
      secondFocus.position[2] - secondFocus.target[2],
    );
    expect(distSecond).toBeLessThan(distFirst);
  });

  it("parses exact quad, triangle, and n-gon counts from OBJ text and exposes 0 when absent", () => {
    const pureQuads = parseObjFaceCounts("f 1 2 3 4\nf 5/1 6/2 7/3 8/4\n");
    expect(pureQuads).toEqual({ triangles: 0, quads: 2, ngons: 0 });

    const pureTris = parseObjFaceCounts("f 1 2 3\nf 2 3 4\n");
    expect(pureTris).toEqual({ triangles: 2, quads: 0, ngons: 0 });

    const mixed = parseObjFaceCounts("f 1 2 3\nf 1 2 3 4\nf 1 2 3 4 5\nf 1 2 3 4 5 6\n");
    expect(mixed).toEqual({ triangles: 1, quads: 1, ngons: 2 });

    const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
    const statsNoNative = inspectThreeObject(cube, { format: "glb", fileSizeBytes: null });
    expect(statsNoNative.quadCount).toBe(0);
    expect(statsNoNative.ngonCount).toBe(0);
    expect(statsNoNative.edgeCount).toBeGreaterThan(0);

    const statsWithObj = inspectThreeObject(cube, {
      format: "obj",
      fileSizeBytes: 512,
      nativeFaceCounts: { triangles: 2, quads: 4, ngons: 1 },
    });
    expect(statsWithObj.quadCount).toBe(4);
    expect(statsWithObj.ngonCount).toBe(1);
    expect(statsWithObj.nativeFaceCounts).toEqual({ triangles: 2, quads: 4, ngons: 1 });
  });

  it("clusters spatial defects into tight per-region hotspots sorted by density", () => {
    const spots = clusterDefectHotspots(
      [
        [
          // Smaller cluster near head (2 points)
          0.0, 1.6, 0.05,
          0.02, 1.61, 0.06,
          // Larger cluster near left shoulder (4 points)
          0.35, 1.32, 0.01,
          0.36, 1.33, 0.02,
          0.37, 1.31, 0.01,
          0.35, 1.34, 0.0,
        ],
      ],
      0.15,
    );
    expect(spots).toHaveLength(2);
    expect(spots[0]?.count).toBe(4);
    expect(spots[0]?.center[0]).toBeGreaterThan(0.3);
    expect(spots[1]?.count).toBe(2);
    expect(spots[1]?.center[1]).toBeCloseTo(1.605, 2);
  });

  it("builds normalized export filenames and exports current mesh to OBJ cleanly", () => {
    expect(buildExportFilename("Untitled.glb (Repaired)", "glb")).toBe("untitled_repaired.glb");
    expect(buildExportFilename("Canonical Demo Humanoid", "obj")).toBe(
      "canonical_demo_humanoid.obj",
    );
    expect(buildExportFilename("  ", "glb")).toBe("mesh.glb");

    const origMat = new THREE.MeshStandardMaterial({ color: 0xff5522 });
    const tempWireMat = new THREE.MeshBasicMaterial({ wireframe: true });
    const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), tempWireMat);
    rememberOriginalMaterial(cube, origMat);

    const objText = exportThreeObjectToObj(cube);
    expect(objText).toContain("v ");
    expect(objText).toContain("f ");
    const cleanClone = cloneThreeObject(cube) as THREE.Mesh;
    expect(cleanClone.material).toBeInstanceOf(THREE.MeshStandardMaterial);
    // Verify original mesh in scene was not mutated during export
    expect(cube.material).toBe(tempWireMat);
  });

  it("bakes 90-degree rotations, X/Z centering, and computes local mesh intelligence", () => {
    // Tall horizontal bar along Z placed off-center at (3, 1, -2)
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.3, 2.0));
    bar.position.set(3.0, 1.0, -2.0);

    const offStats = inspectThreeObject(bar, { format: "glb", fileSizeBytes: null });
    const offIntel = computeMeshIntelligence(bar, offStats);
    expect(offIntel.upAxisStatus).toBe("Check Up-Axis (Try Rot X 90°)");
    expect(offIntel.actionHint).toBeTruthy();

    // Rotate +90 around X to stand upright (+Y) and center onto X=0, Z=0
    const upright = rotateObject90(bar, "x", 1);
    const uprightCentered = centerObjectXZ(upright);
    const upStats = inspectThreeObject(uprightCentered, { format: "glb", fileSizeBytes: null });
    expect(upStats.dimensions[1]).toBeCloseTo(2.0, 4);
    expect(upStats.bboxMin[0] + upStats.bboxMax[0]).toBeCloseTo(0, 4);
    expect(upStats.bboxMin[2] + upStats.bboxMax[2]).toBeCloseTo(0, 4);

    // Inspect Canonical Demo Humanoid -> high symmetry, +Y Up, T-Pose, Humanoid Candidate
    const humanoid = createDefaultDemoHumanoidGroup();
    const hStats = inspectThreeObject(humanoid, { format: "canonical", fileSizeBytes: null });
    const hIntel = computeMeshIntelligence(humanoid, hStats);
    expect(hIntel.symmetryPct).toBeGreaterThanOrEqual(85);
    expect(hIntel.upAxisStatus).toBe("+Y Up");
    expect(hIntel.poseEstimate).toBe("T-Pose");
    expect(hIntel.assetHint).toBe("Humanoid Candidate");
  });

  it("detaches connected T-junction non-manifold sheets without ripping surface triangles", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,       // 0
          1, 0, 0,       // 1
          0.5, 0, 0.5,   // 2
          0.5, 0, -0.5,  // 3
          0.5, 2.0, 0,   // 4 (larger connected perpendicular sheet sharing 0-1)
          1.5, 2.0, 0,   // 5
        ]),
        3,
      ),
    );
    geom.setIndex([1, 0, 2, 0, 1, 3, 0, 1, 4, 1, 5, 4]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    expect(before.issues.map((i) => i.code)).toContain("NON_MANIFOLD_EDGES");

    const { repairedRoot } = applyClientSideRepair(mesh, ["split_non_manifold"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(4);
    expect(after.issues.map((i) => i.code)).not.toContain("NON_MANIFOLD_EDGES");
  });

  it("preserves majority surface orientation on open shells when face 0 is inverted", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,   // 0
          0, 1, 0,   // 1
          1.5, 0, 0, // 2
          1.5, 1, 0, // 3
          2.5, 0, 0, // 4
          2.5, 1, 0, // 5
        ]),
        3,
      ),
    );
    // Triangle 0 ([0, 1, 2]) is inverted (-Z), while triangles 1, 2, 3 face +Z.
    geom.setIndex([0, 1, 2, 1, 2, 3, 2, 4, 3, 3, 4, 5]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["fix_winding"]);
    expect(changes.some((msg) => msg.includes("Reoriented 1 triangle"))).toBe(true);

    const repairedMesh = repairedRoot as THREE.Mesh;
    const pos = repairedMesh.geometry.getAttribute("position");
    const idx = repairedMesh.geometry.getIndex()!;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const c = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const n = new THREE.Vector3();
    for (let t = 0; t < 4; t += 1) {
      a.fromBufferAttribute(pos, idx.getX(t * 3));
      b.fromBufferAttribute(pos, idx.getX(t * 3 + 1));
      c.fromBufferAttribute(pos, idx.getX(t * 3 + 2));
      e1.subVectors(b, a);
      e2.subVectors(c, a);
      n.crossVectors(e1, e2).normalize();
      expect(n.z).toBeGreaterThan(0.99);
    }
  });

  it("preserves artist smooth normals across UV seams during full Auto-fix", () => {
    const ny = 0.3;
    const nz = Math.sqrt(1 - ny * ny);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,
          0.5, 0, 0,
          0, 1, 0,
          // Separate UV island seam vertices at identical seam coordinates
          0.5, 0, 0,
          1, 0, 0,
          0, 1, 0,
        ]),
        3,
      ),
    );
    geom.setAttribute(
      "normal",
      new THREE.BufferAttribute(
        new Float32Array([
          0, ny, nz,
          0, ny, nz,
          0, ny, nz,
          0, ny, nz,
          0, ny, nz,
          0, ny, nz,
        ]),
        3,
      ),
    );
    geom.setAttribute(
      "uv",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0,
          0.5, 0,
          0, 1,
          // Discontinuous UV seam
          0.8, 0,
          1.0, 0,
          0.8, 1,
        ]),
        2,
      ),
    );
    geom.setIndex([0, 1, 2, 3, 4, 5]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, [
      "merge_duplicates",
      "drop_degenerate",
      "split_non_manifold",
      "drop_loose_parts",
      "fix_winding",
    ]);
    const normAttr = (repairedRoot as THREE.Mesh).geometry.getAttribute("normal");
    expect(normAttr.count).toBe(6);
    for (let i = 0; i < normAttr.count; i += 1) {
      expect(normAttr.getY(i)).toBeCloseTo(ny, 4);
      expect(normAttr.getZ(i)).toBeCloseTo(nz, 4);
    }
  });

  it("keeps opposite-facing double-sided thin layers separate during merge_duplicates", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,
          1, 0, 0,
          0, 1, 0,
          0, 0, 0,
          0, 1, 0,
          1, 0, 0,
        ]),
        3,
      ),
    );
    geom.setAttribute(
      "normal",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 1,
          0, 0, 1,
          0, 0, 1,
          0, 0, -1,
          0, 0, -1,
          0, 0, -1,
        ]),
        3,
      ),
    );
    geom.setIndex([0, 1, 2, 3, 4, 5]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, [
      "merge_duplicates",
      "drop_degenerate",
    ]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.vertexCount).toBe(6);
    expect(after.triangleCount).toBe(2);
  });

  it("preserves small 4-triangle disconnected surface patches while dropping 1-tri stray shards", () => {
    const sphere = new THREE.SphereGeometry(0.5, 12, 10);
    const sp = sphere.getAttribute("position");
    const si = sphere.getIndex()!;
    const positions: number[] = [];
    const indices: number[] = [];
    for (let i = 0; i < sp.count; i += 1) {
      positions.push(sp.getX(i), sp.getY(i), sp.getZ(i));
    }
    const sphereTris = Math.floor(si.count / 3);
    for (let t = 0; t < sphereTris; t += 1) {
      indices.push(si.getX(t * 3), si.getX(t * 3 + 1), si.getX(t * 3 + 2));
    }
    sphere.dispose();

    // Add a 4-triangle disconnected inset patch (must NEVER be deleted).
    const patchBase = positions.length / 3;
    positions.push(
      1.0, 0.0, 0.0,
      1.3, 0.0, 0.0,
      1.3, 0.3, 0.0,
      1.0, 0.3, 0.0,
      1.15, 0.15, 0.05,
    );
    indices.push(
      patchBase, patchBase + 1, patchBase + 4,
      patchBase + 1, patchBase + 2, patchBase + 4,
      patchBase + 2, patchBase + 3, patchBase + 4,
      patchBase + 3, patchBase, patchBase + 4,
    );

    // Add a 1-triangle floating stray shard (should be dropped).
    const shardBase = positions.length / 3;
    positions.push(3.0, 3.0, 3.0, 3.1, 3.0, 3.0, 3.0, 3.1, 3.0);
    indices.push(shardBase, shardBase + 1, shardBase + 2);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geom.setIndex(indices);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, ["drop_loose_parts"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(sphereTris + 4);
  });

  it("keeps internal shared edges welded when detaching a connected T-junction sheet", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,       // 0
          1, 0, 0,       // 1
          0.5, 0, 0.5,   // 2
          0.5, 0, -0.5,  // 3
          0.5, 2.0, 0,   // 4
          1.5, 2.0, 0,   // 5
        ]),
        3,
      ),
    );
    geom.setIndex([1, 0, 2, 0, 1, 3, 0, 1, 4, 1, 5, 4]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, ["split_non_manifold"]);
    const rMesh = repairedRoot as THREE.Mesh;
    const pos = rMesh.geometry.getAttribute("position");
    const idx = rMesh.geometry.getIndex()!;
    const triCount = Math.floor(idx.count / 3);
    expect(triCount).toBe(4);

    // Find the two triangles belonging to the perpendicular sheet (vertices reaching y = 2.0).
    const sheetTris: Array<[number, number, number]> = [];
    for (let t = 0; t < triCount; t += 1) {
      const a = idx.getX(t * 3);
      const b = idx.getX(t * 3 + 1);
      const c = idx.getX(t * 3 + 2);
      if (pos.getY(a) > 1.5 || pos.getY(b) > 1.5 || pos.getY(c) > 1.5) {
        sheetTris.push([a, b, c]);
      }
    }
    expect(sheetTris).toHaveLength(2);
    const set0 = new Set(sheetTris[0]);
    const sharedVerts = (sheetTris[1] ?? []).filter((vi) => set0.has(vi));
    // Their internal edge (1-4) must remain shared by exact vertex index (no internal crack).
    expect(sharedVerts).toHaveLength(2);
  });

  it("preserves both opposite-winding sides while dropping exact same-winding duplicate faces", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,
          1, 0, 0,
          0, 1, 0,
        ]),
        3,
      ),
    );
    // Triangle 0 (+Z), Triangle 1 exact cyclic duplicate (+Z), Triangle 2 opposite winding (-Z).
    geom.setIndex([0, 1, 2, 1, 2, 0, 0, 2, 1]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, ["split_non_manifold"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(2);
  });

  it("skips fill_small_holes when non-loop interior geometry occupies a boundary loop", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          // Open box [-1, 1] x [0, 1] x [-1, 1] missing top face (loop centered at (0, 1, 0))
          -1, 0, -1,  // 0
           1, 0, -1,  // 1
           1, 1, -1,  // 2
          -1, 1, -1,  // 3
          -1, 0,  1,  // 4
           1, 0,  1,  // 5
           1, 1,  1,  // 6
          -1, 1,  1,  // 7
          // Watertight tetrahedron sitting inside the top loop near (0, 1, 0)
           0.0,  1.0,  0.0,  // 8
           0.15, 1.0,  0.0,  // 9
           0.0,  1.0,  0.15, // 10
           0.0,  1.15, 0.0,  // 11
        ]),
        3,
      ),
    );
    geom.setIndex([
      // 5 sides of box (10 tris)
      0, 1, 5, 0, 5, 4,
      4, 5, 6, 4, 6, 7,
      1, 0, 3, 1, 3, 2,
      0, 4, 7, 0, 7, 3,
      5, 1, 2, 5, 2, 6,
      // Closed tetrahedron (4 tris, 0 open boundary edges)
      8, 10, 9,
      8, 9, 11,
      9, 10, 11,
      10, 8, 11,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["fill_small_holes"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(changes).toHaveLength(0);
    expect(after.triangleCount).toBe(14);
  });

  it("detects and stitches T-junction seams across coarse and dense patches", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0.0, 0.0, 0.0,   // 0
          3.0, 0.0, 0.0,   // 1
          1.5, 2.0, 0.0,   // 2 (coarse triangle top)
          1.0, 0.0, 0.0,   // 3 (T-junction on edge 0->1 at t=1/3)
          2.0, 0.0, 0.0,   // 4 (T-junction on edge 0->1 at t=2/3)
          1.5, -1.5, 0.0,  // 5 (dense patch apex)
        ]),
        3,
      ),
    );
    geom.setIndex([
      0, 1, 2,
      0, 5, 3,
      3, 5, 4,
      4, 5, 1,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    const tjBefore = before.issues.find((i) => i.code === "T_JUNCTIONS");
    expect(tjBefore).toBeDefined();
    expect(tjBefore?.count).toBe(2);
    expect(tjBefore?.highlightPoints?.length).toBeGreaterThan(0);
    expect(tjBefore?.highlightEdges?.length).toBeGreaterThan(0);
    expect(tjBefore?.hotspots?.length).toBeGreaterThan(0);

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["stitch_t_junctions"]);
    expect(changes.some((msg) => msg.includes("Stitched"))).toBe(true);

    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(6);
    expect(after.issues.map((i) => i.code)).not.toContain("T_JUNCTIONS");
    expect(after.issues.map((i) => i.code)).not.toContain("DEGENERATE_FACES");
    const openBefore = before.issues.find((i) => i.code === "OPEN_BOUNDARIES")?.count ?? 0;
    const openAfter = after.issues.find((i) => i.code === "OPEN_BOUNDARIES")?.count ?? 0;
    expect(openAfter).toBeLessThan(openBefore);
  });

  it("subdivides triangles conformally when 2 or 3 edges have T-junction splits", () => {
    // 2-split-edge coarse triangle
    const g2 = new THREE.BufferGeometry();
    g2.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,    // 0
          2, 0, 0,    // 1
          0, 2, 0,    // 2
          1, 0, 0,    // 3 (mid on 0->1)
          1, -1, 0,   // 4
          1, 1, 0,    // 5 (mid on 1->2)
          2, 2, 0,    // 6
        ]),
        3,
      ),
    );
    g2.setIndex([
      0, 1, 2,
      0, 4, 3,
      3, 4, 1,
      1, 6, 5,
      5, 6, 2,
    ]);
    const res2 = applyClientSideRepair(new THREE.Mesh(g2, new THREE.MeshStandardMaterial()), [
      "stitch_t_junctions",
    ]);
    const after2 = inspectThreeObject(res2.repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after2.triangleCount).toBe(7);
    expect(after2.issues.map((i) => i.code)).not.toContain("T_JUNCTIONS");
    expect(after2.issues.map((i) => i.code)).not.toContain("DEGENERATE_FACES");

    // 3-split-edge coarse triangle
    const g3 = new THREE.BufferGeometry();
    g3.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,    // 0
          2, 0, 0,    // 1
          0, 2, 0,    // 2
          1, 0, 0,    // 3 (mid on 0->1)
          1, -1, 0,   // 4
          1, 1, 0,    // 5 (mid on 1->2)
          2, 2, 0,    // 6
          0, 1, 0,    // 7 (mid on 2->0)
          -1, 1, 0,   // 8
        ]),
        3,
      ),
    );
    g3.setIndex([
      0, 1, 2,
      0, 4, 3,
      3, 4, 1,
      1, 6, 5,
      5, 6, 2,
      2, 8, 7,
      7, 8, 0,
    ]);
    const res3 = applyClientSideRepair(new THREE.Mesh(g3, new THREE.MeshStandardMaterial()), [
      "stitch_t_junctions",
    ]);
    const after3 = inspectThreeObject(res3.repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after3.triangleCount).toBe(10);
    expect(after3.issues.map((i) => i.code)).not.toContain("T_JUNCTIONS");
    expect(after3.issues.map((i) => i.code)).not.toContain("DEGENERATE_FACES");
  });

  it("fixes inverted winding across a T-junction seam after stitching into one manifold sheet", () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0.0, 0.0, 0.0,   // 0
          3.0, 0.0, 0.0,   // 1
          1.5, 4.0, 0.0,   // 2 (larger coarse +Z triangle, area=6.0)
          1.0, 0.0, 0.0,   // 3
          2.0, 0.0, 0.0,   // 4
          1.5, -1.5, 0.0,  // 5 (smaller dense -Z patch, total area=2.25)
        ]),
        3,
      ),
    );
    // Dense patch faces are intentionally inverted (-Z)
    geom.setIndex([
      0, 1, 2,
      0, 3, 5,
      3, 4, 5,
      4, 1, 5,
    ]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const { repairedRoot } = applyClientSideRepair(mesh, ["stitch_t_junctions", "fix_winding"]);
    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.triangleCount).toBe(6);
    expect(after.issues.map((i) => i.code)).not.toContain("T_JUNCTIONS");

    const rMesh = repairedRoot as THREE.Mesh;
    const pos = rMesh.geometry.getAttribute("position");
    const idx = rMesh.geometry.getIndex()!;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const c = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const n = new THREE.Vector3();
    for (let t = 0; t < 6; t += 1) {
      a.fromBufferAttribute(pos, idx.getX(t * 3));
      b.fromBufferAttribute(pos, idx.getX(t * 3 + 1));
      c.fromBufferAttribute(pos, idx.getX(t * 3 + 2));
      e1.subVectors(b, a);
      e2.subVectors(c, a);
      n.crossVectors(e1, e2).normalize();
      expect(n.z).toBeGreaterThan(0.99);
    }
  });

  it("detects and merges coincident duplicate vertices on UV-mapped meshes (non-indexed OBJ style)", () => {
    const geom = new THREE.BufferGeometry();
    // Non-indexed quad (6 vertices) with matching UVs at the 2 shared diagonal corners
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0, 0,
          1, 0, 0,
          1, 1, 0,
          0, 0, 0,
          1, 1, 0,
          0, 1, 0,
        ]),
        3,
      ),
    );
    geom.setAttribute(
      "uv",
      new THREE.BufferAttribute(
        new Float32Array([
          0, 0,
          1, 0,
          1, 1,
          0, 0,
          1, 1,
          0, 1,
        ]),
        2,
      ),
    );
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "obj", fileSizeBytes: null });
    const dupIssue = before.issues.find((i) => i.code === "DUPLICATE_VERTICES");
    expect(dupIssue?.count).toBe(2);

    const { repairedRoot } = applyClientSideRepair(mesh, ["merge_duplicates"]);
    const after = inspectThreeObject(repairedRoot, { format: "obj", fileSizeBytes: null });
    expect(after.vertexCount).toBe(4);
    expect(after.issues.map((i) => i.code)).not.toContain("DUPLICATE_VERTICES");
  });

  it("welds micro-gap open-boundary seam corners during stitch_t_junctions", () => {
    const geom = new THREE.BufferGeometry();
    // Two adjacent triangles sharing a seam corner 0.3mm apart on a 1m mesh
    geom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          0.0, 0.0, 0.0,       // 0
          1.0, 0.0, 0.0,       // 1
          0.5, 1.0, 0.0,       // 2
          0.0003, 0.0, 0.0,    // 3 (0.3mm from 0)
          0.5003, 1.0, 0.0,    // 4 (0.3mm from 2)
          -0.4, 0.8, 0.0,      // 5
        ]),
        3,
      ),
    );
    geom.setIndex([0, 1, 2, 3, 4, 5]);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());

    const before = inspectThreeObject(mesh, { format: "glb", fileSizeBytes: null });
    const openBefore = before.issues.find((i) => i.code === "OPEN_BOUNDARIES")?.count ?? 0;
    expect(openBefore).toBe(6);

    const { repairedRoot, changes } = applyClientSideRepair(mesh, ["stitch_t_junctions"]);
    expect(changes.some((msg) => msg.includes("Welded"))).toBe(true);

    const after = inspectThreeObject(repairedRoot, { format: "glb", fileSizeBytes: null });
    expect(after.vertexCount).toBe(4);
    const openAfter = after.issues.find((i) => i.code === "OPEN_BOUNDARIES")?.count ?? 0;
    expect(openAfter).toBe(4);
  });

  it("deduplicates shared world-space vertex positions when exporting OBJ", () => {
    const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
    const objText = exportThreeObjectToObj(cube);
    const vLines = objText.split(/\r?\n/).filter((line) => line.startsWith("v "));
    const fLines = objText.split(/\r?\n/).filter((line) => line.startsWith("f "));
    // A watertight cube has 8 spatial corners even when UVs and normals split into 24 buffer verts
    expect(vLines).toHaveLength(8);
    expect(fLines).toHaveLength(12);
    expect(objText).toContain("vt ");
    expect(objText).toContain("vn ");
  });
});
