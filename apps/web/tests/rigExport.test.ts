import * as THREE from "three";
import { beforeAll, describe, expect, it } from "vitest";
import {
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
} from "../src/lib/rigAnimations";
import {
  buildCachedRigMesh,
  estimateInitialRigMarkers,
  evaluateFkPose,
  fitInitialHCoreRig,
  fitMixamoRigFromMarkers,
  HCORE_BONE_SPECS,
  resolveSkinWeightsCached,
} from "../src/lib/rigEditor";
import {
  buildRigExportFilename,
  buildSkinnedExportGroup,
  buildThreeAnimationClip,
  exportRiggedCharacterToGlb,
  exportRiggedCharacterToObj,
  mapBoneName,
} from "../src/lib/rigExport";
import { createDefaultDemoHumanoidGroup, normalizeAndFloorCharacter } from "../src/lib/viewport";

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

describe("rigExport Mixamo naming, GLB skin/animation & OBJ exporter", () => {
  it("maps all 24 canonical H-Core bones to Mixamo, Unity, and Unreal presets without duplicates", () => {
    for (const preset of ["mixamo", "canonical", "unity", "unreal"] as const) {
      const mapped = HCORE_BONE_SPECS.map((s) => mapBoneName(s.name, preset));
      expect(new Set(mapped).size).toBe(24);
    }
    expect(mapBoneName("hips", "mixamo")).toBe("mixamorigHips");
    expect(mapBoneName("upper_arm_L", "mixamo")).toBe("mixamorigLeftArm");
    expect(mapBoneName("toe_R", "mixamo")).toBe("mixamorigRightToeBase");
    expect(buildRigExportFilename("Hero Character.obj", "glb", "mixamo walk")).toBe(
      "hero_character_mixamo_walk.glb",
    );
  });

  it("builds a connected SkinnedMesh group with 24 deforming bones plus leaf _End tip bones", () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitInitialHCoreRig(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);

    const built = buildSkinnedExportGroup(group, cached, rig, weights, { naming: "mixamo" });
    try {
      expect(built.jointBones).toHaveLength(24);
      const skinnedMeshes: THREE.SkinnedMesh[] = [];
      const allBones: THREE.Bone[] = [];
      built.exportGroup.traverse((child) => {
        if (child instanceof THREE.SkinnedMesh) skinnedMeshes.push(child);
        if (child instanceof THREE.Bone) allBones.push(child);
      });
      expect(skinnedMeshes).toHaveLength(1);
      expect(allBones.some((b) => b.name === "mixamorigLeftHand_End")).toBe(true);
      expect(allBones.some((b) => b.name === "mixamorigLeftEye_End")).toBe(true);
      expect(allBones.some((b) => b.name === "mixamorigRightToeBase_End")).toBe(true);

      const first = skinnedMeshes[0];
      expect(first?.skeleton.bones).toHaveLength(24);
      const wAttr = first?.geometry.getAttribute("skinWeight");
      expect(wAttr).toBeDefined();
      if (wAttr) {
        const s0 = wAttr.getX(0) + wAttr.getY(0) + wAttr.getZ(0) + wAttr.getW(0);
        expect(s0).toBeCloseTo(1.0, 4);
      }
    } finally {
      built.dispose();
    }
  });

  it("exports valid binary GLB with Mixamo joints and baked AnimationClip", async () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitInitialHCoreRig(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const walk = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk");
    expect(walk).toBeDefined();

    const glbBuf = await exportRiggedCharacterToGlb(group, cached, rig, weights, {
      naming: "mixamo",
      clip: walk,
      params: DEFAULT_ANIMATION_PARAMS,
      fps: 24,
    });

    const view = new DataView(glbBuf);
    expect(view.getUint32(0, true)).toBe(0x46546c67); // "glTF"
    expect(view.getUint32(4, true)).toBe(2);
    const jsonLen = view.getUint32(12, true);
    const jsonText = new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonLen));
    const doc = JSON.parse(jsonText) as {
      nodes: Array<{ name?: string; skin?: number }>;
      skins?: Array<{ joints: number[] }>;
      animations?: Array<{ name?: string; channels: unknown[] }>;
    };

    expect(doc.skins).toHaveLength(1);
    expect(doc.skins?.[0]?.joints).toHaveLength(24);
    expect(doc.animations).toHaveLength(1);
    expect(doc.animations?.[0]?.channels.length).toBeGreaterThan(5);
    const nodeNames = doc.nodes.map((n) => n.name);
    expect(nodeNames).toContain("mixamorigHips");
    expect(nodeNames).toContain("mixamorigLeftHand_End");
    expect(nodeNames).toContain("mixamorigRightToeBase_End");
  });

  it("exports OBJ cleanly in both rest mode and current posed mode with visibly shifted vertices", () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitInitialHCoreRig(group);
    const { weights } = resolveSkinWeightsCached(cached, rig);

    const restObj = exportRiggedCharacterToObj(group, cached, rig, weights, { poseMode: "rest" });
    const posedObj = exportRiggedCharacterToObj(group, cached, rig, weights, {
      poseMode: "current",
      poseRotations: { upper_arm_L: [0, 0, 70], spine: [25, 0, 0] },
    });

    expect(restObj).toContain("v ");
    expect(restObj).toContain("f ");
    expect(posedObj).toContain("v ");
    expect(posedObj).toContain("f ");
    expect(posedObj).not.toBe(restObj);
  });

  it("exports 22-bone Mixamo-22 rig with zero eye bones and valid Head/Hand/Toe leaf _End tips", async () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const markers = estimateInitialRigMarkers(group);
    const mixamoRig = fitMixamoRigFromMarkers(markers, group);
    const { weights } = resolveSkinWeightsCached(cached, mixamoRig);
    const idle = RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle");
    expect(idle).toBeDefined();

    const glbBuf = await exportRiggedCharacterToGlb(group, cached, mixamoRig, weights, {
      naming: "mixamo",
      clip: idle,
      params: DEFAULT_ANIMATION_PARAMS,
      fps: 24,
    });

    const view = new DataView(glbBuf);
    expect(view.getUint32(0, true)).toBe(0x46546c67);
    const jsonLen = view.getUint32(12, true);
    const jsonText = new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonLen));
    const doc = JSON.parse(jsonText) as {
      nodes: Array<{ name?: string }>;
      skins?: Array<{ joints: number[] }>;
      animations?: Array<{ channels: unknown[] }>;
    };

    expect(doc.skins).toHaveLength(1);
    expect(doc.skins?.[0]?.joints).toHaveLength(22);
    expect(doc.animations).toHaveLength(1);
    const names = doc.nodes.map((n) => n.name ?? "");
    expect(names).toContain("mixamorigHips");
    expect(names).toContain("mixamorigHead_End");
    expect(names).toContain("mixamorigLeftHand_End");
    expect(names).toContain("mixamorigRightToeBase_End");
    expect(names.some((n) => n.includes("Eye"))).toBe(false);
  });

  it("exports Mixamo Standard Skeleton (65) with 52 joints plus 13 leaf _End tips totaling 65 nodes", async () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const markers = estimateInitialRigMarkers(group);
    const rig65 = fitMixamoRigFromMarkers(markers, group, { skeletonLod: "standard_65" });
    const { weights } = resolveSkinWeightsCached(cached, rig65);
    const walk = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk");
    expect(walk).toBeDefined();

    const glbBuf = await exportRiggedCharacterToGlb(group, cached, rig65, weights, {
      naming: "mixamo",
      clip: walk,
      params: DEFAULT_ANIMATION_PARAMS,
      fps: 24,
    });

    const view = new DataView(glbBuf);
    expect(view.getUint32(0, true)).toBe(0x46546c67);
    const jsonLen = view.getUint32(12, true);
    const jsonText = new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonLen));
    const doc = JSON.parse(jsonText) as {
      nodes: Array<{ name?: string }>;
      skins?: Array<{ joints: number[] }>;
      animations?: Array<{ channels: unknown[] }>;
    };

    expect(doc.skins?.[0]?.joints).toHaveLength(52);
    const names = doc.nodes.map((n) => n.name ?? "");
    expect(names).toContain("mixamorigLeftHandIndex3_End");
    expect(names).toContain("mixamorigRightHandThumb3_End");
    expect(names).toContain("mixamorigHead_End");
    const mixamoNodes = names.filter((n) => n.startsWith("mixamorig"));
    expect(mixamoNodes).toHaveLength(65);
  });

  it("enforces quaternion continuity, grounded hips Y track, texture preservation, grounded smooth OBJ export, and cm-to-meter normalization", async () => {
    // 1. Scale normalization (e.g. 170 cm OBJ mesh -> 1.70m, minY === 0)
    const giant = createDefaultDemoHumanoidGroup();
    giant.scale.setScalar(100);
    giant.updateMatrixWorld(true);
    const norm = normalizeAndFloorCharacter(giant);
    expect(norm.scaleFactor).toBeLessThan(0.02);
    expect(norm.finalHeight).toBeCloseTo(1.7, 2);
    const postBox = new THREE.Box3().setFromObject(norm.object);
    expect(postBox.min.y).toBeCloseTo(0, 4);

    // 2. Quaternion shortest-hemisphere continuity + grounded hips.position Y track
    const cached = buildCachedRigMesh(norm.object);
    const markers = estimateInitialRigMarkers(norm.object);
    const rig = fitMixamoRigFromMarkers(markers, norm.object, { skeletonLod: "standard_65" });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const squat = RIG_ANIMATION_CLIPS.find((c) => c.id === "hero_squat")!;
    const animClip = buildThreeAnimationClip(rig, squat, DEFAULT_ANIMATION_PARAMS, {
      naming: "mixamo",
      fps: 24,
      cachedMesh: cached,
      weights,
    });
    const hipsPosTrack = animClip.tracks.find((t) => t.name === "mixamorigHips.position");
    expect(hipsPosTrack).toBeDefined();
    // At deep squat apex (mid frame), hips Y drops below rest hips head Y because feet are grounded
    const midIdx = Math.floor((hipsPosTrack!.values.length / 3) * 0.5);
    expect(hipsPosTrack!.values[midIdx * 3 + 1] ?? 99).toBeLessThan(hipsPosTrack!.values[1] ?? 0);

    for (const track of animClip.tracks) {
      if (!track.name.endsWith(".quaternion")) continue;
      const v = track.values;
      for (let i = 4; i < v.length; i += 4) {
        const dot =
          (v[i - 4] ?? 0) * (v[i] ?? 0) +
          (v[i - 3] ?? 0) * (v[i + 1] ?? 0) +
          (v[i - 2] ?? 0) * (v[i + 2] ?? 0) +
          (v[i - 1] ?? 0) * (v[i + 3] ?? 0);
        expect(dot).toBeGreaterThanOrEqual(-1e-4);
      }
    }

    // 3. Textured source material preserved on export instead of overwritten with matte clay
    const texData = new Uint8Array([255, 64, 32, 255]);
    const tex = new THREE.DataTexture(texData, 1, 1);
    tex.needsUpdate = true;
    const texturedObj = createDefaultDemoHumanoidGroup();
    texturedObj.traverse((c) => {
      if (c instanceof THREE.Mesh) {
        c.material = new THREE.MeshStandardMaterial({ map: tex, color: 0xffffff });
      }
    });
    const tCached = buildCachedRigMesh(texturedObj);
    const built = buildSkinnedExportGroup(texturedObj, tCached, rig, weights, { naming: "mixamo" });
    let hasMap = false;
    built.exportGroup.traverse((c) => {
      if (c instanceof THREE.SkinnedMesh) {
        const mats = Array.isArray(c.material) ? c.material : [c.material];
        for (const m of mats) {
          if (m instanceof THREE.MeshStandardMaterial && m.map) hasMap = true;
        }
      }
    });
    expect(hasMap).toBe(true);
    built.dispose();
    tex.dispose();

    // 4. Posed OBJ export keeps feet grounded and includes smooth normals
    const objStr = exportRiggedCharacterToObj(norm.object, cached, rig, weights, {
      poseMode: "current",
      poseRotations: { upper_leg_L: [-60, 0, 0], lower_leg_L: [75, 0, 0], upper_leg_R: [-60, 0, 0], lower_leg_R: [75, 0, 0] },
    });
    expect(objStr).toContain("vn ");
    let minObjY = Infinity;
    for (const line of objStr.split("\n")) {
      if (!line.startsWith("v ")) continue;
      const parts = line.trim().split(/\s+/);
      const yVal = Number(parts[2]);
      if (Number.isFinite(yVal) && yVal < minObjY) minObjY = yVal;
    }
    expect(minObjY).toBeCloseTo(cached.bboxMin[1], 3);
  });

  it("avoids root-motion final-frame wrap, deduplicates unindexed triangles cleanly, and clamps jump_loop crouch floor", () => {
    // 1. Root-motion (inPlace: false) monotonic progression through final keyframe (f = frameCount)
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(group), group, {
      skeletonLod: "standard_65",
    });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const walk = RIG_ANIMATION_CLIPS.find((c) => c.id === "standard_walk")!;
    const walkClip = buildThreeAnimationClip(
      rig,
      walk,
      { ...DEFAULT_ANIMATION_PARAMS, inPlace: false },
      { naming: "mixamo", fps: 24, cachedMesh: cached, weights },
    );
    const hipsPos = walkClip.tracks.find((t) => t.name === "mixamorigHips.position")!;
    const nKeys = hipsPos.values.length / 3;
    const zFirst = hipsPos.values[2] ?? 0;
    const zPrev = hipsPos.values[(nKeys - 2) * 3 + 2] ?? 0;
    const zLast = hipsPos.values[(nKeys - 1) * 3 + 2] ?? 0;
    expect(zLast).toBeGreaterThan(zPrev);
    expect(zPrev).toBeGreaterThan(zFirst);

    // 2. Seam-preserving vertex deduplication on unindexed geometry
    const boxRaw = new THREE.BoxGeometry(0.4, 1.7, 0.3).toNonIndexed();
    const unindexedRoot = new THREE.Group();
    const unindexedMesh = new THREE.Mesh(boxRaw, new THREE.MeshStandardMaterial());
    unindexedMesh.position.y = 0.85;
    unindexedRoot.add(unindexedMesh);
    unindexedRoot.updateMatrixWorld(true);
    const uCached = buildCachedRigMesh(unindexedRoot);
    const uRig = fitInitialHCoreRig(unindexedRoot);
    const { weights: uWeights } = resolveSkinWeightsCached(uCached, uRig);
    const built = buildSkinnedExportGroup(unindexedRoot, uCached, uRig, uWeights);
    let outSkinned: THREE.SkinnedMesh | undefined;
    built.exportGroup.traverse((c) => {
      if (c instanceof THREE.SkinnedMesh) outSkinned = c;
    });
    expect(outSkinned).toBeDefined();
    const outVerts = outSkinned!.geometry.getAttribute("position").count;
    const outIndices = outSkinned!.geometry.getIndex()?.count ?? 0;
    expect(outVerts).toBeLessThan(36);
    expect(outIndices).toBe(36);
    built.dispose();
    boxRaw.dispose();

    // 3. jump_loop crouch clamps floor >= 0 while air apex lifts cleanly > 0.10m
    const restProf = computeRigRestProfile(rig);
    const jump = RIG_ANIMATION_CLIPS.find((c) => c.id === "jump_loop")!;
    const crouchEval = evaluateRigAnimationPose(jump, 0.14, DEFAULT_ANIMATION_PARAMS, restProf);
    const crouchFk = evaluateFkPose(cached, rig, weights, crouchEval.rotations, crouchEval.rootOffset, {
      lockGroundToRestMinY: false,
      clampFloorToRestMinY: true,
    });
    let crouchMinY = Infinity;
    for (let v = 0; v < cached.vertexCount; v += 1) {
      crouchMinY = Math.min(crouchMinY, crouchFk.deformedPositions[v * 3 + 1] ?? 0);
    }
    expect(crouchMinY).toBeGreaterThanOrEqual(-1e-3);

    const airObj = exportRiggedCharacterToObj(group, cached, rig, weights, {
      poseMode: "current",
      poseRotations: evaluateRigAnimationPose(jump, 0.5, DEFAULT_ANIMATION_PARAMS, restProf).rotations,
      rootOffset: evaluateRigAnimationPose(jump, 0.5, DEFAULT_ANIMATION_PARAMS, restProf).rootOffset,
      lockGroundToRestMinY: false,
      clampFloorToRestMinY: true,
    });
    let airMinY = Infinity;
    for (const line of airObj.split("\n")) {
      if (!line.startsWith("v ")) continue;
      const yVal = Number(line.trim().split(/\s+/)[2]);
      if (Number.isFinite(yVal) && yVal < airMinY) airMinY = yVal;
    }
    expect(airMinY).toBeGreaterThan(0.1);
  });

  it("exports a multi-clip animation pack GLB with valid skins and deduplicated indexed geometry", async () => {
    const group = createDefaultDemoHumanoidGroup();
    const cached = buildCachedRigMesh(group);
    const rig = fitMixamoRigFromMarkers(estimateInitialRigMarkers(group), group, {
      skeletonLod: "standard_65",
    });
    const { weights } = resolveSkinWeightsCached(cached, rig);
    const selectedClips = ["breathing_idle", "standard_walk", "victory_cheer"].map(
      (id) => RIG_ANIMATION_CLIPS.find((c) => c.id === id)!,
    );

    const glbBuf = await exportRiggedCharacterToGlb(group, cached, rig, weights, {
      naming: "mixamo",
      clips: selectedClips,
      fps: 24,
    });
    const view = new DataView(glbBuf);
    expect(view.getUint32(0, true)).toBe(0x46546c67); // 'glTF'
    expect(view.getUint32(4, true)).toBe(2);
    const jsonChunkLen = view.getUint32(12, true);
    const jsonText = new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonChunkLen));
    const gltf = JSON.parse(jsonText) as {
      animations?: Array<{ name?: string; channels?: unknown[] }>;
      skins?: Array<{ joints?: number[] }>;
      meshes?: Array<{ primitives?: Array<{ indices?: number }> }>;
    };

    expect(gltf.animations?.length).toBe(3);
    expect(gltf.animations?.map((a) => a.name)).toEqual([
      "Breathing Idle",
      "Standard Walk",
      "Victory Cheer",
    ]);
    for (const anim of gltf.animations ?? []) {
      expect((anim.channels ?? []).length).toBeGreaterThan(20);
    }
    expect(gltf.skins?.length).toBe(1);
    expect(gltf.skins?.[0]?.joints?.length).toBe(rig.bones.length);
    expect(gltf.meshes?.[0]?.primitives?.[0]?.indices).toBeDefined();
  });
});
