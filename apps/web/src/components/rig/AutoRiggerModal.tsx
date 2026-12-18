"use client";

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { type ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import {
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
} from "@/lib/rigAnimations";
import {
  buildCachedRigMesh,
  type CachedRigMesh,
  computeSmoothWeldedNormals,
  type EditorRig,
  type EditorSkinWeights,
  evaluateFkPose,
  type MixamoSkeletonLod,
  type RiggabilityReport,
  type RigMarkerId,
  type RigMarkerSet,
  updateRigMarker,
  type Vec3,
} from "@/lib/rigEditor";
import { cloneThreeObject } from "@/lib/viewport";

export type AutoRiggerStep = "upload" | "orient" | "markers" | "review";

interface MixamoMarkerGroupInfo {
  label: string;
  color: string;
  ids: readonly RigMarkerId[];
}

const MIXAMO_GROUPS: readonly MixamoMarkerGroupInfo[] = [
  { label: "CHIN", color: "#22d3ee", ids: ["chin"] },
  { label: "SHOULDERS", color: "#38bdf8", ids: ["shoulder_L", "shoulder_R"] },
  { label: "ELBOWS", color: "#facc15", ids: ["elbow_L", "elbow_R"] },
  { label: "WRISTS", color: "#a3e635", ids: ["wrist_L", "wrist_R"] },
  { label: "GROIN", color: "#f472b6", ids: ["groin"] },
  { label: "KNEES", color: "#fb923c", ids: ["knee_L", "knee_R"] },
  { label: "ANKLES", color: "#2dd4bf", ids: ["ankle_L", "ankle_R"] },
];

const MARKER_META: Record<RigMarkerId, { label: string; color: string }> = {
  chin: { label: "CHIN", color: "#22d3ee" },
  wrist_L: { label: "WRISTS", color: "#a3e635" },
  wrist_R: { label: "WRISTS", color: "#a3e635" },
  elbow_L: { label: "ELBOWS", color: "#facc15" },
  elbow_R: { label: "ELBOWS", color: "#facc15" },
  knee_L: { label: "KNEES", color: "#fb923c" },
  knee_R: { label: "KNEES", color: "#fb923c" },
  groin: { label: "GROIN", color: "#f472b6" },
  shoulder_L: { label: "SHOULDERS", color: "#38bdf8" },
  shoulder_R: { label: "SHOULDERS", color: "#38bdf8" },
  ankle_L: { label: "ANKLES", color: "#2dd4bf" },
  ankle_R: { label: "ANKLES", color: "#2dd4bf" },
};

const ALL_VISIBLE_MARKERS: readonly RigMarkerId[] = [
  "chin",
  "shoulder_L",
  "shoulder_R",
  "elbow_L",
  "elbow_R",
  "wrist_L",
  "wrist_R",
  "groin",
  "knee_L",
  "knee_R",
  "ankle_L",
  "ankle_R",
];

const SKELETON_PREVIEW_SEGMENTS: ReadonlyArray<readonly [RigMarkerId, RigMarkerId]> = [
  ["chin", "groin"],
  ["chin", "shoulder_L"],
  ["chin", "shoulder_R"],
  ["shoulder_L", "elbow_L"],
  ["elbow_L", "wrist_L"],
  ["shoulder_R", "elbow_R"],
  ["elbow_R", "wrist_R"],
  ["groin", "knee_L"],
  ["knee_L", "ankle_L"],
  ["groin", "knee_R"],
  ["knee_R", "ankle_R"],
];

function createReviewOctaBoneGeometry(): THREE.BufferGeometry {
  const collarY = 0.18;
  const r = 1.0;
  const vertices = new Float32Array([
    0, 0, 0,
    0, 1, 0,
    r, collarY, 0,
    0, collarY, r,
    -r, collarY, 0,
    0, collarY, -r,
  ]);
  const indices = [
    0, 3, 2,
    0, 4, 3,
    0, 5, 4,
    0, 2, 5,
    1, 2, 3,
    1, 3, 4,
    1, 4, 5,
    1, 5, 2,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(vertices, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function createClayPreviewClone(src: THREE.Object3D): {
  object: THREE.Object3D;
  center: THREE.Vector3;
  diag: number;
} {
  const clone = cloneThreeObject(src);
  const skinned: THREE.SkinnedMesh[] = [];
  clone.traverse((child) => {
    if (child instanceof THREE.SkinnedMesh) skinned.push(child);
  });
  for (const sk of skinned) {
    const plainGeo = sk.geometry.clone();
    plainGeo.deleteAttribute("skinIndex");
    plainGeo.deleteAttribute("skinWeight");
    const m = new THREE.Mesh(plainGeo, sk.material);
    m.name = sk.name;
    m.position.copy(sk.position);
    m.quaternion.copy(sk.quaternion);
    m.scale.copy(sk.scale);
    if (sk.parent) {
      sk.parent.add(m);
      sk.parent.remove(sk);
    }
    sk.geometry.dispose();
  }

  // Compute welded smooth normals so unindexed .OBJ models look silky smooth in Orient, Markers & 3x Loupe
  const previewCached = buildCachedRigMesh(clone);
  const previewMeshes: THREE.Mesh[] = [];
  clone.updateMatrixWorld(true);
  clone.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      previewMeshes.push(child);
    }
  });

  const tmpN = new THREE.Vector3();
  for (const slice of previewCached.slices) {
    const child = previewMeshes[slice.meshIndex];
    if (!child) continue;
    let normAttr = child.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
    if (!normAttr || normAttr.count !== slice.vertexCount) {
      normAttr = new THREE.BufferAttribute(new Float32Array(slice.vertexCount * 3), 3);
      child.geometry.setAttribute("normal", normAttr);
    }
    const invNormMat = new THREE.Matrix3().getNormalMatrix(
      new THREE.Matrix4().copy(child.matrixWorld).invert(),
    );
    for (let i = 0; i < slice.vertexCount; i += 1) {
      const gi = slice.vertexOffset + i;
      tmpN
        .set(
          previewCached.restNormals[gi * 3] ?? 0,
          previewCached.restNormals[gi * 3 + 1] ?? 0,
          previewCached.restNormals[gi * 3 + 2] ?? 1,
        )
        .applyMatrix3(invNormMat)
        .normalize();
      normAttr.setXYZ(i, tmpN.x, tmpN.y, tmpN.z);
    }
    normAttr.needsUpdate = true;

    const mat = new THREE.MeshStandardMaterial({
      color: 0xdcdddf,
      roughness: 0.38,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    if (Array.isArray(child.material)) {
      for (const m of child.material) m.dispose();
    } else if (child.material) {
      child.material.dispose();
    }
    child.material = mat;
  }

  clone.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(clone);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getCenter(center);
    box.getSize(size);
  }
  const diag = Math.max(size.length(), 1.0);
  return { object: clone, center, diag };
}

interface ProjectedMarkerScreen {
  xPct: number;
  yPct: number;
}

function ModalCharacterStage({
  sourceObject,
  markers,
  showProjectedHandles,
  projectRef,
  webglCanvasRef,
  onProjectedUpdate,
}: {
  sourceObject: THREE.Object3D;
  markers: RigMarkerSet;
  showProjectedHandles: boolean;
  projectRef: React.MutableRefObject<((clientX: number, clientY: number, fallbackZ: number) => Vec3 | null) | null>;
  webglCanvasRef: React.MutableRefObject<HTMLCanvasElement | null>;
  onProjectedUpdate: (map: Partial<Record<RigMarkerId, ProjectedMarkerScreen>>) => void;
}) {
  const { camera, gl } = useThree();
  const raycaster = useMemo(() => new THREE.Raycaster(), []);
  const preview = useMemo(() => createClayPreviewClone(sourceObject), [sourceObject]);

  useEffect(() => {
    webglCanvasRef.current = gl.domElement;
    return () => {
      preview.object.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          if (Array.isArray(child.material)) {
            for (const m of child.material) m.dispose();
          } else if (child.material) {
            child.material.dispose();
          }
        }
      });
    };
  }, [preview, gl.domElement, webglCanvasRef]);

  useEffect(() => {
    const { center, diag } = preview;
    const dist = Math.max(diag * 1.32, 1.35);
    camera.position.set(center.x, center.y, center.z + dist);
    camera.lookAt(center.x, center.y, center.z);
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.far = Math.max(80, diag * 40);
    }
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
  }, [preview, camera]);

  useEffect(() => {
    projectRef.current = (clientX: number, clientY: number, fallbackZ: number): Vec3 | null => {
      const rect = gl.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const ndc = new THREE.Vector2(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        -((clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(preview.object, true);
      const maxChord = Math.max(preview.diag * 0.42, 0.35);
      const minGap = Math.max(preview.diag * 0.004, 0.004);
      const h0 = hits[0];
      if (h0) {
        let hBack: THREE.Intersection | undefined;
        for (let i = 1; i < hits.length; i += 1) {
          const cand = hits[i];
          if (!cand) continue;
          const gap = cand.distance - h0.distance;
          if (gap >= minGap && gap <= maxChord) {
            hBack = cand;
            break;
          }
        }
        if (hBack) {
          const mid = h0.point.clone().add(hBack.point).multiplyScalar(0.5);
          return [mid.x, mid.y, mid.z];
        }
        return [h0.point.x, h0.point.y, h0.point.z];
      }
      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -fallbackZ);
      const out = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(plane, out)) {
        return [out.x, out.y, out.z];
      }
      return null;
    };
  }, [projectRef, gl.domElement, raycaster, camera, preview]);

  const lastProjectedRef = useRef<Partial<Record<RigMarkerId, ProjectedMarkerScreen>>>({});

  // Project 3D markers to 2D overlay percentages only when projected coordinates actually move
  useFrame(() => {
    if (!showProjectedHandles) return;
    const tmp = new THREE.Vector3();
    const next: Partial<Record<RigMarkerId, ProjectedMarkerScreen>> = {};
    let changed = false;
    for (const id of ALL_VISIBLE_MARKERS) {
      const p = markers[id];
      tmp.set(p[0], p[1], p[2]).project(camera);
      const xPct = (tmp.x * 0.5 + 0.5) * 100;
      const yPct = (-tmp.y * 0.5 + 0.5) * 100;
      next[id] = { xPct, yPct };
      const prev = lastProjectedRef.current[id];
      if (!prev || Math.abs(prev.xPct - xPct) > 0.05 || Math.abs(prev.yPct - yPct) > 0.05) {
        changed = true;
      }
    }
    if (changed) {
      lastProjectedRef.current = next;
      onProjectedUpdate(next);
    }
  });

  return (
    <>
      <color attach="background" args={["#9d9ea2"]} />
      <hemisphereLight args={["#ffffff", "#63656c", 0.68]} />
      <ambientLight intensity={0.45} />
      <directionalLight position={[2.5, 4.5, 5]} intensity={1.05} />
      <directionalLight position={[-3, 2, 3]} intensity={0.45} />
      <primitive object={preview.object} />
    </>
  );
}

function ModalReviewScene({
  sourceObject,
  cachedMesh,
  rig,
  weights,
  showBones,
}: {
  sourceObject: THREE.Object3D;
  cachedMesh: CachedRigMesh;
  rig: EditorRig;
  weights: EditorSkinWeights;
  showBones: boolean;
}) {
  const { camera } = useThree();
  const preview = useMemo(() => createClayPreviewClone(sourceObject), [sourceObject]);
  const restProfile = useMemo(() => computeRigRestProfile(rig), [rig]);
  const idleClip = useMemo(
    () => RIG_ANIMATION_CLIPS.find((c) => c.id === "breathing_idle") ?? RIG_ANIMATION_CLIPS[0]!,
    [],
  );
  const phaseRef = useRef(0);
  const bindingsRef = useRef<
    Array<{
      vertexOffset: number;
      vertexCount: number;
      invMat: THREE.Matrix4;
      invNormMat: THREE.Matrix3;
      posAttr: THREE.BufferAttribute;
      normAttr: THREE.BufferAttribute;
      geometry: THREE.BufferGeometry;
    }>
  >([]);
  const smoothNormalsBuf = useMemo(
    () => new Float32Array(cachedMesh.vertexCount * 3),
    [cachedMesh.vertexCount],
  );
  const weldNormScratch = useMemo(
    () => new Float32Array(cachedMesh.weldedVertexCount * 3),
    [cachedMesh.weldedVertexCount],
  );
  const jointRefs = useRef<Array<THREE.Mesh | null>>([]);
  const boneBodyRefs = useRef<Array<THREE.Group | null>>([]);
  const orbitRef = useRef<React.ComponentRef<typeof OrbitControls>>(null);
  const boneGeometry = useMemo(() => createReviewOctaBoneGeometry(), []);
  const boneEdgesGeometry = useMemo(() => new THREE.EdgesGeometry(boneGeometry), [boneGeometry]);
  const tmpVec = useMemo(() => new THREE.Vector3(), []);
  const tmpNorm = useMemo(() => new THREE.Vector3(), []);
  const scratchBone = useMemo(
    () => ({
      vH: new THREE.Vector3(),
      vT: new THREE.Vector3(),
      dir: new THREE.Vector3(),
      upY: new THREE.Vector3(0, 1, 0),
      quat: new THREE.Quaternion(),
    }),
    [],
  );

  useEffect(() => {
    return () => {
      boneEdgesGeometry.dispose();
      boneGeometry.dispose();
    };
  }, [boneEdgesGeometry, boneGeometry]);

  useEffect(() => {
    const meshes: THREE.Mesh[] = [];
    preview.object.updateMatrixWorld(true);
    preview.object.traverse((c) => {
      if (c instanceof THREE.Mesh && c.geometry) meshes.push(c);
    });
    const list = [];
    for (const slice of cachedMesh.slices) {
      const m = meshes[slice.meshIndex];
      if (!m) continue;
      const posAttr = m.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
      if (!posAttr) continue;
      let normAttr = m.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
      if (!normAttr || normAttr.count !== slice.vertexCount) {
        normAttr = new THREE.BufferAttribute(new Float32Array(slice.vertexCount * 3), 3);
        m.geometry.setAttribute("normal", normAttr);
      }
      const invMat = new THREE.Matrix4().copy(m.matrixWorld).invert();
      list.push({
        vertexOffset: slice.vertexOffset,
        vertexCount: slice.vertexCount,
        invMat,
        invNormMat: new THREE.Matrix3().getNormalMatrix(invMat),
        posAttr,
        normAttr,
        geometry: m.geometry,
      });
    }
    bindingsRef.current = list;
    return () => {
      preview.object.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          if (Array.isArray(child.material)) {
            for (const m of child.material) m.dispose();
          } else if (child.material) {
            child.material.dispose();
          }
        }
      });
    };
  }, [preview, cachedMesh.slices]);

  useEffect(() => {
    const { center, diag } = preview;
    const dist = Math.max(diag * 1.35, 1.4);
    camera.position.set(center.x + dist * 0.25, center.y + dist * 0.06, center.z + dist);
    if (orbitRef.current) {
      orbitRef.current.target.copy(center);
      orbitRef.current.update();
    } else {
      camera.lookAt(center.x, center.y, center.z);
    }
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.far = Math.max(80, preview.diag * 40);
    }
    camera.updateProjectionMatrix();
  }, [preview, camera]);

  useFrame((_, delta) => {
    phaseRef.current = (phaseRef.current + delta / Math.max(idleClip.durationSec, 0.5)) % 1;
    const sample = evaluateRigAnimationPose(idleClip, phaseRef.current, DEFAULT_ANIMATION_PARAMS, restProfile);
    const rigHeightScale = Math.max(0.25, (cachedMesh.bboxMax[1] - cachedMesh.bboxMin[1]) / 1.7);
    const scaledOffset: Vec3 = [
      sample.rootOffset[0] * rigHeightScale,
      sample.rootOffset[1] * rigHeightScale,
      sample.rootOffset[2] * rigHeightScale,
    ];
    const fk = evaluateFkPose(cachedMesh, rig, weights, sample.rotations, scaledOffset, {
      lockGroundToRestMinY: true,
    });

    computeSmoothWeldedNormals(fk.deformedPositions, cachedMesh, smoothNormalsBuf, weldNormScratch);
    for (const b of bindingsRef.current) {
      for (let i = 0; i < b.vertexCount; i += 1) {
        const gi = b.vertexOffset + i;
        tmpVec
          .set(
            fk.deformedPositions[gi * 3] ?? 0,
            fk.deformedPositions[gi * 3 + 1] ?? 0,
            fk.deformedPositions[gi * 3 + 2] ?? 0,
          )
          .applyMatrix4(b.invMat);
        b.posAttr.setXYZ(i, tmpVec.x, tmpVec.y, tmpVec.z);
        tmpNorm
          .set(
            smoothNormalsBuf[gi * 3] ?? 0,
            smoothNormalsBuf[gi * 3 + 1] ?? 0,
            smoothNormalsBuf[gi * 3 + 2] ?? 1,
          )
          .applyMatrix3(b.invNormMat)
          .normalize();
        b.normAttr.setXYZ(i, tmpNorm.x, tmpNorm.y, tmpNorm.z);
      }
      b.posAttr.needsUpdate = true;
      b.normAttr.needsUpdate = true;
    }

    if (showBones) {
      const { vH, vT, dir, upY, quat } = scratchBone;
      for (let j = 0; j < rig.bones.length; j += 1) {
        const h = fk.posedHeads[j];
        const t = fk.posedTails[j];
        const jm = jointRefs.current[j];
        if (h && jm) jm.position.set(h[0], h[1], h[2]);
        const body = boneBodyRefs.current[j];
        if (body && h && t) {
          vH.set(h[0], h[1], h[2]);
          vT.set(t[0], t[1], t[2]);
          dir.subVectors(vT, vH);
          const len = Math.max(dir.length(), 0.005);
          const thickness = Math.min(Math.max(len * 0.10, 0.006), 0.018);
          dir.normalize();
          quat.setFromUnitVectors(upY, dir);
          body.position.copy(vH);
          body.quaternion.copy(quat);
          body.scale.set(thickness, len, thickness);
        }
      }
    }
  });

  return (
    <>
      <color attach="background" args={["#9d9ea2"]} />
      <OrbitControls ref={orbitRef} enableDamping dampingFactor={0.08} minDistance={0.35} maxDistance={25} />
      <hemisphereLight args={["#ffffff", "#63656c", 0.68]} />
      <ambientLight intensity={0.45} />
      <directionalLight position={[3, 5, 5]} intensity={1.05} />
      <directionalLight position={[-3, 2, -2]} intensity={0.45} />
      <primitive object={preview.object} />
      {showBones && (
        <group renderOrder={10}>
          {rig.bones.map((b, idx) => (
            <group key={b.name}>
              <group
                ref={(el) => {
                  boneBodyRefs.current[idx] = el;
                }}
                position={b.head}
              >
                <mesh geometry={boneGeometry}>
                  <meshStandardMaterial color="#f59e0b" transparent opacity={0.42} depthTest={false} />
                </mesh>
                <lineSegments geometry={boneEdgesGeometry}>
                  <lineBasicMaterial color="#ffffff" transparent opacity={0.85} depthTest={false} />
                </lineSegments>
              </group>
              <mesh
                ref={(el) => {
                  jointRefs.current[idx] = el;
                }}
                position={b.head}
              >
                <sphereGeometry args={[Math.max(preview.diag * 0.0055, 0.006), 10, 10]} />
                <meshBasicMaterial color="#e86a42" depthTest={false} />
              </mesh>
            </group>
          ))}
        </group>
      )}
    </>
  );
}

export interface AutoRiggerModalProps {
  isOpen: boolean;
  step: AutoRiggerStep;
  sourceObject: THREE.Object3D | null;
  previewObject?: THREE.Object3D | null;
  modelTitle: string;
  riggability: RiggabilityReport | null;
  markers: RigMarkerSet;
  mirrorSymmetry: boolean;
  tiptoePitchDeg?: number;
  flattenTiptoeFeet?: boolean;
  bakeSummary?: string | null;
  skeletonLod: MixamoSkeletonLod;
  previewRig: EditorRig | null;
  previewWeights: EditorSkinWeights | null;
  previewCachedMesh: CachedRigMesh | null;
  onStepChange: (step: AutoRiggerStep) => void;
  onClose: () => void;
  onUploadFile: (file: File) => void;
  onLoadDemo: () => void;
  onOrient: (kind: "rotY" | "rotX" | "flip" | "center") => void;
  onChangeMarkers: (next: RigMarkerSet) => void;
  onResetMarkers: () => void;
  onToggleSymmetry: (v: boolean) => void;
  onToggleFlattenTiptoe?: (v: boolean) => void;
  onChangeSkeletonLod: (lod: MixamoSkeletonLod) => void;
  onRunAutoRig: () => void;
  onAcceptRig: () => void;
}

export function AutoRiggerModal({
  isOpen,
  step,
  sourceObject,
  previewObject,
  modelTitle,
  riggability,
  markers,
  mirrorSymmetry,
  tiptoePitchDeg = 0,
  flattenTiptoeFeet = true,
  bakeSummary = null,
  skeletonLod,
  previewRig,
  previewWeights,
  previewCachedMesh,
  onStepChange,
  onClose,
  onUploadFile,
  onLoadDemo,
  onOrient,
  onChangeMarkers,
  onResetMarkers,
  onToggleSymmetry,
  onToggleFlattenTiptoe,
  onChangeSkeletonLod,
  onRunAutoRig,
  onAcceptRig,
}: AutoRiggerModalProps) {
  const [dragOver, setDragOver] = useState(false);
  const [draggingId, setDraggingId] = useState<RigMarkerId | null>(null);
  const [hoverId, setHoverId] = useState<RigMarkerId | null>(null);
  const [hoverGroupIds, setHoverGroupIds] = useState<readonly RigMarkerId[] | null>(null);
  const [showReviewBones, setShowReviewBones] = useState(true);
  const [loupePos, setLoupePos] = useState<{ left: number; top: number } | null>(null);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const webglCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const projectFnRef = useRef<((cx: number, cy: number, z: number) => Vec3 | null) | null>(null);
  const handleElRefs = useRef<Partial<Record<RigMarkerId, HTMLDivElement | null>>>({});
  const lineElRefs = useRef<Array<SVGLineElement | null>>([]);

  const lastPointerRef = useRef<{ clientX: number; clientY: number } | null>(null);

  const drawLoupePixels = useCallback((clientX: number, clientY: number) => {
    const glCanvas = webglCanvasRef.current;
    const loupeCanvas = loupeCanvasRef.current;
    if (!glCanvas || !loupeCanvas) return;
    const glRect = glCanvas.getBoundingClientRect();
    const relX = clientX - glRect.left;
    const relY = clientY - glRect.top;
    const lensSize = 156;
    const ctx = loupeCanvas.getContext("2d");
    if (!ctx) return;

    const dprX = glCanvas.width / Math.max(glRect.width, 1);
    const dprY = glCanvas.height / Math.max(glRect.height, 1);
    const srcCropW = (lensSize / 3.0) * dprX;
    const srcCropH = (lensSize / 3.0) * dprY;
    const srcCenterX = relX * dprX;
    const srcCenterY = relY * dprY;
    const sx = Math.max(0, Math.min(glCanvas.width - srcCropW, srcCenterX - srcCropW * 0.5));
    const sy = Math.max(0, Math.min(glCanvas.height - srcCropH, srcCenterY - srcCropH * 0.5));

    ctx.clearRect(0, 0, lensSize, lensSize);
    ctx.fillStyle = "#9d9ea2";
    ctx.fillRect(0, 0, lensSize, lensSize);
    try {
      ctx.drawImage(glCanvas, sx, sy, srcCropW, srcCropH, 0, 0, lensSize, lensSize);
    } catch {
      // ignore if canvas context unavailable
    }
  }, []);

  const updateLoupeFromClient = useCallback(
    (clientX: number, clientY: number) => {
      lastPointerRef.current = { clientX, clientY };
      const stage = stageRef.current;
      if (!stage) return;
      const stageRect = stage.getBoundingClientRect();
      const lensSize = 156;
      let left = clientX - stageRect.left + 26;
      if (left + lensSize > stageRect.width - 8) {
        left = Math.max(8, clientX - stageRect.left - lensSize - 26);
      }
      const top = Math.max(
        8,
        Math.min(stageRect.height - lensSize - 8, clientY - stageRect.top - lensSize * 0.5),
      );
      setLoupePos({ left, top });
      drawLoupePixels(clientX, clientY);
    },
    [drawLoupePixels],
  );

  useEffect(() => {
    if (draggingId && lastPointerRef.current) {
      drawLoupePixels(lastPointerRef.current.clientX, lastPointerRef.current.clientY);
    }
  }, [draggingId, markers, drawLoupePixels]);

  useEffect(() => {
    if (!draggingId) return;
    const onMove = (ev: PointerEvent) => {
      const fn = projectFnRef.current;
      if (fn) {
        const pt = fn(ev.clientX, ev.clientY, markers[draggingId][2]);
        if (pt) {
          onChangeMarkers(
            updateRigMarker(markers, draggingId, pt, {
              mirrorSymmetry,
              centerX: markers.groin[0],
            }),
          );
        }
      }
      updateLoupeFromClient(ev.clientX, ev.clientY);
    };
    const onUp = () => {
      setDraggingId(null);
      setLoupePos(null);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingId, markers, mirrorSymmetry, onChangeMarkers, updateLoupeFromClient]);

  if (!isOpen) return null;

  const activeMeta = draggingId ? MARKER_META[draggingId] : null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]">
      <div className="flex h-[min(86vh,680px)] w-full max-w-[960px] flex-col overflow-hidden rounded-sm bg-white text-[#2e2f33] shadow-2xl">
        {/* Mixamo Modal Title Bar */}
        <div className="relative flex h-12 shrink-0 items-center justify-center border-b border-[#e5e6ea] bg-white px-5">
          <h2 className="text-[13px] font-bold tracking-[0.08em] text-[#45474d]">AUTO-RIGGER</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Auto-Rigger"
            className="absolute right-4 rounded px-2 py-1 text-lg leading-none text-[#787b84] hover:bg-[#f2f3f5] hover:text-[#222]"
          >
            &times;
          </button>
        </div>

        {/* STEP 1: UPLOAD & RIGGABILITY CHECK */}
        {step === "upload" && (
          <div className="flex min-h-0 flex-1 flex-col justify-between p-8">
            <div className="mx-auto flex w-full max-w-xl flex-1 flex-col justify-center">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  const f = e.dataTransfer.files?.[0];
                  if (f) onUploadFile(f);
                }}
                className={`flex flex-col items-center justify-center rounded border-2 border-dashed p-10 text-center transition ${
                  dragOver ? "border-[#d96b17] bg-[#fff6ef]" : "border-[#cfd2da] bg-[#f8f9fa]"
                }`}
              >
                <div className="text-sm font-bold text-[#33363d]">
                  Drop a 3D Humanoid Character Here
                </div>
                <p className="mt-1.5 text-xs text-[#6e727c]">
                  Upload `.GLB`, `.GLTF`, or `.OBJ` — we verify geometry &amp; symmetry before
                  launching Mixamo marker placement.
                </p>
                <label className="mt-5 cursor-pointer rounded bg-[#d96b17] px-5 py-2.5 text-xs font-bold uppercase tracking-wide text-white shadow-sm hover:bg-[#c55e12]">
                  Select Character File
                  <input
                    type="file"
                    accept=".glb,.gltf,.obj"
                    onChange={(e: ChangeEvent<HTMLInputElement>) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (f) onUploadFile(f);
                    }}
                    className="sr-only"
                  />
                </label>

                <button
                  type="button"
                  onClick={onLoadDemo}
                  className="mt-4 text-xs font-semibold text-[#d96b17] hover:underline"
                >
                  Or load Demo Humanoid Character →
                </button>
              </div>

              {riggability && !riggability.isRiggable && (
                <div className="mt-4 rounded border border-rose-300 bg-rose-50 p-3 text-xs text-rose-800">
                  <div className="font-bold">Unable to map an existing skeleton</div>
                  <div className="mt-1">{riggability.summary}</div>
                  {riggability.checks.map((c) => (
                    <div key={c.id} className="mt-0.5 text-[11px]">
                      • {c.label}: {c.detail}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="flex justify-end border-t border-[#e5e6ea] pt-4">
              <button
                type="button"
                onClick={onClose}
                className="rounded border border-[#d1d4db] bg-white px-4 py-2 text-xs font-bold uppercase tracking-wide text-[#555] hover:bg-[#f4f5f7]"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* STEP 2 & STEP 3 & STEP 4 BODY */}
        {step !== "upload" && sourceObject && (
          <>
            <div className="flex min-h-0 flex-1">
              {/* Left Neutral Gray 3D Character Stage */}
              <div ref={stageRef} className="relative min-w-0 flex-1 select-none bg-[#9d9ea2]">
                {step !== "review" && (
                  <Canvas
                    dpr={[1, 2]}
                    gl={{ preserveDrawingBuffer: true, antialias: true }}
                    camera={{ fov: 38, near: 0.02, far: 200 }}
                  >
                    <ModalCharacterStage
                      sourceObject={sourceObject}
                      markers={markers}
                      showProjectedHandles={step === "markers"}
                      projectRef={projectFnRef}
                      webglCanvasRef={webglCanvasRef}
                      onProjectedUpdate={(proj) => {
                        for (const id of ALL_VISIBLE_MARKERS) {
                          const el = handleElRefs.current[id];
                          const p = proj[id];
                          if (el && p) {
                            el.style.left = `${p.xPct}%`;
                            el.style.top = `${p.yPct}%`;
                          }
                        }
                        for (let i = 0; i < SKELETON_PREVIEW_SEGMENTS.length; i += 1) {
                          const [idA, idB] = SKELETON_PREVIEW_SEGMENTS[i]!;
                          const line = lineElRefs.current[i];
                          const pA = proj[idA];
                          const pB = proj[idB];
                          if (line && pA && pB) {
                            line.setAttribute("x1", `${pA.xPct}%`);
                            line.setAttribute("y1", `${pA.yPct}%`);
                            line.setAttribute("x2", `${pB.xPct}%`);
                            line.setAttribute("y2", `${pB.yPct}%`);
                          }
                        }
                      }}
                    />
                  </Canvas>
                )}

                {step === "review" && previewRig && previewWeights && previewCachedMesh && (
                  <Canvas
                    dpr={[1, 2]}
                    gl={{ preserveDrawingBuffer: true, antialias: true }}
                    camera={{ fov: 38, near: 0.02, far: 200 }}
                  >
                    <ModalReviewScene
                      sourceObject={previewObject ?? sourceObject}
                      cachedMesh={previewCachedMesh}
                      rig={previewRig}
                      weights={previewWeights}
                      showBones={showReviewBones}
                    />
                  </Canvas>
                )}

                {/* Crisp 2D Skeleton Line Preview + White Center Symmetry Guide */}
                {(step === "orient" || step === "markers") && (
                  <div className="pointer-events-none absolute inset-y-4 left-1/2 w-px -translate-x-1/2 bg-white/80" />
                )}
                {step === "markers" && (
                  <svg className="pointer-events-none absolute inset-0 h-full w-full">
                    {SKELETON_PREVIEW_SEGMENTS.map(([a, b], idx) => (
                      <line
                        key={`${a}-${b}`}
                        ref={(el) => {
                          lineElRefs.current[idx] = el;
                        }}
                        stroke="rgba(255,255,255,0.55)"
                        strokeWidth="1.5"
                        strokeDasharray="4 3"
                      />
                    ))}
                  </svg>
                )}

                {/* Left-Edge Mixamo Marker Legend (interactive hover highlight) */}
                {step === "markers" && (
                  <div className="absolute left-5 top-1/2 z-10 flex -translate-y-1/2 flex-col gap-2">
                    {MIXAMO_GROUPS.map((grp) => {
                      const isActive =
                        (draggingId !== null && grp.ids.includes(draggingId)) ||
                        (hoverId !== null && grp.ids.includes(hoverId)) ||
                        hoverGroupIds === grp.ids;
                      return (
                        <div
                          key={grp.label}
                          onPointerEnter={() => setHoverGroupIds(grp.ids)}
                          onPointerLeave={() => setHoverGroupIds((cur) => (cur === grp.ids ? null : cur))}
                          className="flex cursor-default items-center gap-2.5"
                        >
                          <span
                            className={`w-16 text-[10px] font-bold tracking-wider ${
                              isActive ? "text-white" : "text-white/85"
                            }`}
                          >
                            {grp.label}
                          </span>
                          <div className="flex items-center gap-1.5">
                            {grp.ids.map((id) => (
                              <span
                                key={id}
                                className="flex h-6 w-6 items-center justify-center rounded-full border-2 bg-black/10"
                                style={{
                                  borderColor: grp.color,
                                  boxShadow: isActive ? `0 0 8px ${grp.color}` : undefined,
                                }}
                              >
                                <span
                                  className="h-1.5 w-1.5 rounded-full"
                                  style={{ backgroundColor: grp.color }}
                                />
                              </span>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Interactive Projected Ring Handles directly over the Character */}
                {step === "markers" &&
                  ALL_VISIBLE_MARKERS.map((id) => {
                    const meta = MARKER_META[id];
                    const isActive =
                      draggingId === id ||
                      hoverId === id ||
                      Boolean(hoverGroupIds?.includes(id));
                    return (
                      <div
                        key={id}
                        ref={(el) => {
                          handleElRefs.current[id] = el;
                        }}
                        onPointerEnter={() => setHoverId(id)}
                        onPointerLeave={() => setHoverId((cur) => (cur === id ? null : cur))}
                        onPointerDown={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setDraggingId(id);
                          updateLoupeFromClient(e.clientX, evClientYFallback(e));
                        }}
                        style={{
                          borderColor: isActive ? "#ffffff" : meta.color,
                          boxShadow: `0 0 0 1px rgba(0,0,0,0.45), 0 0 10px ${meta.color}66`,
                        }}
                        className="absolute z-10 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 cursor-grab items-center justify-center rounded-full border-[2.5px] bg-black/15 active:cursor-grabbing"
                      >
                        <span
                          className="h-1.5 w-1.5 rounded-full"
                          style={{ backgroundColor: meta.color }}
                        />
                      </div>
                    );
                  })}

                {/* LIVE 3X ZOOMED-IN MIXAMO MAGNIFIER LOUPE WHILE DRAGGING */}
                {step === "markers" && draggingId && loupePos && activeMeta && (
                  <div
                    style={{ left: loupePos.left, top: loupePos.top }}
                    className="pointer-events-none absolute z-30 h-[156px] w-[156px] overflow-hidden rounded-full border-[3px] border-white bg-[#9d9ea2] shadow-2xl"
                  >
                    <canvas ref={loupeCanvasRef} width={156} height={156} className="h-full w-full" />
                    {/* Crosshair & Active Target Ring Centered in Lens */}
                    <div className="pointer-events-none absolute inset-x-0 top-1/2 h-px bg-white/60" />
                    <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-white/60" />
                    <div
                      style={{ borderColor: activeMeta.color }}
                      className="pointer-events-none absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-[2.5px]"
                    >
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ backgroundColor: activeMeta.color }}
                      />
                    </div>
                    <div className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full bg-black/75 px-2.5 py-0.5 text-[9px] font-bold tracking-wider text-white">
                      {activeMeta.label} 3x
                    </div>
                  </div>
                )}

                {step === "review" && (
                  <button
                    type="button"
                    onClick={() => setShowReviewBones((s) => !s)}
                    className="absolute bottom-3 left-3 rounded bg-black/65 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-black/80"
                  >
                    {showReviewBones ? "Hide Skeleton Overlay" : "Show Skeleton Overlay"}
                  </button>
                )}
              </div>

              {/* Right White Mixamo Guide Sidebar */}
              <div className="flex w-64 shrink-0 flex-col justify-between border-l border-[#e3e4e8] bg-white p-5">
                {step === "orient" && (
                  <div className="space-y-4">
                    <div>
                      <h3 className="text-[13px] font-bold text-[#33363d]">Orient your character</h3>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#6b707a]">
                        Rotate <span className="font-semibold text-[#333]">{modelTitle}</span> so
                        it stands upright (+Y up) facing straight forward toward you.
                      </p>
                    </div>

                    {riggability && (
                      <div className="space-y-1.5 rounded border border-[#e6e7eb] bg-[#f8f9fb] p-2.5">
                        <div className="text-[10px] font-bold uppercase tracking-wider text-[#666b75]">
                          Riggability Diagnostics
                        </div>
                        {riggability.checks.map((c) => (
                          <div key={c.id} className="text-[11px]">
                            <span
                              className={`mr-1.5 inline-block h-2 w-2 rounded-full ${
                                c.status === "pass"
                                  ? "bg-emerald-500"
                                  : c.status === "warn"
                                    ? "bg-amber-500"
                                    : "bg-rose-500"
                              }`}
                            />
                            <span className="font-semibold text-[#333]">{c.label}:</span>{" "}
                            <span className="text-[#666]">{c.detail}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    <div className="grid grid-cols-2 gap-2">
                      <button
                        type="button"
                        onClick={() => onOrient("rotY")}
                        className="rounded border border-[#d1d4db] bg-[#f5f6f8] py-2 text-[11px] font-semibold text-[#333] hover:bg-[#ebedf0]"
                      >
                        Rotate +90° Y
                      </button>
                      <button
                        type="button"
                        onClick={() => onOrient("rotX")}
                        className="rounded border border-[#d1d4db] bg-[#f5f6f8] py-2 text-[11px] font-semibold text-[#333] hover:bg-[#ebedf0]"
                      >
                        Rotate +90° X
                      </button>
                      <button
                        type="button"
                        onClick={() => onOrient("flip")}
                        className="rounded border border-[#d1d4db] bg-[#f5f6f8] py-2 text-[11px] font-semibold text-[#333] hover:bg-[#ebedf0]"
                      >
                        Flip 180° Y
                      </button>
                      <button
                        type="button"
                        onClick={() => onOrient("center")}
                        className="rounded border border-[#d1d4db] bg-[#f5f6f8] py-2 text-[11px] font-semibold text-[#333] hover:bg-[#ebedf0]"
                      >
                        Center Floor
                      </button>
                    </div>
                  </div>
                )}

                {step === "markers" && (
                  <div className="space-y-4">
                    <div>
                      <h3 className="text-[13px] font-bold text-[#33363d]">Place markers</h3>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#6b707a]">
                        Drag markers onto your character using the 3x zoom lens, then press Next to
                        start Auto-Rigging.
                      </p>
                    </div>

                    {/* Dark Mixamo Reference Example Card */}
                    <div className="flex items-center gap-2 rounded bg-[#272729] p-3 text-white">
                      <div className="space-y-1 text-[9px] font-bold tracking-wider">
                        {MIXAMO_GROUPS.map((g) => (
                          <div key={g.label} className="flex items-center justify-between gap-2">
                            <span className="text-[#cfd2dc]">{g.label}</span>
                            <span
                              className="h-2.5 w-2.5 rounded-full border-2"
                              style={{ borderColor: g.color }}
                            />
                          </div>
                        ))}
                      </div>
                      <svg viewBox="0 0 100 120" className="h-36 flex-1">
                        <circle cx="50" cy="13" r="8" fill="#6b6e78" />
                        <path
                          d="M44 22 L56 22 L64 31 L90 36 L89 43 L62 40 L59 62 L66 112 L59 112 L50 68 L41 112 L34 112 L41 62 L38 40 L11 43 L10 36 L36 31 Z"
                          fill="#6b6e78"
                        />
                        <circle cx="50" cy="21" r="3" fill="none" stroke="#22d3ee" strokeWidth="1.5" />
                        <circle cx="64" cy="34" r="3" fill="none" stroke="#38bdf8" strokeWidth="1.5" />
                        <circle cx="36" cy="34" r="3" fill="none" stroke="#38bdf8" strokeWidth="1.5" />
                        <circle cx="74" cy="37" r="3" fill="none" stroke="#facc15" strokeWidth="1.5" />
                        <circle cx="26" cy="37" r="3" fill="none" stroke="#facc15" strokeWidth="1.5" />
                        <circle cx="88" cy="39" r="3" fill="none" stroke="#a3e635" strokeWidth="1.5" />
                        <circle cx="12" cy="39" r="3" fill="none" stroke="#a3e635" strokeWidth="1.5" />
                        <circle cx="50" cy="63" r="3" fill="none" stroke="#f472b6" strokeWidth="1.5" />
                        <circle cx="62" cy="86" r="3" fill="none" stroke="#fb923c" strokeWidth="1.5" />
                        <circle cx="38" cy="86" r="3" fill="none" stroke="#fb923c" strokeWidth="1.5" />
                        <circle cx="63" cy="108" r="3" fill="none" stroke="#2dd4bf" strokeWidth="1.5" />
                        <circle cx="37" cy="108" r="3" fill="none" stroke="#2dd4bf" strokeWidth="1.5" />
                      </svg>
                    </div>

                    <div>
                      <h4 className="text-[12px] font-bold text-[#33363d]">
                        Skeleton levels of detail
                      </h4>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#6b707a]">
                        Choose different versions of the auto-rigger skeleton below. Standard (65)
                        adds full 5-finger hand chains; No Fingers (22) keeps a fast lightweight
                        core rig.
                      </p>
                      {tiptoePitchDeg >= 8 && onToggleFlattenTiptoe && (
                        <label
                          className={`mt-2.5 flex cursor-pointer items-start gap-2 rounded border p-2 text-[11px] transition-colors ${
                            flattenTiptoeFeet
                              ? "border-[#e6781e] bg-[#fff7ed] text-[#7c2d12]"
                              : "border-[#d1d4db] bg-[#f8f9fb] text-[#4b4f58]"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={flattenTiptoeFeet}
                            onChange={(e) => onToggleFlattenTiptoe(e.target.checked)}
                            className="mt-0.5 accent-[#e6781e]"
                          />
                          <span className="min-w-0 flex-1">
                            <span className="flex items-center justify-between gap-1.5 font-bold">
                              <span>Flatten Tiptoe Feet (Rigify Roll)</span>
                              <span
                                className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider ${
                                  flattenTiptoeFeet
                                    ? "bg-[#e6781e] text-white"
                                    : "bg-[#d1d4db] text-[#45474d]"
                                }`}
                              >
                                {flattenTiptoeFeet ? "ON" : "OFF"}
                              </span>
                            </span>
                            <span
                              className={`mt-0.5 block text-[10px] leading-tight ${
                                flattenTiptoeFeet ? "text-[#9a3412]" : "text-[#6b707a]"
                              }`}
                            >
                              {flattenTiptoeFeet
                                ? `Detected ${tiptoePitchDeg.toFixed(1)}° tiptoe — rolls heels flat & bakes into rest pose`
                                : `Detected ${tiptoePitchDeg.toFixed(1)}° tiptoe — disabled (keeps original sculpted tiptoe feet)`}
                            </span>
                          </span>
                        </label>
                      )}
                      <button
                        type="button"
                        onClick={onResetMarkers}
                        className="mt-3 w-full rounded border border-[#d1d4db] bg-[#f5f6f8] py-1.5 text-[11px] font-semibold text-[#444] hover:bg-[#e8eaee]"
                      >
                        Reset Markers
                      </button>
                    </div>
                  </div>
                )}

                {step === "review" && previewRig && (
                  <div className="space-y-4">
                    <div>
                      <h3 className="text-[13px] font-bold text-[#33363d]">Review Auto-Rig</h3>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#6b707a]">
                        Your {previewRig.bones.length}-bone Mixamo skeleton is rigged and playing a
                        test idle cycle. If anything looks off, press Back to refine marker
                        positions.
                      </p>
                    </div>

                    <div className="space-y-1.5 rounded border border-emerald-200 bg-emerald-50 p-3 text-[11px] text-emerald-900">
                      <div className="font-bold">Rig Ready</div>
                      <div>
                        Template:{" "}
                        <span className="font-semibold">
                          {skeletonLod === "standard_65"
                            ? "Standard Skeleton (65)"
                            : "No Fingers (22)"}
                        </span>
                      </div>
                      <div>Deforming joints: {previewRig.bones.length}</div>
                      {bakeSummary ? (
                        <div className="border-t border-emerald-200 pt-1.5 text-[10px] font-medium text-emerald-800">
                          {bakeSummary}
                        </div>
                      ) : tiptoePitchDeg >= 8 && !flattenTiptoeFeet ? (
                        <div className="border-t border-emerald-200 pt-1.5 text-[10px] font-medium text-[#6b707a]">
                          Tiptoe flattening OFF — keeping original {tiptoePitchDeg.toFixed(1)}° sculpted feet.
                        </div>
                      ) : null}
                    </div>
                  </div>
                )}

                <div className="text-[10px] text-[#9296a2]">
                  Active file: <span className="font-semibold text-[#555]">{modelTitle}</span>
                </div>
              </div>
            </div>

            {/* White Mixamo Modal Bottom Bar (BACK | Use Symmetry | Skeleton LOD | NEXT) */}
            <div className="flex h-14 shrink-0 items-center justify-between border-t border-[#e2e3e8] bg-white px-5">
              <button
                type="button"
                onClick={() => {
                  if (step === "orient") onStepChange("upload");
                  else if (step === "markers") onStepChange("orient");
                  else if (step === "review") onStepChange("markers");
                }}
                className="rounded border border-[#d1d4db] bg-white px-4 py-1.5 text-[11px] font-bold uppercase tracking-wide text-[#555] hover:bg-[#f4f5f7]"
              >
                BACK
              </button>

              {step === "markers" && (
                <div className="flex items-center gap-5 text-[11px] text-[#45474d]">
                  <label className="flex cursor-pointer items-center gap-1.5 font-semibold">
                    <input
                      type="checkbox"
                      checked={mirrorSymmetry}
                      onChange={(e) => onToggleSymmetry(e.target.checked)}
                      className="accent-[#3b82f6]"
                    />
                    Use Symmetry
                  </label>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold">Skeleton LOD</span>
                    <select
                      value={skeletonLod}
                      onChange={(e) => onChangeSkeletonLod(e.target.value as MixamoSkeletonLod)}
                      className="rounded border border-[#cfd2da] bg-white px-2.5 py-1 text-[11px] font-medium text-[#333]"
                    >
                      <option value="standard_65">Standard Skeleton (65)</option>
                      <option value="no_fingers_22">No Fingers (22)</option>
                    </select>
                  </div>
                </div>
              )}

              <button
                type="button"
                onClick={() => {
                  if (step === "orient") onStepChange("markers");
                  else if (step === "markers") onRunAutoRig();
                  else if (step === "review") onAcceptRig();
                }}
                className="rounded bg-[#e6781e] px-5 py-1.5 text-[11px] font-bold uppercase tracking-wide text-white shadow-sm hover:bg-[#d26a16]"
              >
                NEXT
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function evClientYFallback(e: React.PointerEvent<HTMLDivElement>): number {
  return e.clientY;
}
