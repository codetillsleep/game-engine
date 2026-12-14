"use client";

import {
  GizmoHelper,
  GizmoViewport,
  Grid,
  OrbitControls,
  PerspectiveCamera,
  TransformControls,
} from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import { type ComponentRef, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import {
  type CachedRigMesh,
  computeConfidenceHeatmapColors,
  computeWeightHeatmapColors,
  type EditorRig,
  type EditorSkinWeights,
  evaluateFkPose,
  type FkPoseMap,
  type Vec3,
} from "@/lib/rigEditor";
import { BLENDER_ORBIT_CONFIG, cloneThreeObject } from "@/lib/viewport";

export type RigEditorMode = "edit" | "pose" | "weights";

interface RigSceneProps {
  sourceObject: THREE.Object3D;
  cachedMesh: CachedRigMesh;
  rig: EditorRig;
  weights: EditorSkinWeights;
  poseRotations: FkPoseMap;
  mode: RigEditorMode;
  selectedBoneName: string;
  selectedEndpoint: "head" | "tail";
  showSkeleton: boolean;
  showHeatmap: boolean;
  confidenceOverlay: boolean;
  confidenceThreshold: number;
  onSelectBone: (boneName: string) => void;
  onDragJointPreview: (pos: Vec3) => void;
  onDragJointCommit: (pos: Vec3) => void;
}

function createVisualCloneWithVertexColors(src: THREE.Object3D): THREE.Object3D {
  const clone = cloneThreeObject(src);
  clone.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const posAttr = child.geometry.getAttribute("position");
      if (posAttr && !child.geometry.getAttribute("color")) {
        const white = new Float32Array(posAttr.count * 3);
        white.fill(0.76);
        child.geometry.setAttribute("color", new THREE.BufferAttribute(white, 3));
      }
      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.52,
        metalness: 0.08,
        side: THREE.DoubleSide,
      });
      if (Array.isArray(child.material)) {
        for (const m of child.material) m.dispose();
      } else if (child.material) {
        child.material.dispose();
      }
      child.material = mat;
    }
  });
  return clone;
}

export function RigScene({
  sourceObject,
  cachedMesh,
  rig,
  weights,
  poseRotations,
  mode,
  selectedBoneName,
  selectedEndpoint,
  showSkeleton,
  showHeatmap,
  confidenceOverlay,
  confidenceThreshold,
  onSelectBone,
  onDragJointPreview,
  onDragJointCommit,
}: RigSceneProps) {
  const { camera } = useThree();
  const orbitRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const gizmoProxyRef = useRef<THREE.Group>(null);
  const [draggingGizmo, setDraggingGizmo] = useState(false);

  const displayObject = useMemo(
    () => createVisualCloneWithVertexColors(sourceObject),
    [sourceObject],
  );

  useEffect(() => {
    return () => {
      displayObject.traverse((child) => {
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
  }, [displayObject]);

  // Center camera cleanly on loaded character bbox
  useEffect(() => {
    const center = new THREE.Vector3(
      0.5 * (cachedMesh.bboxMin[0] + cachedMesh.bboxMax[0]),
      0.5 * (cachedMesh.bboxMin[1] + cachedMesh.bboxMax[1]),
      0.5 * (cachedMesh.bboxMin[2] + cachedMesh.bboxMax[2]),
    );
    const dist = Math.max(cachedMesh.bboxDiag * 1.45, 1.5);
    camera.position.set(center.x + dist * 0.35, center.y + dist * 0.2, center.z + dist);
    if (orbitRef.current) {
      orbitRef.current.target.copy(center);
      orbitRef.current.update();
    }
  }, [cachedMesh, camera]);

  const fkResult = useMemo(
    () => evaluateFkPose(cachedMesh, rig, weights, poseRotations),
    [cachedMesh, rig, weights, poseRotations],
  );

  const selectedBone = useMemo(
    () => rig.bones.find((b) => b.name === selectedBoneName) ?? rig.bones[0],
    [rig.bones, selectedBoneName],
  );

  const colorBuffer = useMemo(() => {
    if (confidenceOverlay) {
      return computeConfidenceHeatmapColors(rig, weights, confidenceThreshold);
    }
    if (showHeatmap && selectedBone) {
      return computeWeightHeatmapColors(weights, selectedBone.id);
    }
    const neutral = new Float32Array(cachedMesh.vertexCount * 3);
    neutral.fill(0.76);
    return neutral;
  }, [confidenceOverlay, showHeatmap, selectedBone, rig, weights, confidenceThreshold, cachedMesh.vertexCount]);

  // Write deformed world coordinates & heatmap colors into visual mesh geometry
  useEffect(() => {
    const meshes: THREE.Mesh[] = [];
    displayObject.updateMatrixWorld(true);
    displayObject.traverse((child) => {
      if (child instanceof THREE.Mesh && child.geometry) {
        meshes.push(child);
      }
    });

    const tmp = new THREE.Vector3();
    const invMat = new THREE.Matrix4();
    for (const slice of cachedMesh.slices) {
      const mesh = meshes[slice.meshIndex];
      if (!mesh) continue;
      invMat.copy(mesh.matrixWorld).invert();
      const posAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const colAttr = mesh.geometry.getAttribute("color") as THREE.BufferAttribute;
      if (!posAttr || !colAttr) continue;

      for (let i = 0; i < slice.vertexCount; i += 1) {
        const gi = slice.vertexOffset + i;
        tmp.set(
          fkResult.deformedPositions[gi * 3] ?? 0,
          fkResult.deformedPositions[gi * 3 + 1] ?? 0,
          fkResult.deformedPositions[gi * 3 + 2] ?? 0,
        );
        tmp.applyMatrix4(invMat);
        posAttr.setXYZ(i, tmp.x, tmp.y, tmp.z);
        colAttr.setXYZ(
          i,
          colorBuffer[gi * 3] ?? 0.76,
          colorBuffer[gi * 3 + 1] ?? 0.76,
          colorBuffer[gi * 3 + 2] ?? 0.76,
        );
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
    }
  }, [displayObject, cachedMesh.slices, fkResult.deformedPositions, colorBuffer]);

  // Keep gizmo proxy synced with selected endpoint when not dragging
  useEffect(() => {
    if (!gizmoProxyRef.current || !selectedBone || draggingGizmo) return;
    const pt = selectedEndpoint === "head" ? selectedBone.head : selectedBone.tail;
    gizmoProxyRef.current.position.set(pt[0], pt[1], pt[2]);
  }, [selectedBone, selectedEndpoint, draggingGizmo]);

  const isRestPose = Object.values(poseRotations).every(
    (r) => Math.abs(r[0]) + Math.abs(r[1]) + Math.abs(r[2]) < 1e-4,
  );
  const jointRadius = Math.max(cachedMesh.bboxDiag * 0.014, 0.016);

  return (
    <>
      <color attach="background" args={["#1f1f22"]} />
      <PerspectiveCamera makeDefault fov={42} near={0.02} far={200} />
      <ambientLight intensity={0.65} />
      <directionalLight position={[4, 7, 5]} intensity={1.1} />
      <directionalLight position={[-4, 3, -4]} intensity={0.45} />

      <OrbitControls
        ref={orbitRef}
        enabled={!draggingGizmo}
        enableDamping
        dampingFactor={BLENDER_ORBIT_CONFIG.dampingFactor}
        rotateSpeed={BLENDER_ORBIT_CONFIG.rotateSpeed}
        zoomSpeed={BLENDER_ORBIT_CONFIG.zoomSpeed}
        panSpeed={BLENDER_ORBIT_CONFIG.panSpeed}
        minDistance={0.35}
        maxDistance={40}
      />

      <Grid
        position={[0, cachedMesh.bboxMin[1] - 0.002, 0]}
        args={[14, 14]}
        cellSize={0.25}
        sectionSize={1}
        cellColor="#2c2c32"
        sectionColor="#3f3f48"
        fadeDistance={16}
      />

      <primitive object={displayObject} />

      {showSkeleton && (
        <group renderOrder={10}>
          {rig.bones.map((bone, idx) => {
            const h = fkResult.posedHeads[idx] ?? bone.head;
            const t = fkResult.posedTails[idx] ?? bone.tail;
            const isSelected = bone.name === selectedBoneName;
            const isLowConf = confidenceOverlay && bone.confidence < confidenceThreshold;

            const vH = new THREE.Vector3(h[0], h[1], h[2]);
            const vT = new THREE.Vector3(t[0], t[1], t[2]);
            const mid = new THREE.Vector3().addVectors(vH, vT).multiplyScalar(0.5);
            const dir = new THREE.Vector3().subVectors(vT, vH);
            const len = Math.max(dir.length(), 0.005);
            const q = new THREE.Quaternion().setFromUnitVectors(
              new THREE.Vector3(0, 1, 0),
              dir.clone().normalize(),
            );

            const boneColor = isSelected
              ? "#38bdf8"
              : isLowConf
                ? "#ef4444"
                : confidenceOverlay
                  ? "#22c55e"
                  : "#f59e0b";

            return (
              <group key={bone.name}>
                <mesh
                  position={h}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectBone(bone.name);
                  }}
                >
                  <sphereGeometry args={[isSelected ? jointRadius * 1.4 : jointRadius, 14, 14]} />
                  <meshBasicMaterial color={boneColor} depthTest={false} transparent opacity={0.95} />
                </mesh>

                {isLowConf && (
                  <mesh position={h}>
                    <sphereGeometry args={[jointRadius * 2.1, 14, 14]} />
                    <meshBasicMaterial
                      color="#ef4444"
                      depthTest={false}
                      transparent
                      opacity={0.28}
                    />
                  </mesh>
                )}

                <mesh
                  position={[mid.x, mid.y, mid.z]}
                  quaternion={q}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectBone(bone.name);
                  }}
                >
                  <coneGeometry args={[jointRadius * 0.72, len, 8]} />
                  <meshBasicMaterial
                    color={isSelected ? "#7dd3fc" : isLowConf ? "#f87171" : "#cbd5e1"}
                    depthTest={false}
                    transparent
                    opacity={isSelected ? 0.92 : 0.68}
                  />
                </mesh>
              </group>
            );
          })}
        </group>
      )}

      <group ref={gizmoProxyRef} />
      {mode === "edit" && isRestPose && selectedBone && gizmoProxyRef.current && (
        <TransformControls
          object={gizmoProxyRef.current}
          mode="translate"
          size={0.55}
          onMouseDown={() => setDraggingGizmo(true)}
          onObjectChange={() => {
            if (!gizmoProxyRef.current) return;
            const p = gizmoProxyRef.current.position;
            onDragJointPreview([p.x, p.y, p.z]);
          }}
          onMouseUp={() => {
            setDraggingGizmo(false);
            if (!gizmoProxyRef.current) return;
            const p = gizmoProxyRef.current.position;
            onDragJointCommit([p.x, p.y, p.z]);
          }}
        />
      )}

      <GizmoHelper alignment="bottom-right" margin={[70, 70]}>
        <GizmoViewport labelColor="white" axisHeadScale={0.85} />
      </GizmoHelper>
    </>
  );
}
