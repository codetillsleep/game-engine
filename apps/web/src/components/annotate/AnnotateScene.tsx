"use client";

import { Grid, Line, OrbitControls } from "@react-three/drei";
import { type ThreeEvent } from "@react-three/fiber";
import { useMemo } from "react";
import * as THREE from "three";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
} from "@/lib/annotations";

interface AnnotateSceneProps {
  rootObject: THREE.Object3D;
  doc: AnnotationDocument;
  mode: AnnotationMode;
  activeLandmarkId: string;
  activeBoneId: string;
  onSurfaceClick: (point: THREE.Vector3) => void;
}

export function AnnotateScene({
  rootObject,
  doc,
  mode,
  activeLandmarkId,
  activeBoneId,
  onSurfaceClick,
}: AnnotateSceneProps) {
  const boneSegments = useMemo(() => {
    const segments: Array<{ key: string; points: [[number, number, number], [number, number, number]] }> = [];
    for (const link of CANONICAL_JOINT_PARENTS) {
      if (!link.parent) continue;
      const childPos = doc.joints[link.id]?.head ?? doc.landmarks[link.id]?.xyz;
      const parentPos = doc.joints[link.parent]?.head ?? doc.landmarks[link.parent]?.xyz;
      if (childPos && parentPos) {
        segments.push({
          key: `${link.parent}->${link.id}`,
          points: [parentPos, childPos],
        });
      }
    }
    return segments;
  }, [doc.joints, doc.landmarks]);

  const weightOverlayGeom = useMemo(() => {
    if (mode !== "weights") return null;
    rootObject.updateMatrixWorld(true);
    const coords: number[] = [];
    const colors: number[] = [];
    const tmp = new THREE.Vector3();
    let offset = 0;

    rootObject.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh) || !(obj.geometry instanceof THREE.BufferGeometry)) return;
      const pos = obj.geometry.getAttribute("position");
      if (!pos) return;
      for (let i = 0; i < pos.count; i += 1) {
        const entries = doc.weights[offset + i];
        const match = entries?.find((e) => e.boneId === activeBoneId);
        if (match && match.weight > 0) {
          tmp.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(obj.matrixWorld);
          coords.push(tmp.x, tmp.y, tmp.z);
          // Warm heat ramp from amber to bright red with higher bone influence
          colors.push(1.0, Math.max(0.1, 1 - match.weight), 0.15);
        }
      }
      offset += pos.count;
    });

    if (coords.length === 0) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(coords), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    return g;
  }, [activeBoneId, doc.weights, mode, rootObject]);

  function handleMeshClick(event: ThreeEvent<MouseEvent>) {
    event.stopPropagation();
    onSurfaceClick(event.point.clone());
  }

  return (
    <>
      <color attach="background" args={["#0b0d12"]} />
      <ambientLight intensity={0.5} />
      <hemisphereLight args={["#dbeafe", "#1e293b", 0.65]} />
      <directionalLight position={[4, 6, 5]} intensity={1.3} />

      <group onClick={handleMeshClick}>
        <primitive object={rootObject} />
      </group>

      {CANONICAL_HUMANOID_LANDMARKS.map((spec) => {
        const lm = doc.landmarks[spec.id];
        if (!lm) return null;
        const isActive = spec.id === activeLandmarkId;
        const color = isActive
          ? "#38bdf8"
          : spec.side === "left"
            ? "#34d399"
            : spec.side === "right"
              ? "#fb7185"
              : "#facc15";
        return (
          <mesh key={spec.id} position={lm.xyz} renderOrder={12}>
            <sphereGeometry args={[isActive ? 0.026 : 0.018, 14, 14]} />
            <meshBasicMaterial color={color} depthTest={false} />
          </mesh>
        );
      })}

      {(mode === "joints" || mode === "weights" || mode === "qa") &&
        boneSegments.map((seg) => (
          <Line
            key={seg.key}
            points={seg.points}
            color="#38bdf8"
            lineWidth={2}
            depthTest={false}
          />
        ))}

      {weightOverlayGeom ? (
        <points geometry={weightOverlayGeom} renderOrder={15}>
          <pointsMaterial
            vertexColors
            size={0.04}
            sizeAttenuation
            depthTest={false}
            transparent
            opacity={0.95}
          />
        </points>
      ) : null}

      <Grid
        args={[10, 10]}
        cellSize={0.25}
        sectionSize={1}
        cellColor="#1f2937"
        sectionColor="#374151"
        infiniteGrid
      />
      <OrbitControls makeDefault target={[0, 0.9, 0]} enableDamping dampingFactor={0.08} />
    </>
  );
}
