"use client";

import {
  GizmoHelper,
  GizmoViewport,
  Grid,
  Line,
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
  RIG_MARKER_SPECS,
  type RigMarkerId,
  type RigMarkerSet,
  type Vec3,
} from "@/lib/rigEditor";
import { BLENDER_ORBIT_CONFIG, cloneThreeObject } from "@/lib/viewport";

export type RigEditorMode = "markers" | "edit" | "pose" | "weights";

interface RigSceneProps {
  sourceObject: THREE.Object3D;
  cachedMesh: CachedRigMesh;
  rig: EditorRig;
  weights: EditorSkinWeights;
  poseRotations: FkPoseMap;
  mode: RigEditorMode;
  markers?: RigMarkerSet;
  selectedMarkerId?: RigMarkerId;
  selectedBoneName: string;
  selectedEndpoint: "head" | "tail";
  showSkeleton: boolean;
  showHeatmap: boolean;
  confidenceOverlay: boolean;
  confidenceThreshold: number;
  onSelectBone: (boneName: string) => void;
  onSelectMarker?: (id: RigMarkerId) => void;
  onMoveMarker?: (id: RigMarkerId, pos: Vec3) => void;
  onDragJointPreview: (pos: Vec3) => void;
  onDragJointCommit: (pos: Vec3) => void;
}

function createOctahedralBoneGeometry(): THREE.BufferGeometry {
  // Unit bone aligned along +Y from head (0,0,0) to tail (0,1,0) with diamond collar at y=0.18
  const collarY = 0.18;
  const r = 1.0;
  const vertices = new Float32Array([
    0, 0, 0,       // 0: head
    0, 1, 0,       // 1: tail
    r, collarY, 0, // 2: +X
    0, collarY, r, // 3: +Z
    -r, collarY, 0,// 4: -X
    0, collarY, -r,// 5: -Z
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

function createVisualCloneWithVertexColors(src: THREE.Object3D): THREE.Object3D {
  const clone = cloneThreeObject(src);
  const skinnedToReplace: THREE.SkinnedMesh[] = [];
  clone.traverse((child) => {
    if (child instanceof THREE.SkinnedMesh) {
      skinnedToReplace.push(child);
    }
  });
  for (const sk of skinnedToReplace) {
    const plainGeo = sk.geometry.clone();
    plainGeo.deleteAttribute("skinIndex");
    plainGeo.deleteAttribute("skinWeight");
    const plainMesh = new THREE.Mesh(plainGeo, sk.material);
    plainMesh.name = sk.name;
    plainMesh.position.copy(sk.position);
    plainMesh.quaternion.copy(sk.quaternion);
    plainMesh.scale.copy(sk.scale);
    if (sk.parent) {
      sk.parent.add(plainMesh);
      sk.parent.remove(sk);
    }
    sk.geometry.dispose();
  }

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
  markers,
  selectedMarkerId,
  selectedBoneName,
  selectedEndpoint,
  showSkeleton,
  showHeatmap,
  confidenceOverlay,
  confidenceThreshold,
  onSelectBone,
  onSelectMarker,
  onMoveMarker,
  onDragJointPreview,
  onDragJointCommit,
}: RigSceneProps) {
  const { camera, gl } = useThree();
  const orbitRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const [gizmoProxy, setGizmoProxy] = useState<THREE.Group | null>(null);
  const [draggingGizmo, setDraggingGizmo] = useState(false);
  const [draggingMarkerId, setDraggingMarkerId] = useState<RigMarkerId | null>(null);
  const dragPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0));
  const raycasterRef = useRef<THREE.Raycaster>(new THREE.Raycaster());

  const boneGeometry = useMemo(() => createOctahedralBoneGeometry(), []);
  const boneEdgesGeometry = useMemo(() => new THREE.EdgesGeometry(boneGeometry), [boneGeometry]);

  useEffect(() => {
    return () => {
      boneEdgesGeometry.dispose();
      boneGeometry.dispose();
    };
  }, [boneEdgesGeometry, boneGeometry]);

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

  // Center camera cleanly on loaded character bbox (straight Front View in markers mode)
  useEffect(() => {
    const center = new THREE.Vector3(
      0.5 * (cachedMesh.bboxMin[0] + cachedMesh.bboxMax[0]),
      0.5 * (cachedMesh.bboxMin[1] + cachedMesh.bboxMax[1]),
      0.5 * (cachedMesh.bboxMin[2] + cachedMesh.bboxMax[2]),
    );
    const dist = Math.max(cachedMesh.bboxDiag * 1.42, 1.5);
    if (mode === "markers") {
      camera.position.set(center.x, center.y + dist * 0.04, center.z + dist);
    } else {
      camera.position.set(center.x + dist * 0.35, center.y + dist * 0.2, center.z + dist);
    }
    if (orbitRef.current) {
      orbitRef.current.target.copy(center);
      orbitRef.current.update();
    }
  }, [cachedMesh, camera, mode]);

  // Direct screen-to-mesh interior midpoint dragging for Mixamo-style markers
  useEffect(() => {
    if (!draggingMarkerId || !onMoveMarker) return;
    const dom = gl.domElement;
    const ndc = new THREE.Vector2();
    const hitTmp = new THREE.Vector3();
    const maxChord = Math.max(cachedMesh.bboxDiag * 0.42, 0.35);

    const handleMove = (ev: PointerEvent) => {
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;

      const rc = raycasterRef.current;
      rc.setFromCamera(ndc, camera);
      const hits = rc.intersectObject(displayObject, true);
      const h0 = hits[0];
      const h1 = hits[1];
      if (h0 && h1 && h0.point.distanceTo(h1.point) <= maxChord) {
        hitTmp.copy(h0.point).add(h1.point).multiplyScalar(0.5);
        onMoveMarker(draggingMarkerId, [hitTmp.x, hitTmp.y, hitTmp.z]);
        return;
      }
      if (h0) {
        onMoveMarker(draggingMarkerId, [h0.point.x, h0.point.y, h0.point.z]);
        return;
      }
      if (rc.ray.intersectPlane(dragPlaneRef.current, hitTmp)) {
        onMoveMarker(draggingMarkerId, [hitTmp.x, hitTmp.y, hitTmp.z]);
      }
    };

    const handleUp = () => {
      setDraggingMarkerId(null);
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
    };
  }, [draggingMarkerId, onMoveMarker, gl, camera, displayObject, cachedMesh.bboxDiag]);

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
    if (!gizmoProxy || !selectedBone || draggingGizmo) return;
    const pt = selectedEndpoint === "head" ? selectedBone.head : selectedBone.tail;
    gizmoProxy.position.set(pt[0], pt[1], pt[2]);
  }, [gizmoProxy, selectedBone, selectedEndpoint, draggingGizmo]);

  const isRestPose = Object.values(poseRotations).every(
    (r) => Math.abs(r[0]) + Math.abs(r[1]) + Math.abs(r[2]) < 1e-4,
  );
  const jointRadius = Math.min(Math.max(cachedMesh.bboxDiag * 0.0075, 0.008), 0.015);

  return (
    <>
      <color attach="background" args={["#1f1f22"]} />
      <PerspectiveCamera makeDefault fov={42} near={0.02} far={200} />
      <hemisphereLight args={["#eef2ff", "#1e1e26", 0.5]} />
      <ambientLight intensity={0.45} />
      <directionalLight position={[4, 7, 5]} intensity={1.05} />
      <directionalLight position={[-4, 3, -4]} intensity={0.4} />

      <OrbitControls
        ref={orbitRef}
        enabled={!draggingGizmo && draggingMarkerId === null}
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

      {/* Mixamo-Style Interactive Marker Placement Overlay */}
      {mode === "markers" && markers && (
        <group renderOrder={20}>
          {/* Vertical center symmetry axis */}
          <Line
            points={[
              [markers.groin[0], cachedMesh.bboxMin[1], markers.groin[2]],
              [markers.groin[0], cachedMesh.bboxMax[1] + cachedMesh.bboxDiag * 0.04, markers.groin[2]],
            ]}
            color="#38bdf8"
            lineWidth={1}
            dashed
            dashSize={0.04}
            gapSize={0.03}
            transparent
            opacity={0.45}
            depthTest={false}
          />
          {/* Live stick preview linking markers */}
          {(
            [
              [markers.groin, markers.chin],
              [markers.chin, markers.shoulder_L],
              [markers.chin, markers.shoulder_R],
              [markers.shoulder_L, markers.elbow_L],
              [markers.elbow_L, markers.wrist_L],
              [markers.shoulder_R, markers.elbow_R],
              [markers.elbow_R, markers.wrist_R],
              [markers.groin, markers.knee_L],
              [markers.knee_L, markers.ankle_L],
              [markers.groin, markers.knee_R],
              [markers.knee_R, markers.ankle_R],
            ] as const
          ).map(([a, b], idx) => (
            <Line
              key={idx}
              points={[a, b]}
              color="#94a3b8"
              lineWidth={1.5}
              transparent
              opacity={0.55}
              depthTest={false}
            />
          ))}

          {RIG_MARKER_SPECS.map((spec) => {
            const pos = markers[spec.id];
            const isSel = selectedMarkerId === spec.id || draggingMarkerId === spec.id;
            const ringR = Math.min(Math.max(cachedMesh.bboxDiag * 0.017, 0.018), 0.042);
            return (
              <group
                key={spec.id}
                position={pos}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  onSelectMarker?.(spec.id);
                  const camDir = new THREE.Vector3();
                  camera.getWorldDirection(camDir);
                  dragPlaneRef.current.setFromNormalAndCoplanarPoint(
                    camDir,
                    new THREE.Vector3(pos[0], pos[1], pos[2]),
                  );
                  setDraggingMarkerId(spec.id);
                }}
              >
                <mesh>
                  <sphereGeometry args={[isSel ? ringR * 0.55 : ringR * 0.42, 16, 16]} />
                  <meshBasicMaterial color={spec.color} depthTest={false} />
                </mesh>
                <mesh>
                  <torusGeometry args={[ringR, ringR * (isSel ? 0.24 : 0.16), 12, 28]} />
                  <meshBasicMaterial
                    color={isSel ? "#ffffff" : spec.color}
                    depthTest={false}
                    transparent
                    opacity={isSel ? 1.0 : 0.9}
                  />
                </mesh>
              </group>
            );
          })}
        </group>
      )}

      {showSkeleton && mode !== "markers" && (
        <group renderOrder={10}>
          {rig.bones.map((bone, idx) => {
            const h = fkResult.posedHeads[idx] ?? bone.head;
            const t = fkResult.posedTails[idx] ?? bone.tail;
            const isSelected = bone.name === selectedBoneName;
            const isLowConf = confidenceOverlay && bone.confidence < confidenceThreshold;

            const vH = new THREE.Vector3(h[0], h[1], h[2]);
            const vT = new THREE.Vector3(t[0], t[1], t[2]);
            const dir = new THREE.Vector3().subVectors(vT, vH);
            const len = Math.max(dir.length(), 0.005);
            const thickness = Math.min(Math.max(len * 0.11, 0.008), 0.024);
            const q = new THREE.Quaternion().setFromUnitVectors(
              new THREE.Vector3(0, 1, 0),
              dir.clone().normalize(),
            );

            const boneColor = isSelected
              ? "#38bdf8"
              : isLowConf
                ? "#f43f5e"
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
                  <sphereGeometry args={[isSelected ? jointRadius * 1.45 : jointRadius, 12, 12]} />
                  <meshBasicMaterial color={boneColor} depthTest={false} transparent opacity={0.95} />
                </mesh>

                {isLowConf && (
                  <mesh position={h}>
                    <sphereGeometry args={[jointRadius * 2.2, 12, 12]} />
                    <meshBasicMaterial
                      color="#ef4444"
                      depthTest={false}
                      transparent
                      opacity={0.28}
                    />
                  </mesh>
                )}

                <group
                  position={h}
                  quaternion={q}
                  scale={[thickness, len, thickness]}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectBone(bone.name);
                  }}
                >
                  <mesh geometry={boneGeometry}>
                    <meshBasicMaterial
                      color={isSelected ? "#38bdf8" : isLowConf ? "#f87171" : "#94a3b8"}
                      depthTest={false}
                      transparent
                      opacity={isSelected ? 0.58 : 0.36}
                    />
                  </mesh>
                  <lineSegments geometry={boneEdgesGeometry}>
                    <lineBasicMaterial
                      color={isSelected ? "#e0f2fe" : isLowConf ? "#fda4af" : "#cbd5e1"}
                      depthTest={false}
                      transparent
                      opacity={isSelected ? 0.95 : 0.72}
                    />
                  </lineSegments>
                </group>
              </group>
            );
          })}
        </group>
      )}

      <group ref={setGizmoProxy} />
      {mode === "edit" && isRestPose && selectedBone && gizmoProxy && (
        <TransformControls
          object={gizmoProxy}
          mode="translate"
          space="world"
          size={0.45}
          onMouseDown={() => setDraggingGizmo(true)}
          onObjectChange={() => {
            const p = gizmoProxy.position;
            onDragJointPreview([p.x, p.y, p.z]);
          }}
          onMouseUp={() => {
            setDraggingGizmo(false);
            const p = gizmoProxy.position;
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
