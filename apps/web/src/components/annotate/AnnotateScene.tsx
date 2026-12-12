"use client";

import {
  GizmoHelper,
  GizmoViewport,
  Grid,
  Line,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
} from "@react-three/drei";
import { type ThreeEvent, useThree } from "@react-three/fiber";
import { type ComponentRef, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { type CameraPresetRequest } from "@/components/viewport/SceneContent";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
} from "@/lib/annotations";
import {
  type CameraFraming,
  computeAutoFrameCamera,
  computeAxisPresetCamera,
  createCircularPointTexture,
  type ProjectionMode,
} from "@/lib/viewport";

interface AnnotateSceneProps {
  rootObject: THREE.Object3D;
  meshBounds: { min: [number, number, number]; max: [number, number, number] };
  doc: AnnotationDocument;
  mode: AnnotationMode;
  activeLandmarkId: string;
  activeBoneId: string;
  projectionMode: ProjectionMode;
  groundToFloor: boolean;
  xrayMode: boolean;
  wireframeOverlay: boolean;
  shiftHeld: boolean;
  frameTrigger: number;
  cameraPresetRequest: CameraPresetRequest | null;
  onUserOrbitStart: () => void;
  onSurfaceClick: (point: THREE.Vector3) => void;
}

export function AnnotateScene({
  rootObject,
  meshBounds,
  doc,
  mode,
  activeLandmarkId,
  activeBoneId,
  projectionMode,
  groundToFloor,
  xrayMode,
  wireframeOverlay,
  shiftHeld,
  frameTrigger,
  cameraPresetRequest,
  onUserOrbitStart,
  onSurfaceClick,
}: AnnotateSceneProps) {
  const { size } = useThree();
  const perspRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoRef = useRef<THREE.OrthographicCamera | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const prevProjectionRef = useRef<ProjectionMode>(projectionMode);
  const originalMaterialsRef = useRef<WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>>(
    new WeakMap(),
  );

  const groundOffsetY = groundToFloor ? -meshBounds.min[1] : 0;
  const prevGroundRef = useRef<{ root: THREE.Object3D; offsetY: number }>({
    root: rootObject,
    offsetY: groundOffsetY,
  });

  const modelHeight = Math.max(meshBounds.max[1] - meshBounds.min[1], 0.25);
  const markerRadius = Math.max(0.008, modelHeight * 0.013);

  const pointSpriteTexture = useMemo(() => createCircularPointTexture(), []);
  useEffect(() => {
    return () => {
      pointSpriteTexture?.dispose();
    };
  }, [pointSpriteTexture]);

  // Apply X-Ray translucency without mutating original mesh materials.
  useEffect(() => {
    const tempMaterials: THREE.Material[] = [];

    rootObject.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      if (!originalMaterialsRef.current.has(obj)) {
        originalMaterialsRef.current.set(obj, obj.material);
      }
      const original = originalMaterialsRef.current.get(obj);
      if (!original) return;

      if (!xrayMode) {
        obj.material = original;
        return;
      }

      const cloneXray = (m: THREE.Material): THREE.Material => {
        const cloned = m.clone();
        cloned.transparent = true;
        cloned.opacity = 0.42;
        cloned.depthWrite = false;
        tempMaterials.push(cloned);
        return cloned;
      };

      obj.material = Array.isArray(original)
        ? original.map((m) => cloneXray(m))
        : cloneXray(original);
    });

    return () => {
      for (const m of tempMaterials) {
        m.dispose();
      }
    };
  }, [rootObject, xrayMode]);

  const applyFraming = (framing: CameraFraming) => {
    const targetVec = new THREE.Vector3(...framing.target);
    const posVec = new THREE.Vector3(...framing.position);
    const dist = Math.max(posVec.distanceTo(targetVec), 0.1);

    if (perspRef.current) {
      perspRef.current.position.copy(posVec);
      perspRef.current.near = framing.near;
      perspRef.current.far = framing.far;
      perspRef.current.updateProjectionMatrix();
    }
    if (orthoRef.current) {
      orthoRef.current.position.copy(posVec);
      orthoRef.current.near = -Math.max(dist * 25, 50);
      orthoRef.current.far = Math.max(dist * 60, 200);
      orthoRef.current.zoom =
        Math.max(size.height, 200) / (2 * dist * Math.tan(THREE.MathUtils.degToRad(45 * 0.5)));
      orthoRef.current.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      const activeCam =
        projectionMode === "orthographic" ? orthoRef.current : perspRef.current;
      if (activeCam) {
        controlsRef.current.object = activeCam;
      }
      controlsRef.current.target.copy(targetVec);
      controlsRef.current.update();
    }
  };

  // Preserve visual framing seamlessly when toggling Perspective <-> Orthographic (`5`)
  useEffect(() => {
    if (prevProjectionRef.current === projectionMode) return;
    const prevMode = prevProjectionRef.current;
    prevProjectionRef.current = projectionMode;

    const target = controlsRef.current?.target.clone() ?? new THREE.Vector3(0, 0.8, 0);
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(45 * 0.5));
    const h = Math.max(size.height, 200);

    if (prevMode === "perspective" && projectionMode === "orthographic") {
      const persp = perspRef.current;
      const ortho = orthoRef.current;
      if (persp && ortho) {
        const dist = Math.max(persp.position.distanceTo(target), 0.05);
        ortho.position.copy(persp.position);
        ortho.up.copy(persp.up);
        ortho.zoom = h / (2 * dist * tanHalf);
        ortho.near = -Math.max(dist * 25, 50);
        ortho.far = Math.max(dist * 60, 200);
        ortho.updateProjectionMatrix();
        if (controlsRef.current) {
          controlsRef.current.object = ortho;
          controlsRef.current.target.copy(target);
          controlsRef.current.update();
        }
      }
    } else if (prevMode === "orthographic" && projectionMode === "perspective") {
      const persp = perspRef.current;
      const ortho = orthoRef.current;
      if (persp && ortho) {
        const dir = ortho.position.clone().sub(target);
        if (dir.lengthSq() < 1e-8) dir.set(0, 0, 1);
        dir.normalize();
        const dist = Math.max(h / (2 * Math.max(ortho.zoom, 1e-3) * tanHalf), 0.05);
        persp.position.copy(target).addScaledVector(dir, dist);
        persp.up.set(0, 1, 0);
        persp.near = Math.max(dist * 0.002, 0.01);
        persp.far = Math.max(dist * 60, 200);
        persp.updateProjectionMatrix();
        if (controlsRef.current) {
          controlsRef.current.object = persp;
          controlsRef.current.target.copy(target);
          controlsRef.current.update();
        }
      }
    }
  }, [projectionMode, size.height]);

  // Shift camera & orbit target smoothly when toggling Ground-to-Floor on active model
  useEffect(() => {
    const prev = prevGroundRef.current;
    if (prev.root !== rootObject) {
      prevGroundRef.current = { root: rootObject, offsetY: groundOffsetY };
      return;
    }
    const deltaY = groundOffsetY - prev.offsetY;
    prevGroundRef.current = { root: rootObject, offsetY: groundOffsetY };
    if (Math.abs(deltaY) < 1e-6) return;

    if (perspRef.current) {
      perspRef.current.position.y += deltaY;
      perspRef.current.updateProjectionMatrix();
    }
    if (orthoRef.current) {
      orthoRef.current.position.y += deltaY;
      orthoRef.current.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      controlsRef.current.target.y += deltaY;
      controlsRef.current.update();
    }
  }, [groundOffsetY, rootObject]);

  // Auto-frame when model loads or Frame (`F`) is triggered
  useEffect(() => {
    const gMin: [number, number, number] = [
      meshBounds.min[0],
      meshBounds.min[1] + groundOffsetY,
      meshBounds.min[2],
    ];
    const gMax: [number, number, number] = [
      meshBounds.max[0],
      meshBounds.max[1] + groundOffsetY,
      meshBounds.max[2],
    ];
    applyFraming(computeAutoFrameCamera(gMin, gMax));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frameTrigger, meshBounds]);

  // Snap to Blender axis views (1/3/7 + Ctrl)
  useEffect(() => {
    if (!cameraPresetRequest) return;
    const gMin: [number, number, number] = [
      meshBounds.min[0],
      meshBounds.min[1] + groundOffsetY,
      meshBounds.min[2],
    ];
    const gMax: [number, number, number] = [
      meshBounds.max[0],
      meshBounds.max[1] + groundOffsetY,
      meshBounds.max[2],
    ];
    applyFraming(computeAxisPresetCamera(cameraPresetRequest.preset, gMin, gMax));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraPresetRequest, meshBounds]);

  const overlayMeshes = useMemo(() => {
    if (!wireframeOverlay) return [];
    rootObject.updateMatrixWorld(true);
    const items: Array<{ key: string; geom: THREE.BufferGeometry; matrix: THREE.Matrix4 }> = [];
    let idx = 0;
    rootObject.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
        items.push({
          key: `wf-${idx}`,
          geom: obj.geometry,
          matrix: obj.matrixWorld.clone(),
        });
        idx += 1;
      }
    });
    return items;
  }, [rootObject, wireframeOverlay]);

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

  useEffect(() => {
    return () => {
      weightOverlayGeom?.dispose();
    };
  }, [weightOverlayGeom]);

  function handleMeshClick(event: ThreeEvent<MouseEvent>) {
    // Ignore orbit/pan release drags so camera movement never misplaces landmarks or paints weights.
    if (event.delta > 4) {
      return;
    }
    event.stopPropagation();
    const localPoint = event.point.clone();
    localPoint.y -= groundOffsetY;
    onSurfaceClick(localPoint);
  }

  const mouseButtons = useMemo(
    () =>
      shiftHeld
        ? {
            LEFT: THREE.MOUSE.PAN,
            MIDDLE: THREE.MOUSE.PAN,
            RIGHT: THREE.MOUSE.PAN,
          }
        : {
            LEFT: THREE.MOUSE.ROTATE,
            MIDDLE: THREE.MOUSE.ROTATE,
            RIGHT: THREE.MOUSE.PAN,
          },
    [shiftHeld],
  );

  return (
    <>
      <color attach="background" args={["#2f3136"]} />
      <PerspectiveCamera
        ref={perspRef}
        makeDefault={projectionMode === "perspective"}
        fov={45}
        near={0.01}
        far={200}
        position={[1.8, 1.3, 2.4]}
      />
      <OrthographicCamera
        ref={orthoRef}
        makeDefault={projectionMode === "orthographic"}
        near={-100}
        far={200}
        position={[1.8, 1.3, 2.4]}
      />

      {/* Blender Workbench 3-point neutral studio lighting */}
      <ambientLight intensity={0.5} />
      <hemisphereLight args={["#f3f4f6", "#3f3f46", 0.7]} />
      <directionalLight position={[4, 6, 5]} intensity={1.2} />
      <directionalLight position={[-4, 3, -4]} intensity={0.45} color="#cbd5e1" />

      <group position={[0, groundOffsetY, 0]}>
        <group onClick={handleMeshClick}>
          <primitive object={rootObject} />
        </group>

        {overlayMeshes.map((entry) => (
          <mesh
            key={entry.key}
            geometry={entry.geom}
            matrixAutoUpdate={false}
            matrix={entry.matrix}
            renderOrder={2}
          >
            <meshBasicMaterial
              color="#111318"
              wireframe
              transparent
              opacity={0.26}
              depthWrite={false}
              polygonOffset
              polygonOffsetFactor={-1}
              polygonOffsetUnits={-1}
            />
          </mesh>
        ))}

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
              <sphereGeometry
                args={[isActive ? markerRadius * 1.35 : markerRadius, 14, 14]}
              />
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
              map={pointSpriteTexture ?? undefined}
              size={6}
              sizeAttenuation={false}
              alphaTest={pointSpriteTexture ? 0.25 : 0}
              depthTest={false}
              transparent
              opacity={0.95}
            />
          </points>
        ) : null}
      </group>

      <Grid
        args={[14, 14]}
        cellSize={0.25}
        sectionSize={1}
        cellColor="#3e4149"
        sectionColor="#505561"
        fadeDistance={28}
        infiniteGrid
      />
      <OrbitControls
        ref={controlsRef}
        makeDefault
        screenSpacePanning
        enableDamping
        dampingFactor={0.08}
        rotateSpeed={0.85}
        panSpeed={0.9}
        zoomSpeed={1.15}
        mouseButtons={mouseButtons}
        onStart={onUserOrbitStart}
      />

      <GizmoHelper alignment="bottom-left" margin={[72, 48]}>
        <GizmoViewport
          axisColors={["#e05252", "#5cb85c", "#4a90e2"]}
          labelColor="#ffffff"
        />
      </GizmoHelper>
    </>
  );
}
