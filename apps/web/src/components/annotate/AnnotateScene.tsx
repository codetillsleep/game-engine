"use client";

import {
  ContactShadows,
  GizmoHelper,
  GizmoViewport,
  Grid,
  Html,
  Line,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
} from "@react-three/drei";
import { type ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { type ComponentRef, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { type CameraPresetRequest } from "@/components/viewport/SceneContent";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
} from "@/lib/annotations";
import {
  BLENDER_ORBIT_CONFIG,
  type CameraFraming,
  computeAutoFrameCamera,
  computeAxisPresetCamera,
  computeFocusOnPointFraming,
  createCircularPointTexture,
  type ProjectionMode,
} from "@/lib/viewport";

interface CameraGlideAnim {
  elapsed: number;
  duration: number;
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  startZoom: number;
  endZoom: number;
  near: number;
  far: number;
}

interface AnnotateSceneProps {
  rootObject: THREE.Object3D;
  meshBounds: { min: [number, number, number]; max: [number, number, number] };
  doc: AnnotationDocument;
  mode: AnnotationMode;
  activeLandmarkId: string;
  activeBoneId: string;
  visibleLandmarkIds: Set<string>;
  projectionMode: ProjectionMode;
  groundToFloor: boolean;
  xrayMode: boolean;
  wireframeOverlay: boolean;
  shiftHeld: boolean;
  ctrlHeld: boolean;
  altHeld: boolean;
  frameTrigger: number;
  cameraPresetRequest: CameraPresetRequest | null;
  onUserOrbitStart: () => void;
  onFocusPoint?: (point: [number, number, number]) => void;
  onSurfaceClick: (point: THREE.Vector3) => void;
  onLandmarkDragStart?: (landmarkId: string) => void;
  onLandmarkDragMove?: (landmarkId: string, point: THREE.Vector3) => void;
  onLandmarkDragEnd?: () => void;
}

export function AnnotateScene({
  rootObject,
  meshBounds,
  doc,
  mode,
  activeLandmarkId,
  activeBoneId,
  visibleLandmarkIds,
  projectionMode,
  groundToFloor,
  xrayMode,
  wireframeOverlay,
  shiftHeld,
  ctrlHeld,
  altHeld,
  frameTrigger,
  cameraPresetRequest,
  onUserOrbitStart,
  onFocusPoint,
  onSurfaceClick,
  onLandmarkDragStart,
  onLandmarkDragMove,
  onLandmarkDragEnd,
}: AnnotateSceneProps) {
  const { size } = useThree();
  const perspRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoRef = useRef<THREE.OrthographicCamera | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const animRef = useRef<CameraGlideAnim | null>(null);
  const hasMountedFrameRef = useRef(false);
  const [hoveredLandmarkId, setHoveredLandmarkId] = useState<string | null>(null);
  const [draggingLandmarkId, setDraggingLandmarkId] = useState<string | null>(null);
  const cursorTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [focusCursorPos, setFocusCursorPos] = useState<[number, number, number] | null>(null);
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
  const modelRadius = Math.max(
    Math.hypot(
      meshBounds.max[0] - meshBounds.min[0],
      meshBounds.max[1] - meshBounds.min[1],
      meshBounds.max[2] - meshBounds.min[2],
    ) * 0.5,
    0.25,
  );
  const markerRadius = Math.max(0.008, modelHeight * 0.013);

  const pointSpriteTexture = useMemo(() => createCircularPointTexture(), []);
  useEffect(() => {
    return () => {
      pointSpriteTexture?.dispose();
      if (cursorTimerRef.current) {
        clearTimeout(cursorTimerRef.current);
      }
    };
  }, [pointSpriteTexture]);

  const showFocusCursor = useCallback((pt: [number, number, number]) => {
    setFocusCursorPos(pt);
    if (cursorTimerRef.current) {
      clearTimeout(cursorTimerRef.current);
    }
    cursorTimerRef.current = setTimeout(() => {
      setFocusCursorPos(null);
      cursorTimerRef.current = null;
    }, 1100);
  }, []);

  const floorAxesGeom = useMemo(() => {
    const span = Math.max(8, modelRadius * 8);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [-span, 0.001, 0, span, 0.001, 0, 0, 0.001, -span, 0, 0.001, span],
        3,
      ),
    );
    geom.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(
        [
          0.72, 0.29, 0.29, 0.72, 0.29, 0.29,
          0.29, 0.55, 0.72, 0.29, 0.55, 0.72,
        ],
        3,
      ),
    );
    return geom;
  }, [modelRadius]);

  useEffect(() => {
    return () => {
      floorAxesGeom.dispose();
    };
  }, [floorAxesGeom]);

  useFrame((_state, delta) => {
    if (!animRef.current) return;
    const anim = animRef.current;
    anim.elapsed = Math.min(anim.duration, anim.elapsed + delta);
    const t = Math.min(1, anim.elapsed / anim.duration);
    const eased = 1 - Math.pow(1 - t, 3);

    const pos = new THREE.Vector3().lerpVectors(anim.startPos, anim.endPos, eased);
    const tgt = new THREE.Vector3().lerpVectors(anim.startTarget, anim.endTarget, eased);
    const zoom = THREE.MathUtils.lerp(anim.startZoom, anim.endZoom, eased);

    if (perspRef.current) {
      perspRef.current.position.copy(pos);
      perspRef.current.near = anim.near;
      perspRef.current.far = anim.far;
      perspRef.current.updateProjectionMatrix();
    }
    if (orthoRef.current) {
      orthoRef.current.position.copy(pos);
      orthoRef.current.zoom = zoom;
      orthoRef.current.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      controlsRef.current.target.copy(tgt);
      controlsRef.current.update();
    }
    if (t >= 1) {
      animRef.current = null;
    }
  });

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

  // End Mixamo pin drag cleanly on global pointerup
  useEffect(() => {
    if (!draggingLandmarkId) return;
    function onPointerUp() {
      setDraggingLandmarkId(null);
      onLandmarkDragEnd?.();
    }
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("blur", onPointerUp);
    return () => {
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("blur", onPointerUp);
    };
  }, [draggingLandmarkId, onLandmarkDragEnd]);

  const glideToFraming = (framing: CameraFraming, duration = 0.25) => {
    const activeCam =
      projectionMode === "orthographic" ? orthoRef.current : perspRef.current;
    const currTarget = controlsRef.current?.target.clone() ?? new THREE.Vector3(...framing.target);
    const currPos = activeCam?.position.clone() ?? new THREE.Vector3(...framing.position);
    const endTarget = new THREE.Vector3(...framing.target);
    const endPos = new THREE.Vector3(...framing.position);
    const nextDist = Math.max(endPos.distanceTo(endTarget), 0.04);
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(45 * 0.5));
    const h = Math.max(size.height, 200);

    animRef.current = {
      elapsed: 0,
      duration,
      startPos: currPos,
      endPos,
      startTarget: currTarget,
      endTarget,
      startZoom: orthoRef.current?.zoom ?? 1,
      endZoom: h / (2 * nextDist * tanHalf),
      near: framing.near,
      far: framing.far,
    };
  };

  // Auto-frame when model loads or Frame (`F`) is triggered (instant on mount, smooth glide after)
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
    const framing = computeAutoFrameCamera(gMin, gMax);
    if (!hasMountedFrameRef.current) {
      hasMountedFrameRef.current = true;
      applyFraming(framing);
    } else {
      glideToFraming(framing, 0.25);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frameTrigger]);

  // Smoothly glide to Blender axis views (1/3/7 & Backtick View Pie)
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
    glideToFraming(computeAxisPresetCamera(cameraPresetRequest.preset, gMin, gMax), 0.25);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraPresetRequest]);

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

  const handleMeshPointerDown = useCallback(
    (event: ThreeEvent<PointerEvent>) => {
      if (event.altKey && (event.button === 2 || event.button === 1)) {
        event.stopPropagation();
        event.nativeEvent.preventDefault();
        const activeCam =
          projectionMode === "orthographic" ? orthoRef.current : perspRef.current;
        const currTarget = controlsRef.current?.target ?? new THREE.Vector3(0, 0.8, 0);
        const currPos = activeCam?.position ?? new THREE.Vector3(1.8, 1.3, 2.4);
        const framing = computeFocusOnPointFraming(
          [event.point.x, event.point.y, event.point.z],
          [currPos.x, currPos.y, currPos.z],
          [currTarget.x, currTarget.y, currTarget.z],
          modelRadius,
        );
        const tanHalf = Math.tan(THREE.MathUtils.degToRad(45 * 0.5));
        const h = Math.max(size.height, 200);
        const nextDist = Math.max(
          new THREE.Vector3(...framing.position).distanceTo(new THREE.Vector3(...framing.target)),
          0.04,
        );
        animRef.current = {
          elapsed: 0,
          duration: 0.22,
          startPos: currPos.clone(),
          endPos: new THREE.Vector3(...framing.position),
          startTarget: currTarget.clone(),
          endTarget: new THREE.Vector3(...framing.target),
          startZoom: orthoRef.current?.zoom ?? 1,
          endZoom: h / (2 * nextDist * tanHalf),
          near: framing.near,
          far: framing.far,
        };
        showFocusCursor([event.point.x, event.point.y, event.point.z]);
        onFocusPoint?.([event.point.x, event.point.y, event.point.z]);
      }
    },
    [modelRadius, onFocusPoint, projectionMode, showFocusCursor, size.height],
  );

  function handleMeshPointerMove(event: ThreeEvent<PointerEvent>) {
    if (!draggingLandmarkId || !onLandmarkDragMove) return;
    event.stopPropagation();
    const localPoint = event.point.clone();
    localPoint.y -= groundOffsetY;
    onLandmarkDragMove(draggingLandmarkId, localPoint);
  }

  function handleMeshClick(event: ThreeEvent<MouseEvent>) {
    // Ignore orbit/pan release drags, Alt+click focus, or active pin drag end
    if (event.delta > 4 || event.altKey || draggingLandmarkId) {
      return;
    }
    event.stopPropagation();
    const localPoint = event.point.clone();
    localPoint.y -= groundOffsetY;
    onSurfaceClick(localPoint);
  }

  const mouseButtons = useMemo(() => {
    if (altHeld) {
      return {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: -1 as unknown as THREE.MOUSE,
        RIGHT: -1 as unknown as THREE.MOUSE,
      };
    }
    if (shiftHeld) {
      return {
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.PAN,
        RIGHT: THREE.MOUSE.PAN,
      };
    }
    if (ctrlHeld) {
      return {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.PAN,
      };
    }
    return {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.ROTATE,
      RIGHT: THREE.MOUSE.PAN,
    };
  }, [altHeld, ctrlHeld, shiftHeld]);

  return (
    <>
      <color attach="background" args={["#333333"]} />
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
      <ambientLight intensity={0.45} />
      <hemisphereLight args={["#f5f5f5", "#3a3a3a", 0.72]} />
      <directionalLight position={[5, 7, 6]} intensity={1.25} />
      <directionalLight position={[-5, 4, -5]} intensity={0.5} color="#cbd5e1" />
      <directionalLight position={[0, -4, 2]} intensity={0.22} color="#9ca3af" />

      <group position={[0, groundOffsetY, 0]}>
        <group
          onClick={handleMeshClick}
          onPointerDown={handleMeshPointerDown}
          onPointerMove={handleMeshPointerMove}
        >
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
          if (!visibleLandmarkIds.has(spec.id) && spec.id !== activeLandmarkId) {
            return null;
          }
          const lm = doc.landmarks[spec.id];
          if (!lm) return null;
          const isActive = spec.id === activeLandmarkId;
          const isHovered = hoveredLandmarkId === spec.id || draggingLandmarkId === spec.id;
          const color = isActive
            ? "#38bdf8"
            : spec.side === "left"
              ? "#34d399"
              : spec.side === "right"
                ? "#fb7185"
                : "#facc15";
          const radius = isActive || isHovered ? markerRadius * 1.4 : markerRadius;
          return (
            <group
              key={spec.id}
              position={lm.xyz}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHoveredLandmarkId(spec.id);
              }}
              onPointerOut={(e) => {
                e.stopPropagation();
                setHoveredLandmarkId((curr) => (curr === spec.id ? null : curr));
              }}
              onPointerDown={(e) => {
                if (e.button === 0 && !e.altKey && !e.shiftKey) {
                  e.stopPropagation();
                  setDraggingLandmarkId(spec.id);
                  onLandmarkDragStart?.(spec.id);
                }
              }}
            >
              <mesh renderOrder={12}>
                <sphereGeometry args={[radius, 16, 16]} />
                <meshBasicMaterial color={color} depthTest={false} />
              </mesh>
              <mesh renderOrder={11}>
                <torusGeometry args={[radius * 1.45, radius * 0.22, 8, 24]} />
                <meshBasicMaterial
                  color={isActive || isHovered ? "#ffffff" : color}
                  transparent
                  opacity={isActive || isHovered ? 0.95 : 0.65}
                  depthTest={false}
                />
              </mesh>
              {isHovered ? (
                <Html
                  position={[0, radius * 2.2, 0]}
                  center
                  style={{ pointerEvents: "none" }}
                >
                  <div className="whitespace-nowrap rounded border border-[#454545] bg-[#1d1d1d]/95 px-2 py-0.5 font-mono text-[10px] font-semibold text-white shadow-lg">
                    {spec.label}
                  </div>
                </Html>
              ) : null}
            </group>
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

      {focusCursorPos ? (
        <points renderOrder={20}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[new Float32Array(focusCursorPos), 3]}
            />
          </bufferGeometry>
          <pointsMaterial
            color="#ff9933"
            map={pointSpriteTexture ?? undefined}
            size={12}
            sizeAttenuation={false}
            alphaTest={pointSpriteTexture ? 0.25 : 0}
            depthTest={false}
            transparent
            opacity={0.95}
          />
        </points>
      ) : null}

      <ContactShadows
        key={`${rootObject.uuid}-${groundToFloor ? "g" : "r"}`}
        position={[0, 0.002, 0]}
        opacity={0.42}
        scale={Math.max(modelRadius * 5, 4)}
        blur={2.2}
        far={Math.max(modelRadius * 3, 3)}
        resolution={256}
        frames={1}
      />
      <Grid
        args={[14, 14]}
        cellSize={0.25}
        sectionSize={1}
        cellColor="#3f3f3f"
        sectionColor="#4f4f4f"
        fadeDistance={28}
        infiniteGrid
      />
      <lineSegments geometry={floorAxesGeom}>
        <lineBasicMaterial vertexColors transparent opacity={0.85} />
      </lineSegments>
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enabled={!draggingLandmarkId}
        screenSpacePanning
        enableDamping
        dampingFactor={BLENDER_ORBIT_CONFIG.dampingFactor}
        rotateSpeed={BLENDER_ORBIT_CONFIG.rotateSpeed}
        panSpeed={BLENDER_ORBIT_CONFIG.panSpeed}
        zoomSpeed={BLENDER_ORBIT_CONFIG.zoomSpeed}
        minDistance={Math.max(modelRadius * 0.04, 0.02)}
        maxDistance={Math.max(modelRadius * 30, 50)}
        mouseButtons={mouseButtons}
        onStart={() => {
          animRef.current = null;
          onUserOrbitStart();
        }}
      />

      <GizmoHelper alignment="bottom-left" margin={[58, 58]}>
        <GizmoViewport
          axisColors={["#e05252", "#5cb85c", "#4a90e2"]}
          labelColor="#ffffff"
        />
      </GizmoHelper>
    </>
  );
}
