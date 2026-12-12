"use client";

import {
  GizmoHelper,
  GizmoViewport,
  Grid,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
} from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { type ComponentRef, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import {
  type CameraFraming,
  type CameraPreset,
  computeAutoFrameCamera,
  computeAxisPresetCamera,
  createCircularPointTexture,
  createStudioMatcapDataTexture,
  createUvCheckerDataTexture,
  ISSUE_COLORS,
  type MeshStats,
  type ProjectionMode,
  type ShadingMode,
} from "@/lib/viewport";

export interface FocusTarget {
  center: [number, number, number];
  radius: number;
  nonce: number;
}

export interface CameraPresetRequest {
  preset: CameraPreset;
  nonce: number;
}

interface SceneContentProps {
  rootObject: THREE.Object3D;
  stats: MeshStats;
  shadingMode: ShadingMode;
  projectionMode: ProjectionMode;
  groundToFloor: boolean;
  showGrid: boolean;
  showAxes: boolean;
  showBbox: boolean;
  turntable: boolean;
  wireframeOverlay: boolean;
  xrayMode: boolean;
  shiftHeld: boolean;
  frameTrigger: number;
  cameraPresetRequest: CameraPresetRequest | null;
  highlightedIssueCodes: Set<string>;
  focusTarget: FocusTarget | null;
  onFpsSample: (fps: number) => void;
  onUserOrbitStart: () => void;
}

function cloneMaterialWithXray(mat: THREE.Material, xray: boolean): THREE.Material {
  if (!xray) {
    return mat;
  }
  const cloned = mat.clone();
  cloned.transparent = true;
  cloned.opacity = 0.42;
  cloned.depthWrite = false;
  return cloned;
}

export function SceneContent({
  rootObject,
  stats,
  shadingMode,
  projectionMode,
  groundToFloor,
  showGrid,
  showAxes,
  showBbox,
  turntable,
  wireframeOverlay,
  xrayMode,
  shiftHeld,
  frameTrigger,
  cameraPresetRequest,
  highlightedIssueCodes,
  focusTarget,
  onFpsSample,
  onUserOrbitStart,
}: SceneContentProps) {
  const { size } = useThree();
  const perspRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orthoRef = useRef<THREE.OrthographicCamera | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const pivotRef = useRef<THREE.Group>(null);
  const prevProjectionRef = useRef<ProjectionMode>(projectionMode);
  const groundOffsetY = groundToFloor ? -stats.bboxMin[1] : 0;
  const prevGroundRef = useRef<{ root: THREE.Object3D; offsetY: number }>({
    root: rootObject,
    offsetY: groundOffsetY,
  });
  const originalMaterialsRef = useRef<WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>>(
    new WeakMap(),
  );

  const fpsCounterRef = useRef({ frames: 0, elapsed: 0 });

  const uvTexture = useMemo(() => createUvCheckerDataTexture(256, 8), []);
  const matcapTexture = useMemo(() => createStudioMatcapDataTexture(128), []);
  const pointSpriteTexture = useMemo(() => createCircularPointTexture(), []);

  useEffect(() => {
    return () => {
      uvTexture.dispose();
      matcapTexture.dispose();
      pointSpriteTexture?.dispose();
    };
  }, [matcapTexture, pointSpriteTexture, uvTexture]);

  // Apply shading mode and Blender X-Ray opacity without mutating original mesh materials.
  useEffect(() => {
    const tempMaterials: THREE.Material[] = [];

    rootObject.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) {
        return;
      }
      if (!originalMaterialsRef.current.has(obj)) {
        originalMaterialsRef.current.set(obj, obj.material);
      }
      const original = originalMaterialsRef.current.get(obj);
      if (!original) {
        return;
      }

      if (shadingMode === "shaded") {
        if (!xrayMode) {
          obj.material = original;
          return;
        }
        if (Array.isArray(original)) {
          const clones = original.map((m) => cloneMaterialWithXray(m, true));
          tempMaterials.push(...clones);
          obj.material = clones;
        } else {
          const cloned = cloneMaterialWithXray(original, true);
          tempMaterials.push(cloned);
          obj.material = cloned;
        }
        return;
      }

      let replacement: THREE.Material;
      if (shadingMode === "wireframe") {
        replacement = new THREE.MeshBasicMaterial({
          color: 0xd4d8e2,
          wireframe: true,
          transparent: xrayMode,
          opacity: xrayMode ? 0.55 : 1.0,
          depthWrite: !xrayMode,
        });
      } else if (shadingMode === "normals") {
        replacement = new THREE.MeshNormalMaterial({
          transparent: xrayMode,
          opacity: xrayMode ? 0.45 : 1.0,
          depthWrite: !xrayMode,
        });
      } else if (shadingMode === "matcap") {
        replacement = new THREE.MeshMatcapMaterial({
          matcap: matcapTexture,
          transparent: xrayMode,
          opacity: xrayMode ? 0.45 : 1.0,
          depthWrite: !xrayMode,
        });
      } else if (shadingMode === "uv-checker") {
        replacement = new THREE.MeshStandardMaterial({
          map: uvTexture,
          roughness: 0.7,
          metalness: 0.05,
          transparent: xrayMode,
          opacity: xrayMode ? 0.45 : 1.0,
          depthWrite: !xrayMode,
        });
      } else {
        const hasColors = Boolean(obj.geometry.getAttribute("color"));
        replacement = new THREE.MeshBasicMaterial({
          vertexColors: hasColors,
          color: hasColors ? 0xffffff : 0x71717a,
          transparent: xrayMode,
          opacity: xrayMode ? 0.45 : 1.0,
          depthWrite: !xrayMode,
        });
      }

      tempMaterials.push(replacement);
      obj.material = replacement;
    });

    return () => {
      for (const mat of tempMaterials) {
        mat.dispose();
      }
    };
  }, [matcapTexture, rootObject, shadingMode, uvTexture, xrayMode]);

  // Reset turntable rotation when object changes or turntable turns off
  useEffect(() => {
    if (!turntable && pivotRef.current) {
      pivotRef.current.rotation.y = 0;
    }
  }, [rootObject, turntable]);

  // Helper to apply a CameraFraming symmetrically to whichever camera mode is active.
  const applyFraming = (framing: CameraFraming) => {
    const targetVec = new THREE.Vector3(
      framing.target[0],
      framing.target[1],
      framing.target[2],
    );
    const posVec = new THREE.Vector3(
      framing.position[0],
      framing.position[1],
      framing.position[2],
    );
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
    if (prevProjectionRef.current === projectionMode) {
      return;
    }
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

  // Shift camera & orbit target in-place when toggling Ground-to-Floor on the active model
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

  // Auto-frame camera whenever frameTrigger increments or new model loads
  useEffect(() => {
    const groundedMin: [number, number, number] = [
      stats.bboxMin[0],
      stats.bboxMin[1] + groundOffsetY,
      stats.bboxMin[2],
    ];
    const groundedMax: [number, number, number] = [
      stats.bboxMax[0],
      stats.bboxMax[1] + groundOffsetY,
      stats.bboxMax[2],
    ];
    const framing = computeAutoFrameCamera(groundedMin, groundedMax);
    applyFraming(framing);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frameTrigger, stats.bboxMax, stats.bboxMin]);

  // Snap to Blender axis views (Front/Right/Top/etc.)
  useEffect(() => {
    if (!cameraPresetRequest) return;
    const groundedMin: [number, number, number] = [
      stats.bboxMin[0],
      stats.bboxMin[1] + groundOffsetY,
      stats.bboxMin[2],
    ];
    const groundedMax: [number, number, number] = [
      stats.bboxMax[0],
      stats.bboxMax[1] + groundOffsetY,
      stats.bboxMax[2],
    ];
    const framing = computeAxisPresetCamera(
      cameraPresetRequest.preset,
      groundedMin,
      groundedMax,
    );
    applyFraming(framing);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraPresetRequest, stats.bboxMax, stats.bboxMin]);

  // Focus camera tightly onto a selected defect region while preserving viewing angle
  useEffect(() => {
    if (!focusTarget) return;
    const [cx, cy, cz] = focusTarget.center;
    const target = new THREE.Vector3(cx, cy + groundOffsetY, cz);
    const activeCam =
      projectionMode === "orthographic" ? orthoRef.current : perspRef.current;
    const currentPos = activeCam?.position.clone() ?? new THREE.Vector3(0.4, 1.0, 1.5);
    const viewDir = currentPos.sub(controlsRef.current?.target ?? target);
    if (viewDir.lengthSq() < 1e-6) {
      viewDir.set(0.35, 0.2, 0.91);
    }
    viewDir.normalize();
    const dist = Math.min(Math.max(focusTarget.radius * 3.0, 0.16), 3.0);
    const pos = target.clone().addScaledVector(viewDir, dist);
    applyFraming({
      position: [pos.x, pos.y, pos.z],
      target: [target.x, target.y, target.z],
      near: Math.max(dist * 0.005, 0.002),
      far: Math.max(dist * 80, 100),
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusTarget]);

  const boxHelper = useMemo(() => {
    const minVec = new THREE.Vector3(stats.bboxMin[0], stats.bboxMin[1], stats.bboxMin[2]);
    const maxVec = new THREE.Vector3(stats.bboxMax[0], stats.bboxMax[1], stats.bboxMax[2]);
    const box = new THREE.Box3(minVec, maxVec);
    return new THREE.Box3Helper(box, new THREE.Color(0xf59e0b));
  }, [stats.bboxMax, stats.bboxMin]);

  useEffect(() => {
    return () => {
      boxHelper.geometry.dispose();
      if (Array.isArray(boxHelper.material)) {
        for (const m of boxHelper.material) m.dispose();
      } else {
        boxHelper.material.dispose();
      }
    };
  }, [boxHelper]);

  useFrame((_state, delta) => {
    if (turntable && pivotRef.current) {
      pivotRef.current.rotation.y += delta * 0.65;
    }
    const counter = fpsCounterRef.current;
    counter.frames += 1;
    counter.elapsed += delta;
    if (counter.elapsed >= 0.5) {
      const fps = Math.round(counter.frames / counter.elapsed);
      onFpsSample(fps);
      counter.frames = 0;
      counter.elapsed = 0;
    }
  });

  const axesSize = Math.max(
    0.5,
    Math.max(stats.dimensions[0], stats.dimensions[1], stats.dimensions[2]) * 0.6,
  );

  // Blender-style wireframe overlay sharing existing geometry buffers.
  const overlayMeshes = useMemo(() => {
    if (!wireframeOverlay || shadingMode === "wireframe" || stats.triangleCount > 250_000) {
      return [];
    }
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
  }, [rootObject, shadingMode, stats.triangleCount, wireframeOverlay]);

  const issueOverlays = useMemo(() => {
    const buildGeom = (arr: number[] | undefined): THREE.BufferGeometry | null => {
      if (!arr || arr.length === 0) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(arr), 3));
      return g;
    };

    return stats.issues
      .filter((issue) => highlightedIssueCodes.has(issue.code))
      .map((issue) => {
        const edgeGeom = buildGeom(issue.highlightEdges);
        const triGeom = buildGeom(issue.highlightTriangles);
        const showPointPins =
          issue.code === "DUPLICATE_VERTICES" ||
          issue.code === "DEGENERATE_FACES" ||
          issue.code === "NON_MANIFOLD_EDGES";
        const pointGeom = showPointPins ? buildGeom(issue.highlightPoints) : null;
        if (!edgeGeom && !triGeom && !pointGeom) {
          return null;
        }
        const color =
          issue.highlightColor ??
          ISSUE_COLORS[issue.code] ??
          (issue.severity === "error" ? "#ef4444" : "#f59e0b");
        return {
          code: issue.code,
          color,
          edgeGeom,
          triGeom,
          pointGeom,
          triOpacity: issue.code === "LOOSE_PARTS" ? 0.28 : 0.65,
          pointSizePx: issue.code === "NON_MANIFOLD_EDGES" ? 7 : 5.5,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
  }, [highlightedIssueCodes, stats.issues]);

  useEffect(() => {
    return () => {
      for (const layer of issueOverlays) {
        layer.edgeGeom?.dispose();
        layer.triGeom?.dispose();
        layer.pointGeom?.dispose();
      }
    };
  }, [issueOverlays]);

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
        position={[2.2, 1.8, 2.8]}
      />
      <OrthographicCamera
        ref={orthoRef}
        makeDefault={projectionMode === "orthographic"}
        near={-100}
        far={200}
        position={[2.2, 1.8, 2.8]}
      />

      {/* Blender Workbench 3-point neutral studio lighting */}
      <ambientLight intensity={0.5} />
      <hemisphereLight args={["#f3f4f6", "#3f3f46", 0.7]} />
      <directionalLight position={[4, 6, 5]} intensity={1.2} />
      <directionalLight position={[-4, 3, -4]} intensity={0.45} color="#cbd5e1" />

      <group ref={pivotRef} position={[0, groundOffsetY, 0]}>
        <primitive object={rootObject} />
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
        {showBbox ? <primitive object={boxHelper} /> : null}
        {issueOverlays.map((layer) => (
          <group key={layer.code}>
            {layer.triGeom ? (
              <mesh geometry={layer.triGeom} renderOrder={8}>
                <meshBasicMaterial
                  color={layer.color}
                  transparent
                  opacity={layer.triOpacity}
                  side={THREE.DoubleSide}
                  polygonOffset
                  polygonOffsetFactor={-2}
                  polygonOffsetUnits={-2}
                  depthTest={!xrayMode}
                  depthWrite={false}
                />
              </mesh>
            ) : null}
            {layer.edgeGeom ? (
              <lineSegments geometry={layer.edgeGeom} renderOrder={9}>
                <lineBasicMaterial
                  color={layer.color}
                  transparent
                  opacity={0.95}
                  depthTest={!xrayMode}
                  depthWrite={false}
                />
              </lineSegments>
            ) : null}
            {layer.pointGeom ? (
              <points geometry={layer.pointGeom} renderOrder={10}>
                <pointsMaterial
                  color={layer.color}
                  map={pointSpriteTexture ?? undefined}
                  size={layer.pointSizePx}
                  sizeAttenuation={false}
                  alphaTest={pointSpriteTexture ? 0.25 : 0}
                  depthTest={!xrayMode}
                  depthWrite={false}
                  transparent
                  opacity={0.95}
                />
              </points>
            ) : null}
          </group>
        ))}
      </group>

      {showGrid ? (
        <Grid
          args={[14, 14]}
          cellSize={0.25}
          sectionSize={1}
          cellColor="#3e4149"
          sectionColor="#505561"
          fadeDistance={28}
          infiniteGrid
        />
      ) : null}

      {showAxes ? <axesHelper args={[axesSize]} /> : null}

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

      <GizmoHelper alignment="bottom-left" margin={[72, 92]}>
        <GizmoViewport
          axisColors={["#e05252", "#5cb85c", "#4a90e2"]}
          labelColor="#ffffff"
        />
      </GizmoHelper>
    </>
  );
}
