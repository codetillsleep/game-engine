"use client";

import { Grid, OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { type ComponentRef, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import {
  computeAutoFrameCamera,
  createCircularPointTexture,
  createStudioMatcapDataTexture,
  createUvCheckerDataTexture,
  ISSUE_COLORS,
  type MeshStats,
  type ShadingMode,
} from "@/lib/viewport";

export interface FocusTarget {
  center: [number, number, number];
  radius: number;
  nonce: number;
}

interface SceneContentProps {
  rootObject: THREE.Object3D;
  stats: MeshStats;
  shadingMode: ShadingMode;
  showGrid: boolean;
  showAxes: boolean;
  showBbox: boolean;
  turntable: boolean;
  frameTrigger: number;
  highlightedIssueCodes: Set<string>;
  xrayDefects: boolean;
  focusTarget: FocusTarget | null;
  onFpsSample: (fps: number) => void;
}

export function SceneContent({
  rootObject,
  stats,
  shadingMode,
  showGrid,
  showAxes,
  showBbox,
  turntable,
  frameTrigger,
  highlightedIssueCodes,
  xrayDefects,
  focusTarget,
  onFpsSample,
}: SceneContentProps) {
  const { camera } = useThree();
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const pivotRef = useRef<THREE.Group>(null);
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

  // Cache original materials once per loaded object and apply shading mode cleanly.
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
        obj.material = original;
        return;
      }

      let replacement: THREE.Material;
      if (shadingMode === "wireframe") {
        replacement = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          wireframe: true,
        });
      } else if (shadingMode === "normals") {
        replacement = new THREE.MeshNormalMaterial();
      } else if (shadingMode === "matcap") {
        replacement = new THREE.MeshMatcapMaterial({
          matcap: matcapTexture,
        });
      } else if (shadingMode === "uv-checker") {
        replacement = new THREE.MeshStandardMaterial({
          map: uvTexture,
          roughness: 0.7,
          metalness: 0.05,
        });
      } else {
        const hasColors = Boolean(obj.geometry.getAttribute("color"));
        replacement = new THREE.MeshBasicMaterial({
          vertexColors: hasColors,
          color: hasColors ? 0xffffff : 0x52525b,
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
  }, [matcapTexture, rootObject, shadingMode, uvTexture]);

  // Reset turntable rotation when object changes or turntable turns off
  useEffect(() => {
    if (!turntable && pivotRef.current) {
      pivotRef.current.rotation.y = 0;
    }
  }, [rootObject, turntable]);

  // Auto-frame camera whenever frameTrigger increments or new model loads
  useEffect(() => {
    const framing = computeAutoFrameCamera(stats.bboxMin, stats.bboxMax);
    camera.position.set(framing.position[0], framing.position[1], framing.position[2]);
    camera.near = framing.near;
    camera.far = framing.far;
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(framing.target[0], framing.target[1], framing.target[2]);
      controlsRef.current.update();
    }
  }, [camera, frameTrigger, stats.bboxMax, stats.bboxMin]);

  // Focus camera tightly onto a selected defect region while preserving viewing angle
  useEffect(() => {
    if (!focusTarget) return;
    const [cx, cy, cz] = focusTarget.center;
    const target = new THREE.Vector3(cx, cy, cz);
    const viewDir = camera.position.clone().sub(controlsRef.current?.target ?? target);
    if (viewDir.lengthSq() < 1e-6) {
      viewDir.set(0.35, 0.2, 0.91);
    }
    viewDir.normalize();
    const dist = Math.min(Math.max(focusTarget.radius * 3.0, 0.16), 3.0);
    camera.position.copy(target).addScaledVector(viewDir, dist);
    camera.near = Math.max(dist * 0.005, 0.002);
    camera.far = Math.max(dist * 80, 100);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.copy(target);
      controlsRef.current.update();
    }
  }, [camera, focusTarget]);

  const boxHelper = useMemo(() => {
    const minVec = new THREE.Vector3(stats.bboxMin[0], stats.bboxMin[1], stats.bboxMin[2]);
    const maxVec = new THREE.Vector3(stats.bboxMax[0], stats.bboxMax[1], stats.bboxMax[2]);
    const box = new THREE.Box3(minVec, maxVec);
    return new THREE.Box3Helper(box, new THREE.Color(0x38bdf8));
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
        // Only draw point pins for vertex-localized defects; edge/shell defects already have crisp lines/faces.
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

  return (
    <>
      <color attach="background" args={["#0b0d12"]} />
      <ambientLight intensity={0.45} />
      <hemisphereLight args={["#dbeafe", "#1e293b", 0.65]} />
      <directionalLight position={[4, 6, 5]} intensity={1.35} />
      <directionalLight position={[-4, 3, -3]} intensity={0.5} color="#93c5fd" />

      <group ref={pivotRef}>
        <primitive object={rootObject} />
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
                  depthTest={!xrayDefects}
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
                  depthTest={!xrayDefects}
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
                  depthTest={!xrayDefects}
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
          args={[12, 12]}
          cellSize={0.25}
          sectionSize={1}
          cellColor="#1f2937"
          sectionColor="#374151"
          fadeDistance={24}
          infiniteGrid
        />
      ) : null}

      {showAxes ? <axesHelper args={[axesSize]} /> : null}

      <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />
    </>
  );
}
