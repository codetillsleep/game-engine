"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { type ChangeEvent, type DragEvent, useCallback, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { AnnotateScene } from "@/components/annotate/AnnotateScene";
import { type CameraPresetRequest } from "@/components/viewport/SceneContent";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
  computeObjectBounds,
  type QaVerdict,
  createInitialAnnotationDocument,
  mirrorLeftToRight,
  paintMeshWeights,
  parseAnnotationDocument,
  runAnnotationQaChecks,
  seedLandmarksForBounds,
  serializeAnnotationDocument,
} from "@/lib/annotations";
import {
  type CameraPreset,
  createDefaultDemoHumanoidGroup,
  type ProjectionMode,
} from "@/lib/viewport";

const TABS: Array<{ id: AnnotationMode; label: string }> = [
  { id: "landmarks", label: "Landmarks (22)" },
  { id: "joints", label: "Joints" },
  { id: "weights", label: "Weights" },
  { id: "qa", label: "QA" },
];

const PRESET_LABELS: Record<CameraPreset, string> = {
  front: "Front",
  back: "Back",
  right: "Right",
  left: "Left",
  top: "Top",
  bottom: "Bottom",
};

function disposeObjectResources(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      if (Array.isArray(child.material)) {
        for (const mat of child.material) {
          mat.dispose();
        }
      } else if (child.material) {
        child.material.dispose();
      }
    }
  });
}

export function AnnotateWorkspace() {
  const [sceneState, setSceneState] = useState<{
    rootObject: THREE.Object3D;
    bounds: { min: [number, number, number]; max: [number, number, number] };
  }>(() => {
    const initial = createDefaultDemoHumanoidGroup();
    return {
      rootObject: initial,
      bounds: computeObjectBounds(initial),
    };
  });
  const { rootObject, bounds: meshBounds } = sceneState;

  const [doc, setDoc] = useState<AnnotationDocument>(() =>
    createInitialAnnotationDocument("Canonical Demo Humanoid", true),
  );
  const [mode, setMode] = useState<AnnotationMode>("landmarks");
  const [activeLandmarkId, setActiveLandmarkId] = useState<string>("head_top");
  const [activeBoneId, setActiveBoneId] = useState<string>("pelvis");
  const [brushRadius, setBrushRadius] = useState<number>(0.22);
  const [brushStrength, setBrushStrength] = useState<number>(0.6);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [panelCollapsed, setPanelCollapsed] = useState(false);

  const [projectionMode, setProjectionMode] = useState<ProjectionMode>("perspective");
  const [viewLabel, setViewLabel] = useState<string>("User");
  const [groundToFloor, setGroundToFloor] = useState(true);
  const [xrayMode, setXrayMode] = useState(false);
  const [wireframeOverlay, setWireframeOverlay] = useState(false);
  const [shiftHeld, setShiftHeld] = useState(false);
  const [frameTrigger, setFrameTrigger] = useState(0);
  const [cameraPresetRequest, setCameraPresetRequest] = useState<CameraPresetRequest | null>(null);

  const symmetryCenterX = useMemo(
    () => 0.5 * (meshBounds.min[0] + meshBounds.max[0]),
    [meshBounds],
  );
  const qaResult = useMemo(
    () => runAnnotationQaChecks(doc, symmetryCenterX),
    [doc, symmetryCenterX],
  );

  const triggerPreset = useCallback((preset: CameraPreset) => {
    setViewLabel(PRESET_LABELS[preset]);
    setCameraPresetRequest((prev) => ({ preset, nonce: (prev?.nonce ?? 0) + 1 }));
  }, []);

  // Blender-style keyboard shortcuts & Shift pan tracking
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Shift") {
        setShiftHeld(true);
      }
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }

      const keyLower = event.key.toLowerCase();
      const code = event.code;

      if (keyLower === "f" || event.key === "." || code === "NumpadDecimal" || event.key === "Home") {
        setViewLabel("User");
        setFrameTrigger((c) => c + 1);
      } else if (keyLower === "g" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        setGroundToFloor((v) => !v);
      } else if (keyLower === "n") {
        setPanelCollapsed((v) => !v);
      } else if (event.key === "5" || code === "Numpad5") {
        setProjectionMode((prev) => (prev === "perspective" ? "orthographic" : "perspective"));
      } else if (event.key === "1" || code === "Numpad1") {
        triggerPreset(event.ctrlKey ? "back" : "front");
      } else if (event.key === "3" || code === "Numpad3") {
        triggerPreset(event.ctrlKey ? "left" : "right");
      } else if (event.key === "7" || code === "Numpad7") {
        triggerPreset(event.ctrlKey ? "bottom" : "top");
      } else if (keyLower === "z") {
        if (event.altKey) {
          event.preventDefault();
          setXrayMode((v) => !v);
        } else if (event.shiftKey) {
          setWireframeOverlay((v) => !v);
        }
      }
    }

    function onKeyUp(event: KeyboardEvent) {
      if (event.key === "Shift") {
        setShiftHeld(false);
      }
    }

    function onBlur() {
      setShiftHeld(false);
    }

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [triggerPreset]);

  const handleSurfaceClick = useCallback(
    (point: THREE.Vector3) => {
      if (mode === "landmarks") {
        setDoc((prev) => {
          const placedCoords: [number, number, number] = [
            Number(point.x.toFixed(4)),
            Number(point.y.toFixed(4)),
            Number(point.z.toFixed(4)),
          ];
          const nextLandmarks = {
            ...prev.landmarks,
            [activeLandmarkId]: {
              id: activeLandmarkId,
              xyz: placedCoords,
              confidence: prev.landmarks[activeLandmarkId]?.confidence ?? 0.95,
              method: "manual" as const,
            },
          };
          const parentLink = CANONICAL_JOINT_PARENTS.find((j) => j.id === activeLandmarkId);
          const nextJoints = {
            ...prev.joints,
            [activeLandmarkId]: {
              id: activeLandmarkId,
              parent: parentLink?.parent ?? null,
              head: placedCoords,
              rollDeg: prev.joints[activeLandmarkId]?.rollDeg ?? 0,
            },
          };
          return { ...prev, landmarks: nextLandmarks, joints: nextJoints };
        });
        setStatusMessage(`Placed landmark ${activeLandmarkId}.`);
      } else if (mode === "weights") {
        setDoc((prev) => ({
          ...prev,
          weights: paintMeshWeights(
            rootObject,
            point,
            brushRadius,
            activeBoneId,
            brushStrength,
            prev.weights,
          ),
        }));
        setStatusMessage(`Painted skin weights for bone ${activeBoneId}.`);
      }
    },
    [activeBoneId, activeLandmarkId, brushRadius, brushStrength, mode, rootObject],
  );

  const loadModelFile = useCallback(async (file: File) => {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".glb") && !lower.endsWith(".gltf")) {
      setStatusMessage("Browser local annotation supports .glb and .gltf files.");
      return;
    }
    const buffer = await file.arrayBuffer();
    const loader = new GLTFLoader();
    loader.parse(
      buffer,
      "",
      (gltf) => {
        const nextBounds = computeObjectBounds(gltf.scene);
        setSceneState((prev) => {
          disposeObjectResources(prev.rootObject);
          return { rootObject: gltf.scene, bounds: nextBounds };
        });
        setDoc(createInitialAnnotationDocument(file.name, false));
        setViewLabel("User");
        setFrameTrigger((c) => c + 1);
        setStatusMessage(
          `Loaded ${file.name}. Click mesh to place landmarks or Seed Template to auto-fit bounds.`,
        );
      },
      (err) => {
        setStatusMessage(err instanceof Error ? err.message : "Failed to parse GLB/GLTF.");
      },
    );
  }, []);

  async function handleModelUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    await loadModelFile(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files[0];
    if (file) {
      void loadModelFile(file);
    }
  }

  async function handleImportJson(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      setDoc(parseAnnotationDocument(text));
      setStatusMessage(`Imported annotations from ${file.name}.`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Invalid annotation JSON.");
    }
  }

  function handleExportJson() {
    const blob = new Blob([serializeAnnotationDocument(doc)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${doc.assetName.replace(/[^a-z0-9_-]+/gi, "_").toLowerCase()}_annotations.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const activeLandmark = doc.landmarks[activeLandmarkId];
  const projLabel = projectionMode === "orthographic" ? "Ortho" : "Persp";

  return (
    <div
      className="relative h-screen w-screen overflow-hidden bg-[#2f3136] text-xs text-neutral-200 select-none"
      onMouseDown={(e) => {
        if (e.button === 1) {
          e.preventDefault();
        }
      }}
      onContextMenu={(e) => e.preventDefault()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
    >
      <Canvas dpr={[1, 2]} gl={{ antialias: true, powerPreference: "high-performance" }}>
        <AnnotateScene
          rootObject={rootObject}
          meshBounds={meshBounds}
          doc={doc}
          mode={mode}
          activeLandmarkId={activeLandmarkId}
          activeBoneId={activeBoneId}
          projectionMode={projectionMode}
          groundToFloor={groundToFloor}
          xrayMode={xrayMode}
          wireframeOverlay={wireframeOverlay}
          shiftHeld={shiftHeld}
          frameTrigger={frameTrigger}
          cameraPresetRequest={cameraPresetRequest}
          onUserOrbitStart={() => setViewLabel("User")}
          onSurfaceClick={handleSurfaceClick}
        />
      </Canvas>

      {/* Top Blender-style header */}
      <div className="pointer-events-none absolute top-4 left-4 z-10 flex flex-col gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl border border-neutral-700/80 bg-neutral-900/85 px-3 py-2 backdrop-blur">
          <Link href="/projects" className="font-medium text-neutral-300 hover:text-white">
            ← Projects
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <Link href="/viewer" className="font-medium text-neutral-300 hover:text-white">
            3D Viewer
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <span className="font-mono font-semibold text-neutral-100">
            {viewLabel} {projLabel}
          </span>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <div className="flex items-center gap-1 font-mono text-[10px]">
            {(
              [
                { preset: "front", label: "1 Front" },
                { preset: "right", label: "3 Right" },
                { preset: "top", label: "7 Top" },
              ] as const
            ).map((btn) => (
              <button
                key={btn.preset}
                type="button"
                onClick={() => triggerPreset(btn.preset)}
                className="rounded border border-neutral-700 px-1.5 py-0.5 text-neutral-300 hover:bg-neutral-800 hover:text-white"
              >
                {btn.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() =>
                setProjectionMode((prev) =>
                  prev === "perspective" ? "orthographic" : "perspective",
                )
              }
              className={`rounded border px-1.5 py-0.5 ${
                projectionMode === "orthographic"
                  ? "border-sky-400 bg-sky-500/20 text-sky-200"
                  : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
              }`}
            >
              5 {projLabel}
            </button>
          </div>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <button
            type="button"
            onClick={() => setGroundToFloor((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] ${
              groundToFloor
                ? "border-emerald-500/60 bg-emerald-950/50 text-emerald-200"
                : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
            }`}
          >
            Ground (G)
          </button>
          <button
            type="button"
            onClick={() => setXrayMode((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] ${
              xrayMode
                ? "border-sky-400 bg-sky-500/20 text-sky-200"
                : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
            }`}
          >
            X-Ray (Alt+Z)
          </button>
          <button
            type="button"
            onClick={() => setWireframeOverlay((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] ${
              wireframeOverlay
                ? "border-sky-400 bg-sky-500/20 text-sky-200"
                : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
            }`}
          >
            Wire (Shift+Z)
          </button>
          <button
            type="button"
            onClick={() => {
              setViewLabel("User");
              setFrameTrigger((c) => c + 1);
            }}
            className="rounded border border-neutral-700 px-2 py-1 text-[11px] text-neutral-300 hover:bg-neutral-800"
          >
            Frame (F)
          </button>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <label className="cursor-pointer rounded border border-neutral-700 px-2 py-1 hover:bg-neutral-800">
            Load GLB
            <input
              type="file"
              accept=".glb,.gltf"
              onChange={(e) => void handleModelUpload(e)}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            onClick={handleExportJson}
            className="rounded bg-sky-500 px-2.5 py-1 font-semibold text-neutral-950 hover:bg-sky-400"
          >
            Export JSON
          </button>
          <label className="cursor-pointer rounded border border-neutral-700 px-2 py-1 hover:bg-neutral-800">
            Import JSON
            <input
              type="file"
              accept=".json"
              onChange={(e) => void handleImportJson(e)}
              className="sr-only"
            />
          </label>
        </div>
        {statusMessage ? (
          <span className="pointer-events-auto w-fit rounded-lg border border-neutral-700/80 bg-neutral-900/90 px-3 py-2 text-sky-300 backdrop-blur">
            {statusMessage}
          </span>
        ) : null}
      </div>

      {/* Right Annotation Studio Panel (Blender N-Panel) */}
      {panelCollapsed ? (
        <button
          type="button"
          onClick={() => setPanelCollapsed(false)}
          title="Show Annotation Panel (N)"
          className="absolute top-4 right-4 z-10 rounded-lg border border-neutral-700 bg-neutral-900/85 px-3 py-1.5 text-xs font-medium text-neutral-200 backdrop-blur hover:bg-neutral-800"
        >
          N-Panel (N)
        </button>
      ) : (
        <aside className="absolute top-4 right-4 z-10 flex max-h-[calc(100vh-2rem)] w-88 flex-col gap-3 overflow-y-auto rounded-xl border border-neutral-700/80 bg-neutral-900/90 p-4 backdrop-blur">
          <div className="flex items-center justify-between gap-2 border-b border-neutral-800 pb-2">
            <h1 className="truncate text-sm font-semibold text-neutral-100">{doc.assetName}</h1>
            <div className="flex items-center gap-1.5">
              <span className="rounded bg-neutral-800 px-2 py-0.5 font-mono text-[10px]">
                {qaResult.landmarkCoverage}
              </span>
              <button
                type="button"
                onClick={() => setPanelCollapsed(true)}
                title="Collapse N-Panel (N)"
                className="rounded border border-neutral-700 px-2 py-0.5 text-[10px] text-neutral-300 hover:bg-neutral-800"
              >
                Hide
              </button>
            </div>
          </div>

        <div role="tablist" className="grid grid-cols-4 gap-1 rounded-lg bg-neutral-900 p-1">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={mode === tab.id}
              onClick={() => setMode(tab.id)}
              className={`rounded-md py-1.5 text-[11px] font-medium ${
                mode === tab.id
                  ? "bg-sky-500 text-neutral-950"
                  : "text-neutral-300 hover:bg-neutral-800"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {mode === "landmarks" ? (
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() =>
                  setDoc((prev) => ({
                    ...prev,
                    landmarks: mirrorLeftToRight(prev.landmarks, symmetryCenterX),
                  }))
                }
                className="rounded border border-emerald-700 bg-emerald-950/50 px-2.5 py-1 text-[11px] text-emerald-200 hover:bg-emerald-900/50"
              >
                Mirror L → R
              </button>
              <button
                type="button"
                onClick={() => {
                  setDoc((prev) =>
                    seedLandmarksForBounds(prev.assetName, meshBounds.min, meshBounds.max, prev),
                  );
                  setStatusMessage("Seeded 22 landmarks fitted to mesh bounding box.");
                }}
                className="rounded border border-neutral-700 px-2.5 py-1 text-[11px] text-neutral-300 hover:bg-neutral-800"
              >
                Seed Template
              </button>
            </div>

            {activeLandmark ? (
              <div className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-2.5 space-y-1.5">
                <div className="flex justify-between">
                  <span className="font-mono font-semibold text-sky-300">{activeLandmarkId}</span>
                  <span className="text-neutral-400">{activeLandmark.method}</span>
                </div>
                <p className="font-mono text-[11px]">
                  [{activeLandmark.xyz.map((v) => v.toFixed(3)).join(", ")}]
                </p>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-neutral-400">
                    Confidence ({activeLandmark.confidence.toFixed(2)})
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={activeLandmark.confidence}
                    onChange={(e) => {
                      const conf = Number(e.target.value);
                      setDoc((prev) => ({
                        ...prev,
                        landmarks: {
                          ...prev.landmarks,
                          [activeLandmarkId]: {
                            ...activeLandmark,
                            confidence: conf,
                          },
                        },
                      }));
                    }}
                  />
                </label>
              </div>
            ) : (
              <p className="rounded-lg border border-amber-900/60 bg-amber-950/30 p-2 text-amber-200">
                Click the 3D mesh surface to place <strong>{activeLandmarkId}</strong>.
              </p>
            )}

            <ul className="max-h-72 space-y-1 overflow-y-auto pr-1">
              {CANONICAL_HUMANOID_LANDMARKS.map((spec) => {
                const placed = Boolean(doc.landmarks[spec.id]);
                const active = spec.id === activeLandmarkId;
                return (
                  <li key={spec.id}>
                    <button
                      type="button"
                      onClick={() => setActiveLandmarkId(spec.id)}
                      className={`flex w-full items-center justify-between rounded border px-2 py-1 text-left ${
                        active
                          ? "border-sky-500 bg-sky-950/50 text-sky-200"
                          : "border-neutral-800 bg-neutral-900/50 text-neutral-300 hover:bg-neutral-800"
                      }`}
                    >
                      <span className="font-mono">{spec.id}</span>
                      <span className={placed ? "text-emerald-400" : "text-neutral-500"}>
                        {placed ? "Placed" : "Unset"}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ) : null}

        {mode === "joints" ? (
          <div className="space-y-2">
            <p className="text-[11px] text-neutral-400">
              Canonical H-Core skeleton hierarchy anchored to pelvis root. Adjust bone roll angles:
            </p>
            <ul className="max-h-80 space-y-1 overflow-y-auto pr-1">
              {CANONICAL_JOINT_PARENTS.map((link) => {
                const joint = doc.joints[link.id];
                const roll = joint?.rollDeg ?? 0;
                return (
                  <li
                    key={link.id}
                    className="flex items-center justify-between rounded border border-neutral-800 bg-neutral-900/60 px-2 py-1.5"
                  >
                    <div>
                      <p className="font-mono text-[11px] font-medium text-neutral-100">{link.id}</p>
                      <p className="text-[10px] text-neutral-500">
                        parent: {link.parent ?? "ROOT"}
                      </p>
                    </div>
                    <input
                      type="number"
                      step={5}
                      value={roll}
                      aria-label={`${link.id} roll`}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setDoc((prev) => ({
                          ...prev,
                          joints: {
                            ...prev.joints,
                            [link.id]: {
                              id: link.id,
                              parent: link.parent,
                              head:
                                prev.joints[link.id]?.head ??
                                prev.landmarks[link.id]?.xyz ??
                                [0, 0, 0],
                              rollDeg: val,
                            },
                          },
                        }));
                      }}
                      className="w-16 rounded border border-neutral-700 bg-neutral-950 px-1.5 py-0.5 text-right font-mono text-[11px]"
                    />
                  </li>
                );
              })}
            </ul>
          </div>
        ) : null}

        {mode === "weights" ? (
          <div className="space-y-3">
            <p className="text-[11px] text-neutral-400">
              Click the mesh surface to paint normalized weights (K &le; 4, sum = 1, prune &lt; 0.01).
            </p>
            <label className="block space-y-1">
              <span className="text-neutral-300">Active Bone</span>
              <select
                value={activeBoneId}
                onChange={(e) => setActiveBoneId(e.target.value)}
                className="w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5 font-mono"
              >
                {CANONICAL_JOINT_PARENTS.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.id}
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1">
              <span className="text-neutral-300">Brush Radius ({brushRadius.toFixed(2)} m)</span>
              <input
                type="range"
                min={0.05}
                max={0.6}
                step={0.01}
                value={brushRadius}
                onChange={(e) => setBrushRadius(Number(e.target.value))}
                className="w-full"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-neutral-300">Strength ({brushStrength.toFixed(2)})</span>
              <input
                type="range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={brushStrength}
                onChange={(e) => setBrushStrength(Number(e.target.value))}
                className="w-full"
              />
            </label>
            <p className="font-mono text-[11px] text-neutral-400">
              Painted vertices: {Object.keys(doc.weights).length}
            </p>
          </div>
        ) : null}

        {mode === "qa" ? (
          <div className="space-y-3">
            <div
              className={`rounded-lg border p-2.5 ${
                qaResult.passed
                  ? "border-emerald-800 bg-emerald-950/40 text-emerald-200"
                  : "border-amber-800 bg-amber-950/40 text-amber-200"
              }`}
            >
              <p className="font-semibold">
                {qaResult.passed ? "Automated QA Checks Passed" : "Automated QA Issues Found"}
              </p>
              <p className="mt-1 font-mono text-[11px]">
                Coverage: {qaResult.landmarkCoverage} | Max L/R asymmetry:{" "}
                {qaResult.maxSymmetryErrorM.toFixed(3)} m
              </p>
              {qaResult.issues.length > 0 ? (
                <ul className="mt-1 list-disc pl-4 text-[11px]">
                  {qaResult.issues.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              ) : null}
            </div>

            <label className="block space-y-1">
              <span className="text-neutral-300">QA Verdict</span>
              <select
                value={doc.qa.verdict}
                onChange={(e) =>
                  setDoc((prev) => ({
                    ...prev,
                    qa: { ...prev.qa, verdict: e.target.value as QaVerdict },
                  }))
                }
                className="w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5"
              >
                <option value="pending">Pending</option>
                <option value="approved">Approved</option>
                <option value="needs_revision">Needs Revision</option>
                <option value="rejected">Rejected</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-neutral-300">Reviewer</span>
              <input
                type="text"
                value={doc.qa.reviewer}
                placeholder="annotator@ai3d.local"
                onChange={(e) =>
                  setDoc((prev) => ({ ...prev, qa: { ...prev.qa, reviewer: e.target.value } }))
                }
                className="w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-neutral-300">QA Notes</span>
              <textarea
                rows={3}
                value={doc.qa.notes}
                placeholder="Symmetry verified; wrist pivots centered..."
                onChange={(e) =>
                  setDoc((prev) => ({ ...prev, qa: { ...prev.qa, notes: e.target.value } }))
                }
                className="w-full rounded border border-neutral-700 bg-neutral-900 p-2"
              />
            </label>
          </div>
        ) : null}
        </aside>
      )}

      {dragActive ? (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center border-4 border-dashed border-sky-400 bg-sky-950/40 backdrop-blur-sm">
          <p className="rounded-lg bg-neutral-950/90 px-5 py-3 text-sm font-semibold text-sky-200">
            Drop .glb or .gltf model to annotate landmarks, joints & weights
          </p>
        </div>
      ) : null}
    </div>
  );
}
