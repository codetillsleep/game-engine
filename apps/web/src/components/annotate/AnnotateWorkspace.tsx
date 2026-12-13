"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { type ChangeEvent, type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { AnnotateScene } from "@/components/annotate/AnnotateScene";
import { type CameraPresetRequest } from "@/components/viewport/SceneContent";
import { ViewPieMenu } from "@/components/viewport/ViewPieMenu";
import {
  getActiveAnnotationDoc,
  loadActiveModelAsync,
  setActiveAnnotationDoc,
  setActiveModel,
} from "@/lib/activeModelStore";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
  computeObjectBounds,
  type QaVerdict,
  createInitialAnnotationDocument,
  deriveFullLandmarksFromKeyPins,
  mirrorLeftToRight,
  MIXAMO_KEY_LANDMARK_IDS,
  paintMeshWeights,
  parseAnnotationDocument,
  placeLandmarkWithSymmetry,
  runAnnotationQaChecks,
  seedLandmarksForBounds,
  serializeAnnotationDocument,
  syncJointsFromLandmarks,
} from "@/lib/annotations";
import {
  type CameraPreset,
  createDefaultDemoHumanoidGroup,
  parseLocalModelBuffer,
  type ProjectionMode,
  resolveViewPieKey,
  type ViewPieAction,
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
  const latestRootRef = useRef<THREE.Object3D>(rootObject);
  latestRootRef.current = rootObject;

  useEffect(() => {
    return () => {
      disposeObjectResources(latestRootRef.current);
    };
  }, []);

  const [doc, setDoc] = useState<AnnotationDocument>(() =>
    createInitialAnnotationDocument("Canonical Demo Humanoid", true),
  );
  const docRef = useRef(doc);
  docRef.current = doc;
  const [undoStack, setUndoStack] = useState<AnnotationDocument[]>([]);
  const [redoStack, setRedoStack] = useState<AnnotationDocument[]>([]);
  const dragSnapshotRef = useRef<AnnotationDocument | null>(null);
  const [pinPresetMode, setPinPresetMode] = useState<"mixamo8" | "all22">("mixamo8");
  const [liveSymmetry, setLiveSymmetry] = useState(true);

  const visibleLandmarkIds = useMemo(
    () =>
      pinPresetMode === "mixamo8"
        ? new Set<string>(MIXAMO_KEY_LANDMARK_IDS)
        : new Set<string>(CANONICAL_HUMANOID_LANDMARKS.map((s) => s.id)),
    [pinPresetMode],
  );

  const applyDocEdit = useCallback(
    (updater: (prev: AnnotationDocument) => AnnotationDocument) => {
      const snapshot = docRef.current;
      setUndoStack((u) => [...u.slice(-49), snapshot]);
      setRedoStack([]);
      setDoc(updater);
    },
    [],
  );

  const handleUndo = useCallback(() => {
    setUndoStack((prevUndo) => {
      if (prevUndo.length === 0) return prevUndo;
      const previous = prevUndo[prevUndo.length - 1] as AnnotationDocument;
      setRedoStack((prevRedo) => [...prevRedo.slice(-49), docRef.current]);
      setDoc(previous);
      setStatusMessage("Undid last annotation change.");
      return prevUndo.slice(0, -1);
    });
  }, []);

  const handleRedo = useCallback(() => {
    setRedoStack((prevRedo) => {
      if (prevRedo.length === 0) return prevRedo;
      const next = prevRedo[prevRedo.length - 1] as AnnotationDocument;
      setUndoStack((prevUndo) => [...prevUndo.slice(-49), docRef.current]);
      setDoc(next);
      setStatusMessage("Redid annotation change.");
      return prevRedo.slice(0, -1);
    });
  }, []);

  // Restore active uploaded/repaired model and in-progress annotations across /viewer <-> /annotate
  useEffect(() => {
    let cancelled = false;
    async function restoreSessionModel() {
      const record = await loadActiveModelAsync();
      const savedDoc = getActiveAnnotationDoc();
      if (cancelled) return;

      if (record) {
        try {
          const obj =
            record.cachedObject ??
            (await parseLocalModelBuffer(record.buffer, record.filename)).root;
          if (cancelled) {
            if (!record.cachedObject) disposeObjectResources(obj);
            return;
          }
          const nextBounds = computeObjectBounds(obj);
          setSceneState((prev) => {
            disposeObjectResources(prev.rootObject);
            return { rootObject: obj, bounds: nextBounds };
          });
          if (savedDoc && savedDoc.assetName === record.filename) {
            setDoc(savedDoc);
            setStatusMessage(`Restored ${record.filename} with saved annotations.`);
          } else {
            const freshDoc = createInitialAnnotationDocument(record.filename, false);
            setDoc(freshDoc);
            setStatusMessage(
              `Loaded ${record.filename} from 3D Viewport. Click mesh to place landmarks or Seed Template.`,
            );
          }
          setFrameTrigger((c) => c + 1);
          return;
        } catch (err) {
          if (!cancelled) {
            setStatusMessage(
              err instanceof Error ? err.message : "Failed to restore active 3D model.",
            );
          }
        }
      }

      if (savedDoc && !record) {
        setDoc(savedDoc);
      }
    }
    void restoreSessionModel();
    return () => {
      cancelled = true;
    };
  }, []);

  // Persist annotation changes so hopping to /viewer and back keeps work intact
  useEffect(() => {
    setActiveAnnotationDoc(doc);
  }, [doc]);
  const [mode, setMode] = useState<AnnotationMode>("landmarks");
  const [activeLandmarkId, setActiveLandmarkId] = useState<string>("chin");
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
  const [ctrlHeld, setCtrlHeld] = useState(false);
  const [altHeld, setAltHeld] = useState(false);
  const [viewPieOpen, setViewPieOpen] = useState(false);
  const backtickHeldRef = useRef(false);
  const viewPieOpenRef = useRef(false);
  viewPieOpenRef.current = viewPieOpen;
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

  const handleViewPieAction = useCallback(
    (action: ViewPieAction) => {
      if (action.type === "preset") {
        triggerPreset(action.preset);
      } else if (action.type === "toggle-projection") {
        setProjectionMode((prev) => (prev === "perspective" ? "orthographic" : "perspective"));
      } else if (action.type === "frame") {
        setViewLabel("User");
        setFrameTrigger((c) => c + 1);
      }
      setViewPieOpen(false);
    },
    [triggerPreset],
  );

  // Blender-style keyboard shortcuts, modifier tracking, and Backtick (`) View Pie Menu
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Shift") setShiftHeld(true);
      if (event.key === "Control") setCtrlHeld(true);
      if (event.key === "Alt") {
        event.preventDefault();
        setAltHeld(true);
      }
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }

      if (event.code === "Backquote" || event.key === "`" || event.key === "~") {
        event.preventDefault();
        if (!event.repeat) {
          backtickHeldRef.current = true;
          setViewPieOpen((prev) => !prev);
        }
        return;
      }

      if (backtickHeldRef.current || viewPieOpenRef.current) {
        const pieAction = resolveViewPieKey(event.key, event.code);
        if (pieAction) {
          event.preventDefault();
          handleViewPieAction(pieAction);
          return;
        }
      }

      const keyLower = event.key.toLowerCase();
      const code = event.code;

      if ((event.ctrlKey || event.metaKey) && keyLower === "z") {
        event.preventDefault();
        if (event.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((event.ctrlKey || event.metaKey) && keyLower === "y") {
        event.preventDefault();
        handleRedo();
        return;
      }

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
      if (event.key === "Shift") setShiftHeld(false);
      if (event.key === "Control") setCtrlHeld(false);
      if (event.key === "Alt") setAltHeld(false);
      if (event.code === "Backquote" || event.key === "`" || event.key === "~") {
        backtickHeldRef.current = false;
      }
    }

    function onBlur() {
      setShiftHeld(false);
      setCtrlHeld(false);
      setAltHeld(false);
      backtickHeldRef.current = false;
    }

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [handleRedo, handleUndo, handleViewPieAction, triggerPreset]);

  const handleSurfaceClick = useCallback(
    (point: THREE.Vector3) => {
      if (mode === "landmarks") {
        applyDocEdit((prev) =>
          placeLandmarkWithSymmetry(
            prev,
            activeLandmarkId,
            [point.x, point.y, point.z],
            symmetryCenterX,
            liveSymmetry,
          ),
        );
        setStatusMessage(
          `Placed ${activeLandmarkId}${liveSymmetry ? " (live symmetry)" : ""}.`,
        );
      } else if (mode === "weights") {
        applyDocEdit((prev) => ({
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
    [
      activeBoneId,
      activeLandmarkId,
      applyDocEdit,
      brushRadius,
      brushStrength,
      liveSymmetry,
      mode,
      rootObject,
      symmetryCenterX,
    ],
  );

  const handleLandmarkDragStart = useCallback((landmarkId: string) => {
    setActiveLandmarkId(landmarkId);
    dragSnapshotRef.current = docRef.current;
  }, []);

  const handleLandmarkDragMove = useCallback(
    (landmarkId: string, point: THREE.Vector3) => {
      setDoc((prev) =>
        placeLandmarkWithSymmetry(
          prev,
          landmarkId,
          [point.x, point.y, point.z],
          symmetryCenterX,
          liveSymmetry,
        ),
      );
    },
    [liveSymmetry, symmetryCenterX],
  );

  const handleLandmarkDragEnd = useCallback(() => {
    const startSnap = dragSnapshotRef.current;
    dragSnapshotRef.current = null;
    if (startSnap && startSnap !== docRef.current) {
      setUndoStack((u) => [...u.slice(-49), startSnap]);
      setRedoStack([]);
      setStatusMessage(
        `Moved ${activeLandmarkId}${liveSymmetry ? " (live symmetry)" : ""}.`,
      );
    }
  }, [activeLandmarkId, liveSymmetry]);

  const loadModelFile = useCallback(async (file: File) => {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".glb") && !lower.endsWith(".gltf") && !lower.endsWith(".obj")) {
      setStatusMessage("Supported local formats: .glb, .gltf, and .obj.");
      return;
    }
    try {
      const buffer = await file.arrayBuffer();
      const parsed = await parseLocalModelBuffer(buffer, file.name);
      const nextBounds = computeObjectBounds(parsed.root);
      setActiveModel({
        filename: file.name,
        format: parsed.format,
        fileSizeBytes: file.size,
        buffer,
        nativeFaceCounts: parsed.nativeFaceCounts,
        cachedObject: parsed.root,
        updatedAt: Date.now(),
      });
      setSceneState((prev) => {
        disposeObjectResources(prev.rootObject);
        return { rootObject: parsed.root, bounds: nextBounds };
      });
      setDoc(createInitialAnnotationDocument(file.name, false));
      setUndoStack([]);
      setRedoStack([]);
      setViewLabel("User");
      setFrameTrigger((c) => c + 1);
      setStatusMessage(
        `Loaded ${file.name}. Click mesh to place landmarks or Seed Template to auto-fit bounds.`,
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Failed to parse 3D model.");
    }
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
      const imported = parseAnnotationDocument(text);
      applyDocEdit(() => imported);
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
  const projLabel = projectionMode === "orthographic" ? "Orthographic" : "Perspective";

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden bg-[#2b2b2b] text-xs text-[#dcdcdc] select-none"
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
      {/* Top slim Blender 4.x Annotation Editor Header */}
      <header className="flex h-9 w-full shrink-0 items-center justify-between gap-2 border-b border-[#111111] bg-[#1d1d1d] px-2.5 text-[11px] text-[#dcdcdc]">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          <div className="flex items-center gap-1 rounded bg-[#282828] px-1.5 py-0.5">
            <Link href="/projects" className="px-1.5 py-0.5 text-[#bdbdbd] hover:text-white">
              Projects
            </Link>
            <span aria-hidden="true" className="text-[#4a4a4a]">
              /
            </span>
            <Link href="/viewer" className="px-1.5 py-0.5 text-[#bdbdbd] hover:text-white">
              3D Viewport
            </Link>
            <span aria-hidden="true" className="text-[#4a4a4a]">
              /
            </span>
            <span className="px-1 font-semibold text-[#e5e5e5]">Annotate</span>
          </div>

          <label className="cursor-pointer rounded bg-[#282828] px-2 py-1 hover:bg-[#383838]">
            Load 3D
            <input
              type="file"
              accept=".glb,.gltf,.obj"
              onChange={(e) => void handleModelUpload(e)}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            onClick={handleExportJson}
            className="rounded bg-[#4772b3] px-2.5 py-1 font-semibold text-white hover:bg-[#5680c2]"
          >
            Export JSON
          </button>
          <label className="cursor-pointer rounded bg-[#282828] px-2 py-1 hover:bg-[#383838]">
            Import JSON
            <input
              type="file"
              accept=".json"
              onChange={(e) => void handleImportJson(e)}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
            title="Undo (Ctrl+Z)"
            className="rounded bg-[#282828] px-2 py-1 text-[#cfcfcf] hover:bg-[#383838] disabled:opacity-40"
          >
            Undo
          </button>
          <button
            type="button"
            disabled={redoStack.length === 0}
            onClick={handleRedo}
            title="Redo (Ctrl+Y)"
            className="rounded bg-[#282828] px-2 py-1 text-[#cfcfcf] hover:bg-[#383838] disabled:opacity-40"
          >
            Redo
          </button>
          <button
            type="button"
            onClick={() => setViewPieOpen(true)}
            title="Open Blender View Pie Menu (Backtick `)"
            className="rounded bg-[#282828] px-2 py-1 font-mono text-[10px] hover:bg-[#4772b3] hover:text-white"
          >
            View (`)
          </button>
          <button
            type="button"
            onClick={() => {
              setViewLabel("User");
              setFrameTrigger((c) => c + 1);
            }}
            className="rounded bg-[#282828] px-2 py-1 text-[#cfcfcf] hover:bg-[#383838]"
          >
            Frame (F)
          </button>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setGroundToFloor((v) => !v)}
            className={`rounded px-2 py-1 text-[10px] ${
              groundToFloor
                ? "bg-[#4772b3] text-white"
                : "bg-[#282828] text-[#9e9e9e] hover:bg-[#383838]"
            }`}
          >
            Ground
          </button>
          <button
            type="button"
            onClick={() => setWireframeOverlay((v) => !v)}
            className={`rounded px-2 py-1 text-[10px] ${
              wireframeOverlay
                ? "bg-[#4772b3] text-white"
                : "bg-[#282828] text-[#cfcfcf] hover:bg-[#383838]"
            }`}
          >
            Wire
          </button>
          <button
            type="button"
            onClick={() => setXrayMode((v) => !v)}
            className={`rounded px-2 py-1 text-[10px] ${
              xrayMode
                ? "bg-[#4772b3] text-white"
                : "bg-[#282828] text-[#cfcfcf] hover:bg-[#383838]"
            }`}
          >
            X-Ray
          </button>
          <button
            type="button"
            onClick={() =>
              setProjectionMode((prev) =>
                prev === "perspective" ? "orthographic" : "perspective",
              )
            }
            className={`rounded px-2 py-1 font-mono text-[10px] ${
              projectionMode === "orthographic"
                ? "bg-[#4772b3] text-white"
                : "bg-[#282828] text-[#cfcfcf] hover:bg-[#383838]"
            }`}
          >
            {projectionMode === "orthographic" ? "Ortho" : "Persp"}
          </button>
        </div>
      </header>

      <div className="relative flex-1 overflow-hidden">
        <Canvas dpr={[1, 2]} gl={{ antialias: true, powerPreference: "high-performance" }}>
          <AnnotateScene
            rootObject={rootObject}
            meshBounds={meshBounds}
            doc={doc}
            mode={mode}
            activeLandmarkId={activeLandmarkId}
            activeBoneId={activeBoneId}
            visibleLandmarkIds={visibleLandmarkIds}
            projectionMode={projectionMode}
            groundToFloor={groundToFloor}
            xrayMode={xrayMode}
            wireframeOverlay={wireframeOverlay}
            shiftHeld={shiftHeld}
            ctrlHeld={ctrlHeld}
            altHeld={altHeld}
            frameTrigger={frameTrigger}
            cameraPresetRequest={cameraPresetRequest}
            onUserOrbitStart={() => setViewLabel("User")}
            onFocusPoint={() => setViewLabel("Focus")}
            onSurfaceClick={handleSurfaceClick}
            onLandmarkDragStart={handleLandmarkDragStart}
            onLandmarkDragMove={handleLandmarkDragMove}
            onLandmarkDragEnd={handleLandmarkDragEnd}
          />
        </Canvas>

        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 shadow-[inset_0_0_90px_rgba(0,0,0,0.35)]"
        />

        {/* Blender-style top-left overlay text */}
        <div className="pointer-events-none absolute top-3 left-3.5 z-10 flex flex-col gap-1 text-[11px] drop-shadow-[0_1px_2px_rgba(0,0,0,0.9)]">
          <span className="font-medium text-[#e6e6e6]">
            {viewLabel} {projLabel}
          </span>
          <span className="font-mono text-[10px] text-[#b8b8b8]">
            Landmarks: {qaResult.landmarkCoverage} · Asymmetry:{" "}
            {qaResult.maxSymmetryErrorM.toFixed(3)} m
          </span>
          {statusMessage ? (
            <span className="pointer-events-auto mt-1 w-fit rounded border border-[#3d3d3d] bg-[#222222]/92 px-2.5 py-1 text-[11px] text-[#9ec5f8] backdrop-blur">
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
            className="absolute top-3 right-3 z-10 rounded border border-[#141414] bg-[#282828]/95 px-2.5 py-1 text-[11px] font-medium text-[#dcdcdc] shadow-lg backdrop-blur hover:bg-[#353535]"
          >
            N-Panel (N)
          </button>
        ) : (
          <aside className="absolute top-3 right-3 z-10 flex max-h-[calc(100vh-5.5rem)] w-88 flex-col gap-3 overflow-y-auto rounded-md border border-[#141414] bg-[#282828]/95 p-3.5 text-[#dcdcdc] shadow-2xl backdrop-blur">
            <div className="flex items-center justify-between gap-2 border-b border-[#1c1c1c] pb-2">
              <h1 className="truncate text-sm font-semibold text-[#f0f0f0]">{doc.assetName}</h1>
              <div className="flex items-center gap-1.5">
                <span className="rounded bg-[#1f1f1f] px-2 py-0.5 font-mono text-[10px]">
                  {qaResult.landmarkCoverage}
                </span>
                <button
                  type="button"
                  onClick={() => setPanelCollapsed(true)}
                  title="Collapse N-Panel (N)"
                  className="rounded border border-[#3d3d3d] bg-[#1f1f1f] px-2 py-0.5 text-[10px] text-[#cfcfcf] hover:bg-[#383838]"
                >
                  Hide
                </button>
              </div>
            </div>

        <div role="tablist" className="grid grid-cols-4 gap-1 rounded bg-[#1f1f1f] p-1">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={mode === tab.id}
              onClick={() => setMode(tab.id)}
              className={`rounded py-1.5 text-[11px] font-medium ${
                mode === tab.id
                  ? "bg-[#4772b3] text-white"
                  : "text-[#bdbdbd] hover:bg-[#383838]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {mode === "landmarks" ? (
          <div className="space-y-3">
            {/* Mixamo 8-Pin vs Full 22 + Live Symmetry */}
            <div className="flex items-center justify-between gap-2 rounded bg-[#1f1f1f] p-1">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => {
                    setPinPresetMode("mixamo8");
                    if (!MIXAMO_KEY_LANDMARK_IDS.includes(activeLandmarkId)) {
                      setActiveLandmarkId("chin");
                    }
                  }}
                  className={`rounded px-2 py-1 text-[10px] font-medium ${
                    pinPresetMode === "mixamo8"
                      ? "bg-[#4772b3] text-white"
                      : "text-[#bdbdbd] hover:bg-[#383838]"
                  }`}
                >
                  Mixamo 8-Pin
                </button>
                <button
                  type="button"
                  onClick={() => setPinPresetMode("all22")}
                  className={`rounded px-2 py-1 text-[10px] font-medium ${
                    pinPresetMode === "all22"
                      ? "bg-[#4772b3] text-white"
                      : "text-[#bdbdbd] hover:bg-[#383838]"
                  }`}
                >
                  All 22
                </button>
              </div>
              <label className="flex cursor-pointer items-center gap-1.5 pr-1 text-[10px] text-[#cfcfcf]">
                <input
                  type="checkbox"
                  checked={liveSymmetry}
                  onChange={(e) => setLiveSymmetry(e.target.checked)}
                  className="h-3 w-3 accent-[#4772b3]"
                />
                <span>Symmetry</span>
              </label>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                onClick={() => {
                  applyDocEdit((prev) => {
                    const nextLandmarks = mirrorLeftToRight(prev.landmarks, symmetryCenterX);
                    return {
                      ...prev,
                      landmarks: nextLandmarks,
                      joints: syncJointsFromLandmarks(nextLandmarks, prev.joints),
                    };
                  });
                  setStatusMessage("Mirrored Left → Right landmarks.");
                }}
                className="rounded border border-emerald-700/80 bg-[#1e3528] py-1 text-[10px] font-medium text-emerald-200 hover:bg-emerald-900/50"
              >
                Mirror L → R
              </button>
              <button
                type="button"
                onClick={() => {
                  applyDocEdit((prev) =>
                    deriveFullLandmarksFromKeyPins(prev, meshBounds.min, meshBounds.max),
                  );
                  setStatusMessage("Auto-fitted all 22 landmarks from placed key pins.");
                }}
                title="Expand Mixamo 8 key pins into all 22 canonical landmarks"
                className="rounded bg-[#4772b3] py-1 text-[10px] font-semibold text-white hover:bg-[#5680c2]"
              >
                Auto-Fit 22
              </button>
              <button
                type="button"
                onClick={() => {
                  applyDocEdit((prev) =>
                    seedLandmarksForBounds(prev.assetName, meshBounds.min, meshBounds.max, prev),
                  );
                  setStatusMessage("Seeded 22 landmarks fitted to mesh bounding box.");
                }}
                className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 text-[10px] text-[#cfcfcf] hover:bg-[#383838]"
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
              {CANONICAL_HUMANOID_LANDMARKS.filter((spec) =>
                visibleLandmarkIds.has(spec.id),
              ).map((spec) => {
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
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center border-4 border-dashed border-[#4772b3] bg-[#1e2c42]/45 backdrop-blur-sm">
          <p className="rounded bg-[#1d1d1d]/95 px-5 py-3 text-sm font-semibold text-[#e5e5e5] shadow-xl">
            Drop .glb, .gltf, or .obj model to annotate landmarks, joints &amp; weights
          </p>
        </div>
      ) : null}
      </div>

      {/* Bottom slim Blender Status Bar */}
      <footer className="flex h-6 w-full shrink-0 items-center justify-between border-t border-[#111111] bg-[#1d1d1d] px-3 font-mono text-[10px] text-[#9a9a9a]">
        <div className="flex items-center gap-3 overflow-hidden whitespace-nowrap">
          <span className="text-[#9ec5f8]">Drag 3D Ring: Move Pin</span>
          <span>LMB Click: Place / Paint</span>
          <span>MMB: Orbit</span>
          <span>Alt+RMB: Focus Edge</span>
          <span className="text-[#7fa7e0]">`: View Pie</span>
          <span>Ctrl+Z/Y: Undo/Redo</span>
        </div>
        <span>N: Panel</span>
      </footer>

      <ViewPieMenu
        open={viewPieOpen}
        projectionMode={projectionMode}
        onAction={handleViewPieAction}
      />
    </div>
  );
}
