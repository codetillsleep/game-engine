"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { type DragEvent, useCallback, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { InspectorPanel } from "@/components/viewport/InspectorPanel";
import {
  type CameraPresetRequest,
  type FocusTarget,
  SceneContent,
} from "@/components/viewport/SceneContent";
import { ViewportToolbar } from "@/components/viewport/ViewportToolbar";
import { getAssetDownloadUrl, triggerAssetRepair } from "@/lib/api";
import {
  applyClientSideRepair,
  type CameraPreset,
  cloneThreeObject,
  createDefaultDemoHumanoidGroup,
  createDefectiveDemoMesh,
  createStressTestMesh,
  hasIssueGeometry,
  inspectThreeObject,
  type MeshStats,
  type ProjectionMode,
  type RepairOpName,
  selectLodStrategy,
  type ShadingMode,
  type ViewportIssue,
} from "@/lib/viewport";

const SHADING_CYCLE: ShadingMode[] = [
  "shaded",
  "matcap",
  "wireframe",
  "normals",
  "uv-checker",
  "vertex-color",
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

export function ViewportWorkspace() {
  const searchParams = useSearchParams();
  const assetId = searchParams.get("assetId");

  const [sceneState, setSceneState] = useState<{
    rootObject: THREE.Object3D;
    title: string;
    meta: { format: string; fileSizeBytes: number | null };
    stats: MeshStats;
  }>(() => {
    const initialObj = createDefaultDemoHumanoidGroup();
    const initialMeta = { format: "canonical", fileSizeBytes: null };
    return {
      rootObject: initialObj,
      title: "Canonical Demo Humanoid",
      meta: initialMeta,
      stats: inspectThreeObject(initialObj, initialMeta),
    };
  });
  const { rootObject, title: assetTitle, meta, stats } = sceneState;

  const [shadingMode, setShadingMode] = useState<ShadingMode>("shaded");
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>("perspective");
  const [viewLabel, setViewLabel] = useState<string>("User");
  const [cameraPresetRequest, setCameraPresetRequest] = useState<CameraPresetRequest | null>(null);
  const [wireframeOverlay, setWireframeOverlay] = useState(false);
  const [xrayMode, setXrayMode] = useState(false);
  const [groundToFloor, setGroundToFloor] = useState(true);
  const [shiftHeld, setShiftHeld] = useState(false);
  const [showGrid, setShowGrid] = useState(true);
  const [showAxes, setShowAxes] = useState(true);
  const [showBbox, setShowBbox] = useState(true);
  const [turntable, setTurntable] = useState(false);
  const [frameTrigger, setFrameTrigger] = useState(0);
  const [fps, setFps] = useState<number | null>(null);
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [originalSnapshot, setOriginalSnapshot] = useState<{
    obj: THREE.Object3D;
    title: string;
    meta: { format: string; fileSizeBytes: number | null };
  } | null>(null);
  const [highlightedIssueCodes, setHighlightedIssueCodes] = useState<Set<string>>(() => new Set());
  const [focusTarget, setFocusTarget] = useState<FocusTarget | null>(null);
  const [selectedRepairOps, setSelectedRepairOps] = useState<Set<RepairOpName>>(
    () =>
      new Set<RepairOpName>([
        "merge_duplicates",
        "drop_degenerate",
        "split_non_manifold",
        "drop_loose_parts",
        "fill_small_holes",
        "fix_winding",
      ]),
  );
  const [repairBusy, setRepairBusy] = useState(false);
  const [repairBanner, setRepairBanner] = useState<string | null>(null);

  const lod = useMemo(
    () => selectLodStrategy(stats.triangleCount),
    [stats.triangleCount],
  );

  const triggerPreset = useCallback((preset: CameraPreset) => {
    setViewLabel(PRESET_LABELS[preset]);
    setCameraPresetRequest((prev) => ({ preset, nonce: (prev?.nonce ?? 0) + 1 }));
  }, []);

  const replaceObject = useCallback(
    (
      nextObject: THREE.Object3D,
      nextTitle: string,
      nextMeta: { format: string; fileSizeBytes: number | null },
      keepOriginalSnapshot = false,
    ) => {
      const inspected = inspectThreeObject(nextObject, nextMeta);
      setSceneState((prev) => {
        disposeObjectResources(prev.rootObject);
        return {
          rootObject: nextObject,
          title: nextTitle,
          meta: nextMeta,
          stats: inspected,
        };
      });
      if (!keepOriginalSnapshot) {
        setOriginalSnapshot((prevSnap) => {
          if (prevSnap) {
            disposeObjectResources(prevSnap.obj);
          }
          return null;
        });
        setRepairBanner(null);
      }
      setHighlightedIssueCodes(
        new Set(inspected.issues.filter((i) => hasIssueGeometry(i)).map((i) => i.code)),
      );
      setFocusTarget(null);
      setViewLabel("User");
      setSelectedRepairOps(
        new Set(
          inspected.issues
            .map((i) => i.repairOp)
            .filter((op): op is RepairOpName => Boolean(op)),
        ),
      );
      setFrameTrigger((c) => c + 1);
      setLoadError(null);
    },
    [],
  );

  const loadGlbBuffer = useCallback(
    (buffer: ArrayBuffer, filename: string, fileSizeBytes: number | null) => {
      const loader = new GLTFLoader();
      const ext = filename.toLowerCase().endsWith(".gltf") ? "gltf" : "glb";
      loader.parse(
        buffer,
        "",
        (gltf) => {
          replaceObject(gltf.scene, filename, {
            format: ext,
            fileSizeBytes,
          });
        },
        (err) => {
          const message = err instanceof Error ? err.message : "Failed to parse GLB/GLTF file.";
          setLoadError(message);
        },
      );
    },
    [replaceObject],
  );

  const handleFile = useCallback(
    async (file: File) => {
      setLoadError(null);
      const lower = file.name.toLowerCase();
      if (!lower.endsWith(".glb") && !lower.endsWith(".gltf")) {
        setLoadError("Browser local preview supports .glb and .gltf files.");
        return;
      }
      const buffer = await file.arrayBuffer();
      loadGlbBuffer(buffer, file.name, file.size);
    },
    [loadGlbBuffer],
  );

  // Load remote signed asset if ?assetId= is passed
  useEffect(() => {
    if (!assetId) return;
    let cancelled = false;
    async function fetchRemoteAsset(id: string) {
      const token = window.sessionStorage.getItem("ai3d_access_token") ?? "";
      const orgId = window.sessionStorage.getItem("ai3d_org_id") ?? "";
      if (!token || !orgId) {
        if (!cancelled) {
          setLoadError("Sign in to load remote assets by ID.");
        }
        return;
      }
      try {
        const signed = await getAssetDownloadUrl(token, orgId, id);
        const res = await fetch(signed.url);
        if (!res.ok) {
          throw new Error(`Download failed (${res.status})`);
        }
        const buf = await res.arrayBuffer();
        if (!cancelled) {
          loadGlbBuffer(buf, signed.filename, signed.size_bytes);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : "Failed to load asset.");
        }
      }
    }
    void fetchRemoteAsset(assetId);
    return () => {
      cancelled = true;
    };
  }, [assetId, loadGlbBuffer]);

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
        setInspectorCollapsed((v) => !v);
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
        } else if (!event.ctrlKey && !event.metaKey) {
          setShadingMode((prev) => {
            const idx = SHADING_CYCLE.indexOf(prev);
            return SHADING_CYCLE[(idx + 1) % SHADING_CYCLE.length] ?? "shaded";
          });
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

  const handleToggleIssueHighlight = useCallback((code: string) => {
    setHighlightedIssueCodes((prev) => {
      const next = new Set(prev);
      if (next.has(code)) next.delete(code);
      else next.add(code);
      return next;
    });
  }, []);

  const handleToggleRepairOp = useCallback((op: RepairOpName) => {
    setSelectedRepairOps((prev) => {
      const next = new Set(prev);
      if (next.has(op)) next.delete(op);
      else next.add(op);
      return next;
    });
  }, []);

  const handleAutoFix = useCallback(async () => {
    const ops = Array.from(selectedRepairOps);
    if (ops.length === 0) return;

    setRepairBusy(true);
    setLoadError(null);
    try {
      const token =
        typeof window !== "undefined"
          ? window.sessionStorage.getItem("ai3d_access_token") ?? ""
          : "";
      const orgId =
        typeof window !== "undefined" ? window.sessionStorage.getItem("ai3d_org_id") ?? "" : "";

      let serverMsg: string | null = null;
      if (assetId && token && orgId) {
        const res = await triggerAssetRepair(token, orgId, assetId, { operations: ops });
        serverMsg = `Created v${res.target_version_number} (job ${res.job_id.slice(0, 8)}…) + client preview updated.`;
      }

      if (!originalSnapshot) {
        setOriginalSnapshot({
          obj: cloneThreeObject(rootObject),
          title: assetTitle,
          meta,
        });
      }
      const { repairedRoot, changes } = applyClientSideRepair(rootObject, ops);
      replaceObject(repairedRoot, `${assetTitle} (Repaired)`, meta, true);
      setRepairBanner(
        serverMsg ??
          (changes.length > 0 ? changes.join(" ") : "Mesh normalized (non-destructive copy)."),
      );
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Auto-fix failed.");
    } finally {
      setRepairBusy(false);
    }
  }, [assetId, assetTitle, meta, originalSnapshot, replaceObject, rootObject, selectedRepairOps]);

  const handleRestoreOriginal = useCallback(() => {
    if (!originalSnapshot) return;
    const restored = cloneThreeObject(originalSnapshot.obj);
    replaceObject(restored, originalSnapshot.title, originalSnapshot.meta);
  }, [originalSnapshot, replaceObject]);

  const handleFocusIssue = useCallback((issue: ViewportIssue) => {
    if (!issue.focusCenter) return;
    setHighlightedIssueCodes((prev) => {
      const next = new Set(prev);
      next.add(issue.code);
      return next;
    });
    setViewLabel("Focus");
    setFocusTarget((prev) => ({
      center: issue.focusCenter as [number, number, number],
      radius: issue.focusRadius ?? 0.08,
      nonce: (prev?.nonce ?? 0) + 1,
    }));
  }, []);

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files[0];
    if (file) {
      void handleFile(file);
    }
  }

  const projLabel = projectionMode === "orthographic" ? "Ortho" : "Persp";

  return (
    <div
      className="relative h-screen w-screen overflow-hidden bg-[#2f3136] select-none"
      onMouseDown={(e) => {
        // Block Windows/Linux browser middle-click autoscroll icon so MMB orbits like Blender.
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
      <Canvas dpr={lod.adaptiveDpr} gl={{ antialias: true, powerPreference: "high-performance" }}>
        <SceneContent
          rootObject={rootObject}
          stats={stats}
          shadingMode={shadingMode}
          projectionMode={projectionMode}
          groundToFloor={groundToFloor}
          showGrid={showGrid}
          showAxes={showAxes}
          showBbox={showBbox}
          turntable={turntable}
          wireframeOverlay={wireframeOverlay}
          xrayMode={xrayMode}
          shiftHeld={shiftHeld}
          frameTrigger={frameTrigger}
          cameraPresetRequest={cameraPresetRequest}
          highlightedIssueCodes={highlightedIssueCodes}
          focusTarget={focusTarget}
          onFpsSample={setFps}
          onUserOrbitStart={() => setViewLabel("User")}
        />
      </Canvas>

      {/* Top-left Blender-style viewport header & quick axis presets */}
      <div className="pointer-events-none absolute top-4 left-4 flex flex-col gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-2.5 rounded-xl border border-neutral-700/80 bg-neutral-900/85 px-3 py-2 backdrop-blur">
          <Link
            href="/projects"
            className="text-xs font-medium text-neutral-300 hover:text-white"
          >
            ← Projects
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <Link
            href="/annotate"
            className="text-xs font-medium text-neutral-300 hover:text-white"
          >
            Annotate
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-700" />
          <span className="font-mono text-xs font-semibold text-neutral-100">
            {viewLabel} {projLabel}
          </span>
          {showBbox ? (
            <span className="rounded bg-neutral-800 px-2 py-0.5 font-mono text-[11px] text-amber-300">
              {stats.dimensions[0].toFixed(2)}m × {stats.dimensions[1].toFixed(2)}m ×{" "}
              {stats.dimensions[2].toFixed(2)}m
            </span>
          ) : null}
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
          </div>
        </div>

        {loadError ? (
          <div
            role="alert"
            className="pointer-events-auto max-w-md rounded-lg border border-red-800 bg-red-950/90 px-3 py-2 text-xs text-red-200"
          >
            {loadError}
          </div>
        ) : null}
      </div>

      {/* Right contextual inspector (Blender N-Panel) */}
      <div className="absolute top-4 right-4 z-10">
        <InspectorPanel
          assetTitle={assetTitle}
          stats={stats}
          lod={lod}
          fps={fps}
          groundToFloor={groundToFloor}
          collapsed={inspectorCollapsed}
          onToggleCollapsed={() => setInspectorCollapsed((v) => !v)}
          highlightedIssueCodes={highlightedIssueCodes}
          onToggleIssueHighlight={handleToggleIssueHighlight}
          xrayDefects={xrayMode}
          onToggleXrayDefects={() => setXrayMode((v) => !v)}
          onFocusIssue={handleFocusIssue}
          selectedRepairOps={selectedRepairOps}
          onToggleRepairOp={handleToggleRepairOp}
          onAutoFix={() => {
            void handleAutoFix();
          }}
          repairBusy={repairBusy}
          canRestoreOriginal={originalSnapshot !== null}
          onRestoreOriginal={handleRestoreOriginal}
          repairBanner={repairBanner}
        />
      </div>

      {/* Bottom floating contextual toolbars */}
      <div className="pointer-events-none absolute right-4 bottom-4 left-4 z-10 flex justify-center">
        <ViewportToolbar
          shadingMode={shadingMode}
          onShadingModeChange={setShadingMode}
          projectionMode={projectionMode}
          onToggleProjection={() =>
            setProjectionMode((prev) => (prev === "perspective" ? "orthographic" : "perspective"))
          }
          wireframeOverlay={wireframeOverlay}
          onToggleWireframeOverlay={() => setWireframeOverlay((v) => !v)}
          xrayMode={xrayMode}
          onToggleXrayMode={() => setXrayMode((v) => !v)}
          groundToFloor={groundToFloor}
          onToggleGroundToFloor={() => setGroundToFloor((v) => !v)}
          showGrid={showGrid}
          onToggleGrid={() => setShowGrid((v) => !v)}
          showAxes={showAxes}
          onToggleAxes={() => setShowAxes((v) => !v)}
          showBbox={showBbox}
          onToggleBbox={() => setShowBbox((v) => !v)}
          turntable={turntable}
          onToggleTurntable={() => setTurntable((v) => !v)}
          onAutoFrame={() => {
            setViewLabel("User");
            setFrameTrigger((c) => c + 1);
          }}
          onResetDemo={() =>
            replaceObject(createDefaultDemoHumanoidGroup(), "Canonical Demo Humanoid", {
              format: "canonical",
              fileSizeBytes: null,
            })
          }
          onLoadDefectDemo={() =>
            replaceObject(createDefectiveDemoMesh(), "Defective Demo Mesh", {
              format: "defect-demo",
              fileSizeBytes: null,
            })
          }
          onRunStressTest={() =>
            replaceObject(createStressTestMesh(1_000_000), "1M Triangle Stress Mesh", {
              format: "benchmark",
              fileSizeBytes: null,
            })
          }
          onFileSelected={(file) => {
            void handleFile(file);
          }}
        />
      </div>

      {dragActive ? (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center border-4 border-dashed border-sky-400 bg-sky-950/40 backdrop-blur-sm">
          <p className="rounded-lg bg-neutral-950/90 px-5 py-3 text-sm font-semibold text-sky-200">
            Drop .glb or .gltf model to inspect in 3D
          </p>
        </div>
      ) : null}
    </div>
  );
}
