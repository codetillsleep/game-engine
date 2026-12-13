"use client";

import { Canvas } from "@react-three/fiber";
import { useSearchParams } from "next/navigation";
import { type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { InspectorPanel } from "@/components/viewport/InspectorPanel";
import {
  type CameraPresetRequest,
  type FocusTarget,
  SceneContent,
} from "@/components/viewport/SceneContent";
import { ViewPieMenu } from "@/components/viewport/ViewPieMenu";
import { ViewportStatusBar, ViewportToolbar } from "@/components/viewport/ViewportToolbar";
import {
  clearActiveModel,
  loadActiveModelAsync,
  setActiveModel,
  updateActiveModelObject,
} from "@/lib/activeModelStore";
import {
  type AssetClassificationOut,
  type AssetClassName,
  getAssetClassification,
  getAssetDownloadUrl,
  overrideAssetClassification,
  triggerAssetRepair,
} from "@/lib/api";
import {
  applyClientSideRepair,
  buildExportFilename,
  type CameraPreset,
  centerObjectXZ,
  cloneThreeObject,
  computeMeshIntelligence,
  createDefaultDemoHumanoidGroup,
  createDefectiveDemoMesh,
  createStressTestMesh,
  type ExportFormat,
  exportThreeObjectToGlb,
  exportThreeObjectToObj,
  hasIssueGeometry,
  inspectThreeObject,
  type MeshStats,
  type NativeFaceCounts,
  parseLocalModelBuffer,
  type ProjectionMode,
  type RepairOpName,
  resolveViewPieKey,
  rotateObject90,
  selectLodStrategy,
  type ShadingMode,
  type ViewPieAction,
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
    meta: { format: string; fileSizeBytes: number | null; nativeFaceCounts?: NativeFaceCounts | null };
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
  const latestRootRef = useRef<THREE.Object3D>(rootObject);
  latestRootRef.current = rootObject;

  useEffect(() => {
    return () => {
      disposeObjectResources(latestRootRef.current);
    };
  }, []);

  const [shadingMode, setShadingMode] = useState<ShadingMode>("shaded");
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>("perspective");
  const [viewLabel, setViewLabel] = useState<string>("User");
  const [cameraPresetRequest, setCameraPresetRequest] = useState<CameraPresetRequest | null>(null);
  const [wireframeOverlay, setWireframeOverlay] = useState(false);
  const [xrayMode, setXrayMode] = useState(false);
  const [groundToFloor, setGroundToFloor] = useState(true);
  const [shiftHeld, setShiftHeld] = useState(false);
  const [ctrlHeld, setCtrlHeld] = useState(false);
  const [altHeld, setAltHeld] = useState(false);
  const [viewPieOpen, setViewPieOpen] = useState(false);
  const backtickHeldRef = useRef(false);
  const viewPieOpenRef = useRef(false);
  viewPieOpenRef.current = viewPieOpen;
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
    meta: { format: string; fileSizeBytes: number | null; nativeFaceCounts?: NativeFaceCounts | null };
    stats: MeshStats;
  } | null>(null);
  const [compareOriginal, setCompareOriginal] = useState(false);
  const [remoteClassification, setRemoteClassification] = useState<AssetClassificationOut | null>(
    null,
  );
  const [highlightedIssueCodes, setHighlightedIssueCodes] = useState<Set<string>>(() => new Set());
  const [focusTarget, setFocusTarget] = useState<FocusTarget | null>(null);
  const [activeHotspotIndices, setActiveHotspotIndices] = useState<Record<string, number>>({});
  const [selectedRepairOps, setSelectedRepairOps] = useState<Set<RepairOpName>>(
    () =>
      new Set<RepairOpName>([
        "merge_duplicates",
        "drop_degenerate",
        "stitch_t_junctions",
        "split_non_manifold",
        "drop_loose_parts",
        "fill_small_holes",
        "fix_winding",
      ]),
  );
  const [repairBusy, setRepairBusy] = useState(false);
  const [repairBanner, setRepairBanner] = useState<string | null>(null);
  const [exportBusy, setExportBusy] = useState(false);

  const displayRoot =
    compareOriginal && originalSnapshot ? originalSnapshot.obj : rootObject;
  const displayStats =
    compareOriginal && originalSnapshot ? originalSnapshot.stats : stats;
  const displayTitle =
    compareOriginal && originalSnapshot ? `${originalSnapshot.title} (Original)` : assetTitle;

  const lod = useMemo(
    () => selectLodStrategy(displayStats.triangleCount),
    [displayStats.triangleCount],
  );
  const intelligence = useMemo(
    () => computeMeshIntelligence(displayRoot, displayStats),
    [displayRoot, displayStats],
  );

  const triggerPreset = useCallback((preset: CameraPreset) => {
    setViewLabel(PRESET_LABELS[preset]);
    setCameraPresetRequest((prev) => ({ preset, nonce: (prev?.nonce ?? 0) + 1 }));
  }, []);

  const replaceObject = useCallback(
    (
      nextObject: THREE.Object3D,
      nextTitle: string,
      nextMeta: {
        format: string;
        fileSizeBytes: number | null;
        nativeFaceCounts?: NativeFaceCounts | null;
      },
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
        setCompareOriginal(false);
        setRepairBanner(null);
      } else {
        setCompareOriginal(false);
      }
      setHighlightedIssueCodes(
        new Set(inspected.issues.filter((i) => hasIssueGeometry(i)).map((i) => i.code)),
      );
      setFocusTarget(null);
      setActiveHotspotIndices({});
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

  const loadBufferAndPersist = useCallback(
    async (
      buffer: ArrayBuffer,
      filename: string,
      fileSizeBytes: number | null,
      persistToStore = true,
    ) => {
      try {
        const parsed = await parseLocalModelBuffer(buffer, filename);
        if (persistToStore) {
          setActiveModel({
            filename,
            format: parsed.format,
            fileSizeBytes,
            buffer,
            nativeFaceCounts: parsed.nativeFaceCounts,
            cachedObject: parsed.root,
            updatedAt: Date.now(),
          });
        }
        replaceObject(parsed.root, filename, {
          format: parsed.format,
          fileSizeBytes,
          nativeFaceCounts: parsed.nativeFaceCounts ?? null,
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to parse 3D model file.";
        setLoadError(message);
      }
    },
    [replaceObject],
  );

  const handleFile = useCallback(
    async (file: File) => {
      setLoadError(null);
      const lower = file.name.toLowerCase();
      if (!lower.endsWith(".glb") && !lower.endsWith(".gltf") && !lower.endsWith(".obj")) {
        setLoadError("Supported local formats: .glb, .gltf, and .obj.");
        return;
      }
      const buffer = await file.arrayBuffer();
      await loadBufferAndPersist(buffer, file.name, file.size, true);
    },
    [loadBufferAndPersist],
  );

  // Restore last uploaded/repaired model across /viewer <-> /annotate navigation and reloads
  useEffect(() => {
    if (assetId) return;
    let cancelled = false;
    async function restoreActive() {
      const record = await loadActiveModelAsync();
      if (cancelled || !record) return;
      if (record.cachedObject) {
        replaceObject(record.cachedObject, record.filename, {
          format: record.format,
          fileSizeBytes: record.fileSizeBytes,
          nativeFaceCounts: record.nativeFaceCounts ?? null,
        });
      } else {
        await loadBufferAndPersist(
          record.buffer,
          record.filename,
          record.fileSizeBytes,
          false,
        );
      }
    }
    void restoreActive();
    return () => {
      cancelled = true;
    };
  }, [assetId, loadBufferAndPersist, replaceObject]);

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
          await loadBufferAndPersist(buf, signed.filename, signed.size_bytes, true);
        }
        try {
          const cls = await getAssetClassification(token, orgId, id);
          if (!cancelled) {
            setRemoteClassification(cls);
          }
        } catch {
          // Optional Phase 2 classification may not exist yet on un-inferred assets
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
  }, [assetId, loadBufferAndPersist]);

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
  }, [handleViewPieAction, triggerPreset]);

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
        const snapObj = cloneThreeObject(rootObject);
        setOriginalSnapshot({
          obj: snapObj,
          title: assetTitle,
          meta,
          stats,
        });
      }
      const { repairedRoot, changes } = applyClientSideRepair(rootObject, ops);
      const nextTitle = assetTitle.endsWith("(Repaired)")
        ? assetTitle
        : `${assetTitle} (Repaired)`;
      replaceObject(
        repairedRoot,
        nextTitle,
        { format: meta.format, fileSizeBytes: meta.fileSizeBytes, nativeFaceCounts: null },
        true,
      );
      updateActiveModelObject(repairedRoot, nextTitle, true);
      setRepairBanner(
        serverMsg ??
          (changes.length > 0 ? changes.join(" ") : "Mesh normalized (non-destructive copy)."),
      );
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Auto-fix failed.");
    } finally {
      setRepairBusy(false);
    }
  }, [assetId, assetTitle, meta, originalSnapshot, replaceObject, rootObject, selectedRepairOps, stats]);

  const handleRestoreOriginal = useCallback(() => {
    if (!originalSnapshot) return;
    const restored = cloneThreeObject(originalSnapshot.obj);
    replaceObject(restored, originalSnapshot.title, originalSnapshot.meta);
    updateActiveModelObject(restored, originalSnapshot.title, false);
  }, [originalSnapshot, replaceObject]);

  const handleRotateAxis = useCallback(
    (axis: "x" | "y" | "z", quarterTurns: 1 | -1 | 2) => {
      if (!originalSnapshot) {
        setOriginalSnapshot({
          obj: cloneThreeObject(rootObject),
          title: assetTitle,
          meta,
          stats,
        });
      }
      const rotated = rotateObject90(rootObject, axis, quarterTurns);
      replaceObject(rotated, assetTitle, meta, true);
      updateActiveModelObject(rotated, assetTitle, true);
      setRepairBanner(`Rotated ${quarterTurns * 90}° around ${axis.toUpperCase()} axis (baked).`);
    },
    [assetTitle, meta, originalSnapshot, replaceObject, rootObject, stats],
  );

  const handleCenterXZ = useCallback(() => {
    if (!originalSnapshot) {
      setOriginalSnapshot({
        obj: cloneThreeObject(rootObject),
        title: assetTitle,
        meta,
        stats,
      });
    }
    const centered = centerObjectXZ(rootObject);
    replaceObject(centered, assetTitle, meta, true);
    updateActiveModelObject(centered, assetTitle, true);
    setRepairBanner("Centered mesh onto X/Z origin (baked).");
  }, [assetTitle, meta, originalSnapshot, replaceObject, rootObject, stats]);

  const handleOverrideClass = useCallback(
    async (cls: AssetClassName) => {
      if (!assetId) return;
      const token = window.sessionStorage.getItem("ai3d_access_token") ?? "";
      const orgId = window.sessionStorage.getItem("ai3d_org_id") ?? "";
      if (!token || !orgId) return;
      try {
        const updated = await overrideAssetClassification(token, orgId, assetId, {
          classification: cls,
        });
        setRemoteClassification(updated);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Failed to override classification.");
      }
    },
    [assetId],
  );

  const handleFocusIssue = useCallback(
    (issue: ViewportIssue, stepDelta = 0) => {
      const hotspots = issue.hotspots ?? [];
      let nextCenter = issue.focusCenter;
      let nextRadius = issue.focusRadius ?? 0.08;

      if (hotspots.length > 0) {
        const current = activeHotspotIndices[issue.code];
        const nextIdx =
          current === undefined && stepDelta === 0
            ? 0
            : (((current ?? 0) + stepDelta) % hotspots.length + hotspots.length) %
              hotspots.length;
        const spot = hotspots[nextIdx];
        if (spot) {
          nextCenter = spot.center;
          nextRadius = spot.radius;
        }
        setActiveHotspotIndices((prev) => ({ ...prev, [issue.code]: nextIdx }));
      }

      if (!nextCenter) return;
      setHighlightedIssueCodes((prev) => {
        const next = new Set(prev);
        next.add(issue.code);
        return next;
      });
      setViewLabel("Focus");
      setFocusTarget((prev) => ({
        center: nextCenter as [number, number, number],
        radius: nextRadius,
        nonce: (prev?.nonce ?? 0) + 1,
      }));
    },
    [activeHotspotIndices],
  );

  const handleExportMesh = useCallback(
    async (format: ExportFormat) => {
      setExportBusy(true);
      setLoadError(null);
      try {
        const filename = buildExportFilename(assetTitle, format);
        const blob =
          format === "glb"
            ? new Blob([await exportThreeObjectToGlb(rootObject)], {
                type: "model/gltf-binary",
              })
            : new Blob([exportThreeObjectToObj(rootObject)], {
                type: "text/plain;charset=utf-8",
              });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.click();
        URL.revokeObjectURL(url);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Failed to export mesh.");
      } finally {
        setExportBusy(false);
      }
    },
    [assetTitle, rootObject],
  );

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files[0];
    if (file) {
      void handleFile(file);
    }
  }

  const projLabel = projectionMode === "orthographic" ? "Orthographic" : "Perspective";

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden bg-[#2b2b2b] select-none"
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
      {/* Top slim Blender 4.x Editor Header */}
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
        onOpenViewPie={() => setViewPieOpen(true)}
        onAutoFrame={() => {
          setViewLabel("User");
          setFrameTrigger((c) => c + 1);
        }}
        onResetDemo={() => {
          clearActiveModel();
          replaceObject(createDefaultDemoHumanoidGroup(), "Canonical Demo Humanoid", {
            format: "canonical",
            fileSizeBytes: null,
          });
        }}
        onLoadDefectDemo={() => {
          clearActiveModel();
          replaceObject(createDefectiveDemoMesh(), "Defective Demo Mesh", {
            format: "defect-demo",
            fileSizeBytes: null,
          });
        }}
        onRunStressTest={() => {
          clearActiveModel();
          replaceObject(createStressTestMesh(1_000_000), "1M Triangle Stress Mesh", {
            format: "benchmark",
            fileSizeBytes: null,
          });
        }}
        onFileSelected={(file) => {
          void handleFile(file);
        }}
        exportBusy={exportBusy}
        onExportMesh={(format) => {
          void handleExportMesh(format);
        }}
      />

      {/* Main 3D Viewport Area */}
      <div className="relative flex-1 overflow-hidden">
        <Canvas dpr={lod.adaptiveDpr} gl={{ antialias: true, powerPreference: "high-performance" }}>
          <SceneContent
            rootObject={displayRoot}
            stats={displayStats}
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
            ctrlHeld={ctrlHeld}
            altHeld={altHeld}
            frameTrigger={frameTrigger}
            cameraPresetRequest={cameraPresetRequest}
            highlightedIssueCodes={highlightedIssueCodes}
            focusTarget={focusTarget}
            onFpsSample={setFps}
            onUserOrbitStart={() => setViewLabel("User")}
            onFocusPoint={() => setViewLabel("Focus")}
          />
        </Canvas>

        {/* Subtle Blender edge vignette */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 shadow-[inset_0_0_90px_rgba(0,0,0,0.35)]"
        />

        {compareOriginal && originalSnapshot ? (
          <div className="pointer-events-auto absolute top-3 left-1/2 z-10 flex -translate-x-1/2 items-center gap-2 rounded border border-amber-600/80 bg-[#222222]/95 px-3 py-1 text-[11px] text-amber-200 shadow-lg">
            <span>Showing Original Snapshot</span>
            <button
              type="button"
              onClick={() => setCompareOriginal(false)}
              className="rounded bg-[#4772b3] px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-[#5680c2]"
            >
              Show Modified
            </button>
          </div>
        ) : null}

        {/* Classic Blender top-left translucent viewport text overlay */}
        <div className="pointer-events-none absolute top-3 left-3.5 z-10 flex flex-col gap-0.5 text-[11px] drop-shadow-[0_1px_2px_rgba(0,0,0,0.9)]">
          <div className="flex items-center gap-2 font-medium text-[#e6e6e6]">
            <span>
              {viewLabel} {projLabel}
            </span>
          </div>
          <span className="font-mono text-[10px] text-[#b8b8b8]">
            Tris:{" "}
            {(displayStats.nativeFaceCounts
              ? displayStats.nativeFaceCounts.triangles
              : displayStats.triangleCount
            ).toLocaleString()}{" "}
            | Quads: {displayStats.quadCount.toLocaleString()} | Edges:{" "}
            {displayStats.edgeCount.toLocaleString()} | Verts:{" "}
            {displayStats.vertexCount.toLocaleString()} | {displayStats.dimensions[0].toFixed(2)} ×{" "}
            {displayStats.dimensions[1].toFixed(2)} × {displayStats.dimensions[2].toFixed(2)} m
          </span>
          {loadError ? (
            <div
              role="alert"
              className="pointer-events-auto mt-1.5 max-w-md rounded border border-red-800 bg-red-950/90 px-3 py-1.5 text-xs text-red-200"
            >
              {loadError}
            </div>
          ) : null}
        </div>

        {/* Right contextual inspector (Blender N-Panel) */}
        <div className="absolute top-3 right-3 z-10">
          <InspectorPanel
            assetTitle={displayTitle}
            stats={displayStats}
            lod={lod}
            intelligence={intelligence}
            remoteClassification={remoteClassification}
            onOverrideClass={assetId ? (cls) => void handleOverrideClass(cls) : undefined}
            fps={fps}
            groundToFloor={groundToFloor}
            collapsed={inspectorCollapsed}
            onToggleCollapsed={() => setInspectorCollapsed((v) => !v)}
            highlightedIssueCodes={highlightedIssueCodes}
            onToggleIssueHighlight={handleToggleIssueHighlight}
            xrayDefects={xrayMode}
            onToggleXrayDefects={() => setXrayMode((v) => !v)}
            activeHotspotIndices={activeHotspotIndices}
            onFocusIssue={handleFocusIssue}
            onRotateAxis={handleRotateAxis}
            onCenterXZ={handleCenterXZ}
            compareOriginal={compareOriginal}
            onToggleCompareOriginal={() => setCompareOriginal((v) => !v)}
            selectedRepairOps={selectedRepairOps}
            onToggleRepairOp={handleToggleRepairOp}
            onAutoFix={() => {
              void handleAutoFix();
            }}
            repairBusy={repairBusy}
            canRestoreOriginal={originalSnapshot !== null}
            originalScore={originalSnapshot?.stats.rigReadiness.score ?? null}
            onRestoreOriginal={handleRestoreOriginal}
            repairBanner={repairBanner}
          />
        </div>

        {dragActive ? (
          <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center border-4 border-dashed border-[#4772b3] bg-[#1e2c42]/45 backdrop-blur-sm">
            <p className="rounded bg-[#1d1d1d]/95 px-5 py-3 text-sm font-semibold text-[#e5e5e5] shadow-xl">
              Drop .glb, .gltf, or .obj model to inspect in 3D
            </p>
          </div>
        ) : null}
      </div>

      {/* Bottom slim Blender Status Bar */}
      <ViewportStatusBar fps={fps} />

      {/* Backtick (`) Blender View Pie Menu */}
      <ViewPieMenu
        open={viewPieOpen}
        projectionMode={projectionMode}
        onAction={handleViewPieAction}
      />
    </div>
  );
}
