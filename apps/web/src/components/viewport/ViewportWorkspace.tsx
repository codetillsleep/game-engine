"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { type DragEvent, useCallback, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { InspectorPanel } from "@/components/viewport/InspectorPanel";
import { type FocusTarget, SceneContent } from "@/components/viewport/SceneContent";
import { ViewportToolbar } from "@/components/viewport/ViewportToolbar";
import { getAssetDownloadUrl, triggerAssetRepair } from "@/lib/api";
import {
  applyClientSideRepair,
  cloneThreeObject,
  createDefaultDemoHumanoidGroup,
  createDefectiveDemoMesh,
  createStressTestMesh,
  hasIssueGeometry,
  inspectThreeObject,
  type MeshStats,
  type RepairOpName,
  selectLodStrategy,
  type ShadingMode,
  type ViewportIssue,
} from "@/lib/viewport";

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

  const [assetTitle, setAssetTitle] = useState("Canonical Demo Humanoid");
  const [rootObject, setRootObject] = useState<THREE.Object3D>(() =>
    createDefaultDemoHumanoidGroup(),
  );
  const [meta, setMeta] = useState<{ format: string; fileSizeBytes: number | null }>({
    format: "canonical",
    fileSizeBytes: null,
  });

  const [shadingMode, setShadingMode] = useState<ShadingMode>("shaded");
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
  const [xrayDefects, setXrayDefects] = useState(false);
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

  const stats: MeshStats = useMemo(
    () => inspectThreeObject(rootObject, meta),
    [meta, rootObject],
  );
  const lod = useMemo(
    () => selectLodStrategy(stats.triangleCount),
    [stats.triangleCount],
  );

  const replaceObject = useCallback(
    (
      nextObject: THREE.Object3D,
      nextTitle: string,
      nextMeta: { format: string; fileSizeBytes: number | null },
      keepOriginalSnapshot = false,
    ) => {
      setRootObject((prev) => {
        disposeObjectResources(prev);
        return nextObject;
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
      const inspected = inspectThreeObject(nextObject, nextMeta);
      setHighlightedIssueCodes(
        new Set(inspected.issues.filter((i) => hasIssueGeometry(i)).map((i) => i.code)),
      );
      setFocusTarget(null);
      setSelectedRepairOps(
        new Set(
          inspected.issues
            .map((i) => i.repairOp)
            .filter((op): op is RepairOpName => Boolean(op)),
        ),
      );
      setAssetTitle(nextTitle);
      setMeta(nextMeta);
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

  // Keyboard shortcut: F -> auto-frame
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (event.key.toLowerCase() === "f") {
        setFrameTrigger((c) => c + 1);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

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

  return (
    <div
      className="relative h-screen w-screen overflow-hidden bg-neutral-950 select-none"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
    >
      <Canvas
        dpr={lod.adaptiveDpr}
        camera={{ fov: 45, near: 0.01, far: 200, position: [2.2, 1.8, 2.8] }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <SceneContent
          rootObject={rootObject}
          stats={stats}
          shadingMode={shadingMode}
          showGrid={showGrid}
          showAxes={showAxes}
          showBbox={showBbox}
          turntable={turntable}
          frameTrigger={frameTrigger}
          highlightedIssueCodes={highlightedIssueCodes}
          xrayDefects={xrayDefects}
          focusTarget={focusTarget}
          onFpsSample={setFps}
        />
      </Canvas>

      {/* Top-left workspace header & bbox dimensions badge */}
      <div className="pointer-events-none absolute top-4 left-4 flex flex-col gap-2">
        <div className="pointer-events-auto flex items-center gap-3 rounded-xl border border-neutral-800 bg-neutral-950/85 px-3 py-2 backdrop-blur">
          <Link
            href="/projects"
            className="text-xs font-medium text-neutral-300 hover:text-white"
          >
            ← Projects
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-800" />
          <Link
            href="/annotate"
            className="text-xs font-medium text-neutral-300 hover:text-white"
          >
            Annotate
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-800" />
          <span className="text-xs font-semibold text-neutral-100">3D Viewport</span>
          {showBbox ? (
            <span className="rounded bg-sky-950/80 px-2 py-0.5 font-mono text-[11px] text-sky-200">
              {stats.dimensions[0].toFixed(2)}m × {stats.dimensions[1].toFixed(2)}m ×{" "}
              {stats.dimensions[2].toFixed(2)}m
            </span>
          ) : null}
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

      {/* Right contextual inspector panel */}
      <div className="absolute top-4 right-4 z-10">
        <InspectorPanel
          assetTitle={assetTitle}
          stats={stats}
          lod={lod}
          fps={fps}
          collapsed={inspectorCollapsed}
          onToggleCollapsed={() => setInspectorCollapsed((v) => !v)}
          highlightedIssueCodes={highlightedIssueCodes}
          onToggleIssueHighlight={handleToggleIssueHighlight}
          xrayDefects={xrayDefects}
          onToggleXrayDefects={() => setXrayDefects((v) => !v)}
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
          showGrid={showGrid}
          onToggleGrid={() => setShowGrid((v) => !v)}
          showAxes={showAxes}
          onToggleAxes={() => setShowAxes((v) => !v)}
          showBbox={showBbox}
          onToggleBbox={() => setShowBbox((v) => !v)}
          turntable={turntable}
          onToggleTurntable={() => setTurntable((v) => !v)}
          onAutoFrame={() => setFrameTrigger((c) => c + 1)}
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
