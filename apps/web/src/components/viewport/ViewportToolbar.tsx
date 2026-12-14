"use client";

import Link from "next/link";
import { type ChangeEvent, useEffect, useRef, useState } from "react";
import type { ExportFormat, ProjectionMode, ShadingMode } from "@/lib/viewport";

const SHADING_MODES: Array<{ id: ShadingMode; label: string; shortLabel: string }> = [
  { id: "wireframe", label: "Wireframe", shortLabel: "Wire" },
  { id: "shaded", label: "Shaded / Solid", shortLabel: "Solid" },
  { id: "matcap", label: "Matcap", shortLabel: "Matcap" },
  { id: "normals", label: "Normals", shortLabel: "Normals" },
  { id: "uv-checker", label: "UV Checker", shortLabel: "UV" },
  { id: "vertex-color", label: "Vertex Color", shortLabel: "VCol" },
];

interface ViewportToolbarProps {
  shadingMode: ShadingMode;
  onShadingModeChange: (mode: ShadingMode) => void;
  projectionMode: ProjectionMode;
  onToggleProjection: () => void;
  wireframeOverlay: boolean;
  onToggleWireframeOverlay: () => void;
  xrayMode: boolean;
  onToggleXrayMode: () => void;
  groundToFloor: boolean;
  onToggleGroundToFloor: () => void;
  showGrid: boolean;
  onToggleGrid: () => void;
  showAxes: boolean;
  onToggleAxes: () => void;
  showBbox: boolean;
  onToggleBbox: () => void;
  turntable: boolean;
  onToggleTurntable: () => void;
  onOpenViewPie: () => void;
  onAutoFrame: () => void;
  onResetDemo: () => void;
  onLoadDefectDemo: () => void;
  onRunStressTest: () => void;
  onFileSelected: (file: File) => void;
  exportBusy: boolean;
  onExportMesh: (format: ExportFormat) => void;
}

export function ViewportToolbar({
  shadingMode,
  onShadingModeChange,
  projectionMode,
  onToggleProjection,
  wireframeOverlay,
  onToggleWireframeOverlay,
  xrayMode,
  onToggleXrayMode,
  groundToFloor,
  onToggleGroundToFloor,
  showGrid,
  onToggleGrid,
  showAxes,
  onToggleAxes,
  showBbox,
  onToggleBbox,
  turntable,
  onToggleTurntable,
  onOpenViewPie,
  onAutoFrame,
  onResetDemo,
  onLoadDefectDemo,
  onRunStressTest,
  onFileSelected,
  exportBusy,
  onExportMesh,
}: ViewportToolbarProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!exportOpen) return;
    function onPointerDown(event: MouseEvent) {
      if (exportMenuRef.current && !exportMenuRef.current.contains(event.target as Node)) {
        setExportOpen(false);
      }
    }
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [exportOpen]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    event.target.value = "";
  }

  return (
    <header className="relative z-20 flex h-9 w-full shrink-0 items-center justify-between gap-2 border-b border-[#111111] bg-[#1d1d1d] px-2.5 text-[11px] text-[#dcdcdc]">
      {/* Left Blender editor header cluster */}
      <div className="flex items-center gap-1.5">
        <div className="flex items-center gap-1 rounded bg-[#282828] px-1.5 py-0.5">
          <Link href="/projects" className="px-1.5 py-0.5 text-[#bdbdbd] hover:text-white">
            Projects
          </Link>
          <span aria-hidden="true" className="text-[#4a4a4a]">
            /
          </span>
          <span className="px-1 font-semibold text-[#e5e5e5]">3D Viewport</span>
          <span aria-hidden="true" className="text-[#4a4a4a]">
            /
          </span>
          <Link href="/annotate" className="px-1.5 py-0.5 text-[#bdbdbd] hover:text-white">
            Annotate
          </Link>
          <span aria-hidden="true" className="text-[#4a4a4a]">
            /
          </span>
          <Link href="/rig" className="px-1.5 py-0.5 text-[#bdbdbd] hover:text-white">
            Rig
          </Link>
        </div>

        <label className="cursor-pointer rounded bg-[#282828] px-2 py-1 text-[#dcdcdc] hover:bg-[#383838]">
          Open 3D
          <input
            type="file"
            accept=".glb,.gltf,.obj"
            onChange={handleFileChange}
            className="sr-only"
          />
        </label>

        <div ref={exportMenuRef} className="relative">
          <button
            type="button"
            disabled={exportBusy}
            aria-expanded={exportOpen}
            aria-haspopup="menu"
            onClick={() => setExportOpen((v) => !v)}
            title="Export current mesh (.glb or .obj)"
            className="rounded bg-[#4772b3] px-2.5 py-1 font-semibold text-white hover:bg-[#5680c2] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {exportBusy ? "Exporting..." : "Export ▾"}
          </button>
          {exportOpen ? (
            <div
              role="menu"
              aria-label="Export current mesh format"
              className="absolute top-full left-0 z-40 mt-1 w-44 rounded border border-[#3a3a3a] bg-[#222222] p-1 text-[11px] text-[#dcdcdc] shadow-2xl"
            >
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setExportOpen(false);
                  onExportMesh("glb");
                }}
                className="flex w-full items-center justify-between rounded px-2 py-1.5 text-left hover:bg-[#4772b3] hover:text-white"
              >
                <span>Export GLB</span>
                <span className="font-mono text-[10px] opacity-75">.glb</span>
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setExportOpen(false);
                  onExportMesh("obj");
                }}
                className="flex w-full items-center justify-between rounded px-2 py-1.5 text-left hover:bg-[#4772b3] hover:text-white"
              >
                <span>Export OBJ</span>
                <span className="font-mono text-[10px] opacity-75">.obj</span>
              </button>
            </div>
          ) : null}
        </div>

        <button
          type="button"
          onClick={onResetDemo}
          className="rounded bg-[#282828] px-2 py-1 text-[#cfcfcf] hover:bg-[#383838]"
        >
          Demo
        </button>

        <button
          type="button"
          onClick={onLoadDefectDemo}
          className="rounded bg-[#282828] px-2 py-1 text-rose-300 hover:bg-[#383838]"
        >
          Defect
        </button>

        <button
          type="button"
          onClick={onRunStressTest}
          className="rounded bg-[#282828] px-2 py-1 text-amber-300 hover:bg-[#383838]"
        >
          1M Bench
        </button>

        <button
          type="button"
          onClick={onOpenViewPie}
          title="Open Blender View Pie Menu (Backtick `)"
          className="rounded bg-[#282828] px-2 py-1 font-mono text-[10px] text-[#dcdcdc] hover:bg-[#4772b3] hover:text-white"
        >
          View (`)
        </button>

        <button
          type="button"
          onClick={onAutoFrame}
          title="Frame Selected / All (F / . / Home)"
          className="rounded bg-[#282828] px-2 py-1 text-[#cfcfcf] hover:bg-[#383838]"
        >
          Frame (F)
        </button>
      </div>

      {/* Right Blender overlays + shading spheres */}
      <div className="flex items-center gap-1.5">
        <div className="hidden items-center gap-0.5 rounded bg-[#282828] p-0.5 xl:flex">
          <button
            type="button"
            aria-pressed={groundToFloor}
            onClick={onToggleGroundToFloor}
            title="Rest lowest vertex on floor y=0 (G)"
            className={`rounded px-1.5 py-0.5 text-[10px] ${
              groundToFloor
                ? "bg-[#4772b3] text-white"
                : "text-[#9e9e9e] hover:bg-[#383838] hover:text-[#e5e5e5]"
            }`}
          >
            Ground
          </button>
          <button
            type="button"
            aria-pressed={showGrid}
            onClick={onToggleGrid}
            className={`rounded px-1.5 py-0.5 text-[10px] ${
              showGrid
                ? "bg-[#3d3d3d] text-[#f0f0f0]"
                : "text-[#9e9e9e] hover:bg-[#383838]"
            }`}
          >
            Floor
          </button>
          <button
            type="button"
            aria-pressed={showAxes}
            onClick={onToggleAxes}
            className={`rounded px-1.5 py-0.5 text-[10px] ${
              showAxes
                ? "bg-[#3d3d3d] text-[#f0f0f0]"
                : "text-[#9e9e9e] hover:bg-[#383838]"
            }`}
          >
            Axes
          </button>
          <button
            type="button"
            aria-pressed={showBbox}
            onClick={onToggleBbox}
            className={`rounded px-1.5 py-0.5 text-[10px] ${
              showBbox
                ? "bg-[#3d3d3d] text-amber-300"
                : "text-[#9e9e9e] hover:bg-[#383838]"
            }`}
          >
            BBox
          </button>
          <button
            type="button"
            aria-pressed={turntable}
            onClick={onToggleTurntable}
            className={`rounded px-1.5 py-0.5 text-[10px] ${
              turntable
                ? "bg-[#4772b3] text-white"
                : "text-[#9e9e9e] hover:bg-[#383838]"
            }`}
          >
            Spin
          </button>
        </div>

        <button
          type="button"
          aria-pressed={wireframeOverlay}
          onClick={onToggleWireframeOverlay}
          title="Toggle Wireframe Overlay (Shift+Z)"
          className={`rounded px-2 py-1 text-[10px] font-medium ${
            wireframeOverlay
              ? "bg-[#4772b3] text-white"
              : "bg-[#282828] text-[#cfcfcf] hover:bg-[#383838]"
          }`}
        >
          Wire
        </button>

        <button
          type="button"
          aria-pressed={xrayMode}
          onClick={onToggleXrayMode}
          title="Toggle X-Ray (Alt+Z)"
          className={`rounded px-2 py-1 text-[10px] font-medium ${
            xrayMode
              ? "bg-[#4772b3] text-white"
              : "bg-[#282828] text-[#cfcfcf] hover:bg-[#383838]"
          }`}
        >
          X-Ray
        </button>

        <div
          role="toolbar"
          aria-label="Shading modes"
          className="flex items-center gap-0.5 rounded bg-[#282828] p-0.5"
        >
          {SHADING_MODES.map((mode) => {
            const active = shadingMode === mode.id;
            return (
              <button
                key={mode.id}
                type="button"
                aria-pressed={active}
                title={`${mode.label} (Z to cycle)`}
                onClick={() => onShadingModeChange(mode.id)}
                className={`rounded px-2 py-0.5 text-[10px] font-medium transition ${
                  active
                    ? "bg-[#4772b3] text-white"
                    : "text-[#bdbdbd] hover:bg-[#383838] hover:text-white"
                }`}
              >
                {mode.shortLabel}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          aria-pressed={projectionMode === "orthographic"}
          onClick={onToggleProjection}
          title="Toggle Perspective / Orthographic (5)"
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
  );
}

interface ViewportStatusBarProps {
  fps: number | null;
}

export function ViewportStatusBar({ fps }: ViewportStatusBarProps) {
  const [showKeymap, setShowKeymap] = useState(false);

  return (
    <footer className="relative flex h-6 w-full shrink-0 items-center justify-between border-t border-[#111111] bg-[#1d1d1d] px-3 text-[10px] text-[#9a9a9a]">
      {showKeymap ? (
        <div className="fixed right-3 bottom-8 z-40 w-80 rounded-lg border border-[#3a3a3a] bg-[#222222]/98 p-3 text-[11px] text-[#dcdcdc] shadow-2xl">
          <div className="mb-2 flex items-center justify-between border-b border-[#343434] pb-1.5">
            <span className="font-semibold tracking-wide text-[#e5e5e5] uppercase">
              Blender Viewport Shortcuts
            </span>
            <button
              type="button"
              onClick={() => setShowKeymap(false)}
              className="text-[#9e9e9e] hover:text-white"
            >
              ✕
            </button>
          </div>
          <div className="grid grid-cols-[120px_1fr] gap-x-3 gap-y-1 font-mono text-[10px]">
            <span>MMB / LMB Drag</span>
            <span className="text-[#9e9e9e]">Orbit</span>
            <span>Shift + MMB</span>
            <span className="text-[#9e9e9e]">Pan</span>
            <span>Wheel / Ctrl+MMB</span>
            <span className="text-[#9e9e9e]">Smooth Zoom / Dolly</span>
            <span>Alt + RMB</span>
            <span className="text-[#ff9933]">Focus Edge / Surface</span>
            <span>` (Backtick)</span>
            <span className="text-[#9e9e9e]">View Pie (`+F / R / L / T / B / O)</span>
            <span>1 / 3 / 7 (+Ctrl)</span>
            <span className="text-[#9e9e9e]">Front / Right / Top</span>
            <span>5</span>
            <span className="text-[#9e9e9e]">Perspective / Orthographic</span>
            <span>Alt + Z / Shift + Z</span>
            <span className="text-[#9e9e9e]">X-Ray / Wire Overlay</span>
            <span>Z / G / F / N</span>
            <span className="text-[#9e9e9e]">Shading / Ground / Frame / Panel</span>
          </div>
        </div>
      ) : null}

      <div className="flex items-center gap-3 overflow-hidden whitespace-nowrap font-mono text-[10px]">
        <span>MMB: Orbit</span>
        <span>Shift+MMB: Pan</span>
        <span>Ctrl+MMB / Wheel: Zoom</span>
        <span className="text-[#ff9933]">Alt+RMB: Focus Edge</span>
        <span className="text-[#7fa7e0]">`: View Pie (`+F/R/L/T/B/O)</span>
        <span>N: Inspector</span>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <span className="font-mono text-[10px] text-[#b8b8b8]">
          {fps !== null ? `${fps} FPS` : "-- FPS"}
        </span>
        <button
          type="button"
          aria-expanded={showKeymap}
          onClick={() => setShowKeymap((v) => !v)}
          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
            showKeymap
              ? "bg-[#4772b3] text-white"
              : "bg-[#282828] text-[#dcdcdc] hover:bg-[#383838]"
          }`}
        >
          ? Keys
        </button>
      </div>
    </footer>
  );
}
