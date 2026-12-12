"use client";

import { type ChangeEvent, useState } from "react";
import type { ProjectionMode, ShadingMode } from "@/lib/viewport";

const SHADING_MODES: Array<{ id: ShadingMode; label: string }> = [
  { id: "shaded", label: "Shaded" },
  { id: "matcap", label: "Matcap" },
  { id: "wireframe", label: "Wireframe" },
  { id: "normals", label: "Normals" },
  { id: "uv-checker", label: "UV Checker" },
  { id: "vertex-color", label: "Vertex Color" },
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
  onAutoFrame: () => void;
  onResetDemo: () => void;
  onLoadDefectDemo: () => void;
  onRunStressTest: () => void;
  onFileSelected: (file: File) => void;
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
  onAutoFrame,
  onResetDemo,
  onLoadDefectDemo,
  onRunStressTest,
  onFileSelected,
}: ViewportToolbarProps) {
  const [showKeymap, setShowKeymap] = useState(false);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    event.target.value = "";
  }

  return (
    <div className="pointer-events-none relative flex flex-col items-center gap-2">
      {showKeymap ? (
        <div className="pointer-events-auto mb-1 rounded-xl border border-neutral-700 bg-neutral-900/95 px-3.5 py-2.5 text-[11px] text-neutral-200 shadow-xl backdrop-blur">
          <div className="mb-1.5 flex items-center justify-between gap-4 border-b border-neutral-800 pb-1">
            <span className="font-semibold tracking-wide text-neutral-100 uppercase">
              Blender Viewport Shortcuts
            </span>
            <button
              type="button"
              onClick={() => setShowKeymap(false)}
              className="text-neutral-400 hover:text-white"
            >
              ✕
            </button>
          </div>
          <div className="grid grid-cols-2 gap-x-5 gap-y-1 font-mono text-[10px]">
            <span>MMB / LMB Drag</span>
            <span className="text-neutral-400">Orbit</span>
            <span>Shift + MMB / LMB</span>
            <span className="text-neutral-400">Pan</span>
            <span>Scroll / RMB Drag</span>
            <span className="text-neutral-400">Zoom / Pan</span>
            <span>1 / 3 / 7 (+Ctrl)</span>
            <span className="text-neutral-400">Front / Right / Top (Back/Left/Bot)</span>
            <span>5</span>
            <span className="text-neutral-400">Toggle Persp / Ortho</span>
            <span>Alt + Z</span>
            <span className="text-neutral-400">Toggle X-Ray</span>
            <span>Shift + Z</span>
            <span className="text-neutral-400">Wireframe Overlay</span>
            <span>Z</span>
            <span className="text-neutral-400">Cycle Shading Mode</span>
            <span>F / . / Home</span>
            <span className="text-neutral-400">Frame Model</span>
            <span>G</span>
            <span className="text-neutral-400">Ground Model to Floor (y=0)</span>
            <span>N</span>
            <span className="text-neutral-400">Toggle Inspector (N-Panel)</span>
          </div>
        </div>
      ) : null}

      <div
        role="toolbar"
        aria-label="Shading modes"
        className="pointer-events-auto flex flex-wrap items-center justify-center gap-1 rounded-xl border border-neutral-700/80 bg-neutral-900/85 p-1.5 backdrop-blur"
      >
        {SHADING_MODES.map((mode) => {
          const active = shadingMode === mode.id;
          return (
            <button
              key={mode.id}
              type="button"
              aria-pressed={active}
              onClick={() => onShadingModeChange(mode.id)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
                active
                  ? "bg-sky-500 text-neutral-950"
                  : "text-neutral-300 hover:bg-neutral-800"
              }`}
            >
              {mode.label}
            </button>
          );
        })}

        <span aria-hidden="true" className="mx-0.5 h-4 w-px bg-neutral-700" />

        <button
          type="button"
          aria-pressed={wireframeOverlay}
          onClick={onToggleWireframeOverlay}
          title="Toggle Wireframe Overlay (Shift+Z)"
          className={`rounded-lg px-2 py-1 text-xs font-medium transition ${
            wireframeOverlay
              ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/60"
              : "text-neutral-300 hover:bg-neutral-800"
          }`}
        >
          Wire (Shift+Z)
        </button>

        <button
          type="button"
          aria-pressed={xrayMode}
          onClick={onToggleXrayMode}
          title="Toggle Blender X-Ray (Alt+Z)"
          className={`rounded-lg px-2 py-1 text-xs font-medium transition ${
            xrayMode
              ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/60"
              : "text-neutral-300 hover:bg-neutral-800"
          }`}
        >
          X-Ray (Alt+Z)
        </button>
      </div>

      <div
        role="toolbar"
        aria-label="Viewport helpers and camera controls"
        className="pointer-events-auto flex flex-wrap items-center justify-center gap-1.5 rounded-xl border border-neutral-700/80 bg-neutral-900/85 px-2.5 py-1.5 backdrop-blur"
      >
        <button
          type="button"
          onClick={onAutoFrame}
          title="Frame model (F / . / Home)"
          className="rounded-md border border-neutral-700 px-2.5 py-1 text-xs text-neutral-200 hover:bg-neutral-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Frame (F)
        </button>

        <button
          type="button"
          aria-pressed={projectionMode === "orthographic"}
          onClick={onToggleProjection}
          title="Toggle Perspective / Orthographic (5)"
          className={`rounded-md border px-2 py-1 text-xs ${
            projectionMode === "orthographic"
              ? "border-sky-400 bg-sky-500/20 text-sky-200"
              : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
          }`}
        >
          {projectionMode === "orthographic" ? "Ortho (5)" : "Persp (5)"}
        </button>

        <button
          type="button"
          aria-pressed={turntable}
          onClick={onToggleTurntable}
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            turntable
              ? "border-sky-500 bg-sky-500/20 text-sky-200"
              : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
          }`}
        >
          Turntable
        </button>

        <span aria-hidden="true" className="h-4 w-px bg-neutral-800" />

        <button
          type="button"
          aria-pressed={groundToFloor}
          onClick={onToggleGroundToFloor}
          title="Rest lowest vertex cleanly on floor y=0 (G)"
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            groundToFloor
              ? "border-emerald-500/60 bg-emerald-950/50 text-emerald-200"
              : "border-neutral-800 text-neutral-400 hover:bg-neutral-900"
          }`}
        >
          Ground (G)
        </button>
        <button
          type="button"
          aria-pressed={showGrid}
          onClick={onToggleGrid}
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            showGrid
              ? "border-neutral-500 bg-neutral-800 text-neutral-100"
              : "border-neutral-800 text-neutral-400 hover:bg-neutral-900"
          }`}
        >
          Floor
        </button>
        <button
          type="button"
          aria-pressed={showAxes}
          onClick={onToggleAxes}
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            showAxes
              ? "border-neutral-500 bg-neutral-800 text-neutral-100"
              : "border-neutral-800 text-neutral-400 hover:bg-neutral-900"
          }`}
        >
          Axes
        </button>
        <button
          type="button"
          aria-pressed={showBbox}
          onClick={onToggleBbox}
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            showBbox
              ? "border-amber-500/60 bg-amber-950/60 text-amber-200"
              : "border-neutral-800 text-neutral-400 hover:bg-neutral-900"
          }`}
        >
          BBox
        </button>

        <span aria-hidden="true" className="h-4 w-px bg-neutral-800" />

        <label className="cursor-pointer rounded-md border border-neutral-700 px-2.5 py-1 text-xs text-neutral-200 hover:bg-neutral-800">
          Open GLB/GLTF
          <input
            type="file"
            accept=".glb,.gltf"
            onChange={handleFileChange}
            className="sr-only"
          />
        </label>

        <button
          type="button"
          onClick={onResetDemo}
          className="rounded-md border border-neutral-700 px-2 py-1 text-xs text-neutral-300 hover:bg-neutral-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Demo Humanoid
        </button>

        <button
          type="button"
          onClick={onLoadDefectDemo}
          className="rounded-md border border-rose-700/70 bg-rose-950/40 px-2 py-1 text-xs text-rose-200 hover:bg-rose-900/50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Defect Demo
        </button>

        <button
          type="button"
          onClick={onRunStressTest}
          className="rounded-md border border-amber-700/70 bg-amber-950/40 px-2 py-1 text-xs text-amber-200 hover:bg-amber-900/50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          1M Benchmark
        </button>

        <button
          type="button"
          aria-expanded={showKeymap}
          onClick={() => setShowKeymap((v) => !v)}
          title="Show Blender keyboard & mouse shortcuts"
          className={`rounded-md border px-2 py-1 text-xs font-semibold ${
            showKeymap
              ? "border-sky-400 bg-sky-500/20 text-sky-200"
              : "border-neutral-700 text-neutral-300 hover:bg-neutral-800"
          }`}
        >
          ? Keys
        </button>
      </div>
    </div>
  );
}
