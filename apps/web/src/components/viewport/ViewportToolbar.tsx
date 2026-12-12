"use client";

import type { ChangeEvent } from "react";
import type { ShadingMode } from "@/lib/viewport";

const SHADING_MODES: Array<{ id: ShadingMode; label: string }> = [
  { id: "shaded", label: "Shaded" },
  { id: "wireframe", label: "Wireframe" },
  { id: "normals", label: "Normals" },
  { id: "matcap", label: "Matcap" },
  { id: "uv-checker", label: "UV Checker" },
  { id: "vertex-color", label: "Vertex Color" },
];

interface ViewportToolbarProps {
  shadingMode: ShadingMode;
  onShadingModeChange: (mode: ShadingMode) => void;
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
  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    event.target.value = "";
  }

  return (
    <div className="pointer-events-none flex flex-col items-center gap-2">
      <div
        role="toolbar"
        aria-label="Shading modes"
        className="pointer-events-auto flex flex-wrap items-center justify-center gap-1 rounded-xl border border-neutral-800 bg-neutral-950/85 p-1.5 backdrop-blur"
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
      </div>

      <div
        role="toolbar"
        aria-label="Viewport helpers and camera controls"
        className="pointer-events-auto flex flex-wrap items-center justify-center gap-1.5 rounded-xl border border-neutral-800 bg-neutral-950/85 px-2.5 py-1.5 backdrop-blur"
      >
        <button
          type="button"
          onClick={onAutoFrame}
          title="Auto-frame camera (F)"
          className="rounded-md border border-neutral-700 px-2.5 py-1 text-xs text-neutral-200 hover:bg-neutral-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Auto-frame (F)
        </button>

        <button
          type="button"
          aria-pressed={turntable}
          onClick={onToggleTurntable}
          className={`rounded-md border px-2.5 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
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
          aria-pressed={showGrid}
          onClick={onToggleGrid}
          className={`rounded-md border px-2 py-1 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${
            showGrid
              ? "border-neutral-500 bg-neutral-800 text-neutral-100"
              : "border-neutral-800 text-neutral-400 hover:bg-neutral-900"
          }`}
        >
          Grid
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
              ? "border-sky-500/60 bg-sky-950/60 text-sky-200"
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
          className="rounded-md border border-neutral-700 px-2.5 py-1 text-xs text-neutral-300 hover:bg-neutral-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Demo Humanoid
        </button>

        <button
          type="button"
          onClick={onLoadDefectDemo}
          className="rounded-md border border-rose-700/70 bg-rose-950/40 px-2.5 py-1 text-xs text-rose-200 hover:bg-rose-900/50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          Defect Demo
        </button>

        <button
          type="button"
          onClick={onRunStressTest}
          className="rounded-md border border-amber-700/70 bg-amber-950/40 px-2.5 py-1 text-xs text-amber-200 hover:bg-amber-900/50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400"
        >
          1M Tri Benchmark
        </button>
      </div>
    </div>
  );
}
