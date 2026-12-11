"use client";

import {
  formatBytes,
  type LodStrategy,
  type MeshStats,
} from "@/lib/viewport";

interface InspectorPanelProps {
  assetTitle: string;
  stats: MeshStats;
  lod: LodStrategy;
  fps: number | null;
  collapsed: boolean;
  onToggleCollapsed: () => void;
}

export function InspectorPanel({
  assetTitle,
  stats,
  lod,
  fps,
  collapsed,
  onToggleCollapsed,
}: InspectorPanelProps) {
  if (collapsed) {
    return (
      <button
        type="button"
        onClick={onToggleCollapsed}
        className="rounded-lg border border-neutral-700 bg-neutral-950/85 px-3 py-1.5 text-xs font-medium text-neutral-200 backdrop-blur hover:bg-neutral-800"
      >
        Show Inspector
      </button>
    );
  }

  return (
    <aside
      aria-label="Mesh inspector"
      className="flex max-h-[calc(100vh-5rem)] w-80 flex-col gap-4 overflow-y-auto rounded-xl border border-neutral-800 bg-neutral-950/90 p-4 text-xs text-neutral-200 backdrop-blur"
    >
      <div className="flex items-center justify-between gap-2 border-b border-neutral-800 pb-2.5">
        <div className="min-w-0">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
            Inspector
          </p>
          <h2 className="truncate text-sm font-semibold text-neutral-100">{assetTitle}</h2>
        </div>
        <button
          type="button"
          onClick={onToggleCollapsed}
          aria-label="Collapse inspector"
          className="rounded border border-neutral-700 px-2 py-1 text-[11px] text-neutral-300 hover:bg-neutral-800"
        >
          Hide
        </button>
      </div>

      <section className="space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
            Geometry Counts
          </h3>
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
              fps !== null && fps >= 30
                ? "bg-emerald-950 text-emerald-300"
                : "bg-neutral-800 text-neutral-300"
            }`}
          >
            {fps !== null ? `${fps} FPS` : "Measuring FPS"}
          </span>
        </div>

        <dl className="grid grid-cols-2 gap-2 rounded-lg border border-neutral-800 bg-neutral-900/60 p-2.5">
          <div>
            <dt className="text-[10px] text-neutral-400">Triangles</dt>
            <dd className="font-mono text-sm font-semibold">
              {stats.triangleCount.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-neutral-400">Vertices</dt>
            <dd className="font-mono text-sm font-semibold">
              {stats.vertexCount.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-neutral-400">Sub-meshes</dt>
            <dd className="font-mono text-xs">{stats.meshCount}</dd>
          </div>
          <div>
            <dt className="text-[10px] text-neutral-400">LOD Mode</dt>
            <dd className="font-mono text-xs uppercase">{lod.tier}</dd>
          </div>
        </dl>
        <p className="text-[11px] text-neutral-400">{lod.reason}</p>
      </section>

      <section className="space-y-1.5">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
          Bounding Box (Meters, +Y Up)
        </h3>
        <div className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-2.5 font-mono text-[11px] space-y-1">
          <div className="flex justify-between">
            <span className="text-neutral-400">Size (W×H×D):</span>
            <span>
              {stats.dimensions[0].toFixed(2)} × {stats.dimensions[1].toFixed(2)} ×{" "}
              {stats.dimensions[2].toFixed(2)} m
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-neutral-400">Min:</span>
            <span>
              [{stats.bboxMin.map((v) => v.toFixed(2)).join(", ")}]
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-neutral-400">Max:</span>
            <span>
              [{stats.bboxMax.map((v) => v.toFixed(2)).join(", ")}]
            </span>
          </div>
        </div>
      </section>

      <section className="space-y-1.5">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
          Source & Attributes
        </h3>
        <div className="flex justify-between rounded-lg border border-neutral-800 bg-neutral-900/60 px-2.5 py-2">
          <span>
            Format: <strong className="uppercase">{stats.format}</strong>
          </span>
          <span>Size: {formatBytes(stats.fileSizeBytes)}</span>
        </div>
        <div className="flex flex-wrap gap-1.5 pt-1">
          {[
            { label: "Normals", ok: stats.hasNormals },
            { label: "UVs", ok: stats.hasUVs },
            { label: "Vertex Colors", ok: stats.hasVertexColors },
            { label: "Skeleton", ok: stats.hasSkeleton },
          ].map((attr) => (
            <span
              key={attr.label}
              className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                attr.ok
                  ? "border border-emerald-800 bg-emerald-950/60 text-emerald-300"
                  : "border border-neutral-800 bg-neutral-900 text-neutral-500"
              }`}
            >
              {attr.label}: {attr.ok ? "Yes" : "No"}
            </span>
          ))}
        </div>
      </section>

      <section className="space-y-1.5">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
          Issues ({stats.issues.length})
        </h3>
        {stats.issues.length === 0 ? (
          <p className="rounded-lg border border-emerald-900/60 bg-emerald-950/30 p-2 text-emerald-300">
            No geometry issues detected.
          </p>
        ) : (
          <ul className="space-y-1.5">
            {stats.issues.map((issue) => (
              <li
                key={issue.code}
                className={`rounded-md border p-2 ${
                  issue.severity === "error"
                    ? "border-red-800 bg-red-950/50 text-red-200"
                    : issue.severity === "warn"
                      ? "border-amber-800 bg-amber-950/40 text-amber-200"
                      : "border-neutral-800 bg-neutral-900/60 text-neutral-300"
                }`}
              >
                <span className="font-mono text-[10px] font-semibold uppercase">
                  [{issue.severity}] {issue.code}
                </span>
                <p className="mt-0.5 text-[11px]">{issue.message}</p>
              </li>
            ))}
          </ul>
        )}
      </section>
    </aside>
  );
}
