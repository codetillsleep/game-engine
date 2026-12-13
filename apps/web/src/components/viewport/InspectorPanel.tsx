"use client";

import type { AssetClassName, AssetClassificationOut } from "@/lib/api";
import {
  formatBytes,
  hasIssueGeometry,
  ISSUE_COLORS,
  type LodStrategy,
  type MeshIntelligenceSummary,
  type MeshStats,
  type RepairOpName,
  type ViewportIssue,
} from "@/lib/viewport";

const ASSET_CLASSES: AssetClassName[] = [
  "humanoid",
  "stylized_humanoid",
  "quadruped",
  "creature",
  "prop",
  "vehicle",
  "environment",
  "unknown",
];

interface InspectorPanelProps {
  assetTitle: string;
  stats: MeshStats;
  lod: LodStrategy;
  intelligence: MeshIntelligenceSummary;
  remoteClassification: AssetClassificationOut | null;
  onOverrideClass?: (cls: AssetClassName) => void;
  fps: number | null;
  groundToFloor: boolean;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  highlightedIssueCodes: Set<string>;
  onToggleIssueHighlight: (code: string) => void;
  xrayDefects: boolean;
  onToggleXrayDefects: () => void;
  activeHotspotIndices: Record<string, number>;
  onFocusIssue: (issue: ViewportIssue, stepDelta?: number) => void;
  onRotateAxis: (axis: "x" | "y" | "z", quarterTurns: 1 | -1 | 2) => void;
  onCenterXZ: () => void;
  compareOriginal: boolean;
  onToggleCompareOriginal: () => void;
  selectedRepairOps: Set<RepairOpName>;
  onToggleRepairOp: (op: RepairOpName) => void;
  onAutoFix: () => void;
  repairBusy: boolean;
  canRestoreOriginal: boolean;
  originalScore?: number | null;
  onRestoreOriginal: () => void;
  repairBanner: string | null;
}

export function InspectorPanel({
  assetTitle,
  stats,
  lod,
  intelligence,
  remoteClassification,
  onOverrideClass,
  fps,
  groundToFloor,
  collapsed,
  onToggleCollapsed,
  highlightedIssueCodes,
  onToggleIssueHighlight,
  xrayDefects,
  onToggleXrayDefects,
  activeHotspotIndices,
  onFocusIssue,
  onRotateAxis,
  onCenterXZ,
  compareOriginal,
  onToggleCompareOriginal,
  selectedRepairOps,
  onToggleRepairOp,
  onAutoFix,
  repairBusy,
  canRestoreOriginal,
  originalScore = null,
  onRestoreOriginal,
  repairBanner,
}: InspectorPanelProps) {
  if (collapsed) {
    return (
      <button
        type="button"
        onClick={onToggleCollapsed}
        title="Show Inspector N-Panel (N)"
        className="rounded border border-[#141414] bg-[#282828]/95 px-2.5 py-1 text-[11px] font-medium text-[#dcdcdc] shadow-lg backdrop-blur hover:bg-[#353535]"
      >
        N-Panel (N)
      </button>
    );
  }

  return (
    <aside
      aria-label="Mesh inspector"
      className="flex max-h-[calc(100vh-6rem)] w-80 flex-col gap-3 overflow-y-auto rounded-md border border-[#141414] bg-[#282828]/95 p-3.5 text-xs text-[#dcdcdc] shadow-2xl backdrop-blur"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[#1c1c1c] pb-2">
        <div className="min-w-0">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            Item Properties (N)
          </p>
          <h2 className="truncate text-sm font-semibold text-[#f0f0f0]">{assetTitle}</h2>
        </div>
        <button
          type="button"
          onClick={onToggleCollapsed}
          aria-label="Collapse inspector"
          title="Collapse N-Panel (N)"
          className="rounded border border-[#3d3d3d] bg-[#1f1f1f] px-2 py-0.5 text-[10px] text-[#cfcfcf] hover:bg-[#383838]"
        >
          Hide (N)
        </button>
      </div>

      <section className="space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            Geometry Counts
          </h3>
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
              fps !== null && fps >= 30
                ? "bg-emerald-950/80 text-emerald-300"
                : "bg-[#1f1f1f] text-[#b8b8b8]"
            }`}
          >
            {fps !== null ? `${fps} FPS` : "Measuring FPS"}
          </span>
        </div>

        <dl className="grid grid-cols-3 gap-2 rounded border border-[#383838] bg-[#1f1f1f] p-2.5">
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Triangles</dt>
            <dd className="font-mono text-xs font-semibold">
              {(stats.nativeFaceCounts
                ? stats.nativeFaceCounts.triangles
                : stats.triangleCount
              ).toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Quads</dt>
            <dd className="font-mono text-xs font-semibold">
              {stats.quadCount.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">N-gons</dt>
            <dd className="font-mono text-xs font-semibold">
              {stats.ngonCount.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Edges</dt>
            <dd className="font-mono text-xs">{stats.edgeCount.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Vertices</dt>
            <dd className="font-mono text-xs">{stats.vertexCount.toLocaleString()}</dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Sub-meshes</dt>
            <dd className="font-mono text-xs">{stats.meshCount.toLocaleString()}</dd>
          </div>
        </dl>
        <p className="text-[10px] text-[#9e9e9e]">
          {stats.nativeFaceCounts && (stats.quadCount > 0 || stats.ngonCount > 0)
            ? `Render Tris: ${stats.triangleCount.toLocaleString()} · LOD: ${lod.tier.toUpperCase()}`
            : stats.format === "glb" || stats.format === "gltf"
              ? `glTF exports triangulated geometry (0 quads) · LOD: ${lod.tier.toUpperCase()}`
              : `LOD: ${lod.tier.toUpperCase()} — ${lod.reason}`}
        </p>
      </section>

      <section className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            Bounding Box (+Y Up)
          </h3>
          {groundToFloor && Math.abs(stats.bboxMin[1]) > 0.005 ? (
            <span className="rounded bg-[#1e3528] px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
              Grounded ({-stats.bboxMin[1] >= 0 ? "+" : ""}
              {(-stats.bboxMin[1]).toFixed(2)}m Y)
            </span>
          ) : null}
        </div>
        <div className="space-y-1 rounded border border-[#383838] bg-[#1f1f1f] p-2.5 font-mono text-[11px]">
          <div className="flex justify-between">
            <span className="text-[#9e9e9e]">Size (W×H×D):</span>
            <span>
              {stats.dimensions[0].toFixed(2)} × {stats.dimensions[1].toFixed(2)} ×{" "}
              {stats.dimensions[2].toFixed(2)} m
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-[#9e9e9e]">Min:</span>
            <span>
              [{stats.bboxMin.map((v) => v.toFixed(2)).join(", ")}]
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-[#9e9e9e]">Max:</span>
            <span>
              [{stats.bboxMax.map((v) => v.toFixed(2)).join(", ")}]
            </span>
          </div>
        </div>
      </section>

      <section className="space-y-1.5">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
          Source &amp; Attributes
        </h3>
        <div className="flex justify-between rounded border border-[#383838] bg-[#1f1f1f] px-2.5 py-2">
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
                  ? "border border-emerald-800/80 bg-[#1e3528] text-emerald-300"
                  : "border border-[#383838] bg-[#1f1f1f] text-[#808080]"
              }`}
            >
              {attr.label}: {attr.ok ? "Yes" : "No"}
            </span>
          ))}
        </div>
      </section>

      <section className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            AI Intelligence &amp; Orient
          </h3>
          <span className="rounded bg-[#1f1f1f] px-1.5 py-0.5 font-mono text-[10px] text-[#9ec5f8]">
            {remoteClassification
              ? `${remoteClassification.effective_class} (${Math.round(remoteClassification.confidence * 100)}%)`
              : intelligence.assetHint}
          </span>
        </div>

        <dl className="grid grid-cols-3 gap-2 rounded border border-[#383838] bg-[#1f1f1f] p-2">
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Pose</dt>
            <dd className="font-mono text-[11px] font-semibold">{intelligence.poseEstimate}</dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Symmetry</dt>
            <dd className="font-mono text-[11px] font-semibold text-emerald-300">
              {intelligence.symmetryPct}%
            </dd>
          </div>
          <div>
            <dt className="text-[10px] text-[#9e9e9e]">Up-Axis</dt>
            <dd
              className={`font-mono text-[11px] font-semibold ${
                intelligence.upAxisStatus === "+Y Up" ? "text-emerald-300" : "text-amber-300"
              }`}
            >
              {intelligence.upAxisStatus === "+Y Up" ? "+Y Up" : "Tilt"}
            </dd>
          </div>
        </dl>

        {remoteClassification && onOverrideClass ? (
          <div className="flex items-center justify-between gap-2 rounded border border-[#383838] bg-[#1f1f1f] px-2 py-1.5">
            <span className="text-[10px] text-[#9e9e9e]">
              Class Override{remoteClassification.is_ood ? " (OOD)" : ""}:
            </span>
            <select
              aria-label="Override asset class"
              value={remoteClassification.effective_class}
              onChange={(e) => onOverrideClass(e.target.value as AssetClassName)}
              className="rounded border border-[#454545] bg-[#161616] px-1.5 py-0.5 font-mono text-[10px] text-[#dcdcdc]"
            >
              {ASSET_CLASSES.map((cls) => (
                <option key={cls} value={cls}>
                  {cls}
                </option>
              ))}
            </select>
          </div>
        ) : null}

        {intelligence.actionHint ? (
          <p className="rounded border border-amber-800/70 bg-amber-950/35 px-2 py-1 text-[10px] text-amber-200">
            {intelligence.actionHint}
          </p>
        ) : null}

        <div className="grid grid-cols-5 gap-1">
          <button
            type="button"
            onClick={() => onRotateAxis("x", 1)}
            title="Bake +90° X rotation"
            className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 font-mono text-[10px] hover:bg-[#383838]"
          >
            Rot X+
          </button>
          <button
            type="button"
            onClick={() => onRotateAxis("y", 1)}
            title="Bake +90° Y rotation"
            className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 font-mono text-[10px] hover:bg-[#383838]"
          >
            Rot Y+
          </button>
          <button
            type="button"
            onClick={() => onRotateAxis("y", 2)}
            title="Flip 180° around Y"
            className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 font-mono text-[10px] hover:bg-[#383838]"
          >
            Flip
          </button>
          <button
            type="button"
            onClick={() => onRotateAxis("z", 1)}
            title="Bake +90° Z rotation"
            className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 font-mono text-[10px] hover:bg-[#383838]"
          >
            Rot Z+
          </button>
          <button
            type="button"
            onClick={onCenterXZ}
            title="Center mesh on X/Z origin"
            className="rounded border border-[#3d3d3d] bg-[#1f1f1f] py-1 font-mono text-[10px] hover:bg-[#383838]"
          >
            Center
          </button>
        </div>
      </section>

      <section className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            Rig Readiness ({stats.rigReadiness.score}/100)
          </h3>
          <div className="flex items-center gap-1.5">
            {originalScore !== null &&
            !compareOriginal &&
            stats.rigReadiness.score !== originalScore ? (
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                  stats.rigReadiness.score > originalScore
                    ? "bg-[#1e3528] text-emerald-300"
                    : "bg-amber-950/70 text-amber-300"
                }`}
              >
                {originalScore} → {stats.rigReadiness.score} (
                {stats.rigReadiness.score > originalScore ? "+" : ""}
                {stats.rigReadiness.score - originalScore})
              </span>
            ) : null}
            <span
              className={`rounded px-2 py-0.5 text-[10px] font-semibold uppercase ${
                stats.rigReadiness.grade === "ready"
                  ? "bg-[#1e3528] text-emerald-300"
                  : stats.rigReadiness.grade === "needs_repair"
                    ? "bg-amber-950 text-amber-300"
                    : "bg-red-950 text-red-300"
              }`}
            >
              {stats.rigReadiness.grade.replace("_", " ")}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[#9e9e9e]">
            Issues ({stats.issues.length})
          </h4>
          <div className="flex items-center gap-1.5">
            {stats.issues.some((i) => hasIssueGeometry(i)) ? (
              <button
                type="button"
                aria-pressed={xrayDefects}
                onClick={onToggleXrayDefects}
                title="Show defects through solid surfaces"
                className={`rounded border px-2 py-1 text-[10px] font-medium ${
                  xrayDefects
                    ? "border-[#6a95d6] bg-[#4772b3] text-white"
                    : "border-[#3d3d3d] bg-[#1f1f1f] text-[#cfcfcf] hover:bg-[#383838]"
                }`}
              >
                X-Ray: {xrayDefects ? "On" : "Off"}
              </button>
            ) : null}
            {canRestoreOriginal ? (
              <button
                type="button"
                aria-pressed={compareOriginal}
                onClick={onToggleCompareOriginal}
                title="Toggle Before/After original comparison"
                className={`rounded border px-2 py-1 text-[10px] font-medium ${
                  compareOriginal
                    ? "border-amber-500/80 bg-amber-950/60 text-amber-200"
                    : "border-[#3d3d3d] bg-[#1f1f1f] text-[#e5e5e5] hover:bg-[#383838]"
                }`}
              >
                {compareOriginal ? "Modified" : "Compare"}
              </button>
            ) : null}
            {canRestoreOriginal ? (
              <button
                type="button"
                onClick={onRestoreOriginal}
                className="rounded border border-[#3d3d3d] bg-[#1f1f1f] px-2 py-1 text-[10px] font-medium text-[#e5e5e5] hover:bg-[#383838]"
              >
                Restore
              </button>
            ) : null}
            {stats.issues.some((i) => i.repairOp !== null) ? (
              <button
                type="button"
                disabled={repairBusy || selectedRepairOps.size === 0}
                onClick={onAutoFix}
                className="rounded bg-[#4772b3] px-2.5 py-1 text-[10px] font-semibold text-white hover:bg-[#5680c2] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {repairBusy ? "Fixing..." : "Auto-fix"}
              </button>
            ) : null}
          </div>
        </div>

        {repairBanner ? (
          <p className="rounded-lg border border-sky-800 bg-sky-950/50 p-2 text-[11px] text-sky-200">
            {repairBanner}
          </p>
        ) : null}

        {stats.issues.length === 0 ? (
          <p className="rounded-lg border border-emerald-900/60 bg-emerald-950/30 p-2 text-emerald-300">
            No geometry issues detected.
          </p>
        ) : (
          <ul className="space-y-1.5">
            {stats.issues.map((issue) => {
              const highlighted = highlightedIssueCodes.has(issue.code);
              const op = issue.repairOp ?? null;
              const checked = op !== null ? selectedRepairOps.has(op) : false;
              const hasOverlay = hasIssueGeometry(issue);
              const swatch = issue.highlightColor ?? ISSUE_COLORS[issue.code];
              const hotspots = issue.hotspots ?? [];
              const canFocus = Boolean(issue.focusCenter || hotspots.length > 0);
              const activeIdx = activeHotspotIndices[issue.code];
              const hasStartedFocusing = activeIdx !== undefined;
              return (
                <li
                  key={issue.code}
                  onClick={() => {
                    if (canFocus) {
                      onFocusIssue(issue, hasStartedFocusing ? 1 : 0);
                    }
                  }}
                  title={
                    canFocus
                      ? hotspots.length > 1
                        ? "Click to zoom to defect cluster (click again for next spot)"
                        : "Click to zoom directly onto this defect"
                      : undefined
                  }
                  className={`rounded border p-2 transition ${
                    canFocus ? "cursor-pointer hover:brightness-110" : ""
                  } ${
                    issue.severity === "error"
                      ? "border-red-800/80 bg-red-950/45 text-red-200"
                      : issue.severity === "warn"
                        ? "border-amber-800/80 bg-amber-950/35 text-amber-200"
                        : "border-[#383838] bg-[#1f1f1f] text-[#b8b8b8]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase">
                      {swatch ? (
                        <span
                          aria-hidden="true"
                          className="inline-block h-2.5 w-2.5 shrink-0 rounded-full border border-black/50"
                          style={{ backgroundColor: swatch }}
                        />
                      ) : null}
                      [{issue.severity}] {issue.code}
                    </span>
                    <div
                      className="flex items-center gap-1"
                      onClick={(e) => e.stopPropagation()}
                    >
                      {hotspots.length > 1 ? (
                        <div className="flex items-center overflow-hidden rounded border border-[#454545] bg-[#1a1a1a] font-mono text-[9px] text-[#d4d4d4]">
                          <button
                            type="button"
                            onClick={() => onFocusIssue(issue, -1)}
                            title="Previous defect cluster"
                            className="px-1 py-0.5 hover:bg-[#383838]"
                          >
                            ‹
                          </button>
                          <span className="px-1">
                            {(activeIdx ?? 0) + 1}/{hotspots.length}
                          </span>
                          <button
                            type="button"
                            onClick={() => onFocusIssue(issue, 1)}
                            title="Next defect cluster"
                            className="px-1 py-0.5 hover:bg-[#383838]"
                          >
                            ›
                          </button>
                        </div>
                      ) : null}
                      {canFocus ? (
                        <button
                          type="button"
                          onClick={() => onFocusIssue(issue, hasStartedFocusing ? 1 : 0)}
                          title="Zoom camera onto this defect"
                          className="rounded border border-[#454545] bg-[#1f1f1f] px-1.5 py-0.5 text-[10px] text-[#e5e5e5] hover:bg-[#4772b3] hover:text-white"
                        >
                          Zoom
                        </button>
                      ) : null}
                      {hasOverlay ? (
                        <button
                          type="button"
                          aria-pressed={highlighted}
                          onClick={() => onToggleIssueHighlight(issue.code)}
                          className={`rounded border px-1.5 py-0.5 text-[10px] ${
                            highlighted
                              ? "border-[#6a95d6] bg-[#4772b3] text-white"
                              : "border-[#454545] bg-[#1f1f1f] text-[#cfcfcf] hover:bg-[#383838]"
                          }`}
                        >
                          {highlighted ? "Hide" : "Show"}
                        </button>
                      ) : null}
                      {op !== null ? (
                        <label className="flex cursor-pointer items-center gap-1 text-[10px]">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => onToggleRepairOp(op)}
                            className="h-3 w-3 accent-[#4772b3]"
                          />
                          <span>Fix</span>
                        </label>
                      ) : null}
                    </div>
                  </div>
                  <p className="mt-0.5 text-[11px]">{issue.message}</p>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </aside>
  );
}
