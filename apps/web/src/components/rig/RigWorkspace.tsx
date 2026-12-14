"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { type ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type * as THREE from "three";
import { type RigEditorMode, RigScene } from "@/components/rig/RigScene";
import { loadActiveModelAsync, setActiveModel } from "@/lib/activeModelStore";
import {
  buildCachedRigMesh,
  computeTextHash,
  diffRigVersions,
  type EditorRig,
  type EditorSkinWeights,
  estimateInitialRigMarkers,
  extractEmbeddedRigFromObject,
  fitInitialHCoreRig,
  fitRigFromMarkers,
  FK_PRESET_POSES,
  type FkPoseMap,
  getAllowedParentNames,
  getLowConfidenceBones,
  MAX_UNDO_STEPS,
  mirrorRigWeights,
  moveRigJoint,
  normalizeRigWeights,
  renameRigBone,
  reparentRigBone,
  resolveSkinWeightsCached,
  RIG_MARKER_SPECS,
  RigHistoryManager,
  type RigMarkerId,
  type RigMarkerSet,
  type RigVersionEntry,
  serializeRigCanonical,
  setRigBoneRoll,
  smoothRigWeights,
  updateRigMarker,
  type Vec3,
} from "@/lib/rigEditor";
import {
  cloneThreeObject,
  createDefaultDemoHumanoidGroup,
  parseLocalModelBuffer,
} from "@/lib/viewport";

type InspectorTab = "markers" | "joints" | "pose" | "weights" | "versions";

const DIAGRAM_MARKERS: Array<{ id: RigMarkerId; label: string; cx: number; cy: number; rx?: number }> = [
  { id: "chin", label: "Chin", cx: 50, cy: 20 },
  { id: "shoulder_L", label: "Shoulders", cx: 63, cy: 33, rx: 37 },
  { id: "elbow_L", label: "Elbows", cx: 74, cy: 48, rx: 26 },
  { id: "wrist_L", label: "Wrists", cx: 84, cy: 62, rx: 16 },
  { id: "groin", label: "Groin", cx: 50, cy: 60 },
  { id: "knee_L", label: "Knees", cx: 60, cy: 84, rx: 40 },
  { id: "ankle_L", label: "Ankles", cx: 63, cy: 108, rx: 37 },
];

export function RigWorkspace() {
  const initialGroup = useMemo(() => createDefaultDemoHumanoidGroup(), []);
  const [sourceObject, setSourceObject] = useState<THREE.Object3D>(initialGroup);
  const [modelTitle, setModelTitle] = useState<string>("Canonical Demo Humanoid");

  const cachedMesh = useMemo(() => buildCachedRigMesh(sourceObject), [sourceObject]);
  const [rig, setRig] = useState<EditorRig>(() => fitInitialHCoreRig(initialGroup));
  const [weights, setWeights] = useState<EditorSkinWeights>(
    () => resolveSkinWeightsCached(buildCachedRigMesh(initialGroup), fitInitialHCoreRig(initialGroup)).weights,
  );
  const [reweightMs, setReweightMs] = useState<number>(0);

  const historyRef = useRef<RigHistoryManager>(new RigHistoryManager({ rig, weights }));
  const [historyTick, setHistoryTick] = useState(0);

  const [mode, setMode] = useState<RigEditorMode>("edit");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("joints");
  const [markers, setMarkers] = useState<RigMarkerSet>(() => estimateInitialRigMarkers(initialGroup));
  const [selectedMarkerId, setSelectedMarkerId] = useState<RigMarkerId>("chin");
  const [selectedBoneName, setSelectedBoneName] = useState<string>("upper_arm_L");
  const [selectedEndpoint, setSelectedEndpoint] = useState<"head" | "tail">("head");
  const [mirrorSymmetry, setMirrorSymmetry] = useState<boolean>(true);
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const [showHeatmap, setShowHeatmap] = useState<boolean>(false);
  const [confidenceOverlay, setConfidenceOverlay] = useState<boolean>(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.72);
  const [poseRotations, setPoseRotations] = useState<FkPoseMap>({});
  const [renameDraft, setRenameDraft] = useState<string>("upper_arm_L");
  const [versionNote, setVersionNote] = useState<string>("");
  const [versions, setVersions] = useState<RigVersionEntry[]>(() => {
    const canon = serializeRigCanonical(rig, weights);
    return [
      {
        versionId: "v1",
        createdAt: new Date().toISOString(),
        note: "Initial auto-rig",
        rig,
        weights,
        serializedCanonical: canon,
        hashSha: computeTextHash(canon),
      },
    ];
  });
  const [compareFromId, setCompareFromId] = useState<string>("v1");
  const [optInCorrectionCapture, setOptInCorrectionCapture] = useState<boolean>(false);
  const [banner, setBanner] = useState<string | null>(null);

  const loadNewCharacter = useCallback(
    (obj: THREE.Object3D, title: string, enterMarkersMode = false) => {
      const nextCached = buildCachedRigMesh(obj);
      const nextMarkers = estimateInitialRigMarkers(obj);
      const embedded = extractEmbeddedRigFromObject(obj, nextCached);
      const nextRig = embedded ? embedded.rig : fitRigFromMarkers(nextMarkers, obj);
      const solved = embedded
        ? { weights: embedded.weights, elapsedMs: 0 }
        : resolveSkinWeightsCached(nextCached, nextRig);
      const solvedWeights = solved.weights;
      const solvedMs = solved.elapsedMs;
      const canon = serializeRigCanonical(nextRig, solvedWeights);

      setSourceObject(obj);
      setModelTitle(title);
      setMarkers(nextMarkers);
      setSelectedMarkerId("chin");
      setRig(nextRig);
      setWeights(solvedWeights);
      setReweightMs(solvedMs);
      setPoseRotations({});
      setSelectedBoneName("upper_arm_L");
      setRenameDraft("upper_arm_L");
      if (embedded) {
        setMode("pose");
        setInspectorTab("pose");
        setShowSkeleton(true);
        setShowHeatmap(false);
        setConfidenceOverlay(false);
      } else if (enterMarkersMode) {
        setMode("markers");
        setInspectorTab("markers");
        setShowHeatmap(false);
        setConfidenceOverlay(false);
      }
      historyRef.current.reset({ rig: nextRig, weights: solvedWeights });
      setHistoryTick((t) => t + 1);
      setVersions([
        {
          versionId: "v1",
          createdAt: new Date().toISOString(),
          note: embedded ? `Embedded Rig (${title})` : `Loaded ${title}`,
          rig: nextRig,
          weights: solvedWeights,
          serializedCanonical: canon,
          hashSha: computeTextHash(canon),
        },
      ]);
      setCompareFromId("v1");
      if (embedded) {
        setBanner(
          `Loaded embedded 24-bone rig & skin weights from ${title} — test FK poses directly or switch to Markers to re-rig.`,
        );
      } else if (enterMarkersMode) {
        setBanner(
          `Place or verify Mixamo-style markers on ${title}, then click Auto-Rig Character.`,
        );
      }
    },
    [],
  );

  // Load previously uploaded active model from /viewer or /annotate seamlessly
  useEffect(() => {
    let cancelled = false;
    void loadActiveModelAsync().then((rec) => {
      if (cancelled || !rec) return;
      if (rec.cachedObject) {
        loadNewCharacter(cloneThreeObject(rec.cachedObject), rec.filename, true);
        return;
      }
      if (rec.buffer) {
        void parseLocalModelBuffer(rec.buffer, rec.filename).then((parsed) => {
          if (!cancelled) {
            loadNewCharacter(parsed.root, rec.filename, true);
          }
        });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [loadNewCharacter]);

  const commitSnapshot = useCallback((nextRig: EditorRig, nextWeights: EditorSkinWeights) => {
    setRig(nextRig);
    setWeights(nextWeights);
    historyRef.current.push({ rig: nextRig, weights: nextWeights });
    setHistoryTick((t) => t + 1);
  }, []);

  const handleUndo = useCallback(() => {
    const prev = historyRef.current.undo();
    if (!prev) return;
    setRig(prev.rig);
    setWeights(prev.weights);
    setHistoryTick((t) => t + 1);
    setBanner("Undid last rig edit.");
  }, []);

  const handleRedo = useCallback(() => {
    const next = historyRef.current.redo();
    if (!next) return;
    setRig(next.rig);
    setWeights(next.weights);
    setHistoryTick((t) => t + 1);
    setBanner("Redid rig edit.");
  }, []);

  // Keyboard Undo / Redo shortcuts (Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y)
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleRedo();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleUndo, handleRedo]);

  const selectedBone = useMemo(
    () => rig.bones.find((b) => b.name === selectedBoneName) ?? rig.bones[0],
    [rig.bones, selectedBoneName],
  );

  useEffect(() => {
    if (selectedBone) {
      setRenameDraft(selectedBone.displayName);
    }
  }, [selectedBone]);

  const lowConfBones = useMemo(
    () => getLowConfidenceBones(rig, confidenceThreshold),
    [rig, confidenceThreshold],
  );
  const allowedParents = useMemo(
    () => getAllowedParentNames(rig, selectedBoneName),
    [rig, selectedBoneName],
  );

  const handleReweight = useCallback(() => {
    const res = resolveSkinWeightsCached(cachedMesh, rig);
    commitSnapshot(rig, res.weights);
    setReweightMs(res.elapsedMs);
    setBanner(`Re-solved skin weights from cached mesh in ${res.elapsedMs.toFixed(1)} ms.`);
  }, [cachedMesh, rig, commitSnapshot]);

  async function handleFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      const parsed = await parseLocalModelBuffer(buf, file.name);
      setActiveModel({
        filename: file.name,
        format: parsed.format,
        fileSizeBytes: file.size,
        buffer: buf,
        nativeFaceCounts: parsed.nativeFaceCounts,
        cachedObject: parsed.root,
        updatedAt: Date.now(),
      });
      loadNewCharacter(parsed.root, file.name, true);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Failed to parse 3D file.");
    }
  }

  const handleAutoRigFromMarkers = useCallback(() => {
    const fittedRig = fitRigFromMarkers(markers, sourceObject);
    const solved = resolveSkinWeightsCached(cachedMesh, fittedRig);
    commitSnapshot(fittedRig, solved.weights);
    setReweightMs(solved.elapsedMs);
    setPoseRotations({});
    const canon = serializeRigCanonical(fittedRig, solved.weights);
    const nextId = `v${versions.length + 1}`;
    setVersions((prev) => [
      ...prev,
      {
        versionId: nextId,
        createdAt: new Date().toISOString(),
        note: "Auto-Rig from Markers",
        rig: fittedRig,
        weights: solved.weights,
        serializedCanonical: canon,
        hashSha: computeTextHash(canon),
      },
    ]);
    setMode("edit");
    setInspectorTab("joints");
    setShowSkeleton(true);
    setBanner(
      `Auto-rigged ${fittedRig.bones.length} H-Core bones from markers & solved skin weights in ${solved.elapsedMs.toFixed(1)} ms.`,
    );
  }, [markers, sourceObject, cachedMesh, commitSnapshot, versions.length]);

  function handleSaveVersion() {
    const canon = serializeRigCanonical(rig, weights);
    const nextId = `v${versions.length + 1}`;
    const entry: RigVersionEntry = {
      versionId: nextId,
      createdAt: new Date().toISOString(),
      note: versionNote.trim() || `Snapshot ${nextId}`,
      rig,
      weights,
      serializedCanonical: canon,
      hashSha: computeTextHash(canon),
    };
    setVersions((prev) => [...prev, entry]);
    setVersionNote("");
    setBanner(`Saved ${nextId} (${entry.hashSha}).`);
  }

  function handleRevertVersion(entry: RigVersionEntry) {
    commitSnapshot(entry.rig, entry.weights);
    setBanner(`Reverted byte-identically to ${entry.versionId} (sha=${entry.hashSha}).`);
  }

  function handleExportRigJson() {
    const json = serializeRigCanonical(rig, weights);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${modelTitle.replace(/\.[^.]+$/, "")}_rig.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const latestVersion = versions[versions.length - 1];
  const compareTarget = versions.find((v) => v.versionId === compareFromId) ?? versions[0];
  const currentAsVersion: RigVersionEntry = useMemo(() => {
    const canon = serializeRigCanonical(rig, weights);
    return {
      versionId: "current",
      createdAt: "",
      note: "Working",
      rig,
      weights,
      serializedCanonical: canon,
      hashSha: computeTextHash(canon),
    };
  }, [rig, weights]);

  const versionDiff = useMemo(
    () => (compareTarget ? diffRigVersions(compareTarget, currentAsVersion) : null),
    [compareTarget, currentAsVersion],
  );

  // Keep lint happy on historyTick trigger read
  const canUndo = historyTick >= 0 && historyRef.current.canUndo;
  const canRedo = historyTick >= 0 && historyRef.current.canRedo;
  const undoDepth = historyRef.current.undoDepth;
  const redoDepth = historyRef.current.redoDepth;

  const activePoseRot = poseRotations[selectedBoneName] ?? [0, 0, 0];

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#19191c] text-xs text-[#e2e2e7]">
      {/* Top Studio Header */}
      <header className="flex h-10 shrink-0 items-center justify-between gap-2 border-b border-[#111] bg-[#1d1d1f] px-3">
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1 rounded bg-[#28282c] px-2 py-0.5 text-[11px]">
            <Link href="/projects" className="px-1 text-[#b5b5be] hover:text-white">
              Projects
            </Link>
            <span className="text-[#4d4d55]">/</span>
            <Link href="/viewer" className="px-1 text-[#b5b5be] hover:text-white">
              3D Viewport
            </Link>
            <span className="text-[#4d4d55]">/</span>
            <Link href="/annotate" className="px-1 text-[#b5b5be] hover:text-white">
              Annotate
            </Link>
            <span className="text-[#4d4d55]">/</span>
            <span className="px-1 font-semibold text-sky-300">Rig Editor</span>
          </div>

          <label className="cursor-pointer rounded bg-[#2a2a30] px-2.5 py-1 text-[11px] hover:bg-[#383842]">
            Open 3D
            <input
              type="file"
              accept=".glb,.gltf,.obj"
              onChange={(e) => void handleFileUpload(e)}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            onClick={() => loadNewCharacter(createDefaultDemoHumanoidGroup(), "Canonical Demo Humanoid")}
            className="rounded bg-[#2a2a30] px-2 py-1 text-[11px] hover:bg-[#383842]"
          >
            Demo Humanoid
          </button>
        </div>

        {/* Center Mode Switch */}
        <div className="flex items-center gap-1 rounded bg-[#252529] p-0.5 text-[11px]">
          {(
            [
              ["markers", "Place Markers", "markers"],
              ["edit", "Edit Joints", "joints"],
              ["pose", "FK Pose", "pose"],
              ["weights", "Weights", "weights"],
            ] as const
          ).map(([m, label, tab]) => (
            <button
              key={m}
              type="button"
              onClick={() => {
                setMode(m);
                setInspectorTab(tab);
                if (m === "weights") setShowHeatmap(true);
                if (m === "markers") setPoseRotations({});
              }}
              className={`rounded px-2.5 py-1 font-medium ${
                mode === m ? "bg-[#4772b3] text-white" : "text-[#bdbdc7] hover:text-white"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Right Quick Actions */}
        <div className="flex items-center gap-1.5 text-[11px]">
          <button
            type="button"
            onClick={handleUndo}
            disabled={!canUndo}
            title={`Undo Ctrl+Z (${undoDepth}/${MAX_UNDO_STEPS})`}
            className="rounded bg-[#2a2a30] px-2 py-1 disabled:opacity-40"
          >
            Undo ({undoDepth})
          </button>
          <button
            type="button"
            onClick={handleRedo}
            disabled={!canRedo}
            title={`Redo Ctrl+Shift+Z (${redoDepth})`}
            className="rounded bg-[#2a2a30] px-2 py-1 disabled:opacity-40"
          >
            Redo ({redoDepth})
          </button>
          <button
            type="button"
            onClick={() => setShowSkeleton((s) => !s)}
            className={`rounded px-2 py-1 ${showSkeleton ? "bg-amber-600/80 text-white" : "bg-[#2a2a30]"}`}
          >
            Skeleton
          </button>
          <button
            type="button"
            onClick={() => setConfidenceOverlay((c) => !c)}
            className={`rounded px-2 py-1 ${confidenceOverlay ? "bg-rose-600 text-white" : "bg-[#2a2a30]"}`}
          >
            Confidence ({lowConfBones.length})
          </button>
          <button
            type="button"
            onClick={handleReweight}
            className="rounded bg-emerald-600 px-2.5 py-1 font-semibold text-white hover:bg-emerald-500"
          >
            Re-solve Weights ({reweightMs.toFixed(0)}ms)
          </button>
          <button
            type="button"
            onClick={handleExportRigJson}
            className="rounded bg-[#4772b3] px-2.5 py-1 font-semibold text-white hover:bg-[#5680c2]"
          >
            Export Rig JSON
          </button>
        </div>
      </header>

      {banner && (
        <div className="flex items-center justify-between border-b border-sky-900/60 bg-sky-950/60 px-3 py-1 text-[11px] text-sky-200">
          <span>{banner}</span>
          <button type="button" onClick={() => setBanner(null)} className="text-sky-300 hover:text-white">
            Dismiss
          </button>
        </div>
      )}

      {/* Main 3-Pane Studio */}
      <div className="flex min-h-0 flex-1">
        {/* Left Outliner + Low-Confidence Queue */}
        <aside className="flex w-64 shrink-0 flex-col border-r border-[#111] bg-[#212125]">
          <div className="border-b border-[#161619] p-2.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#8e8e99]">
              Active Character
            </div>
            <div className="truncate font-medium text-white">{modelTitle}</div>
            <div className="mt-1 text-[10px] text-[#9b9ba6]">
              H-Core ({rig.bones.length} bones) • {cachedMesh.vertexCount.toLocaleString()} verts
            </div>
          </div>

          {/* P3-26 Confidence Queue */}
          <div className="border-b border-[#161619] p-2.5">
            <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#8e8e99]">
              <span>Low-Confidence Queue</span>
              <span className="text-rose-300">{lowConfBones.length}</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={0.95}
              step={0.01}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
              className="mt-1.5 w-full accent-rose-500"
            />
            <div className="flex justify-between text-[10px] text-[#9b9ba6]">
              <span>Threshold</span>
              <span>{(confidenceThreshold * 100).toFixed(0)}%</span>
            </div>
            <div className="mt-1.5 max-h-28 space-y-1 overflow-y-auto">
              {lowConfBones.length === 0 ? (
                <div className="text-[10px] text-emerald-400">All joints above threshold.</div>
              ) : (
                lowConfBones.map((b) => (
                  <button
                    key={b.name}
                    type="button"
                    onClick={() => {
                      setSelectedBoneName(b.name);
                      setConfidenceOverlay(true);
                    }}
                    className="flex w-full items-center justify-between rounded bg-rose-950/50 px-2 py-1 text-left text-[11px] hover:bg-rose-900/60"
                  >
                    <span className="truncate text-rose-200">{b.displayName}</span>
                    <span className="font-mono text-[10px] text-rose-300">
                      {(b.confidence * 100).toFixed(0)}%
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>

          {/* Skeleton Tree */}
          <div className="min-h-0 flex-1 overflow-y-auto p-2">
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[#8e8e99]">
              Skeleton Hierarchy
            </div>
            <div className="space-y-0.5">
              {rig.bones.map((b) => {
                const isSel = b.name === selectedBoneName;
                const low = b.confidence < confidenceThreshold;
                return (
                  <button
                    key={b.name}
                    type="button"
                    onClick={() => setSelectedBoneName(b.name)}
                    className={`flex w-full items-center justify-between rounded px-2 py-1 text-left text-[11px] ${
                      isSel ? "bg-[#4772b3] text-white" : "hover:bg-[#2c2c32]"
                    }`}
                  >
                    <span className="truncate">
                      {b.parent ? "└ " : ""}
                      {b.displayName}
                    </span>
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        low ? "bg-rose-500" : "bg-emerald-500"
                      }`}
                    />
                  </button>
                );
              })}
            </div>
          </div>

          {/* M8 Closed Beta: Eligibility Gate & Explicit Opt-In Consent */}
          <div className="border-t border-[#161619] bg-[#1b1b1f] p-3 text-[11px]">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[#8e8e99]">
                Closed Beta Gate
              </span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                  rig.bones.length >= 24
                    ? "bg-emerald-950 text-emerald-300"
                    : "bg-amber-950 text-amber-300"
                }`}
              >
                {rig.bones.length >= 24 ? "Validator Ready" : "Review Required"}
              </span>
            </div>
            <label className="mt-2 flex cursor-pointer items-start gap-2 text-[10px] text-[#c7c7d1]">
              <input
                type="checkbox"
                checked={optInCorrectionCapture}
                onChange={(e) => {
                  const next = e.target.checked;
                  setOptInCorrectionCapture(next);
                  setBanner(
                    next
                      ? "Opted in: consented rig edits may enter the QA review queue."
                      : "Opt-in disabled: your rig edits will never be used for training.",
                  );
                }}
                className="mt-0.5 shrink-0 accent-sky-500"
              />
              <span>
                Opt in to anonymized rig-correction QA capture (default OFF; edits are never used
                for training without consent).
              </span>
            </label>
          </div>
        </aside>

        {/* Center 3D Canvas */}
        <main className="relative min-w-0 flex-1">
          <Canvas dpr={[1, 2]}>
            <RigScene
              sourceObject={sourceObject}
              cachedMesh={cachedMesh}
              rig={rig}
              weights={weights}
              poseRotations={poseRotations}
              mode={mode}
              markers={markers}
              selectedMarkerId={selectedMarkerId}
              selectedBoneName={selectedBoneName}
              selectedEndpoint={selectedEndpoint}
              showSkeleton={showSkeleton}
              showHeatmap={showHeatmap}
              confidenceOverlay={confidenceOverlay}
              confidenceThreshold={confidenceThreshold}
              onSelectBone={setSelectedBoneName}
              onSelectMarker={setSelectedMarkerId}
              onMoveMarker={(id, pos) =>
                setMarkers((prev) =>
                  updateRigMarker(prev, id, pos, {
                    mirrorSymmetry,
                    centerX: prev.groin[0],
                  }),
                )
              }
              onDragJointPreview={(pos) =>
                setRig((prev) =>
                  moveRigJoint(prev, selectedBoneName, selectedEndpoint, pos, { mirrorSymmetry }),
                )
              }
              onDragJointCommit={(pos) => {
                const moved = moveRigJoint(rig, selectedBoneName, selectedEndpoint, pos, {
                  mirrorSymmetry,
                });
                commitSnapshot(moved, weights);
              }}
            />
          </Canvas>
        </main>

        {/* Right Tabbed Rig Tools Panel */}
        <aside className="flex w-80 shrink-0 flex-col border-l border-[#111] bg-[#212125]">
          <div className="grid grid-cols-5 border-b border-[#161619] bg-[#1c1c20] text-[10px]">
            {(
              [
                ["markers", "Markers"],
                ["joints", "Joints"],
                ["pose", "FK Pose"],
                ["weights", "Weights"],
                ["versions", `Ver (${versions.length})`],
              ] as const
            ).map(([t, lbl]) => (
              <button
                key={t}
                type="button"
                onClick={() => {
                  setInspectorTab(t);
                  if (t === "markers") setMode("markers");
                  else if (t === "joints") setMode("edit");
                  else if (t === "pose") setMode("pose");
                  else if (t === "weights") {
                    setMode("weights");
                    setShowHeatmap(true);
                  }
                }}
                className={`py-2 font-medium ${
                  inspectorTab === t
                    ? "border-b-2 border-sky-400 text-white"
                    : "text-[#9b9ba6] hover:text-white"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
            {inspectorTab === "markers" && (
              <>
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">Mixamo Marker Guide</span>
                  <label className="flex items-center gap-1.5 text-[11px]">
                    <input
                      type="checkbox"
                      checked={mirrorSymmetry}
                      onChange={(e) => setMirrorSymmetry(e.target.checked)}
                    />
                    Symmetry
                  </label>
                </div>

                {/* Inline SVG Silhouette Diagram */}
                <div className="flex items-center justify-between gap-2 rounded border border-[#2f2f36] bg-[#17171a] p-2">
                  <svg viewBox="0 0 100 120" className="h-36 w-28 shrink-0">
                    {/* Silhouette */}
                    <circle cx="50" cy="12" r="8" fill="#2c2c34" />
                    <path
                      d="M44 21 L56 21 L63 32 L87 63 L82 66 L61 42 L58 63 L65 110 L58 110 L50 67 L42 110 L35 110 L42 63 L39 42 L18 66 L13 63 L37 32 Z"
                      fill="#2c2c34"
                    />
                    {DIAGRAM_MARKERS.map((dm) => {
                      const spec = RIG_MARKER_SPECS.find((s) => s.id === dm.id);
                      const color = spec?.color ?? "#38bdf8";
                      const active =
                        selectedMarkerId === dm.id ||
                        (spec?.mirroredId && selectedMarkerId === spec.mirroredId);
                      return (
                        <g
                          key={dm.id}
                          onClick={() => setSelectedMarkerId(dm.id)}
                          className="cursor-pointer"
                        >
                          <circle
                            cx={dm.cx}
                            cy={dm.cy}
                            r={active ? 4.4 : 3.2}
                            fill="none"
                            stroke={active ? "#ffffff" : color}
                            strokeWidth={active ? 1.8 : 1.4}
                          />
                          <circle cx={dm.cx} cy={dm.cy} r={1.8} fill={color} />
                          {dm.rx !== undefined && (
                            <>
                              <circle
                                cx={dm.rx}
                                cy={dm.cy}
                                r={active ? 4.4 : 3.2}
                                fill="none"
                                stroke={active ? "#ffffff" : color}
                                strokeWidth={active ? 1.8 : 1.4}
                              />
                              <circle cx={dm.rx} cy={dm.cy} r={1.8} fill={color} />
                            </>
                          )}
                        </g>
                      );
                    })}
                  </svg>

                  <div className="flex-1 space-y-1 text-[10px] text-[#c7c7d1]">
                    <div className="font-semibold text-white">Drag Rings on Mesh</div>
                    <p className="leading-relaxed text-[#9b9ba6]">
                      Grab any color ring directly in the 3D viewport. Snaps automatically to the
                      interior centerline.
                    </p>
                    <button
                      type="button"
                      onClick={() => {
                        setMarkers(estimateInitialRigMarkers(sourceObject));
                        setBanner("Reset markers to automatic mesh estimate.");
                      }}
                      className="w-full rounded bg-[#2d2d35] py-1 text-[10px] hover:bg-[#3a3a45]"
                    >
                      Reset Auto-Markers
                    </button>
                  </div>
                </div>

                {/* Clickable Marker List */}
                <div className="space-y-1">
                  {RIG_MARKER_SPECS.filter((s) => s.side !== "R").map((spec) => {
                    const pos = markers[spec.id];
                    const isActive =
                      selectedMarkerId === spec.id ||
                      (spec.mirroredId !== null && selectedMarkerId === spec.mirroredId);
                    return (
                      <button
                        key={spec.id}
                        type="button"
                        onClick={() => setSelectedMarkerId(spec.id)}
                        className={`flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-[11px] ${
                          isActive
                            ? "border border-sky-500/60 bg-[#283549] text-white"
                            : "bg-[#1a1a1e] text-[#c7c7d1] hover:bg-[#24242a]"
                        }`}
                      >
                        <div className="flex items-center gap-2">
                          <span
                            className="h-2.5 w-2.5 shrink-0 rounded-full border border-white/40"
                            style={{ backgroundColor: spec.color }}
                          />
                          <div>
                            <div className="font-medium leading-tight">
                              {spec.mirroredId ? `${spec.label.replace(" (L)", "")} (L / R)` : spec.label}
                            </div>
                            <div className="text-[9px] text-[#8e8e99]">{spec.hint}</div>
                          </div>
                        </div>
                        <span className="font-mono text-[9px] text-[#8e8e99]">
                          y={pos[1].toFixed(2)}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <button
                  type="button"
                  onClick={handleAutoRigFromMarkers}
                  className="w-full rounded bg-emerald-600 py-2 text-[11px] font-semibold text-white shadow hover:bg-emerald-500"
                >
                  Auto-Rig Character →
                </button>
              </>
            )}

            {inspectorTab === "joints" && selectedBone && (
              <>
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">{selectedBone.name}</span>
                  <label className="flex items-center gap-1.5 text-[11px]">
                    <input
                      type="checkbox"
                      checked={mirrorSymmetry}
                      onChange={(e) => setMirrorSymmetry(e.target.checked)}
                    />
                    X-Mirror
                  </label>
                </div>

                {/* Head / Tail Endpoint Toggle */}
                <div className="grid grid-cols-2 gap-1 rounded bg-[#18181b] p-1">
                  {(["head", "tail"] as const).map((ep) => (
                    <button
                      key={ep}
                      type="button"
                      onClick={() => setSelectedEndpoint(ep)}
                      className={`rounded py-1 capitalize ${
                        selectedEndpoint === ep ? "bg-[#4772b3] text-white" : "text-[#aaa]"
                      }`}
                    >
                      Move {ep}
                    </button>
                  ))}
                </div>

                {/* Numeric X/Y/Z Position */}
                <div className="grid grid-cols-3 gap-1.5">
                  {([0, 1, 2] as const).map((axis) => {
                    const pt =
                      selectedEndpoint === "head" ? selectedBone.head : selectedBone.tail;
                    return (
                      <label key={axis} className="block text-[10px] text-[#9b9ba6]">
                        {["X", "Y", "Z"][axis]}
                        <input
                          type="number"
                          step={0.01}
                          value={Number(pt[axis].toFixed(3))}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            if (!Number.isFinite(val)) return;
                            const nxt: Vec3 = [...pt] as Vec3;
                            nxt[axis] = val;
                            const moved = moveRigJoint(
                              rig,
                              selectedBone.name,
                              selectedEndpoint,
                              nxt,
                              { mirrorSymmetry },
                            );
                            commitSnapshot(moved, weights);
                          }}
                          className="mt-0.5 w-full rounded bg-[#161619] px-1.5 py-1 text-white"
                        />
                      </label>
                    );
                  })}
                </div>

                {/* Roll Edit */}
                <div>
                  <div className="flex justify-between text-[11px]">
                    <span>Roll Angle</span>
                    <span className="font-mono">{selectedBone.rollDeg.toFixed(1)}°</span>
                  </div>
                  <input
                    type="range"
                    min={-180}
                    max={179}
                    step={1}
                    value={selectedBone.rollDeg}
                    onChange={(e) => {
                      const next = setRigBoneRoll(
                        rig,
                        selectedBone.name,
                        Number(e.target.value),
                        { mirrorSymmetry },
                      );
                      commitSnapshot(next, weights);
                    }}
                    className="mt-1 w-full accent-sky-400"
                  />
                </div>

                {/* Display Rename */}
                <div>
                  <div className="text-[10px] uppercase text-[#8e8e99]">Display Name</div>
                  <div className="mt-1 flex gap-1">
                    <input
                      type="text"
                      value={renameDraft}
                      onChange={(e) => setRenameDraft(e.target.value)}
                      className="min-w-0 flex-1 rounded bg-[#161619] px-2 py-1 text-white"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        try {
                          const next = renameRigBone(rig, selectedBone.name, renameDraft);
                          commitSnapshot(next, weights);
                          setBanner(`Renamed '${selectedBone.name}' -> '${renameDraft}'.`);
                        } catch (err) {
                          setBanner(err instanceof Error ? err.message : "Rename failed.");
                        }
                      }}
                      className="rounded bg-[#34343c] px-2 py-1 hover:bg-[#44444e]"
                    >
                      Rename
                    </button>
                  </div>
                </div>

                {/* Template-Guarded Reparent */}
                <div>
                  <div className="text-[10px] uppercase text-[#8e8e99]">
                    Parent (Template Limits)
                  </div>
                  <select
                    disabled={selectedBone.parent === null}
                    value={selectedBone.parent ?? ""}
                    onChange={(e) => {
                      try {
                        const next = reparentRigBone(rig, selectedBone.name, e.target.value);
                        commitSnapshot(next, weights);
                        setBanner(`Reparented '${selectedBone.name}' under '${e.target.value}'.`);
                      } catch (err) {
                        setBanner(err instanceof Error ? err.message : "Reparent failed.");
                      }
                    }}
                    className="mt-1 w-full rounded bg-[#161619] px-2 py-1 text-white disabled:opacity-50"
                  >
                    {selectedBone.parent === null ? (
                      <option value="">(Root: hips)</option>
                    ) : (
                      allowedParents.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))
                    )}
                  </select>
                </div>
              </>
            )}

            {inspectorTab === "pose" && (
              <>
                <div className="text-[10px] font-semibold uppercase text-[#8e8e99]">
                  Preset FK Test Poses
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {FK_PRESET_POSES.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => {
                        setMode("pose");
                        setPoseRotations(preset.rotations);
                      }}
                      className="rounded bg-[#2b2b32] px-2 py-1.5 text-left hover:bg-[#3a3a45]"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>

                <div className="border-t border-[#161619] pt-2">
                  <div className="mb-1 flex justify-between">
                    <span className="font-semibold text-white">{selectedBoneName} FK</span>
                    <button
                      type="button"
                      onClick={() => setPoseRotations({})}
                      className="text-sky-400 hover:underline"
                    >
                      Reset All
                    </button>
                  </div>
                  {(["Rx", "Ry", "Rz"] as const).map((lbl, idx) => (
                    <div key={lbl} className="mt-1.5">
                      <div className="flex justify-between text-[10px] text-[#9b9ba6]">
                        <span>{lbl}</span>
                        <span>{(activePoseRot[idx] ?? 0).toFixed(0)}°</span>
                      </div>
                      <input
                        type="range"
                        min={-120}
                        max={120}
                        step={1}
                        value={activePoseRot[idx] ?? 0}
                        onChange={(e) => {
                          setMode("pose");
                          const nextVec: Vec3 = [...activePoseRot] as Vec3;
                          nextVec[idx] = Number(e.target.value);
                          setPoseRotations((prev) => ({ ...prev, [selectedBoneName]: nextVec }));
                        }}
                        className="w-full accent-sky-400"
                      />
                    </div>
                  ))}
                </div>
              </>
            )}

            {inspectorTab === "weights" && (
              <>
                <label className="flex items-center justify-between rounded bg-[#2a2a31] px-2.5 py-2">
                  <span>Per-Bone Weight Heatmap</span>
                  <input
                    type="checkbox"
                    checked={showHeatmap}
                    onChange={(e) => {
                      setShowHeatmap(e.target.checked);
                      if (e.target.checked) setConfidenceOverlay(false);
                    }}
                  />
                </label>

                <button
                  type="button"
                  onClick={() => {
                    const smoothed = smoothRigWeights(weights, cachedMesh, {
                      boneId: selectedBone?.id,
                      iterations: 2,
                      alpha: 0.35,
                    });
                    commitSnapshot(rig, smoothed);
                    setBanner(`Smoothed weights around '${selectedBoneName}'.`);
                  }}
                  className="w-full rounded bg-[#2e2e36] px-3 py-1.5 text-left hover:bg-[#3c3c46]"
                >
                  Smooth Selected Bone Weights
                </button>

                <button
                  type="button"
                  onClick={() => {
                    const norm = normalizeRigWeights(weights);
                    commitSnapshot(rig, norm);
                    setBanner("Normalized all skin weights to exact unit simplex sum.");
                  }}
                  className="w-full rounded bg-[#2e2e36] px-3 py-1.5 text-left hover:bg-[#3c3c46]"
                >
                  Normalize All Weights
                </button>

                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      const m = mirrorRigWeights(weights, cachedMesh, rig, "L_to_R");
                      commitSnapshot(rig, m);
                      setBanner("Mirrored skin weights L → R.");
                    }}
                    className="rounded bg-[#2e2e36] px-2 py-1.5 hover:bg-[#3c3c46]"
                  >
                    Mirror L → R
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const m = mirrorRigWeights(weights, cachedMesh, rig, "R_to_L");
                      commitSnapshot(rig, m);
                      setBanner("Mirrored skin weights R → L.");
                    }}
                    className="rounded bg-[#2e2e36] px-2 py-1.5 hover:bg-[#3c3c46]"
                  >
                    Mirror R → L
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleReweight}
                  className="w-full rounded bg-emerald-600 px-3 py-2 font-semibold text-white hover:bg-emerald-500"
                >
                  Re-solve Cached Weights ({reweightMs.toFixed(1)} ms)
                </button>
              </>
            )}

            {inspectorTab === "versions" && (
              <>
                <div className="flex gap-1">
                  <input
                    type="text"
                    placeholder="Version note..."
                    value={versionNote}
                    onChange={(e) => setVersionNote(e.target.value)}
                    className="min-w-0 flex-1 rounded bg-[#161619] px-2 py-1 text-white"
                  />
                  <button
                    type="button"
                    onClick={handleSaveVersion}
                    className="rounded bg-[#4772b3] px-2.5 py-1 font-medium text-white hover:bg-[#5680c2]"
                  >
                    Save
                  </button>
                </div>

                <div className="space-y-1.5">
                  {versions.map((ver) => (
                    <div
                      key={ver.versionId}
                      className="flex items-center justify-between rounded border border-[#2f2f37] bg-[#1a1a1e] px-2 py-1.5"
                    >
                      <div className="min-w-0">
                        <div className="font-semibold text-white">
                          {ver.versionId} • {ver.note}
                        </div>
                        <div className="font-mono text-[10px] text-[#8d8d98]">
                          sha={ver.hashSha}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleRevertVersion(ver)}
                        className="rounded bg-[#2e2e36] px-2 py-1 text-[10px] hover:bg-[#4772b3] hover:text-white"
                      >
                        Revert
                      </button>
                    </div>
                  ))}
                </div>

                <div className="border-t border-[#161619] pt-2">
                  <div className="text-[10px] font-semibold uppercase text-[#8e8e99]">
                    Diff vs Baseline Snapshot ({latestVersion?.versionId})
                  </div>
                  <select
                    value={compareFromId}
                    onChange={(e) => setCompareFromId(e.target.value)}
                    className="mt-1 w-full rounded bg-[#161619] px-2 py-1 text-white"
                  >
                    {versions.map((v) => (
                      <option key={v.versionId} value={v.versionId}>
                        Compare {v.versionId} → working
                      </option>
                    ))}
                  </select>
                  {versionDiff && (
                    <div className="mt-2 space-y-1 rounded bg-[#161619] p-2 text-[10px] text-[#c7c7d1]">
                      <div>Moved bones: {versionDiff.movedBones.length}</div>
                      <div>Roll changes: {versionDiff.rollChangedBones.length}</div>
                      <div>Reparented: {versionDiff.reparentedBones.length}</div>
                      <div>Weight L1 delta: {versionDiff.meanWeightL1.toFixed(5)}</div>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* M8 Closed Beta: Eligibility Gate & Explicit Opt-In Consent */}
          <div className="border-t border-[#161619] bg-[#1b1b1f] p-3 text-[11px]">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[#8e8e99]">
                Closed Beta Gate
              </span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                  rig.bones.length >= 24
                    ? "bg-emerald-950 text-emerald-300"
                    : "bg-amber-950 text-amber-300"
                }`}
              >
                {rig.bones.length >= 24 ? "Validator Ready" : "Review Required"}
              </span>
            </div>
            <label className="mt-2 flex cursor-pointer items-start gap-2 text-[10px] text-[#c7c7d1]">
              <input
                type="checkbox"
                checked={optInCorrectionCapture}
                onChange={(e) => {
                  const next = e.target.checked;
                  setOptInCorrectionCapture(next);
                  setBanner(
                    next
                      ? "Opted in: consented rig edits may enter the QA review queue."
                      : "Opt-in disabled: your rig edits will never be used for training.",
                  );
                }}
                className="mt-0.5 shrink-0 accent-sky-500"
              />
              <span>
                Opt in to anonymized rig-correction QA capture (default OFF; edits are never used
                for training without consent).
              </span>
            </label>
          </div>
        </aside>
      </div>
    </div>
  );
}
