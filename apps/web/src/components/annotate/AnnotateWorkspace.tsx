"use client";

import { Canvas } from "@react-three/fiber";
import Link from "next/link";
import { type ChangeEvent, useCallback, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { AnnotateScene } from "@/components/annotate/AnnotateScene";
import {
  type AnnotationDocument,
  type AnnotationMode,
  CANONICAL_HUMANOID_LANDMARKS,
  CANONICAL_JOINT_PARENTS,
  type QaVerdict,
  createInitialAnnotationDocument,
  mirrorLeftToRight,
  paintMeshWeights,
  parseAnnotationDocument,
  runAnnotationQaChecks,
  serializeAnnotationDocument,
} from "@/lib/annotations";
import { createDefaultDemoHumanoidGroup } from "@/lib/viewport";

const TABS: Array<{ id: AnnotationMode; label: string }> = [
  { id: "landmarks", label: "Landmarks (22)" },
  { id: "joints", label: "Joints" },
  { id: "weights", label: "Weights" },
  { id: "qa", label: "QA" },
];

export function AnnotateWorkspace() {
  const [rootObject, setRootObject] = useState<THREE.Object3D>(() =>
    createDefaultDemoHumanoidGroup(),
  );
  const [doc, setDoc] = useState<AnnotationDocument>(() =>
    createInitialAnnotationDocument("Canonical Demo Humanoid", true),
  );
  const [mode, setMode] = useState<AnnotationMode>("landmarks");
  const [activeLandmarkId, setActiveLandmarkId] = useState<string>("head_top");
  const [activeBoneId, setActiveBoneId] = useState<string>("pelvis");
  const [brushRadius, setBrushRadius] = useState<number>(0.22);
  const [brushStrength, setBrushStrength] = useState<number>(0.6);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const qaResult = useMemo(() => runAnnotationQaChecks(doc), [doc]);

  const handleSurfaceClick = useCallback(
    (point: THREE.Vector3) => {
      if (mode === "landmarks") {
        setDoc((prev) => {
          const placedCoords: [number, number, number] = [
            Number(point.x.toFixed(4)),
            Number(point.y.toFixed(4)),
            Number(point.z.toFixed(4)),
          ];
          const nextLandmarks = {
            ...prev.landmarks,
            [activeLandmarkId]: {
              id: activeLandmarkId,
              xyz: placedCoords,
              confidence: prev.landmarks[activeLandmarkId]?.confidence ?? 0.95,
              method: "manual" as const,
            },
          };
          const parentLink = CANONICAL_JOINT_PARENTS.find((j) => j.id === activeLandmarkId);
          const nextJoints = {
            ...prev.joints,
            [activeLandmarkId]: {
              id: activeLandmarkId,
              parent: parentLink?.parent ?? null,
              head: placedCoords,
              rollDeg: prev.joints[activeLandmarkId]?.rollDeg ?? 0,
            },
          };
          return { ...prev, landmarks: nextLandmarks, joints: nextJoints };
        });
        setStatusMessage(`Placed landmark ${activeLandmarkId}.`);
      } else if (mode === "weights") {
        setDoc((prev) => ({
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
    [activeBoneId, activeLandmarkId, brushRadius, brushStrength, mode, rootObject],
  );

  async function handleModelUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const buffer = await file.arrayBuffer();
    const loader = new GLTFLoader();
    loader.parse(
      buffer,
      "",
      (gltf) => {
        setRootObject(gltf.scene);
        setDoc(createInitialAnnotationDocument(file.name, false));
        setStatusMessage(`Loaded ${file.name} for ground-truth annotation.`);
      },
      (err) => {
        setStatusMessage(err instanceof Error ? err.message : "Failed to parse GLB/GLTF.");
      },
    );
  }

  async function handleImportJson(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      setDoc(parseAnnotationDocument(text));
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

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-neutral-950 text-xs text-neutral-200 select-none">
      <Canvas camera={{ fov: 45, near: 0.01, far: 100, position: [1.8, 1.3, 2.4] }}>
        <AnnotateScene
          rootObject={rootObject}
          doc={doc}
          mode={mode}
          activeLandmarkId={activeLandmarkId}
          activeBoneId={activeBoneId}
          onSurfaceClick={handleSurfaceClick}
        />
      </Canvas>

      {/* Top bar */}
      <div className="pointer-events-none absolute top-4 left-4 z-10 flex items-center gap-3">
        <div className="pointer-events-auto flex items-center gap-3 rounded-xl border border-neutral-800 bg-neutral-950/90 px-3 py-2 backdrop-blur">
          <Link href="/viewer" className="font-medium text-neutral-300 hover:text-white">
            ← 3D Viewer
          </Link>
          <span aria-hidden="true" className="h-4 w-px bg-neutral-800" />
          <span className="font-semibold text-neutral-100">Ground-Truth Annotation Studio</span>
          <label className="cursor-pointer rounded border border-neutral-700 px-2 py-1 hover:bg-neutral-800">
            Load GLB
            <input
              type="file"
              accept=".glb,.gltf"
              onChange={(e) => void handleModelUpload(e)}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            onClick={handleExportJson}
            className="rounded bg-sky-500 px-2.5 py-1 font-semibold text-neutral-950 hover:bg-sky-400"
          >
            Export JSON
          </button>
          <label className="cursor-pointer rounded border border-neutral-700 px-2 py-1 hover:bg-neutral-800">
            Import JSON
            <input
              type="file"
              accept=".json"
              onChange={(e) => void handleImportJson(e)}
              className="sr-only"
            />
          </label>
        </div>
        {statusMessage ? (
          <span className="pointer-events-auto rounded-lg border border-neutral-800 bg-neutral-950/90 px-3 py-2 text-sky-300">
            {statusMessage}
          </span>
        ) : null}
      </div>

      {/* Right Annotation Studio Panel */}
      <aside className="absolute top-4 right-4 z-10 flex max-h-[calc(100vh-2rem)] w-88 flex-col gap-3 overflow-y-auto rounded-xl border border-neutral-800 bg-neutral-950/92 p-4 backdrop-blur">
        <div className="flex items-center justify-between border-b border-neutral-800 pb-2">
          <h1 className="truncate text-sm font-semibold text-neutral-100">{doc.assetName}</h1>
          <span className="rounded bg-neutral-800 px-2 py-0.5 font-mono text-[10px]">
            {qaResult.landmarkCoverage}
          </span>
        </div>

        <div role="tablist" className="grid grid-cols-4 gap-1 rounded-lg bg-neutral-900 p-1">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={mode === tab.id}
              onClick={() => setMode(tab.id)}
              className={`rounded-md py-1.5 text-[11px] font-medium ${
                mode === tab.id
                  ? "bg-sky-500 text-neutral-950"
                  : "text-neutral-300 hover:bg-neutral-800"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {mode === "landmarks" ? (
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() =>
                  setDoc((prev) => ({
                    ...prev,
                    landmarks: mirrorLeftToRight(prev.landmarks),
                  }))
                }
                className="rounded border border-emerald-700 bg-emerald-950/50 px-2.5 py-1 text-[11px] text-emerald-200 hover:bg-emerald-900/50"
              >
                Mirror L → R
              </button>
              <button
                type="button"
                onClick={() => setDoc(createInitialAnnotationDocument(doc.assetName, true))}
                className="rounded border border-neutral-700 px-2.5 py-1 text-[11px] text-neutral-300 hover:bg-neutral-800"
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
              {CANONICAL_HUMANOID_LANDMARKS.map((spec) => {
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
    </div>
  );
}
