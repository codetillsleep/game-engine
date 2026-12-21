"use client";

import { Canvas } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { AutoRiggerModal, type AutoRiggerStep } from "@/components/rig/AutoRiggerModal";
import { type RigCameraPresetView, RigScene } from "@/components/rig/RigScene";
import { loadActiveModelAsync, setActiveModel } from "@/lib/activeModelStore";
import {
  type AnimationCategory,
  type AnimationPlaybackParams,
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
  type RigAnimationClip,
} from "@/lib/rigAnimations";
import {
  bakeFlattenTiptoePose,
  buildCachedRigMesh,
  checkCharacterRiggability,
  detectTiptoeFootPitch,
  type EditorRig,
  type EditorSkinWeights,
  estimateInitialRigMarkers,
  extractEmbeddedRigFromObject,
  fitInitialHCoreRig,
  fitMixamoRigFromMarkers,
  type MixamoSkeletonLod,
  resolveSkinWeightsCached,
  type RiggabilityReport,
  type RigMarkerSet,
} from "@/lib/rigEditor";
import {
  buildRigExportFilename,
  exportRiggedCharacterToGlb,
  exportRiggedCharacterToObj,
  type TargetBoneNaming,
} from "@/lib/rigExport";
import {
  CANONICAL_RETARGET_BONE_OPTIONS,
  createSampleBvhMotion,
  DEFAULT_RETARGET_SETTINGS,
  type ImportedMotionSession,
  importMotionFromBvhText,
  importMotionFromFile,
  type MotionRetargetSettings,
  rebuildImportedMotionSession,
  type RetargetGroundOverride,
} from "@/lib/rigRetarget";
import {
  centerObjectXZ,
  cloneThreeObject,
  createDefaultDemoHumanoidGroup,
  normalizeAndFloorCharacter,
  parseLocalModelBuffer,
  rotateObject90,
} from "@/lib/viewport";

type TopBrowseTab = "animations" | "characters";
type ExportFormatChoice = "glb" | "obj";

const CATEGORY_TABS: Array<{ id: "all" | AnimationCategory; label: string }> = [
  { id: "all", label: "All" },
  { id: "imported", label: "Imported" },
  { id: "idle", label: "Idle" },
  { id: "locomotion", label: "Walk/Run" },
  { id: "combat", label: "Combat" },
  { id: "action", label: "Action" },
  { id: "pose", label: "Bind" },
];

const POSE_PREVIEW_PATHS: Record<string, string> = {
  t_pose: "M50 18 L50 52 M24 34 L76 34 M50 52 L42 84 M50 52 L58 84",
  breathing_idle: "M50 18 L50 52 M36 33 L32 54 M64 33 L68 54 M36 33 L64 33 M50 52 L43 84 M50 52 L57 84",
  happy_idle: "M50 18 L51 50 M34 32 L28 46 L35 50 M66 32 L72 46 L65 50 M34 32 L66 32 M51 50 L41 84 M51 50 L60 84",
  standard_walk: "M48 18 L50 50 M36 32 L28 48 M64 32 L71 42 M36 32 L64 32 M50 50 L38 68 L34 84 M50 50 L60 66 L68 83",
  runway_stride: "M50 18 L49 51 M36 32 L32 52 M64 32 L69 50 M36 32 L64 32 M49 51 L46 84 M49 51 L55 68 L52 84",
  athletic_run: "M54 20 L48 50 M36 32 L26 42 L34 48 M64 32 L74 28 L78 40 M36 32 L64 32 M48 50 L66 60 L60 78 M48 50 L32 66 L24 80",
  jump_loop: "M50 16 L50 46 M36 30 L24 14 M64 30 L76 14 M36 30 L64 30 M50 46 L38 62 L44 76 M50 46 L62 62 L56 76",
  friendly_wave: "M50 18 L50 52 M36 33 L24 22 L20 12 M64 33 L69 54 M36 33 L64 33 M50 52 L44 84 M50 52 L56 84",
  boxing_combo: "M52 20 L49 52 M36 34 L20 34 L14 32 M64 34 L72 40 L60 36 M36 34 L64 34 M49 52 L38 68 L36 84 M49 52 L60 68 L64 84",
  hero_squat: "M52 28 L47 56 M36 38 L22 38 M64 38 L78 38 M36 38 L64 38 M47 56 L36 68 L41 84 M47 56 L60 68 L57 84",
  victory_cheer: "M50 16 L50 50 M36 32 L24 14 M64 32 L76 14 M36 32 L64 32 M50 50 L43 84 M50 50 L57 84",
  hip_hop_groove: "M48 18 L51 50 M36 32 L26 44 L36 48 M64 32 L74 44 L64 48 M36 32 L64 32 M51 50 L40 68 L44 84 M51 50 L62 66 L58 84",
};

export function RigWorkspace() {
  const initialGroup = useMemo(() => createDefaultDemoHumanoidGroup(), []);
  const [rawSourceObject, setRawSourceObject] = useState<THREE.Object3D>(initialGroup);
  const [sourceObject, setSourceObject] = useState<THREE.Object3D>(initialGroup);
  const [modelTitle, setModelTitle] = useState<string>("Demo Humanoid");

  const [hasLoadedCharacter, setHasLoadedCharacter] = useState<boolean>(false);
  const [hasRiggedCharacter, setHasRiggedCharacter] = useState<boolean>(false);
  const [riggability, setRiggability] = useState<RiggabilityReport | null>(null);

  // Active rigged character in main Mixamo Studio
  const cachedMesh = useMemo(() => buildCachedRigMesh(sourceObject), [sourceObject]);
  const [rig, setRig] = useState<EditorRig>(() => fitInitialHCoreRig(initialGroup));
  const [weights, setWeights] = useState<EditorSkinWeights>(
    () =>
      resolveSkinWeightsCached(buildCachedRigMesh(initialGroup), fitInitialHCoreRig(initialGroup))
        .weights,
  );

  // Auto-Rigger Modal workflow state
  const [autoRiggerOpen, setAutoRiggerOpen] = useState<boolean>(true);
  const [autoRiggerStep, setAutoRiggerStep] = useState<AutoRiggerStep>("upload");
  const [markers, setMarkers] = useState<RigMarkerSet>(() => estimateInitialRigMarkers(initialGroup));
  const [mirrorSymmetry, setMirrorSymmetry] = useState<boolean>(true);
  const [flattenTiptoeFeet, setFlattenTiptoeFeet] = useState<boolean>(true);
  const [skeletonLod, setSkeletonLod] = useState<MixamoSkeletonLod>("standard_65");
  const [draftObject, setDraftObject] = useState<THREE.Object3D | null>(null);
  const [draftRig, setDraftRig] = useState<EditorRig | null>(null);
  const [draftWeights, setDraftWeights] = useState<EditorSkinWeights | null>(null);
  const [draftBakeSummary, setDraftBakeSummary] = useState<string | null>(null);

  const tiptoeInfo = useMemo(
    () => (hasLoadedCharacter ? detectTiptoeFootPitch(rawSourceObject, markers) : { isTiptoe: false, pitchDegL: 0, pitchDegR: 0, maxPitchDeg: 0 }),
    [hasLoadedCharacter, rawSourceObject, markers],
  );
  const reviewObject = draftObject ?? rawSourceObject;
  const reviewCachedMesh = useMemo(
    () => (draftObject ? buildCachedRigMesh(draftObject) : buildCachedRigMesh(rawSourceObject)),
    [draftObject, rawSourceObject],
  );

  // Mixamo Studio navigation & animation playback state
  const [topTab, setTopTab] = useState<TopBrowseTab>("animations");
  const [animSearch, setAnimSearch] = useState<string>("");
  const [charSearch, setCharSearch] = useState<string>("");
  const [animCategory, setAnimCategory] = useState<"all" | AnimationCategory>("all");
  const [importedSessions, setImportedSessions] = useState<ImportedMotionSession[]>([]);
  const [isMotionDragOver, setIsMotionDragOver] = useState<boolean>(false);
  const [boneMapperOpen, setBoneMapperOpen] = useState<boolean>(false);
  const [activeClipId, setActiveClipId] = useState<string>("breathing_idle");
  const motionInputRef = useRef<HTMLInputElement | null>(null);
  const [animationParams, setAnimationParams] = useState<AnimationPlaybackParams>(
    DEFAULT_ANIMATION_PARAMS,
  );
  const [dqsBlend, setDqsBlend] = useState<number>(0.5);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [manualPhase, setManualPhase] = useState<number>(0);
  const [displayPhase, setDisplayPhase] = useState<number>(0);

  // Viewport visual controls
  const [showSkeleton, setShowSkeleton] = useState<boolean>(false);
  const [showHeatmap, setShowHeatmap] = useState<boolean>(false);
  const [selectedBoneName, setSelectedBoneName] = useState<string>("upper_arm_L");
  const [wireframe, setWireframe] = useState<boolean>(false);
  const [cameraPreset, setCameraPreset] = useState<{
    view: RigCameraPresetView;
    nonce: number;
  } | null>(null);

  // Download modal state
  const [exportModalOpen, setExportModalOpen] = useState<boolean>(false);
  const [exportFormat, setExportFormat] = useState<ExportFormatChoice>("glb");
  const [glbExportMode, setGlbExportMode] = useState<"current" | "all" | "rest">("current");
  const [exportNaming, setExportNaming] = useState<TargetBoneNaming>("mixamo");
  const [exportFps, setExportFps] = useState<number>(30);
  const [objPoseMode, setObjPoseMode] = useState<"current" | "rest">("current");
  const [isExporting, setIsExporting] = useState<boolean>(false);

  const [banner, setBanner] = useState<string | null>(null);

  const importedClips = useMemo(
    () => importedSessions.map((s) => s.clip),
    [importedSessions],
  );

  const activeImportedSession = useMemo(
    () => importedSessions.find((s) => s.id === activeClipId) ?? null,
    [importedSessions, activeClipId],
  );

  const allClips = useMemo(
    () => [...importedClips, ...RIG_ANIMATION_CLIPS],
    [importedClips],
  );

  const activeClip: RigAnimationClip | null = useMemo(
    () => allClips.find((c) => c.id === activeClipId) ?? allClips[0] ?? null,
    [allClips, activeClipId],
  );

  const filteredClips = useMemo(() => {
    const q = animSearch.trim().toLowerCase();
    return allClips.filter((clip) => {
      if (animCategory !== "all" && clip.category !== animCategory) return false;
      if (!q) return true;
      return (
        clip.name.toLowerCase().includes(q) ||
        clip.description.toLowerCase().includes(q) ||
        clip.badge.toLowerCase().includes(q)
      );
    });
  }, [allClips, animSearch, animCategory]);

  const handleImportMotionFiles = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const added: ImportedMotionSession[] = [];
    const notes: string[] = [];
    const errors: string[] = [];
    for (const file of Array.from(files)) {
      try {
        const res = await importMotionFromFile(file);
        added.push(...res.sessions);
        const first = res.sessions[0];
        if (first) {
          notes.push(
            `Imported '${first.clip.name}' (${first.mappedBoneNames.length} mapped bones, ${first.clip.durationSec.toFixed(1)}s${res.sessions.length > 1 ? `, +${res.sessions.length - 1} more` : ""}).`,
          );
        }
      } catch (err) {
        errors.push(err instanceof Error ? err.message : `Failed to import '${file.name}'.`);
      }
    }
    if (added.length > 0) {
      setImportedSessions((prev) => [...added, ...prev]);
      const firstAdded = added[0]!;
      setActiveClipId(firstAdded.id);
      setManualPhase(0);
      setDisplayPhase(0);
      setIsPlaying(true);
      setTopTab("animations");
    }
    if (errors.length > 0 && notes.length > 0) {
      setBanner(`${notes.join(" ")} | Error: ${errors.join(" ")}`);
    } else if (errors.length > 0) {
      setBanner(errors.join(" "));
    } else if (notes.length > 0) {
      setBanner(notes.join(" "));
    }
  }, []);

  const handleLoadSampleBvh = useCallback(() => {
    try {
      const sample = createSampleBvhMotion();
      const res = importMotionFromBvhText(sample.bvhText, sample.fileName);
      const first = res.sessions[0];
      if (!first) return;
      setImportedSessions((prev) => [first, ...prev]);
      setActiveClipId(first.id);
      setManualPhase(0);
      setDisplayPhase(0);
      setIsPlaying(true);
      setTopTab("animations");
      setBanner(
        `Loaded sample BVH '${first.clip.name}' (${first.mappedBoneNames.length} mapped bones, ${first.clip.durationSec.toFixed(1)}s).`,
      );
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Failed to load sample BVH.");
    }
  }, []);

  const handleUpdateRetargetSettings = useCallback(
    (sessionId: string, patch: Partial<MotionRetargetSettings>) => {
      setImportedSessions((prev) =>
        prev.map((s) =>
          s.id === sessionId ? rebuildImportedMotionSession(s, { settings: patch }) : s,
        ),
      );
    },
    [],
  );

  const handleUpdateBoneOverride = useCallback(
    (sessionId: string, rawName: string, canonicalName: string) => {
      setImportedSessions((prev) =>
        prev.map((s) => {
          if (s.id !== sessionId) return s;
          const nextMap = { ...s.customBoneMap, [rawName]: canonicalName };
          return rebuildImportedMotionSession(s, { customBoneMap: nextMap });
        }),
      );
    },
    [],
  );

  const handleResetBoneOverrides = useCallback((sessionId: string) => {
    setImportedSessions((prev) =>
      prev.map((s) =>
        s.id === sessionId ? rebuildImportedMotionSession(s, { customBoneMap: {} }) : s,
      ),
    );
  }, []);

  const adoptCharacterIntoAutoRigger = useCallback(
    (obj: THREE.Object3D, title: string, opts?: { skipEmbedded?: boolean }) => {
      const nextCached = buildCachedRigMesh(obj);
      const report = checkCharacterRiggability(obj);
      setRiggability(report);

      if (!report.isRiggable) {
        setAutoRiggerOpen(true);
        setAutoRiggerStep("upload");
        return;
      }

      const embedded = opts?.skipEmbedded ? null : extractEmbeddedRigFromObject(obj, nextCached);
      const nextMarkers = estimateInitialRigMarkers(obj);

      setRawSourceObject(obj);
      setSourceObject(obj);
      setModelTitle(title);
      setHasLoadedCharacter(true);
      setMarkers(nextMarkers);
      setFlattenTiptoeFeet(true);
      setManualPhase(0);
      setDisplayPhase(0);

      if (embedded) {
        setRig(embedded.rig);
        setWeights(embedded.weights);
        setHasRiggedCharacter(true);
        setAutoRiggerOpen(false);
        setTopTab("animations");
        setActiveClipId("breathing_idle");
        setIsPlaying(true);
        setBanner(`Loaded rigged character '${title}'.`);
        return;
      }

      setHasRiggedCharacter(false);
      setDraftObject(null);
      setDraftRig(null);
      setDraftWeights(null);
      setDraftBakeSummary(null);
      setAutoRiggerOpen(true);
      setAutoRiggerStep("orient");
    },
    [],
  );

  // Sync with any existing model stored in IndexedDB/activeModelStore
  useEffect(() => {
    let cancelled = false;
    void loadActiveModelAsync().then((rec) => {
      if (cancelled || !rec) return;
      if (rec.cachedObject) {
        adoptCharacterIntoAutoRigger(cloneThreeObject(rec.cachedObject), rec.filename);
        return;
      }
      if (rec.buffer) {
        void parseLocalModelBuffer(rec.buffer, rec.filename).then((parsed) => {
          if (!cancelled) {
            adoptCharacterIntoAutoRigger(parsed.root, rec.filename);
          }
        });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [adoptCharacterIntoAutoRigger]);

  const handleUploadFile = useCallback(
    async (file: File) => {
      try {
        const buf = await file.arrayBuffer();
        const parsed = await parseLocalModelBuffer(buf, file.name);
        const norm = normalizeAndFloorCharacter(parsed.root);
        setActiveModel({
          filename: file.name,
          format: parsed.format,
          fileSizeBytes: file.size,
          buffer: buf,
          nativeFaceCounts: parsed.nativeFaceCounts,
          cachedObject: norm.object,
          updatedAt: Date.now(),
        });
        adoptCharacterIntoAutoRigger(norm.object, file.name);
        if (Math.abs(norm.scaleFactor - 1) > 0.05) {
          setBanner(
            `Auto-scaled '${file.name}' from ${norm.originalHeight.toFixed(2)}m to ${norm.finalHeight.toFixed(2)}m height.`,
          );
        }
      } catch (err) {
        setBanner(err instanceof Error ? err.message : "Failed to load 3D file.");
      }
    },
    [adoptCharacterIntoAutoRigger],
  );

  const handleOrient = useCallback(
    (kind: "rotY" | "rotX" | "flip" | "center") => {
      let nextObj: THREE.Object3D;
      if (kind === "center") {
        nextObj = centerObjectXZ(rawSourceObject);
      } else if (kind === "flip") {
        nextObj = rotateObject90(rotateObject90(rawSourceObject, "y", 1), "y", 1);
      } else {
        nextObj = rotateObject90(rawSourceObject, kind === "rotY" ? "y" : "x", 1);
      }
      const nextMarkers = estimateInitialRigMarkers(nextObj);
      setRawSourceObject(nextObj);
      setSourceObject(nextObj);
      setDraftObject(null);
      setDraftRig(null);
      setDraftWeights(null);
      setDraftBakeSummary(null);
      setMarkers(nextMarkers);
      setRiggability(checkCharacterRiggability(nextObj));
    },
    [rawSourceObject],
  );

  const handleRunAutoRig = useCallback(() => {
    let targetObject = rawSourceObject;
    let targetMarkers = markers;
    let bakeNote: string | null = null;

    if (flattenTiptoeFeet && tiptoeInfo.isTiptoe) {
      const baked = bakeFlattenTiptoePose(rawSourceObject, markers);
      if (baked.baked) {
        targetObject = baked.object;
        targetMarkers = baked.markers;
        const avgRoll = 0.5 * (baked.appliedRollDegL + baked.appliedRollDegR);
        bakeNote = `Rolled ${avgRoll.toFixed(1)}° tiptoe arch flat around ball pivot & baked into rest pose.`;
      }
    }

    const targetCached =
      targetObject === sourceObject ? cachedMesh : buildCachedRigMesh(targetObject);
    const fittedRig = fitMixamoRigFromMarkers(targetMarkers, targetObject, {
      skeletonLod,
      levelTiptoeFeet: flattenTiptoeFeet,
    });
    const solved = resolveSkinWeightsCached(targetCached, fittedRig);
    setDraftObject(targetObject);
    setDraftRig(fittedRig);
    setDraftWeights(solved.weights);
    setDraftBakeSummary(bakeNote);
    setAutoRiggerStep("review");
  }, [rawSourceObject, sourceObject, markers, flattenTiptoeFeet, tiptoeInfo.isTiptoe, skeletonLod, cachedMesh]);

  const handleAcceptRig = useCallback(() => {
    const finalObject = draftObject ?? rawSourceObject;
    const finalCached =
      finalObject === sourceObject ? cachedMesh : buildCachedRigMesh(finalObject);
    const finalRig =
      draftRig ??
      fitMixamoRigFromMarkers(markers, finalObject, {
        skeletonLod,
        levelTiptoeFeet: flattenTiptoeFeet,
      });
    const finalWeights = draftWeights ?? resolveSkinWeightsCached(finalCached, finalRig).weights;
    if (finalObject !== sourceObject) {
      setSourceObject(finalObject);
    }
    setRig(finalRig);
    setWeights(finalWeights);
    if (!finalRig.bones.some((b) => b.name === selectedBoneName)) {
      const fallbackBone =
        finalRig.bones.find((b) => b.name === "upper_arm_L")?.name ??
        finalRig.bones[0]?.name ??
        "hips";
      setSelectedBoneName(fallbackBone);
    }
    setHasRiggedCharacter(true);
    setAutoRiggerOpen(false);
    setTopTab("animations");
    setActiveClipId("breathing_idle");
    setIsPlaying(true);
    setShowSkeleton(false);
    const baseMsg = `Rigged '${modelTitle}' with ${finalRig.bones.length}-bone Mixamo skeleton (${skeletonLod === "standard_65" ? "Standard Skeleton 65" : "No Fingers 22"}).`;
    setBanner(draftBakeSummary ? `${baseMsg} ${draftBakeSummary}` : baseMsg);
  }, [
    draftObject,
    rawSourceObject,
    sourceObject,
    cachedMesh,
    draftRig,
    draftWeights,
    markers,
    skeletonLod,
    flattenTiptoeFeet,
    selectedBoneName,
    modelTitle,
    draftBakeSummary,
  ]);

  function triggerDownloadBlob(blob: Blob, filename: string) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleConfirmExport() {
    setIsExporting(true);
    try {
      if (exportFormat === "obj") {
        const exportPhase = isPlaying ? displayPhase : manualPhase;
        const currentEval =
          objPoseMode === "current" && activeClip && activeClip.id !== "t_pose"
            ? evaluateRigAnimationPose(
                activeClip,
                exportPhase,
                animationParams,
                computeRigRestProfile(rig),
              )
            : null;
        const rigHeightScale = Math.max(0.25, (cachedMesh.bboxMax[1] - cachedMesh.bboxMin[1]) / 1.7);
        const scaledRootOffset: [number, number, number] | undefined = currentEval
          ? [
              currentEval.rootOffset[0] * rigHeightScale,
              currentEval.rootOffset[1] * rigHeightScale,
              currentEval.rootOffset[2] * rigHeightScale,
            ]
          : undefined;
        const objText = exportRiggedCharacterToObj(sourceObject, cachedMesh, rig, weights, {
          poseMode: objPoseMode,
          poseRotations: currentEval ? currentEval.rotations : {},
          rootOffset: scaledRootOffset,
          lockGroundToRestMinY: activeClip?.groundMode
            ? activeClip.groundMode === "lock"
            : activeClip?.id !== "jump_loop",
          clampFloorToRestMinY: activeClip?.groundMode
            ? activeClip.groundMode === "clamp"
            : activeClip?.id === "jump_loop",
          dqsBlend,
        });
        const suffix =
          objPoseMode === "current" && activeClip && activeClip.id !== "t_pose"
            ? activeClip.id
            : "rest";
        const fname = buildRigExportFilename(modelTitle, "obj", suffix);
        triggerDownloadBlob(new Blob([objText], { type: "text/plain;charset=utf-8" }), fname);
        setBanner(`Downloaded ${fname}`);
      } else {
        if (glbExportMode === "all") {
          const allExportClips = allClips.filter((c) => c.id !== "t_pose");
          const buf = await exportRiggedCharacterToGlb(sourceObject, cachedMesh, rig, weights, {
            naming: exportNaming,
            clips: allExportClips,
            params: animationParams,
            fps: exportFps,
          });
          const fname = buildRigExportFilename(modelTitle, "glb", `${exportNaming}_all_animations`);
          triggerDownloadBlob(new Blob([buf], { type: "model/gltf-binary" }), fname);
          setBanner(`Downloaded ${fname} (${allExportClips.length} animations)`);
        } else {
          const clipToBake = glbExportMode === "current" ? activeClip : null;
          const buf = await exportRiggedCharacterToGlb(sourceObject, cachedMesh, rig, weights, {
            naming: exportNaming,
            clip: clipToBake,
            params: animationParams,
            fps: exportFps,
          });
          const suffix =
            clipToBake && clipToBake.id !== "t_pose"
              ? `${exportNaming}_${clipToBake.id}`
              : `${exportNaming}_rigged`;
          const fname = buildRigExportFilename(modelTitle, "glb", suffix);
          triggerDownloadBlob(new Blob([buf], { type: "model/gltf-binary" }), fname);
          setBanner(`Downloaded ${fname}`);
        }
      }
      setExportModalOpen(false);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setIsExporting(false);
    }
  }

  const totalFrames = activeClip
    ? Math.max(1, Math.round((activeClip.durationSec / Math.max(0.25, animationParams.overdrive)) * 30))
    : 30;
  const currentFrame = Math.min(totalFrames, Math.round(displayPhase * totalFrames));
  const cleanTitle = modelTitle.replace(/\.(glb|gltf|obj)\b/gi, "").toUpperCase();
  const nonBindClipCount = useMemo(
    () => allClips.filter((c) => c.id !== "t_pose").length,
    [allClips],
  );

  // Studio keyboard shortcuts when viewing the rigged character stage
  useEffect(() => {
    if (!hasRiggedCharacter || autoRiggerOpen || exportModalOpen || boneMapperOpen) return;

    const handleKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

      if (ev.code === "Space") {
        ev.preventDefault();
        if (!activeClip || activeClip.id === "t_pose") return;
        if (isPlaying) {
          setManualPhase(displayPhase);
          setIsPlaying(false);
        } else {
          setIsPlaying(true);
        }
        return;
      }

      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        const step = (ev.key === "ArrowRight" ? 1 : -1) / Math.max(1, totalFrames);
        const base = isPlaying ? displayPhase : manualPhase;
        const next = (((base + step) % 1) + 1) % 1;
        setIsPlaying(false);
        setManualPhase(next);
        setDisplayPhase(next);
        return;
      }

      if (ev.key === "1") {
        setCameraPreset((p) => ({ view: "front", nonce: (p?.nonce ?? 0) + 1 }));
      } else if (ev.key === "3") {
        setCameraPreset((p) => ({ view: "side", nonce: (p?.nonce ?? 0) + 1 }));
      } else if (ev.key === "0") {
        setCameraPreset((p) => ({ view: "three_quarter", nonce: (p?.nonce ?? 0) + 1 }));
      } else if (ev.key === "b" || ev.key === "B") {
        setShowSkeleton((s) => !s);
      } else if (ev.key === "w" || ev.key === "W") {
        setWireframe((w) => !w);
      } else if (ev.key === "h" || ev.key === "H") {
        setShowHeatmap((h) => !h);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    hasRiggedCharacter,
    autoRiggerOpen,
    exportModalOpen,
    boneMapperOpen,
    activeClip,
    isPlaying,
    displayPhase,
    manualPhase,
    totalFrames,
  ]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#d4d5d9] text-xs text-[#2d2e33]">
      {/* TOP MIXAMO NAVIGATION BAR (Characters | Animations ONLY) */}
      <header className="flex h-11 shrink-0 items-center justify-between bg-[#2a2a2a] px-4 text-white">
        <div className="flex items-center gap-6">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-sm bg-[#d9531e] text-[11px] font-black tracking-tight text-white">
              LF
            </span>
            <span className="text-[15px] font-bold tracking-tight text-white">mixamo</span>
          </div>

          <nav className="flex h-11 items-center gap-1 text-[12px] font-medium">
            {(
              [
                ["characters", "Characters"],
                ["animations", "Animations"],
              ] as const
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                onClick={() => setTopTab(t)}
                className={`flex h-full items-center border-b-2 px-3 transition ${
                  topTab === t
                    ? "border-[#e6781e] text-white"
                    : "border-transparent text-[#a9abb3] hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="text-[11px] font-medium text-[#9fa2ac]">
          {hasRiggedCharacter ? (
            <span>
              {rig.bones.length}-Bone {skeletonLod === "standard_65" ? "Mixamo 65" : "Mixamo 22"}
            </span>
          ) : (
            <span>Ready for Auto-Rigging</span>
          )}
        </div>
      </header>

      {banner && (
        <div className="flex items-center justify-between border-b border-[#d4c2b2] bg-[#fff5eb] px-4 py-1 text-[11px] text-[#7a3c0c]">
          <span>{banner}</span>
          <button
            type="button"
            onClick={() => setBanner(null)}
            className="font-semibold text-[#c55e12] hover:underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* MAIN 3-COLUMN MIXAMO STUDIO BODY */}
      <div className="flex min-h-0 flex-1">
        {/* LEFT CARD BROWSER (Animations / Characters) */}
        <aside className="flex w-[44%] min-w-[330px] max-w-[540px] shrink-0 flex-col border-r border-[#cbccd2] bg-[#e9eaec]">
          {/* Search & Category Strip */}
          <div className="space-y-2 border-b border-[#d6d7dc] bg-[#f1f2f4] p-3">
            <input
              type="text"
              value={topTab === "animations" ? animSearch : charSearch}
              onChange={(e) =>
                topTab === "animations"
                  ? setAnimSearch(e.target.value)
                  : setCharSearch(e.target.value)
              }
              placeholder={topTab === "animations" ? "Search animations" : "Filter characters"}
              className="w-full rounded-sm border border-[#cfd1d7] bg-white px-3 py-1.5 text-[12px] text-[#222] placeholder-[#888b94] focus:border-[#e6781e] focus:outline-none"
            />
            {topTab === "animations" && (
              <div className="flex flex-wrap gap-1">
                {CATEGORY_TABS.map((cat) => (
                  <button
                    key={cat.id}
                    type="button"
                    onClick={() => setAnimCategory(cat.id)}
                    className={`rounded-sm px-2.5 py-1 text-[10px] font-semibold transition ${
                      animCategory === cat.id
                        ? "bg-[#e6781e] text-white"
                        : "bg-[#dfe0e4] text-[#555760] hover:bg-[#d2d3d8]"
                    }`}
                  >
                    {cat.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {topTab === "animations" && (
            <div
              className={`relative min-h-0 flex-1 overflow-y-auto p-3 transition ${
                isMotionDragOver ? "bg-[#fff4e8] ring-2 ring-inset ring-[#e6781e]" : ""
              }`}
              onDragOver={(e) => {
                e.preventDefault();
                if (!isMotionDragOver) setIsMotionDragOver(true);
              }}
              onDragLeave={(e) => {
                if (e.currentTarget === e.target) setIsMotionDragOver(false);
              }}
              onDrop={(e) => {
                e.preventDefault();
                setIsMotionDragOver(false);
                if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                  void handleImportMotionFiles(e.dataTransfer.files);
                }
              }}
            >
              <input
                ref={motionInputRef}
                type="file"
                accept=".bvh,.glb,.gltf"
                multiple
                className="hidden"
                data-testid="import-motion-input"
                onChange={(e) => {
                  const files = e.target.files;
                  void handleImportMotionFiles(files).finally(() => {
                    e.target.value = "";
                  });
                }}
              />
              {isMotionDragOver && (
                <div className="pointer-events-none sticky top-0 z-20 mb-2 rounded border border-[#e6781e] bg-[#fffaf5]/95 px-3 py-2 text-center text-[11px] font-bold text-[#c55e12] shadow-sm">
                  Drop .BVH / .GLB / .GLTF motion file to retarget
                </div>
              )}
              <div className="grid grid-cols-3 gap-2.5">
                {(animCategory === "all" || animCategory === "imported") && (
                  <div className="flex min-h-[126px] flex-col justify-between rounded-sm border-2 border-dashed border-[#bfc2cb] bg-[#f7f7f9] p-2 text-center transition hover:border-[#e6781e] hover:bg-[#fffaf5]">
                    <button
                      type="button"
                      onClick={() => motionInputRef.current?.click()}
                      title="Retarget custom .BVH mocap or rigged .GLB animation clips onto this character (or drag & drop)"
                      className="flex flex-1 flex-col items-center justify-center"
                    >
                      <span className="text-lg font-bold leading-none text-[#e6781e]">+</span>
                      <span className="mt-1 text-[11px] font-bold text-[#444]">Import Motion</span>
                      <span className="text-[9px] text-[#7c808a]">Drop .BVH / .GLB</span>
                    </button>
                    <button
                      type="button"
                      data-testid="try-sample-bvh-btn"
                      onClick={handleLoadSampleBvh}
                      className="mt-1.5 rounded bg-[#e6781e]/12 px-2 py-1 text-[9px] font-bold uppercase tracking-wide text-[#c55e12] transition hover:bg-[#e6781e] hover:text-white"
                    >
                      Try Sample BVH
                    </button>
                  </div>
                )}
                {filteredClips.map((clip) => {
                  const selected = clip.id === activeClipId;
                  const pathD = POSE_PREVIEW_PATHS[clip.id] ?? POSE_PREVIEW_PATHS.breathing_idle;
                  return (
                    <button
                      key={clip.id}
                      type="button"
                      onClick={() => {
                        if (!hasRiggedCharacter) {
                          setAutoRiggerOpen(true);
                          setAutoRiggerStep(hasLoadedCharacter ? "markers" : "upload");
                          return;
                        }
                        setActiveClipId(clip.id);
                        setManualPhase(0);
                        setDisplayPhase(0);
                        setIsPlaying(clip.id !== "t_pose");
                      }}
                      className={`group relative overflow-hidden rounded-sm border bg-white text-left shadow-sm transition ${
                        selected
                          ? "border-[#e6781e] ring-2 ring-[#e6781e]/40"
                          : "border-[#d1d2d8] hover:border-[#9ea0a8]"
                      }`}
                    >
                      <div className="relative flex h-24 items-center justify-center bg-[#32343a]">
                        {clip.isImported && (
                          <span
                            role="button"
                            tabIndex={0}
                            aria-label={`Remove ${clip.name}`}
                            title="Remove imported clip"
                            onClick={(e) => {
                              e.stopPropagation();
                              setImportedSessions((prev) => prev.filter((s) => s.id !== clip.id));
                              if (activeClipId === clip.id) {
                                setActiveClipId("breathing_idle");
                                setBoneMapperOpen(false);
                                setManualPhase(0);
                                setDisplayPhase(0);
                                setIsPlaying(true);
                              }
                            }}
                            onKeyDown={(e) => {
                              if (e.key === "Enter" || e.key === " ") {
                                e.preventDefault();
                                e.stopPropagation();
                                setImportedSessions((prev) => prev.filter((s) => s.id !== clip.id));
                                if (activeClipId === clip.id) {
                                  setActiveClipId("breathing_idle");
                                  setBoneMapperOpen(false);
                                  setManualPhase(0);
                                  setDisplayPhase(0);
                                  setIsPlaying(true);
                                }
                              }
                            }}
                            className="absolute right-1 top-1 z-10 flex h-5 w-5 items-center justify-center rounded bg-black/60 text-xs font-bold text-[#e2e4ea] hover:bg-[#c53030] hover:text-white"
                          >
                            &times;
                          </span>
                        )}
                        <svg viewBox="0 0 100 100" className="h-20 w-20">
                          <circle cx="50" cy="14" r="5" fill={clip.isImported ? "#f39237" : "#9ea3b0"} />
                          <path
                            d={pathD}
                            fill="none"
                            stroke={selected ? "#f39237" : "#cfd3dd"}
                            strokeWidth="4.2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          />
                        </svg>
                        <span
                          className={`absolute bottom-1.5 right-1.5 rounded px-1.5 py-0.5 text-[9px] font-semibold ${
                            clip.isImported
                              ? "bg-[#e6781e]/90 text-white"
                              : "bg-black/55 text-[#e2e4ea]"
                          }`}
                        >
                          {clip.badge}
                        </span>
                      </div>
                      <div className="truncate bg-white px-2 py-1.5 text-[11px] font-semibold text-[#3a3c42]">
                        {clip.name}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {topTab === "characters" && (
            <div className="min-h-0 flex-1 overflow-y-auto p-3">
              <div className="grid grid-cols-3 gap-2.5">
                {hasLoadedCharacter &&
                  (!charSearch.trim() ||
                    modelTitle.toLowerCase().includes(charSearch.trim().toLowerCase())) && (
                  <button
                    type="button"
                    onClick={() => setTopTab("animations")}
                    className="overflow-hidden rounded-sm border border-[#e6781e] bg-white text-left shadow-sm ring-2 ring-[#e6781e]/35"
                  >
                    <div className="flex h-24 items-center justify-center bg-[#32343a]">
                      <svg viewBox="0 0 100 100" className="h-20 w-20">
                        <circle cx="50" cy="15" r="7" fill="#e6781e" />
                        <path
                          d="M44 23 L56 23 L65 34 L82 60 L77 63 L60 40 L57 60 L64 92 L57 92 L50 64 L43 92 L36 92 L43 60 L40 40 L23 63 L18 60 L35 34 Z"
                          fill="#d6d8e0"
                        />
                      </svg>
                    </div>
                    <div className="truncate px-2 py-1.5 text-[11px] font-bold text-[#333]">
                      {modelTitle}
                    </div>
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                    setAutoRiggerOpen(true);
                    setAutoRiggerStep("upload");
                  }}
                  className="flex h-[126px] flex-col items-center justify-center rounded-sm border-2 border-dashed border-[#bfc2cb] bg-[#f7f7f9] p-2 text-center hover:border-[#e6781e]"
                >
                  <span className="text-lg font-bold text-[#e6781e]">+</span>
                  <span className="mt-1 text-[11px] font-bold text-[#444]">Upload Character</span>
                  <span className="text-[9px] text-[#7c808a]">.GLB / .OBJ</span>
                </button>

                {(!charSearch.trim() ||
                  "demo humanoid".includes(charSearch.trim().toLowerCase())) && (
                <button
                  type="button"
                  onClick={() =>
                    adoptCharacterIntoAutoRigger(
                      createDefaultDemoHumanoidGroup(),
                      "Demo Humanoid",
                      { skipEmbedded: true },
                    )
                  }
                  className="overflow-hidden rounded-sm border border-[#d1d2d8] bg-white text-left shadow-sm hover:border-[#9ea0a8]"
                >
                  <div className="flex h-24 items-center justify-center bg-[#32343a]">
                    <svg viewBox="0 0 100 100" className="h-20 w-20">
                      <circle cx="50" cy="15" r="7" fill="#9ea3b0" />
                      <path
                        d="M44 23 L56 23 L84 29 L84 36 L60 36 L57 60 L62 92 L55 92 L50 64 L45 92 L38 92 L43 60 L40 36 L16 36 L16 29 Z"
                        fill="#cfd3dd"
                      />
                    </svg>
                  </div>
                  <div className="truncate px-2 py-1.5 text-[11px] font-semibold text-[#3a3c42]">
                    Demo Humanoid
                  </div>
                </button>
                )}
              </div>
            </div>
          )}
        </aside>

        {/* CENTER MIXAMO 3D STAGE */}
        <main className="relative flex min-w-0 flex-1 flex-col bg-[#b4b6bc]">
          {/* Mixamo Top Character/Animation Banner */}
          <div className="flex h-9 shrink-0 items-center justify-center border-b border-[#c5c7cd] bg-[#dcdddf] px-4 text-[11px] font-bold tracking-[0.08em] text-[#55575f]">
            {hasRiggedCharacter && activeClip
              ? `${activeClip.name.toUpperCase()} ON ${cleanTitle}`
              : hasLoadedCharacter
                ? `${cleanTitle} (PLACE MARKERS TO RIG)`
                : "NO CHARACTER LOADED"}
          </div>

          <div className="relative min-h-0 flex-1">
            {hasRiggedCharacter ? (
              <>
                <Canvas shadows dpr={[1, 2]}>
                  <RigScene
                    sourceObject={sourceObject}
                    cachedMesh={cachedMesh}
                    rig={rig}
                    weights={weights}
                    poseRotations={{}}
                    mode="pose"
                    studioTheme="light"
                    activeClip={activeClip}
                    animationParams={animationParams}
                    isPlaying={isPlaying}
                    manualPhase={manualPhase}
                    onPhaseChange={setDisplayPhase}
                    wireframe={wireframe}
                    cameraPreset={cameraPreset}
                    selectedBoneName={selectedBoneName}
                    selectedEndpoint="head"
                    showSkeleton={showSkeleton}
                    showHeatmap={showHeatmap}
                    confidenceOverlay={false}
                    confidenceThreshold={0.7}
                    dqsBlend={dqsBlend}
                    onSelectBone={setSelectedBoneName}
                    onDragJointPreview={() => {}}
                    onDragJointCommit={() => {}}
                  />
                </Canvas>

                {showHeatmap && rig.bones.length > 0 && (
                  <div className="absolute left-3 top-3 z-10 flex items-center gap-2 rounded bg-white/92 px-2.5 py-1.5 text-[11px] shadow backdrop-blur">
                    <span className="font-bold text-[#2563eb]">Bone Weight:</span>
                    <select
                      aria-label="Inspect Bone Weight"
                      value={selectedBoneName}
                      onChange={(e) => setSelectedBoneName(e.target.value)}
                      className="rounded border border-[#cfd2da] bg-white px-2 py-0.5 text-[11px] font-medium text-[#222] focus:border-[#2563eb] focus:outline-none"
                    >
                      {rig.bones.map((b) => (
                        <option key={b.id} value={b.name}>
                          {b.displayName}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {/* Bottom-Left Subtle Camera & Overlay Controls (like Mixamo) */}
                <div className="absolute bottom-4 left-3 z-10 flex flex-col gap-1 rounded bg-white/85 p-1 text-[10px] font-semibold text-[#444] shadow backdrop-blur">
                  <button
                    type="button"
                    title="Toggle Skeleton (B)"
                    onClick={() => setShowSkeleton((s) => !s)}
                    className={`rounded px-2 py-1 text-left ${
                      showSkeleton ? "bg-[#e6781e] text-white" : "hover:bg-black/5"
                    }`}
                  >
                    Skeleton
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowHeatmap((h) => !h)}
                    title={
                      showHeatmap
                        ? `Showing weights for ${selectedBoneName} (H)`
                        : "Inspect bone weights (H)"
                    }
                    className={`rounded px-2 py-1 text-left ${
                      showHeatmap ? "bg-[#2563eb] text-white" : "hover:bg-black/5"
                    }`}
                  >
                    Weights
                  </button>
                  <button
                    type="button"
                    title="Toggle Wireframe (W)"
                    onClick={() => setWireframe((w) => !w)}
                    className={`rounded px-2 py-1 text-left ${
                      wireframe ? "bg-[#4a5568] text-white" : "hover:bg-black/5"
                    }`}
                  >
                    Wire
                  </button>
                  <button
                    type="button"
                    title="Front View (1)"
                    onClick={() =>
                      setCameraPreset((p) => ({ view: "front", nonce: (p?.nonce ?? 0) + 1 }))
                    }
                    className="rounded px-2 py-1 text-left hover:bg-black/5"
                  >
                    Front
                  </button>
                  <button
                    type="button"
                    title="Side View (3)"
                    onClick={() =>
                      setCameraPreset((p) => ({ view: "side", nonce: (p?.nonce ?? 0) + 1 }))
                    }
                    className="rounded px-2 py-1 text-left hover:bg-black/5"
                  >
                    Side
                  </button>
                  <button
                    type="button"
                    title="Reset Camera (0)"
                    onClick={() =>
                      setCameraPreset((p) => ({
                        view: "three_quarter",
                        nonce: (p?.nonce ?? 0) + 1,
                      }))
                    }
                    className="rounded px-2 py-1 text-left hover:bg-black/5"
                  >
                    Reset
                  </button>
                </div>

                {/* Bottom-Center Sleek Mixamo Transport Bar */}
                {activeClip && (
                  <div className="absolute bottom-4 left-1/2 z-10 flex w-[min(78%,460px)] -translate-x-1/2 items-center gap-2.5 rounded bg-[#2a2a2e]/90 px-3.5 py-2 text-[11px] text-white shadow-lg backdrop-blur">
                    <button
                      type="button"
                      title="Play / Pause (Space) · Step Frame (← / →)"
                      disabled={activeClip.id === "t_pose"}
                      onClick={() => {
                        if (isPlaying) {
                          setManualPhase(displayPhase);
                          setIsPlaying(false);
                        } else {
                          setIsPlaying(true);
                        }
                      }}
                      className="rounded bg-[#e6781e] px-3 py-1 font-bold text-white hover:bg-[#d26a16] disabled:bg-[#494b54] disabled:text-[#8c909c]"
                    >
                      {isPlaying && activeClip.id !== "t_pose" ? "Pause" : "Play"}
                    </button>
                    <input
                      type="range"
                      min={0}
                      max={0.999}
                      step={0.005}
                      value={isPlaying ? displayPhase : manualPhase}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setIsPlaying(false);
                        setManualPhase(v);
                        setDisplayPhase(v);
                      }}
                      className="min-w-0 flex-1 accent-[#e6781e]"
                    />
                    <span className="w-16 shrink-0 text-right font-mono text-[10px] text-[#cfd2dc]">
                      {currentFrame}/{totalFrames}f
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setManualPhase(0);
                        setDisplayPhase(0);
                        if (activeClipId === "t_pose") {
                          setActiveClipId("breathing_idle");
                          setIsPlaying(true);
                        } else {
                          setActiveClipId("t_pose");
                          setIsPlaying(false);
                        }
                      }}
                      className={`rounded px-2 py-1 text-[10px] font-semibold ${
                        activeClipId === "t_pose"
                          ? "bg-[#e6781e] text-white"
                          : "bg-white/15 text-[#e4e6ed] hover:bg-white/25"
                      }`}
                    >
                      T-Pose
                    </button>
                  </div>
                )}
              </>
            ) : (
              <div className="flex h-full w-full flex-col items-center justify-center p-6 text-center">
                <p className="text-sm font-semibold text-[#474952]">
                  Upload a character mesh and place the 7 Mixamo marker groups to preview live animations.
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setAutoRiggerOpen(true);
                    setAutoRiggerStep(hasLoadedCharacter ? "markers" : "upload");
                  }}
                  className="mt-4 rounded bg-[#e6781e] px-5 py-2 text-xs font-bold uppercase tracking-wide text-white shadow hover:bg-[#d26a16]"
                >
                  {hasLoadedCharacter ? "Resume Auto-Rigger" : "Upload Character"}
                </button>
              </div>
            )}
          </div>
        </main>

        {/* RIGHT MIXAMO ACTION & ANIMATION PARAMETERS PANEL */}
        <aside className="flex w-64 shrink-0 flex-col overflow-y-auto border-l border-[#cbccd2] bg-[#f1f2f4] p-3">
          <div className="space-y-2">
            <button
              type="button"
              disabled={!hasLoadedCharacter || !hasRiggedCharacter}
              onClick={() => setExportModalOpen(true)}
              className="w-full rounded-sm bg-[#d96b17] py-2.5 text-[11px] font-bold uppercase tracking-wider text-white shadow-sm hover:bg-[#c55e12] disabled:cursor-not-allowed disabled:bg-[#cfd1d7] disabled:text-[#868992]"
            >
              DOWNLOAD
            </button>

            <button
              type="button"
              onClick={() => {
                setAutoRiggerOpen(true);
                setAutoRiggerStep("upload");
              }}
              className="w-full rounded-sm bg-[#dcdddf] py-2 text-[11px] font-bold uppercase tracking-wider text-[#44464e] hover:bg-[#cfd0d4]"
            >
              UPLOAD CHARACTER
            </button>

            {hasLoadedCharacter && (
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setAutoRiggerOpen(true);
                    setAutoRiggerStep("markers");
                  }}
                  className="rounded-sm border border-[#d1d2d8] bg-white py-1.5 text-[10px] font-bold uppercase tracking-wider text-[#555760] hover:bg-[#e8e9ec]"
                >
                  Adjust Markers
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setAutoRiggerOpen(true);
                    setAutoRiggerStep("orient");
                  }}
                  className="rounded-sm border border-[#d1d2d8] bg-white py-1.5 text-[10px] font-bold uppercase tracking-wider text-[#555760] hover:bg-[#e8e9ec]"
                >
                  Re-Rig Scratch
                </button>
              </div>
            )}
          </div>

          {hasRiggedCharacter && activeClip && (
            <div className="mt-4 rounded-sm border border-[#d6d7dc] bg-white p-3 shadow-sm">
              <div className="border-b border-[#ececef] pb-2 text-[12px] font-bold text-[#33363d]">
                {activeClip.name}
              </div>

              <div className="mt-3 space-y-3">
                <div>
                  <div className="flex justify-between text-[11px] text-[#555760]">
                    <span>Overdrive</span>
                    <span className="font-mono font-semibold">
                      {Math.round(animationParams.overdrive * 50)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.25}
                    max={2.0}
                    step={0.05}
                    value={animationParams.overdrive}
                    onChange={(e) =>
                      setAnimationParams((p) => ({ ...p, overdrive: Number(e.target.value) }))
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-[#555760]">
                    <span>Character Arm-Space</span>
                    <span className="font-mono font-semibold">
                      {Math.round(50 + animationParams.armSpaceDeg * 2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-25}
                    max={25}
                    step={1}
                    value={animationParams.armSpaceDeg}
                    onChange={(e) =>
                      setAnimationParams((p) => ({ ...p, armSpaceDeg: Number(e.target.value) }))
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-[#555760]">
                    <span>Motion Energy</span>
                    <span className="font-mono font-semibold">
                      {Math.round(animationParams.energy * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.3}
                    max={1.5}
                    step={0.05}
                    value={animationParams.energy}
                    onChange={(e) =>
                      setAnimationParams((p) => ({ ...p, energy: Number(e.target.value) }))
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div className="space-y-2 border-t border-[#ececef] pt-2.5 text-[11px] text-[#45474f]">
                  <label className="flex cursor-pointer items-center gap-2">
                    <input
                      type="checkbox"
                      checked={animationParams.mirror}
                      onChange={(e) =>
                        setAnimationParams((p) => ({ ...p, mirror: e.target.checked }))
                      }
                      className="accent-[#e6781e]"
                    />
                    Mirror
                  </label>
                  {(activeClip.category === "locomotion" ||
                    activeClip.id === "jump_loop" ||
                    activeClip.hasNativeRootMotion) && (
                    <label className="flex cursor-pointer items-center gap-2">
                      <input
                        type="checkbox"
                        checked={animationParams.inPlace}
                        onChange={(e) =>
                          setAnimationParams((p) => ({ ...p, inPlace: e.target.checked }))
                        }
                        className="accent-[#e6781e]"
                      />
                      In Place
                    </label>
                  )}
                  <label className="flex cursor-pointer items-center gap-2" title="Blend 50% Dual-Quaternion skinning for natural soft-tissue volume preservation (uncheck for 1:1 LBS .GLB parity)">
                    <input
                      type="checkbox"
                      checked={dqsBlend > 0}
                      onChange={(e) => setDqsBlend(e.target.checked ? 0.5 : 0)}
                      className="accent-[#e6781e]"
                    />
                    Preserve Volume (DQS)
                  </label>
                </div>

                <button
                  type="button"
                  onClick={() => setAnimationParams(DEFAULT_ANIMATION_PARAMS)}
                  className="w-full rounded bg-[#f1f2f4] py-1 text-[10px] font-semibold text-[#555] hover:bg-[#e5e6ea]"
                >
                  Reset Sliders
                </button>
              </div>
            </div>
          )}

          {hasRiggedCharacter && activeImportedSession && (
            <div
              data-testid="retarget-studio-panel"
              className="mt-3 rounded-sm border border-[#e6b88a] bg-white p-3 shadow-sm"
            >
              <div className="flex items-center justify-between border-b border-[#ececef] pb-2">
                <div>
                  <div className="text-[11px] font-bold text-[#c55e12]">Motion Retarget Studio</div>
                  <div className="text-[9px] text-[#6e727c]">
                    {activeImportedSession.mappedBoneNames.length} mapped &middot;{" "}
                    {activeImportedSession.unmappedSourceNames.length} unmapped
                    {activeImportedSession.autoFacingYawDeg !== 0
                      ? ` · ${activeImportedSession.autoFacingYawDeg}° auto`
                      : ""}
                  </div>
                </div>
                <button
                  type="button"
                  data-testid="open-bone-mapper-btn"
                  onClick={() => setBoneMapperOpen(true)}
                  className="rounded border border-[#e6781e]/40 bg-[#fff5eb] px-2 py-1 text-[9px] font-bold uppercase text-[#c55e12] hover:bg-[#e6781e] hover:text-white"
                >
                  Bone Map
                </button>
              </div>

              <div className="mt-2.5 space-y-2.5">
                <div>
                  <div className="flex justify-between text-[10px] text-[#555760]">
                    <span>Trim Window</span>
                    <span className="font-mono font-semibold">
                      {(
                        activeImportedSession.settings.trimStart01 *
                        activeImportedSession.rawDurationSec
                      ).toFixed(1)}
                      s&ndash;
                      {(
                        activeImportedSession.settings.trimEnd01 *
                        activeImportedSession.rawDurationSec
                      ).toFixed(1)}
                      s
                    </span>
                  </div>
                  <div className="mt-1 grid grid-cols-2 gap-1.5">
                    <input
                      type="range"
                      aria-label="Trim Start"
                      min={0}
                      max={0.9}
                      step={0.02}
                      value={activeImportedSession.settings.trimStart01}
                      onChange={(e) => {
                        const start = Number(e.target.value);
                        handleUpdateRetargetSettings(activeImportedSession.id, {
                          trimStart01: start,
                          trimEnd01: Math.max(activeImportedSession.settings.trimEnd01, start + 0.08),
                        });
                      }}
                      className="w-full accent-[#e6781e]"
                    />
                    <input
                      type="range"
                      aria-label="Trim End"
                      min={0.1}
                      max={1}
                      step={0.02}
                      value={activeImportedSession.settings.trimEnd01}
                      onChange={(e) => {
                        const end = Number(e.target.value);
                        handleUpdateRetargetSettings(activeImportedSession.id, {
                          trimEnd01: end,
                          trimStart01: Math.min(activeImportedSession.settings.trimStart01, end - 0.08),
                        });
                      }}
                      className="w-full accent-[#e6781e]"
                    />
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-[10px] text-[#555760]">
                    <span>Seamless Loop Blend</span>
                    <span className="font-mono font-semibold">
                      {activeImportedSession.settings.loopBlendSec.toFixed(2)}s
                    </span>
                  </div>
                  <input
                    type="range"
                    aria-label="Seamless Loop Blend"
                    min={0}
                    max={0.5}
                    step={0.02}
                    value={activeImportedSession.settings.loopBlendSec}
                    onChange={(e) =>
                      handleUpdateRetargetSettings(activeImportedSession.id, {
                        loopBlendSec: Number(e.target.value),
                      })
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[10px] text-[#555760]">
                    <span>Denoise Smooth</span>
                    <span className="font-mono font-semibold">
                      {Math.round(activeImportedSession.settings.smoothStrength * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    aria-label="Denoise Smooth"
                    min={0}
                    max={1}
                    step={0.05}
                    value={activeImportedSession.settings.smoothStrength}
                    onChange={(e) =>
                      handleUpdateRetargetSettings(activeImportedSession.id, {
                        smoothStrength: Number(e.target.value),
                      })
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[10px] text-[#555760]">
                    <span>Hip Height Offset</span>
                    <span className="font-mono font-semibold">
                      {Math.round(activeImportedSession.settings.hipHeightOffsetM * 100)}cm
                    </span>
                  </div>
                  <input
                    type="range"
                    aria-label="Hip Height Offset"
                    min={-0.25}
                    max={0.25}
                    step={0.01}
                    value={activeImportedSession.settings.hipHeightOffsetM}
                    onChange={(e) =>
                      handleUpdateRetargetSettings(activeImportedSession.id, {
                        hipHeightOffsetM: Number(e.target.value),
                      })
                    }
                    className="mt-1 w-full accent-[#e6781e]"
                  />
                </div>

                <div>
                  <div className="text-[10px] text-[#555760]">Facing Yaw Offset</div>
                  <div className="mt-1 grid grid-cols-4 gap-1">
                    {([0, 90, 180, 270] as const).map((deg) => (
                      <button
                        key={deg}
                        type="button"
                        onClick={() =>
                          handleUpdateRetargetSettings(activeImportedSession.id, {
                            yawOffsetDeg: deg,
                          })
                        }
                        className={`rounded py-1 text-[10px] font-semibold ${
                          activeImportedSession.settings.yawOffsetDeg === deg
                            ? "bg-[#e6781e] text-white"
                            : "bg-[#f1f2f4] text-[#555] hover:bg-[#e2e4e9]"
                        }`}
                      >
                        {deg}&deg;
                      </button>
                    ))}
                  </div>
                </div>

                <label className="block text-[10px] text-[#555760]">
                  Floor Contact
                  <select
                    value={activeImportedSession.settings.groundMode}
                    onChange={(e) =>
                      handleUpdateRetargetSettings(activeImportedSession.id, {
                        groundMode: e.target.value as RetargetGroundOverride,
                      })
                    }
                    className="mt-1 w-full rounded border border-[#cfd2da] bg-white px-2 py-1 text-[10px] font-medium text-[#222]"
                  >
                    <option value="auto">Auto ({activeImportedSession.clip.groundMode})</option>
                    <option value="lock">Lock Floor (No Float)</option>
                    <option value="clamp">Allow Jump (Clamp &ge; 0)</option>
                    <option value="free">Free (Raw Root Y)</option>
                  </select>
                </label>

                <label className="flex cursor-pointer items-center gap-2 text-[10px] text-[#45474f]">
                  <input
                    type="checkbox"
                    checked={activeImportedSession.settings.clavicleAssist}
                    onChange={(e) =>
                      handleUpdateRetargetSettings(activeImportedSession.id, {
                        clavicleAssist: e.target.checked,
                      })
                    }
                    className="accent-[#e6781e]"
                  />
                  Auto Clavicle Assist
                </label>

                <button
                  type="button"
                  onClick={() =>
                    handleUpdateRetargetSettings(activeImportedSession.id, {
                      ...DEFAULT_RETARGET_SETTINGS,
                    })
                  }
                  className="w-full rounded bg-[#f1f2f4] py-1 text-[10px] font-semibold text-[#555] hover:bg-[#e5e6ea]"
                >
                  Reset Retarget
                </button>
              </div>
            </div>
          )}
        </aside>
      </div>

      {/* 4-STEP MIXAMO AUTO-RIGGER MODAL (Upload + Riggability -> Orient -> 5 Markers + 3x Magnifier -> Review) */}
      <AutoRiggerModal
        isOpen={autoRiggerOpen}
        step={autoRiggerStep}
        sourceObject={hasLoadedCharacter ? rawSourceObject : null}
        previewObject={hasLoadedCharacter ? reviewObject : null}
        modelTitle={modelTitle}
        riggability={riggability}
        markers={markers}
        mirrorSymmetry={mirrorSymmetry}
        tiptoePitchDeg={tiptoeInfo.maxPitchDeg}
        flattenTiptoeFeet={flattenTiptoeFeet}
        bakeSummary={draftBakeSummary}
        skeletonLod={skeletonLod}
        previewRig={draftRig}
        previewWeights={draftWeights}
        previewCachedMesh={reviewCachedMesh}
        onStepChange={setAutoRiggerStep}
        onClose={() => setAutoRiggerOpen(false)}
        onUploadFile={(f) => void handleUploadFile(f)}
        onLoadDemo={() =>
          adoptCharacterIntoAutoRigger(createDefaultDemoHumanoidGroup(), "Demo Humanoid", {
            skipEmbedded: true,
          })
        }
        onOrient={handleOrient}
        onChangeMarkers={setMarkers}
        onResetMarkers={() => setMarkers(estimateInitialRigMarkers(rawSourceObject))}
        onToggleSymmetry={setMirrorSymmetry}
        onToggleFlattenTiptoe={setFlattenTiptoeFeet}
        onChangeSkeletonLod={setSkeletonLod}
        onRunAutoRig={handleRunAutoRig}
        onAcceptRig={handleAcceptRig}
      />

      {/* CLEAN MIXAMO DOWNLOAD MODAL (.GLB / .OBJ) */}
      {exportModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]">
          <div className="w-full max-w-md rounded-sm bg-white p-5 text-[#2e2f33] shadow-2xl">
            <div className="flex items-center justify-between border-b border-[#e5e6ea] pb-3">
              <h2 className="text-[13px] font-bold tracking-[0.06em] text-[#45474d]">
                DOWNLOAD SETTINGS
              </h2>
              <button
                type="button"
                onClick={() => setExportModalOpen(false)}
                className="text-lg leading-none text-[#787b84] hover:text-[#222]"
              >
                &times;
              </button>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-2">
              {(
                [
                  ["glb", ".GLB Binary", "Rigged SkinnedMesh + Animation"],
                  ["obj", ".OBJ Mesh", "Clean Static or Posed Mesh"],
                ] as const
              ).map(([fmt, title, sub]) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => setExportFormat(fmt)}
                  className={`rounded border p-2.5 text-left ${
                    exportFormat === fmt
                      ? "border-[#e6781e] bg-[#fff7f0]"
                      : "border-[#d8dade] bg-[#f8f9fa]"
                  }`}
                >
                  <div className="text-xs font-bold text-[#222]">{title}</div>
                  <div className="mt-0.5 text-[10px] text-[#6e727c]">{sub}</div>
                </button>
              ))}
            </div>

            {exportFormat === "glb" && (
              <div className="mt-4 space-y-3 rounded border border-[#e3e4e8] bg-[#f8f9fa] p-3">
                <div className="grid grid-cols-3 gap-2">
                  <button
                    type="button"
                    onClick={() => setGlbExportMode("current")}
                    className={`rounded border p-2 text-left text-[11px] ${
                      glbExportMode === "current"
                        ? "border-[#e6781e] bg-white font-semibold"
                        : "border-[#dcdee4] bg-transparent text-[#666]"
                    }`}
                  >
                    With Skin &amp; Motion
                    <div className="text-[9px] font-normal text-[#888]">
                      {activeClip?.name ?? "T-Pose"}
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setGlbExportMode("all")}
                    className={`rounded border p-2 text-left text-[11px] ${
                      glbExportMode === "all"
                        ? "border-[#e6781e] bg-white font-semibold"
                        : "border-[#dcdee4] bg-transparent text-[#666]"
                    }`}
                  >
                    All Clips Pack
                    <div className="text-[9px] font-normal text-[#888]">
                      {nonBindClipCount} animations
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setGlbExportMode("rest")}
                    className={`rounded border p-2 text-left text-[11px] ${
                      glbExportMode === "rest"
                        ? "border-[#e6781e] bg-white font-semibold"
                        : "border-[#dcdee4] bg-transparent text-[#666]"
                    }`}
                  >
                    T-Pose Rig Only
                    <div className="text-[9px] font-normal text-[#888]">Rest bind pose only</div>
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="text-[10px] font-bold uppercase text-[#6e727c]">
                    Skeleton Naming
                    <select
                      value={exportNaming}
                      onChange={(e) => setExportNaming(e.target.value as TargetBoneNaming)}
                      className="mt-1 w-full rounded border border-[#cfd2da] bg-white px-2 py-1.5 text-[11px] font-medium text-[#222]"
                    >
                      <option value="mixamo">Mixamo (mixamorigHips)</option>
                      <option value="unity">Unity Humanoid</option>
                      <option value="unreal">Unreal Engine</option>
                      <option value="canonical">Canonical</option>
                    </select>
                  </label>

                  <label className="text-[10px] font-bold uppercase text-[#6e727c]">
                    Frames Per Second
                    <select
                      value={exportFps}
                      disabled={glbExportMode === "rest"}
                      onChange={(e) => setExportFps(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-[#cfd2da] bg-white px-2 py-1.5 text-[11px] font-medium text-[#222] disabled:opacity-45"
                    >
                      <option value={24}>24 FPS</option>
                      <option value={30}>30 FPS</option>
                      <option value={60}>60 FPS</option>
                    </select>
                  </label>
                </div>
              </div>
            )}

            {exportFormat === "obj" && (
              <div className="mt-4 grid grid-cols-2 gap-2 rounded border border-[#e3e4e8] bg-[#f8f9fa] p-3">
                <button
                  type="button"
                  onClick={() => setObjPoseMode("current")}
                  className={`rounded border p-2 text-left text-[11px] ${
                    objPoseMode === "current"
                      ? "border-[#e6781e] bg-white font-semibold"
                      : "border-[#dcdee4] text-[#666]"
                  }`}
                >
                  Current Pose / Frame
                  <div className="text-[9px] font-normal text-[#888]">
                    {activeClip ? `${activeClip.name} @ ${currentFrame}f` : "Posed"}
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => setObjPoseMode("rest")}
                  className={`rounded border p-2 text-left text-[11px] ${
                    objPoseMode === "rest"
                      ? "border-[#e6781e] bg-white font-semibold"
                      : "border-[#dcdee4] text-[#666]"
                  }`}
                >
                  Rest / T-Pose Mesh
                  <div className="text-[9px] font-normal text-[#888]">Welded rest mesh</div>
                </button>
              </div>
            )}

            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setExportModalOpen(false)}
                className="rounded border border-[#d1d4db] bg-white px-4 py-2 text-[11px] font-bold uppercase text-[#555] hover:bg-[#f4f5f7]"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={isExporting}
                onClick={() => void handleConfirmExport()}
                className="rounded bg-[#e6781e] px-5 py-2 text-[11px] font-bold uppercase text-white shadow-sm hover:bg-[#d26a16] disabled:opacity-50"
              >
                {isExporting ? "Exporting..." : `Download .${exportFormat.toUpperCase()}`}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* INTERACTIVE BONE REMAPPER MODAL */}
      {boneMapperOpen && activeImportedSession && (
        <div
          data-testid="bone-mapper-modal"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]"
        >
          <div className="flex max-h-[82vh] w-full max-w-xl flex-col rounded-sm bg-white p-5 text-[#2e2f33] shadow-2xl">
            <div className="flex items-center justify-between border-b border-[#e5e6ea] pb-3">
              <div>
                <h2 className="text-[13px] font-bold tracking-[0.06em] text-[#45474d]">
                  BONE REMAPPER &mdash; {activeImportedSession.clip.name.toUpperCase()}
                </h2>
                <p className="mt-0.5 text-[10px] text-[#6e727c]">
                  {activeImportedSession.mappedBoneNames.length} mapped &middot;{" "}
                  {activeImportedSession.unmappedSourceNames.length} unmapped
                  {activeImportedSession.isZUp ? " · Z-Up converted" : ""}
                  {activeImportedSession.autoFacingYawDeg !== 0
                    ? ` · Auto-yaw ${activeImportedSession.autoFacingYawDeg}°`
                    : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setBoneMapperOpen(false)}
                className="text-lg leading-none text-[#787b84] hover:text-[#222]"
              >
                &times;
              </button>
            </div>

            <div className="mt-3 min-h-0 flex-1 overflow-y-auto rounded border border-[#e5e6ea]">
              <table className="w-full border-collapse text-left text-[11px]">
                <thead className="sticky top-0 bg-[#f4f5f7] text-[10px] font-bold uppercase text-[#666]">
                  <tr>
                    <th className="px-3 py-2">Source Bone</th>
                    <th className="px-3 py-2">Canonical Target</th>
                  </tr>
                </thead>
                <tbody>
                  {activeImportedSession.sourceBones.map((sb) => {
                    const currentVal = sb.activeCanonical ?? "";
                    return (
                      <tr key={sb.rawName} className="border-t border-[#ececef]">
                        <td className="px-3 py-1.5 font-mono text-[10px] text-[#333]">
                          {sb.rawName}
                        </td>
                        <td className="px-3 py-1.5">
                          <select
                            value={currentVal}
                            onChange={(e) =>
                              handleUpdateBoneOverride(
                                activeImportedSession.id,
                                sb.rawName,
                                e.target.value,
                              )
                            }
                            className={`w-full rounded border px-2 py-1 text-[10px] ${
                              currentVal
                                ? "border-[#d8dade] bg-white text-[#222]"
                                : "border-[#f0c29c] bg-[#fffaf5] text-[#9b5012]"
                            }`}
                          >
                            <option value="">-- Unmapped --</option>
                            {CANONICAL_RETARGET_BONE_OPTIONS.map((opt) => (
                              <option key={opt.name} value={opt.name}>
                                {opt.label} ({opt.name})
                              </option>
                            ))}
                          </select>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-center justify-between">
              <button
                type="button"
                onClick={() => handleResetBoneOverrides(activeImportedSession.id)}
                className="rounded border border-[#d1d4db] bg-white px-3 py-1.5 text-[10px] font-bold uppercase text-[#555] hover:bg-[#f4f5f7]"
              >
                Reset Map
              </button>
              <button
                type="button"
                onClick={() => setBoneMapperOpen(false)}
                className="rounded bg-[#e6781e] px-5 py-1.5 text-[11px] font-bold uppercase text-white shadow-sm hover:bg-[#d26a16]"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
