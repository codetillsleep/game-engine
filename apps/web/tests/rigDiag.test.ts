/**
 * Opt-in rigging deformation diagnostic (skipped unless RIG_DIAG_MODELS is set).
 *
 * Usage (PowerShell):
 *   $env:RIG_DIAG_MODELS="C:\path\a.obj;C:\path\b.obj"; npx vitest run tests/rigDiag.test.ts
 *
 * For every procedural clip it measures welded-edge stretch/compression and triangle collapse,
 * grouped by the dominant bone, so skinning regressions can be measured instead of eyeballed.
 */
import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { describe, it } from "vitest";
import {
  computeRigRestProfile,
  DEFAULT_ANIMATION_PARAMS,
  evaluateRigAnimationPose,
  RIG_ANIMATION_CLIPS,
} from "../src/lib/rigAnimations";
import {
  bakeFlattenTiptoePose,
  buildCachedRigMesh,
  detectTiptoeFootPitch,
  estimateInitialRigMarkers,
  evaluateFkPose,
  fitMixamoRigFromMarkers,
  resolveSkinWeightsCached,
} from "../src/lib/rigEditor";

const modelList = (process.env.RIG_DIAG_MODELS ?? "")
  .split(";")
  .map((s) => s.trim())
  .filter((s) => s.length > 0);

const PHASES = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];

describe.skipIf(modelList.length === 0)("rig deformation diagnostic", () => {
  for (const modelPath of modelList) {
    it(`measures deformation quality for ${path.basename(modelPath)}`, () => {
      const text = fs.readFileSync(modelPath, "utf-8");
      const obj = new OBJLoader().parse(text);
      obj.updateMatrixWorld(true);

      let targetObj: THREE.Object3D = obj;
      let markers = estimateInitialRigMarkers(obj);
      if (detectTiptoeFootPitch(obj, markers).isTiptoe) {
        const baked = bakeFlattenTiptoePose(obj, markers);
        if (baked.baked) {
          targetObj = baked.object;
          markers = baked.markers;
        }
      }
      const rig = fitMixamoRigFromMarkers(markers, targetObj, { skeletonLod: "standard_65" });
      const cached = buildCachedRigMesh(targetObj);
      const { weights } = resolveSkinWeightsCached(cached, rig);
      const rest = computeRigRestProfile(rig);

      const lines: string[] = [];
      lines.push(`# ${path.basename(modelPath)}  verts=${cached.vertexCount} welded=${cached.weldedVertexCount}`);
      lines.push(
        `rest: armElev L/R=${rest.restArmElevL.toFixed(1)}/${rest.restArmElevR.toFixed(1)} legSplay=${rest.restLegSplayL.toFixed(1)}/${rest.restLegSplayR.toFixed(1)} footPitch=${rest.restFootPitchL.toFixed(1)}/${rest.restFootPitchR.toFixed(1)} toeCounter=${rest.restToeCounterL.toFixed(1)}/${rest.restToeCounterR.toFixed(1)}`,
      );
      for (const b of rig.bones) {
        if (b.name.includes("_hand_") && !b.name.startsWith("left_hand_")) continue;
        lines.push(
          `bone ${b.name.padEnd(14)} head=[${b.head.map((v) => v.toFixed(3)).join(",")}] tail=[${b.tail.map((v) => v.toFixed(3)).join(",")}]`,
        );
      }

      // Dominant bone per render vertex and per welded vertex
      const domBone = new Int32Array(cached.vertexCount);
      for (let v = 0; v < cached.vertexCount; v += 1) {
        let best = -1;
        let bw = -1;
        for (let k = 0; k < 4; k += 1) {
          const w = weights.weights[v * 4 + k] ?? 0;
          if (w > bw) {
            bw = w;
            best = weights.indices[v * 4 + k] ?? -1;
          }
        }
        domBone[v] = best;
      }
      const weldRep = new Int32Array(cached.weldedVertexCount).fill(-1);
      for (let v = 0; v < cached.vertexCount; v += 1) {
        const wv = cached.vertToWeld[v] ?? -1;
        if (wv >= 0 && (weldRep[wv] ?? -1) < 0) weldRep[wv] = v;
      }

      // Edge arrays index render vertices directly (each undirected edge is stored twice)
      const nEdges = cached.edgeSrc.length;
      const restEdgeLen = new Float64Array(nEdges);
      for (let e = 0; e < nEdges; e += 1) {
        const a = cached.edgeSrc[e] ?? 0;
        const b = cached.edgeDst[e] ?? 0;
        restEdgeLen[e] = Math.hypot(
          (cached.restPositions[a * 3] ?? 0) - (cached.restPositions[b * 3] ?? 0),
          (cached.restPositions[a * 3 + 1] ?? 0) - (cached.restPositions[b * 3 + 1] ?? 0),
          (cached.restPositions[a * 3 + 2] ?? 0) - (cached.restPositions[b * 3 + 2] ?? 0),
        );
      }

      const nTri = cached.triIndices.length / 3;
      const restArea = new Float64Array(nTri);
      const triArea = (P: Float32Array, i: number): number => {
        const a = cached.triIndices[i * 3] ?? 0;
        const b = cached.triIndices[i * 3 + 1] ?? 0;
        const c = cached.triIndices[i * 3 + 2] ?? 0;
        const ux = (P[b * 3] ?? 0) - (P[a * 3] ?? 0);
        const uy = (P[b * 3 + 1] ?? 0) - (P[a * 3 + 1] ?? 0);
        const uz = (P[b * 3 + 2] ?? 0) - (P[a * 3 + 2] ?? 0);
        const vx = (P[c * 3] ?? 0) - (P[a * 3] ?? 0);
        const vy = (P[c * 3 + 1] ?? 0) - (P[a * 3 + 1] ?? 0);
        const vz = (P[c * 3 + 2] ?? 0) - (P[a * 3 + 2] ?? 0);
        return 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
      };
      for (let i = 0; i < nTri; i += 1) restArea[i] = triArea(cached.restPositions, i);

      // Seam-split detection: render copies of one welded vertex must stay coincident after skinning
      const seamSplitCount = (P: Float32Array): number => {
        let n = 0;
        for (const g of cached.weldGroups) {
          if (g.length < 2) continue;
          const a = g[0] ?? 0;
          for (let i = 1; i < g.length; i += 1) {
            const b = g[i] ?? 0;
            const d = Math.hypot(
              (P[a * 3] ?? 0) - (P[b * 3] ?? 0),
              (P[a * 3 + 1] ?? 0) - (P[b * 3 + 1] ?? 0),
              (P[a * 3 + 2] ?? 0) - (P[b * 3 + 2] ?? 0),
            );
            if (d > 0.002) {
              n += 1;
              break;
            }
          }
        }
        return n;
      };
      void weldRep;

      const boneName = (id: number) => rig.bones[id]?.name ?? `#${id}`;
      const summary: Array<{ clip: string; score: number }> = [];

      for (const clip of RIG_ANIMATION_CLIPS) {
        if (clip.id === "t_pose") continue;
        const perBone = new Map<string, { stretch: number; squash: number; collapse: number; worstRatio: number; worstPh: number }>();
        let clipScore = 0;
        for (const ph of PHASES) {
          const dqsBlend = Number(process.env.RIG_DIAG_DQS ?? "0") || 0;
          const pose = evaluateRigAnimationPose(clip, ph, DEFAULT_ANIMATION_PARAMS, rest);
          const fk = evaluateFkPose(cached, rig, weights, pose.rotations, pose.rootOffset, {
            lockGroundToRestMinY: true,
            dqsBlend,
          });
          const P = fk.deformedPositions;
          const splits = seamSplitCount(P);
          if (splits > 0) {
            const rec = perBone.get("<seam-splits>") ?? { stretch: 0, squash: 0, collapse: 0, worstRatio: 1, worstPh: 0 };
            rec.stretch += splits;
            perBone.set("<seam-splits>", rec);
            clipScore += splits;
          }
          for (let e = 0; e < nEdges; e += 1) {
            const rl = restEdgeLen[e] ?? 0;
            if (rl < 1e-5) continue;
            const a = cached.edgeSrc[e] ?? 0;
            const b = cached.edgeDst[e] ?? 0;
            const dl = Math.hypot(
              (P[a * 3] ?? 0) - (P[b * 3] ?? 0),
              (P[a * 3 + 1] ?? 0) - (P[b * 3 + 1] ?? 0),
              (P[a * 3 + 2] ?? 0) - (P[b * 3 + 2] ?? 0),
            );
            const r = dl / rl;
            if (r > 1.6 || r < 0.45) {
              const key = boneName(domBone[a] ?? -1);
              const rec = perBone.get(key) ?? { stretch: 0, squash: 0, collapse: 0, worstRatio: 1, worstPh: 0 };
              if (r > 1.6) rec.stretch += 1;
              else rec.squash += 1;
              const dev = r > 1 ? r : 1 / r;
              const worstDev = rec.worstRatio > 1 ? rec.worstRatio : 1 / rec.worstRatio;
              if (dev > worstDev) {
                rec.worstRatio = r;
                rec.worstPh = ph;
              }
              perBone.set(key, rec);
              clipScore += 1;
            }
          }
          for (let i = 0; i < nTri; i += 1) {
            const ra = restArea[i] ?? 0;
            if (ra < 1e-9) continue;
            const ratio = triArea(P, i) / ra;
            if (ratio < 0.12) {
              const key = boneName(domBone[cached.triIndices[i * 3] ?? 0] ?? -1);
              const rec = perBone.get(key) ?? { stretch: 0, squash: 0, collapse: 0, worstRatio: 1, worstPh: 0 };
              rec.collapse += 1;
              perBone.set(key, rec);
              clipScore += 1;
            }
          }
        }
        summary.push({ clip: clip.id, score: clipScore });
        const rows = [...perBone.entries()].sort(
          (x, y) => y[1].stretch + y[1].squash + y[1].collapse - (x[1].stretch + x[1].squash + x[1].collapse),
        );
        lines.push(`\n## ${clip.id}  badEdges+collapsedTris (summed over ${PHASES.length} phases) = ${clipScore}`);
        for (const [bn, rec] of rows.slice(0, 8)) {
          lines.push(
            `  ${bn.padEnd(22)} stretch=${rec.stretch} squash=${rec.squash} collapse=${rec.collapse} worst=${rec.worstRatio.toFixed(2)}@${rec.worstPh}`,
          );
        }
        // Worst edges at the clip's most-deformed phase, with positions + weights for pinpointing
        if (process.env.RIG_DIAG_WORST) {
          let worstPh = 0;
          let worstCount = -1;
          for (const rec of perBone.values()) {
            if (rec.stretch + rec.squash > worstCount) {
              worstCount = rec.stretch + rec.squash;
              worstPh = rec.worstPh;
            }
          }
          const dqsBlend = Number(process.env.RIG_DIAG_DQS ?? "0") || 0;
          const pose = evaluateRigAnimationPose(clip, worstPh, DEFAULT_ANIMATION_PARAMS, rest);
          const fk = evaluateFkPose(cached, rig, weights, pose.rotations, pose.rootOffset, {
            lockGroundToRestMinY: true,
            dqsBlend,
          });
          const P = fk.deformedPositions;
          const cands: Array<{ e: number; dev: number; r: number }> = [];
          for (let e = 0; e < nEdges; e += 2) {
            const rl = restEdgeLen[e] ?? 0;
            if (rl < 1e-5) continue;
            const a = cached.edgeSrc[e] ?? 0;
            const b = cached.edgeDst[e] ?? 0;
            const dl = Math.hypot(
              (P[a * 3] ?? 0) - (P[b * 3] ?? 0),
              (P[a * 3 + 1] ?? 0) - (P[b * 3 + 1] ?? 0),
              (P[a * 3 + 2] ?? 0) - (P[b * 3 + 2] ?? 0),
            );
            const r = dl / rl;
            cands.push({ e, dev: r > 1 ? r : 1 / r, r });
          }
          cands.sort((x, y) => y.dev - x.dev);
          const fmtW = (v: number) => {
            const parts: string[] = [];
            for (let k = 0; k < 4; k += 1) {
              const w = weights.weights[v * 4 + k] ?? 0;
              if (w > 0.01) parts.push(`${boneName(weights.indices[v * 4 + k] ?? -1)}:${w.toFixed(2)}`);
            }
            return parts.join(" ");
          };
          const fmtP = (v: number) =>
            `[${[0, 1, 2].map((k) => (cached.restPositions[v * 3 + k] ?? 0).toFixed(3)).join(",")}]`;
          lines.push(`  worst edges @phase ${worstPh}:`);
          const seen = new Set<number>();
          let shown = 0;
          for (const c of cands) {
            if (shown >= 6) break;
            const a = cached.edgeSrc[c.e] ?? 0;
            const b = cached.edgeDst[c.e] ?? 0;
            const key = cached.vertToWeld[a] ?? a;
            if (seen.has(key)) continue;
            seen.add(key);
            shown += 1;
            lines.push(
              `    r=${c.r.toFixed(2)} len=${(restEdgeLen[c.e] ?? 0).toFixed(4)} A${fmtP(a)} {${fmtW(a)}}  B${fmtP(b)} {${fmtW(b)}}`,
            );
          }
        }
      }
      lines.push("\n## SUMMARY");
      for (const s of summary) lines.push(`  ${s.clip.padEnd(18)} ${s.score}`);
      const total = summary.reduce((acc, s) => acc + s.score, 0);
      lines.push(`  TOTAL ${total}`);

      const outDir = process.env.RIG_DIAG_OUT ?? path.dirname(modelPath);
      const outPath = path.join(outDir, `rigdiag_${path.basename(modelPath, ".obj")}.txt`);
      fs.writeFileSync(outPath, lines.join("\n"), "utf-8");
      console.log(`wrote ${outPath} TOTAL=${total}`);
    }, 240_000);
  }
});

// Keep THREE import used for type-checking parity with other tests
void THREE;
