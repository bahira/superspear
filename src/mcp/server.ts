#!/usr/bin/env node
// SPEAR MCP Server — exposes the symbolic regression engine to LLM agents.
//
// Tools: discover, discover_codec, fuse_kernels, discover_policy, discover_bf16, discover_index, discover_bound, discover_grad, discover_control, discover_ode, emit_fast, list_kernels, get_kernel, evaluate_kernel, run_benchmark, run_benchmark_status, run_benchmark_cancel
// Transport: stdio (standard for local MCP servers)
//
// Usage: npx tsx src/mcp/server.ts
// Or add to Claude Desktop / Cursor / Windsurf config:
//   { "command": "npx", "args": ["tsx", "path/to/src/mcp/server.ts"] }

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import {
  parseFormula,
  parseNode,
  evaluateScalar,
  evaluateNode,
  estimateCost,
  nodeToString,
  toPython,
  toC,
  toMisraC,
  setTranscendentalCost,
  resetTranscendentalCost,
  type NodeOp,
} from "../lib/spear/engine.js";
import {
  discoverMemoryAware,
  discoverDequantizer,
  discoverPredictor,
  toFusedStreamC,
  discoverMemoryPolicy,
} from "../lib/spear/memory.js";
import {
  discoverBf16,
  discoverLearnedIndex,
  discoverCertifiedBound,
} from "../lib/spear/certified-discovery.js";
import {
  discoverForwardBackward,
  discoverControlLaw,
  discoverOde,
  discoverInvariant,
} from "../lib/spear/calculus-dynamics.js";
import {
  createScratch,
  evalNodeFast,
  rankByWallClockC99,
} from "../lib/spear/fast-eval.js";
import {
  analyzeSafeRails,
  toFastC99Stream,
  toCudaKernel,
  toBf16x2CudaKernel,
  toFusedCudaKernel,
  toPackedDequantCuda,
  toTritonKernel,
  toWgslKernel,
} from "../lib/spear/fast-codegen.js";
import { toWasmSimd128Bytes } from "../lib/spear/wasm-simd.js";
import { evolveHybrid } from "../lib/spear/rust-bridge.js";
import { buildKernelIndex, similarKernels, similarKernelsById } from "../lib/spear/kernel-index.js";
import { profileReport } from "../lib/spear/cost-profiles.js";
import { auditKernel } from "../lib/spear/speed-audit.js";
import { toWasmBytes } from "../lib/spear/wasm.js";
import { buildTasks } from "../lib/spear/benchmarks.js";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { spawn, type ChildProcess } from "node:child_process";

// ---------------------------------------------------------------------------
// Ledger access
// ---------------------------------------------------------------------------

// The ledger sits at the repo root; the published spear-mcp package ships a
// copy inside dist/, so try the known locations instead of one fixed path.
function findLedger(): string {
  const here = import.meta.dirname ?? ".";
  const candidates = [
    process.env.SPEAR_LEDGER,
    join(here, "..", "..", "spear-hall-of-fame.json"),
    join(here, "..", "spear-hall-of-fame.json"),
    join(here, "spear-hall-of-fame.json"),
  ].filter((p): p is string => typeof p === "string" && p.length > 0);
  return candidates.find((p) => existsSync(p)) ?? candidates[1];
}
const LEDGER_PATH = findLedger();
const PKG_VERSION = (() => {
  const here = import.meta.dirname ?? ".";
  for (const p of [join(here, "..", "..", "package.json"), join(here, "..", "package.json")]) {
    try {
      return JSON.parse(readFileSync(p, "utf8")).version as string;
    } catch {}
  }
  return "0.0.0";
})();

function loadLedger(): Record<string, any> {
  try {
    return JSON.parse(readFileSync(LEDGER_PATH, "utf8"));
  } catch {
    return {};
  }
}

// ---------------------------------------------------------------------------
// Server setup
// ---------------------------------------------------------------------------

const server = new McpServer({
  name: "spear-kernels",
  version: PKG_VERSION,
});

// ---------------------------------------------------------------------------
// Tool 1: discover — evolve a kernel for a target formula
// ---------------------------------------------------------------------------

server.tool(
  "discover",
  "Discover an optimized closed-form approximation of a target mathematical expression using genetic programming. Returns the discovered formula, its cost in ALU/SFU units, MSE, R², holdout R², and MISRA-C/WASM exports. Results scoring R² < 0.9 are rejected by a validity gate and returned WITHOUT exports — a formula that explains nothing must not ship as a discovery.",
  {
    formula: z.string().describe("Target expression in SPEAR syntax, e.g. 'sin(x) * exp(-x / 3)' or 'x^2.4'"),
    varName: z.string().optional().describe("Variable name (default: auto-detected)"),
    lo: z.number().optional().describe("Domain lower bound (default: -5)"),
    hi: z.number().optional().describe("Domain upper bound (default: 5)"),
    domains: z.record(z.string(), z.tuple([z.number(), z.number()])).optional().describe("Per-variable domain override, e.g. {age: [0, 40], imp: [0, 1]}. One shared lo/hi pair is wrong for variables with different natural ranges and turns well-posed targets ill-posed."),
    rows: z.number().optional().describe("Number of sample points (default: 400)"),
    generations: z.number().optional().describe("Evolution generations (default: 60, range 5–200)"),
    populationSize: z.number().optional().describe("Population size (default: 120)"),
    transcendentals: z.boolean().optional().describe("Allow exp/sin/cos/log/atan/asin/tanh/acos/erf in search (default true)"),
    transcendentalCost: z.number().optional().describe("Cost in ALU/SFU units per transcendental op (default 20). Set to 1 for bandwidth-bound GPUs where SFU ops are effectively free — removes the anti-transcendental bias."),
    profile: z.enum(["compute", "memory_bound", "energy", "latency_wcet", "cache_aware", "throughput", "numerical_stability", "gpu_hierarchy", "io_storage", "power_thermal"]).optional().describe("Optimization objective: 'compute' (default ALU/SFU) or 'memory_bound' (Roofline bytes-read + column pruning + fused streaming C99). Every other name (energy, latency_wcet, cache_aware, throughput, numerical_stability, gpu_hierarchy, io_storage, power_thermal) runs the same discovery and reports it under that cost model (relative weights, documented - they do not change the search)."),
    bytesPerVar: z.number().optional().describe("Bytes per distinct input column in memory_bound mode (default: 4)."),
    bandwidthGBs: z.number().optional().describe("Memory bandwidth in GB/s for Roofline estimate in memory_bound mode (default: 50)."),
    peakGflops: z.number().optional().describe("Peak compute throughput in GFLOP/s for Roofline estimate in memory_bound mode (default: 120)."),
    backend: z.enum(["auto", "ts", "rust"]).optional().describe("Evolution backend: 'auto' (default, uses multi-thread spear-rs if built else TS RPN VM), 'ts', or 'rust'."),
    verifySpeed: z.boolean().optional().describe("When true, compile and time top accurate Pareto candidates with gcc -std=c99 -O3 -march=native to select the fastest measured kernel."),
  },
  async ({ formula, varName, lo, hi, domains, rows: rowsIn, generations, populationSize, transcendentals, transcendentalCost, profile, bytesPerVar, bandwidthGBs, peakGflops, backend, verifySpeed }, extra) => {
    try {
      const target = parseFormula(formula);
      const vars = [...new Set(collectVarNames(target))];
      if (vars.length === 0) return err("The formula must contain at least one variable.");

      const vName = varName ?? vars[0];
      if (!vars.includes(vName)) return err(`Variable '${vName}' is not present in the formula.`);

      const loV = num(lo, -5);
      const hiV = num(hi, 5);
      const rows = clampInt(rowsIn ?? 400, 20, 4000);
      const gens = clampInt(generations ?? 60, 5, 200);
      const pop = clampInt(populationSize ?? 120, 20, 300);

      if (profile === "memory_bound") {
        const res = discoverMemoryAware(
          { formula, lo: loV, hi: hiV, domains: domains as Record<string, [number, number]> | undefined, rows },
          {
            generations: gens,
            populationSize: pop,
            transcendentals: transcendentals !== false,
            profile: {
              ...(bytesPerVar !== undefined ? { bytesPerVar: num(bytesPerVar, 4) } : {}),
              ...(bandwidthGBs !== undefined ? { bandwidthGBs: num(bandwidthGBs, 50) } : {}),
              ...(peakGflops !== undefined ? { peakGflops: num(peakGflops, 120) } : {}),
              transcendentalCost: num(transcendentalCost, 20),
            },
          },
        );
        const MIN_R2 = 0.9;
        if (!Number.isFinite(res.mse) || !Number.isFinite(res.r2) || res.r2 < MIN_R2) {
          return err(
            `discovery rejected by the validity gate - R2 ${Number.isFinite(res.r2) ? res.r2.toFixed(4) : "NaN"} < ${MIN_R2} ` +
            `(MSE ${res.mse}, holdout R2 ${Number.isFinite(res.r2Holdout) ? res.r2Holdout.toFixed(4) : "NaN"}). ` +
            `Candidate formula: ${res.formula}.`,
          );
        }
        const targetCost = estimateCost(target);
        return ok({
          discovered_formula: res.formula,
          profile: "memory_bound",
          cost_units: res.costUnits,
          mse: res.mse,
          r2: res.r2,
          r2_holdout: res.r2Holdout,
          target_cost_units: targetCost,
          speedup_vs_target: +(targetCost / Math.max(1, res.costUnits)).toFixed(2),
          generations_used: res.generationsUsed,
          duration_ms: res.durationMs,
          roofline: res.roofline,
          baseline_roofline: res.baselineRoofline,
          vars_dropped: res.varsDropped,
          bytes_saved_pct: +res.bytesSavedPct.toFixed(2),
          stream_c: res.streamC,
          misra_c: res.misraC,
          python: res.python,
          wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
        });
      }

      // dataset: quasi-uniform grids per variable over [lo,hi]; each variable
      // gets its own irrational multiplier so multi-var regressors aren't
      // correlated on the diagonal (single-var stays bit-identical to before).
      // `domains` overrides the shared lo/hi per variable: age ∈ [0,40] and
      // imp ∈ [0,1] sharing one range is how a well-posed target turns
      // ill-posed, and ill-posed targets are where cold GP escapes by
      // dropping a variable (see the validity gate below).
      const PHIS = [0.6180339887, 0.7548776662, 0.5698402909, 0.4543574345, 0.3786891456];
      const rangeOf = (v: string): [number, number] => {
        const d = (domains as Record<string, [number, number]> | undefined)?.[v];
        return d ? [d[0], d[1]] : [loV, hiV];
      };
      const gridAt = (v: string, vi: number, phase: number): Float64Array => {
        const [lv, hv] = rangeOf(v);
        const arr = new Float64Array(rows);
        for (let i = 0; i < rows; i++) arr[i] = lv + ((hv - lv) * ((i * PHIS[vi % PHIS.length] + phase) % 1));
        return arr;
      };
      const varsMap: Record<string, Float64Array> = {};
      vars.forEach((v, vi) => { varsMap[v] = gridAt(v, vi, 0); });
      const ys = new Float64Array(rows);
      for (let i = 0; i < rows; i++) {
        const pt: Record<string, number> = {};
        for (const v of vars) pt[v] = varsMap[v][i];
        ys[i] = evaluateScalar(target, pt);
        if (!Number.isFinite(ys[i])) return err(`Non-finite value at ${JSON.stringify(pt)}.`);
      }

      // evolve with variance-normalized, Keijzer-affine-scaled fitness so
      // low-amplitude targets (e.g. SE(3) Taylor kernels in [0.08, 0.10])
      // cannot collapse to a constant under absolute MSE + complexity pressure.
      const {
        evolve,
        fitLinearScaling,
        wrapAffine,
        refineConstants,
        simplify,
        makeNode,
      } = await import("../lib/spear/engine.js");
      type SpearNode = import("../lib/spear/engine.js").SpearNode;
      const { mse, linfError, r2Score } = await import("../lib/spear/math-utils.js");

      let ySum = 0;
      for (let i = 0; i < rows; i++) ySum += ys[i];
      const yMean = ySum / rows;
      let yVarSum = 0;
      for (let i = 0; i < rows; i++) {
        const d = ys[i] - yMean;
        yVarSum += d * d;
      }
      const yVar = yVarSum / rows;

      let best: SpearNode;
      let gensUsed = 0;
      let durationMs = 0;
      let backendUsed: "rust" | "ts" = "ts";
      let measuredNsPerElem: number | null = null;
      const domMap: Record<string, [number, number]> = {};
      for (const v of vars) domMap[v] = rangeOf(v);

      if (yVar < 1e-24) {
        best = makeNode("const", { value: yMean });
      } else {
        const yVarSafe = yVar;
        const yStdSafe = Math.sqrt(yVarSafe);
        const scaled = new Float64Array(rows);
        const evalScratch = createScratch(rows);
        const opsList: NodeOp[] = transcendentals !== false
          ? ["add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "max", "min", "exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf"]
          : ["add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "max", "min"];
        const transCost = num(transcendentalCost, 20);
        const normLoss = (cand: SpearNode): number => {
          try {
            const pred = evalNodeFast(cand, varsMap, rows, evalScratch);
            for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return Infinity;
            const m = mse(pred, ys);
            const li = linfError(pred, ys);
            if (!Number.isFinite(m) || !Number.isFinite(li)) return Infinity;
            return m / yVarSafe + 0.05 * (li / yStdSafe);
          } catch {
            return Infinity;
          }
        };
        const materialize = (cand: SpearNode): SpearNode => {
          const pred = evalNodeFast(cand, varsMap, rows, evalScratch);
          const { a, b } = fitLinearScaling(pred, ys);
          if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) {
            return makeNode("const", { value: Number.isFinite(b) ? b : yMean });
          }
          if (Math.abs(a - 1) > 1e-9 || Math.abs(b) > 1e-9) {
            return wrapAffine(cand, a, b);
          }
          return simplify(cand);
        };

        // MCP progress: a discover run is minutes long and clients time out on
        // silence. When the request carries a progressToken, stream one
        // notification per ~5% of the budget (the TS backend only: spear-rs has
        // no per-generation callback). Fire-and-forget - progress must never
        // slow or fail the search.
        const progressToken = extra?._meta?.progressToken;
        let lastNotified = -1;
        const notifyProgress = progressToken === undefined
          ? undefined
          : (rec: { generation: number; bestFitness: number }) => {
              const step = Math.max(1, Math.floor(gens / 20));
              if (rec.generation !== gens - 1 && rec.generation - lastNotified < step) return;
              lastNotified = rec.generation;
              void extra.sendNotification({
                method: "notifications/progress",
                params: {
                  progressToken,
                  progress: rec.generation + 1,
                  total: gens,
                  message: `generation ${rec.generation + 1}/${gens} - best fitness ${rec.bestFitness.toFixed(4)}`,
                },
              }).catch(() => {});
            };

        const hybrid = evolveHybrid(
          {
            variables: vars,
            ops: opsList,
            maxDepth: 5,
            populationSize: pop,
            generations: gens,
            constRange: [-5, 5],
            transcendentalCost: transCost,
            x: vars.map((v) => Array.from(varsMap[v])),
            y: Array.from(ys),
          },
          backend ?? "auto",
          (r) => ({ best: r.best, front: r.front, gensUsed: r.generationsUsed, durationMs: r.durationMs, fromRust: true }),
          () => {
            setTranscendentalCost(transCost);
            try {
              const result = evolve({
                variables: vars,
                constRange: [-5, 5],
                ops: opsList,
                maxDepth: 5,
                populationSize: pop,
                generations: gens,
                ...(notifyProgress ? { onGeneration: notifyProgress } : {}),
              }, (node) => {
                try {
                  const pred = evalNodeFast(node, varsMap, rows, evalScratch);
                  for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
                  const { a, b } = fitLinearScaling(pred, ys);
                  if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) {
                    return { fitness: -1e9, size: node.size };
                  }
                  for (let i = 0; i < rows; i++) {
                    const sv = a * pred[i] + b;
                    if (!Number.isFinite(sv)) return { fitness: -1e9, size: node.size };
                    scaled[i] = sv;
                  }
                  const nmse = mse(scaled, ys) / yVarSafe;
                  const nlinf = linfError(scaled, ys) / yStdSafe;
                  if (!Number.isFinite(nmse) || !Number.isFinite(nlinf)) return { fitness: -1e9, size: node.size };
                  return { fitness: -(nmse + 0.05 * nlinf), size: node.size, extra: nlinf };
                } catch {
                  return { fitness: -1e9, size: node.size };
                }
              });
              return { best: result.best, front: result.front, gensUsed: result.history.length, durationMs: result.durationMs, fromRust: false };
            } finally {
              resetTranscendentalCost();
            }
          },
        );
        backendUsed = hybrid.backendUsed;
        const evOut = hybrid.result;

        const cands = [evOut.best, ...evOut.front.slice(0, 8)];
        let bestPicked = evOut.fromRust ? simplify(evOut.best) : materialize(evOut.best);
        let bestLoss = normLoss(bestPicked);
        let bestPickedCost = estimateCost(bestPicked);
        const refinedPool: { node: SpearNode; loss: number; cost: number }[] = [{ node: bestPicked, loss: bestLoss, cost: bestPickedCost }];
        for (const cand of cands) {
          try {
            const wrapped = evOut.fromRust ? simplify(cand) : materialize(cand);
            const refined = refineConstants(wrapped, normLoss, 60);
            const cost = estimateCost(refined.node);
            refinedPool.push({ node: refined.node, loss: refined.score, cost });
            if (
              refined.score < bestLoss - 1e-12 ||
              (Math.abs(refined.score - bestLoss) <= 1e-12 && cost < bestPickedCost)
            ) {
              bestPicked = refined.node;
              bestLoss = refined.score;
              bestPickedCost = cost;
            }
          } catch {
            continue;
          }
        }
        if (verifySpeed) {
          const accTol = Math.max(bestLoss * 1.15, bestLoss + 1e-4);
          const accurate = refinedPool
            .filter((p) => Number.isFinite(p.loss) && p.loss <= accTol)
            .map((p) => p.node);
          const uniqueNodes: SpearNode[] = [];
          const seenStr = new Set<string>();
          for (const nd of accurate) {
            const s = nodeToString(nd);
            if (!seenStr.has(s)) { seenStr.add(s); uniqueNodes.push(nd); }
          }
          if (uniqueNodes.length > 0) {
            const candRails = analyzeSafeRails(uniqueNodes, domMap);
            const ranked = rankByWallClockC99(uniqueNodes, vars, domMap, {
              safePdivKeys: candRails.safePdivKeys,
              safeSqrtKeys: candRails.safeSqrtKeys,
            });
            if (ranked.length > 0) {
              bestPicked = ranked[0].node;
              measuredNsPerElem = +ranked[0].nsPerElem.toFixed(4);
            }
          }
        }
        best = bestPicked;
        gensUsed = evOut.gensUsed;
        durationMs = evOut.durationMs;
      }

      const predFinal = evalNodeFast(best, varsMap, rows);
      const finalMse = mse(predFinal, ys);
      const finalR2 = r2Score(predFinal, ys);
      const targetCost = estimateCost(target);
      const bestCost = estimateCost(best);
      const rails = analyzeSafeRails([best], domMap);

      // Holdout: an independent phase-shifted sample of the same domains. A
      // closed form cannot truly overfit the grid, but this number still
      // catches conditioning accidents the training points hide, and it is
      // the honest score to quote.
      const varsMapHo: Record<string, Float64Array> = {};
      vars.forEach((v, vi) => { varsMapHo[v] = gridAt(v, vi, 0.5); });
      const ysHo = new Float64Array(rows);
      for (let i = 0; i < rows; i++) {
        const pt: Record<string, number> = {};
        for (const v of vars) pt[v] = varsMapHo[v][i];
        ysHo[i] = evaluateScalar(target, pt);
      }
      const r2Ho = r2Score(evalNodeFast(best, varsMapHo, rows), ysHo);

      // Validity gate. Cold GP on an ill-conditioned target escapes by
      // ignoring a variable entirely: `imp * exp(-lam * age)` with both
      // variables on one [-6,6] range "converged" to
      // `acos(log(max(age, 1e-30)))` (R² 0.006, and 0.72 with three times the
      // budget) — and the tool still shipped that as a discovery with WASM
      // and Python exports attached. Exports for a formula that explains
      // nothing are worse than no result: refuse them.
      const MIN_R2 = 0.9;
      if (!Number.isFinite(finalMse) || !Number.isFinite(finalR2) || finalR2 < MIN_R2) {
        return err(
          `discovery rejected by the validity gate - R2 ${Number.isFinite(finalR2) ? finalR2.toFixed(4) : "NaN"} < ${MIN_R2} ` +
          `(MSE ${finalMse}, holdout R2 ${Number.isFinite(r2Ho) ? r2Ho.toFixed(4) : "NaN"}). ` +
          `Candidate formula: ${nodeToString(best)}. ` +
          `Suggestions: per-variable domains via 'domains' (e.g. {age: [0, 40]}), more generations, another seed (the GP is stochastic: the same problem may pass or not depending on the draw), or a better-conditioned target.`,
        );
      }

      return ok({
        discovered_formula: nodeToString(best),
        backend_used: backendUsed,
        cost_units: bestCost,
        mse: finalMse,
        r2: finalR2,
        r2_holdout: r2Ho,
        target_cost_units: targetCost,
        speedup_vs_target: +(targetCost / Math.max(1, bestCost)).toFixed(2),
        measured_ns_per_elem: measuredNsPerElem,
        rails_elided: rails.elidedCount,
        total_guarded_ops: rails.totalGuardedOps,
        generations_used: gensUsed,
        duration_ms: durationMs,
        // energy / WCET / cache-aware are REPORTED under their cost model on
        // the discovered kernel (relative units, no clock claim); the search
        // itself is unchanged - it does not consume OP_COST.
        ...(profile !== undefined && profile !== "compute"
          ? (() => {
              const rep = profileReport(best);
              return {
                profile,
                profile_metrics: {
                  energy_units_0_1pj: rep.energyUnits,
                  wcet_cycles: rep.wcetCycles,
                  working_set_bytes: rep.workingSetBytes,
                  cache_level: rep.cacheLevel,
                  traffic_bytes_per_element: rep.trafficBytesPerElement,
                  ops_per_element: rep.opsPerElement,
                  pipeline_ratio: +rep.pipelineRatio.toFixed(3),
                  dynamic_range: Number.isFinite(rep.dynamicRange) ? +rep.dynamicRange.toFixed(3) : null,
                  ulp_bound_f32: rep.ulpBoundF32,
                  overflow_risk_f32: Number.isFinite(rep.overflowRiskF32) ? +rep.overflowRiskF32.toExponential(2) : null,
                  registers: rep.registers,
                  occupancy_warps: rep.occupancyWarps,
                  shared_memory_bytes: rep.sharedMemoryBytes,
                  arithmetic_intensity: +rep.arithmeticIntensity.toFixed(3),
                  machine_balance: rep.machineBalance,
                  compressed_bytes_per_element: +rep.compressedBytesPerElement.toFixed(3),
                  sustained_freq_ratio: +rep.sustainedFreqRatio.toFixed(3),
                  thermally_limited: rep.thermallyLimited,
                },
              };
            })()
          : {}),
        nearest_known_kernel: (() => {
          // Which hall-of-fame kernel does this discovery resemble? Exact
          // signature index over the ledger - pruning cannot drop the true
          // nearest neighbour, and the open fraction is reported as measured.
          const ki = buildKernelIndex(loadLedger());
          const hit = ki ? similarKernels(ki, best, 1)[0] : undefined;
          return hit ? { id: hit.id, score: hit.score, dots: hit.dots, signatures: hit.count } : null;
        })(),
        misra_c: toMisraC(best, fnId("discovered"), `const float ${vars.join(", const float ")}`),
        python: toPython(best, fnId("discovered")),
        wasm_base64: Buffer.from(toWasmBytes(best)).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1c: speed_audit - where is this kernel slow, and what do I do?
// ---------------------------------------------------------------------------

server.tool(
  "speed_audit",
  "Audit one kernel's speed in a single call: the full cost profile across every deployment domain (energy, WCET critical path, cache working set, throughput/ILP, numerical stability, GPU hierarchy, I/O compression, power/thermal), the nearest hall-of-fame champions with their fast slots, one bottleneck verdict (kernel_choice | power_thermal | gpu_occupancy | memory_bound | latency | compute) and ordered recommendations (swap champion, use a fast slot, or run discover). Static and deterministic: cost units, never a wall-clock claim.",
  {
    formula: z.string().describe("Kernel expression in SPEAR syntax, e.g. 'x / (1 + exp(-x))' or 'sin(x) * exp(-x / 3)'. For arbitrary project code, extract the hot math expression first."),
    k: z.number().optional().describe("How many nearest champions to compare (default 3, range 1-10)"),
  },
  async ({ formula, k }) => {
    try {
      const a = auditKernel(formula, { k });
      const p = a.profiles;
      return ok({
        formula: a.normalized,
        cost_units: a.costUnits,
        bottleneck: a.bottleneck,
        profiles: {
          energy_units_0_1pj: p.energyUnits,
          wcet_cycles: p.wcetCycles,
          working_set_bytes: p.workingSetBytes,
          cache_level: p.cacheLevel,
          traffic_bytes_per_element: p.trafficBytesPerElement,
          ops_per_element: p.opsPerElement,
          pipeline_ratio: +p.pipelineRatio.toFixed(3),
          dynamic_range: Number.isFinite(p.dynamicRange) ? +p.dynamicRange.toFixed(3) : null,
          ulp_bound_f32: p.ulpBoundF32,
          ulp_bound_f64: p.ulpBoundF64,
          overflow_risk_f32: Number.isFinite(p.overflowRiskF32) ? +p.overflowRiskF32.toExponential(2) : null,
          registers: p.registers,
          occupancy_warps: p.occupancyWarps,
          shared_memory_bytes: p.sharedMemoryBytes,
          arithmetic_intensity: +p.arithmeticIntensity.toFixed(3),
          machine_balance: p.machineBalance,
          compressed_bytes_per_element: +p.compressedBytesPerElement.toFixed(3),
          sustained_freq_ratio: +p.sustainedFreqRatio.toFixed(3),
          thermally_limited: p.thermallyLimited,
        },
        champions: a.champions.map((c) => ({
          id: c.id,
          title: c.title,
          score: c.score,
          cost_units: c.costUnits,
          speedup_vs_query: c.speedupVsQuery,
          fast_slot: c.fastSlot,
        })),
        recommendations: a.recommendations,
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);


// ---------------------------------------------------------------------------
// Tool 1d: discover_codec — packed dequantizer or closed-loop DPCM predictor
// ---------------------------------------------------------------------------

server.tool(
  "discover_codec",
  "Discover a symbolic compression codec for memory-bound arrays: either a packed 4/8-bit algebraic non-uniform dequantizer approximating Lloyd-Max centroids, or a closed-loop DPCM residual predictor minimizing quantized Shannon entropy. Emits strict C99 streaming encode/decode routines.",
  {
    mode: z.enum(["dequantizer", "predictor"]).describe("Codec mode: 'dequantizer' (4/8-bit Lloyd-Max curve) or 'predictor' (closed-loop DPCM residual entropy)"),
    samples: z.array(z.number()).min(16).describe("Representative sample array (distribution for dequantizer, ordered series for predictor)"),
    bits: z.number().optional().describe("Quantization bits: 4 or 8 for dequantizer (default 4); 2–16 for predictor (default 8)"),
    lags: z.number().optional().describe("Autoregressive lag count for predictor mode (default 3, range 1–8)"),
    step: z.number().optional().describe("Optional explicit quantization step delta for predictor mode"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
  },
  async ({ mode, samples, bits, lags, step, generations, populationSize, seed }) => {
    try {
      if (mode === "dequantizer") {
        const b: 4 | 8 = bits === 8 ? 8 : 4;
        const res = discoverDequantizer(samples, { bits: b, generations, populationSize, seed });
        return ok({
          mode,
          bits: res.bits,
          levels: res.levels,
          scale: res.scale,
          formula: res.formula,
          rmse_uniform: res.rmseUniform,
          rmse_lloyd_oracle: res.rmseLloydOracle,
          rmse_spear: res.rmseSpear,
          sqnr_db_uniform: +res.sqnrDbUniform.toFixed(2),
          sqnr_db_spear: +res.sqnrDbSpear.toFixed(2),
          compression_ratio: res.compressionRatio,
          bytes_per_elem: res.bytesPerElem,
          duration_ms: res.durationMs,
          c_code: res.cCode,
        });
      }
      const res = discoverPredictor(samples, { lags, step, bits, generations, populationSize, seed });
      return ok({
        mode,
        lags: res.lags,
        delta: res.delta,
        formula: res.formula,
        raw_f32_bits: res.rawF32Bits,
        raw_quant_bits: +res.rawQuantBits.toFixed(4),
        delta_1st_bits: +res.delta1stBits.toFixed(4),
        spear_bits: +res.spearBits.toFixed(4),
        compression_vs_f32: +res.compressionVsF32.toFixed(2),
        mse_residual: res.mseResidual,
        duration_ms: res.durationMs,
        c_code: res.cCode,
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1c: fuse_kernels — multi-output CSE DAG & single-pass C99 streaming
// ---------------------------------------------------------------------------

server.tool(
  "fuse_kernels",
  "Fuse multiple scalar formulas sharing inputs into a single-pass strict C99 streaming kernel with topological common-subexpression elimination (CSE) and optional sum/max scalar reduction (zero output array writes).",
  {
    formulas: z.record(z.string(), z.string()).describe("Map of output name -> SPEAR formula string"),
    fnName: z.string().optional().describe("Generated C99 function name (default: spear_fused_stream)"),
    reduce: z.enum(["none", "sum", "max"]).optional().describe("Optional single-pass reduction mode (default: 'none')"),
  },
  async ({ formulas, fnName, reduce }) => {
    try {
      const entries = Object.entries(formulas as Record<string, string>);
      if (entries.length === 0) return err("Provide at least one output formula.");
      const outputs = entries.map(([name, expr]) => ({ name, node: parseFormula(expr) }));
      const vars = [...new Set(outputs.flatMap((o) => collectVarNames(o.node)))];
      const fused = toFusedStreamC(outputs, vars, { fnName, reduce });
      return ok({
        outputs: outputs.map((o) => o.name),
        vars,
        reduce: reduce ?? "none",
        nodes_before: fused.cse.nodesBefore,
        nodes_after: fused.cse.nodesAfter,
        ops_saved_by_cse: fused.cse.opsSavedByCse,
        cse_bindings: fused.cse.bindings.length,
        bytes_per_elem_unfused: fused.bytesPerElemUnfused,
        bytes_per_elem_fused: fused.bytesPerElemFused,
        traffic_reduction_ratio: +fused.trafficReductionRatio.toFixed(3),
        c_code: fused.code,
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1d: discover_policy — multi-budget eviction/routing policy discovery
// ---------------------------------------------------------------------------

server.tool(
  "discover_policy",
  "Discover a memory-eviction or precision-routing scoring formula jointly across multiple byte budgets (preventing single-budget cherry-picking) while pruning unused metadata feature columns.",
  {
    trace: z.array(
      z.object({
        features: z.record(z.string(), z.number()),
        importance: z.number(),
        bytes: z.number().optional(),
      }),
    ).min(8).describe("Trace items with feature values, importance weight, and optional byte size"),
    budgets: z.array(z.number()).optional().describe("Fractional byte budgets in (0, 1) (default: [0.125, 0.25, 0.5])"),
    generations: z.number().optional().describe("Evolution generations (default 60, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 100, range 20–300)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
  },
  async ({ trace, budgets, generations, populationSize, seed }) => {
    try {
      const res = discoverMemoryPolicy(trace, { budgets, generations, populationSize, seed });
      return ok({
        formula: res.formula,
        budgets: res.budgets,
        mean_retention: res.meanRetention,
        mean_oracle_ratio: res.meanOracleRatio,
        worst_budget_retention: res.worstBudgetRetention,
        worst_margin_over_random: res.worstMarginOverRandom,
        vars_available: res.varsAvailable,
        vars_used: res.varsUsed,
        vars_dropped: res.varsDropped,
        duration_ms: res.durationMs,
        misra_c: res.misraC,
        python: res.python,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1e: discover_bf16 — exhaustive BF16 kernel verification & codegen
// ---------------------------------------------------------------------------

server.tool(
  "discover_bf16",
  "Discover a compact kernel for a target formula with 100% exhaustive BF16 verification across every finite bit pattern in [lo, hi]. Returns exact max ULP, mean ULP, exact-match %, strict C99 kernel (exact RNE bit-casts, zero strict-aliasing UB), and WASM base64.",
  {
    formula: z.string().describe("Single-variable target expression in SPEAR syntax, e.g. 'x / (1 + exp(-x))'"),
    lo: z.number().optional().describe("Domain lower bound (default -6)"),
    hi: z.number().optional().describe("Domain upper bound (default 6)"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    algebraicOnly: z.boolean().optional().describe("Restrict search to algebraic + sqrt ops (default true)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
    fnName: z.string().optional().describe("Generated C99 function name (default spear_bf16_kernel)"),
  },
  async ({ formula, lo, hi, generations, populationSize, algebraicOnly, seed, fnName }) => {
    try {
      const res = discoverBf16(formula, { lo, hi, generations, populationSize, algebraicOnly, seed, fnName });
      return ok({
        formula: res.formula,
        var_name: res.varName,
        lo: res.lo,
        hi: res.hi,
        domain_size: res.domainSize,
        max_ulp: res.maxUlp,
        mean_ulp: +res.meanUlp.toFixed(4),
        exact_match_pct: +res.exactMatchPct.toFixed(2),
        max_abs_err: res.maxAbsErr,
        cost_units: res.costUnits,
        target_cost_units: res.targetCostUnits,
        duration_ms: res.durationMs,
        c_code: res.cCode,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1f: discover_index — learned index CDF with exact error window
// ---------------------------------------------------------------------------

server.tool(
  "discover_index",
  "Discover a compact algebraic CDF predicting sorted key positions with an exact worst-case integer error bound measured over all keys. Emits strict C99 lower_bound search over the exact error window.",
  {
    keys: z.array(z.number()).min(16).describe("Sorted non-decreasing numeric keys"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
    fnName: z.string().optional().describe("Generated C99 function prefix (default spear_index)"),
  },
  async ({ keys, generations, populationSize, seed, fnName }) => {
    try {
      const res = discoverLearnedIndex(keys, { generations, populationSize, seed, fnName });
      return ok({
        formula: res.formula,
        key_count: res.keyCount,
        k_min: res.kMin,
        k_max: res.kMax,
        max_error: res.maxError,
        window_size: res.windowSize,
        comparisons_standard: res.comparisonsStandard,
        comparisons_learned: res.comparisonsLearned,
        search_reduction_ratio: +res.searchReductionRatio.toFixed(2),
        duration_ms: res.durationMs,
        c_code: res.cCode,
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1g: discover_bound — interval-arithmetic certified B&B envelope
// ---------------------------------------------------------------------------

server.tool(
  "discover_bound",
  "Discover a fast Branch-and-Bound upper or lower envelope certified sound across all sub-boxes of the domain using outward-rounded interval arithmetic (Constrained NSGA-II).",
  {
    formula: z.string().describe("Target expression in SPEAR syntax"),
    direction: z.enum(["upper", "lower"]).optional().describe("Envelope side (default: 'upper')"),
    lo: z.number().optional().describe("Shared lower bound (default -3)"),
    hi: z.number().optional().describe("Shared upper bound (default 3)"),
    domains: z.record(z.string(), z.tuple([z.number(), z.number()])).optional().describe("Optional per-variable [lo, hi] domain overrides"),
    subdivisions: z.number().optional().describe("Sub-boxes per axis (default 64 in 1D, 8 in 2D)"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    algebraicOnly: z.boolean().optional().describe("Restrict search to algebraic + sqrt ops (default true)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
  },
  async ({ formula, direction, lo, hi, domains, subdivisions, generations, populationSize, algebraicOnly, seed }) => {
    try {
      const res = discoverCertifiedBound(formula, {
        direction,
        lo,
        hi,
        domains: domains as Record<string, [number, number]> | undefined,
        subdivisions,
        generations,
        populationSize,
        algebraicOnly,
        seed,
      });
      return ok({
        formula: res.formula,
        direction: res.direction,
        certified: res.certified,
        sub_box_count: res.subBoxCount,
        min_margin: res.minMargin,
        mean_slack: res.meanSlack,
        pruning_rate: +res.pruningRate.toFixed(4),
        cost_units: res.costUnits,
        target_cost_units: res.targetCostUnits,
        duration_ms: res.durationMs,
        misra_c: res.misraC,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1h: discover_grad — Sobolev H^1 forward+backward CSE fusion
// ---------------------------------------------------------------------------

server.tool(
  "discover_grad",
  "Co-discover a smooth kernel f(x) and its exact symbolic derivative f'(x) under Sobolev H^1 loss, then emit a single-pass CSE-fused C99 streaming kernel computing both outputs.",
  {
    formula: z.string().describe("Single-variable target expression in SPEAR syntax"),
    lo: z.number().optional().describe("Domain lower bound (default -5)"),
    hi: z.number().optional().describe("Domain upper bound (default 5)"),
    rows: z.number().optional().describe("Sample points (default 240)"),
    gradWeight: z.number().optional().describe("Weight on normalized derivative MSE (default 1.0)"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 15–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    algebraicOnly: z.boolean().optional().describe("Restrict search to smooth algebraic ops (default true)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
    fnName: z.string().optional().describe("Generated C99 function name (default spear_fwd_bwd)"),
  },
  async ({ formula, lo, hi, rows, gradWeight, generations, populationSize, algebraicOnly, seed, fnName }) => {
    try {
      const res = discoverForwardBackward(formula, { lo, hi, rows, gradWeight, generations, populationSize, algebraicOnly, seed, fnName });
      return ok({
        formula: res.formula,
        grad_formula: res.gradFormula,
        r2: res.r2,
        r2_grad: res.r2Grad,
        r2_holdout: res.r2Holdout,
        r2_grad_holdout: res.r2GradHoldout,
        mse: res.mse,
        mse_grad: res.mseGrad,
        cse_ops_saved: res.cseOpsSaved,
        traffic_reduction_ratio: +res.trafficReductionRatio.toFixed(3),
        duration_ms: res.durationMs,
        fused_c: res.fusedC,
        misra_c: res.misraC,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1i: discover_control — closed-loop adaptive control / scheduling law
// ---------------------------------------------------------------------------

server.tool(
  "discover_control",
  "Discover a closed-loop adaptive control or scheduling law evaluated across multiple regimes with an OOD stability check ('speculative_draft' or 'damped_pd').",
  {
    mode: z.enum(["speculative_draft", "damped_pd"]).describe("Closed-loop simulator mode"),
    generations: z.number().optional().describe("Evolution generations (default 60, range 10–200)"),
    populationSize: z.number().optional().describe("Population size (default 100, range 20–300)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
  },
  async ({ mode, generations, populationSize, seed }) => {
    try {
      const res = discoverControlLaw({ mode, generations, populationSize, seed });
      return ok({
        mode: res.mode,
        formula: res.formula,
        regimes: res.regimes,
        mean_score: res.meanScore,
        best_fixed_baseline: res.bestFixedBaseline,
        gain_vs_fixed_pct: +res.gainVsFixedPct.toFixed(2),
        ood_stable: res.oodStable,
        duration_ms: res.durationMs,
        misra_c: res.misraC,
        python: res.python,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1j: discover_ode — RK4 ODE rollout or conserved invariant discovery
// ---------------------------------------------------------------------------

server.tool(
  "discover_ode",
  "Discover an autonomous ODE du/dt = f(u) verified via multi-step RK4 rollout (with strict C99 RK4 integrator export) or a non-trivial conserved invariant H(vars) across >= 2 trajectories.",
  {
    mode: z.enum(["ode", "invariant"]).describe("Discovery mode: 'ode' or 'invariant'"),
    t: z.array(z.number()).optional().describe("Time array for mode='ode'"),
    u: z.array(z.number()).optional().describe("State trajectory array for mode='ode'"),
    trajectories: z.array(z.object({ vars: z.record(z.string(), z.array(z.number())) })).optional().describe("Trajectories for mode='invariant' (>= 2)"),
    generations: z.number().optional().describe("Evolution generations (default 70, range 15–200)"),
    populationSize: z.number().optional().describe("Population size (default 120, range 20–300)"),
    seed: z.number().optional().describe("Optional deterministic PRNG seed"),
    fnName: z.string().optional().describe("Generated C99 function name for mode='ode' (default spear_ode_rk4)"),
  },
  async ({ mode, t, u, trajectories, generations, populationSize, seed, fnName }) => {
    try {
      if (mode === "ode") {
        if (!t || !u) return err("mode='ode' requires 't' and 'u' arrays.");
        const res = discoverOde(t, u, { generations, populationSize, seed, fnName });
        return ok({
          mode,
          formula: res.formula,
          rollout_r2_train: res.rolloutR2Train,
          rollout_r2_holdout: res.rolloutR2Holdout,
          rollout_mse: res.rolloutMse,
          duration_ms: res.durationMs,
          c_code: res.cCode,
        });
      }
      if (!trajectories || trajectories.length < 2) return err("mode='invariant' requires at least 2 trajectories.");
      const res = discoverInvariant(trajectories, { generations, populationSize, seed });
      return ok({
        mode,
        formula: res.formula,
        conservation_ratio: res.conservationRatio,
        per_trajectory_std: res.perTrajectoryStd,
        across_trajectory_std: res.acrossTrajectoryStd,
        vars_used: res.varsUsed,
        duration_ms: res.durationMs,
        misra_c: res.misraC,
        wasm_base64: Buffer.from(res.wasmBytes).toString("base64"),
      });
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 1k: emit_fast — rail-elided C99 SIMD, WASM32 SIMD128, CUDA, Triton, WGSL
// ---------------------------------------------------------------------------

server.tool(
  "emit_fast",
  "Emit high-speed kernels with interval-proven rail elision (C99 AVX2/NEON SIMD, 0-import WASM32 SIMD128 f32x4, CUDA, Triton, WGSL) for a formula or hall-of-fame kernel ID. GPU runtime execution is honestly tagged 'unverified' unless tested on GPU hardware.",
  {
    formula: z.string().optional().describe("SPEAR expression, e.g. 'x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))'"),
    formulas: z.array(z.string()).optional().describe("Optional multiple expressions for cuda_fused multi-output CSE fusion"),
    id: z.string().optional().describe("Hall-of-fame kernel ID (used if formula is omitted)"),
    slot: z.enum(["precise", "fast"]).optional().default("precise").describe("Slot when loading from ledger ID"),
    target: z.enum(["c99_simd", "wasm_simd128", "cuda", "cuda_gb10", "cuda_bf16", "cuda_fused", "cuda_dequant4", "triton", "triton_gb10", "wgsl", "all"]).optional().default("all").describe("Target backend(s) to emit"),
    lo: z.number().optional().default(-5).describe("Default domain lower bound for rail-elision proofs"),
    hi: z.number().optional().default(5).describe("Default domain upper bound for rail-elision proofs"),
    domains: z.record(z.string(), z.tuple([z.number(), z.number()])).optional().describe("Per-variable [lo, hi] domain overrides"),
    fnName: z.string().optional().describe("Function name prefix (default: spear_fast)"),
    subdivisions: z.number().optional().default(64).describe("Interval sub-boxes per axis for rail-elision proof"),
  },
  async ({ formula, formulas, id, slot, target, lo, hi, domains, fnName, subdivisions }) => {
    try {
      let node;
      if (formula && formula.trim().length > 0) {
        node = parseFormula(formula);
      } else if (formulas && formulas.length > 0) {
        node = parseFormula(formulas[0]);
      } else if (id) {
        const led = loadLedger();
        const e = led[id];
        if (!e) return err(`Kernel '${id}' not found.`);
        const treeSrc = slot === "fast" ? (e.fastTree ?? e.tree) : e.tree;
        if (!treeSrc) return err(`No AST stored for '${id}'.`);
        node = parseNode(treeSrc);
      } else {
        return err("Provide either 'formula', 'formulas', or 'id'.");
      }

      const fusedNodes = formulas && formulas.length > 0
        ? formulas.map((f, idx) => ({ name: `out${idx}`, node: parseFormula(f) }))
        : [{ name: "out0", node }];
      const vars = [...new Set(fusedNodes.flatMap((f) => collectVarNames(f.node)))];
      const domMap: Record<string, [number, number]> = {};
      for (const v of vars) {
        const ov = (domains as Record<string, [number, number]> | undefined)?.[v];
        domMap[v] = ov ? [ov[0], ov[1]] : [num(lo, -5), num(hi, 5)];
      }
      const subs = clampInt(subdivisions ?? 64, 8, 512);
      const rails = analyzeSafeRails([node], domMap, subs);
      const name = fnName && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(fnName) ? fnName : "spear_fast";
      const emitAll = (target ?? "all") === "all";
      const out: Record<string, unknown> = {
        vars,
        domains: domMap,
        rails_elided: rails.elidedCount,
        total_guarded_ops: rails.totalGuardedOps,
        sub_boxes_checked: rails.subBoxesChecked,
      };
      if (emitAll || target === "c99_simd") {
        const c99 = toFastC99Stream(node, { fnName: name, domains: domMap, rails });
        out.c99_simd = c99.code;
        out.simd_explicit = c99.simdExplicit;
      }
      if (emitAll || target === "wasm_simd128") {
        const bytes = toWasmSimd128Bytes(node, { domains: domMap, rails });
        out.wasm_simd128_base64 = Buffer.from(bytes).toString("base64");
        out.wasm_simd128_bytes = bytes.length;
        out.wasm_imports = 0;
      }
      const hasGpu =
        emitAll ||
        target === "cuda" ||
        target === "cuda_gb10" ||
        target === "cuda_bf16" ||
        target === "cuda_fused" ||
        target === "cuda_dequant4" ||
        target === "triton" ||
        target === "triton_gb10" ||
        target === "wgsl";
      if (emitAll || target === "cuda") {
        out.cuda = toCudaKernel(node, { fnName: `${name}_cuda`, domains: domMap, rails }).code;
      }
      if (emitAll || target === "cuda_gb10") {
        out.cuda_gb10 = toCudaKernel(node, {
          fnName: `${name}_cuda_gb10`,
          domains: domMap,
          rails,
          vec4: true,
          blockSize: 256,
          targetArch: "sm_121",
        }).code;
      }
      if (emitAll || target === "cuda_bf16") {
        out.cuda_bf16 = toBf16x2CudaKernel(node, {
          fnName: `${name}_cuda_bf16`,
          domains: domMap,
          rails,
          blockSize: 256,
          targetArch: "sm_121",
        }).code;
      }
      if (emitAll || target === "cuda_fused") {
        const fusedRails = analyzeSafeRails(fusedNodes.map((f) => f.node), domMap, subs);
        const fused = toFusedCudaKernel(fusedNodes, {
          fnName: `${name}_cuda_fused`,
          domains: domMap,
          rails: fusedRails,
          blockSize: 256,
          targetArch: "sm_121",
          fastMath: true,
        });
        out.cuda_fused = fused.code;
        out.cuda_fused_ops_saved = fused.opsSaved;
        out.cuda_fused_bytes = `${fused.bytesUnfused}B->${fused.bytesFused}B`;
      }
      if (emitAll || target === "cuda_dequant4") {
        out.cuda_dequant4 = toPackedDequantCuda(node, {
          fnName: `${name}_cuda_dequant4`,
          varName: vars[0] ?? "u",
          blockSize: 256,
          fastMath: true,
        }).code;
      }
      if (emitAll || target === "triton") {
        out.triton = toTritonKernel(node, { fnName: `${name}_triton`, domains: domMap, rails }).code;
      }
      if (emitAll || target === "triton_gb10") {
        out.triton_gb10 = toTritonKernel(node, {
          fnName: `${name}_triton_gb10`,
          domains: domMap,
          rails,
          cse: true,
          autotune: true,
          dtype: "bf16",
        }).code;
      }
      if (emitAll || target === "wgsl") {
        out.wgsl = toWgslKernel(node, { fnName: `${name}_wgsl`, domains: domMap, rails }).code;
      }
      if (hasGpu) {
        out.gpu_runtime = "unverified";
      }
      return ok(out);
    } catch (e) {
      return err(String(e).slice(0, 300));
    }
  }
);

// ---------------------------------------------------------------------------
// Tool 2: list_kernels — browse the registry
// ---------------------------------------------------------------------------

server.tool(
  "list_kernels",
  "List all kernels in the SPEAR hall-of-fame registry with their records, costs, speedups, and exact-solve status.",
  {},
  async () => {
    const led = loadLedger();
    const rows = Object.entries(led).map(([id, e]: [string, any]) => ({
      id,
      title: e.title,
      metric: e.metric,
      level: e.level,
      cost: e.speed?.formulaCost,
      speedup_vs_exact: e.speed?.speedup ? +e.speed.speedup.toFixed(2) : undefined,
      vs_iterative: e.speed?.vsIterative ? `${e.speed.vsIterative.speedup.toFixed(0)} vs ${e.speed.vsIterative.label}` : undefined,
      has_fast_slot: !!e.fast,
    }));
    return ok(JSON.stringify(rows, null, 2));
  }
);

// ---------------------------------------------------------------------------
// Tool 3: get_kernel — full details for one kernel
// ---------------------------------------------------------------------------

server.tool(
  "get_kernel",
  "Get full details for a specific kernel: precise formula, fast variant, C/MISRA export, Python export, WASM base64, cost breakdown.",
  {
    id: z.string().describe("Kernel task ID, e.g. 'silu', 'gaussian_cdf', 'kerr_spin'"),
  },
  async ({ id }) => {
    const led = loadLedger();
    const e = led[id];
    if (!e) return err(`Kernel '${id}' not found.`);
    const tree = e.tree ? parseNode(e.tree) : null;
    return ok(JSON.stringify({
      id,
      title: e.title,
      formula_precise: e.formula,
      formula_fast: e.fast?.formula ?? null,
      metric: e.metric,
      level: e.level,
      cost_precise: e.speed?.formulaCost,
      cost_fast: e.fast?.speed?.formulaCost,
      speedup_vs_exact: e.speed?.speedup,
      vs_iterative: e.speed?.vsIterative,
      misra_c: tree ? toMisraC(tree, `spear_${id}`) : null,
      python: tree ? toPython(tree, `spear_${id}`) : null,
      wasm_available: !!tree,
      similar_kernels: similarKernelsById(led, id, 3).map((h) => ({
        id: h.id,
        score: h.score,
        dots: h.dots,
        signatures: h.count,
      })),
    }, null, 2));
  }
);

// ---------------------------------------------------------------------------
// Tool 4: evaluate_kernel — numeric evaluation
// ---------------------------------------------------------------------------

server.tool(
  "evaluate_kernel",
  "Evaluate a kernel's precise or fast formula at specific input values.",
  {
    id: z.string(),
    slot: z.enum(["precise", "fast"]).optional().default("precise"),
    inputs: z.record(z.string(), z.number()).describe("Named input values, e.g. { x: 2.5 }"),
  },
  async ({ id, slot, inputs }) => {
    const led = loadLedger();
    const e = led[id];
    if (!e) return err(`Kernel '${id}' not found.`);
    const treeSrc = slot === "fast" ? (e.fastTree ?? e.tree) : e.tree;
    if (!treeSrc) return err(`No AST stored for '${id}'.`);
    const node = parseNode(treeSrc);
    const val = evaluateScalar(node, inputs as Record<string, number>);
    return ok(JSON.stringify({ id, slot, inputs, result: val }));
  }
);

// ---------------------------------------------------------------------------
// Tool 5: run_benchmark - real farm run as an async job
//
// The farm takes minutes and writes the hall-of-fame ledger, so a blocking
// tool call is the wrong shape (clients time out). This is the stdio analog of
// the REST run/poll pattern (src/app/api/spear/run + runs/[id]): the call
// returns a job id immediately, the child process keeps running, and
// run_benchmark_status polls the ring-buffered log.
// ---------------------------------------------------------------------------

interface BenchmarkJob {
  id: string;
  status: "running" | "completed" | "failed" | "cancelled";
  command: string;
  startedAt: number;
  finishedAt?: number;
  exitCode?: number | null;
  log: string[];
  child?: ChildProcess;
}

const benchmarkJobs = new Map<string, BenchmarkJob>();
let benchmarkJobSeq = 0;
const JOB_LOG_LINES = 400;

function repoRootWithFarm(): string | null {
  let dir = process.cwd();
  for (let i = 0; i < 6; i++) {
    if (existsSync(join(dir, "scripts", "run-farm.ts"))) return dir;
    const up = join(dir, "..");
    if (up === dir) break;
    dir = up;
  }
  return null;
}

function activeBenchmark(): BenchmarkJob | undefined {
  return [...benchmarkJobs.values()].find((j) => j.status === "running");
}

function jobSummary(j: BenchmarkJob, lines: number) {
  return {
    job_id: j.id,
    status: j.status,
    command: j.command,
    started_at: new Date(j.startedAt).toISOString(),
    finished_at: j.finishedAt ? new Date(j.finishedAt).toISOString() : null,
    duration_s: +(((j.finishedAt ?? Date.now()) - j.startedAt) / 1000).toFixed(1),
    exit_code: j.exitCode ?? null,
    log_tail: j.log.slice(-lines),
  };
}

server.tool(
  "run_benchmark",
  "Launch a real SPEAR farm run (scripts/run-farm.ts) as an async job and return immediately with a job id. Poll with run_benchmark_status; the run merges its findings into the hall-of-fame ledger when it completes. Needs the superspear repo checkout (script + tsx runtime) in the working directory tree.",
  {
    budget: z.number().optional().default(500).describe("Iterations per task (500 recommended)"),
    taskIds: z.array(z.string()).optional().describe("Subset of task IDs (default: all)"),
    workers: z.number().optional().default(4).describe("Parallel worker processes"),
    seed: z.number().optional().describe("Farm seed (default: random)"),
  },
  async ({ budget: bud, taskIds, workers, seed }) => {
    const root = repoRootWithFarm();
    if (!root) return err("run_benchmark needs the superspear repo: scripts/run-farm.ts not found from the current directory.");
    const tsxCli = join(root, "node_modules", "tsx", "dist", "cli.mjs");
    if (!existsSync(tsxCli)) return err(`tsx is not installed in ${root} - run npm install first.`);
    const running = activeBenchmark();
    if (running) {
      return err(`a farm run is already in progress (${running.id}) - the ledger has a single-writer lock; poll or cancel it first.`);
    }
    const farmSeed = seed ?? Math.floor(Math.random() * 1e9);
    const budget = clampInt(bud, 1, 100000);
    const workerCount = clampInt(workers, 1, 16);
    const args = [tsxCli, "scripts/run-farm.ts", String(farmSeed), String(budget), String(workerCount)];
    if (taskIds?.length) args.push(taskIds.join(","));
    const command = `npx tsx scripts/run-farm.ts ${farmSeed} ${budget} ${workerCount}${taskIds?.length ? " " + taskIds.join(",") : ""}`;
    const job: BenchmarkJob = {
      id: `job_${Date.now().toString(36)}_${++benchmarkJobSeq}`,
      status: "running",
      command,
      startedAt: Date.now(),
      log: [],
    };
    const child = spawn(process.execPath, args, { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
    job.child = child;
    const append = (chunk: Buffer) => {
      for (const line of chunk.toString().split(/\r?\n/)) {
        if (!line.trim()) continue;
        job.log.push(line);
        if (job.log.length > JOB_LOG_LINES) job.log.splice(0, job.log.length - JOB_LOG_LINES);
      }
    };
    child.stdout?.on("data", append);
    child.stderr?.on("data", append);
    child.on("error", (e) => {
      job.status = "failed";
      job.finishedAt = Date.now();
      job.log.push(`spawn error: ${String(e)}`);
    });
    child.on("exit", (code) => {
      job.exitCode = code;
      job.finishedAt = Date.now();
      if (job.status !== "cancelled") job.status = code === 0 ? "completed" : "failed";
      job.child = undefined;
    });
    benchmarkJobs.set(job.id, job);
    const finished = [...benchmarkJobs.values()].filter((j) => j.status !== "running");
    if (finished.length > 20) benchmarkJobs.delete(finished[0].id);
    return ok({
      job_id: job.id,
      status: "running",
      command,
      poll_with: "run_benchmark_status",
      note: "the farm merges into the ledger only on completion (single-writer .farm-lock)",
    });
  }
);

server.tool(
  "run_benchmark_status",
  "Poll an async benchmark job started by run_benchmark: status, exit code, duration and the tail of its log.",
  {
    jobId: z.string().describe("Job id returned by run_benchmark"),
    lines: z.number().optional().default(40).describe("Log lines to return from the tail"),
  },
  async ({ jobId, lines }) => {
    const job = benchmarkJobs.get(jobId);
    if (!job) return err(`unknown job '${jobId}' - jobs live in this server process; start one with run_benchmark.`);
    return ok(jobSummary(job, clampInt(lines, 1, JOB_LOG_LINES)));
  }
);

server.tool(
  "run_benchmark_cancel",
  "Cancel a running benchmark job (kills the farm child process; partial results are not merged).",
  {
    jobId: z.string().describe("Job id returned by run_benchmark"),
  },
  async ({ jobId }) => {
    const job = benchmarkJobs.get(jobId);
    if (!job) return err(`unknown job '${jobId}'.`);
    if (job.status !== "running") return ok({ job_id: job.id, status: job.status, note: "nothing to cancel" });
    job.status = "cancelled";
    job.child?.kill();
    return ok({ job_id: job.id, status: "cancelled", note: "kill signal sent; the ledger is not merged" });
  }
);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function num(v: unknown, fallback: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}
function clampInt(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, Math.round(v)));
}
function fnId(suffix: string): string {
  return `spear_${suffix}`;
}
function collectVarNames(node: any): string[] {
  const names: string[] = [];
  const walk = (nd: any) => {
    if (!nd) return;
    if (nd.op === "var" && nd.name && !names.includes(nd.name)) names.push(nd.name);
    (nd.children ?? []).forEach(walk);
  };
  walk(node);
  return names;
}
function ok(data: unknown) {
  return { content: [{ type: "text" as const, text: typeof data === "string" ? data : JSON.stringify(data, null, 2) }] };
}
function err(msg: string) {
  return { content: [{ type: "text" as const, text: `Error: ${msg}` }], isError: true };
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error("[SPEAR MCP] server started on stdio");
}

main().catch((e) => {
  console.error("[SPEAR MCP] fatal:", e);
  process.exit(1);
});
