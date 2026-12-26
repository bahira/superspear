// SPEAR memory-bound optimization primitives.
//
// Pure TypeScript, zero external dependencies, deterministic under `setSeed`.
// Extends the scalar ALU engine with four memory-traffic-reducing axes:
//   1. Roofline cost model + LUT/column elimination (`estimateRooflineCost`, `discoverMemoryAware`)
//   2. Symbolic compression codecs (`discoverDequantizer`, `discoverPredictor`, C99 emit)
//   3. Multi-output DAG CSE & fused streaming C99 (`extractCseDag`, `toFusedStreamC`)
//   4. Multi-budget memory policy discovery (`discoverMemoryPolicy`)

import {
  ALGEBRAIC_OPS,
  ALL_OPS,
  collectVarNames,
  canonicalKey,
  estimateCost,
  evaluateNode,
  evolve,
  fitLinearScaling,
  makeNode,
  nodeToString,
  parseFormula,
  refineConstants,
  roundConst,
  setSeed,
  simplify,
  toMisraC,
  toPython,
  wrapAffine,
  type NodeOp,
  type SpearNode,
} from "./engine.js";
import { linfError, mse, r2Score } from "./math-utils.js";
import { toWasmBytes } from "./wasm.js";

// ---------------------------------------------------------------------------
// Shared numeric & C99 emission helpers
// ---------------------------------------------------------------------------

const DEFAULT_PHIS = [0.6180339887, 0.7548776662, 0.5698402909, 0.4543574345, 0.3786891456];
const BASE_ALU_COST: Record<NodeOp, number> = {
  var: 0,
  const: 0,
  add: 1,
  sub: 1,
  mul: 1,
  pdiv: 4,
  relu: 1,
  abs: 1,
  neg: 1,
  sq: 1,
  cube: 2,
  sqrt: 2,
  max: 1,
  min: 1,
  exp: 20,
  sin: 20,
  cos: 20,
  atan: 20,
  log: 20,
  asin: 20,
  tanh: 20,
  acos: 20,
  erf: 20,
};
const TRANSCENDENTAL_SET = new Set<NodeOp>([
  "exp",
  "sin",
  "cos",
  "atan",
  "log",
  "asin",
  "tanh",
  "acos",
  "erf",
]);

function cFloat(v: number): string {
  const r = Number.isFinite(v) ? roundConst(v) : 0;
  const s = Object.is(r, -0) ? "0" : r.toString();
  const lit = /^-?\d+$/.test(s) ? `${s}.0f` : `${s}f`;
  return lit.startsWith("-") ? `(${lit})` : lit;
}

function toF64(arr: Float64Array | number[]): Float64Array {
  return arr instanceof Float64Array ? arr : Float64Array.from(arr);
}

function meanAndVar(ys: Float64Array): { mean: number; variance: number } {
  const n = ys.length;
  if (n === 0) return { mean: 0, variance: 0 };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += ys[i];
  const mean = sum / n;
  let vsum = 0;
  for (let i = 0; i < n; i++) {
    const d = ys[i] - mean;
    vsum += d * d;
  }
  return { mean, variance: vsum / n };
}

function materializeAffine(cand: SpearNode, pred: Float64Array, ys: Float64Array, yMean: number): SpearNode {
  const { a, b } = fitLinearScaling(pred, ys);
  if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) {
    return makeNode("const", { value: Number.isFinite(b) ? b : yMean });
  }
  if (Math.abs(a - 1) > 1e-9 || Math.abs(b) > 1e-9) {
    return wrapAffine(cand, a, b);
  }
  return simplify(cand);
}

function uniqueVars(node: SpearNode): string[] {
  return [...new Set(collectVarNames(node))];
}

// ---------------------------------------------------------------------------
// 1. Roofline cost model & column / LUT elimination
// ---------------------------------------------------------------------------

export interface RooflineProfile {
  bandwidthGBs: number;
  peakGflops: number;
  bytesPerVar: number;
  bytesPerOut: number;
  transcendentalCost: number;
  varBytes?: Record<string, number>;
}

export interface RooflineCost {
  varsUsed: string[];
  varCount: number;
  bytesRead: number;
  bytesWritten: number;
  bytesTotal: number;
  aluOps: number;
  operationalIntensity: number;
  ridgePoint: number;
  bottleneck: "memory" | "compute";
  estNsPerElem: number;
  nsgaCost: number;
}

export const CPU_MEMORY_PROFILE: RooflineProfile = {
  bandwidthGBs: 50,
  peakGflops: 120,
  bytesPerVar: 4,
  bytesPerOut: 4,
  transcendentalCost: 20,
};

export const GPU_MEMORY_PROFILE: RooflineProfile = {
  bandwidthGBs: 1500,
  peakGflops: 30000,
  bytesPerVar: 4,
  bytesPerOut: 4,
  transcendentalCost: 1,
};

/**
 * NVIDIA DGX Spark (GB10, sm_121) unified LPDDR5X Roofline profile.
 * `bandwidthGBs: 273` matches measured BF16 streaming (~231-296 GB/s in
 * `xeno-serve-bench/results/gb10_dryrun_reps10.json`). `peakGflops` is a
 * nominal FP32 estimate (`unverified` on Spark hardware).
 */
export const GB10_SPARK_PROFILE: RooflineProfile = {
  bandwidthGBs: 273,
  peakGflops: 30000,
  bytesPerVar: 2,
  bytesPerOut: 2,
  transcendentalCost: 2,
};

/** Pure ALU/SFU cost estimate without mutating global OP_COST. */
export function estimateAluOps(node: SpearNode, transcendentalCost = 20): number {
  let total = 0;
  const walk = (nd: SpearNode): void => {
    if (nd.op === "var" || nd.op === "const") return;
    total += TRANSCENDENTAL_SET.has(nd.op) ? transcendentalCost : (BASE_ALU_COST[nd.op] ?? 1);
    for (const c of nd.children) walk(c);
  };
  walk(node);
  return total;
}

/** Roofline cost estimate pricing distinct input columns read + output bytes + ALU/SFU. */
export function estimateRooflineCost(
  node: SpearNode,
  profile: Partial<RooflineProfile> = {},
): RooflineCost {
  const p: RooflineProfile = { ...CPU_MEMORY_PROFILE, ...profile };
  const varsUsed = uniqueVars(node);
  let bytesRead = 0;
  for (const v of varsUsed) bytesRead += p.varBytes?.[v] ?? p.bytesPerVar;
  const bytesWritten = p.bytesPerOut;
  const bytesTotal = bytesRead + bytesWritten;
  const aluOps = estimateAluOps(node, p.transcendentalCost);
  const operationalIntensity = aluOps / Math.max(1, bytesTotal);
  const ridgePoint = p.peakGflops / Math.max(1e-9, p.bandwidthGBs);
  const bottleneck: "memory" | "compute" = operationalIntensity < ridgePoint ? "memory" : "compute";
  const estNsPerElem = Math.max(
    bytesTotal / Math.max(1e-9, p.bandwidthGBs),
    aluOps / Math.max(1e-9, p.peakGflops),
  );
  const nsgaCost = bytesRead * 8 + aluOps * (bottleneck === "memory" ? 0.25 : 1.0);
  return {
    varsUsed,
    varCount: varsUsed.length,
    bytesRead,
    bytesWritten,
    bytesTotal,
    aluOps,
    operationalIntensity,
    ridgePoint,
    bottleneck,
    estNsPerElem,
    nsgaCost,
  };
}

export type MemoryAwareInput =
  | {
      formula: string;
      domains?: Record<string, [number, number]>;
      lo?: number;
      hi?: number;
      rows?: number;
      lutBytes?: number;
    }
  | {
      xs: Record<string, Float64Array | number[]>;
      ys: Float64Array | number[];
      lutBytes?: number;
    };

export interface MemoryAwareOptions {
  profile?: Partial<RooflineProfile>;
  generations?: number;
  populationSize?: number;
  transcendentals?: boolean;
  maxDepth?: number;
  seed?: number;
  holdoutFraction?: number;
}

export interface MemoryAwareResult {
  formula: string;
  node: SpearNode;
  mse: number;
  r2: number;
  r2Holdout: number;
  linf: number;
  costUnits: number;
  roofline: RooflineCost;
  baselineRoofline: RooflineCost;
  varsAvailable: string[];
  varsUsed: string[];
  varsDropped: string[];
  bytesSavedPct: number;
  lutBytesEliminated: number;
  generationsUsed: number;
  durationMs: number;
  misraC: string;
  streamC: string;
  python: string;
  wasmBytes: Uint8Array;
}

function buildDataset(input: MemoryAwareInput): {
  vars: string[];
  varsTrain: Record<string, Float64Array>;
  ysTrain: Float64Array;
  varsHo: Record<string, Float64Array>;
  ysHo: Float64Array;
  baselineNode: SpearNode | null;
  lutBytes: number;
} {
  if ("formula" in input) {
    const target = parseFormula(input.formula);
    const vars = uniqueVars(target);
    if (vars.length === 0) throw new Error("discoverMemoryAware: formula must contain at least one variable");
    const loV = input.lo ?? -5;
    const hiV = input.hi ?? 5;
    const rows = Math.max(20, Math.min(4000, Math.round(input.rows ?? 400)));
    const gridAt = (v: string, vi: number, phase: number): Float64Array => {
      const d = input.domains?.[v];
      const lv = d ? d[0] : loV;
      const hv = d ? d[1] : hiV;
      const out = new Float64Array(rows);
      const phi = DEFAULT_PHIS[vi % DEFAULT_PHIS.length];
      for (let i = 0; i < rows; i++) out[i] = lv + (hv - lv) * ((i * phi + phase) % 1);
      return out;
    };
    const varsTrain: Record<string, Float64Array> = {};
    const varsHo: Record<string, Float64Array> = {};
    vars.forEach((v, vi) => {
      varsTrain[v] = gridAt(v, vi, 0);
      varsHo[v] = gridAt(v, vi, 0.5);
    });
    const ysTrain = evaluateNode(target, varsTrain, rows);
    const ysHo = evaluateNode(target, varsHo, rows);
    for (let i = 0; i < rows; i++) {
      if (!Number.isFinite(ysTrain[i]) || !Number.isFinite(ysHo[i])) {
        throw new Error(`discoverMemoryAware: non-finite target value at row ${i}`);
      }
    }
    return {
      vars,
      varsTrain,
      ysTrain,
      varsHo,
      ysHo,
      baselineNode: target,
      lutBytes: input.lutBytes ?? 0,
    };
  }

  const vars = Object.keys(input.xs);
  if (vars.length === 0) throw new Error("discoverMemoryAware: xs must contain at least one column");
  const ysAll = toF64(input.ys);
  const n = ysAll.length;
  if (n < 8) throw new Error("discoverMemoryAware: need at least 8 samples");
  const cols: Record<string, Float64Array> = {};
  for (const v of vars) {
    const col = toF64(input.xs[v]);
    if (col.length !== n) throw new Error(`discoverMemoryAware: column "${v}" length ${col.length} != ${n}`);
    cols[v] = col;
  }
  const trainIdx: number[] = [];
  const hoIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    if (i % 5 === 4) hoIdx.push(i);
    else trainIdx.push(i);
  }
  const slice = (arr: Float64Array, idx: number[]): Float64Array => {
    const out = new Float64Array(idx.length);
    for (let i = 0; i < idx.length; i++) out[i] = arr[idx[i]];
    return out;
  };
  const varsTrain: Record<string, Float64Array> = {};
  const varsHo: Record<string, Float64Array> = {};
  for (const v of vars) {
    varsTrain[v] = slice(cols[v], trainIdx);
    varsHo[v] = slice(cols[v], hoIdx);
  }
  return {
    vars,
    varsTrain,
    ysTrain: slice(ysAll, trainIdx),
    varsHo,
    ysHo: slice(ysAll, hoIdx),
    baselineNode: null,
    lutBytes: input.lutBytes ?? 0,
  };
}

function makeAllVarsBaseline(vars: string[], profile: RooflineProfile): RooflineCost {
  let bytesRead = 0;
  for (const v of vars) bytesRead += profile.varBytes?.[v] ?? profile.bytesPerVar;
  const bytesWritten = profile.bytesPerOut;
  const bytesTotal = bytesRead + bytesWritten;
  const ridgePoint = profile.peakGflops / Math.max(1e-9, profile.bandwidthGBs);
  return {
    varsUsed: [...vars],
    varCount: vars.length,
    bytesRead,
    bytesWritten,
    bytesTotal,
    aluOps: 0,
    operationalIntensity: 0,
    ridgePoint,
    bottleneck: "memory",
    estNsPerElem: bytesTotal / Math.max(1e-9, profile.bandwidthGBs),
    nsgaCost: bytesRead * 8,
  };
}

/**
 * Discover a closed-form kernel under a Roofline memory-bound objective that
 * penalizes distinct columns read and enables LUT elimination in registers.
 */
export function discoverMemoryAware(
  input: MemoryAwareInput,
  opts: MemoryAwareOptions = {},
): MemoryAwareResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const profile: RooflineProfile = { ...CPU_MEMORY_PROFILE, ...opts.profile };
  const ds = buildDataset(input);
  const { vars, varsTrain, ysTrain, varsHo, ysHo, baselineNode, lutBytes } = ds;
  const rows = ysTrain.length;
  const rowsHo = ysHo.length;
  const gens = Math.max(5, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const maxDepth = Math.max(2, Math.min(7, Math.round(opts.maxDepth ?? 5)));
  const allowTrans = opts.transcendentals !== false;

  const baselineRoofline = baselineNode
    ? estimateRooflineCost(baselineNode, profile)
    : makeAllVarsBaseline(vars, profile);
  const baselineBytesRead = Math.max(1, baselineRoofline.bytesRead);

  const { mean: yMean, variance: yVar } = meanAndVar(ysTrain);
  let best: SpearNode;
  let gensUsed = 0;

  if (yVar < 1e-24) {
    best = makeNode("const", { value: yMean });
  } else {
    const yVarSafe = yVar;
    const yStdSafe = Math.sqrt(yVarSafe);
    const scaled = new Float64Array(rows);
    const ops = allowTrans ? ALL_OPS : ALL_OPS.filter((o) => ALGEBRAIC_OPS.has(o));

    const normLoss = (cand: SpearNode): number => {
      try {
        const pred = evaluateNode(cand, varsTrain, rows);
        for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return Infinity;
        const m = mse(pred, ysTrain);
        const li = linfError(pred, ysTrain);
        if (!Number.isFinite(m) || !Number.isFinite(li)) return Infinity;
        return m / yVarSafe + 0.05 * (li / yStdSafe);
      } catch {
        return Infinity;
      }
    };

    const result = evolve(
      {
        variables: vars,
        constRange: [-5, 5],
        ops,
        maxDepth,
        populationSize: pop,
        generations: gens,
      },
      (node) => {
        const rc = estimateRooflineCost(node, profile);
        try {
          const pred = evaluateNode(node, varsTrain, rows);
          for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: rc.nsgaCost };
          const { a, b } = fitLinearScaling(pred, ysTrain);
          if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) {
            return { fitness: -1e9, size: rc.nsgaCost };
          }
          for (let i = 0; i < rows; i++) {
            const sv = a * pred[i] + b;
            if (!Number.isFinite(sv)) return { fitness: -1e9, size: rc.nsgaCost };
            scaled[i] = sv;
          }
          const nmse = mse(scaled, ysTrain) / yVarSafe;
          const nlinf = linfError(scaled, ysTrain) / yStdSafe;
          if (!Number.isFinite(nmse) || !Number.isFinite(nlinf)) return { fitness: -1e9, size: rc.nsgaCost };
          return { fitness: -(nmse + 0.05 * nlinf), size: rc.nsgaCost, extra: rc.bytesRead };
        } catch {
          return { fitness: -1e9, size: rc.nsgaCost };
        }
      },
    );

    const scoreCandidate = (cand: SpearNode): { node: SpearNode; obj: number; loss: number; rc: RooflineCost } => {
      const pred = evaluateNode(cand, varsTrain, rows);
      const wrapped = materializeAffine(cand, pred, ysTrain, yMean);
      const refined = refineConstants(wrapped, normLoss, 60);
      const rc = estimateRooflineCost(refined.node, profile);
      const obj = refined.score + 1e-3 * (rc.bytesRead / baselineBytesRead);
      return { node: refined.node, obj, loss: refined.score, rc };
    };

    const cands = [result.best, ...result.front.slice(0, 12)];
    let picked = scoreCandidate(result.best);
    for (const cand of cands) {
      try {
        const s = scoreCandidate(cand);
        if (
          s.obj < picked.obj - 1e-12 ||
          (Math.abs(s.obj - picked.obj) <= 1e-12 && s.rc.nsgaCost < picked.rc.nsgaCost)
        ) {
          picked = s;
        }
      } catch {
        continue;
      }
    }
    best = picked.node;
    gensUsed = result.history.length;
  }

  const predFinal = evaluateNode(best, varsTrain, rows);
  const predHo = evaluateNode(best, varsHo, rowsHo);
  const finalMse = mse(predFinal, ysTrain);
  const finalR2 = r2Score(predFinal, ysTrain);
  const finalR2Ho = r2Score(predHo, ysHo);
  const finalLinf = linfError(predFinal, ysTrain);
  const roofline = estimateRooflineCost(best, profile);
  const varsUsed = roofline.varsUsed;
  const varsDropped = vars.filter((v) => !varsUsed.includes(v));
  const bytesSavedPct =
    baselineRoofline.bytesTotal > 0
      ? ((baselineRoofline.bytesTotal - roofline.bytesTotal) / baselineRoofline.bytesTotal) * 100
      : 0;
  const stream = toFusedStreamC([{ name: "out", node: best }], vars, { fnName: "spear_stream" });

  return {
    formula: nodeToString(best),
    node: best,
    mse: finalMse,
    r2: finalR2,
    r2Holdout: finalR2Ho,
    linf: finalLinf,
    costUnits: estimateCost(best),
    roofline,
    baselineRoofline,
    varsAvailable: vars,
    varsUsed,
    varsDropped,
    bytesSavedPct,
    lutBytesEliminated: lutBytes,
    generationsUsed: gensUsed,
    durationMs: Date.now() - t0,
    misraC: toMisraC(best, "spear_discovered", `const float ${varsUsed.length ? varsUsed.join(", const float ") : "x"}`),
    streamC: stream.code,
    python: toPython(best, "spear_discovered"),
    wasmBytes: toWasmBytes(best),
  };
}

// ---------------------------------------------------------------------------
// 2. Multi-output DAG CSE & fused streaming C99
// ---------------------------------------------------------------------------

export interface CseBinding {
  id: string;
  key: string;
  op: NodeOp;
  value: number;
  name: string;
  /** Child references: either a binding id ("t0") or an inline serialized expr. */
  expr: string;
}

export interface CseOutput {
  name: string;
  expr: string;
}

export interface CseDag {
  bindings: CseBinding[];
  outputs: CseOutput[];
  nodesBefore: number;
  nodesAfter: number;
  opsSavedByCse: number;
}

function countExpandedOps(node: SpearNode): number {
  if (node.op === "var" || node.op === "const") return 0;
  if (node.op === "sq") return 1 + 2 * countExpandedOps(node.children[0]);
  if (node.op === "cube") return 2 + 3 * countExpandedOps(node.children[0]);
  if (node.op === "pdiv") {
    return 1 + countExpandedOps(node.children[0]) + 2 * countExpandedOps(node.children[1]);
  }
  let s = 1;
  for (const c of node.children) s += countExpandedOps(c);
  return s;
}

function opIntrinsicCount(op: NodeOp): number {
  if (op === "var" || op === "const") return 0;
  if (op === "cube") return 2;
  return 1;
}

export interface RailElisionCert {
  safePdivKeys: Set<string>;
  safeSqrtKeys: Set<string>;
  safeLogKeys: Set<string>;
  safeExpKeys: Set<string>;
  safeArcKeys: Set<string>;
  elidedCount: number;
  totalGuardedOps: number;
  subBoxesChecked: number;
}

function emitCExpr(
  op: NodeOp,
  value: number,
  name: string,
  args: string[],
  key?: string,
  rails?: RailElisionCert,
): string {
  switch (op) {
    case "var":
      return `in_${name}[i]`;
    case "const":
      return cFloat(value);
    case "add":
      return `(${args[0]} + ${args[1]})`;
    case "sub":
      return `(${args[0]} - ${args[1]})`;
    case "mul":
      return `(${args[0]} * ${args[1]})`;
    case "pdiv":
      if (key && rails && rails.safePdivKeys.has(key)) return `(${args[0]} / ${args[1]})`;
      return `fminf(fmaxf((${args[0]} / copysignf(fmaxf(fabsf(${args[1]}), 1.0e-4f), ${args[1]})), -1.0e4f), 1.0e4f)`;
    case "relu":
      return `fmaxf(0.0f, ${args[0]})`;
    case "abs":
      return `fabsf(${args[0]})`;
    case "neg":
      return `(-${args[0]})`;
    case "sq":
      return `(${args[0]} * ${args[0]})`;
    case "cube":
      return `((${args[0]} * ${args[0]}) * ${args[0]})`;
    case "sqrt":
      if (key && rails && rails.safeSqrtKeys.has(key)) return `sqrtf(${args[0]})`;
      return `sqrtf(fabsf(${args[0]}))`;
    case "max":
      return `fmaxf(${args[0]}, ${args[1]})`;
    case "min":
      return `fminf(${args[0]}, ${args[1]})`;
    case "exp":
      if (key && rails && rails.safeExpKeys.has(key)) return `expf(${args[0]})`;
      return `expf(fmaxf(-50.0f, fminf(50.0f, ${args[0]})))`;
    case "sin":
      return `sinf(${args[0]})`;
    case "cos":
      return `cosf(${args[0]})`;
    case "atan":
      return `atanf(${args[0]})`;
    case "asin":
      if (key && rails && rails.safeArcKeys.has(key)) return `asinf(${args[0]})`;
      return `asinf(fmaxf(-1.0f, fminf(1.0f, ${args[0]})))`;
    case "acos":
      if (key && rails && rails.safeArcKeys.has(key)) return `acosf(${args[0]})`;
      return `acosf(fmaxf(-1.0f, fminf(1.0f, ${args[0]})))`;
    case "tanh":
      return `tanhf(${args[0]})`;
    case "erf":
      return `erff(${args[0]})`;
    case "log":
      if (key && rails && rails.safeLogKeys.has(key)) return `logf(${args[0]})`;
      return `logf(fmaxf(1.0e-30f, ${args[0]}))`;
    default:
      throw new Error(`emitCExpr: unsupported op "${String(op)}"`);
  }
}

/**
 * Extract a topological SSA DAG of common subexpressions across one or more
 * outputs, including implicit duplicate evaluations inside `sq`, `cube`, and
 * `pdiv` denominators. Accepts an optional `RailElisionCert` to drop provably
 * redundant safety rails (`pdiv`, `sqrt`, `log`, `exp`, `asin`, `acos`).
 */
export function extractCseDag(
  outputs: { name: string; node: SpearNode }[],
  varRef: (varName: string) => string = (v) => `in_${v}[i]`,
  rails?: RailElisionCert,
): CseDag {
  const simpOutputs = outputs.map((o) => ({ name: o.name, node: simplify(o.node) }));
  let nodesBefore = 0;
  for (const out of simpOutputs) nodesBefore += countExpandedOps(out.node);

  // Count how many times each non-leaf canonical key is evaluated across the
  // expanded expression forest.
  const counts = new Map<string, number>();
  const keyToNode = new Map<string, SpearNode>();
  const countWalk = (nd: SpearNode, mult: number): void => {
    if (nd.op === "var" || nd.op === "const") return;
    const k = canonicalKey(nd);
    counts.set(k, (counts.get(k) ?? 0) + mult);
    if (!keyToNode.has(k)) keyToNode.set(k, nd);
    if (nd.op === "sq") {
      countWalk(nd.children[0], mult * 2);
    } else if (nd.op === "cube") {
      countWalk(nd.children[0], mult * 3);
    } else if (nd.op === "pdiv") {
      countWalk(nd.children[0], mult);
      countWalk(nd.children[1], rails?.safePdivKeys.has(k) ? mult : mult * 2);
    } else {
      for (const c of nd.children) countWalk(c, mult);
    }
  };
  for (const out of simpOutputs) countWalk(out.node, 1);

  const hoisted = new Map<string, string>();
  const bindings: CseBinding[] = [];
  let opsAfter = 0;

  // Emit in post-order so every binding is defined before its uses.
  const resolve = (nd: SpearNode): string => {
    if (nd.op === "var") return varRef(nd.name);
    if (nd.op === "const") return cFloat(nd.value);
    const k = canonicalKey(nd);
    const existing = hoisted.get(k);
    if (existing) return existing;

    const childExprs = nd.children.map((c) => resolve(c));
    const expr = emitCExpr(nd.op, nd.value, nd.name, childExprs, k, rails);
    const uses = counts.get(k) ?? 1;
    if (uses >= 2) {
      const id = `t${bindings.length}`;
      hoisted.set(k, id);
      bindings.push({ id, key: k, op: nd.op, value: nd.value, name: nd.name, expr });
      opsAfter += opIntrinsicCount(nd.op);
      return id;
    }
    opsAfter += opIntrinsicCount(nd.op);
    return expr;
  };

  const dagOutputs: CseOutput[] = simpOutputs.map((o) => ({
    name: o.name,
    expr: resolve(o.node),
  }));

  return {
    bindings,
    outputs: dagOutputs,
    nodesBefore,
    nodesAfter: opsAfter,
    opsSavedByCse: Math.max(0, nodesBefore - opsAfter),
  };
}

export interface FusedStreamResult {
  code: string;
  cse: CseDag;
  bytesPerElemUnfused: number;
  bytesPerElemFused: number;
  trafficReductionRatio: number;
}

/**
 * Emit a strict C99 single-pass streaming function fusing multiple outputs with
 * topological CSE temporaries, optional interval-proven rail elision, and `restrict` pointers.
 */
export function toFusedStreamC(
  outputs: { name: string; node: SpearNode }[],
  vars: string[],
  opts: { fnName?: string; reduce?: "none" | "sum" | "max"; rails?: RailElisionCert } = {},
): FusedStreamResult {
  if (outputs.length === 0) throw new Error("toFusedStreamC: need at least one output");
  const fnName = opts.fnName ?? "spear_fused_stream";
  const reduce = opts.reduce ?? "none";
  const cse = extractCseDag(outputs, (v) => `in_${v}[i]`, opts.rails);

  const usedVars = new Set<string>();
  for (const out of outputs) for (const v of collectVarNames(out.node)) usedVars.add(v);
  const allVars = vars.length > 0 ? [...new Set(vars)] : [...usedVars];

  let unfusedBytes = 0;
  for (const out of outputs) {
    const outVars = uniqueVars(out.node);
    unfusedBytes += outVars.length * 4 + (reduce === "none" ? 4 : 0);
  }
  const fusedReadBytes = [...usedVars].length * 4;
  const fusedWriteBytes = reduce === "none" ? outputs.length * 4 : 0;
  const bytesPerElemFused = Math.max(1, fusedReadBytes + fusedWriteBytes);
  const bytesPerElemUnfused = Math.max(bytesPerElemFused, unfusedBytes);

  const params: string[] = [];
  for (const v of allVars) params.push(`const float * restrict in_${v}`);
  if (reduce === "none") {
    for (const o of outputs) params.push(`float * restrict out_${o.name}`);
  } else {
    for (const o of outputs) params.push(`float * restrict acc_${o.name}`);
  }
  params.push("size_t n");

  const lines: string[] = [
    "/* Generated by SPEAR - strict C99 fused streaming pass, CSE DAG, zero heap */",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    `void ${fnName}(${params.join(", ")})`,
    "{",
  ];

  for (const v of allVars) {
    if (!usedVars.has(v)) lines.push(`    (void)in_${v};`);
  }

  if (reduce === "sum") {
    for (const o of outputs) lines.push(`    float s_${o.name} = 0.0f;`);
  } else if (reduce === "max") {
    for (const o of outputs) lines.push(`    float s_${o.name} = -3.402823466e+38f;`);
  }

  lines.push("    for (size_t i = 0; i < n; ++i) {");
  for (const b of cse.bindings) {
    lines.push(`        const float ${b.id} = ${b.expr};`);
  }
  for (const o of cse.outputs) {
    if (reduce === "none") {
      lines.push(`        out_${o.name}[i] = ${o.expr};`);
    } else if (reduce === "sum") {
      lines.push(`        s_${o.name} += ${o.expr};`);
    } else {
      lines.push(`        { const float v_${o.name} = ${o.expr}; if (v_${o.name} > s_${o.name}) s_${o.name} = v_${o.name}; }`);
    }
  }
  lines.push("    }");

  if (reduce !== "none") {
    for (const o of outputs) lines.push(`    *acc_${o.name} = s_${o.name};`);
  }
  lines.push("}");

  return {
    code: lines.join("\n"),
    cse,
    bytesPerElemUnfused,
    bytesPerElemFused,
    trafficReductionRatio: bytesPerElemUnfused / bytesPerElemFused,
  };
}

// ---------------------------------------------------------------------------
// 3. Symbolic compression codecs (dequantizer + DPCM residual predictor)
// ---------------------------------------------------------------------------

/** Empirical Shannon entropy in bits/symbol. */
export function shannonEntropyBits(symbols: Int32Array): number {
  const n = symbols.length;
  if (n === 0) return 0;
  const counts = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const s = symbols[i];
    counts.set(s, (counts.get(s) ?? 0) + 1);
  }
  let h = 0;
  const invN = 1 / n;
  for (const c of counts.values()) {
    const p = c * invN;
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

/** Deterministic 1D Lloyd-Max quantizer initialized from empirical quantiles. */
export function lloydMax1D(samples: Float64Array, levels: number, iters = 12): Float64Array {
  const m = Math.max(2, Math.round(levels));
  const sorted = Float64Array.from(samples).sort();
  const n = sorted.length;
  if (n === 0) return new Float64Array(m);
  const centroids = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    const q = (k + 0.5) / m;
    const idx = Math.min(n - 1, Math.max(0, Math.floor(q * n)));
    centroids[k] = sorted[idx];
  }
  const sums = new Float64Array(m);
  const counts = new Float64Array(m);
  for (let it = 0; it < iters; it++) {
    sums.fill(0);
    counts.fill(0);
    let cIdx = 0;
    for (let i = 0; i < n; i++) {
      const v = sorted[i];
      while (cIdx + 1 < m && Math.abs(v - centroids[cIdx + 1]) <= Math.abs(v - centroids[cIdx])) {
        cIdx++;
      }
      sums[cIdx] += v;
      counts[cIdx] += 1;
    }
    let moved = 0;
    for (let k = 0; k < m; k++) {
      if (counts[k] > 0) {
        const next = sums[k] / counts[k];
        moved = Math.max(moved, Math.abs(next - centroids[k]));
        centroids[k] = next;
      }
    }
    if (moved < 1e-10) break;
  }
  return centroids;
}

export interface DequantizerOptions {
  bits?: 4 | 8;
  generations?: number;
  populationSize?: number;
  seed?: number;
}

export interface DequantizerResult {
  bits: 4 | 8;
  levels: number;
  scale: number;
  formula: string;
  node: SpearNode;
  rmseUniform: number;
  rmseLloydOracle: number;
  rmseSpear: number;
  sqnrDbUniform: number;
  sqnrDbSpear: number;
  compressionRatio: number;
  bytesPerElem: number;
  cCode: string;
  durationMs: number;
}

function sqnrDb(signalVar: number, mseErr: number): number {
  if (mseErr <= 1e-30) return 120;
  if (signalVar <= 1e-30) return 0;
  return 10 * Math.log10(signalVar / mseErr);
}

function nearestLevelRmse(samples: Float64Array, levels: Float64Array): { rmse: number; mseErr: number } {
  const m = levels.length;
  const sortedLevels = Float64Array.from(levels).sort();
  let s = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    // Binary search for nearest level.
    let lo = 0;
    let hi = m - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (sortedLevels[mid] <= v) lo = mid;
      else hi = mid;
    }
    const d0 = Math.abs(v - sortedLevels[lo]);
    const d1 = Math.abs(v - sortedLevels[hi]);
    const d = d0 <= d1 ? d0 : d1;
    s += d * d;
  }
  const mseErr = s / Math.max(1, samples.length);
  return { rmse: Math.sqrt(mseErr), mseErr };
}

function weightedFitLinearScaling(
  pred: Float64Array,
  target: Float64Array,
  weights: Float64Array,
): { a: number; b: number } {
  let sw = 0;
  let sp = 0;
  let st = 0;
  let spp = 0;
  let spt = 0;
  for (let i = 0; i < pred.length; i++) {
    const w = weights[i];
    sw += w;
    sp += w * pred[i];
    st += w * target[i];
    spp += w * pred[i] * pred[i];
    spt += w * pred[i] * target[i];
  }
  const denom = sw * spp - sp * sp;
  if (Math.abs(denom) < 1e-12 || sw < 1e-12) return { a: 0, b: st / Math.max(1e-12, sw) };
  const a = (sw * spt - sp * st) / denom;
  const b = (st - a * sp) / sw;
  return { a, b };
}

/**
 * Emit strict C99 packed 4-bit/8-bit streaming dequantizer reading `bits/8`
 * bytes per element and reconstructing `out[i] = scale * f(u)` in registers.
 */
export function toPackedDequantC(
  node: SpearNode,
  bits: 4 | 8,
  fnName = "spear_dequant",
): string {
  const maxQ = (1 << bits) - 1;
  const step = 2 / maxQ;
  const cse = extractCseDag([{ name: "y", node }], () => "u");
  const lines: string[] = [
    `/* Generated by SPEAR - strict C99 packed ${bits}-bit algebraic dequantizer, zero heap */`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    `void ${fnName}(const uint8_t * restrict packed, float * restrict out, size_t n, float scale)`,
    "{",
  ];
  if (bits === 4) {
    const emitLane = (qExpr: string, outIdx: string): void => {
      lines.push("        {");
      lines.push(`            const float u = (float)(${qExpr}) * ${cFloat(step)} - 1.0f;`);
      for (const b of cse.bindings) {
        lines.push(`            const float ${b.id} = ${b.expr};`);
      }
      lines.push(`            out[${outIdx}] = scale * (${cse.outputs[0].expr});`);
      lines.push("        }");
    };
    lines.push("    const size_t pairs = n >> 1;");
    lines.push("    for (size_t j = 0; j < pairs; ++j) {");
    lines.push("        const uint8_t byte = packed[j];");
    emitLane("byte & 0x0Fu", "j * 2u");
    emitLane("byte >> 4", "j * 2u + 1u");
    lines.push("    }");
    lines.push("    if (n & 1u) {");
    emitLane("packed[pairs] & 0x0Fu", "n - 1u");
    lines.push("    }");
  } else {
    lines.push("    for (size_t i = 0; i < n; ++i) {");
    lines.push("        const uint32_t q = (uint32_t)packed[i];");
    lines.push(`        const float u = (float)q * ${cFloat(step)} - 1.0f;`);
    for (const b of cse.bindings) {
      lines.push(`        const float ${b.id} = ${b.expr};`);
    }
    lines.push(`        out[i] = scale * (${cse.outputs[0].expr});`);
    lines.push("    }");
  }
  lines.push("}");
  return lines.join("\n");
}

/**
 * Discover a pure-algebraic non-uniform dequantization curve `f(u)` approximating
 * the Lloyd-Max centroids of `samples`, beating uniform INT4/INT8 quantization.
 */
export function discoverDequantizer(
  samplesIn: Float64Array | number[],
  opts: DequantizerOptions = {},
): DequantizerResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const bits: 4 | 8 = opts.bits === 8 ? 8 : 4;
  const levels = 1 << bits;
  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const samples = toF64(samplesIn);
  const n = samples.length;
  if (n < levels) throw new Error(`discoverDequantizer: need at least ${levels} samples`);

  let scale = 0;
  let sigSq = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(samples[i]);
    if (a > scale) scale = a;
    sigSq += samples[i] * samples[i];
  }
  sigSq /= n;

  if (scale < 1e-12) {
    const zero = makeNode("const", { value: 0 });
    return {
      bits,
      levels,
      scale: 0,
      formula: nodeToString(zero),
      node: zero,
      rmseUniform: 0,
      rmseLloydOracle: 0,
      rmseSpear: 0,
      sqnrDbUniform: 120,
      sqnrDbSpear: 120,
      compressionRatio: 32 / bits,
      bytesPerElem: bits / 8,
      cCode: toPackedDequantC(zero, bits),
      durationMs: Date.now() - t0,
    };
  }

  const norm = new Float64Array(n);
  for (let i = 0; i < n; i++) norm[i] = samples[i] / scale;

  const centroids = lloydMax1D(norm, levels, 16);
  const uGrid = new Float64Array(levels);
  for (let k = 0; k < levels; k++) uGrid[k] = (2 * k) / (levels - 1) - 1;

  // Bin occupancy weights so dense regions get sharper reconstruction.
  const weights = new Float64Array(levels);
  for (let i = 0; i < n; i++) {
    const v = norm[i];
    let bestK = 0;
    let bestD = Math.abs(v - centroids[0]);
    for (let k = 1; k < levels; k++) {
      const d = Math.abs(v - centroids[k]);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    weights[bestK] += 1;
  }
  for (let k = 0; k < levels; k++) weights[k] = Math.max(1e-3, weights[k] / n);

  const ops: NodeOp[] = [...ALGEBRAIC_OPS, "sqrt"];
  const { variance: cVar } = meanAndVar(centroids);
  const cVarSafe = Math.max(1e-12, cVar);

  const wMse = (pred: Float64Array): number => {
    let num = 0;
    let den = 0;
    for (let k = 0; k < levels; k++) {
      const d = pred[k] - centroids[k];
      num += weights[k] * d * d;
      den += weights[k];
    }
    return num / Math.max(1e-12, den);
  };

  const candLoss = (cand: SpearNode): number => {
    try {
      const pred = evaluateNode(cand, { u: uGrid }, levels);
      for (let k = 0; k < levels; k++) if (!Number.isFinite(pred[k])) return Infinity;
      const err = wMse(pred);
      return Number.isFinite(err) ? err / cVarSafe : Infinity;
    } catch {
      return Infinity;
    }
  };

  const scaled = new Float64Array(levels);
  const result = evolve(
    {
      variables: ["u"],
      constRange: [-3, 3],
      ops,
      maxDepth: 5,
      populationSize: pop,
      generations: gens,
    },
    (node) => {
      try {
        const pred = evaluateNode(node, { u: uGrid }, levels);
        for (let k = 0; k < levels; k++) if (!Number.isFinite(pred[k])) return { fitness: -1e9, size: node.size };
        const { a, b } = weightedFitLinearScaling(pred, centroids, weights);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e5 || Math.abs(b) > 1e5) {
          return { fitness: -1e9, size: node.size };
        }
        for (let k = 0; k < levels; k++) scaled[k] = a * pred[k] + b;
        const loss = wMse(scaled) / cVarSafe;
        if (!Number.isFinite(loss)) return { fitness: -1e9, size: node.size };
        return { fitness: -loss, size: node.size, extra: loss };
      } catch {
        return { fitness: -1e9, size: node.size };
      }
    },
  );

  // Seed classic odd companders plus the identity (uniform baseline) so
  // discoverDequantizer can never score worse than uniform quantization.
  const uVar = makeNode("var", { name: "u" });
  const manualSeeds: SpearNode[] = [
    uVar,
    makeNode("cube", { children: [uVar] }),
    makeNode("mul", { children: [uVar, makeNode("abs", { children: [uVar] })] }),
    makeNode("mul", { children: [uVar, makeNode("sq", { children: [uVar] })] }),
  ];

  const cands = [result.best, ...result.front.slice(0, 12), ...manualSeeds];
  let bestNode = uVar;
  const evalSampleErr = (nd: SpearNode): { rmse: number; mseErr: number } => {
    const p = evaluateNode(nd, { u: uGrid }, levels);
    const decoded = new Float64Array(levels);
    for (let k = 0; k < levels; k++) {
      if (!Number.isFinite(p[k])) return { rmse: Infinity, mseErr: Infinity };
      decoded[k] = scale * p[k];
    }
    return nearestLevelRmse(samples, decoded);
  };
  let bestSampleMse = evalSampleErr(uVar).mseErr;

  for (const cand of cands) {
    try {
      const pred = evaluateNode(cand, { u: uGrid }, levels);
      const { a, b } = weightedFitLinearScaling(pred, centroids, weights);
      if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) continue;
      const wrapped = wrapAffine(cand, a, b);
      const wrappedErr = evalSampleErr(wrapped);
      if (wrappedErr.mseErr < bestSampleMse) {
        bestSampleMse = wrappedErr.mseErr;
        bestNode = wrapped;
      }
      const refined = refineConstants(wrapped, candLoss, 50);
      const refErr = evalSampleErr(refined.node);
      if (refErr.mseErr < bestSampleMse) {
        bestSampleMse = refErr.mseErr;
        bestNode = refined.node;
      }
    } catch {
      continue;
    }
  }

  const uniformLevels = new Float64Array(levels);
  const lloydLevels = new Float64Array(levels);
  for (let k = 0; k < levels; k++) {
    uniformLevels[k] = scale * uGrid[k];
    lloydLevels[k] = scale * centroids[k];
  }
  const uErr = nearestLevelRmse(samples, uniformLevels);
  const lErr = nearestLevelRmse(samples, lloydLevels);
  const sErr = evalSampleErr(bestNode);

  return {
    bits,
    levels,
    scale,
    formula: nodeToString(bestNode),
    node: bestNode,
    rmseUniform: uErr.rmse,
    rmseLloydOracle: lErr.rmse,
    rmseSpear: sErr.rmse,
    sqnrDbUniform: sqnrDb(sigSq, uErr.mseErr),
    sqnrDbSpear: sqnrDb(sigSq, sErr.mseErr),
    compressionRatio: 32 / bits,
    bytesPerElem: bits / 8,
    cCode: toPackedDequantC(bestNode, bits),
    durationMs: Date.now() - t0,
  };
}

export interface PredictorOptions {
  lags?: number;
  step?: number;
  bits?: number;
  generations?: number;
  populationSize?: number;
  seed?: number;
  fnPrefix?: string;
}

export interface PredictorResult {
  lags: number;
  delta: number;
  formula: string;
  node: SpearNode;
  rawF32Bits: number;
  rawQuantBits: number;
  delta1stBits: number;
  spearBits: number;
  compressionVsF32: number;
  mseResidual: number;
  cCode: string;
  durationMs: number;
}

function quantizeInto(values: Float64Array, delta: number, out: Int32Array): void {
  const inv = 1 / delta;
  for (let i = 0; i < values.length; i++) out[i] = Math.round(values[i] * inv);
}

/**
 * Emit strict C99 closed-loop DPCM residual encoder + decoder using a fixed
 * stack ring buffer (zero heap). Guarantees `|in[i] - out[i]| <= delta/2 + eps`.
 */
export function toResidualCodecC(
  node: SpearNode,
  lags: number,
  delta: number,
  fnPrefix = "spear_pred",
): string {
  const k = Math.max(1, Math.round(lags));
  const used = new Set(collectVarNames(node));
  const cse = extractCseDag([{ name: "p", node }], (v) => {
    const m = /^x(\d+)$/.exec(v);
    if (!m) throw new Error(`toResidualCodecC: unexpected variable "${v}" (expected x1..x${k})`);
    const idx = Number(m[1]) - 1;
    if (idx < 0 || idx >= k) throw new Error(`toResidualCodecC: lag ${v} out of range 1..${k}`);
    return `hist[${idx}]`;
  });

  const emitHistShift = (valExpr: string): string[] => {
    const s: string[] = [];
    for (let j = k - 1; j >= 1; j--) s.push(`        hist[${j}] = hist[${j - 1}];`);
    s.push(`        hist[0] = ${valExpr};`);
    return s;
  };

  const unusedComment =
    used.size === 0 ? "    /* constant predictor */" : `    /* lags used: ${[...used].sort().join(", ")} */`;

  const lines: string[] = [
    "/* Generated by SPEAR - strict C99 closed-loop DPCM residual codec, zero heap */",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    `/* Default step hint: ${cFloat(delta)} */`,
    `void ${fnPrefix}_encode(const float * restrict in, int32_t * restrict q_res, float * restrict seed_out, size_t n, float delta)`,
    "{",
    unusedComment,
    `    const size_t k = ${k}u;`,
    "    if (n <= k) {",
    "        for (size_t i = 0; i < n; ++i) { seed_out[i] = in[i]; q_res[i] = 0; }",
    "        return;",
    "    }",
    `    float hist[${k}];`,
    "    for (size_t i = 0; i < k; ++i) {",
    "        seed_out[i] = in[i];",
    "        q_res[i] = 0;",
    "        hist[k - 1u - i] = in[i];",
    "    }",
    "    const float inv_delta = 1.0f / delta;",
    "    for (size_t i = k; i < n; ++i) {",
  ];
  for (const b of cse.bindings) lines.push(`        const float ${b.id} = ${b.expr};`);
  lines.push(`        const float pred = ${cse.outputs[0].expr};`);
  lines.push("        const int32_t q = (int32_t)lrintf((in[i] - pred) * inv_delta);");
  lines.push("        q_res[i] = q;");
  lines.push("        const float recon = pred + (float)q * delta;");
  lines.push(...emitHistShift("recon"));
  lines.push("    }");
  lines.push("}");
  lines.push("");
  lines.push(
    `void ${fnPrefix}_decode(const int32_t * restrict q_res, const float * restrict seed_in, float * restrict out, size_t n, float delta)`,
  );
  lines.push("{");
  lines.push(`    const size_t k = ${k}u;`);
  lines.push("    if (n <= k) {");
  lines.push("        for (size_t i = 0; i < n; ++i) out[i] = seed_in[i];");
  lines.push("        return;");
  lines.push("    }");
  lines.push(`    float hist[${k}];`);
  lines.push("    for (size_t i = 0; i < k; ++i) {");
  lines.push("        out[i] = seed_in[i];");
  lines.push("        hist[k - 1u - i] = seed_in[i];");
  lines.push("    }");
  lines.push("    for (size_t i = k; i < n; ++i) {");
  for (const b of cse.bindings) lines.push(`        const float ${b.id} = ${b.expr};`);
  lines.push(`        const float pred = ${cse.outputs[0].expr};`);
  lines.push("        const float recon = pred + (float)q_res[i] * delta;");
  lines.push("        out[i] = recon;");
  lines.push(...emitHistShift("recon"));
  lines.push("    }");
  lines.push("}");
  return lines.join("\n");
}

/**
 * Discover a pure-algebraic autoregressive predictor minimizing empirical
 * Shannon entropy of quantized residuals plus normalized MSE tie-breaking.
 */
export function discoverPredictor(
  seriesIn: Float64Array | number[],
  opts: PredictorOptions = {},
): PredictorResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const series = toF64(seriesIn);
  const lags = Math.max(1, Math.min(8, Math.round(opts.lags ?? 3)));
  const bits = Math.max(2, Math.min(16, Math.round(opts.bits ?? 8)));
  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const fnPrefix = opts.fnPrefix ?? "spear_pred";
  const m = series.length - lags;
  if (m < 16) throw new Error("discoverPredictor: series too short for requested lags");

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < series.length; i++) {
    if (series[i] < minV) minV = series[i];
    if (series[i] > maxV) maxV = series[i];
  }
  const range = Math.max(1e-9, maxV - minV);
  const delta = opts.step && opts.step > 0 ? opts.step : range / ((1 << bits) - 1);

  const vars: string[] = [];
  const lagMap: Record<string, Float64Array> = {};
  for (let l = 1; l <= lags; l++) {
    const name = `x${l}`;
    vars.push(name);
    const col = new Float64Array(m);
    for (let i = 0; i < m; i++) col[i] = series[lags + i - l];
    lagMap[name] = col;
  }
  const y = new Float64Array(m);
  const deltaRes = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    y[i] = series[lags + i];
    deltaRes[i] = y[i] - series[lags + i - 1];
  }

  const qRaw = new Int32Array(m);
  const qDelta = new Int32Array(m);
  const qBuf = new Int32Array(m);
  const resBuf = new Float64Array(m);
  const scaled = new Float64Array(m);
  quantizeInto(y, delta, qRaw);
  quantizeInto(deltaRes, delta, qDelta);
  const rawQuantBits = shannonEntropyBits(qRaw);
  const delta1stBits = shannonEntropyBits(qDelta);

  const { mean: yMean, variance: yVar } = meanAndVar(y);
  const yVarSafe = Math.max(1e-12, yVar);
  const ops: NodeOp[] = [...ALGEBRAIC_OPS];

  const evalLoss = (cand: SpearNode): number => {
    try {
      const pred = evaluateNode(cand, lagMap, m);
      for (let i = 0; i < m; i++) {
        if (!Number.isFinite(pred[i])) return Infinity;
        resBuf[i] = y[i] - pred[i];
      }
      quantizeInto(resBuf, delta, qBuf);
      const h = shannonEntropyBits(qBuf);
      const err = mse(pred, y) / yVarSafe;
      return Number.isFinite(h) && Number.isFinite(err) ? h + 0.25 * err : Infinity;
    } catch {
      return Infinity;
    }
  };

  const result = evolve(
    {
      variables: vars,
      constRange: [-3, 3],
      ops,
      maxDepth: 4,
      populationSize: pop,
      generations: gens,
    },
    (node) => {
      const cost = estimateAluOps(node, 20);
      try {
        const pred = evaluateNode(node, lagMap, m);
        for (let i = 0; i < m; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: cost };
        const { a, b } = fitLinearScaling(pred, y);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e5 || Math.abs(b) > 1e5) {
          return { fitness: -1e9, size: cost };
        }
        for (let i = 0; i < m; i++) {
          scaled[i] = a * pred[i] + b;
          resBuf[i] = y[i] - scaled[i];
        }
        quantizeInto(resBuf, delta, qBuf);
        const h = shannonEntropyBits(qBuf);
        const err = mse(scaled, y) / yVarSafe;
        if (!Number.isFinite(h) || !Number.isFinite(err)) return { fitness: -1e9, size: cost };
        return { fitness: -(h + 0.25 * err), size: cost, extra: h };
      } catch {
        return { fitness: -1e9, size: cost };
      }
    },
  );

  // Include linear AR(1) and AR(2) extrapolation seeds so smooth signals never lose to random draws.
  const seeds: SpearNode[] = [makeNode("var", { name: "x1" })];
  if (lags >= 2) {
    seeds.push(
      makeNode("sub", {
        children: [
          makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("var", { name: "x1" })] }),
          makeNode("var", { name: "x2" }),
        ],
      }),
    );
  }
  const cands = [result.best, ...result.front.slice(0, 12), ...seeds];
  let bestNode = makeNode("var", { name: "x1" });
  let bestLoss = evalLoss(bestNode);

  for (const cand of cands) {
    try {
      const pred = evaluateNode(cand, lagMap, m);
      const wrapped = materializeAffine(cand, pred, y, yMean);
      const refined = refineConstants(wrapped, evalLoss, 60);
      if (refined.score < bestLoss - 1e-12) {
        bestLoss = refined.score;
        bestNode = refined.node;
      }
    } catch {
      continue;
    }
  }

  const predBest = evaluateNode(bestNode, lagMap, m);
  for (let i = 0; i < m; i++) resBuf[i] = y[i] - predBest[i];
  quantizeInto(resBuf, delta, qBuf);
  const spearBits = shannonEntropyBits(qBuf);
  const mseResidual = mse(predBest, y);

  return {
    lags,
    delta,
    formula: nodeToString(bestNode),
    node: bestNode,
    rawF32Bits: 32,
    rawQuantBits,
    delta1stBits,
    spearBits,
    compressionVsF32: 32 / Math.max(0.1, spearBits),
    mseResidual,
    cCode: toResidualCodecC(bestNode, lags, delta, fnPrefix),
    durationMs: Date.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// 4. Multi-budget memory policy discovery
// ---------------------------------------------------------------------------

export interface PolicyTraceItem {
  features: Record<string, number>;
  importance: number;
  bytes?: number;
}

export interface PolicyOptions {
  budgets?: number[];
  variables?: string[];
  generations?: number;
  populationSize?: number;
  seed?: number;
  bytesPerFeature?: number;
}

export interface BudgetPolicyStats {
  budget: number;
  retention: number;
  oracleRetention: number;
  oracleRatio: number;
  randomRetention: number;
  marginOverRandom: number;
  itemsKept: number;
  bytesKept: number;
}

export interface PolicyResult {
  formula: string;
  node: SpearNode;
  budgets: BudgetPolicyStats[];
  meanRetention: number;
  meanOracleRatio: number;
  worstBudgetRetention: number;
  worstMarginOverRandom: number;
  varsAvailable: string[];
  varsUsed: string[];
  varsDropped: string[];
  misraC: string;
  python: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

function greedyBudgetRetention(
  scores: Float64Array,
  importance: Float64Array,
  bytes: Float64Array,
  totalImp: number,
  capBytes: number,
  orderBuf: number[],
): { retention: number; keptImp: number; itemsKept: number; bytesKept: number } {
  const n = scores.length;
  for (let i = 0; i < n; i++) orderBuf[i] = i;
  orderBuf.sort((a, b) => scores[b] - scores[a] || a - b);
  let used = 0;
  let keptImp = 0;
  let itemsKept = 0;
  for (let k = 0; k < n; k++) {
    const idx = orderBuf[k];
    const sz = bytes[idx];
    if (used + sz <= capBytes) {
      used += sz;
      keptImp += importance[idx];
      itemsKept++;
    }
  }
  return {
    retention: totalImp > 0 ? keptImp / totalImp : 1,
    keptImp,
    itemsKept,
    bytesKept: used,
  };
}

function makeLocalRng(seed: number): () => number {
  let st = (seed >>> 0) || 1;
  return () => {
    st = (st + 0x6d2b79f5) >>> 0;
    let t = st;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Evolve a memory-eviction/routing scoring formula jointly across multiple
 * byte budgets, preventing single-budget cherry-picking and pruning unused
 * metadata feature columns.
 */
export function discoverMemoryPolicy(
  trace: PolicyTraceItem[],
  opts: PolicyOptions = {},
): PolicyResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  if (trace.length < 8) throw new Error("discoverMemoryPolicy: need at least 8 trace items");

  const budgets = (opts.budgets && opts.budgets.length > 0 ? opts.budgets : [0.125, 0.25, 0.5])
    .filter((b) => Number.isFinite(b) && b > 0 && b < 1)
    .sort((a, b) => a - b);
  if (budgets.length === 0) throw new Error("discoverMemoryPolicy: budgets must lie in (0, 1)");

  const vars = opts.variables && opts.variables.length > 0
    ? [...opts.variables]
    : Object.keys(trace[0].features);
  if (vars.length === 0) throw new Error("discoverMemoryPolicy: trace items must have at least one feature");

  const n = trace.length;
  const featCols: Record<string, Float64Array> = {};
  for (const v of vars) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = trace[i].features[v] ?? 0;
    featCols[v] = col;
  }
  const importance = new Float64Array(n);
  const bytes = new Float64Array(n);
  let totalImp = 0;
  let totalBytes = 0;
  let uniformBytes = true;
  const firstBytes = trace[0].bytes ?? 1;
  for (let i = 0; i < n; i++) {
    importance[i] = Math.max(0, trace[i].importance);
    bytes[i] = Math.max(1e-6, trace[i].bytes ?? 1);
    if (bytes[i] !== firstBytes) uniformBytes = false;
    totalImp += importance[i];
    totalBytes += bytes[i];
  }

  const orderBuf = Array.from({ length: n }, (_, i) => i);
  const oracleScores = new Float64Array(n);
  for (let i = 0; i < n; i++) oracleScores[i] = uniformBytes ? importance[i] : importance[i] / bytes[i];

  const oracleByBudget = budgets.map((b) =>
    greedyBudgetRetention(oracleScores, importance, bytes, totalImp, b * totalBytes, orderBuf),
  );

  const rnd = makeLocalRng((opts.seed ?? 0x51a7e) ^ 0x9e3779b9);
  const randomScores = new Float64Array(n);
  const randomByBudget = budgets.map(() => 0);
  const SHUFFLES = 16;
  for (let s = 0; s < SHUFFLES; s++) {
    for (let i = 0; i < n; i++) randomScores[i] = rnd();
    for (let bi = 0; bi < budgets.length; bi++) {
      randomByBudget[bi] +=
        greedyBudgetRetention(randomScores, importance, bytes, totalImp, budgets[bi] * totalBytes, orderBuf)
          .retention / SHUFFLES;
    }
  }

  const bytesPerFeature = opts.bytesPerFeature ?? 4;
  const scoreMultiBudget = (cand: SpearNode): { fitness: number; meanOr: number; minOr: number } => {
    const scores = evaluateNode(cand, featCols, n);
    for (let i = 0; i < n; i++) if (!Number.isFinite(scores[i])) return { fitness: -1e9, meanOr: 0, minOr: 0 };
    let sumOr = 0;
    let minOr = Infinity;
    for (let bi = 0; bi < budgets.length; bi++) {
      const r = greedyBudgetRetention(scores, importance, bytes, totalImp, budgets[bi] * totalBytes, orderBuf);
      const o = oracleByBudget[bi].retention;
      const ratio = o > 0 ? r.retention / o : 1;
      sumOr += ratio;
      if (ratio < minOr) minOr = ratio;
    }
    const meanOr = sumOr / budgets.length;
    return { fitness: meanOr + 0.25 * minOr, meanOr, minOr };
  };

  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 60)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 100)));
  const ops: NodeOp[] = [...ALGEBRAIC_OPS, "sqrt", "exp", "log"];

  const result = evolve(
    {
      variables: vars,
      constRange: [-3, 3],
      ops,
      maxDepth: 4,
      populationSize: pop,
      generations: gens,
    },
    (node) => {
      const rc = estimateRooflineCost(node, { bytesPerVar: bytesPerFeature });
      try {
        const s = scoreMultiBudget(node);
        return { fitness: s.fitness, size: rc.nsgaCost, extra: s.minOr };
      } catch {
        return { fitness: -1e9, size: rc.nsgaCost };
      }
    },
  );

  // Evaluate single-feature baselines too so noise columns never beat a clean feature.
  const seeds: SpearNode[] = vars.map((v) => makeNode("var", { name: v }));
  const cands = [result.best, ...result.front.slice(0, 12), ...seeds];
  const minLoss = (cand: SpearNode): number => {
    try {
      const s = scoreMultiBudget(cand);
      return Number.isFinite(s.fitness) ? -s.fitness : Infinity;
    } catch {
      return Infinity;
    }
  };

  let bestNode = seeds[0];
  let bestFit = -Infinity;
  let bestVarCount = Infinity;
  for (const cand of cands) {
    try {
      const refined = refineConstants(simplify(cand), minLoss, 40);
      const fit = -refined.score;
      const vc = uniqueVars(refined.node).length;
      if (fit > bestFit + 0.005 || (Math.abs(fit - bestFit) <= 0.005 && vc < bestVarCount)) {
        bestFit = fit;
        bestNode = refined.node;
        bestVarCount = vc;
      }
    } catch {
      continue;
    }
  }

  const finalScores = evaluateNode(bestNode, featCols, n);
  const stats: BudgetPolicyStats[] = [];
  let sumRet = 0;
  let sumOr = 0;
  let worstRet = Infinity;
  let worstMargin = Infinity;
  for (let bi = 0; bi < budgets.length; bi++) {
    const r = greedyBudgetRetention(finalScores, importance, bytes, totalImp, budgets[bi] * totalBytes, orderBuf);
    const o = oracleByBudget[bi].retention;
    const randR = randomByBudget[bi];
    const ratio = o > 0 ? r.retention / o : 1;
    const margin = r.retention - randR;
    sumRet += r.retention;
    sumOr += ratio;
    if (r.retention < worstRet) worstRet = r.retention;
    if (margin < worstMargin) worstMargin = margin;
    stats.push({
      budget: budgets[bi],
      retention: r.retention,
      oracleRetention: o,
      oracleRatio: ratio,
      randomRetention: randR,
      marginOverRandom: margin,
      itemsKept: r.itemsKept,
      bytesKept: r.bytesKept,
    });
  }

  const varsUsed = uniqueVars(bestNode);
  const varsDropped = vars.filter((v) => !varsUsed.includes(v));
  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    budgets: stats,
    meanRetention: sumRet / budgets.length,
    meanOracleRatio: sumOr / budgets.length,
    worstBudgetRetention: worstRet,
    worstMarginOverRandom: worstMargin,
    varsAvailable: vars,
    varsUsed,
    varsDropped,
    misraC: toMisraC(bestNode, "spear_policy", `const float ${varsUsed.length ? varsUsed.join(", const float ") : "x"}`),
    python: toPython(bestNode, "spear_policy"),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}
