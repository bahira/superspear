// SPEAR certified & exhaustive discovery axes (pure TS, zero external deps):
//   1. Exhaustive BF16 kernel discovery (0..65535 verified, exact IEEE-754 RNE)
//   2. Learned Index CDF discovery with exact worst-case position error bound
//   3. Interval-arithmetic certified Branch-and-Bound envelopes (Constrained NSGA-II)

import {
  ALGEBRAIC_OPS,
  ALL_OPS,
  canonicalKey,
  collectVarNames,
  estimateCost,
  evaluateNode,
  evaluateScalar,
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
  wrapAffine,
  type NodeOp,
  type SpearNode,
} from "./engine.js";
import { erf, linfError, mse } from "./math-utils.js";
import { extractCseDag, type RailElisionCert } from "./memory.js";
import { toWasmBytes } from "./wasm.js";

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

const F32_BUF = new ArrayBuffer(4);
const F32_VIEW = new Float32Array(F32_BUF);
const U32_VIEW = new Uint32Array(F32_BUF);

function cFloat(v: number): string {
  const r = Number.isFinite(v) ? roundConst(v) : 0;
  const s = Object.is(r, -0) ? "0" : r.toString();
  const lit = /^-?\d+$/.test(s) ? `${s}.0f` : `${s}f`;
  return lit.startsWith("-") ? `(${lit})` : lit;
}

function uniqueVars(node: SpearNode): string[] {
  return [...new Set(collectVarNames(node))];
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

// ---------------------------------------------------------------------------
// 1. Exhaustive BF16 kernel discovery
// ---------------------------------------------------------------------------

/** Convert IEEE-754 float32/number to BF16 uint16 using exact round-to-nearest-even. */
export function f32ToBf16(x: number): number {
  F32_VIEW[0] = Math.fround(x);
  const u = U32_VIEW[0] >>> 0;
  if ((u & 0x7f800000) === 0x7f800000 && (u & 0x007fffff) !== 0) {
    return ((u >>> 16) | 0x0040) & 0xffff;
  }
  const bias = (0x7fff + ((u >>> 16) & 1)) >>> 0;
  return ((u + bias) >>> 16) & 0xffff;
}

/** Convert BF16 uint16 bit pattern to exact JS float value. */
export function bf16ToF32(bits: number): number {
  U32_VIEW[0] = ((bits & 0xffff) << 16) >>> 0;
  return F32_VIEW[0];
}

function bf16Ordered(bits: number): number {
  const b = bits & 0xffff;
  return (b & 0x8000) !== 0 ? 0x8000 - (b & 0x7fff) : 0x8000 + b;
}

/** Exact signed-magnitude ULP distance between two BF16 patterns (-0 and +0 have distance 0). */
export function bf16UlpDiff(aBits: number, bBits: number): number {
  return Math.abs(bf16Ordered(aBits) - bf16Ordered(bBits));
}

/** Enumerate every finite non-NaN BF16 pattern in [lo, hi], sorted ascending by value. */
export function enumerateBf16Domain(lo: number, hi: number): Uint16Array {
  const pairs: { bits: number; val: number }[] = [];
  for (let b = 0; b < 65536; b++) {
    const val = bf16ToF32(b);
    if (!Number.isFinite(val)) continue;
    if (val >= lo && val <= hi) pairs.push({ bits: b, val });
  }
  pairs.sort((a, b) => a.val - b.val || a.bits - b.bits);
  const out = new Uint16Array(pairs.length);
  for (let i = 0; i < pairs.length; i++) out[i] = pairs[i].bits;
  return out;
}

/** Evaluate a single-variable SpearNode in IEEE-754 float32 rounding (matching C99 `float`). */
export function evaluateScalarF32(node: SpearNode, x: number): number {
  const f = Math.fround;
  const walk = (nd: SpearNode): number => {
    switch (nd.op) {
      case "var": return f(x);
      case "const": return f(roundConst(nd.value));
      case "add": return f(walk(nd.children[0]) + walk(nd.children[1]));
      case "sub": return f(walk(nd.children[0]) - walk(nd.children[1]));
      case "mul": return f(walk(nd.children[0]) * walk(nd.children[1]));
      case "pdiv": {
        const a = walk(nd.children[0]);
        const b = walk(nd.children[1]);
        const ab = Math.abs(b);
        const mag = ab > f(1e-4) ? ab : f(1e-4);
        const d = b < 0 || Object.is(b, -0) ? -mag : mag;
        const r = f(a / d);
        return Math.min(f(1e4), Math.max(f(-1e4), r));
      }
      case "relu": { const a = walk(nd.children[0]); return a > 0 ? a : 0; }
      case "abs": return Math.abs(walk(nd.children[0]));
      case "neg": return f(-walk(nd.children[0]));
      case "sq": { const a = walk(nd.children[0]); return f(a * a); }
      case "cube": { const a = walk(nd.children[0]); return f(f(a * a) * a); }
      case "sqrt": return f(Math.sqrt(Math.abs(walk(nd.children[0]))));
      case "max": return Math.max(walk(nd.children[0]), walk(nd.children[1]));
      case "min": return Math.min(walk(nd.children[0]), walk(nd.children[1]));
      case "exp": return f(Math.exp(Math.max(-50, Math.min(50, walk(nd.children[0])))));
      case "sin": return f(Math.sin(walk(nd.children[0])));
      case "cos": return f(Math.cos(walk(nd.children[0])));
      case "atan": return f(Math.atan(walk(nd.children[0])));
      case "asin": return f(Math.asin(Math.max(-1, Math.min(1, walk(nd.children[0])))));
      case "acos": return f(Math.acos(Math.max(-1, Math.min(1, walk(nd.children[0])))));
      case "tanh": return f(Math.tanh(walk(nd.children[0])));
      case "erf": return f(erf(walk(nd.children[0])));
      case "log": return f(Math.log(Math.max(f(1e-30), walk(nd.children[0]))));
      default: return 0;
    }
  };
  return walk(node);
}

export interface Bf16ExhaustiveStats {
  domainSize: number;
  maxUlp: number;
  meanUlp: number;
  exactMatchPct: number;
  maxAbsErr: number;
}

/** Exhaustively score `node` against `targetBits` on every BF16 pattern in `domain`. */
export function evalBf16Exhaustive(
  node: SpearNode,
  domain: Uint16Array,
  targetBits: Uint16Array,
): Bf16ExhaustiveStats {
  const n = domain.length;
  let maxUlp = 0;
  let sumUlp = 0;
  let exact = 0;
  let maxAbsErr = 0;
  for (let i = 0; i < n; i++) {
    const x = bf16ToF32(domain[i]);
    const y = evaluateScalarF32(node, x);
    if (!Number.isFinite(y)) {
      return { domainSize: n, maxUlp: 65536, meanUlp: 65536, exactMatchPct: 0, maxAbsErr: Infinity };
    }
    const yb = f32ToBf16(y);
    const tb = targetBits[i];
    const ulp = bf16UlpDiff(yb, tb);
    if (ulp === 0) exact++;
    if (ulp > maxUlp) maxUlp = ulp;
    sumUlp += ulp;
    const ae = Math.abs(bf16ToF32(yb) - bf16ToF32(tb));
    if (ae > maxAbsErr) maxAbsErr = ae;
  }
  return {
    domainSize: n,
    maxUlp,
    meanUlp: n > 0 ? sumUlp / n : 0,
    exactMatchPct: n > 0 ? (exact * 100) / n : 100,
    maxAbsErr,
  };
}

function proveBf16Rails(node: SpearNode, varName: string, lo: number, hi: number): RailElisionCert {
  const safePdivKeys = new Set<string>();
  const safeSqrtKeys = new Set<string>();
  const safeLogKeys = new Set<string>();
  const safeExpKeys = new Set<string>();
  const safeArcKeys = new Set<string>();
  const seen = new Map<string, SpearNode>();
  const simp = simplify(node);
  const collect = (nd: SpearNode): void => {
    if (nd.op === "var" || nd.op === "const") return;
    if (nd.op === "pdiv" || nd.op === "sqrt" || nd.op === "log" || nd.op === "exp" || nd.op === "asin" || nd.op === "acos") {
      const k = canonicalKey(nd);
      if (!seen.has(k)) seen.set(k, nd);
    }
    for (const c of nd.children) collect(c);
  };
  collect(simp);
  const SUB = 64;
  const step = (hi - lo) / SUB;
  for (const [k, nd] of seen.entries()) {
    let ok = true;
    for (let i = 0; i < SUB && ok; i++) {
      const box: Record<string, Interval> = {
        [varName]: { lo: lo + i * step, hi: i + 1 === SUB ? hi : lo + (i + 1) * step },
      };
      if (nd.op === "pdiv") {
        const bIv = evalInterval(nd.children[1], box);
        if (!(bIv.lo >= 1e-4 || bIv.hi <= -1e-4)) { ok = false; break; }
        const aIv = evalInterval(nd.children[0], box);
        const qs = [aIv.lo / bIv.lo, aIv.lo / bIv.hi, aIv.hi / bIv.lo, aIv.hi / bIv.hi];
        if (Math.min(...qs) < -1e4 || Math.max(...qs) > 1e4) ok = false;
      } else if (nd.op === "sqrt") {
        if (evalInterval(nd.children[0], box).lo < 0) ok = false;
      } else if (nd.op === "log") {
        if (evalInterval(nd.children[0], box).lo < 1e-30) ok = false;
      } else if (nd.op === "exp") {
        const iv = evalInterval(nd.children[0], box);
        if (iv.lo < -50 || iv.hi > 50) ok = false;
      } else if (nd.op === "asin" || nd.op === "acos") {
        const iv = evalInterval(nd.children[0], box);
        if (iv.lo < -1 || iv.hi > 1) ok = false;
      }
    }
    if (!ok) continue;
    if (nd.op === "pdiv") safePdivKeys.add(k);
    else if (nd.op === "sqrt") safeSqrtKeys.add(k);
    else if (nd.op === "log") safeLogKeys.add(k);
    else if (nd.op === "exp") safeExpKeys.add(k);
    else safeArcKeys.add(k);
  }
  return {
    safePdivKeys,
    safeSqrtKeys,
    safeLogKeys,
    safeExpKeys,
    safeArcKeys,
    elidedCount: safePdivKeys.size + safeSqrtKeys.size + safeLogKeys.size + safeExpKeys.size + safeArcKeys.size,
    totalGuardedOps: seen.size,
    subBoxesChecked: SUB,
  };
}

/** Emit strict C99 BF16 streaming kernel (zero strict-aliasing UB, exact IEEE-754 RNE, optional rail elision). */
export function toBf16C(
  node: SpearNode,
  fnName = "spear_bf16_kernel",
  rails?: RailElisionCert,
): string {
  const cse = extractCseDag([{ name: "y", node }], () => "x", rails);
  const lines: string[] = [
    `/* Generated by SPEAR - strict C99 BF16 kernel, zero heap, exact RNE bit-cast${rails ? `, rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}` : ""} */`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <string.h>",
    "#include <math.h>",
    "",
    "#ifndef SPEAR_BF16_HELPERS",
    "#define SPEAR_BF16_HELPERS",
    "static inline float spear_bf16_to_f32(uint16_t b)",
    "{",
    "    uint32_t u = (uint32_t)b << 16;",
    "    float f;",
    "    memcpy(&f, &u, sizeof(f));",
    "    return f;",
    "}",
    "static inline uint16_t spear_f32_to_bf16(float x)",
    "{",
    "    uint32_t u;",
    "    memcpy(&u, &x, sizeof(u));",
    "    if (((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u)) {",
    "        return (uint16_t)((u >> 16) | 0x0040u);",
    "    }",
    "    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);",
    "    return (uint16_t)((u + bias) >> 16);",
    "}",
    "#endif",
    "",
    `void ${fnName}(const uint16_t * restrict in, uint16_t * restrict out, size_t n)`,
    "{",
    "    for (size_t i = 0; i < n; ++i) {",
    "        const float x = spear_bf16_to_f32(in[i]);",
  ];
  for (const b of cse.bindings) {
    lines.push(`        const float ${b.id} = ${b.expr};`);
  }
  lines.push(`        out[i] = spear_f32_to_bf16(${cse.outputs[0].expr});`);
  lines.push("    }");
  lines.push("}");
  return lines.join("\n");
}

export interface DiscoverBf16Options {
  lo?: number;
  hi?: number;
  generations?: number;
  populationSize?: number;
  algebraicOnly?: boolean;
  seed?: number;
  fnName?: string;
}

export interface DiscoverBf16Result extends Bf16ExhaustiveStats {
  formula: string;
  node: SpearNode;
  varName: string;
  lo: number;
  hi: number;
  costUnits: number;
  targetCostUnits: number;
  cCode: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

/**
 * Discover a compact kernel for a target formula with 100% exhaustive BF16
 * verification across every finite bit pattern in `[lo, hi]`.
 */
export function discoverBf16(
  formula: string,
  opts: DiscoverBf16Options = {},
): DiscoverBf16Result {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const target = parseFormula(formula);
  const vars = uniqueVars(target);
  if (vars.length !== 1) throw new Error(`discoverBf16: expected 1 variable, got ${vars.length}`);
  const varName = vars[0];
  const lo = opts.lo ?? -6;
  const hi = opts.hi ?? 6;
  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const algebraicOnly = opts.algebraicOnly !== false;
  const fnName = opts.fnName ?? "spear_bf16_kernel";

  const domain = enumerateBf16Domain(lo, hi);
  if (domain.length < 16) throw new Error("discoverBf16: BF16 domain too small");
  const targetBits = new Uint16Array(domain.length);
  for (let i = 0; i < domain.length; i++) {
    const val = evaluateScalar(target, { [varName]: bf16ToF32(domain[i]) });
    if (!Number.isFinite(val)) throw new Error(`discoverBf16: non-finite target at x=${bf16ToF32(domain[i])}`);
    targetBits[i] = f32ToBf16(val);
  }

  // Value-uniform subsample across [lo, hi] during GP search (bit-index spacing
  // puts ~97% of BF16 patterns inside [-0.5, 0.5]); final scoring is 100% exhaustive.
  const subCount = Math.min(320, domain.length);
  const xsSub = new Float64Array(subCount);
  const ysSub = new Float64Array(subCount);
  let di = 0;
  for (let k = 0; k < subCount; k++) {
    const want = lo + ((hi - lo) * k) / Math.max(1, subCount - 1);
    while (di + 1 < domain.length && Math.abs(bf16ToF32(domain[di + 1]) - want) <= Math.abs(bf16ToF32(domain[di]) - want)) {
      di++;
    }
    xsSub[k] = bf16ToF32(domain[di]);
    ysSub[k] = bf16ToF32(targetBits[di]);
  }

  const { mean: yMean, variance: yVar } = meanAndVar(ysSub);
  const yVarSafe = Math.max(1e-12, yVar);
  const yStdSafe = Math.sqrt(yVarSafe);
  const scaled = new Float64Array(subCount);
  const ops: NodeOp[] = algebraicOnly ? [...ALGEBRAIC_OPS, "sqrt"] : ALL_OPS;

  const normLoss = (cand: SpearNode): number => {
    try {
      const pred = evaluateNode(cand, { [varName]: xsSub }, subCount);
      for (let i = 0; i < subCount; i++) if (!Number.isFinite(pred[i])) return Infinity;
      const m = mse(pred, ysSub);
      const li = linfError(pred, ysSub);
      return Number.isFinite(m) && Number.isFinite(li) ? m / yVarSafe + 0.1 * (li / yStdSafe) : Infinity;
    } catch {
      return Infinity;
    }
  };

  const result = evolve(
    { variables: [varName], constRange: [-5, 5], ops, maxDepth: 5, populationSize: pop, generations: gens },
    (node) => {
      try {
        const pred = evaluateNode(node, { [varName]: xsSub }, subCount);
        for (let i = 0; i < subCount; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
        const { a, b } = fitLinearScaling(pred, ysSub);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e5 || Math.abs(b) > 1e5) {
          return { fitness: -1e9, size: node.size };
        }
        for (let i = 0; i < subCount; i++) scaled[i] = a * pred[i] + b;
        const nmse = mse(scaled, ysSub) / yVarSafe;
        const nlinf = linfError(scaled, ysSub) / yStdSafe;
        if (!Number.isFinite(nmse) || !Number.isFinite(nlinf)) return { fitness: -1e9, size: node.size };
        return { fitness: -(nmse + 0.1 * nlinf), size: node.size, extra: nlinf };
      } catch {
        return { fitness: -1e9, size: node.size };
      }
    },
  );

  // Include classic algebraic sigmoid/silu seeds (e.g. x / sqrt(c + x^2) and x / (1 + |x|)).
  const vx = makeNode("var", { name: varName });
  const absX = makeNode("abs", { children: [vx] });
  const x2 = makeNode("sq", { children: [vx] });
  const smoothSig = makeNode("pdiv", {
    children: [vx, makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 4.0 }), x2] })] })],
  });
  const siluSeed = makeNode("mul", {
    children: [vx, makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("mul", { children: [makeNode("const", { value: 0.5 }), smoothSig] })] })],
  });
  const sigSeed2 = makeNode("pdiv", {
    children: [vx, makeNode("add", { children: [makeNode("const", { value: 1.0 }), absX] })],
  });

  const cands = [result.best, ...result.front.slice(0, 12), siluSeed, smoothSig, sigSeed2, vx];
  let bestNode = makeNode("const", { value: yMean });
  let bestStats = evalBf16Exhaustive(bestNode, domain, targetBits);

  // Rank candidates primarily by worst-case absolute error (so near-zero subnormal
  // exponent crossing does not trade 20% error at |x|=6 for 1 ULP at x=0), then
  // break ties using exhaustive meanUlp and maxUlp.
  const consider = (cand: SpearNode): void => {
    const s = evalBf16Exhaustive(cand, domain, targetBits);
    if (!Number.isFinite(s.maxAbsErr)) return;
    const betterAbs = s.maxAbsErr < bestStats.maxAbsErr - 1e-4;
    const tieAbs = Math.abs(s.maxAbsErr - bestStats.maxAbsErr) <= 1e-4;
    if (
      betterAbs ||
      (tieAbs && s.meanUlp < bestStats.meanUlp - 1e-6) ||
      (tieAbs && Math.abs(s.meanUlp - bestStats.meanUlp) <= 1e-6 && s.maxUlp < bestStats.maxUlp)
    ) {
      bestNode = simplify(cand);
      bestStats = s;
    }
  };

  for (const cand of cands) {
    try {
      consider(cand);
      const pred = evaluateNode(cand, { [varName]: xsSub }, subCount);
      const wrapped = materializeAffine(cand, pred, ysSub, yMean);
      consider(wrapped);
      const refined = refineConstants(wrapped, normLoss, 60);
      consider(refined.node);
    } catch {
      continue;
    }
  }

  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    varName,
    lo,
    hi,
    domainSize: bestStats.domainSize,
    maxUlp: bestStats.maxUlp,
    meanUlp: bestStats.meanUlp,
    exactMatchPct: bestStats.exactMatchPct,
    maxAbsErr: bestStats.maxAbsErr,
    costUnits: estimateCost(bestNode),
    targetCostUnits: estimateCost(target),
    cCode: toBf16C(bestNode, fnName, proveBf16Rails(bestNode, varName, lo, hi)),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// 2. Learned Index discovery with exact worst-case error guarantee
// ---------------------------------------------------------------------------

export interface LearnedIndexOptions {
  generations?: number;
  populationSize?: number;
  seed?: number;
  fnName?: string;
}

export interface LearnedIndexResult {
  formula: string;
  node: SpearNode;
  keyCount: number;
  kMin: number;
  kMax: number;
  maxError: number;
  windowSize: number;
  comparisonsStandard: number;
  comparisonsLearned: number;
  searchReductionRatio: number;
  cCode: string;
  durationMs: number;
}

/**
 * Emit strict C99 lower-bound search using the learned CDF prediction plus exact
 * worst-case error window `[pred - maxErr, pred + maxErr]` (with safe fallback
 * guaranteeing 100% parity with standard `lower_bound` even for absent keys).
 */
export function toLearnedIndexC(
  node: SpearNode,
  kMin: number,
  kMax: number,
  maxError: number,
  fnName = "spear_index",
): string {
  const span = Math.max(1e-12, kMax - kMin);
  const cse = extractCseDag([{ name: "p", node }], () => "u");
  const lines: string[] = [
    "/* Generated by SPEAR - strict C99 learned index with exact error window, zero heap */",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    `size_t ${fnName}_lower_bound(const float * restrict keys, size_t n, float query)`,
    "{",
    "    if (n == 0u || query <= keys[0]) return 0u;",
    "    if (query > keys[n - 1u]) return n;",
    `    const float kmin = ${cFloat(kMin)};`,
    `    const float inv_span = ${cFloat(1 / span)};`,
    "    float u = (query - kmin) * inv_span;",
    "    if (u < 0.0f) u = 0.0f;",
    "    if (u > 1.0f) u = 1.0f;",
  ];
  for (const b of cse.bindings) {
    lines.push(`    const float ${b.id} = ${b.expr};`);
  }
  lines.push(`    float p_norm = ${cse.outputs[0].expr};`);
  lines.push("    if (p_norm < 0.0f) p_norm = 0.0f;");
  lines.push("    if (p_norm > 1.0f) p_norm = 1.0f;");
  lines.push("    const size_t pred = (size_t)lrintf(p_norm * (float)(n - 1u));");
  lines.push(`    const size_t err = ${Math.max(0, Math.round(maxError))}u;`);
  lines.push("    size_t lo = (pred > err) ? (pred - err) : 0u;");
  lines.push("    size_t hi = (pred + err + 1u < n) ? (pred + err + 1u) : n;");
  lines.push("    /* Safe guard for non-monotone wiggles on absent queries */");
  lines.push("    if (lo > 0u && keys[lo - 1u] >= query) lo = 0u;");
  lines.push("    if (hi < n && keys[hi] < query) hi = n;");
  lines.push("    while (lo < hi) {");
  lines.push("        const size_t mid = lo + ((hi - lo) >> 1);");
  lines.push("        if (keys[mid] < query) lo = mid + 1u;");
  lines.push("        else hi = mid;");
  lines.push("    }");
  lines.push("    return lo;");
  lines.push("}");
  return lines.join("\n");
}

function exactIndexMaxError(node: SpearNode, uAll: Float64Array): number {
  const n = uAll.length;
  const pred = evaluateNode(node, { u: uAll }, n);
  let maxErr = 0;
  for (let i = 0; i < n; i++) {
    const pv = pred[i];
    if (!Number.isFinite(pv)) return n;
    const pos = Math.max(0, Math.min(n - 1, Math.round(pv * (n - 1))));
    const e = Math.abs(pos - i);
    if (e > maxErr) maxErr = e;
  }
  return maxErr;
}

/**
 * Discover a compact algebraic CDF predicting sorted key positions with an
 * exact worst-case integer error bound measured over ALL keys.
 */
export function discoverLearnedIndex(
  keysIn: Float64Array | number[],
  opts: LearnedIndexOptions = {},
): LearnedIndexResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const keys = keysIn instanceof Float64Array ? keysIn : Float64Array.from(keysIn);
  const n = keys.length;
  if (n < 16) throw new Error("discoverLearnedIndex: need at least 16 keys");
  for (let i = 1; i < n; i++) {
    if (keys[i] < keys[i - 1]) throw new Error("discoverLearnedIndex: keys must be sorted non-decreasing");
  }
  const kMin = keys[0];
  const kMax = keys[n - 1];
  const span = Math.max(1e-12, kMax - kMin);
  const uAll = new Float64Array(n);
  for (let i = 0; i < n; i++) uAll[i] = (keys[i] - kMin) / span;

  // Subsample for fast GP search; final maxError is EXACT across all `n` keys.
  const subCount = Math.min(512, n);
  const uSub = new Float64Array(subCount);
  const pSub = new Float64Array(subCount);
  for (let k = 0; k < subCount; k++) {
    const idx = Math.floor((k * (n - 1)) / Math.max(1, subCount - 1));
    uSub[k] = uAll[idx];
    pSub[k] = idx / (n - 1);
  }

  const ops: NodeOp[] = [...ALGEBRAIC_OPS, "sqrt"];
  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const fnName = opts.fnName ?? "spear_index";
  const scaled = new Float64Array(subCount);

  const chebLoss = (cand: SpearNode): number => {
    try {
      const pred = evaluateNode(cand, { u: uSub }, subCount);
      for (let i = 0; i < subCount; i++) if (!Number.isFinite(pred[i])) return Infinity;
      const li = linfError(pred, pSub);
      const m = mse(pred, pSub);
      return Number.isFinite(li) && Number.isFinite(m) ? li + 0.1 * m : Infinity;
    } catch {
      return Infinity;
    }
  };

  const result = evolve(
    { variables: ["u"], constRange: [-3, 3], ops, maxDepth: 4, populationSize: pop, generations: gens },
    (node) => {
      try {
        const pred = evaluateNode(node, { u: uSub }, subCount);
        for (let i = 0; i < subCount; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
        const { a, b } = fitLinearScaling(pred, pSub);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e5 || Math.abs(b) > 1e5) {
          return { fitness: -1e9, size: node.size };
        }
        for (let i = 0; i < subCount; i++) scaled[i] = a * pred[i] + b;
        const li = linfError(scaled, pSub);
        const m = mse(scaled, pSub);
        if (!Number.isFinite(li) || !Number.isFinite(m)) return { fitness: -1e9, size: node.size };
        return { fitness: -(li + 0.1 * m), size: node.size, extra: li };
      } catch {
        return { fitness: -1e9, size: node.size };
      }
    },
  );

  // Always include linear interpolation (`u`) and `sqrt(u)` baselines.
  const uVar = makeNode("var", { name: "u" });
  const cands = [
    result.best,
    ...result.front.slice(0, 12),
    uVar,
    makeNode("sqrt", { children: [uVar] }),
    makeNode("sq", { children: [uVar] }),
  ];

  let bestNode = uVar;
  let bestMaxErr = exactIndexMaxError(uVar, uAll);

  const consider = (cand: SpearNode): void => {
    const e = exactIndexMaxError(cand, uAll);
    if (e < bestMaxErr || (e === bestMaxErr && estimateCost(cand) < estimateCost(bestNode))) {
      bestNode = simplify(cand);
      bestMaxErr = e;
    }
  };

  for (const cand of cands) {
    try {
      const pred = evaluateNode(cand, { u: uSub }, subCount);
      const wrapped = materializeAffine(cand, pred, pSub, 0.5);
      consider(wrapped);
      const refined = refineConstants(wrapped, chebLoss, 60);
      consider(refined.node);
    } catch {
      continue;
    }
  }

  const windowSize = 2 * bestMaxErr + 1;
  const comparisonsStandard = Math.ceil(Math.log2(n));
  const comparisonsLearned = Math.ceil(Math.log2(Math.max(2, windowSize)));

  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    keyCount: n,
    kMin,
    kMax,
    maxError: bestMaxErr,
    windowSize,
    comparisonsStandard,
    comparisonsLearned,
    searchReductionRatio: comparisonsStandard / Math.max(1, comparisonsLearned),
    cCode: toLearnedIndexC(bestNode, kMin, kMax, bestMaxErr, fnName),
    durationMs: Date.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// 3. Interval-arithmetic certified Branch-and-Bound envelopes
// ---------------------------------------------------------------------------

export interface Interval {
  lo: number;
  hi: number;
}

function widen(lo: number, hi: number): Interval {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { lo: -1e9, hi: 1e9 };
  const eLo = 1e-12 * (1 + Math.abs(lo));
  const eHi = 1e-12 * (1 + Math.abs(hi));
  return { lo: lo - eLo, hi: hi + eHi };
}

function trigInterval(a: Interval, isCos: boolean): Interval {
  if (!Number.isFinite(a.lo) || !Number.isFinite(a.hi) || a.hi - a.lo >= 2 * Math.PI) {
    return { lo: -1, hi: 1 };
  }
  const fn = isCos ? Math.cos : Math.sin;
  let lo = Math.min(fn(a.lo), fn(a.hi));
  let hi = Math.max(fn(a.lo), fn(a.hi));
  const shift = isCos ? 0 : Math.PI / 2;
  const kStart = Math.floor((a.lo - shift) / Math.PI) - 1;
  const kEnd = Math.ceil((a.hi - shift) / Math.PI) + 1;
  for (let k = kStart; k <= kEnd; k++) {
    const pt = shift + k * Math.PI;
    if (pt >= a.lo && pt <= a.hi) {
      const v = fn(pt);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return widen(Math.max(-1, lo), Math.min(1, hi));
}

/** Sound outward-rounded interval evaluation across all 23 SPEAR NodeOps. */
export function evalInterval(node: SpearNode, box: Record<string, Interval>): Interval {
  switch (node.op) {
    case "var": {
      const iv = box[node.name];
      if (!iv) throw new Error(`evalInterval: missing variable "${node.name}"`);
      return iv;
    }
    case "const":
      return widen(node.value, node.value);
    case "neg": {
      const a = evalInterval(node.children[0], box);
      return widen(-a.hi, -a.lo);
    }
    case "add": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      return widen(a.lo + b.lo, a.hi + b.hi);
    }
    case "sub": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      return widen(a.lo - b.hi, a.hi - b.lo);
    }
    case "mul": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      const p1 = a.lo * b.lo;
      const p2 = a.lo * b.hi;
      const p3 = a.hi * b.lo;
      const p4 = a.hi * b.hi;
      return widen(Math.min(p1, p2, p3, p4), Math.max(p1, p2, p3, p4));
    }
    case "pdiv": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      if (b.lo <= 1e-4 && b.hi >= -1e-4) return { lo: -1e4, hi: 1e4 };
      const q1 = a.lo / b.lo;
      const q2 = a.lo / b.hi;
      const q3 = a.hi / b.lo;
      const q4 = a.hi / b.hi;
      const lo = Math.max(-1e4, Math.min(q1, q2, q3, q4));
      const hi = Math.min(1e4, Math.max(q1, q2, q3, q4));
      return widen(lo, hi);
    }
    case "relu": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.max(0, a.lo), Math.max(0, a.hi));
    }
    case "abs": {
      const a = evalInterval(node.children[0], box);
      if (a.lo <= 0 && a.hi >= 0) return widen(0, Math.max(-a.lo, a.hi));
      return widen(Math.min(Math.abs(a.lo), Math.abs(a.hi)), Math.max(Math.abs(a.lo), Math.abs(a.hi)));
    }
    case "sq": {
      const a = evalInterval(node.children[0], box);
      if (a.lo <= 0 && a.hi >= 0) return widen(0, Math.max(a.lo * a.lo, a.hi * a.hi));
      return widen(Math.min(a.lo * a.lo, a.hi * a.hi), Math.max(a.lo * a.lo, a.hi * a.hi));
    }
    case "cube": {
      const a = evalInterval(node.children[0], box);
      return widen(a.lo * a.lo * a.lo, a.hi * a.hi * a.hi);
    }
    case "sqrt": {
      const a = evalInterval(node.children[0], box);
      const absA = a.lo <= 0 && a.hi >= 0
        ? { lo: 0, hi: Math.max(-a.lo, a.hi) }
        : { lo: Math.min(Math.abs(a.lo), Math.abs(a.hi)), hi: Math.max(Math.abs(a.lo), Math.abs(a.hi)) };
      return widen(Math.sqrt(absA.lo), Math.sqrt(absA.hi));
    }
    case "max": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      return widen(Math.max(a.lo, b.lo), Math.max(a.hi, b.hi));
    }
    case "min": {
      const a = evalInterval(node.children[0], box);
      const b = evalInterval(node.children[1], box);
      return widen(Math.min(a.lo, b.lo), Math.min(a.hi, b.hi));
    }
    case "exp": {
      const a = evalInterval(node.children[0], box);
      return widen(
        Math.exp(Math.max(-50, Math.min(50, a.lo))),
        Math.exp(Math.max(-50, Math.min(50, a.hi))),
      );
    }
    case "log": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.log(Math.max(1e-30, a.lo)), Math.log(Math.max(1e-30, a.hi)));
    }
    case "sin":
      return trigInterval(evalInterval(node.children[0], box), false);
    case "cos":
      return trigInterval(evalInterval(node.children[0], box), true);
    case "atan": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.atan(a.lo), Math.atan(a.hi));
    }
    case "tanh": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.tanh(a.lo), Math.tanh(a.hi));
    }
    case "asin": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.asin(Math.max(-1, Math.min(1, a.lo))), Math.asin(Math.max(-1, Math.min(1, a.hi))));
    }
    case "acos": {
      const a = evalInterval(node.children[0], box);
      return widen(Math.acos(Math.max(-1, Math.min(1, a.hi))), Math.acos(Math.max(-1, Math.min(1, a.lo))));
    }
    case "erf": {
      const a = evalInterval(node.children[0], box);
      return widen(erf(a.lo), erf(a.hi));
    }
    default:
      throw new Error(`evalInterval: unsupported op "${String(node.op)}"`);
  }
}

export interface CertifiedBoundOptions {
  direction?: "upper" | "lower";
  domains?: Record<string, [number, number]>;
  lo?: number;
  hi?: number;
  subdivisions?: number;
  generations?: number;
  populationSize?: number;
  algebraicOnly?: boolean;
  seed?: number;
}

export interface CertifiedBoundResult {
  formula: string;
  node: SpearNode;
  direction: "upper" | "lower";
  certified: boolean;
  subBoxCount: number;
  minMargin: number;
  meanSlack: number;
  pruningRate: number;
  costUnits: number;
  targetCostUnits: number;
  misraC: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

function partitionBoxes(
  vars: string[],
  domains: Record<string, [number, number]>,
  subdivisions?: number,
): Record<string, Interval>[] {
  const d = vars.length;
  const perAxis = d === 1
    ? Math.max(8, Math.min(256, Math.round(subdivisions ?? 64)))
    : d === 2
      ? Math.max(4, Math.min(16, Math.round(subdivisions ?? 8)))
      : 4;
  const maxBoxes = 256;
  const boxes: Record<string, Interval>[] = [];
  const build = (axis: number, cur: Record<string, Interval>): void => {
    if (boxes.length >= maxBoxes) return;
    if (axis === d) {
      boxes.push({ ...cur });
      return;
    }
    const v = vars[axis];
    const [lv, hv] = domains[v];
    const step = (hv - lv) / perAxis;
    for (let i = 0; i < perAxis && boxes.length < maxBoxes; i++) {
      cur[v] = { lo: lv + i * step, hi: i + 1 === perAxis ? hv : lv + (i + 1) * step };
      build(axis + 1, cur);
    }
  };
  build(0, {});
  return boxes;
}

/**
 * Discover a fast certified Branch-and-Bound upper or lower envelope verified
 * by outward-rounded interval arithmetic across all sub-boxes of the domain.
 */
export function discoverCertifiedBound(
  formula: string,
  opts: CertifiedBoundOptions = {},
): CertifiedBoundResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const target = parseFormula(formula);
  const vars = uniqueVars(target);
  if (vars.length === 0) throw new Error("discoverCertifiedBound: formula needs at least one variable");
  const direction: "upper" | "lower" = opts.direction === "lower" ? "lower" : "upper";
  const loDef = opts.lo ?? -3;
  const hiDef = opts.hi ?? 3;
  const domains: Record<string, [number, number]> = {};
  for (const v of vars) domains[v] = opts.domains?.[v] ?? [loDef, hiDef];

  const boxes = partitionBoxes(vars, domains, opts.subdivisions);
  const targetIvs = boxes.map((b) => evalInterval(target, b));

  // Sample midpoints for fast slack estimation during evolution.
  const midPts: Record<string, Float64Array> = {};
  for (const v of vars) midPts[v] = new Float64Array(boxes.length);
  const targetMids = new Float64Array(boxes.length);
  for (let i = 0; i < boxes.length; i++) {
    const pt: Record<string, number> = {};
    for (const v of vars) {
      const m = 0.5 * (boxes[i][v].lo + boxes[i][v].hi);
      midPts[v][i] = m;
      pt[v] = m;
    }
    targetMids[i] = evaluateScalar(target, pt);
  }

  const evalCert = (cand: SpearNode): { certified: boolean; minMargin: number; meanSlack: number; violation: number } => {
    let minMargin = Infinity;
    let sumSlack = 0;
    let violation = 0;
    for (let j = 0; j < boxes.length; j++) {
      const bIv = evalInterval(cand, boxes[j]);
      const tIv = targetIvs[j];
      const margin = direction === "upper" ? bIv.lo - tIv.hi : tIv.lo - bIv.hi;
      const slack = direction === "upper" ? bIv.hi - tIv.lo : tIv.hi - bIv.lo;
      if (!Number.isFinite(margin) || !Number.isFinite(slack)) {
        return { certified: false, minMargin: -Infinity, meanSlack: Infinity, violation: 1e9 };
      }
      if (margin < minMargin) minMargin = margin;
      if (margin < 0) violation += -margin;
      sumSlack += Math.max(0, slack);
    }
    return { certified: minMargin >= 0, minMargin, meanSlack: sumSlack / boxes.length, violation };
  };

  // Shift a candidate by the exact worst-case interval deficit so it becomes sound.
  const certifyShift = (cand: SpearNode): SpearNode => {
    let deficit = 0;
    for (let j = 0; j < boxes.length; j++) {
      const bIv = evalInterval(cand, boxes[j]);
      const tIv = targetIvs[j];
      const margin = direction === "upper" ? bIv.lo - tIv.hi : tIv.lo - bIv.hi;
      if (!Number.isFinite(margin)) return cand;
      if (margin < 0 && -margin > deficit) deficit = -margin;
    }
    const pad = deficit > 0 ? deficit + 1e-6 * (1 + deficit) : 1e-9;
    const shift = direction === "upper" ? pad : -pad;
    return simplify(makeNode("add", { children: [cand, makeNode("const", { value: shift })] }));
  };

  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const ops: NodeOp[] = opts.algebraicOnly !== false ? [...ALGEBRAIC_OPS, "sqrt"] : ALL_OPS;

  const result = evolve(
    { variables: vars, constRange: [-3, 3], ops, maxDepth: 4, populationSize: pop, generations: gens },
    (node) => {
      try {
        const pred = evaluateNode(node, midPts, boxes.length);
        for (let i = 0; i < boxes.length; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size, violation: 1e9 };
        const { a, b } = fitLinearScaling(pred, targetMids);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e4 || Math.abs(b) > 1e4) {
          return { fitness: -1e9, size: node.size, violation: 1e9 };
        }
        let violation = 0;
        let sumSlack = 0;
        for (let j = 0; j < boxes.length; j++) {
          const d = a * pred[j] + b - targetMids[j];
          const margin = direction === "upper" ? d : -d;
          if (margin < 0) violation += -margin;
          else sumSlack += margin;
        }
        return { fitness: -(sumSlack / boxes.length), size: estimateCost(node), violation };
      } catch {
        return { fitness: -1e9, size: node.size, violation: 1e9 };
      }
    },
  );

  // Constant envelope baseline guarantees we always return a certified fallback.
  const globalBound = direction === "upper"
    ? Math.max(...targetIvs.map((iv) => iv.hi))
    : Math.min(...targetIvs.map((iv) => iv.lo));
  let bestNode = makeNode("const", { value: globalBound + (direction === "upper" ? 1e-6 : -1e-6) });
  let bestEval = evalCert(bestNode);

  const cands: SpearNode[] = [result.best, ...result.front.slice(0, 14)];
  if (vars.length === 1) {
    const v = vars[0];
    const [lv, hv] = domains[v];
    const mid = 0.5 * (lv + hv);
    const dx = makeNode("sub", { children: [makeNode("var", { name: v }), makeNode("const", { value: mid })] });
    cands.push(makeNode("sq", { children: [dx] }));
    cands.push(makeNode("abs", { children: [dx] }));
  }
  for (const cand of cands) {
    try {
      const pred = evaluateNode(cand, midPts, boxes.length);
      const wrapped = materializeAffine(cand, pred, targetMids, globalBound);
      const shifted = certifyShift(wrapped);
      const ev = evalCert(shifted);
      if (
        ev.certified &&
        (!bestEval.certified ||
          ev.meanSlack < bestEval.meanSlack - 1e-9 ||
          (Math.abs(ev.meanSlack - bestEval.meanSlack) <= 1e-9 && estimateCost(shifted) < estimateCost(bestNode)))
      ) {
        bestNode = shifted;
        bestEval = ev;
      }
    } catch {
      continue;
    }
  }

  // Pruning rate against median target value threshold across all sub-boxes.
  const sortedMids = Float64Array.from(targetMids).sort();
  const threshold = sortedMids[sortedMids.length >> 1];
  let pruned = 0;
  for (let j = 0; j < boxes.length; j++) {
    const bIv = evalInterval(bestNode, boxes[j]);
    if (direction === "upper" && bIv.hi <= threshold) pruned++;
    if (direction === "lower" && bIv.lo >= threshold) pruned++;
  }

  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    direction,
    certified: bestEval.certified,
    subBoxCount: boxes.length,
    minMargin: bestEval.minMargin,
    meanSlack: bestEval.meanSlack,
    pruningRate: pruned / Math.max(1, boxes.length),
    costUnits: estimateCost(bestNode),
    targetCostUnits: estimateCost(target),
    misraC: toMisraC(bestNode, "spear_bound", `const float ${vars.join(", const float ")}`),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}
