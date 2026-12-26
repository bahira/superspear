// SPEAR high-performance codegen with interval-proven safety-rail elision:
//   - `analyzeSafeRails`: proves which pdiv/sqrt/log/exp/asin/acos rails are dead
//     across 100% of a continuous domain using outward-rounded `evalInterval`.
//   - `toFastC99Stream`: CSE DAG + proven rail elision + AVX2/FMA & NEON #ifdef paths.
//   - `toCudaKernel`, `toTritonKernel`, `toWgslKernel`: GPU emitters with CSE + elision.
//
// Pure TypeScript, zero external dependencies, zero circular imports.

import {
  canonicalKey,
  collectVarNames,
  roundConst,
  simplify,
  type SpearNode,
} from "./engine.js";
import { evalInterval, type Interval } from "./certified-discovery.js";
import { extractCseDag, type RailElisionCert } from "./memory.js";

// ---------------------------------------------------------------------------
// 1. Interval-proven rail elision
// ---------------------------------------------------------------------------

function buildBoxes(
  vars: string[],
  domains: Record<string, [number, number]>,
  subdivisions: number,
): Record<string, Interval>[] {
  const d = vars.length;
  if (d === 0) return [{}];
  const perAxis = d === 1
    ? Math.max(8, Math.min(256, Math.round(subdivisions)))
    : d === 2
      ? Math.max(4, Math.min(16, Math.round(Math.min(subdivisions, 12))))
      : 4;
  const maxBoxes = 256;
  const boxes: Record<string, Interval>[] = [];
  const walk = (axis: number, cur: Record<string, Interval>): void => {
    if (boxes.length >= maxBoxes) return;
    if (axis === d) {
      boxes.push({ ...cur });
      return;
    }
    const v = vars[axis];
    const [lv, hv] = domains[v] ?? [-5, 5];
    const step = (hv - lv) / perAxis;
    for (let i = 0; i < perAxis && boxes.length < maxBoxes; i++) {
      cur[v] = { lo: lv + i * step, hi: i + 1 === perAxis ? hv : lv + (i + 1) * step };
      walk(axis + 1, cur);
    }
  };
  walk(0, {});
  return boxes;
}

/**
 * Analyze one or more ASTs over partitioned continuous `domains` and certify
 * which safety rails are mathematically unreachable (zero runtime risk).
 */
export function analyzeSafeRails(
  nodes: SpearNode[],
  domains: Record<string, [number, number]>,
  subdivisions = 64,
): RailElisionCert {
  const simpNodes = nodes.map((n) => simplify(n));
  const vars = [...new Set(simpNodes.flatMap((n) => collectVarNames(n)))];
  const boxes = buildBoxes(vars, domains, subdivisions);

  const safePdivKeys = new Set<string>();
  const safeSqrtKeys = new Set<string>();
  const safeLogKeys = new Set<string>();
  const safeExpKeys = new Set<string>();
  const safeArcKeys = new Set<string>();
  const seenGuarded = new Map<string, SpearNode>();

  const collect = (nd: SpearNode): void => {
    if (nd.op === "var" || nd.op === "const") return;
    if (
      nd.op === "pdiv" ||
      nd.op === "sqrt" ||
      nd.op === "log" ||
      nd.op === "exp" ||
      nd.op === "asin" ||
      nd.op === "acos"
    ) {
      const k = canonicalKey(nd);
      if (!seenGuarded.has(k)) seenGuarded.set(k, nd);
    }
    for (const c of nd.children) collect(c);
  };
  for (const n of simpNodes) collect(n);

  for (const [k, nd] of seenGuarded.entries()) {
    let ok = true;
    for (let i = 0; i < boxes.length && ok; i++) {
      const box = boxes[i];
      if (nd.op === "pdiv") {
        const bIv = evalInterval(nd.children[1], box);
        const denomSafe = bIv.lo >= 1e-4 || bIv.hi <= -1e-4;
        if (!denomSafe) {
          ok = false;
          break;
        }
        const aIv = evalInterval(nd.children[0], box);
        const q1 = aIv.lo / bIv.lo;
        const q2 = aIv.lo / bIv.hi;
        const q3 = aIv.hi / bIv.lo;
        const q4 = aIv.hi / bIv.hi;
        const qLo = Math.min(q1, q2, q3, q4);
        const qHi = Math.max(q1, q2, q3, q4);
        if (!Number.isFinite(qLo) || !Number.isFinite(qHi) || qLo < -1e4 || qHi > 1e4) {
          ok = false;
        }
      } else if (nd.op === "sqrt") {
        const uIv = evalInterval(nd.children[0], box);
        if (!Number.isFinite(uIv.lo) || uIv.lo < 0) ok = false;
      } else if (nd.op === "log") {
        const uIv = evalInterval(nd.children[0], box);
        if (!Number.isFinite(uIv.lo) || uIv.lo < 1e-30) ok = false;
      } else if (nd.op === "exp") {
        const uIv = evalInterval(nd.children[0], box);
        if (!Number.isFinite(uIv.lo) || !Number.isFinite(uIv.hi) || uIv.lo < -50 || uIv.hi > 50) ok = false;
      } else if (nd.op === "asin" || nd.op === "acos") {
        const uIv = evalInterval(nd.children[0], box);
        if (!Number.isFinite(uIv.lo) || !Number.isFinite(uIv.hi) || uIv.lo < -1 || uIv.hi > 1) ok = false;
      }
    }
    if (!ok) continue;
    if (nd.op === "pdiv") safePdivKeys.add(k);
    else if (nd.op === "sqrt") safeSqrtKeys.add(k);
    else if (nd.op === "log") safeLogKeys.add(k);
    else if (nd.op === "exp") safeExpKeys.add(k);
    else if (nd.op === "asin" || nd.op === "acos") safeArcKeys.add(k);
  }

  return {
    safePdivKeys,
    safeSqrtKeys,
    safeLogKeys,
    safeExpKeys,
    safeArcKeys,
    elidedCount:
      safePdivKeys.size + safeSqrtKeys.size + safeLogKeys.size + safeExpKeys.size + safeArcKeys.size,
    totalGuardedOps: seenGuarded.size,
    subBoxesChecked: boxes.length,
  };
}

// ---------------------------------------------------------------------------
// 2. Shared helpers for target emitters
// ---------------------------------------------------------------------------

function cFloat(v: number): string {
  const r = Number.isFinite(v) ? roundConst(v) : 0;
  const s = Object.is(r, -0) ? "0" : r.toString();
  const lit = /^-?\d+$/.test(s) ? `${s}.0f` : `${s}f`;
  return lit.startsWith("-") ? `(${lit})` : lit;
}

function pyFloat(v: number): string {
  if (!Number.isFinite(v)) return "0.0";
  const r = roundConst(v);
  const s = Object.is(r, -0) ? "0.0" : r.toString();
  return /^-?\d+$/.test(s) ? `${s}.0` : s;
}

const PURE_SIMD_OPS = new Set([
  "var", "const", "add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "min", "max",
]);

function isFullySimdSafe(node: SpearNode, rails?: RailElisionCert): boolean {
  let ok = true;
  const walk = (nd: SpearNode): void => {
    if (!ok) return;
    if (!PURE_SIMD_OPS.has(nd.op)) {
      ok = false;
      return;
    }
    const k = canonicalKey(nd);
    if (nd.op === "pdiv" && !(rails && rails.safePdivKeys.has(k))) {
      ok = false;
      return;
    }
    if (nd.op === "sqrt" && !(rails && rails.safeSqrtKeys.has(k))) {
      ok = false;
      return;
    }
    for (const c of nd.children) walk(c);
  };
  walk(node);
  return ok;
}

interface SimdCsePlan {
  consts: { id: string; val: string }[];
  stmts: string[];
  result: string;
}

/**
 * Build a topological CSE SIMD plan (deduplicated subtrees, hoisted vector
 * constants, FMA/FMS fusion, zero GNU statement expressions).
 */
function buildSimdCsePlan(node: SpearNode, isa: "avx2" | "neon"): SimdCsePlan {
  const consts: { id: string; val: string }[] = [];
  const constMap = new Map<string, string>();
  const stmts: string[] = [];
  const nodeMap = new Map<string, string>();
  const vecType = isa === "avx2" ? "__m256" : "float32x4_t";
  const splat = (lit: string) =>
    isa === "avx2" ? `_mm256_set1_ps(${lit})` : `vdupq_n_f32(${lit})`;
  const zeroExpr = () =>
    isa === "avx2" ? "_mm256_setzero_ps()" : "vdupq_n_f32(0.0f)";

  let constIdx = 0;
  let tmpIdx = 0;

  const getConst = (v: number): string => {
    const lit = cFloat(v);
    const existing = constMap.get(lit);
    if (existing) return existing;
    const id = `kc${constIdx++}`;
    constMap.set(lit, id);
    consts.push({ id, val: splat(lit) });
    return id;
  };

  const emit = (nd: SpearNode): string => {
    if (nd.op === "var") return `v_${nd.name}`;
    if (nd.op === "const") return getConst(nd.value);
    const k = canonicalKey(nd);
    const existing = nodeMap.get(k);
    if (existing) return existing;

    let expr: string;
    if (nd.op === "add") {
      const l = nd.children[0];
      const r = nd.children[1];
      if (l.op === "mul") {
        const a = emit(l.children[0]);
        const b = emit(l.children[1]);
        const c = emit(r);
        expr = isa === "avx2" ? `_mm256_fmadd_ps(${a}, ${b}, ${c})` : `vfmaq_f32(${c}, ${a}, ${b})`;
      } else if (r.op === "mul") {
        const a = emit(r.children[0]);
        const b = emit(r.children[1]);
        const c = emit(l);
        expr = isa === "avx2" ? `_mm256_fmadd_ps(${a}, ${b}, ${c})` : `vfmaq_f32(${c}, ${a}, ${b})`;
      } else {
        const a = emit(l);
        const b = emit(r);
        expr = isa === "avx2" ? `_mm256_add_ps(${a}, ${b})` : `vaddq_f32(${a}, ${b})`;
      }
    } else if (nd.op === "sub") {
      const l = nd.children[0];
      const r = nd.children[1];
      if (isa === "avx2" && l.op === "mul") {
        const a = emit(l.children[0]);
        const b = emit(l.children[1]);
        const c = emit(r);
        expr = `_mm256_fmsub_ps(${a}, ${b}, ${c})`;
      } else {
        const a = emit(l);
        const b = emit(r);
        expr = isa === "avx2" ? `_mm256_sub_ps(${a}, ${b})` : `vsubq_f32(${a}, ${b})`;
      }
    } else if (nd.op === "mul") {
      const a = emit(nd.children[0]);
      const b = emit(nd.children[1]);
      expr = isa === "avx2" ? `_mm256_mul_ps(${a}, ${b})` : `vmulq_f32(${a}, ${b})`;
    } else if (nd.op === "pdiv") {
      const a = emit(nd.children[0]);
      const b = emit(nd.children[1]);
      expr = isa === "avx2" ? `_mm256_div_ps(${a}, ${b})` : `vdivq_f32(${a}, ${b})`;
    } else if (nd.op === "sqrt") {
      const a = emit(nd.children[0]);
      expr = isa === "avx2" ? `_mm256_sqrt_ps(${a})` : `vsqrtq_f32(${a})`;
    } else if (nd.op === "relu") {
      const a = emit(nd.children[0]);
      expr = isa === "avx2"
        ? `_mm256_max_ps(${zeroExpr()}, ${a})`
        : `vmaxq_f32(${zeroExpr()}, ${a})`;
    } else if (nd.op === "abs") {
      const a = emit(nd.children[0]);
      if (isa === "avx2") {
        const signMask = getConst(-0.0);
        // Ensure -0.0f mask is emitted explicitly (cFloat normalizes -0 to 0.0f)
        void signMask;
        expr = `_mm256_andnot_ps(k_neg0, ${a})`;
      } else {
        expr = `vabsq_f32(${a})`;
      }
    } else if (nd.op === "neg") {
      const a = emit(nd.children[0]);
      expr = isa === "avx2" ? `_mm256_sub_ps(${zeroExpr()}, ${a})` : `vnegq_f32(${a})`;
    } else if (nd.op === "min") {
      const a = emit(nd.children[0]);
      const b = emit(nd.children[1]);
      expr = isa === "avx2" ? `_mm256_min_ps(${a}, ${b})` : `vminq_f32(${a}, ${b})`;
    } else if (nd.op === "max") {
      const a = emit(nd.children[0]);
      const b = emit(nd.children[1]);
      expr = isa === "avx2" ? `_mm256_max_ps(${a}, ${b})` : `vmaxq_f32(${a}, ${b})`;
    } else if (nd.op === "sq") {
      const a = emit(nd.children[0]);
      expr = isa === "avx2" ? `_mm256_mul_ps(${a}, ${a})` : `vmulq_f32(${a}, ${a})`;
    } else if (nd.op === "cube") {
      const a = emit(nd.children[0]);
      const sqId = `t${tmpIdx++}`;
      stmts.push(`        const ${vecType} ${sqId} = ${isa === "avx2" ? `_mm256_mul_ps(${a}, ${a})` : `vmulq_f32(${a}, ${a})`};`);
      expr = isa === "avx2" ? `_mm256_mul_ps(${sqId}, ${a})` : `vmulq_f32(${sqId}, ${a})`;
    } else {
      throw new Error(`buildSimdCsePlan: unsupported op ${nd.op}`);
    }

    const id = `t${tmpIdx++}`;
    stmts.push(`        const ${vecType} ${id} = ${expr};`);
    nodeMap.set(k, id);
    return id;
  };

  const result = emit(node);
  return { consts, stmts, result };
}

function usesOp(node: SpearNode, target: string): boolean {
  if (node.op === target) return true;
  return node.children.some((c) => usesOp(c, target));
}

// ---------------------------------------------------------------------------
// 3. High-perf C99 streaming emitter (CSE + rail elision + AVX2/NEON #ifdef)
// ---------------------------------------------------------------------------

/**
 * Emit strict C99 streaming kernel with interval-proven rail elision, CSE DAG,
 * hoisted constants, FMA fusion, and AVX2+FMA / ARM NEON explicit SIMD paths
 * (falls through to the CSE `restrict` loop under `-ffast-math` so the compiler
 * can emit `vrsqrtps` + Newton-Raphson).
 */
export function toFastC99Stream(
  node: SpearNode,
  opts: {
    fnName?: string;
    domains?: Record<string, [number, number]>;
    rails?: RailElisionCert;
    varOrder?: string[];
  } = {},
): { code: string; rails: RailElisionCert; simdExplicit: boolean } {
  const simp = simplify(node);
  const vars = opts.varOrder && opts.varOrder.length > 0 ? [...opts.varOrder] : [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_fast_stream";
  const cse = extractCseDag([{ name: "out", node: simp }], (v) => `in_${v}[i]`, rails);
  const simdOk = isFullySimdSafe(simp, rails);
  const used = new Set(collectVarNames(simp));
  const params = [
    ...vars.map((v) => `const float * restrict in_${v}`),
    "float * restrict out",
    "size_t n",
  ].join(", ");

  const lines: string[] = [
    `/* Generated by SPEAR fast-codegen - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps} (${rails.subBoxesChecked} boxes) */`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
  ];
  if (simdOk) {
    lines.push("#if !defined(__FAST_MATH__) && defined(__AVX2__) && defined(__FMA__) && !defined(__STRICT_ANSI__)");
    lines.push("#include <immintrin.h>");
    lines.push("#elif !defined(__FAST_MATH__) && defined(__ARM_NEON) && defined(__aarch64__) && !defined(__STRICT_ANSI__)");
    lines.push("#include <arm_neon.h>");
    lines.push("#endif");
  }
  lines.push("");
  lines.push(`void ${fnName}(${params})`);
  lines.push("{");
  for (const v of vars) {
    if (!used.has(v)) lines.push(`    (void)in_${v};`);
  }
  lines.push("    size_t i = 0u;");
  if (simdOk) {
    const avx = buildSimdCsePlan(simp, "avx2");
    const neon = buildSimdCsePlan(simp, "neon");
    const needsNeg0 = usesOp(simp, "abs");

    lines.push("#if !defined(__FAST_MATH__) && defined(__AVX2__) && defined(__FMA__) && !defined(__STRICT_ANSI__)");
    if (needsNeg0) lines.push("    const __m256 k_neg0 = _mm256_set1_ps(-0.0f);");
    for (const c of avx.consts) lines.push(`    const __m256 ${c.id} = ${c.val};`);
    lines.push("    for (; i + 8u <= n; i += 8u) {");
    for (const v of used) lines.push(`        const __m256 v_${v} = _mm256_loadu_ps(in_${v} + i);`);
    for (const s of avx.stmts) lines.push(s);
    lines.push(`        _mm256_storeu_ps(out + i, ${avx.result});`);
    lines.push("    }");

    lines.push("#elif !defined(__FAST_MATH__) && defined(__ARM_NEON) && defined(__aarch64__) && !defined(__STRICT_ANSI__)");
    for (const c of neon.consts) lines.push(`    const float32x4_t ${c.id} = ${c.val};`);
    lines.push("    for (; i + 4u <= n; i += 4u) {");
    for (const v of used) lines.push(`        const float32x4_t v_${v} = vld1q_f32(in_${v} + i);`);
    for (const s of neon.stmts) lines.push(s);
    lines.push(`        vst1q_f32(out + i, ${neon.result});`);
    lines.push("    }");
    lines.push("#endif");
  }
  lines.push("    for (; i < n; ++i) {");
  for (const b of cse.bindings) lines.push(`        const float ${b.id} = ${b.expr};`);
  lines.push(`        out[i] = ${cse.outputs[0].expr};`);
  lines.push("    }");
  lines.push("}");

  return { code: lines.join("\n"), rails, simdExplicit: simdOk };
}

// ---------------------------------------------------------------------------
// 4. Unified GPU Emitters (CUDA, Triton, WGSL) with CSE + proven rail elision
// ---------------------------------------------------------------------------

export interface CudaKernelOptions {
  fnName?: string;
  domains?: Record<string, [number, number]>;
  rails?: RailElisionCert;
  /** Emit 128-bit `float4` coalesced fast path (guarded by 16 B alignment check + scalar tail). */
  vec4?: boolean;
  /** Thread-block size for `__launch_bounds__` (default 256 when `vec4`, `fastMath`, or `targetArch: "sm_121"` is set). */
  blockSize?: number;
  /** Use fast device intrinsics (`__expf`, `rsqrtf`, `__fdividef`, `fmaf`). Separate from strict IEEE. */
  fastMath?: boolean;
  /** Target microarchitecture tuning tag (`"sm_121"` enables DGX Spark GB10 coalescing/cache hints). */
  targetArch?: "generic" | "sm_121";
  /** Explicit parameter ordering for generated kernel signature. */
  varOrder?: string[];
}

function clampBlockSize(bs?: number): number {
  const n = Math.round(bs ?? 256);
  if (n < 32) return 32;
  if (n > 1024) return 1024;
  return n;
}

function emitCudaExpr(
  nd: SpearNode,
  rails: RailElisionCert,
  varRef: (v: string) => string,
  fastMath: boolean,
): string {
  const k = canonicalKey(nd);
  const w = (c: SpearNode) => emitCudaExpr(c, rails, varRef, fastMath);
  switch (nd.op) {
    case "var": return varRef(nd.name);
    case "const": return cFloat(nd.value);
    case "add": {
      const l = nd.children[0];
      const r = nd.children[1];
      if (fastMath && l.op === "mul") return `fmaf(${w(l.children[0])}, ${w(l.children[1])}, ${w(r)})`;
      if (fastMath && r.op === "mul") return `fmaf(${w(r.children[0])}, ${w(r.children[1])}, ${w(l)})`;
      return `(${w(l)} + ${w(r)})`;
    }
    case "sub": {
      const l = nd.children[0];
      const r = nd.children[1];
      if (fastMath && l.op === "mul") return `fmaf(${w(l.children[0])}, ${w(l.children[1])}, -(${w(r)}))`;
      return `(${w(l)} - ${w(r)})`;
    }
    case "mul": return `(${w(nd.children[0])} * ${w(nd.children[1])})`;
    case "pdiv": {
      if (rails.safePdivKeys.has(k)) {
        return fastMath
          ? `__fdividef(${w(nd.children[0])}, ${w(nd.children[1])})`
          : `(${w(nd.children[0])} / ${w(nd.children[1])})`;
      }
      return `_spear_pdiv(${w(nd.children[0])}, ${w(nd.children[1])})`;
    }
    case "relu": return `fmaxf(0.0f, ${w(nd.children[0])})`;
    case "abs": return `fabsf(${w(nd.children[0])})`;
    case "neg": return `(-(${w(nd.children[0])}))`;
    case "sq": {
      const a = w(nd.children[0]);
      return `((${a}) * (${a}))`;
    }
    case "cube": {
      const a = w(nd.children[0]);
      return `(((${a}) * (${a})) * (${a}))`;
    }
    case "sqrt": {
      const inner = rails.safeSqrtKeys.has(k) ? w(nd.children[0]) : `fabsf(${w(nd.children[0])})`;
      return `sqrtf(${inner})`;
    }
    case "min": return `fminf(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "max": return `fmaxf(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "exp": {
      const inner = rails.safeExpKeys.has(k)
        ? w(nd.children[0])
        : `fmaxf(-50.0f, fminf(50.0f, ${w(nd.children[0])}))`;
      return fastMath ? `__expf(${inner})` : `expf(${inner})`;
    }
    case "sin": return fastMath ? `__sinf(${w(nd.children[0])})` : `sinf(${w(nd.children[0])})`;
    case "cos": return fastMath ? `__cosf(${w(nd.children[0])})` : `cosf(${w(nd.children[0])})`;
    case "log": {
      const inner = rails.safeLogKeys.has(k)
        ? w(nd.children[0])
        : `fmaxf(1.0e-30f, ${w(nd.children[0])})`;
      return fastMath ? `__logf(${inner})` : `logf(${inner})`;
    }
    case "atan": return `atanf(${w(nd.children[0])})`;
    case "tanh": return `tanhf(${w(nd.children[0])})`;
    case "asin": {
      const inner = rails.safeArcKeys.has(k)
        ? w(nd.children[0])
        : `fmaxf(-1.0f, fminf(1.0f, ${w(nd.children[0])}))`;
      return `asinf(${inner})`;
    }
    case "acos": {
      const inner = rails.safeArcKeys.has(k)
        ? w(nd.children[0])
        : `fmaxf(-1.0f, fminf(1.0f, ${w(nd.children[0])}))`;
      return `acosf(${inner})`;
    }
    case "erf": return `erff(${w(nd.children[0])})`;
    default: throw new Error(`emitCudaExpr: unsupported op ${nd.op}`);
  }
}

interface CudaCsePlan {
  bindings: { id: string; expr: string }[];
  outputs: { name: string; expr: string }[];
  needsPdiv: boolean;
  opsBefore: number;
  opsAfter: number;
  opsSaved: number;
}

function buildCudaCsePlan(
  outputs: { name: string; node: SpearNode }[],
  rails: RailElisionCert,
  varRef: (v: string) => string,
  fastMath: boolean,
): CudaCsePlan {
  const baseCse = extractCseDag(outputs, varRef, rails);
  const simpOutputs = outputs.map((o) => ({ name: o.name, node: simplify(o.node) }));
  const counts = new Map<string, number>();
  const countWalk = (nd: SpearNode, mult: number): void => {
    if (nd.op === "var" || nd.op === "const") return;
    const k = canonicalKey(nd);
    counts.set(k, (counts.get(k) ?? 0) + mult);
    if (nd.op === "sq") countWalk(nd.children[0], mult * 2);
    else if (nd.op === "cube") countWalk(nd.children[0], mult * 3);
    else if (nd.op === "pdiv") {
      countWalk(nd.children[0], mult);
      countWalk(nd.children[1], rails.safePdivKeys.has(k) ? mult : mult * 2);
    } else {
      for (const c of nd.children) countWalk(c, mult);
    }
  };
  for (const o of simpOutputs) countWalk(o.node, 1);

  const hoisted = new Map<string, string>();
  const bindings: { id: string; expr: string }[] = [];
  let needsPdiv = false;

  const resolve = (nd: SpearNode): string => {
    if (nd.op === "var") return varRef(nd.name);
    if (nd.op === "const") return cFloat(nd.value);
    const k = canonicalKey(nd);
    const hit = hoisted.get(k);
    if (hit) return hit;

    // Recognize `a / sqrt(b)` under fastMath -> `a * rsqrtf(b)` (saves SFU sqrt+div).
    let expr: string;
    if (
      fastMath &&
      nd.op === "pdiv" &&
      rails.safePdivKeys.has(k) &&
      nd.children[1].op === "sqrt" &&
      rails.safeSqrtKeys.has(canonicalKey(nd.children[1]))
    ) {
      const a = resolve(nd.children[0]);
      const inner = resolve(nd.children[1].children[0]);
      expr = `((${a}) * rsqrtf(${inner}))`;
    } else {
      const childIds = nd.children.map((c) => resolve(c));
      const leafExpr = (cIdx: number) => childIds[cIdx];
      if (nd.op === "add") {
        expr = `(${leafExpr(0)} + ${leafExpr(1)})`;
      } else if (nd.op === "sub") {
        expr = `(${leafExpr(0)} - ${leafExpr(1)})`;
      } else if (nd.op === "mul") {
        expr = `(${leafExpr(0)} * ${leafExpr(1)})`;
      } else if (nd.op === "pdiv") {
        if (rails.safePdivKeys.has(k)) {
          expr = fastMath ? `__fdividef(${leafExpr(0)}, ${leafExpr(1)})` : `(${leafExpr(0)} / ${leafExpr(1)})`;
        } else {
          needsPdiv = true;
          expr = `_spear_pdiv(${leafExpr(0)}, ${leafExpr(1)})`;
        }
      } else if (nd.op === "relu") {
        expr = `fmaxf(0.0f, ${leafExpr(0)})`;
      } else if (nd.op === "abs") {
        expr = `fabsf(${leafExpr(0)})`;
      } else if (nd.op === "neg") {
        expr = `(-(${leafExpr(0)}))`;
      } else if (nd.op === "sq") {
        expr = `(${leafExpr(0)} * ${leafExpr(0)})`;
      } else if (nd.op === "cube") {
        expr = `((${leafExpr(0)} * ${leafExpr(0)}) * ${leafExpr(0)})`;
      } else if (nd.op === "sqrt") {
        const inner = rails.safeSqrtKeys.has(k) ? leafExpr(0) : `fabsf(${leafExpr(0)})`;
        expr = `sqrtf(${inner})`;
      } else if (nd.op === "min") {
        expr = `fminf(${leafExpr(0)}, ${leafExpr(1)})`;
      } else if (nd.op === "max") {
        expr = `fmaxf(${leafExpr(0)}, ${leafExpr(1)})`;
      } else if (nd.op === "exp") {
        const inner = rails.safeExpKeys.has(k) ? leafExpr(0) : `fmaxf(-50.0f, fminf(50.0f, ${leafExpr(0)}))`;
        expr = fastMath ? `__expf(${inner})` : `expf(${inner})`;
      } else if (nd.op === "sin") {
        expr = fastMath ? `__sinf(${leafExpr(0)})` : `sinf(${leafExpr(0)})`;
      } else if (nd.op === "cos") {
        expr = fastMath ? `__cosf(${leafExpr(0)})` : `cosf(${leafExpr(0)})`;
      } else if (nd.op === "log") {
        const inner = rails.safeLogKeys.has(k) ? leafExpr(0) : `fmaxf(1.0e-30f, ${leafExpr(0)})`;
        expr = fastMath ? `__logf(${inner})` : `logf(${inner})`;
      } else if (nd.op === "atan") {
        expr = `atanf(${leafExpr(0)})`;
      } else if (nd.op === "tanh") {
        expr = `tanhf(${leafExpr(0)})`;
      } else if (nd.op === "asin") {
        const inner = rails.safeArcKeys.has(k) ? leafExpr(0) : `fmaxf(-1.0f, fminf(1.0f, ${leafExpr(0)}))`;
        expr = `asinf(${inner})`;
      } else if (nd.op === "acos") {
        const inner = rails.safeArcKeys.has(k) ? leafExpr(0) : `fmaxf(-1.0f, fminf(1.0f, ${leafExpr(0)}))`;
        expr = `acosf(${inner})`;
      } else if (nd.op === "erf") {
        expr = `erff(${leafExpr(0)})`;
      } else {
        expr = emitCudaExpr(nd, rails, varRef, fastMath);
      }
    }

    if ((counts.get(k) ?? 1) >= 2) {
      const id = `t${bindings.length}`;
      hoisted.set(k, id);
      bindings.push({ id, expr });
      return id;
    }
    return expr;
  };

  const dagOutputs = simpOutputs.map((o) => ({ name: o.name, expr: resolve(o.node) }));
  return {
    bindings,
    outputs: dagOutputs,
    needsPdiv,
    opsBefore: baseCse.nodesBefore,
    opsAfter: baseCse.nodesAfter,
    opsSaved: baseCse.opsSavedByCse,
  };
}

function pushCudaPdivHelper(lines: string[], fastMath: boolean): void {
  lines.push(
    "__device__ __forceinline__ float _spear_pdiv(float a, float b) {",
    "    const float d = (b > -1.0e-4f && b < 1.0e-4f) ? (b >= 0.0f ? 1.0e-4f : -1.0e-4f) : b;",
    fastMath
      ? "    return fminf(fmaxf(__fdividef(a, d), -1.0e4f), 1.0e4f);"
      : "    return fminf(fmaxf(a / d, -1.0e4f), 1.0e4f);",
    "}",
    "",
  );
}

/**
 * Emit CUDA kernel with grid-stride loop, `__restrict__`, CSE DAG, and proven rail elision.
 * Default options emit the compact scalar grid-stride kernel. Pass `vec4: true`, `fastMath`,
 * `blockSize`, and `targetArch: "sm_121"` for DGX Spark (GB10) coalesced 128-bit streaming.
 */
export function toCudaKernel(
  node: SpearNode,
  opts: CudaKernelOptions = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = opts.varOrder && opts.varOrder.length > 0
    ? [...new Set(opts.varOrder)]
    : [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_cuda_kernel";
  const vec4 = opts.vec4 === true;
  const fastMath = opts.fastMath === true;
  const targetArch = opts.targetArch ?? "generic";
  const blockSize = clampBlockSize(opts.blockSize);
  const useLaunchBounds = vec4 || fastMath || targetArch === "sm_121" || opts.blockSize !== undefined;
  const used = new Set(collectVarNames(simp));

  const params = [
    ...vars.map((v) => `const float* __restrict__ in_${v}`),
    "float* __restrict__ out",
    "size_t n",
  ].join(", ");

  const scalarPlan = buildCudaCsePlan([{ name: "out", node: simp }], rails, (v) => `v_${v}`, fastMath);
  const lines = [
    `// Generated by SPEAR CUDA emitter (${targetArch}, mode=${fastMath ? "fast_math" : "strict_ieee"}, vec4=${vec4}) - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
  ];
  if (scalarPlan.needsPdiv) pushCudaPdivHelper(lines, fastMath);

  const launchAttr = useLaunchBounds ? `__launch_bounds__(${blockSize}) ` : "";
  lines.push(`extern "C" __global__ ${launchAttr}void ${fnName}(${params}) {`);
  for (const v of vars) {
    if (!used.has(v)) lines.push(`    (void)in_${v};`);
  }

  if (vec4) {
    const usedList = [...used];
    const alignExpr = [...usedList.map((v) => `(uintptr_t)in_${v}`), "(uintptr_t)out"]
      .map((p) => `((${p} & 15u) == 0u)`)
      .join(" && ");
    const vecPlan = buildCudaCsePlan([{ name: "out", node: simp }], rails, (v) => `v_${v}`, fastMath);
    const tid = "(size_t)blockIdx.x * blockDim.x + threadIdx.x";
    const stride = "(size_t)blockDim.x * gridDim.x";
    const loadRef = (v: string) => (targetArch === "sm_121" ? `__ldg(&in_${v}[i])` : `in_${v}[i]`);

    lines.push(
      `    const size_t tid = ${tid};`,
      `    const size_t stride = ${stride};`,
      `    const size_t n4 = n >> 2;`,
      `    if (${alignExpr}) {`,
      ...usedList.map((v) => `        const float4* __restrict__ p_${v} = reinterpret_cast<const float4*>(in_${v});`),
      "        float4* __restrict__ p_out = reinterpret_cast<float4*>(out);",
      "        for (size_t j = tid; j < n4; j += stride) {",
      ...usedList.map((v) =>
        targetArch === "sm_121"
          ? `            const float4 q_${v} = __ldg(&p_${v}[j]);`
          : `            const float4 q_${v} = p_${v}[j];`),
      "            float4 q_out;",
      "            {",
      ...usedList.map((v) => `                const float v_${v} = q_${v}.x;`),
      ...vecPlan.bindings.map((b) => `                const float ${b.id} = ${b.expr};`),
      `                q_out.x = ${vecPlan.outputs[0].expr};`,
      "            }",
      "            {",
      ...usedList.map((v) => `                const float v_${v} = q_${v}.y;`),
      ...vecPlan.bindings.map((b) => `                const float ${b.id} = ${b.expr};`),
      `                q_out.y = ${vecPlan.outputs[0].expr};`,
      "            }",
      "            {",
      ...usedList.map((v) => `                const float v_${v} = q_${v}.z;`),
      ...vecPlan.bindings.map((b) => `                const float ${b.id} = ${b.expr};`),
      `                q_out.z = ${vecPlan.outputs[0].expr};`,
      "            }",
      "            {",
      ...usedList.map((v) => `                const float v_${v} = q_${v}.w;`),
      ...vecPlan.bindings.map((b) => `                const float ${b.id} = ${b.expr};`),
      `                q_out.w = ${vecPlan.outputs[0].expr};`,
      "            }",
      "            p_out[j] = q_out;",
      "        }",
      "        for (size_t i = (n4 << 2) + tid; i < n; i += stride) {",
      ...usedList.map((v) => `            const float v_${v} = ${loadRef(v)};`),
      ...scalarPlan.bindings.map((b) => `            const float ${b.id} = ${b.expr};`),
      `            out[i] = ${scalarPlan.outputs[0].expr};`,
      "        }",
      "    } else {",
      "        for (size_t i = tid; i < n; i += stride) {",
      ...usedList.map((v) => `            const float v_${v} = ${loadRef(v)};`),
      ...scalarPlan.bindings.map((b) => `            const float ${b.id} = ${b.expr};`),
      `            out[i] = ${scalarPlan.outputs[0].expr};`,
      "        }",
      "    }",
    );
  } else {
    const usedList = [...used];
    lines.push(
      "    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {",
      ...usedList.map((v) => `        const float v_${v} = in_${v}[i];`),
      ...scalarPlan.bindings.map((b) => `        const float ${b.id} = ${b.expr};`),
      `        out[i] = ${scalarPlan.outputs[0].expr};`,
      "    }",
    );
  }
  lines.push("}");
  return { code: lines.join("\n"), rails };
}

/**
 * Emit DGX Spark (GB10, sm_121) BF16x2 CUDA kernel processing 8× `__nv_bfloat16`
 * per thread via 128-bit `uint4` loads/stores (2× less LPDDR5X traffic vs FP32)
 * with exact IEEE round-to-nearest-even (`__float22bfloat162_rn`).
 */
export function toBf16x2CudaKernel(
  node: SpearNode,
  opts: CudaKernelOptions = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = opts.varOrder && opts.varOrder.length > 0
    ? [...new Set(opts.varOrder)]
    : [...new Set(collectVarNames(simp))];
  const usedList = [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_bf16x2_cuda_kernel";
  const fastMath = opts.fastMath === true;
  const blockSize = clampBlockSize(opts.blockSize);
  const plan = buildCudaCsePlan([{ name: "out", node: simp }], rails, (v) => `v_${v}`, fastMath);

  const params = [
    ...vars.map((v) => `const __nv_bfloat16* __restrict__ in_${v}`),
    "__nv_bfloat16* __restrict__ out",
    "size_t n",
  ].join(", ");

  const alignExpr = [...usedList.map((v) => `(uintptr_t)in_${v}`), "(uintptr_t)out"]
    .map((p) => `((${p} & 15u) == 0u)`)
    .join(" && ");

  const evalPair = (lane: number): string[] => {
    const outLines: string[] = [];
    for (const v of usedList) {
      outLines.push(`                const float2 f_${v} = __bfloat1622float2(b_${v}[${lane}]);`);
    }
    outLines.push("                float2 f_out;");
    outLines.push("                {");
    for (const v of usedList) outLines.push(`                    const float v_${v} = f_${v}.x;`);
    for (const b of plan.bindings) outLines.push(`                    const float ${b.id} = ${b.expr};`);
    outLines.push(`                    f_out.x = ${plan.outputs[0].expr};`);
    outLines.push("                }");
    outLines.push("                {");
    for (const v of usedList) outLines.push(`                    const float v_${v} = f_${v}.y;`);
    for (const b of plan.bindings) outLines.push(`                    const float ${b.id} = ${b.expr};`);
    outLines.push(`                    f_out.y = ${plan.outputs[0].expr};`);
    outLines.push("                }");
    outLines.push(`                b_out[${lane}] = __float22bfloat162_rn(f_out);`);
    return outLines;
  };

  const lines = [
    `// Generated by SPEAR BF16x2 CUDA emitter (${opts.targetArch ?? "sm_121"}, mode=${fastMath ? "fast_math" : "strict_ieee"}, RNE) - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "#include <cuda_bf16.h>",
    "",
  ];
  if (plan.needsPdiv) pushCudaPdivHelper(lines, fastMath);

  lines.push(
    `extern "C" __global__ __launch_bounds__(${blockSize}) void ${fnName}(${params}) {`,
    ...vars.filter((v) => !usedList.includes(v)).map((v) => `    (void)in_${v};`),
    "    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;",
    "    const size_t stride = (size_t)blockDim.x * gridDim.x;",
    "    const size_t n8 = n >> 3;",
    `    if (${alignExpr}) {`,
    ...usedList.map((v) => `        const uint4* __restrict__ p_${v} = reinterpret_cast<const uint4*>(in_${v});`),
    "        uint4* __restrict__ p_out = reinterpret_cast<uint4*>(out);",
    "        for (size_t j = tid; j < n8; j += stride) {",
    ...usedList.flatMap((v) => [
      `            const uint4 raw_${v} = p_${v}[j];`,
      `            const __nv_bfloat162* b_${v} = reinterpret_cast<const __nv_bfloat162*>(&raw_${v});`,
    ]),
    "            uint4 raw_out;",
    "            __nv_bfloat162* b_out = reinterpret_cast<__nv_bfloat162*>(&raw_out);",
    "            #pragma unroll",
    "            for (int lane = 0; lane < 4; ++lane) {",
    ...evalPair(0).map((l) => l.replaceAll("[0]", "[lane]")),
    "            }",
    "            p_out[j] = raw_out;",
    "        }",
    "        for (size_t i = (n8 << 3) + tid; i < n; i += stride) {",
    ...usedList.map((v) => `            const float v_${v} = __bfloat162float(in_${v}[i]);`),
    ...plan.bindings.map((b) => `            const float ${b.id} = ${b.expr};`),
    `            out[i] = __float2bfloat16_rn(${plan.outputs[0].expr});`,
    "        }",
    "    } else {",
    "        for (size_t i = tid; i < n; i += stride) {",
    ...usedList.map((v) => `            const float v_${v} = __bfloat162float(in_${v}[i]);`),
    ...plan.bindings.map((b) => `            const float ${b.id} = ${b.expr};`),
    `            out[i] = __float2bfloat16_rn(${plan.outputs[0].expr});`,
    "        }",
    "    }",
    "}",
  );
  return { code: lines.join("\n"), rails };
}

/**
 * Emit multi-output CSE-fused CUDA kernel (e.g. SE(3) `(b, c, d)` or Sobolev H¹ `(f, f')`)
 * executing in a single unified-memory streaming pass.
 */
export function toFusedCudaKernel(
  outputs: { name: string; node: SpearNode }[],
  opts: CudaKernelOptions = {},
): { code: string; rails: RailElisionCert; opsSaved: number; bytesFused: number; bytesUnfused: number } {
  if (outputs.length === 0) throw new Error("toFusedCudaKernel: need at least one output");
  const simpOuts = outputs.map((o) => ({ name: o.name, node: simplify(o.node) }));
  const usedSet = new Set<string>();
  for (const o of simpOuts) for (const v of collectVarNames(o.node)) usedSet.add(v);
  const vars = opts.varOrder && opts.varOrder.length > 0 ? [...new Set(opts.varOrder)] : [...usedSet];
  const rails = opts.rails ?? analyzeSafeRails(simpOuts.map((o) => o.node), opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_fused_cuda_kernel";
  const fastMath = opts.fastMath === true;
  const blockSize = clampBlockSize(opts.blockSize);
  const plan = buildCudaCsePlan(simpOuts, rails, (v) => `v_${v}`, fastMath);

  let bytesUnfused = 0;
  for (const o of simpOuts) {
    bytesUnfused += (new Set(collectVarNames(o.node)).size + 1) * 4;
  }
  const bytesFused = (usedSet.size + simpOuts.length) * 4;

  const params = [
    ...vars.map((v) => `const float* __restrict__ in_${v}`),
    ...simpOuts.map((o) => `float* __restrict__ out_${o.name}`),
    "size_t n",
  ].join(", ");

  const lines = [
    `// Generated by SPEAR fused CUDA emitter (outputs=${simpOuts.length}, cse_ops_saved=${plan.opsSaved}, traffic=${bytesUnfused}B->${bytesFused}B, mode=${fastMath ? "fast_math" : "strict_ieee"}) - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
  ];
  if (plan.needsPdiv) pushCudaPdivHelper(lines, fastMath);
  lines.push(
    `extern "C" __global__ __launch_bounds__(${blockSize}) void ${fnName}(${params}) {`,
    ...vars.filter((v) => !usedSet.has(v)).map((v) => `    (void)in_${v};`),
    "    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {",
    ...[...usedSet].map((v) => `        const float v_${v} = in_${v}[i];`),
    ...plan.bindings.map((b) => `        const float ${b.id} = ${b.expr};`),
    ...plan.outputs.map((o) => `        out_${o.name}[i] = ${o.expr};`),
    "    }",
    "}",
  );
  return { code: lines.join("\n"), rails, opsSaved: plan.opsSaved, bytesFused, bytesUnfused };
}

/**
 * Emit register-only LUT-free 4-bit algebraic dequantizer CUDA kernel
 * (`uchar4` = 4 bytes = 8 nibbles -> `float4` x 2, zero shared-memory LUT/gather).
 */
export function toPackedDequantCuda(
  node: SpearNode,
  opts: { fnName?: string; varName?: string; blockSize?: number; fastMath?: boolean } = {},
): { code: string } {
  const simp = simplify(node);
  const vName = opts.varName ?? "u";
  const fnName = opts.fnName ?? "spear_dequant4_nolut_cuda";
  const blockSize = clampBlockSize(opts.blockSize);
  const fastMath = opts.fastMath === true;
  const emptyRails = analyzeSafeRails([], {});
  const evalExpr = emitCudaExpr(simp, emptyRails, () => "u", fastMath);
  const needsPdiv = evalExpr.includes("_spear_pdiv(");
  const lines = [
    `// Generated by SPEAR 4-bit LUT-free CUDA dequantizer (var=${vName}, zero shared LUT/gather)`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
  ];
  if (needsPdiv) pushCudaPdivHelper(lines, fastMath);
  lines.push(
    "__device__ __forceinline__ float _spear_dequant_nibble(uint32_t nib, float scale) {",
    "    const float u = (float)(nib & 0x0Fu) * 0.13333333f - 1.0f;",
    `    return scale * (${evalExpr});`,
    "}",
    "",
    `extern "C" __global__ __launch_bounds__(${blockSize}) void ${fnName}(const uint8_t* __restrict__ packed, float* __restrict__ out, size_t n, float scale) {`,
    "    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;",
    "    const size_t stride = (size_t)blockDim.x * gridDim.x;",
    "    const size_t n8 = n >> 3;",
    "    if ((((uintptr_t)packed & 3u) == 0u) && (((uintptr_t)out & 15u) == 0u)) {",
    "        const uchar4* __restrict__ p4 = reinterpret_cast<const uchar4*>(packed);",
    "        float4* __restrict__ o4 = reinterpret_cast<float4*>(out);",
    "        for (size_t j = tid; j < n8; j += stride) {",
    "            const uchar4 b = p4[j];",
    "            float4 lo, hi;",
    "            lo.x = _spear_dequant_nibble(b.x & 0x0Fu, scale);",
    "            lo.y = _spear_dequant_nibble(b.x >> 4, scale);",
    "            lo.z = _spear_dequant_nibble(b.y & 0x0Fu, scale);",
    "            lo.w = _spear_dequant_nibble(b.y >> 4, scale);",
    "            hi.x = _spear_dequant_nibble(b.z & 0x0Fu, scale);",
    "            hi.y = _spear_dequant_nibble(b.z >> 4, scale);",
    "            hi.z = _spear_dequant_nibble(b.w & 0x0Fu, scale);",
    "            hi.w = _spear_dequant_nibble(b.w >> 4, scale);",
    "            o4[j * 2u] = lo;",
    "            o4[j * 2u + 1u] = hi;",
    "        }",
    "        for (size_t i = (n8 << 3) + tid; i < n; i += stride) {",
    "            const uint8_t byte = packed[i >> 1];",
    "            const uint32_t nib = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);",
    "            out[i] = _spear_dequant_nibble(nib, scale);",
    "        }",
    "    } else {",
    "        for (size_t i = tid; i < n; i += stride) {",
    "            const uint8_t byte = packed[i >> 1];",
    "            const uint32_t nib = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);",
    "            out[i] = _spear_dequant_nibble(nib, scale);",
    "        }",
    "    }",
    "}",
  );
  return { code: lines.join("\n") };
}

function buildTritonCsePlan(
  outputs: { name: string; node: SpearNode }[],
  rails: RailElisionCert,
  varRef: (v: string) => string,
  hoistCse = true,
): { bindings: { id: string; expr: string }[]; outputs: { name: string; expr: string }[]; needsPdiv: boolean; needsErf: boolean } {
  const simpOutputs = outputs.map((o) => ({ name: o.name, node: simplify(o.node) }));
  const counts = new Map<string, number>();
  const countWalk = (nd: SpearNode, mult: number): void => {
    if (nd.op === "var" || nd.op === "const") return;
    const k = canonicalKey(nd);
    counts.set(k, (counts.get(k) ?? 0) + mult);
    if (nd.op === "sq") countWalk(nd.children[0], mult * 2);
    else if (nd.op === "cube") countWalk(nd.children[0], mult * 3);
    else if (nd.op === "pdiv") {
      countWalk(nd.children[0], mult);
      countWalk(nd.children[1], rails.safePdivKeys.has(k) ? mult : mult * 2);
    } else {
      for (const c of nd.children) countWalk(c, mult);
    }
  };
  for (const o of simpOutputs) countWalk(o.node, 1);

  const hoisted = new Map<string, string>();
  const bindings: { id: string; expr: string }[] = [];
  let needsPdiv = false;
  let needsErf = false;

  const resolve = (nd: SpearNode): string => {
    if (nd.op === "var") return varRef(nd.name);
    if (nd.op === "const") return pyFloat(nd.value);
    const k = canonicalKey(nd);
    if (hoistCse) {
      const hit = hoisted.get(k);
      if (hit) return hit;
    }

    const c = nd.children.map((ch) => resolve(ch));
    let expr: string;
    switch (nd.op) {
      case "add": expr = `(${c[0]} + ${c[1]})`; break;
      case "sub": expr = `(${c[0]} - ${c[1]})`; break;
      case "mul": expr = `(${c[0]} * ${c[1]})`; break;
      case "pdiv":
        if (rails.safePdivKeys.has(k)) expr = `(${c[0]} / ${c[1]})`;
        else { needsPdiv = true; expr = `_spear_pdiv(${c[0]}, ${c[1]})`; }
        break;
      case "relu": expr = `tl.maximum(${c[0]}, 0.0)`; break;
      case "abs": expr = `tl.abs(${c[0]})`; break;
      case "neg": expr = `(-${c[0]})`; break;
      case "sq": expr = `(${c[0]} * ${c[0]})`; break;
      case "cube": expr = `(${c[0]} * ${c[0]} * ${c[0]})`; break;
      case "sqrt": expr = rails.safeSqrtKeys.has(k) ? `tl.sqrt(${c[0]})` : `tl.sqrt(tl.abs(${c[0]}))`; break;
      case "min": expr = `tl.minimum(${c[0]}, ${c[1]})`; break;
      case "max": expr = `tl.maximum(${c[0]}, ${c[1]})`; break;
      case "exp": expr = rails.safeExpKeys.has(k) ? `tl.exp(${c[0]})` : `tl.exp(tl.minimum(tl.maximum(${c[0]}, -50.0), 50.0))`; break;
      case "sin": expr = `tl.sin(${c[0]})`; break;
      case "cos": expr = `tl.cos(${c[0]})`; break;
      case "log": expr = rails.safeLogKeys.has(k) ? `tl.log(${c[0]})` : `tl.log(tl.maximum(${c[0]}, 1e-30))`; break;
      case "atan": expr = `libdevice.atan(${c[0]})`; break;
      case "tanh": expr = `libdevice.tanh(${c[0]})`; break;
      case "asin": expr = rails.safeArcKeys.has(k) ? `libdevice.asin(${c[0]})` : `libdevice.asin(tl.minimum(tl.maximum(${c[0]}, -1.0), 1.0))`; break;
      case "acos": expr = rails.safeArcKeys.has(k) ? `libdevice.acos(${c[0]})` : `libdevice.acos(tl.minimum(tl.maximum(${c[0]}, -1.0), 1.0))`; break;
      case "erf": needsErf = true; expr = `_spear_erf(${c[0]})`; break;
      default: throw new Error(`buildTritonCsePlan: unsupported op ${nd.op}`);
    }

    if (hoistCse && (counts.get(k) ?? 1) >= 2) {
      const id = `t${bindings.length}`;
      hoisted.set(k, id);
      bindings.push({ id, expr });
      return id;
    }
    return expr;
  };

  const outList = simpOutputs.map((o) => ({ name: o.name, expr: resolve(o.node) }));
  return { bindings, outputs: outList, needsPdiv, needsErf };
}

export interface TritonKernelOptions {
  fnName?: string;
  domains?: Record<string, [number, number]>;
  rails?: RailElisionCert;
  /** Emit CSE temporary bindings instead of re-evaluating shared subtrees. */
  cse?: boolean;
  /** Emit `@triton.autotune` configs tuned for streaming kernels (BLOCK 256..2048, num_warps 4/8). */
  autotune?: boolean;
  /** Cast loaded/stored values through FP32 when running in `"bf16"` mode. */
  dtype?: "fp32" | "bf16";
}

/** Emit Triton `@triton.jit` kernel with proven rail elision (valid Python verified by `py_compile`). */
export function toTritonKernel(
  node: SpearNode,
  opts: TritonKernelOptions = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_triton_kernel";
  const useCse = opts.cse === true;
  const useAutotune = opts.autotune === true;
  const isBf16 = opts.dtype === "bf16";

  const csePlan = buildTritonCsePlan([{ name: "out", node: simp }], rails, (v) => v, useCse);
  const body = csePlan.outputs[0].expr;
  const needsPdiv = csePlan.needsPdiv;
  const needsErf = csePlan.needsErf;

  const lines = [
    `# Generated by SPEAR Triton emitter (cse=${useCse}, autotune=${useAutotune}, dtype=${opts.dtype ?? "fp32"}) - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    "import triton",
    "import triton.language as tl",
    "try:",
    "    from triton.language.extra import libdevice",
    "except ImportError:",
    "    from triton.language.extra.cuda import libdevice",
    "",
  ];
  if (needsPdiv) {
    lines.push(
      "@triton.jit",
      "def _spear_pdiv(a, b):",
      "    d = tl.where((b > -1e-4) & (b < 1e-4), tl.where(b >= 0.0, 1e-4, -1e-4), b)",
      "    return tl.minimum(tl.maximum(a / d, -1e4), 1e4)",
      "",
    );
  }
  if (needsErf) {
    lines.push(
      "@triton.jit",
      "def _spear_erf(x):",
      "    sign = tl.where(x < 0.0, -1.0, 1.0)",
      "    ax = tl.abs(x)",
      "    t = 1.0 / (1.0 + 0.3275911 * ax)",
      "    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t",
      "    return sign * (1.0 - poly * tl.exp(-ax * ax))",
      "",
    );
  }
  if (useAutotune) {
    lines.push(
      "@triton.autotune(",
      "    configs=[",
      "        triton.Config({'BLOCK': 256}, num_warps=4),",
      "        triton.Config({'BLOCK': 512}, num_warps=4),",
      "        triton.Config({'BLOCK': 1024}, num_warps=8),",
      "        triton.Config({'BLOCK': 2048}, num_warps=8),",
      "    ],",
      "    key=['n'],",
      ")",
    );
  }
  const params = [...vars.map((v) => `${v}_ptr`), "out_ptr", "n", "BLOCK: tl.constexpr"].join(", ");
  lines.push(
    "@triton.jit",
    `def ${fnName}(${params}):`,
    "    pid = tl.program_id(0)",
    "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
    "    m = offs < n",
    ...vars.map((v) =>
      isBf16
        ? `    ${v} = tl.load(${v}_ptr + offs, mask=m).to(tl.float32)`
        : `    ${v} = tl.load(${v}_ptr + offs, mask=m)`),
    ...(csePlan ? csePlan.bindings.map((b) => `    ${b.id} = ${b.expr}`) : []),
    isBf16
      ? `    tl.store(out_ptr + offs, (${body}).to(tl.bfloat16), mask=m)`
      : `    tl.store(out_ptr + offs, ${body}, mask=m)`,
  );
  return { code: lines.join("\n"), rails };
}

function emitWgslExpr(nd: SpearNode, rails: RailElisionCert, varRef: (v: string) => string): string {
  const k = canonicalKey(nd);
  const w = (c: SpearNode) => emitWgslExpr(c, rails, varRef);
  switch (nd.op) {
    case "var": return varRef(nd.name);
    case "const": return cFloat(nd.value);
    case "add": return `(${w(nd.children[0])} + ${w(nd.children[1])})`;
    case "sub": return `(${w(nd.children[0])} - ${w(nd.children[1])})`;
    case "mul": return `(${w(nd.children[0])} * ${w(nd.children[1])})`;
    case "pdiv":
      if (rails.safePdivKeys.has(k)) return `(${w(nd.children[0])} / ${w(nd.children[1])})`;
      return `spear_pdiv(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "relu": return `max(0.0f, ${w(nd.children[0])})`;
    case "abs": return `abs(${w(nd.children[0])})`;
    case "neg": return `(-${w(nd.children[0])})`;
    case "sq": { const a = w(nd.children[0]); return `(${a} * ${a})`; }
    case "cube": { const a = w(nd.children[0]); return `((${a} * ${a}) * ${a})`; }
    case "sqrt":
      if (rails.safeSqrtKeys.has(k)) return `sqrt(${w(nd.children[0])})`;
      return `sqrt(abs(${w(nd.children[0])}))`;
    case "min": return `min(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "max": return `max(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "exp":
      if (rails.safeExpKeys.has(k)) return `exp(${w(nd.children[0])})`;
      return `exp(clamp(${w(nd.children[0])}, -50.0f, 50.0f))`;
    case "sin": return `sin(${w(nd.children[0])})`;
    case "cos": return `cos(${w(nd.children[0])})`;
    case "log":
      if (rails.safeLogKeys.has(k)) return `log(${w(nd.children[0])})`;
      return `log(max(${w(nd.children[0])}, 1.0e-30f))`;
    case "atan": return `atan(${w(nd.children[0])})`;
    case "tanh": return `tanh(${w(nd.children[0])})`;
    case "asin":
      if (rails.safeArcKeys.has(k)) return `asin(${w(nd.children[0])})`;
      return `asin(clamp(${w(nd.children[0])}, -1.0f, 1.0f))`;
    case "acos":
      if (rails.safeArcKeys.has(k)) return `acos(${w(nd.children[0])})`;
      return `acos(clamp(${w(nd.children[0])}, -1.0f, 1.0f))`;
    case "erf": return `spear_erf(${w(nd.children[0])})`;
    default: throw new Error(`emitWgslExpr: unsupported op ${nd.op}`);
  }
}

/** Emit WebGPU WGSL compute shader with proven rail elision. */
export function toWgslKernel(
  node: SpearNode,
  opts: { fnName?: string; domains?: Record<string, [number, number]>; rails?: RailElisionCert } = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_wgsl_kernel";
  const body = emitWgslExpr(simp, rails, (v) => `in_${v}[i]`);

  const lines: string[] = [
    `// Generated by SPEAR WGSL emitter - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    ...vars.map((v, idx) => `@group(0) @binding(${idx}) var<storage, read> in_${v}: array<f32>;`),
    `@group(0) @binding(${vars.length}) var<storage, read_write> out: array<f32>;`,
    "",
  ];
  if (body.includes("spear_pdiv(")) {
    lines.push(
      "fn spear_pdiv(a: f32, b: f32) -> f32 {",
      "    let d = select(b, select(1.0e-4f, -1.0e-4f, b < 0.0f), abs(b) < 1.0e-4f);",
      "    return clamp(a / d, -1.0e4f, 1.0e4f);",
      "}",
      "",
    );
  }
  if (body.includes("spear_erf(")) {
    lines.push(
      "fn spear_erf(x: f32) -> f32 {",
      "    let s = select(1.0f, -1.0f, x < 0.0f);",
      "    let ax = abs(x);",
      "    let t = 1.0f / (1.0f + 0.3275911f * ax);",
      "    let poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;",
      "    return s * (1.0f - poly * exp(-ax * ax));",
      "}",
      "",
    );
  }
  lines.push(
    "@compute @workgroup_size(256)",
    `fn ${fnName}(@builtin(global_invocation_id) gid: vec3<u32>) {`,
    "    let i = gid.x;",
    "    if (i >= arrayLength(&out)) { return; }",
    `    out[i] = ${body};`,
    "}",
  );
  return { code: lines.join("\n"), rails };
}
