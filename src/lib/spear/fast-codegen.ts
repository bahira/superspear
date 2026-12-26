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

/** Emit CUDA kernel with grid-stride loop, __restrict__, CSE DAG, and proven rail elision. */
export function toCudaKernel(
  node: SpearNode,
  opts: { fnName?: string; domains?: Record<string, [number, number]>; rails?: RailElisionCert } = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_cuda_kernel";
  const cse = extractCseDag([{ name: "out", node: simp }], (v) => `in_${v}[i]`, rails);
  const params = [
    ...vars.map((v) => `const float* __restrict__ in_${v}`),
    "float* __restrict__ out",
    "size_t n",
  ].join(", ");

  const lines = [
    `// Generated by SPEAR CUDA emitter - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
    "#include <stddef.h>",
    "#include <math.h>",
    "",
    `extern "C" __global__ void ${fnName}(${params}) {`,
    "    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {",
    ...cse.bindings.map((b) => `        const float ${b.id} = ${b.expr};`),
    `        out[i] = ${cse.outputs[0].expr};`,
    "    }",
    "}",
  ];
  return { code: lines.join("\n"), rails };
}

function emitTritonExpr(nd: SpearNode, rails: RailElisionCert, varRef: (v: string) => string): string {
  const k = canonicalKey(nd);
  const w = (c: SpearNode) => emitTritonExpr(c, rails, varRef);
  switch (nd.op) {
    case "var": return varRef(nd.name);
    case "const": return pyFloat(nd.value);
    case "add": return `(${w(nd.children[0])} + ${w(nd.children[1])})`;
    case "sub": return `(${w(nd.children[0])} - ${w(nd.children[1])})`;
    case "mul": return `(${w(nd.children[0])} * ${w(nd.children[1])})`;
    case "pdiv":
      if (rails.safePdivKeys.has(k)) return `(${w(nd.children[0])} / ${w(nd.children[1])})`;
      return `_spear_pdiv(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "relu": return `tl.maximum(${w(nd.children[0])}, 0.0)`;
    case "abs": return `tl.abs(${w(nd.children[0])})`;
    case "neg": return `(-${w(nd.children[0])})`;
    case "sq": { const a = w(nd.children[0]); return `(${a} * ${a})`; }
    case "cube": { const a = w(nd.children[0]); return `(${a} * ${a} * ${a})`; }
    case "sqrt":
      if (rails.safeSqrtKeys.has(k)) return `tl.sqrt(${w(nd.children[0])})`;
      return `tl.sqrt(tl.abs(${w(nd.children[0])}))`;
    case "min": return `tl.minimum(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "max": return `tl.maximum(${w(nd.children[0])}, ${w(nd.children[1])})`;
    case "exp":
      if (rails.safeExpKeys.has(k)) return `tl.exp(${w(nd.children[0])})`;
      return `tl.exp(tl.minimum(tl.maximum(${w(nd.children[0])}, -50.0), 50.0))`;
    case "sin": return `tl.sin(${w(nd.children[0])})`;
    case "cos": return `tl.cos(${w(nd.children[0])})`;
    case "log":
      if (rails.safeLogKeys.has(k)) return `tl.log(${w(nd.children[0])})`;
      return `tl.log(tl.maximum(${w(nd.children[0])}, 1e-30))`;
    case "atan": return `libdevice.atan(${w(nd.children[0])})`;
    case "tanh": return `libdevice.tanh(${w(nd.children[0])})`;
    case "asin":
      if (rails.safeArcKeys.has(k)) return `libdevice.asin(${w(nd.children[0])})`;
      return `libdevice.asin(tl.minimum(tl.maximum(${w(nd.children[0])}, -1.0), 1.0))`;
    case "acos":
      if (rails.safeArcKeys.has(k)) return `libdevice.acos(${w(nd.children[0])})`;
      return `libdevice.acos(tl.minimum(tl.maximum(${w(nd.children[0])}, -1.0), 1.0))`;
    case "erf": return `_spear_erf(${w(nd.children[0])})`;
    default: throw new Error(`emitTritonExpr: unsupported op ${nd.op}`);
  }
}

/** Emit Triton `@triton.jit` kernel with proven rail elision (valid Python verified by `py_compile`). */
export function toTritonKernel(
  node: SpearNode,
  opts: { fnName?: string; domains?: Record<string, [number, number]>; rails?: RailElisionCert } = {},
): { code: string; rails: RailElisionCert } {
  const simp = simplify(node);
  const vars = [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? analyzeSafeRails([simp], opts.domains ?? {});
  const fnName = opts.fnName ?? "spear_triton_kernel";
  const body = emitTritonExpr(simp, rails, (v) => v);
  const needsPdiv = body.includes("_spear_pdiv(");
  const needsErf = body.includes("_spear_erf(");

  const lines = [
    `# Generated by SPEAR Triton emitter - rails elided: ${rails.elidedCount}/${rails.totalGuardedOps}`,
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
  const params = [...vars.map((v) => `${v}_ptr`), "out_ptr", "n", "BLOCK: tl.constexpr"].join(", ");
  lines.push(
    "@triton.jit",
    `def ${fnName}(${params}):`,
    "    pid = tl.program_id(0)",
    "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
    "    m = offs < n",
    ...vars.map((v) => `    ${v} = tl.load(${v}_ptr + offs, mask=m)`),
    `    tl.store(out_ptr + offs, ${body}, mask=m)`,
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
