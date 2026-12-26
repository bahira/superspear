// Issue #21: the 8 LLM fast slots + silu.pw8 must survive the C99 exporter's
// AVX2+FMA path and agree with the scalar path and with the JS evaluator.
//
// The XENO benchmark hand-wrote these AVX2 kernels; here they go through the
// generic emitter (src/lib/spear/fast-codegen.ts) instead, so the check is:
//   1. toFastC99Stream emits the explicit SIMD path (simdExplicit === true),
//   2. compiled with -mavx2 -mfma the AVX2 intrinsics are really active
//      (preprocessed source check - the guard excludes __STRICT_ANSI__),
//   3. AVX2 output == scalar output (max abs diff),
//   4. both agree with the JS evaluator on the same grid.
//
// Usage: npx tsx scripts/test-fast-avx2-suite.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { collectVarNames, evaluateScalar, makeNode, parseFormula, type SpearNode } from "../src/lib/spear/engine";
import { toFastC99Stream } from "../src/lib/spear/fast-codegen";
import { loadLedger } from "../src/lib/spear/ledger";

const N = 64;
const SLOTS = ["silu", "gelu", "sigmoid", "softplus", "mish", "tanh_sat", "temperature_softmax", "logsumexp2"];

// silu.pw8: branchless 9-knot hat on [-4,4] + linear tail x>4, weights
// xk/(1+exp(-xk)). Same kernel the XENO AVX2 benchmark hand-wrote.
function pw8Tree(): SpearNode {
  const x = makeNode("var", { name: "x" });
  const C = (value: number) => makeNode("const", { value });
  const clamped = makeNode("max", { children: [C(-4), makeNode("min", { children: [x, C(4)] })] });
  let acc: SpearNode = makeNode("max", { children: [C(0), makeNode("sub", { children: [x, C(4)] })] });
  for (let k = 0; k < 9; k++) {
    const xk = k - 4;
    const w = xk / (1 + Math.exp(-xk));
    const dist = makeNode("abs", { children: [makeNode("sub", { children: [clamped, C(xk)] })] });
    const hat = makeNode("max", { children: [C(0), makeNode("sub", { children: [C(1), dist] })] });
    acc = makeNode("add", { children: [acc, makeNode("mul", { children: [C(w), hat] })] });
  }
  return acc;
}

const ledger = loadLedger();
const cases: { name: string; tree: SpearNode }[] = SLOTS.map((id) => {
  const entry = ledger[id] as { fast?: { formula?: string } } | undefined;
  assert(entry?.fast?.formula, `${id}: no fast slot in the ledger`);
  return { name: id, tree: parseFormula(entry.fast.formula) };
});
cases.push({ name: "silu.pw8", tree: pw8Tree() });

const gridJs = (i: number, vi: number, ranges: [number, number][]): number => {
  const [lo, hi] = ranges[vi] ?? [-6, 6];
  return lo + ((hi - lo) * ((i + vi * 7) % N)) / (N - 1);
};

function harness(fn: string, vars: string[], ranges: [number, number][]): string {
  const cLit = (v: number) => (Number.isInteger(v) ? `${v}.0f` : `${v}f`);
  const decls = vars.map((v) => `  float in_${v}[${N}];`).join("\n");
  const fills = vars.map((v, vi) => {
    const [lo, hi] = ranges[vi] ?? [-6, 6];
    return `  for (int i = 0; i < ${N}; i++) in_${v}[i] = ${cLit(lo)} + ${cLit(hi - lo)} * (float)((i + ${vi * 7}) % ${N}) / ${N - 1}.0f;`;
  }).join("\n");
  const args = [...vars.map((v) => `in_${v}`), "out", String(N)].join(", ");
  return `#include <stdio.h>\n#include <stddef.h>\n${fn}\nint main(void) {\n${decls}\n  float out[${N}];\n${fills}\n  k(${args});\n  for (int i = 0; i < ${N}; i++) printf("%.9g\\n", out[i]);\n  return 0;\n}\n`;
}

function runC(code: string, vars: string[], ranges: [number, number][], flags: string[], dir: string, tag: string): number[] {
  const cPath = join(dir, `${tag}.c`);
  const exePath = join(dir, `${tag}.exe`);
  writeFileSync(cPath, harness(code, vars, ranges));
  execFileSync("gcc", ["-O2", ...flags, cPath, "-lm", "-o", exePath], { stdio: "pipe" });
  const out = execFileSync(exePath, [], { encoding: "utf8" });
  return out.trim().split(/\s+/).map(Number);
}

const dir = mkdtempSync(join(tmpdir(), "spear-avx2-"));
let worstSimd = 0;
let worstJs = 0;

for (const { name, tree } of cases) {
  const vars = [...new Set(collectVarNames(tree))];
  // temperature t must be positive for the division rail to be provable
  const domains: Record<string, [number, number]> = name === "temperature_softmax" ? { da: [-6, 6], t: [0.5, 2] } : {};
  const ranges = vars.map((v) => domains[v] ?? [-6, 6]);
  const { code, simdExplicit } = toFastC99Stream(tree, { fnName: "k", domains });
  assert(simdExplicit, `${name}: exporter did not emit the SIMD path`);

  // the AVX2 block must be the one compiled: preprocess with -mavx2 -mfma
  const cPath = join(dir, `${name.replace(/\W/g, "_")}_pp.c`);
  writeFileSync(cPath, harness(code, vars, ranges));
  const pp = execFileSync("gcc", ["-E", "-mavx2", "-mfma", cPath], { encoding: "utf8", maxBuffer: 64 << 20 });
  assert(/_mm256_/.test(pp), `${name}: AVX2 intrinsics absent from the preprocessed -mavx2 build`);

  const avx = runC(code, vars, ranges, ["-mavx2", "-mfma"], dir, `${name.replace(/\W/g, "_")}_avx`);
  const scalar = runC(code, vars, ranges, ["-std=c99"], dir, `${name.replace(/\W/g, "_")}_scalar`);
  assert.equal(avx.length, N);
  for (let i = 0; i < N; i++) {
    worstSimd = Math.max(worstSimd, Math.abs(avx[i] - scalar[i]));
    const pt: Record<string, number> = {};
    vars.forEach((v, vi) => (pt[v] = gridJs(i, vi, ranges)));
    const js = evaluateScalar(tree, pt);
    worstJs = Math.max(worstJs, Math.abs(avx[i] - js) / Math.max(1, Math.abs(js)));
  }
}

assert(worstSimd <= 1e-4, `AVX2 vs scalar mismatch: ${worstSimd}`);
assert(worstJs <= 1e-4, `AVX2 vs JS mismatch: ${worstJs}`);
console.log(`fast-avx2 suite: ${cases.length} kernels (${SLOTS.join(", ")}, silu.pw8) | AVX2==scalar max ${worstSimd.toExponential(2)} | AVX2==JS max rel ${worstJs.toExponential(2)}`);
console.log("PASS: AVX2+FMA path of the C99 exporter covers the 9 LLM fast slots");
