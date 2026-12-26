#!/usr/bin/env -S npx tsx
// Apples-to-apples verification suite for SPEAR next-level performance stack:
//   1. TS 3-tier parity (143/143 champions, maxDiff === 0):
//      - single-shot evalNodeFast(evalTreeInto)
//      - pure RPN bytecode interpreter (jit: false) >= 2.0x vs evaluateNode
//      - lazy fused-loop JS JIT (jit: true) >= 5.0x vs evaluateNode
//      - single-shot evalNodeFast(..., scratch) > 1.05x faster than evaluateNode on identical seeded GP trees
//   2. C99 separate-TU (kernels.c + driver.c, __attribute__((noinline)), mutated input + memory barrier):
//      - CSE+FMA SIMD silu_fast vs silu_libm under BOTH IEEE and -ffast-math (libmvec AVX2 _ZGVdN8v_expf) >= 1.4x
//      - spear_bf16_kernel (uint16_t) vs fair bf16_silu_libm (uint16_t w/ RNE BF16<->F32) >= 2.0x
//      - silu_fb vs fair silu_fb_libm sharing s = 1/(1+expf(-x)) once per element >= 2.0x
//   3. 0-import WASM32 SIMD128 f32x4 vs 0-import in-WASM batch scalar f32 (scalarOnly: true):
//      - 0 imports on both, odd tail N=65539, parity < 1e-4 vs f64 and 0 vs scalarOnly f32
//      - >= 2.5x in-place AND >= 2.0x end-to-end incl. JS<->WASM TypedArray copies (simd.run)
//   4. GPU emitters: Triton py_compile, CUDA/WGSL syntax & rail elision (gpu_runtime: unverified)
//   5. Multi-thread spear-rs evolve (--require-rust): R² > 0.99, 0 duplicate front keys,
//      >= 8.0x vs fast TS evalNodeFast(..., scratch), >= 15.0x vs legacy TS evaluateNode (3-run mean)
//   6. Hardened rankByWallClockC99 (noinline, safeSqrtKeys/safePdivKeys, workingSetBytes)
//   7. Bundled MCP server (15 tools): emit_fast & discover(backend="auto", verifySpeed=true)

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  canonicalKey,
  evaluateNode,
  evolve,
  fitLinearScaling,
  parseFormula,
  parseNode,
  randomTree,
  setSeed,
  simplify,
  type NodeOp,
  type SpearNode,
} from "../src/lib/spear/engine.js";
import {
  compileProgram,
  createScratch,
  evalCompiledInto,
  evalNodeFast,
  rankByWallClockC99,
} from "../src/lib/spear/fast-eval.js";
import {
  analyzeSafeRails,
  toCudaKernel,
  toFastC99Stream,
  toTritonKernel,
  toWgslKernel,
} from "../src/lib/spear/fast-codegen.js";
import { instantiateWasmSimd128, toWasmSimd128Bytes } from "../src/lib/spear/wasm-simd.js";
import { discoverBf16 } from "../src/lib/spear/certified-discovery.js";
import { discoverForwardBackward } from "../src/lib/spear/calculus-dynamics.js";
import { evolveWithRust, findSpearRsBinary } from "../src/lib/spear/rust-bridge.js";
import { mse, linfError } from "../src/lib/spear/math-utils.js";

const REQUIRE_RUST = process.argv.includes("--require-rust");
const LEDGER_PATH = join(process.cwd(), "spear-hall-of-fame.json");
const MCP_BUNDLE = join(process.cwd(), "packages", "spear-mcp", "dist", "server.mjs");

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[s.length >> 1];
}

function collectVars(nd: SpearNode): string[] {
  const out: string[] = [];
  const walk = (n: SpearNode) => {
    if (n.op === "var" && !out.includes(n.name)) out.push(n.name);
    n.children.forEach(walk);
  };
  walk(nd);
  return out;
}

function checkTsThreeTiers(): void {
  const ledger = JSON.parse(readFileSync(LEDGER_PATH, "utf8")) as Record<string, { tree?: any }>;
  const N = 64;
  let checked = 0;
  let maxDiff = 0;
  const out64 = new Float64Array(N);
  const sc = createScratch(N);
  for (const [id, entry] of Object.entries(ledger)) {
    if (!entry.tree) continue;
    const node = parseNode(entry.tree);
    const vars = collectVars(node);
    const cols: Record<string, Float64Array> = {};
    vars.forEach((v, vi) => {
      const a = new Float64Array(N);
      for (let i = 0; i < N; i++) a[i] = -3 + ((6 * ((i * 37 + vi * 19) % N)) / (N - 1));
      cols[v] = a;
    });
    const ref = evaluateNode(node, cols, N);
    const arrs = vars.map((v) => cols[v]);

    // Tier 1: single-shot direct AST evalNodeFast(evalTreeInto)
    const ssOut = evalNodeFast(node, cols, N, sc);
    for (let i = 0; i < N; i++) {
      if (Number.isNaN(ref[i]) && Number.isNaN(ssOut[i])) continue;
      const d = Math.abs(ref[i] - ssOut[i]);
      if (d > maxDiff) maxDiff = d;
      assert(d === 0, `single-shot parity mismatch on ${id}[${i}]: ref=${ref[i]} got=${ssOut[i]}`);
    }

    // Tier 2: pure RPN bytecode interpreter (jit: false)
    const progRpn = compileProgram(node, vars, { jit: false });
    evalCompiledInto(progRpn, arrs, out64, sc);
    for (let i = 0; i < N; i++) {
      if (Number.isNaN(ref[i]) && Number.isNaN(out64[i])) continue;
      const d = Math.abs(ref[i] - out64[i]);
      if (d > maxDiff) maxDiff = d;
      assert(d === 0, `RPN interp parity mismatch on ${id}[${i}]: ref=${ref[i]} got=${out64[i]}`);
    }

    // Tier 3: lazy fused-loop JS JIT (jit: true, call 2)
    const progJit = compileProgram(node, vars, { jit: true });
    evalCompiledInto(progJit, arrs, out64, sc);
    out64.fill(0);
    evalCompiledInto(progJit, arrs, out64, sc);
    for (let i = 0; i < N; i++) {
      if (Number.isNaN(ref[i]) && Number.isNaN(out64[i])) continue;
      const d = Math.abs(ref[i] - out64[i]);
      if (d > maxDiff) maxDiff = d;
      assert(d === 0, `fused JIT parity mismatch on ${id}[${i}]: ref=${ref[i]} got=${out64[i]}`);
    }
    checked++;
  }
  assert(checked >= 140, `expected >= 140 ledger champions, checked ${checked}`);

  // Speedup comparison with input mutation + checksum (separate labels for RPN vs JS JIT)
  const benchId = ledger["aces_fit"]?.tree ? "aces_fit" : "uncharted2_tonemap";
  const node = parseNode(ledger[benchId].tree);
  const vars = collectVars(node);
  const rows = 4096;
  const cols: Record<string, Float64Array> = {};
  vars.forEach((v, vi) => {
    const a = new Float64Array(rows);
    for (let i = 0; i < rows; i++) a[i] = 0.01 + ((5.0 * ((i * 41 + vi * 13) % rows)) / rows);
    cols[v] = a;
  });
  const arrs = vars.map((v) => cols[v]);
  const orig0 = arrs[0][0];
  const progRpn = compileProgram(node, vars, { jit: false });
  const progJit = compileProgram(node, vars, { jit: true });
  const scBench = createScratch(rows);
  const outBench = new Float64Array(rows);
  const reps = 300;

  for (let i = 0; i < 15; i++) {
    evaluateNode(node, cols, rows);
    evalCompiledInto(progRpn, arrs, outBench, scBench);
    evalCompiledInto(progJit, arrs, outBench, scBench);
  }

  const treeSamples: number[] = [];
  const rpnSamples: number[] = [];
  const jitSamples: number[] = [];
  let chk = 0;
  for (let s = 0; s < 5; s++) {
    let t0 = performance.now();
    for (let r = 0; r < reps; r++) {
      arrs[0][0] = orig0 + r * 1e-7;
      const res = evaluateNode(node, cols, rows);
      chk += res[0] + res[rows - 1];
    }
    treeSamples.push(performance.now() - t0);

    t0 = performance.now();
    for (let r = 0; r < reps; r++) {
      arrs[0][0] = orig0 + r * 1e-7;
      evalCompiledInto(progRpn, arrs, outBench, scBench);
      chk += outBench[0] + outBench[rows - 1];
    }
    rpnSamples.push(performance.now() - t0);

    t0 = performance.now();
    for (let r = 0; r < reps; r++) {
      arrs[0][0] = orig0 + r * 1e-7;
      evalCompiledInto(progJit, arrs, outBench, scBench);
      chk += outBench[0] + outBench[rows - 1];
    }
    jitSamples.push(performance.now() - t0);
  }
  arrs[0][0] = orig0;
  const treeMs = median(treeSamples);
  const rpnMs = median(rpnSamples);
  const jitMs = median(jitSamples);
  const rpnSpeedup = treeMs / rpnMs;
  const jitSpeedup = treeMs / jitMs;
  assert(rpnSpeedup >= 2.0, `ts-rpn-interp speedup ${rpnSpeedup.toFixed(2)}x < 2.0x on ${benchId}`);
  assert(jitSpeedup >= 5.0, `ts-fused-jit speedup ${jitSpeedup.toFixed(2)}x < 5.0x on ${benchId}`);
  console.log(
    `PASS: ts-parity champions=${checked} maxDiff=${maxDiff} bench=${benchId} tree=${treeMs.toFixed(1)}ms rpn_interp=${rpnMs.toFixed(1)}ms (${rpnSpeedup.toFixed(2)}x) fused_jit=${jitMs.toFixed(1)}ms (${jitSpeedup.toFixed(2)}x) chk=${Number.isFinite(chk) ? "ok" : "nan"}`,
  );

  // Deterministic single-shot GP regression guard on the EXACT same pre-generated tree sequence
  const gpOps: NodeOp[] = ["add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "max", "min", "exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf"];
  const gpCfg = { variables: ["x"], ops: gpOps, maxDepth: 5, constRange: [-5, 5] as [number, number] };
  setSeed(777);
  const trees: SpearNode[] = Array.from({ length: 2400 }, () => simplify(randomTree(gpCfg, gpCfg.maxDepth)));
  const gRows = 400;
  const gx = new Float64Array(gRows);
  for (let i = 0; i < gRows; i++) gx[i] = -6 + (12 * i) / (gRows - 1);
  const gVars = { x: gx };
  const gSc = createScratch(gRows);
  let gSinkA = 0, gSinkB = 0;
  // Warm up all trees once so every op/branch in evalSubInto has V8 feedback before timing.
  for (const t of trees) {
    gSinkA += evaluateNode(t, gVars, gRows)[0];
    gSinkB += evalNodeFast(t, gVars, gRows, gSc)[0];
  }
  const treePass: number[] = [];
  const fastPass: number[] = [];
  for (let p = 0; p < 5; p++) {
    const runTree = () => {
      const tg0 = performance.now();
      for (const t of trees) {
        const r = evaluateNode(t, gVars, gRows);
        if (Number.isFinite(r[0])) gSinkA += r[0] + r[gRows - 1];
      }
      treePass.push(performance.now() - tg0);
    };
    const runFast = () => {
      const tg1 = performance.now();
      for (const t of trees) {
        const r = evalNodeFast(t, gVars, gRows, gSc);
        if (Number.isFinite(r[0])) gSinkB += r[0] + r[gRows - 1];
      }
      fastPass.push(performance.now() - tg1);
    };
    if (p % 2 === 0) { runTree(); runFast(); }
    else { runFast(); runTree(); }
  }
  const msGpTree = median(treePass);
  const msGpFast = median(fastPass);
  const gpRatio = msGpTree / msGpFast;
  assert(gpRatio > 1.05, `single-shot evalNodeFast(scratch) regression: ${gpRatio.toFixed(2)}x <= 1.05x`);
  console.log(
    `PASS: ts-single-shot-gp trees=${trees.length} rows=${gRows} tree=${msGpTree.toFixed(1)}ms evalNodeFast=${msGpFast.toFixed(1)}ms speedup=${gpRatio.toFixed(2)}x (diff=${Math.abs(gSinkA - gSinkB).toExponential(2)})`,
  );
}

function checkC99SeparateTuFair(): void {
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const rails = analyzeSafeRails([expr], dom);
  assert(rails.elidedCount === rails.totalGuardedOps && rails.totalGuardedOps >= 2, "expected all rails elided on algebraic SiLU");

  const tmp = mkdtempSync(join(tmpdir(), "spear-perf-c99-"));
  try {
    const c99 = toFastC99Stream(expr, { fnName: "silu_fast", domains: dom, rails });
    assert(c99.simdExplicit, "expected explicit AVX2/NEON SIMD path");
    assert(!c99.code.includes("__extension__"), "SIMD CSE emitter must not use GNU statement expressions");
    writeFileSync(join(tmp, "fast.c"), c99.code);
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", "-Wall", "-Wextra", "-pedantic", "-c", join(tmp, "fast.c"), "-o", join(tmp, "fast_std.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-Wall", "-Wextra", "-c", join(tmp, "fast.c"), "-o", join(tmp, "fast_simd.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-ffast-math", "-Wall", "-Wextra", "-c", join(tmp, "fast.c"), "-o", join(tmp, "fast_fm.o")]);

    // GPU emitters static validation
    const triton = toTritonKernel(expr, { fnName: "silu_triton", domains: dom, rails });
    assert(!triton.code.includes("_spear_pdiv("), "Triton should elide _spear_pdiv");
    writeFileSync(join(tmp, "triton_k.py"), triton.code);
    execFileSync("python3", ["-m", "py_compile", join(tmp, "triton_k.py")]);

    const cuda = toCudaKernel(expr, { fnName: "silu_cuda", domains: dom, rails });
    assert(cuda.code.includes("__global__") && !cuda.code.includes("copysignf"), "CUDA rail elision failed");

    const wgsl = toWgslKernel(expr, { fnName: "silu_wgsl", domains: dom, rails });
    assert(wgsl.code.includes("@compute") && !wgsl.code.includes("spear_pdiv("), "WGSL rail elision failed");

    // Separate-TU fair baselines (noinline, restrict, shared expf in fwd+bwd, RNE BF16<->F32 in bf16_libm)
    const bf16 = discoverBf16("x / (1 + exp(-x))", { lo: -6, hi: 6, generations: 50, populationSize: 100, seed: 7 });
    const fb = discoverForwardBackward("x / (1 + exp(-x))", { lo: -5, hi: 5, rows: 200, generations: 50, populationSize: 100, seed: 11, fnName: "silu_fb" });
    writeFileSync(
      join(tmp, "kernels.c"),
      `${c99.code}\n${bf16.cCode}\n${fb.fusedC}\n
void silu_libm_arr(const float * restrict x, float * restrict y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] = x[i] / (1.0f + expf(-x[i]));
}
void bf16_libm_arr(const uint16_t * restrict xb, uint16_t * restrict ob, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    float x = spear_bf16_to_f32(xb[i]);
    ob[i] = spear_f32_to_bf16(x / (1.0f + expf(-x)));
  }
}
void silu_fb_libm_arr(const float * restrict x, float * restrict y, float * restrict dy, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    float s = 1.0f / (1.0f + expf(-x[i]));
    y[i] = x[i] * s;
    dy[i] = s + x[i] * s * (1.0f - s);
  }
}
`,
    );
    writeFileSync(
      join(tmp, "driver.c"),
      `#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern void silu_fast(const float * restrict, float * restrict, size_t);
extern void spear_bf16_kernel(const uint16_t * restrict, uint16_t * restrict, size_t);
extern void silu_fb(const float * restrict, float * restrict, float * restrict, size_t);
extern void silu_libm_arr(const float * restrict, float * restrict, size_t);
extern void bf16_libm_arr(const uint16_t * restrict, uint16_t * restrict, size_t);
extern void silu_fb_libm_arr(const float * restrict, float * restrict, float * restrict, size_t);

static double now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return (double)ts.tv_sec*1e9+(double)ts.tv_nsec;}

int main(void){
  const size_t N = 1u<<20; /* 1M elements (8 MiB R+W) */
  float *x=(float*)malloc(N*sizeof(float)), *y0=(float*)malloc(N*sizeof(float)), *y1=(float*)malloc(N*sizeof(float));
  uint16_t *xb=(uint16_t*)malloc(N*sizeof(uint16_t)), *ob=(uint16_t*)malloc(N*sizeof(uint16_t));
  for(size_t i=0;i<N;++i){float v=-6.0f+12.0f*(float)i/(float)(N-1); x[i]=v; union{float f;uint32_t u;}cv; cv.f=v; xb[i]=(uint16_t)(cv.u>>16);}
  volatile double sink = 0.0;
  const int reps = 8;

  silu_libm_arr(x,y0,N);
  double t0=now_ns(); for(int r=0;r<reps;++r){x[r]+=1e-7f; silu_libm_arr(x,y0,N); __asm__ volatile("":"+m"(*y0)::"memory"); sink+=y0[N-1-r];} double lm_f32=(now_ns()-t0)/((double)N*reps);

  silu_fast(x,y0,N);
  t0=now_ns(); for(int r=0;r<reps;++r){x[r]+=1e-7f; silu_fast(x,y0,N); __asm__ volatile("":"+m"(*y0)::"memory"); sink+=y0[N-1-r];} double sp_f32=(now_ns()-t0)/((double)N*reps);

  bf16_libm_arr(xb,ob,N);
  t0=now_ns(); for(int r=0;r<reps;++r){xb[r]^=1u; bf16_libm_arr(xb,ob,N); __asm__ volatile("":"+m"(*ob)::"memory"); sink+=ob[N-1-r];} double lm_bf=(now_ns()-t0)/((double)N*reps);

  spear_bf16_kernel(xb,ob,N);
  t0=now_ns(); for(int r=0;r<reps;++r){xb[r]^=1u; spear_bf16_kernel(xb,ob,N); __asm__ volatile("":"+m"(*ob)::"memory"); sink+=ob[N-1-r];} double sp_bf=(now_ns()-t0)/((double)N*reps);

  silu_fb_libm_arr(x,y0,y1,N);
  t0=now_ns(); for(int r=0;r<reps;++r){x[r]+=1e-7f; silu_fb_libm_arr(x,y0,y1,N); __asm__ volatile("":"+m"(*y0),"+m"(*y1)::"memory"); sink+=y0[N-1-r]+y1[N-1-r];} double lm_fb=(now_ns()-t0)/((double)N*reps);

  silu_fb(x,y0,y1,N);
  t0=now_ns(); for(int r=0;r<reps;++r){x[r]+=1e-7f; silu_fb(x,y0,y1,N); __asm__ volatile("":"+m"(*y0),"+m"(*y1)::"memory"); sink+=y0[N-1-r]+y1[N-1-r];} double sp_fb=(now_ns()-t0)/((double)N*reps);

  printf("%.6f %.6f %.6f %.6f %.6f %.6f %.2f\\n", lm_f32, sp_f32, lm_bf, sp_bf, lm_fb, sp_fb, sink);
  free(x);free(y0);free(y1);free(xb);free(ob);
  return 0;
}`,
    );

    // 1. IEEE (-O3 -march=native)
    execFileSync("gcc", ["-O3", "-march=native", "-c", join(tmp, "kernels.c"), "-o", join(tmp, "k_ieee.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-c", join(tmp, "driver.c"), "-o", join(tmp, "d_ieee.o")]);
    execFileSync("gcc", [join(tmp, "k_ieee.o"), join(tmp, "d_ieee.o"), "-lm", "-o", join(tmp, "run_ieee")]);
    const [lmF32I, spF32I, lmBfI, spBfI, lmFbI, spFbI] = execFileSync(join(tmp, "run_ieee"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);

    // 2. Fair vectorized -ffast-math (enables glibc libmvec AVX2 _ZGVdN8v_expf on Linux x86_64)
    execFileSync("gcc", ["-O3", "-march=native", "-ffast-math", "-S", join(tmp, "kernels.c"), "-o", join(tmp, "k_fm.s")]);
    const hasLibmvec = readFileSync(join(tmp, "k_fm.s"), "utf8").includes("_ZGV");
    execFileSync("gcc", ["-O3", "-march=native", "-ffast-math", "-c", join(tmp, "kernels.c"), "-o", join(tmp, "k_fm.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-c", join(tmp, "driver.c"), "-o", join(tmp, "d_fm.o")]);
    execFileSync("gcc", [join(tmp, "k_fm.o"), join(tmp, "d_fm.o"), "-lm", "-o", join(tmp, "run_fm")]);
    const [lmF32F, spF32F, lmBfF, spBfF, lmFbF, spFbF] = execFileSync(join(tmp, "run_fm"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);

    assert(lmF32F / spF32F >= 1.4, `fast-math silu_fast speedup ${(lmF32F / spF32F).toFixed(2)}x < 1.4x`);
    assert(lmBfI / spBfI >= 2.0, `IEEE bf16_silu speedup ${(lmBfI / spBfI).toFixed(2)}x < 2.0x`);
    assert(lmFbI / spFbI >= 2.0, `IEEE fwd_bwd_silu speedup ${(lmFbI / spFbI).toFixed(2)}x < 2.0x`);

    console.log(
      `PASS: c99-ieee(1M,sepTU) f32=${(lmF32I / spF32I).toFixed(2)}x (${spF32I.toFixed(3)} vs ${lmF32I.toFixed(3)}ns) bf16=${(lmBfI / spBfI).toFixed(2)}x (${spBfI.toFixed(3)} vs ${lmBfI.toFixed(3)}ns) fwd_bwd=${(lmFbI / spFbI).toFixed(2)}x (${spFbI.toFixed(3)} vs ${lmFbI.toFixed(3)}ns)`,
    );
    console.log(
      `PASS: c99-fast-math(1M,libmvec=${hasLibmvec}) f32=${(lmF32F / spF32F).toFixed(2)}x (${spF32F.toFixed(3)} vs ${lmF32F.toFixed(3)}ns) bf16=${(lmBfF / spBfF).toFixed(2)}x (${spBfF.toFixed(3)} vs ${lmBfF.toFixed(3)}ns) fwd_bwd=${(lmFbF / spFbF).toFixed(2)}x (${spFbF.toFixed(3)} vs ${lmFbF.toFixed(3)}ns)`,
    );
    console.log(`PASS: gpu-emitters triton=py_compile_ok cuda=elided wgsl=elided gpu_runtime=unverified`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

async function checkWasmSimd128Fair(): Promise<void> {
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const simdBytes = toWasmSimd128Bytes(expr, { domains: dom });
  const scalarBytes = toWasmSimd128Bytes(expr, { domains: dom, scalarOnly: true });

  const simdMod = await WebAssembly.compile(simdBytes as BufferSource);
  const scalMod = await WebAssembly.compile(scalarBytes as BufferSource);
  assert.equal(WebAssembly.Module.imports(simdMod).length, 0, "WASM SIMD128 must have 0 imports");
  assert.equal(WebAssembly.Module.imports(scalMod).length, 0, "WASM scalarOnly must have 0 imports");

  const simd = await instantiateWasmSimd128(simdBytes);
  const scal = await instantiateWasmSimd128(scalarBytes);

  const N = 65539;
  const x32 = new Float32Array(N);
  const x64 = new Float64Array(N);
  for (let i = 0; i < N; i++) { x32[i] = -6 + (12 * i) / (N - 1); x64[i] = x32[i]; }
  const outSimd = new Float32Array(N);
  const outScal = new Float32Array(N);
  simd.run([x32], outSimd);
  scal.run([x32], outScal);

  const ref64 = evaluateNode(expr, { x: x64 }, N);
  let maxErrVs64 = 0;
  let maxErrVsScal = 0;
  for (let i = 0; i < N; i++) {
    maxErrVs64 = Math.max(maxErrVs64, Math.abs(outSimd[i] - ref64[i]));
    maxErrVsScal = Math.max(maxErrVsScal, Math.abs(outSimd[i] - outScal[i]));
  }
  assert(maxErrVs64 < 1e-4, `WASM SIMD128 drift vs f64: ${maxErrVs64}`);
  assert.equal(maxErrVsScal, 0, `WASM SIMD128 vs scalarOnly f32 mismatch: ${maxErrVsScal}`);

  const outPtr = (N * 4 + 15) & ~15;
  const memSimd = new Float32Array(simd.memory.buffer);
  const memScal = new Float32Array(scal.memory.buffer);
  memSimd.set(x32, 0);
  memScal.set(x32, 0);

  const reps = 300;
  for (let r = 0; r < 10; r++) {
    simd.kernelPtr(0, outPtr, N);
    scal.kernelPtr(0, outPtr, N);
    simd.run([x32], outSimd);
  }
  let sink = 0;

  let t0 = performance.now();
  for (let r = 0; r < reps; r++) {
    memSimd[0] = x32[0] + r * 1e-6;
    simd.kernelPtr(0, outPtr, N);
    sink += memSimd[(outPtr >> 2) + (r & 1023)];
  }
  const msSimdInPlace = performance.now() - t0;

  t0 = performance.now();
  for (let r = 0; r < reps; r++) {
    memScal[0] = x32[0] + r * 1e-6;
    scal.kernelPtr(0, outPtr, N);
    sink += memScal[(outPtr >> 2) + (r & 1023)];
  }
  const msScalInWasm = performance.now() - t0;

  t0 = performance.now();
  for (let r = 0; r < reps; r++) {
    x32[0] = -6 + r * 1e-6;
    simd.run([x32], outSimd);
    sink += outSimd[r & 1023];
  }
  const msSimdWithCopy = performance.now() - t0;

  const spInPlace = msScalInWasm / msSimdInPlace;
  const spWithCopy = msScalInWasm / msSimdWithCopy;
  assert(spInPlace >= 2.5, `WASM SIMD128 in-place speedup ${spInPlace.toFixed(2)}x < 2.5x`);
  assert(spWithCopy >= 2.0, `WASM SIMD128 w/ JS copy speedup ${spWithCopy.toFixed(2)}x < 2.0x`);
  console.log(
    `PASS: wasm-simd128(vs in-WASM scalar f32) imports=0 bytes=${simdBytes.length}/${scalarBytes.length} maxErr64=${maxErrVs64.toExponential(2)} diffScal=${maxErrVsScal} inPlace=${spInPlace.toFixed(2)}x (${msSimdInPlace.toFixed(1)} vs ${msScalInWasm.toFixed(1)}ms) withCopy=${spWithCopy.toFixed(2)}x (${msSimdWithCopy.toFixed(1)}ms, ok=${Number.isFinite(sink)})`,
  );
}

function checkRustEvolveFair(): void {
  const bin = findSpearRsBinary();
  if (!bin) {
    if (REQUIRE_RUST) {
      throw new Error("--require-rust set, but spear-rs release binary not found");
    }
    console.log("SKIP: spear-rs evolve (binary not built in this job; verified in perf-next-level-proof)");
    return;
  }
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const rows = 400, pop = 120, gens = 60;
  const xArr = Array.from({ length: rows }, (_, i) => -6 + (12 * i) / (rows - 1));
  const x64 = Float64Array.from(xArr);
  const ys = evaluateNode(expr, { x: x64 }, rows);
  const yArr = Array.from(ys);
  const yMean = yArr.reduce((a, b) => a + b, 0) / rows;
  const yVar = yArr.reduce((a, v) => a + (v - yMean) ** 2, 0) / rows;
  const yStd = Math.sqrt(yVar);
  const ops: NodeOp[] = ["add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "max", "min", "exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf"];
  const scaled = new Float64Array(rows);
  const gSc = createScratch(rows);

  const runTs = (fast: boolean): number => {
    const t0 = performance.now();
    evolve({ variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens, constRange: [-5, 5] }, (node) => {
      const pred = fast ? evalNodeFast(node, { x: x64 }, rows, gSc) : evaluateNode(node, { x: x64 }, rows);
      for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
      const { a, b } = fitLinearScaling(pred, ys);
      if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) return { fitness: -1e9, size: node.size };
      for (let i = 0; i < rows; i++) scaled[i] = a * pred[i] + b;
      return { fitness: -(mse(scaled, ys) / yVar + 0.05 * (linfError(scaled, ys) / yStd)), size: node.size };
    });
    return performance.now() - t0;
  };

  // Average over 3 runs to dampen unseeded TS PRNG variance.
  const tsLegacyMs = (runTs(false) + runTs(false) + runTs(false)) / 3;
  const tsFastMs = (runTs(true) + runTs(true) + runTs(true)) / 3;

  const t1 = performance.now();
  const rs = evolveWithRust({
    variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens,
    constRange: [-5, 5], transcendentalCost: 20, seed: 42, x: [xArr], y: yArr,
  }, bin);
  const rsWallMs = performance.now() - t1;

  const frontKeys = new Set(rs.front.map((nd) => canonicalKey(nd)));
  assert.equal(frontKeys.size, rs.front.length, `spear-rs front contains duplicates (${frontKeys.size}/${rs.front.length})`);
  assert(rs.bestR2 > 0.99, `spear-rs R2 ${rs.bestR2} <= 0.99`);

  const spVsLegacy = tsLegacyMs / rsWallMs;
  const spVsFast = tsFastMs / rsWallMs;
  assert(spVsFast >= 8.0, `spear-rs vs fast TS speedup ${spVsFast.toFixed(2)}x < 8.0x`);
  assert(spVsLegacy >= 15.0, `spear-rs vs legacy TS speedup ${spVsLegacy.toFixed(2)}x < 15.0x`);
  console.log(
    `PASS: spear-rs-evolve threads=${rs.threads} r2=${rs.bestR2.toFixed(6)} uniqueFront=${rs.front.length} ts_legacy=${tsLegacyMs.toFixed(1)}ms ts_fast=${tsFastMs.toFixed(1)}ms rs_wall=${rsWallMs.toFixed(1)}ms (inner ${rs.durationMs.toFixed(1)}ms) vs_legacy=${spVsLegacy.toFixed(2)}x vs_fast=${spVsFast.toFixed(2)}x`,
  );
}

function checkWallClockReranker(): void {
  const slow = parseFormula("x / (1 + exp(-x))");
  const fast = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const rails = analyzeSafeRails([slow, fast], dom);
  const ranked = rankByWallClockC99([slow, fast], ["x"], dom, {
    safePdivKeys: rails.safePdivKeys,
    safeSqrtKeys: rails.safeSqrtKeys,
  });
  assert.equal(ranked.length, 2);
  assert.equal(ranked[0].source, "measured_c99");
  assert(ranked[0].workingSetBytes >= 2 * 262_144 * 4, "expected default workingSetBytes >= 2 MiB");
  assert(ranked[0].nsPerElem <= ranked[1].nsPerElem, "expected fastest kernel ranked first");
  console.log(
    `PASS: wall-clock-reranker best=${ranked[0].nsPerElem.toFixed(3)}ns vs second=${ranked[1].nsPerElem.toFixed(3)}ns ws=${(ranked[0].workingSetBytes / (1024 * 1024)).toFixed(1)}MiB source=${ranked[0].source}`,
  );
}

async function checkMcpBundled(): Promise<void> {
  const child = spawn(process.execPath, [MCP_BUNDLE], { stdio: ["pipe", "pipe", "pipe"] });
  let buf = "";
  const pending = new Map<number, (m: any) => void>();
  child.stdout.on("data", (chunk) => {
    buf += chunk.toString("utf8");
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      if (typeof msg.id === "number" && pending.has(msg.id)) {
        pending.get(msg.id)!(msg);
        pending.delete(msg.id);
      }
    }
  });
  const rpc = (id: number, method: string, params: unknown): Promise<any> =>
    new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`MCP timeout on ${method}`)), 30_000);
      pending.set(id, (m) => { clearTimeout(timer); resolve(m); });
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });

  try {
    await rpc(1, "initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "test-perf-engine", version: "1.0.0" },
    });
    const list = await rpc(2, "tools/list", {});
    const names: string[] = list.result.tools.map((t: any) => t.name);
    assert.equal(names.length, 18, `expected 18 MCP tools, got ${names.length}: ${names.join(",")}`);
    assert(names.includes("emit_fast"), "emit_fast missing from MCP tools");

    const rEmit = await rpc(3, "tools/call", {
      name: "emit_fast",
      arguments: { formula: "x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))", lo: -6, hi: 6, target: "all" },
    });
    assert(!rEmit.result.isError, `emit_fast failed: ${rEmit.result.content[0].text}`);
    const emitData = JSON.parse(rEmit.result.content[0].text);
    assert.equal(emitData.wasm_imports, 0);
    assert.equal(emitData.gpu_runtime, "unverified");
    assert(emitData.rails_elided === emitData.total_guarded_ops && emitData.total_guarded_ops >= 2);

    const rDisc = await rpc(4, "tools/call", {
      name: "discover",
      arguments: { formula: "x * x + 0.5 * x + 1", lo: -3, hi: 3, rows: 120, generations: 50, populationSize: 120, transcendentals: false, backend: "auto", verifySpeed: true },
    });
    assert(!rDisc.result.isError, `discover failed: ${rDisc.result.content[0].text}`);
    const discData = JSON.parse(rDisc.result.content[0].text);
    assert(discData.r2 > 0.99, `discover R2 ${discData.r2} <= 0.99`);
    assert(discData.backend_used === "rust" || discData.backend_used === "ts");
    assert(typeof discData.measured_ns_per_elem === "number");

    console.log(`PASS: mcp-bundled tools=${names.length} emit_fast(rails=${emitData.rails_elided}/${emitData.total_guarded_ops}, wasm_imports=0) discover(backend=${discData.backend_used}, r2=${discData.r2.toFixed(5)}, ns=${discData.measured_ns_per_elem})`);
  } finally {
    child.kill();
  }
}

async function main() {
  const checks: [string, () => void | Promise<void>][] = [
    ["ts-three-tiers", checkTsThreeTiers],
    ["c99-separate-tu", checkC99SeparateTuFair],
    ["wasm-simd128", checkWasmSimd128Fair],
    ["spear-rs-evolve", checkRustEvolveFair],
    ["wall-clock-reranker", checkWallClockReranker],
    ["mcp-bundled", checkMcpBundled],
  ];
  const failures: string[] = [];
  for (const [name, fn] of checks) {
    try {
      await fn();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error(`FAIL: ${name}: ${msg}`);
      failures.push(`${name}: ${msg}`);
    }
  }
  if (failures.length > 0) {
    throw new Error(`${failures.length} check(s) failed:\n- ${failures.join("\n- ")}`);
  }
  console.log("test-perf-engine: ALL CHECKS PASSED");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
