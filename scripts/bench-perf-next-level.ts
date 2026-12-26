#!/usr/bin/env -S npx tsx
// Transparent multi-regime apples-to-apples hardware benchmark for SPEAR.
// Reports:
//   1. TS: evaluateNode vs evalNodeFast (single-shot) vs RPN Interpreter (jit:false) vs Fused JS JIT (jit:true)
//   2. Evolution: TS legacy vs TS fast vs spear-rs (1T) vs spear-rs (multi-thread) with front uniqueness
//   3. C99 separate-TU (noinline, restrict) across L1 (16K), L3 (1M), DRAM (16M) under IEEE and -ffast-math (libmvec)
//   4. WASM32 (0-import, N=65539): in-WASM batch scalar f32 vs SIMD128 f32x4 (in-place & w/ JS copy)
//   5. GPU emitters static lint (gpu_runtime=unverified)

import { execFileSync } from "node:child_process";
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
  type NodeOp,
} from "../src/lib/spear/engine.js";
import {
  compileProgram,
  createScratch,
  evalCompiledInto,
  evalNodeFast,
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

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[s.length >> 1];
}

async function main() {
  console.log("=== SPEAR Next-Level Apples-to-Apples Benchmark ===");

  // 1. TS evaluation tiers (mutated input every rep + checksum)
  console.log("\n-- 1. TS Evaluation Tiers (N=4096, 300 reps) --");
  const ledger = JSON.parse(readFileSync(join(process.cwd(), "spear-hall-of-fame.json"), "utf8"));
  for (const id of ["aces_fit", "uncharted2_tonemap", "gelu", "rope_rot"]) {
    if (!ledger[id]?.tree) continue;
    const node = parseNode(ledger[id].tree);
    const vars: string[] = [];
    const walk = (n: any) => {
      if (n.op === "var" && !vars.includes(n.name)) vars.push(n.name);
      (n.children ?? []).forEach(walk);
    };
    walk(node);
    const rows = 4096, reps = 300;
    const cols: Record<string, Float64Array> = {};
    vars.forEach((v, vi) => {
      const a = new Float64Array(rows);
      for (let i = 0; i < rows; i++) a[i] = 0.05 + ((4.0 * ((i * 41 + vi * 13) % rows)) / rows);
      cols[v] = a;
    });
    const arrs = vars.map((v) => cols[v]);
    const orig0 = arrs[0][0];
    const progRpn = compileProgram(node, vars, { jit: false });
    const progJit = compileProgram(node, vars, { jit: true });
    const sc = createScratch(rows);
    const outBuf = new Float64Array(rows);
    for (let i = 0; i < 10; i++) {
      evaluateNode(node, cols, rows);
      evalNodeFast(node, cols, rows, sc);
      evalCompiledInto(progRpn, arrs, outBuf, sc);
      evalCompiledInto(progJit, arrs, outBuf, sc);
    }
    const tTree: number[] = [], tSS: number[] = [], tRpn: number[] = [], tJit: number[] = [];
    let sink = 0;
    for (let s = 0; s < 5; s++) {
      let t = performance.now();
      for (let r = 0; r < reps; r++) { arrs[0][0] = orig0 + r * 1e-7; const res = evaluateNode(node, cols, rows); sink += res[0] + res[rows - 1]; }
      tTree.push(performance.now() - t);

      t = performance.now();
      for (let r = 0; r < reps; r++) { arrs[0][0] = orig0 + r * 1e-7; const res = evalNodeFast(node, cols, rows, sc); sink += res[0] + res[rows - 1]; }
      tSS.push(performance.now() - t);

      t = performance.now();
      for (let r = 0; r < reps; r++) { arrs[0][0] = orig0 + r * 1e-7; evalCompiledInto(progRpn, arrs, outBuf, sc); sink += outBuf[0] + outBuf[rows - 1]; }
      tRpn.push(performance.now() - t);

      t = performance.now();
      for (let r = 0; r < reps; r++) { arrs[0][0] = orig0 + r * 1e-7; evalCompiledInto(progJit, arrs, outBuf, sc); sink += outBuf[0] + outBuf[rows - 1]; }
      tJit.push(performance.now() - t);
    }
    const mT = median(tTree), mS = median(tSS), mR = median(tRpn), mJ = median(tJit);
    console.log(
      `  [${id.padEnd(18)}] tree=${mT.toFixed(1)}ms | single_shot=${mS.toFixed(1)}ms (${(mT / mS).toFixed(2)}x) | rpn_interp=${mR.toFixed(1)}ms (${(mT / mR).toFixed(2)}x) | fused_jit=${mJ.toFixed(1)}ms (${(mT / mJ).toFixed(2)}x)${sink === 1e99 ? "!" : ""}`,
    );
  }

  // 2. Evolution (rows=400, pop=120, gens=60)
  console.log("\n-- 2. Evolution (rows=400, pop=120, gens=60) --");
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
  const runTs = (fast: boolean) => {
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
  const tsLegacyMs = (runTs(false) + runTs(false) + runTs(false)) / 3;
  const tsFastMs = (runTs(true) + runTs(true) + runTs(true)) / 3;
  console.log(`  TS legacy (3-run avg)   : ${tsLegacyMs.toFixed(1)} ms`);
  console.log(`  TS fast scratch (avg)   : ${tsFastMs.toFixed(1)} ms (${(tsLegacyMs / tsFastMs).toFixed(2)}x vs legacy)`);
  const bin = findSpearRsBinary();
  if (bin) {
    for (const threads of [1, 0]) {
      const t1 = performance.now();
      const rs = evolveWithRust({ variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens, constRange: [-5, 5], transcendentalCost: 20, seed: 42, x: [xArr], y: yArr, threads }, bin);
      const rsWallMs = performance.now() - t1;
      const uniq = new Set(rs.front.map((nd) => canonicalKey(nd))).size;
      console.log(`  spear-rs (${rs.threads}T)           : wall=${rsWallMs.toFixed(1)} ms (inner ${rs.durationMs.toFixed(1)} ms) | vs_legacy=${(tsLegacyMs / rsWallMs).toFixed(2)}x | vs_fast=${(tsFastMs / rsWallMs).toFixed(2)}x | r2=${rs.bestR2.toFixed(5)} | unique_front=${uniq}/${rs.front.length}`);
    }
  } else {
    console.log("  spear-rs                : SKIP (binary not built)");
  }

  // 3. C99 separate-TU across L1 (16K), L3 (1M), DRAM (16M) under IEEE and -ffast-math (libmvec)
  console.log("\n-- 3. C99 Separate-TU (noinline, restrict, shared expf, fair bf16_libm) --");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const rails = analyzeSafeRails([expr], dom);
  const c99 = toFastC99Stream(expr, { fnName: "silu_fast", domains: dom, rails });
  const bf16 = discoverBf16("x / (1 + exp(-x))", { lo: -6, hi: 6, generations: 50, populationSize: 100, seed: 7 });
  const fb = discoverForwardBackward("x / (1 + exp(-x))", { lo: -5, hi: 5, rows: 200, generations: 50, populationSize: 100, seed: 11, fnName: "silu_fb" });
  const tmp = mkdtempSync(join(tmpdir(), "spear-bench-nl-"));
  try {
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
  const size_t sizes[3] = { 16384u, 1048576u, 16777216u };
  const char *labels[3] = { "L1  16K", "L3   1M", "LRG 16M" };
  volatile double sink = 0.0;
  for (int si = 0; si < 3; ++si) {
    size_t N = sizes[si];
    int reps = si == 0 ? 120 : (si == 1 ? 8 : 3);
    float *x=(float*)malloc(N*sizeof(float)), *y0=(float*)malloc(N*sizeof(float)), *y1=(float*)malloc(N*sizeof(float));
    uint16_t *xb=(uint16_t*)malloc(N*sizeof(uint16_t)), *ob=(uint16_t*)malloc(N*sizeof(uint16_t));
    for(size_t i=0;i<N;++i){float v=-6.0f+12.0f*(float)(i&4095u)/4095.0f; x[i]=v; union{float f;uint32_t u;}cv; cv.f=v; xb[i]=(uint16_t)(cv.u>>16);}

    silu_libm_arr(x,y0,N);
    double t0=now_ns(); for(int r=0;r<reps;++r){x[r&63]+=1e-7f; silu_libm_arr(x,y0,N); __asm__ volatile("":"+m"(*y0)::"memory"); sink+=y0[N-1-(r&63)];} double lm_f32=(now_ns()-t0)/((double)N*reps);

    silu_fast(x,y0,N);
    t0=now_ns(); for(int r=0;r<reps;++r){x[r&63]+=1e-7f; silu_fast(x,y0,N); __asm__ volatile("":"+m"(*y0)::"memory"); sink+=y0[N-1-(r&63)];} double sp_f32=(now_ns()-t0)/((double)N*reps);

    bf16_libm_arr(xb,ob,N);
    t0=now_ns(); for(int r=0;r<reps;++r){xb[r&63]^=1u; bf16_libm_arr(xb,ob,N); __asm__ volatile("":"+m"(*ob)::"memory"); sink+=ob[N-1-(r&63)];} double lm_bf=(now_ns()-t0)/((double)N*reps);

    spear_bf16_kernel(xb,ob,N);
    t0=now_ns(); for(int r=0;r<reps;++r){xb[r&63]^=1u; spear_bf16_kernel(xb,ob,N); __asm__ volatile("":"+m"(*ob)::"memory"); sink+=ob[N-1-(r&63)];} double sp_bf=(now_ns()-t0)/((double)N*reps);

    silu_fb_libm_arr(x,y0,y1,N);
    t0=now_ns(); for(int r=0;r<reps;++r){x[r&63]+=1e-7f; silu_fb_libm_arr(x,y0,y1,N); __asm__ volatile("":"+m"(*y0),"+m"(*y1)::"memory"); sink+=y0[N-1-(r&63)]+y1[N-1-(r&63)];} double lm_fb=(now_ns()-t0)/((double)N*reps);

    silu_fb(x,y0,y1,N);
    t0=now_ns(); for(int r=0;r<reps;++r){x[r&63]+=1e-7f; silu_fb(x,y0,y1,N); __asm__ volatile("":"+m"(*y0),"+m"(*y1)::"memory"); sink+=y0[N-1-(r&63)]+y1[N-1-(r&63)];} double sp_fb=(now_ns()-t0)/((double)N*reps);

    printf("  %s (%5.1fMiB f32 R+W) | f32 %.3f->%.3fns (%.2fx) | bf16 %.3f->%.3fns (%.2fx) | fb %.3f->%.3fns (%.2fx)\\n",
           labels[si], (2.0*(double)N*4.0)/(1024.0*1024.0),
           lm_f32, sp_f32, lm_f32/sp_f32, lm_bf, sp_bf, lm_bf/sp_bf, lm_fb, sp_fb, lm_fb/sp_fb);
    free(x);free(y0);free(y1);free(xb);free(ob);
  }
  if (sink == 1e99) printf("sink=%f\\n", sink);
  return 0;
}`,
    );

    execFileSync("gcc", ["-O3", "-march=native", "-c", join(tmp, "kernels.c"), "-o", join(tmp, "k_ieee.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-c", join(tmp, "driver.c"), "-o", join(tmp, "d.o")]);
    execFileSync("gcc", [join(tmp, "k_ieee.o"), join(tmp, "d.o"), "-lm", "-o", join(tmp, "run_ieee")]);
    console.log("  [IEEE -O3 -march=native, rails=" + rails.elidedCount + "/" + rails.totalGuardedOps + "]");
    process.stdout.write(execFileSync(join(tmp, "run_ieee"), { encoding: "utf8" }));

    execFileSync("gcc", ["-O3", "-march=native", "-ffast-math", "-S", join(tmp, "kernels.c"), "-o", join(tmp, "k_fm.s")]);
    const hasLibmvec = readFileSync(join(tmp, "k_fm.s"), "utf8").includes("_ZGV");
    execFileSync("gcc", ["-O3", "-march=native", "-ffast-math", "-c", join(tmp, "kernels.c"), "-o", join(tmp, "k_fm.o")]);
    execFileSync("gcc", [join(tmp, "k_fm.o"), join(tmp, "d.o"), "-lm", "-o", join(tmp, "run_fm")]);
    console.log(`  [-ffast-math -O3 -march=native, libmvec_AVX2=${hasLibmvec}]`);
    process.stdout.write(execFileSync(join(tmp, "run_fm"), { encoding: "utf8" }));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  // 4. WASM32 0-import: fair in-WASM batch scalar f32 vs SIMD128 f32x4
  console.log("\n-- 4. WASM32 0-Import (N=65539, 300 reps) --");
  const simdBytes = toWasmSimd128Bytes(expr, { domains: dom });
  const scalarBytes = toWasmSimd128Bytes(expr, { domains: dom, scalarOnly: true });
  const simd = await instantiateWasmSimd128(simdBytes);
  const scal = await instantiateWasmSimd128(scalarBytes);
  const N = 65539, reps = 300;
  const x32 = new Float32Array(N), out32 = new Float32Array(N);
  for (let i = 0; i < N; i++) x32[i] = -6 + (12 * i) / (N - 1);
  const outPtr = (N * 4 + 15) & ~15;
  const memSimd = new Float32Array(simd.memory.buffer);
  const memScal = new Float32Array(scal.memory.buffer);
  memSimd.set(x32, 0); memScal.set(x32, 0);
  for (let r = 0; r < 10; r++) { simd.kernelPtr(0, outPtr, N); scal.kernelPtr(0, outPtr, N); simd.run([x32], out32); }
  let sink = 0;
  let tw = performance.now();
  for (let r = 0; r < reps; r++) { memScal[0] = x32[0] + r * 1e-6; scal.kernelPtr(0, outPtr, N); sink += memScal[(outPtr >> 2) + (r & 1023)]; }
  const msScal = performance.now() - tw;
  tw = performance.now();
  for (let r = 0; r < reps; r++) { memSimd[0] = x32[0] + r * 1e-6; simd.kernelPtr(0, outPtr, N); sink += memSimd[(outPtr >> 2) + (r & 1023)]; }
  const msSimd = performance.now() - tw;
  tw = performance.now();
  for (let r = 0; r < reps; r++) { x32[0] = -6 + r * 1e-6; simd.run([x32], out32); sink += out32[r & 1023]; }
  const msCopy = performance.now() - tw;
  console.log(`  scalar_batch_f32 (in-WASM) : ${msScal.toFixed(1)} ms (${((msScal * 1e6) / (N * reps)).toFixed(3)} ns/el) | bytes=${scalarBytes.length}`);
  console.log(`  simd128_f32x4 (in-place)   : ${msSimd.toFixed(1)} ms (${((msSimd * 1e6) / (N * reps)).toFixed(3)} ns/el) | speedup=${(msScal / msSimd).toFixed(2)}x | bytes=${simdBytes.length}`);
  console.log(`  simd128_f32x4 (w/ JS copy) : ${msCopy.toFixed(1)} ms (${((msCopy * 1e6) / (N * reps)).toFixed(3)} ns/el) | speedup=${(msScal / msCopy).toFixed(2)}x${sink === 1e99 ? "!" : ""}`);

  // 5. GPU emitters static check
  const tr = toTritonKernel(expr, { fnName: "silu_triton", domains: dom, rails });
  const cu = toCudaKernel(expr, { fnName: "silu_cuda", domains: dom, rails });
  const wg = toWgslKernel(expr, { fnName: "silu_wgsl", domains: dom, rails });
  console.log(`\n-- 5. GPU Emitters (static) --\n  triton=${tr.code.length}B cuda=${cu.code.length}B wgsl=${wg.code.length}B | rails=${rails.elidedCount}/${rails.totalGuardedOps} | gpu_runtime=unverified`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
