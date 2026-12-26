#!/usr/bin/env -S npx tsx
// Consolidated hardware benchmark table for SPEAR next-level performance stack.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  evaluateNode,
  evolve,
  fitLinearScaling,
  parseFormula,
  parseNode,
  type NodeOp,
} from "../src/lib/spear/engine.js";
import { compileProgram, createScratch, evalCompiledInto } from "../src/lib/spear/fast-eval.js";
import { analyzeSafeRails, toCudaKernel, toFastC99Stream, toTritonKernel, toWgslKernel } from "../src/lib/spear/fast-codegen.js";
import { instantiateWasmSimd128, toWasmSimd128Bytes } from "../src/lib/spear/wasm-simd.js";
import { toWasmBytes } from "../src/lib/spear/wasm.js";
import { discoverBf16 } from "../src/lib/spear/certified-discovery.js";
import { discoverForwardBackward } from "../src/lib/spear/calculus-dynamics.js";
import { evolveWithRust, findSpearRsBinary } from "../src/lib/spear/rust-bridge.js";
import { mse, linfError } from "../src/lib/spear/math-utils.js";

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[s.length >> 1];
}

async function main() {
  console.log("=== SPEAR Next-Level Performance Benchmark ===");

  // 1. TS RPN VM vs legacy tree-walk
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
    const rows = 4096;
    const cols: Record<string, Float64Array> = {};
    vars.forEach((v, vi) => {
      const a = new Float64Array(rows);
      for (let i = 0; i < rows; i++) a[i] = 0.01 + ((5.0 * ((i * 41 + vi * 13) % rows)) / rows);
      cols[v] = a;
    });
    const arrs = vars.map((v) => cols[v]);
    const prog = compileProgram(node, vars);
    const sc = createScratch(rows);
    const outBuf = new Float64Array(rows);
    for (let i = 0; i < 20; i++) { evaluateNode(node, cols, rows); evalCompiledInto(prog, arrs, outBuf, sc); }
    const tA: number[] = [];
    const tB: number[] = [];
    let sink = 0;
    for (let s = 0; s < 5; s++) {
      let t = performance.now();
      for (let i = 0; i < 300; i++) sink += evaluateNode(node, cols, rows)[i & 31];
      tA.push(performance.now() - t);
      t = performance.now();
      for (let i = 0; i < 300; i++) { evalCompiledInto(prog, arrs, outBuf, sc); sink += outBuf[i & 31]; }
      tB.push(performance.now() - t);
    }
    const mA = median(tA), mB = median(tB);
    console.log(`TS RPN VM [${id.padEnd(18)}] : tree=${mA.toFixed(1)} ms | rpn=${mB.toFixed(1)} ms | speedup=${(mA / mB).toFixed(2)}x${sink === 1e99 ? "!" : ""}`);
  }

  // 2. Multi-thread Rust spear-rs evolve vs legacy TS tree-walk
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
  const t0 = performance.now();
  evolve({ variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens, constRange: [-5, 5] }, (node) => {
    const pred = evaluateNode(node, { x: x64 }, rows);
    for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
    const { a, b } = fitLinearScaling(pred, ys);
    if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) return { fitness: -1e9, size: node.size };
    for (let i = 0; i < rows; i++) scaled[i] = a * pred[i] + b;
    return { fitness: -(mse(scaled, ys) / yVar + 0.05 * (linfError(scaled, ys) / yStd)), size: node.size };
  });
  const tsEvoMs = performance.now() - t0;
  const bin = findSpearRsBinary();
  if (bin) {
    const t1 = performance.now();
    const rs = evolveWithRust({ variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens, constRange: [-5, 5], transcendentalCost: 20, seed: 42, x: [xArr], y: yArr }, bin);
    const rsWallMs = performance.now() - t1;
    console.log(`spear-rs evolve (${rs.threads}T)        : ts=${tsEvoMs.toFixed(1)} ms | rs_wall=${rsWallMs.toFixed(1)} ms (inner ${rs.durationMs.toFixed(1)} ms) | speedup_wall=${(tsEvoMs / rsWallMs).toFixed(2)}x | inner=${(tsEvoMs / rs.durationMs).toFixed(2)}x | r2=${rs.bestR2.toFixed(5)}`);
  } else {
    console.log("spear-rs evolve              : SKIP (binary not built)");
  }

  // 3. C99 AVX2/NEON + rail elision + bf16_silu + fwd_bwd_silu vs libm
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const rails = analyzeSafeRails([expr], dom);
  const c99 = toFastC99Stream(expr, { fnName: "silu_fast", domains: dom, rails });
  const bf16 = discoverBf16("x / (1 + exp(-x))", { lo: -6, hi: 6, generations: 50, populationSize: 100, seed: 7 });
  const fb = discoverForwardBackward("x / (1 + exp(-x))", { lo: -5, hi: 5, rows: 200, generations: 50, populationSize: 100, seed: 11, fnName: "silu_fb" });
  const tmp = mkdtempSync(join(tmpdir(), "spear-bench-nl-"));
  try {
    const src = `#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
${c99.code}
${bf16.cCode}
${fb.fusedC}
static double now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return (double)ts.tv_sec*1e9+(double)ts.tv_nsec;}
static float silu_libm(float x){return x/(1.0f+expf(-x));}
static float silu_grad_libm(float x){float s=1.0f/(1.0f+expf(-x));return s+x*s*(1.0f-s);}
int main(void){
  const size_t N = 1u<<22;
  float *x=(float*)malloc(N*sizeof(float)), *y0=(float*)malloc(N*sizeof(float)), *y1=(float*)malloc(N*sizeof(float));
  uint16_t *xb=(uint16_t*)malloc(N*sizeof(uint16_t)), *ob=(uint16_t*)malloc(N*sizeof(uint16_t));
  for(size_t i=0;i<N;++i){float v=-6.0f+12.0f*(float)i/(float)(N-1); x[i]=v; union{float f;uint32_t u;}cv; cv.f=v; xb[i]=(uint16_t)(cv.u>>16);}
  volatile float sink=0.0f;
  double tl, tfast, tbf, tfbl, tfb;
  for(int r=0;r<2;++r){for(size_t i=0;i<N;++i)y0[i]=silu_libm(x[i]);}
  tl=now_ns(); for(int r=0;r<4;++r){for(size_t i=0;i<N;++i)y0[i]=silu_libm(x[i]); sink+=y0[r];} tl=(now_ns()-tl)/(4.0*(double)N);
  for(int r=0;r<2;++r){silu_fast(x,y0,N);}
  tfast=now_ns(); for(int r=0;r<4;++r){silu_fast(x,y0,N); sink+=y0[r];} tfast=(now_ns()-tfast)/(4.0*(double)N);
  for(int r=0;r<2;++r){spear_bf16_kernel(xb,ob,N);}
  tbf=now_ns(); for(int r=0;r<4;++r){spear_bf16_kernel(xb,ob,N); sink+=(float)ob[r];} tbf=(now_ns()-tbf)/(4.0*(double)N);
  for(int r=0;r<2;++r){for(size_t i=0;i<N;++i){y0[i]=silu_libm(x[i]);y1[i]=silu_grad_libm(x[i]);}}
  tfbl=now_ns(); for(int r=0;r<4;++r){for(size_t i=0;i<N;++i){y0[i]=silu_libm(x[i]);y1[i]=silu_grad_libm(x[i]);} sink+=y0[r]+y1[r];} tfbl=(now_ns()-tfbl)/(4.0*(double)N);
  for(int r=0;r<2;++r){silu_fb(x,y0,y1,N);}
  tfb=now_ns(); for(int r=0;r<4;++r){silu_fb(x,y0,y1,N); sink+=y0[r]+y1[r];} tfb=(now_ns()-tfb)/(4.0*(double)N);
  printf("%.6f %.6f %.6f %.6f %.6f %.3f\\n", tl, tfast, tbf, tfbl, tfb, (double)sink);
  free(x);free(y0);free(y1);free(xb);free(ob); return 0;
}`;
    writeFileSync(join(tmp, "b.c"), src);
    execFileSync("gcc", ["-O3", "-march=native", join(tmp, "b.c"), "-lm", "-o", join(tmp, "b")]);
    const [tl, tfast, tbf, tfbl, tfb] = execFileSync(join(tmp, "b"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    console.log(`C99 SIMD silu_fast (4M)      : libm=${tl.toFixed(3)} ns | simd=${tfast.toFixed(3)} ns | speedup=${(tl / tfast).toFixed(2)}x | rails=${rails.elidedCount}/${rails.totalGuardedOps}`);
    console.log(`BF16 silu (4M)               : libm=${tl.toFixed(3)} ns | bf16=${tbf.toFixed(3)} ns | speedup=${(tl / tbf).toFixed(2)}x`);
    console.log(`Fwd+Bwd silu CSE (4M)        : libm=${tfbl.toFixed(3)} ns | fused=${tfb.toFixed(3)} ns | speedup=${(tfbl / tfb).toFixed(2)}x`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  // 4. 0-import WASM32 SIMD128 f32x4 vs scalar WASM
  const simdBytes = toWasmSimd128Bytes(expr, { domains: dom });
  const simd = await instantiateWasmSimd128(simdBytes);
  const N = 65539;
  const x32 = new Float32Array(N);
  const wx64 = new Float64Array(N);
  for (let i = 0; i < N; i++) { x32[i] = -6 + (12 * i) / (N - 1); wx64[i] = x32[i]; }
  const outPtr = (N * 4 + 15) & ~15;
  new Float32Array(simd.memory.buffer).set(x32, 0);
  const scRes = await WebAssembly.instantiate(await WebAssembly.compile(toWasmBytes(expr) as BufferSource));
  const scFn = scRes.exports["spear"] as (x: number) => number;
  for (let r = 0; r < 5; r++) simd.kernelPtr(0, outPtr, N);
  let sink = 0;
  for (let i = 0; i < N; i++) sink += scFn(wx64[i]);
  const tw0 = performance.now();
  for (let r = 0; r < 200; r++) simd.kernelPtr(0, outPtr, N);
  const msSimd = performance.now() - tw0;
  const tw1 = performance.now();
  for (let r = 0; r < 200; r++) { for (let i = 0; i < N; i++) sink += scFn(wx64[i]); }
  const msScalar = performance.now() - tw1;
  console.log(`WASM32 SIMD128 f32x4 (65539) : scalar=${msScalar.toFixed(1)} ms | simd=${msSimd.toFixed(1)} ms | speedup=${(msScalar / msSimd).toFixed(2)}x | imports=0 | bytes=${simdBytes.length}${sink === 1e99 ? "!" : ""}`);

  // 5. GPU static emitter status (honestly tagged unverified for runtime)
  const tr = toTritonKernel(expr, { fnName: "silu_triton", domains: dom, rails });
  const cu = toCudaKernel(expr, { fnName: "silu_cuda", domains: dom, rails });
  const wg = toWgslKernel(expr, { fnName: "silu_wgsl", domains: dom, rails });
  console.log(`GPU emitters (static)        : triton=${tr.code.length}B cuda=${cu.code.length}B wgsl=${wg.code.length}B | rails=${rails.elidedCount}/${rails.totalGuardedOps} | gpu_runtime=unverified`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
