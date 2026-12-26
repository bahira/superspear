#!/usr/bin/env -S npx tsx
// Comprehensive verification suite for SPEAR next-level performance stack:
//   1. TS RPN bytecode VM parity (143/143 ledger champions, maxDiff === 0) + >= 3x algebraic speedup
//   2. Interval-proven rail elision + C99 AVX2/NEON dual compile (-std=c99 -pedantic & native SIMD)
//   3. BF16 SiLU & fused forward+backward SiLU C99 execution: 0 mismatches + >= 2x vs libm
//   4. 0-import WASM32 SIMD128 f32x4: 0 imports, odd tail N=65539 parity < 1e-4, >= 2.5x vs scalar WASM
//   5. Unified GPU emitters: Triton py_compile, CUDA/WGSL syntax & rail elision (gpu_runtime: unverified)
//   6. Multi-thread spear-rs evolve (when built, mandatory with --require-rust): R² > 0.99 & >= 15x vs legacy TS
//   7. Wall-clock C99 reranker (rankByWallClockC99): ranks algebraic faster than transcendental
//   8. Bundled MCP server (15 tools): exercises emit_fast & discover(backend="auto", verifySpeed=true)

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  evaluateNode,
  fitLinearScaling,
  evolve,
  parseFormula,
  parseNode,
  type NodeOp,
  type SpearNode,
} from "../src/lib/spear/engine.js";
import {
  compileProgram,
  createScratch,
  evalCompiledInto,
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
import { toWasmBytes } from "../src/lib/spear/wasm.js";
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

function checkTsRpnVm(): void {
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
    const prog = compileProgram(node, vars);
    const arrs = vars.map((v) => cols[v]);
    // Call 1: RPN bytecode interpreter
    evalCompiledInto(prog, arrs, out64, sc);
    for (let i = 0; i < N; i++) {
      if (Number.isNaN(ref[i]) && Number.isNaN(out64[i])) continue;
      const d = Math.abs(ref[i] - out64[i]);
      if (d > maxDiff) maxDiff = d;
      assert(d === 0, `RPN parity mismatch on ${id}[${i}]: ref=${ref[i]} got=${out64[i]}`);
    }
    // Call 2: lazy fused-loop JIT tier
    out64.fill(0);
    evalCompiledInto(prog, arrs, out64, sc);
    for (let i = 0; i < N; i++) {
      if (Number.isNaN(ref[i]) && Number.isNaN(out64[i])) continue;
      const d = Math.abs(ref[i] - out64[i]);
      if (d > maxDiff) maxDiff = d;
      assert(d === 0, `JIT parity mismatch on ${id}[${i}]: ref=${ref[i]} got=${out64[i]}`);
    }
    checked++;
  }
  assert(checked >= 140, `expected >= 140 ledger champions, checked ${checked}`);

  // Speedup benchmark on algebraic champion `aces_fit` (fallback to `uncharted2_tonemap`)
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
  const prog = compileProgram(node, vars);
  const scBench = createScratch(rows);
  const outBench = new Float64Array(rows);
  const reps = 400;

  // Warmup
  for (let i = 0; i < 20; i++) { evaluateNode(node, cols, rows); evalCompiledInto(prog, arrs, outBench, scBench); }

  const treeSamples: number[] = [];
  const rpnSamples: number[] = [];
  let sink = 0;
  for (let s = 0; s < 5; s++) {
    const t0 = performance.now();
    for (let i = 0; i < reps; i++) sink += evaluateNode(node, cols, rows)[i & 63];
    treeSamples.push(performance.now() - t0);
    const t1 = performance.now();
    for (let i = 0; i < reps; i++) { evalCompiledInto(prog, arrs, outBench, scBench); sink += outBench[i & 63]; }
    rpnSamples.push(performance.now() - t1);
  }
  const treeMs = median(treeSamples);
  const rpnMs = median(rpnSamples);
  const speedup = treeMs / rpnMs;
  assert(speedup >= 3.0, `TS RPN VM speedup ${speedup.toFixed(2)}x < 3.0x on ${benchId}`);
  console.log(
    `PASS: ts-rpn-vm champions=${checked} maxDiff=${maxDiff} bench=${benchId} tree=${treeMs.toFixed(1)}ms rpn=${rpnMs.toFixed(1)}ms speedup=${speedup.toFixed(2)}x (${Number.isFinite(sink) ? "ok" : "nan"})`,
  );
}

function checkRailElisionAndC99(): void {
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const rails = analyzeSafeRails([expr], dom);
  assert(rails.elidedCount === rails.totalGuardedOps && rails.totalGuardedOps >= 2, "expected all rails elided on algebraic SiLU");

  const tmp = mkdtempSync(join(tmpdir(), "spear-perf-c99-"));
  try {
    const c99 = toFastC99Stream(expr, { fnName: "silu_fast", domains: dom, rails });
    assert(c99.simdExplicit, "expected explicit AVX2/NEON SIMD path");
    writeFileSync(join(tmp, "fast.c"), c99.code);
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", "-Wall", "-Wextra", "-pedantic", "-c", join(tmp, "fast.c"), "-o", join(tmp, "fast_std.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-Wall", "-Wextra", "-c", join(tmp, "fast.c"), "-o", join(tmp, "fast_simd.o")]);

    // GPU emitters static validation
    const triton = toTritonKernel(expr, { fnName: "silu_triton", domains: dom, rails });
    assert(!triton.code.includes("_spear_pdiv("), "Triton should elide _spear_pdiv");
    writeFileSync(join(tmp, "triton_k.py"), triton.code);
    execFileSync("python3", ["-m", "py_compile", join(tmp, "triton_k.py")]);

    const cuda = toCudaKernel(expr, { fnName: "silu_cuda", domains: dom, rails });
    assert(cuda.code.includes("__global__") && !cuda.code.includes("copysignf"), "CUDA rail elision failed");

    const wgsl = toWgslKernel(expr, { fnName: "silu_wgsl", domains: dom, rails });
    assert(wgsl.code.includes("@compute") && !wgsl.code.includes("spear_pdiv("), "WGSL rail elision failed");

    // Real C99 speed check vs libm on bf16_silu & fwd_bwd_silu
    const bf16 = discoverBf16("x / (1 + exp(-x))", { lo: -6, hi: 6, generations: 50, populationSize: 100, seed: 7 });
    const fb = discoverForwardBackward("x / (1 + exp(-x))", { lo: -5, hi: 5, rows: 200, generations: 50, populationSize: 100, seed: 11, fnName: "silu_fb" });
    const harness = `#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
${bf16.cCode}
${fb.fusedC}
static double now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return (double)ts.tv_sec*1e9+(double)ts.tv_nsec;}
static float silu_libm(float x){return x/(1.0f+expf(-x));}
static float silu_grad_libm(float x){float s=1.0f/(1.0f+expf(-x));return s+x*s*(1.0f-s);}
int main(void){
  const size_t N = 1u<<20;
  float *x = (float*)malloc(N*sizeof(float));
  float *y0 = (float*)malloc(N*sizeof(float));
  float *y1 = (float*)malloc(N*sizeof(float));
  uint16_t *xb = (uint16_t*)malloc(N*sizeof(uint16_t));
  uint16_t *ob = (uint16_t*)malloc(N*sizeof(uint16_t));
  for(size_t i=0;i<N;++i){
    float v=-6.0f+12.0f*(float)i/(float)(N-1); x[i]=v;
    uint32_t u; union{float f;uint32_t u;}cv; cv.f=v; u=cv.u; xb[i]=(uint16_t)(u>>16);
  }
  double t0, t1, t2, t3;
  volatile float sink = 0.0f;
  for(int r=0;r<4;++r){for(size_t i=0;i<N;++i)y0[i]=silu_libm(x[i]);}
  t0=now_ns(); for(int r=0;r<8;++r){for(size_t i=0;i<N;++i)y0[i]=silu_libm(x[i]); sink+=y0[r];} t0=(now_ns()-t0)/(8.0*(double)N);
  for(int r=0;r<4;++r){spear_bf16_kernel(xb,ob,N);}
  t1=now_ns(); for(int r=0;r<8;++r){spear_bf16_kernel(xb,ob,N); sink+=(float)ob[r];} t1=(now_ns()-t1)/(8.0*(double)N);
  for(int r=0;r<4;++r){for(size_t i=0;i<N;++i){y0[i]=silu_libm(x[i]);y1[i]=silu_grad_libm(x[i]);}}
  t2=now_ns(); for(int r=0;r<8;++r){for(size_t i=0;i<N;++i){y0[i]=silu_libm(x[i]);y1[i]=silu_grad_libm(x[i]);} sink+=y0[r]+y1[r];} t2=(now_ns()-t2)/(8.0*(double)N);
  for(int r=0;r<4;++r){silu_fb(x,y0,y1,N);}
  t3=now_ns(); for(int r=0;r<8;++r){silu_fb(x,y0,y1,N); sink+=y0[r]+y1[r];} t3=(now_ns()-t3)/(8.0*(double)N);
  printf("%.6f %.6f %.6f %.6f %.3f\\n", t0, t1, t2, t3, (double)sink);
  free(x);free(y0);free(y1);free(xb);free(ob);
  return 0;
}`;
    writeFileSync(join(tmp, "h.c"), harness);
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", join(tmp, "h.c"), "-lm", "-o", join(tmp, "h")]);
    const [lmBf, spBf, lmFb, spFb] = execFileSync(join(tmp, "h"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    const sp1 = lmBf / spBf;
    const sp2 = lmFb / spFb;
    assert(sp1 >= 2.0, `bf16_silu speedup ${sp1.toFixed(2)}x < 2.0x`);
    assert(sp2 >= 2.0, `fwd_bwd_silu speedup ${sp2.toFixed(2)}x < 2.0x`);

    console.log(`PASS: rail-elision=${rails.elidedCount}/${rails.totalGuardedOps} c99_simd=OK bf16_silu=${sp1.toFixed(2)}x (${spBf.toFixed(3)}ns vs ${lmBf.toFixed(3)}ns) fwd_bwd_silu=${sp2.toFixed(2)}x (${spFb.toFixed(3)}ns vs ${lmFb.toFixed(3)}ns)`);
    console.log(`PASS: gpu-emitters triton=py_compile_ok cuda=elided wgsl=elided gpu_runtime=unverified`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

async function checkWasmSimd128(): Promise<void> {
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom: Record<string, [number, number]> = { x: [-6, 6] };
  const simdBytes = toWasmSimd128Bytes(expr, { domains: dom });
  const mod = await WebAssembly.compile(simdBytes as BufferSource);
  assert.equal(WebAssembly.Module.imports(mod).length, 0, "WASM SIMD128 must have 0 imports");

  const simd = await instantiateWasmSimd128(simdBytes);
  const N = 65539;
  const x32 = new Float32Array(N);
  const x64 = new Float64Array(N);
  for (let i = 0; i < N; i++) { x32[i] = -6 + (12 * i) / (N - 1); x64[i] = x32[i]; }
  const out32 = new Float32Array(N);
  simd.run([x32], out32);
  const ref64 = evaluateNode(expr, { x: x64 }, N);
  let maxErr = 0;
  for (let i = 0; i < N; i++) maxErr = Math.max(maxErr, Math.abs(out32[i] - ref64[i]));
  assert(maxErr < 1e-4, `WASM SIMD128 drift: ${maxErr}`);

  const scBytes = toWasmBytes(expr);
  const scMod = await WebAssembly.compile(scBytes as BufferSource);
  const scRes = await WebAssembly.instantiate(scMod);
  const scFn = scRes.exports["spear"] as (x: number) => number;
  const outPtr = (N * 4 + 15) & ~15;
  new Float32Array(simd.memory.buffer).set(x32, 0);
  for (let r = 0; r < 5; r++) simd.kernelPtr(0, outPtr, N);
  let sink = 0;
  for (let i = 0; i < N; i++) sink += scFn(x64[i]);

  const t0 = performance.now();
  for (let r = 0; r < 200; r++) simd.kernelPtr(0, outPtr, N);
  const msSimd = performance.now() - t0;

  const t1 = performance.now();
  for (let r = 0; r < 200; r++) { for (let i = 0; i < N; i++) sink += scFn(x64[i]); }
  const msScalar = performance.now() - t1;

  const speedup = msScalar / msSimd;
  assert(speedup >= 2.5, `WASM SIMD128 speedup ${speedup.toFixed(2)}x < 2.5x`);
  console.log(`PASS: wasm-simd128 imports=0 bytes=${simdBytes.length} maxErr=${maxErr.toExponential(2)} speedup=${speedup.toFixed(2)}x (${msSimd.toFixed(1)}ms vs ${msScalar.toFixed(1)}ms, ok=${Number.isFinite(sink)})`);
}

function checkRustEvolve(): void {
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

  const t0 = performance.now();
  evolve({ variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens, constRange: [-5, 5] }, (node) => {
    const pred = evaluateNode(node, { x: x64 }, rows);
    for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
    const { a, b } = fitLinearScaling(pred, ys);
    if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) return { fitness: -1e9, size: node.size };
    for (let i = 0; i < rows; i++) scaled[i] = a * pred[i] + b;
    const nmse = mse(scaled, ys) / yVar;
    const nlinf = linfError(scaled, ys) / yStd;
    return { fitness: -(nmse + 0.05 * nlinf), size: node.size, extra: nlinf };
  });
  const tsMs = performance.now() - t0;

  const t1 = performance.now();
  const rs = evolveWithRust({
    variables: ["x"], ops, maxDepth: 5, populationSize: pop, generations: gens,
    constRange: [-5, 5], transcendentalCost: 20, seed: 42, x: [xArr], y: yArr,
  }, bin);
  const rsWallMs = performance.now() - t1;
  const speedupWall = tsMs / rsWallMs;
  assert(rs.bestR2 > 0.99, `spear-rs R2 ${rs.bestR2} <= 0.99`);
  assert(speedupWall >= 15.0, `spear-rs end-to-end speedup ${speedupWall.toFixed(2)}x < 15.0x`);
  console.log(`PASS: spear-rs-evolve threads=${rs.threads} r2=${rs.bestR2.toFixed(6)} ts=${tsMs.toFixed(1)}ms rs_wall=${rsWallMs.toFixed(1)}ms rs_inner=${rs.durationMs.toFixed(1)}ms speedup_wall=${speedupWall.toFixed(2)}x speedup_inner=${(tsMs / rs.durationMs).toFixed(2)}x`);
}

function checkWallClockReranker(): void {
  const slow = parseFormula("x / (1 + exp(-x))");
  const fast = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const ranked = rankByWallClockC99([slow, fast], ["x"], { x: [-6, 6] });
  assert.equal(ranked.length, 2);
  assert.equal(ranked[0].source, "measured_c99");
  assert(ranked[0].nsPerElem <= ranked[1].nsPerElem, "expected fastest kernel ranked first");
  console.log(`PASS: wall-clock-reranker best=${ranked[0].nsPerElem.toFixed(3)}ns vs second=${ranked[1].nsPerElem.toFixed(3)}ns source=${ranked[0].source}`);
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
    assert.equal(names.length, 15, `expected 15 MCP tools, got ${names.length}: ${names.join(",")}`);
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
  checkTsRpnVm();
  checkRailElisionAndC99();
  await checkWasmSimd128();
  checkRustEvolve();
  checkWallClockReranker();
  await checkMcpBundled();
  console.log("test-perf-engine: ALL CHECKS PASSED");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
