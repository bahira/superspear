// Static verification suite for SPEAR DGX Spark (NVIDIA GB10, sm_121) codegen & harness.
// Runs in CI without any GPU; honestly leaves `gpu_runtime=unverified` until a real
// `results/gb10_spear_receipt.json` is produced on DGX Spark hardware.
//
// Usage: npx tsx scripts/test-cuda-gb10-codegen.ts

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { parseFormula } from "../src/lib/spear/engine.js";
import { GB10_SPARK_PROFILE, estimateRooflineCost } from "../src/lib/spear/memory.js";
import {
  analyzeSafeRails,
  toBf16x2CudaKernel,
  toCudaKernel,
  toFusedCudaKernel,
  toPackedDequantCuda,
  toTritonKernel,
} from "../src/lib/spear/fast-codegen.js";

function testRooflineProfile(): void {
  assert.equal(GB10_SPARK_PROFILE.bandwidthGBs, 273);
  assert.equal(GB10_SPARK_PROFILE.bytesPerVar, 2);
  assert.equal(GB10_SPARK_PROFILE.bytesPerOut, 2);
  const expr = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const cost = estimateRooflineCost(expr, GB10_SPARK_PROFILE);
  assert.equal(cost.bytesRead, 2);
  assert.equal(cost.bytesWritten, 2);
  assert.equal(cost.bottleneck, "memory");
  console.log(`PASS: gb10-roofline bw=${GB10_SPARK_PROFILE.bandwidthGBs}GB/s bytes=${cost.bytesTotal}B bottleneck=${cost.bottleneck}`);
}

function testCudaEmitters(tmp: string): void {
  const silu = parseFormula("x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
  const dom = { x: [-6, 6] as [number, number] };
  const rails = analyzeSafeRails([silu], dom);
  assert.equal(rails.elidedCount, rails.totalGuardedOps);

  // Backwards-compatible default output
  const base = toCudaKernel(silu, { fnName: "silu_base", domains: dom, rails });
  assert(base.code.includes("__global__") && !base.code.includes("copysignf") && !base.code.includes("_spear_pdiv("));

  // DGX Spark GB10 float4 + __launch_bounds__ + __ldg + rsqrtf fastMath
  const gb10Ieee = toCudaKernel(silu, {
    fnName: "silu_gb10_ieee",
    domains: dom,
    rails,
    vec4: true,
    blockSize: 256,
    targetArch: "sm_121",
    fastMath: false,
  });
  assert(gb10Ieee.code.includes("__launch_bounds__(256)"));
  assert(gb10Ieee.code.includes("float4"));
  assert(gb10Ieee.code.includes("__ldg("));
  assert(gb10Ieee.code.includes("& 15u"));
  assert(!gb10Ieee.code.includes("rsqrtf("));

  const gb10Fast = toCudaKernel(silu, {
    fnName: "silu_gb10_fast",
    domains: dom,
    rails,
    vec4: true,
    blockSize: 256,
    targetArch: "sm_121",
    fastMath: true,
  });
  assert(gb10Fast.code.includes("rsqrtf("));

  // Un-elided pdiv emits single-eval helper cleanly
  const risky = parseFormula("1 / x");
  const riskyCuda = toCudaKernel(risky, { fnName: "inv_risky", domains: { x: [-1, 1] }, vec4: true });
  assert(riskyCuda.code.includes("__device__ __forceinline__ float _spear_pdiv("));

  // BF16x2 RNE kernel
  const bf16 = toBf16x2CudaKernel(silu, {
    fnName: "silu_bf16x2",
    domains: dom,
    rails,
    targetArch: "sm_121",
    fastMath: true,
  });
  assert(bf16.code.includes("<cuda_bf16.h>"));
  assert(bf16.code.includes("uint4"));
  assert(bf16.code.includes("__bfloat1622float2"));
  assert(bf16.code.includes("__float22bfloat162_rn"));

  // Multi-output CSE fused CUDA kernel (SE(3) 3-output)
  const se3 = toFusedCudaKernel(
    [
      { name: "b", node: parseFormula("0.5 - 0.041667 * x^2 + 0.001389 * x^4") },
      { name: "c", node: parseFormula("0.166667 - 0.008333 * x^2 + 0.000198 * x^4") },
      { name: "d", node: parseFormula("0.083333 + 0.001389 * x^2 + 0.000033 * x^4") },
    ],
    { fnName: "se3_fused_cuda", domains: { x: [-1, 1] }, targetArch: "sm_121", fastMath: true },
  );
  assert(se3.opsSaved > 0, `expected CSE savings > 0, got ${se3.opsSaved}`);
  assert.equal(se3.bytesFused, 16);
  assert.equal(se3.bytesUnfused, 24);
  assert(se3.code.includes("out_b[i] =") && se3.code.includes("out_c[i] =") && se3.code.includes("out_d[i] ="));

  // Register-only 4-bit LUT-free CUDA dequantizer
  const dq = toPackedDequantCuda(parseFormula("u * 0.5 + 0.1 * u^3"), { fnName: "dq4_cuda", fastMath: true });
  assert(dq.code.includes("uchar4"));
  assert(!dq.code.includes("__shared__"));

  // Triton CSE + autotune + bf16 py_compile
  const tr = toTritonKernel(silu, { fnName: "silu_triton_gb10", domains: dom, rails, cse: true, autotune: true, dtype: "bf16" });
  assert(tr.code.includes("@triton.autotune("));
  assert(tr.code.includes(".to(tl.bfloat16)"));
  const trPath = join(tmp, "silu_triton_gb10.py");
  writeFileSync(trPath, tr.code);
  execFileSync("python3", ["-m", "py_compile", trPath]);

  const cseExpr = parseFormula("(x^2 + 4) * sqrt(x^2 + 4)");
  const cseDom = { x: [-6, 6] as [number, number] };
  const trCse = toTritonKernel(cseExpr, { fnName: "cse_triton_gb10", domains: cseDom, cse: true, autotune: true, dtype: "bf16" });
  assert(trCse.code.includes("t0 ="), `expected Triton CSE binding t0 = in:\n${trCse.code}`);
  const trCsePath = join(tmp, "cse_triton_gb10.py");
  writeFileSync(trCsePath, trCse.code);
  execFileSync("python3", ["-m", "py_compile", trCsePath]);

  // Write minimal CUDA header stubs to verify all emitted kernels & spear_gb10_bench.cu parse cleanly as C++17.
  const stubDir = join(tmp, "cuda_stub");
  execFileSync("mkdir", ["-p", stubDir]);
  writeFileSync(join(stubDir, "cuda_bf16.h"), `#pragma once
#include <stdint.h>
struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
struct uchar4 { uint8_t x, y, z, w; };
inline float __bfloat162float(__nv_bfloat16) { return 0.f; }
inline __nv_bfloat16 __float2bfloat16_rn(float) { return {}; }
inline float2 __bfloat1622float2(__nv_bfloat162) { return {}; }
inline __nv_bfloat162 __float22bfloat162_rn(float2) { return {}; }
`);
  writeFileSync(join(stubDir, "cuda_runtime.h"), `#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include "cuda_bf16.h"
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
#define __restrict__
#define __launch_bounds__(x)
struct dim3 { unsigned x, y, z; };
extern dim3 blockIdx, blockDim, gridDim, threadIdx;
inline void __syncthreads() {}
inline float __expf(float x) { return expf(x); }
inline float __logf(float x) { return logf(x); }
inline float __sinf(float x) { return sinf(x); }
inline float __cosf(float x) { return cosf(x); }
inline float rsqrtf(float x) { return 1.f / sqrtf(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline unsigned __float2uint_rn(float x) { return (unsigned)x; }
template <typename T> inline T __ldg(const T* p) { return *p; }
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 0, cudaMemcpyDeviceToHost = 1 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0 };
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
struct cudaEvent_t { int id; };
struct cudaGraph_t { int id; };
struct cudaGraphExec_t { int id; };
struct cudaDeviceProp { char name[256]; int major, minor; };
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetDevice(int*) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int*) { return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int*) { return cudaSuccess; }
template <typename T> inline cudaError_t cudaMalloc(T**, size_t) { return cudaSuccess; }
template <typename T> inline cudaError_t cudaMallocManaged(T**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t*) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, void*, void*, size_t) { return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = 0) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return cudaSuccess; }
`);

  const allKernelsPath = join(tmp, "spear_emit_all.cu");
  writeFileSync(
    allKernelsPath,
    [
      '#include "cuda_runtime.h"',
      gb10Ieee.code,
      gb10Fast.code,
      riskyCuda.code,
      bf16.code,
      se3.code,
      dq.code,
    ].join("\n\n"),
  );
  execFileSync("g++", ["-x", "c++", "-std=c++17", "-fsyntax-only", `-I${stubDir}`, allKernelsPath]);

  // Also strip triple-chevron launches from spear_gb10_bench.cu to syntax-check the full harness C++17 code!
  const benchRaw = readFileSync("cuda/spear_gb10_bench.cu", "utf8");
  const benchStripped = benchRaw.replace(/<<<[^>]*>>>/g, "");
  const benchCheckPath = join(tmp, "bench_syntax.cpp");
  writeFileSync(benchCheckPath, benchStripped);
  execFileSync("g++", ["-x", "c++", "-std=c++17", "-fsyntax-only", `-I${stubDir}`, benchCheckPath]);

  console.log(
    `PASS: cuda-gb10-emitters vec4=ok bf16x2=ok fused_se3(saved=${se3.opsSaved},24B->16B) dequant4=ok triton=py_compile_ok g++_stub_syntax=ok gpu_runtime=unverified`,
  );
}

function testReceiptEvaluator(tmp: string): void {
  const okPath = join(tmp, "receipt_ok.json");
  writeFileSync(okPath, JSON.stringify({
    backend: "cuda",
    gpu: "SYNTHETIC_TEST_STUB",
    sm: "sm_121",
    free_mib: 4096,
    total_mib: 124608,
    peak_gbs_ref: 273,
    workloads: [
      { name: "silu_bf16x2_uint4_vs_ieee", status: "OK", base_ms: 0.5, opt_ms: 0.25, speedup: 2.0, eff_gbs: 268.0, max_err: 0.01, mismatches: 0, false_neg: 0 },
      { name: "silu_fp32_vec4_vs_fastexp", status: "OK", base_ms: 0.5, opt_ms: 0.49, speedup: 1.02, eff_gbs: 260.0, max_err: 0.01, mismatches: 0, false_neg: 0 },
    ],
    pass: true,
  }));
  const out = execFileSync("python3", ["scripts/eval-gb10-receipt.py", okPath], { encoding: "utf8" });
  assert(out.includes("GO=1") && out.includes("NO-GO=1") && out.includes("FAIL=0"), `unexpected evaluator output: ${out}`);

  const badPath = join(tmp, "receipt_bad.json");
  writeFileSync(badPath, JSON.stringify({
    backend: "cuda",
    gpu: "SYNTHETIC_TEST_STUB",
    sm: "sm_121",
    free_mib: 4096,
    total_mib: 124608,
    workloads: [
      { name: "learned_index_cdf_4m", status: "OK", base_ms: 1.0, opt_ms: 0.2, speedup: 5.0, eff_gbs: 100.0, max_err: 0.0, mismatches: 1, false_neg: 0 },
    ],
    pass: true,
  }));
  let failedAsExpected = false;
  try {
    execFileSync("python3", ["scripts/eval-gb10-receipt.py", badPath], { stdio: "pipe" });
  } catch {
    failedAsExpected = true;
  }
  assert(failedAsExpected, "eval-gb10-receipt.py must exit non-zero when mismatches > 0");
  console.log("PASS: eval-gb10-receipt go/nogo/mismatch-veto=ok");
}

async function testBundledMcpGb10Targets(): Promise<void> {
  const child = spawn(process.execPath, ["packages/spear-mcp/dist/server.mjs"], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  const rl = createInterface({ input: child.stdout });
  const pending = new Map<number, (v: any) => void>();
  rl.on("line", (line) => {
    try {
      const msg = JSON.parse(line);
      if (typeof msg.id === "number" && pending.has(msg.id)) {
        pending.get(msg.id)!(msg);
        pending.delete(msg.id);
      }
    } catch { /* ignore */ }
  });
  let seq = 1;
  const call = (method: string, params: Record<string, unknown>) =>
    new Promise<any>((resolve) => {
      const id = seq++;
      pending.set(id, resolve);
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });

  try {
    await call("initialize", { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "test", version: "1" } });
    const res = await call("tools/call", {
      name: "emit_fast",
      arguments: { formula: "x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))", lo: -6, hi: 6, target: "all" },
    });
    assert(!res.result.isError);
    const data = JSON.parse(res.result.content[0].text);
    assert(typeof data.cuda_gb10 === "string" && data.cuda_gb10.includes("float4"));
    assert(typeof data.cuda_bf16 === "string" && data.cuda_bf16.includes("__nv_bfloat162"));
    assert(typeof data.cuda_fused === "string" && data.cuda_fused.includes("out_out0[i] ="));
    assert(typeof data.cuda_dequant4 === "string" && data.cuda_dequant4.includes("uchar4"));
    assert(typeof data.triton_gb10 === "string" && data.triton_gb10.includes("@triton.autotune("));
    assert.equal(data.gpu_runtime, "unverified");

    const resFused = await call("tools/call", {
      name: "emit_fast",
      arguments: {
        formulas: ["0.5 - 0.041667 * x^2 + 0.001389 * x^4", "0.166667 - 0.008333 * x^2 + 0.000198 * x^4"],
        lo: -1,
        hi: 1,
        target: "cuda_fused",
      },
    });
    assert(!resFused.result.isError);
    const fusedData = JSON.parse(resFused.result.content[0].text);
    assert(fusedData.cuda_fused_ops_saved > 0 && fusedData.gpu_runtime === "unverified");
    console.log("PASS: mcp-emit-fast-gb10 cuda_gb10=ok cuda_bf16=ok cuda_fused=ok cuda_dequant4=ok triton_gb10=ok gpu_runtime=unverified");
  } finally {
    child.kill();
    rl.close();
  }
}

async function main(): Promise<void> {
  const tmp = mkdtempSync(join(tmpdir(), "spear-gb10-"));
  try {
    testRooflineProfile();
    testCudaEmitters(tmp);
    testReceiptEvaluator(tmp);
    await testBundledMcpGb10Targets();
    console.log("test-cuda-gb10-codegen: ALL CHECKS PASSED (gpu_runtime=unverified)");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
