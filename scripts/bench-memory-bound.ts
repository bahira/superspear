// Real hardware L1 vs DRAM memory-bound benchmark for SPEAR memory primitives.
// Compiles generated C99 kernels with `gcc -std=c99 -O3 -march=native` and
// measures wall-clock ns/elem and effective GB/s across L1 (4K) and DRAM (4M).
//
// Usage: npx tsx scripts/bench-memory-bound.ts
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseFormula } from "../src/lib/spear/engine";
import {
  discoverDequantizer,
  discoverMemoryAware,
  discoverMemoryPolicy,
  discoverPredictor,
  toFusedStreamC,
} from "../src/lib/spear/memory";

function makeRng(seed: number): () => number {
  let st = (seed >>> 0) || 1;
  return () => {
    st = (st + 0x6d2b79f5) >>> 0;
    let t = st;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function main(): void {
  const rng = makeRng(20261225);

  // (a) 4-bit algebraic dequantizer on Laplacian weights
  const samples = new Float64Array(4096);
  for (let i = 0; i < samples.length; i++) {
    const u = Math.max(1e-6, Math.min(1 - 1e-6, rng())) - 0.5;
    samples[i] = -0.35 * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
  }
  const dq = discoverDequantizer(samples, { bits: 4, generations: 60, populationSize: 120, seed: 7 });

  // (b) Column-drop Roofline discovery (3 cols -> 2 cols)
  const nFit = 400;
  const x = new Float64Array(nFit);
  const y = new Float64Array(nFit);
  const z = new Float64Array(nFit);
  const ys = new Float64Array(nFit);
  for (let i = 0; i < nFit; i++) {
    x[i] = -2 + 4 * rng();
    y[i] = -2 + 4 * rng();
    z[i] = -5 + 10 * rng();
    ys[i] = x[i] * x[i] + 0.5 * y[i];
  }
  const colDrop = discoverMemoryAware(
    { xs: { x, y, z }, ys },
    { generations: 70, populationSize: 120, transcendentals: false, seed: 42 },
  );

  // (c) 3-output fused CSE pass vs 3 unfused libm passes (vaektor SE(3) kernels)
  const fused = toFusedStreamC(
    [
      { name: "b", node: parseFormula("0.5 - (x^2 / 24) + (x^2 * x^2) / 720") },
      { name: "c", node: parseFormula("0.166667 - (x^2 / 120) + (x^2 * x^2) / 5040") },
      { name: "d", node: parseFormula("0.083333 + (x^2 / 720) + (x^3 / 30240)") },
    ],
    ["x"],
    { fnName: "se3_fused", reduce: "none" },
  );

  // (d) Closed-loop residual predictor
  const series = new Float64Array(2048);
  for (let i = 0; i < series.length; i++) {
    const t = i * 0.08;
    series[i] = Math.exp(-0.0005 * i) * Math.sin(t) + 0.15 * Math.cos(0.35 * t);
  }
  const pred = discoverPredictor(series, { lags: 3, bits: 8, generations: 60, populationSize: 120, seed: 19 });

  // (e) Multi-budget eviction policy
  const trace = Array.from({ length: 256 }, (_, i) => {
    const attn = Math.exp(-3.5 * rng());
    const recency = i / 255;
    return { features: { attn, recency, noise_col: rng() }, importance: attn * (0.4 + 0.6 * recency), bytes: 64 };
  });
  const pol = discoverMemoryPolicy(trace, { budgets: [0.125, 0.25, 0.5], generations: 60, populationSize: 100, seed: 123 });

  const tmp = mkdtempSync(join(tmpdir(), "spear-mem-bench-"));
  try {
    const cPath = join(tmp, "bench_mem.c");
    const binPath = join(tmp, "bench_mem");
    const src = `
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

${dq.cCode}
${fused.code}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static volatile float sink = 0.0f;

static void se3_unfused_libm(const float * restrict x, float * restrict b, float * restrict c, float * restrict d, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float t = x[i];
        float t2 = t * t;
        b[i] = (t2 > 1e-6f) ? (1.0f - cosf(t)) / t2 : 0.5f;
    }
    for (size_t i = 0; i < n; ++i) {
        float t = x[i];
        float t3 = t * t * t;
        c[i] = (t3 > 1e-6f) ? (t - sinf(t)) / t3 : 0.166667f;
    }
    for (size_t i = 0; i < n; ++i) {
        float t = x[i];
        float t2 = t * t;
        d[i] = (t2 > 1e-6f) ? (1.0f - 0.5f * t * sinf(t) / (1.0f - cosf(t))) / t2 : 0.083333f;
    }
}

static void stream_f32_dot(const float * restrict a, float * restrict out, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] * scale;
}

static void col3_stream(const float * restrict x, const float * restrict y, const float * restrict z, float * restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * x[i] + 0.5f * y[i] + 0.0f * z[i];
}

static void col2_stream(const float * restrict x, const float * restrict y, float * restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * x[i] + 0.5f * y[i];
}

static void run_tier(const char *label, size_t n, int reps) {
    float *x = (float *)malloc(n * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    float *z = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));
    float *c = (float *)malloc(n * sizeof(float));
    float *d = (float *)malloc(n * sizeof(float));
    uint8_t *packed = (uint8_t *)malloc((n / 2) + 1);
    for (size_t i = 0; i < n; ++i) {
        x[i] = 0.05f + 2.5f * (float)(i & 1023u) / 1024.0f;
        y[i] = 0.1f + (float)(i & 255u) / 256.0f;
        z[i] = (float)(i & 511u) / 512.0f;
        if ((i & 1u) == 0u) packed[i >> 1] = (uint8_t)((i & 15u) | (((i + 5u) & 15u) << 4));
    }

    double t0, t1, ns_f32, ns_q4, ns_col3, ns_col2, ns_unfused, ns_fused;

    stream_f32_dot(x, b, n, 1.0f);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { stream_f32_dot(x, b, n, 1.0f + (float)r * 1e-6f); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_f32 = (t1 - t0) / ((double)n * reps);

    spear_dequant(packed, b, n, ${dq.scale.toFixed(6)}f);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { spear_dequant(packed, b, n, ${dq.scale.toFixed(6)}f + (float)r * 1e-6f); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_q4 = (t1 - t0) / ((double)n * reps);

    col3_stream(x, y, z, b, n);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { col3_stream(x, y, z, b, n); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_col3 = (t1 - t0) / ((double)n * reps);

    col2_stream(x, y, b, n);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { col2_stream(x, y, b, n); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_col2 = (t1 - t0) / ((double)n * reps);

    se3_unfused_libm(x, b, c, d, n);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { se3_unfused_libm(x, b, c, d, n); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_unfused = (t1 - t0) / ((double)n * reps);

    se3_fused(x, b, c, d, n);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { se3_fused(x, b, c, d, n); sink += b[r & (n - 1)]; }
    t1 = now_ns();
    ns_fused = (t1 - t0) / ((double)n * reps);

    printf("[%s N=%zu reps=%d]\\n", label, n, reps);
    printf("  dequant4_vs_fp32 : fp32=%.3f ns (%.2f GB/s in+out) | q4=%.3f ns (%.2f GB/s eff FP32) | speedup=%.2fx\\n",
           ns_f32, 8.0 / ns_f32, ns_q4, 8.0 / ns_q4, ns_f32 / ns_q4);
    printf("  col_drop_3_to_2  : col3=%.3f ns (%.2f GB/s) | col2=%.3f ns (%.2f GB/s) | speedup=%.2fx\\n",
           ns_col3, 16.0 / ns_col3, ns_col2, 12.0 / ns_col2, ns_col3 / ns_col2);
    printf("  se3_fuse_3_out   : unfused_libm=%.3f ns | fused_cse=%.3f ns | speedup=%.2fx\\n",
           ns_unfused, ns_fused, ns_unfused / ns_fused);

    free(x); free(y); free(z); free(b); free(c); free(d); free(packed);
}

int main(void) {
    run_tier("L1", 4096u, 2000);
    run_tier("DRAM", 4194304u, 8);
    if (sink == 123456.789f) printf("sink=%f\\n", sink);
    return 0;
}
`;
    writeFileSync(cPath, src);
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", cPath, "-lm", "-o", binPath]);
    const out = execFileSync(binPath, { encoding: "utf8" }).trim();

    console.log("=== SPEAR Memory-Bound Benchmark (gcc -std=c99 -O3 -march=native) ===");
    console.log(out);
    console.log("\n=== Discovery Summary ===");
    console.log(
      `  dequant-4bit   : rmse_spear=${dq.rmseSpear.toFixed(5)} vs uniform=${dq.rmseUniform.toFixed(5)} oracle=${dq.rmseLloydOracle.toFixed(5)} sqnr=${dq.sqnrDbSpear.toFixed(2)}dB (uni=${dq.sqnrDbUniform.toFixed(2)}dB) ratio=${dq.compressionRatio}x`,
    );
    console.log(`    formula      : ${dq.formula}`);
    console.log(
      `  col-drop       : r2=${colDrop.r2.toFixed(5)} dropped=[${colDrop.varsDropped.join(",")}] bytes_saved=${colDrop.bytesSavedPct.toFixed(1)}% formula=${colDrop.formula}`,
    );
    console.log(
      `  se3-cse-fusion : ops_saved=${fused.cse.opsSavedByCse} bindings=${fused.cse.bindings.length} traffic=${fused.bytesPerElemUnfused}B->${fused.bytesPerElemFused}B (${fused.trafficReductionRatio.toFixed(2)}x)`,
    );
    console.log(
      `  predictor      : spear=${pred.spearBits.toFixed(3)} bits vs delta1=${pred.delta1stBits.toFixed(3)} vs rawQ=${pred.rawQuantBits.toFixed(3)} (vs F32=${pred.compressionVsF32.toFixed(2)}x)`,
    );
    console.log(
      `  policy-multi   : oracle_ratio=${pol.meanOracleRatio.toFixed(4)} worst_margin=${pol.worstMarginOverRandom.toFixed(4)} dropped=[${pol.varsDropped.join(",")}] formula=${pol.formula}`,
    );
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main();
