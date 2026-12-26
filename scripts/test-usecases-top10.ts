#!/usr/bin/env -S npx tsx
// End-to-end verification & hardware benchmark suite for SPEAR Top 10 use cases:
//   1. Drift guard (include/usecases/*.h, include/spear_usecases.h, docs/spear-wasm-simd-pack.js)
//   2. UC1: autotuneKernel() + emitXlFastSnippet() (optional --require-rust)
//   3. C99 standalone compile (-std=c99 -Wall -Werror -O3 -march=native; + -Wpedantic on MCU)
//      + umbrella include/spear_usecases.h runtime harness verifying UC2, UC4, UC5, UC6, UC7, UC8, UC9, UC10(MCU)
//   4. UC3: docs/spear-wasm-simd-pack.js (0 imports on all 5 kernels, diffScal=0, maxErr64 < 1e-4, in-place >= 2.0x)
//   5. UC10: createRealtimeJitKernel() (maxDiff === 0, >= 5.0x on aces_fit & uncharted2_tonemap)

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { evaluateNode, parseFormula } from "../src/lib/spear/engine.js";
import { findSpearRsBinary } from "../src/lib/spear/rust-bridge.js";
import {
  autotuneKernel,
  createRealtimeJitKernel,
  generateAllUsecaseArtifacts,
} from "../src/lib/spear/usecases.js";

const root = resolve(fileURLToPath(new URL("..", import.meta.url)));
const requireRust = process.argv.includes("--require-rust");

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1];
}

function checkDrift(): void {
  const expected = generateAllUsecaseArtifacts();
  const keys = Object.keys(expected);
  for (const rel of keys) {
    const abs = join(root, ...rel.split("/"));
    assert(existsSync(abs), `missing generated artifact: ${rel}`);
    const actual = readFileSync(abs, "utf8");
    assert.equal(actual, expected[rel], `artifact drift detected on ${rel} (run: npx tsx scripts/gen-usecases.ts)`);
  }
  console.log(`PASS: usecases-drift artifacts=${keys.length}/${keys.length} up_to_date`);
}

function checkUc1Autotune(): void {
  const hasRust = findSpearRsBinary() !== null;
  if (requireRust) assert(hasRust, "--require-rust set, but spear-rs release binary was not found");
  const backend = hasRust ? "rust" : "ts";
  const res = autotuneKernel("x / (1 + exp(-x))", {
    varName: "x",
    domain: [-6, 6],
    rows: 400,
    generations: 60,
    populationSize: 120,
    seed: 42,
    backend,
    threads: 4,
    fnName: "spear_silu_tuned",
    verifySpeed: true,
    algebraicOnly: true,
  });
  assert(res.r2 > 0.99, `UC1 r2 too low: ${res.r2}`);
  assert(res.xlSnippet.includes("@spear_fast"), "UC1 missing @spear_fast XL annotation");
  assert(res.c99Code.includes("void spear_silu_tuned("), "UC1 missing C99 entry point");
  if (res.wallClock) {
    assert(res.wallClock.nsPerElem > 0, "UC1 invalid wallClock timing");
  }
  if (res.wasmSimdBytes) {
    const mod = new WebAssembly.Module(res.wasmSimdBytes as BufferSource);
    assert.equal(WebAssembly.Module.imports(mod).length, 0, "UC1 WASM SIMD128 must have 0 imports");
  }
  console.log(
    `PASS: uc1-autotune backend=${res.backendUsed} r2=${res.r2.toFixed(5)} evolve=${res.evolveMs.toFixed(1)}ms rails=${res.rails.elidedCount}/${res.rails.totalGuardedOps} wc=${res.wallClock ? `${res.wallClock.nsPerElem.toFixed(3)}ns(${res.wallClock.source})` : "none"} wasm_simd=${res.wasmSimdBytes ? `${res.wasmSimdBytes.length}B` : "n/a"}`,
  );
}

function checkC99HeadersAndHarness(): void {
  const tmp = mkdtempSync(join(tmpdir(), "spear-uc-c99-"));
  const incDir = join(root, "include");
  try {
    const headers = [
      "usecases/spear_common.h",
      "usecases/spear_fast_kernels.h",
      "usecases/spear_learned_index.h",
      "usecases/spear_se3_fused.h",
      "usecases/spear_codec_4bit.h",
      "usecases/spear_autograd_h1.h",
      "usecases/spear_certified_filter.h",
      "usecases/spear_kv_draft_policy.h",
      "usecases/spear_mcu_solvers.h",
      "spear_usecases.h",
    ];
    for (const h of headers) {
      const stub = join(tmp, "stub.c");
      writeFileSync(stub, `#include "${h}"\nint main(void) { return 0; }\n`);
      const flags = ["-std=c99", "-Wall", "-Werror", "-O3", "-march=native", `-I${incDir}`];
      if (h === "usecases/spear_mcu_solvers.h") flags.push("-Wpedantic");
      execFileSync("gcc", [...flags, stub, "-lm", "-o", join(tmp, "stub_bin")], { stdio: "pipe" });
    }
    console.log(`PASS: c99-standalone headers=${headers.length}/${headers.length} (-std=c99 -Wall -Werror, MCU + -Wpedantic)`);

    // Unified runtime + hardware benchmark harness (using -O3 -march=native so AVX2/FMA paths engage)
    const harnessPath = join(tmp, "harness.c");
    const harnessBin = join(tmp, "harness_bin");
    const src = `
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "spear_usecases.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static size_t std_lower_bound(const float * restrict keys, size_t n, float q) {
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static void silu_libm(const float * restrict x, float * restrict y, size_t n) {
    for (size_t i = 0u; i < n; ++i) y[i] = x[i] / (1.0f + expf(-x[i]));
}

static void bf16_silu_libm(const uint16_t * restrict xb, uint16_t * restrict ob, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        float x = spear_bf16_to_f32(xb[i]);
        ob[i] = spear_f32_to_bf16(x / (1.0f + expf(-x)));
    }
}

static void se3_unfused_libm(const float * restrict x, float * restrict b, float * restrict c, float * restrict d, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        float t = x[i], t2 = t * t;
        b[i] = (t2 > 1e-6f) ? (1.0f - cosf(t)) / t2 : 0.5f;
    }
    for (size_t i = 0u; i < n; ++i) {
        float t = x[i], t3 = t * t * t;
        c[i] = (t3 > 1e-6f || t3 < -1e-6f) ? (t - sinf(t)) / t3 : 0.166666667f;
    }
    for (size_t i = 0u; i < n; ++i) {
        float t = x[i];
        d[i] = (fabsf(t) > 1e-2f) ? (1.0f / (t * t) - (1.0f + cosf(t)) / (2.0f * t * sinf(t))) : 0.083333333f;
    }
}

static void silu_fb_libm_shared(const float * restrict x, float * restrict y, float * restrict dy, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        float s = 1.0f / (1.0f + expf(-x[i]));
        y[i] = x[i] * s;
        dy[i] = s + x[i] * s * (1.0f - s);
    }
}

int main(void) {
    const size_t N = 1u << 20; /* 1M elements */
    float *x = (float*)malloc(N * sizeof(float));
    float *y0 = (float*)malloc(N * sizeof(float));
    float *y1 = (float*)malloc(N * sizeof(float));
    float *y2 = (float*)malloc(N * sizeof(float));
    uint16_t *xb = (uint16_t*)malloc(N * sizeof(uint16_t));
    uint16_t *ob = (uint16_t*)malloc(N * sizeof(uint16_t));
    volatile double sink = 0.0;

    /* UC2: FP32 & BF16 SiLU */
    for (size_t i = 0u; i < N; ++i) {
        float v = -6.0f + 12.0f * (float)i / (float)(N - 1u);
        x[i] = v;
        xb[i] = spear_f32_to_bf16(v);
    }
    silu_libm(x, y0, N);
    double t0 = now_ns();
    for (int r = 0; r < 6; ++r) { x[r] += 1e-7f; silu_libm(x, y0, N); __asm__ volatile("":"+m"(*y0)::"memory"); sink += y0[N - 1 - r]; }
    double t_silu_libm = (now_ns() - t0) / ((double)N * 6.0);

    spear_fast_silu_f32(x, y1, N);
    t0 = now_ns();
    for (int r = 0; r < 6; ++r) { x[r] += 1e-7f; spear_fast_silu_f32(x, y1, N); __asm__ volatile("":"+m"(*y1)::"memory"); sink += y1[N - 1 - r]; }
    double t_silu_fast = (now_ns() - t0) / ((double)N * 6.0);

    float max_silu_err = 0.0f;
    for (size_t i = 0u; i < N; i += 64u) {
        float e = fabsf(y0[i] - y1[i]);
        if (e > max_silu_err) max_silu_err = e;
    }

    bf16_silu_libm(xb, ob, N);
    t0 = now_ns();
    for (int r = 0; r < 6; ++r) { xb[r] ^= 1u; bf16_silu_libm(xb, ob, N); __asm__ volatile("":"+m"(*ob)::"memory"); sink += ob[N - 1 - r]; }
    double t_bf16_libm = (now_ns() - t0) / ((double)N * 6.0);

    spear_bf16_silu_stream(xb, ob, N);
    t0 = now_ns();
    for (int r = 0; r < 6; ++r) { xb[r] ^= 1u; spear_bf16_silu_stream(xb, ob, N); __asm__ volatile("":"+m"(*ob)::"memory"); sink += ob[N - 1 - r]; }
    double t_bf16_fast = (now_ns() - t0) / ((double)N * 6.0);

    printf("UC2 f32_libm=%.4f f32_fast=%.4f f32_sp=%.2f max_err=%.4f bf16_libm=%.4f bf16_fast=%.4f bf16_sp=%.2f\\n",
           t_silu_libm, t_silu_fast, t_silu_libm / t_silu_fast, max_silu_err,
           t_bf16_libm, t_bf16_fast, t_bf16_libm / t_bf16_fast);

    /* UC4: Learned CDF index over 1M skewed keys, 50K queries */
    float *keys = (float*)malloc(N * sizeof(float));
    for (size_t i = 0u; i < N; ++i) {
        float u = (float)i / (float)(N - 1u);
        keys[i] = 100.0f + 900.0f * u * u;
    }
    const size_t exact_err = spear_learned_compute_err_f32(keys, N);
    const size_t Q = 50000u;
    float *qs = (float*)malloc(Q * sizeof(float));
    uint32_t st = 123456789u;
    for (size_t i = 0u; i < Q; ++i) {
        st = st * 1664525u + 1013904223u;
        float u = (float)(st >> 8) / 16777216.0f;
        qs[i] = 99.0f + 902.0f * u;
    }
    size_t mismatches = 0u;
    size_t acc_std = 0u, acc_lrn = 0u;
    t0 = now_ns();
    for (size_t i = 0u; i < Q; ++i) acc_std += std_lower_bound(keys, N, qs[i]);
    double t_bsearch = (now_ns() - t0) / (double)Q;
    t0 = now_ns();
    for (size_t i = 0u; i < Q; ++i) acc_lrn += spear_learned_lower_bound_f32(keys, N, qs[i], exact_err);
    double t_learned = (now_ns() - t0) / (double)Q;
    for (size_t i = 0u; i < Q; ++i) {
        if (std_lower_bound(keys, N, qs[i]) != spear_learned_lower_bound_f32(keys, N, qs[i], exact_err)) ++mismatches;
    }
    sink += (double)(acc_std ^ acc_lrn);
    printf("UC4 bsearch_ns=%.2f learned_ns=%.2f sp=%.2f err_win=%zu mismatches=%zu\\n",
           t_bsearch, t_learned, t_bsearch / t_learned, exact_err, mismatches);
    free(keys); free(qs);

    /* UC5: SE(3) fused CSE triplet */
    for (size_t i = 0u; i < N; ++i) x[i] = -1.0f + 2.0f * (float)i / (float)(N - 1u);
    x[0] = 0.0f;
    se3_unfused_libm(x, y0, y1, y2, N);
    t0 = now_ns();
    for (int r = 0; r < 4; ++r) { se3_unfused_libm(x, y0, y1, y2, N); __asm__ volatile("":"+m"(*y0),"+m"(*y1),"+m"(*y2)::"memory"); sink += y0[N - 1 - r]; }
    double t_se3_libm = (now_ns() - t0) / ((double)N * 4.0);

    float *sb = (float*)malloc(N * sizeof(float));
    float *sc = (float*)malloc(N * sizeof(float));
    float *sd = (float*)malloc(N * sizeof(float));
    spear_se3_coeffs_fused_f32(x, sb, sc, sd, N);
    t0 = now_ns();
    for (int r = 0; r < 4; ++r) { spear_se3_coeffs_fused_f32(x, sb, sc, sd, N); __asm__ volatile("":"+m"(*sb),"+m"(*sc),"+m"(*sd)::"memory"); sink += sb[N - 1 - r]; }
    double t_se3_fast = (now_ns() - t0) / ((double)N * 4.0);

    float se3_max_err = 0.0f;
    int se3_finite_zero = isfinite(sb[0]) && isfinite(sc[0]) && isfinite(sd[0]);
    for (size_t i = 1u; i < N; i += 64u) {
        if (fabsf(x[i]) < 0.05f) continue;
        float eb = fabsf(y0[i] - sb[i]);
        float ec = fabsf(y1[i] - sc[i]);
        float ed = fabsf(y2[i] - sd[i]);
        if (eb > se3_max_err) se3_max_err = eb;
        if (ec > se3_max_err) se3_max_err = ec;
        if (ed > se3_max_err) se3_max_err = ed;
    }
    printf("UC5 se3_libm=%.4f se3_fused=%.4f sp=%.2f finite0=%d max_err=%.6f\\n",
           t_se3_libm, t_se3_fast, t_se3_libm / t_se3_fast, se3_finite_zero, se3_max_err);
    free(sb); free(sc); free(sd);

    /* UC6: 4-bit Laplacian dequant & 8-bit DPCM round-trip */
    const size_t C6 = 4096u;
    uint8_t *packed = (uint8_t*)malloc((C6 / 2u) * sizeof(uint8_t));
    float *dq_out = (float*)malloc(C6 * sizeof(float));
    float *sig = (float*)malloc(C6 * sizeof(float));
    int32_t *qres = (int32_t*)malloc(C6 * sizeof(int32_t));
    float seed_buf[3];
    float *dec = (float*)malloc(C6 * sizeof(float));
    for (size_t i = 0u; i < C6 / 2u; ++i) packed[i] = (uint8_t)(((i * 7u) & 0x0Fu) | (((i * 11u) & 0x0Fu) << 4));
    spear_dequant4_laplacian_stream(packed, dq_out, C6, 1.0f);
    int dq_ok = 1;
    for (size_t i = 0u; i < C6; ++i) if (!isfinite(dq_out[i])) dq_ok = 0;
    for (size_t i = 0u; i < C6; ++i) sig[i] = expf(-0.0005f * (float)i) * sinf((float)i * 0.08f);
    const float delta = 0.01f;
    spear_dpcm8_encode(sig, qres, seed_buf, C6, delta);
    spear_dpcm8_decode(qres, seed_buf, dec, C6, delta);
    float dpcm_max_err = 0.0f;
    for (size_t i = 0u; i < C6; ++i) {
        float e = fabsf(sig[i] - dec[i]);
        if (e > dpcm_max_err) dpcm_max_err = e;
    }
    printf("UC6 dq_finite=%d dpcm_max_err=%.6f delta=%.6f\\n", dq_ok, dpcm_max_err, delta);
    free(packed); free(dq_out); free(sig); free(qres); free(dec);

    /* UC7: Sobolev H1 fwd+bwd CSE fusion */
    for (size_t i = 0u; i < N; ++i) x[i] = -5.0f + 10.0f * (float)i / (float)(N - 1u);
    silu_fb_libm_shared(x, y0, y1, N);
    t0 = now_ns();
    for (int r = 0; r < 6; ++r) { x[r] += 1e-7f; silu_fb_libm_shared(x, y0, y1, N); __asm__ volatile("":"+m"(*y0),"+m"(*y1)::"memory"); sink += y0[N - 1 - r]; }
    double t_fb_libm = (now_ns() - t0) / ((double)N * 6.0);

    float *fy = (float*)malloc(N * sizeof(float));
    float *fdy = (float*)malloc(N * sizeof(float));
    spear_silu_fwd_bwd_f32(x, fy, fdy, N);
    t0 = now_ns();
    for (int r = 0; r < 6; ++r) { x[r] += 1e-7f; spear_silu_fwd_bwd_f32(x, fy, fdy, N); __asm__ volatile("":"+m"(*fy),"+m"(*fdy)::"memory"); sink += fy[N - 1 - r]; }
    double t_fb_fast = (now_ns() - t0) / ((double)N * 6.0);
    float fb_err_f = 0.0f, fb_err_dy = 0.0f;
    for (size_t i = 0u; i < N; i += 64u) {
        float ef = fabsf(y0[i] - fy[i]);
        float ed = fabsf(y1[i] - fdy[i]);
        if (ef > fb_err_f) fb_err_f = ef;
        if (ed > fb_err_dy) fb_err_dy = ed;
    }
    printf("UC7 fb_libm=%.4f fb_fast=%.4f sp=%.2f err_f=%.4f err_dy=%.4f\\n",
           t_fb_libm, t_fb_fast, t_fb_libm / t_fb_fast, fb_err_f, fb_err_dy);
    free(fy); free(fdy);

    /* UC8: Certified B&B fast-reject filter (0 false negatives) */
    const size_t P = 100000u;
    float *px = (float*)malloc(P * sizeof(float));
    uint8_t *keep = (uint8_t*)malloc(P);
    for (size_t i = 0u; i < P; ++i) px[i] = -3.0f + 6.0f * (float)i / (float)(P - 1u);
    size_t pruned = 0u, fn = 0u;
    const float thr = 0.5f;
    spear_topk_fast_reject_f32(px, P, thr, keep, &pruned);
    for (size_t i = 0u; i < P; ++i) {
        float exact = expf(-(px[i] * px[i]));
        if (exact >= thr && keep[i] == 0u) ++fn;
    }
    printf("UC8 fn=%zu pruned=%zu total=%zu prune_pct=%.2f\\n", fn, pruned, P, 100.0 * (double)pruned / (double)P);
    free(px); free(keep);

    /* UC9: Draft law OOD bounds + 2-col KV eviction policy */
    int ood_ok = 1;
    const float tests[6] = { -10.0f, 0.0f, 0.5f, 0.99f, 10.0f, 1e6f };
    for (int i = 0; i < 6; ++i) {
        float k = spear_draft_next_k(tests[i], tests[(i + 2) % 6]);
        if (!isfinite(k) || k < 1.0f || k > 16.0f) ood_ok = 0;
    }
    const size_t K9 = 1024u;
    float *ka = (float*)malloc(K9 * sizeof(float));
    float *kr = (float*)malloc(K9 * sizeof(float));
    float *ks = (float*)malloc(K9 * sizeof(float));
    for (size_t i = 0u; i < K9; ++i) { ka[i] = expf(-3.5f * (float)i / (float)K9); kr[i] = (float)i / (float)K9; }
    spear_kv_evict_score_2col(ka, kr, ks, K9);
    int kv_ok = 1;
    for (size_t i = 0u; i < K9; ++i) if (!isfinite(ks[i])) kv_ok = 0;
    printf("UC9 draft_ood_ok=%d kv_ok=%d\\n", ood_ok, kv_ok);
    free(ka); free(kr); free(ks);

    /* UC10: MCU O(1) solvers */
    int mcu_ok = isfinite(spear_mcu_aces_tonemap_f32(1.0f))
              && isfinite(spear_mcu_uncharted2_f32(1.0f))
              && isfinite(spear_mcu_kerr_deflection_f32(5.0f))
              && isfinite(spear_mcu_damped_osc_f32(2.0f))
              && isfinite(spear_mcu_ik_reach_f32(1.4f, 1.0f, 1.0f))
              && isfinite(spear_mcu_gaussian_cdf_f32(0.0f));
    float cdf0_err = fabsf(spear_mcu_gaussian_cdf_f32(0.0f) - 0.5f);
    float ik_err = fabsf(spear_mcu_ik_reach_f32(sqrtf(2.0f), 1.0f, 1.0f) - 1.5707963f);
    printf("UC10 mcu_ok=%d cdf0_err=%.7f ik_err=%.7f sink=%.2f\\n", mcu_ok, cdf0_err, ik_err, sink);

    free(x); free(y0); free(y1); free(y2); free(xb); free(ob);
    return 0;
}
`;
    writeFileSync(harnessPath, src);
    execFileSync("gcc", ["-O3", "-march=native", `-I${incDir}`, harnessPath, "-lm", "-o", harnessBin], { stdio: "inherit" });
    const out = execFileSync(harnessBin, { encoding: "utf8" }).trim();
    for (const line of out.split("\n")) console.log("  " + line);

    const parseLine = (prefix: string): Record<string, number> => {
      const line = out.split("\n").find((l) => l.startsWith(prefix + " "));
      assert(line, `missing harness output for ${prefix}`);
      const m: Record<string, number> = {};
      for (const tok of line.split(" ").slice(1)) {
        const [k, v] = tok.split("=");
        m[k] = Number(v);
      }
      return m;
    };

    const u2 = parseLine("UC2");
    assert(u2.f32_sp >= 3.0, `UC2 f32 speedup ${u2.f32_sp}x < 3.0x`);
    assert(u2.bf16_sp >= 2.5, `UC2 bf16 speedup ${u2.bf16_sp}x < 2.5x`);
    assert(u2.max_err < 0.25, `UC2 silu max_err too high: ${u2.max_err}`);

    const u4 = parseLine("UC4");
    assert.equal(u4.mismatches, 0, `UC4 learned index mismatches=${u4.mismatches}`);
    assert(u4.sp >= 1.3, `UC4 learned index speedup ${u4.sp}x < 1.3x`);

    const u5 = parseLine("UC5");
    assert.equal(u5.finite0, 1, "UC5 SE(3) not finite at theta=0");
    assert(u5.max_err < 5e-4, `UC5 SE(3) max_err ${u5.max_err} >= 5e-4`);
    assert(u5.sp >= 3.0, `UC5 SE(3) speedup ${u5.sp}x < 3.0x`);

    const u6 = parseLine("UC6");
    assert.equal(u6.dq_finite, 1, "UC6 dequant non-finite");
    assert(u6.dpcm_max_err <= u6.delta * 0.55, `UC6 DPCM err ${u6.dpcm_max_err} > 0.55*delta`);

    const u7 = parseLine("UC7");
    assert(u7.sp >= 2.0, `UC7 fwd+bwd speedup ${u7.sp}x < 2.0x`);
    assert(u7.err_f < 0.25 && u7.err_dy < 0.25, `UC7 accuracy err_f=${u7.err_f} err_dy=${u7.err_dy}`);

    const u8 = parseLine("UC8");
    assert.equal(u8.fn, 0, `UC8 false negatives=${u8.fn}`);
    assert(u8.prune_pct >= 30.0, `UC8 prune_pct=${u8.prune_pct}% < 30%`);

    const u9 = parseLine("UC9");
    assert.equal(u9.draft_ood_ok, 1, "UC9 draft controller out of [1,16] or non-finite");
    assert.equal(u9.kv_ok, 1, "UC9 kv eviction score non-finite");

    const u10 = parseLine("UC10");
    assert.equal(u10.mcu_ok, 1, "UC10 MCU non-finite");
    assert(u10.cdf0_err < 1e-6 && u10.ik_err < 1e-5, `UC10 accuracy cdf0=${u10.cdf0_err} ik=${u10.ik_err}`);

    console.log("PASS: c99-harness UC2/UC4/UC5/UC6/UC7/UC8/UC9/UC10 verified");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

async function checkUc3WasmSimdPack(): Promise<void> {
  const packUrl = pathToFileURL(join(root, "docs", "spear-wasm-simd-pack.js")).href;
  const mod = await import(packUrl) as {
    SPEAR_WASM_SIMD_KERNELS: Array<{ id: string; formula: string; domain: [number, number] }>;
    loadSpearWasmSimd: (id: string) => Promise<{
      meta: { id: string; formula: string; domain: [number, number] };
      simdBytes: Uint8Array;
      scalarBytes: Uint8Array;
      simd: { run: (inputs: Float32Array[], out: Float32Array) => void };
      scalar: { run: (inputs: Float32Array[], out: Float32Array) => void };
    }>;
    benchSpearWasmSimd: (id: string, n?: number, reps?: number) => Promise<{
      id: string;
      diffScal: number;
      inPlaceSpeedup: number;
      withCopySpeedup: number;
      simdBytes: number;
      scalarBytes: number;
    }>;
  };
  assert.equal(mod.SPEAR_WASM_SIMD_KERNELS.length, 5, "expected 5 WASM SIMD128 kernels");
  const N = 4099;
  for (const spec of mod.SPEAR_WASM_SIMD_KERNELS) {
    const loaded = await mod.loadSpearWasmSimd(spec.id);
    assert.equal(WebAssembly.Module.imports(new WebAssembly.Module(loaded.simdBytes as BufferSource)).length, 0);
    assert.equal(WebAssembly.Module.imports(new WebAssembly.Module(loaded.scalarBytes as BufferSource)).length, 0);
    const [lo, hi] = spec.domain;
    const x32 = new Float32Array(N);
    const x64 = new Float64Array(N);
    for (let i = 0; i < N; i++) { x32[i] = lo + ((hi - lo) * i) / (N - 1); x64[i] = x32[i]; }
    const outSimd = new Float32Array(N);
    const outScal = new Float32Array(N);
    loaded.simd.run([x32], outSimd);
    loaded.scalar.run([x32], outScal);
    const ref64 = evaluateNode(parseFormula(spec.formula), { x: x64 }, N);
    let diffScal = 0, maxErr64 = 0;
    for (let i = 0; i < N; i++) {
      diffScal = Math.max(diffScal, Math.abs(outSimd[i] - outScal[i]));
      maxErr64 = Math.max(maxErr64, Math.abs(outSimd[i] - ref64[i]));
    }
    assert.equal(diffScal, 0, `UC3 ${spec.id} diffScal=${diffScal}`);
    assert(maxErr64 < 1e-4, `UC3 ${spec.id} maxErr64=${maxErr64}`);
  }
  const b = await mod.benchSpearWasmSimd("silu_fast", 65539, 150);
  assert(b.inPlaceSpeedup >= 2.0, `UC3 silu_fast in-place speedup ${b.inPlaceSpeedup.toFixed(2)}x < 2.0x`);
  console.log(
    `PASS: uc3-wasm-simd-pack kernels=5 imports=0 silu_fast(bytes=${b.simdBytes}/${b.scalarBytes}, inPlace=${b.inPlaceSpeedup.toFixed(2)}x, withCopy=${b.withCopySpeedup.toFixed(2)}x, diffScal=${b.diffScal})`,
  );
}

function checkUc10RealtimeJit(): void {
  const N = 4096;
  const reps = 200;
  const x = new Float64Array(N);
  for (let i = 0; i < N; i++) x[i] = (4 * i) / (N - 1);
  const vars = { x };
  const out = new Float64Array(N);
  const targets = [
    { id: "aces_fit", formula: "(x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)" },
    { id: "uncharted2_tonemap", formula: "((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.5) + 0.06)) - 0.0666667" },
  ];
  const parts: string[] = [];
  for (const t of targets) {
    const node = parseFormula(t.formula);
    const k = createRealtimeJitKernel(node, ["x"], N);
    const ref = evaluateNode(node, vars, N);
    k.processBlock([x], out);
    let maxDiff = 0;
    for (let i = 0; i < N; i++) maxDiff = Math.max(maxDiff, Math.abs(out[i] - ref[i]));
    assert.equal(maxDiff, 0, `UC10 JIT parity mismatch on ${t.id}: ${maxDiff}`);
    for (let r = 0; r < 10; r++) { evaluateNode(node, vars, N); k.processBlock([x], out); }
    const treeSamples: number[] = [];
    const jitSamples: number[] = [];
    for (let p = 0; p < 5; p++) {
      const t0 = performance.now();
      for (let r = 0; r < reps; r++) evaluateNode(node, vars, N);
      treeSamples.push(performance.now() - t0);
      const t1 = performance.now();
      for (let r = 0; r < reps; r++) k.processBlock([x], out);
      jitSamples.push(performance.now() - t1);
    }
    const sp = median(treeSamples) / median(jitSamples);
    assert(sp >= 5.0, `UC10 JIT speedup on ${t.id} ${sp.toFixed(2)}x < 5.0x`);
    parts.push(`${t.id}=${sp.toFixed(2)}x`);
  }
  console.log(`PASS: uc10-realtime-jit maxDiff=0 ${parts.join(" ")}`);
}

async function main(): Promise<void> {
  const sections: Array<[string, () => void | Promise<void>]> = [
    ["usecases-drift", checkDrift],
    ["uc1-autotune", checkUc1Autotune],
    ["c99-headers-and-harness", checkC99HeadersAndHarness],
    ["uc3-wasm-simd-pack", checkUc3WasmSimdPack],
    ["uc10-realtime-jit", checkUc10RealtimeJit],
  ];
  const errors: string[] = [];
  for (const [name, fn] of sections) {
    try {
      await fn();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error(`FAIL: ${name}: ${msg}`);
      errors.push(`${name}: ${msg}`);
    }
  }
  if (errors.length > 0) {
    throw new Error(`${errors.length} check(s) failed:\n- ${errors.join("\n- ")}`);
  }
  console.log("test-usecases-top10: ALL CHECKS PASSED");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
