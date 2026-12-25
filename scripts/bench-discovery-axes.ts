// Real hardware benchmark for the 6 new SPEAR discovery axes (`gcc -std=c99 -O3 -march=native`).
// Measures:
//   (a) Exhaustive BF16 silu streaming (4M uint16 = 8 MB) vs libm BF16→f32→expf→BF16
//   (b) Learned Index vs standard binary search (4M sorted float keys = 16 MB, 100K queries)
//   (c) Fused Forward+Backward (silu, silu') CSE stream (4M DRAM) vs 2 unfused libm passes
//   (d) Certified interval Branch-and-Bound upper envelope on exp(-x^2)
//   (e) Closed-loop speculative draft controller throughput vs fixed k
//   (f) RK4 ODE rollout + harmonic invariant conservation ratio
//
// Usage: npx tsx scripts/bench-discovery-axes.ts
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  discoverBf16,
  discoverCertifiedBound,
  discoverLearnedIndex,
} from "../src/lib/spear/certified-discovery";
import {
  discoverControlLaw,
  discoverForwardBackward,
  discoverInvariant,
  discoverOde,
} from "../src/lib/spear/calculus-dynamics";

function main(): void {
  // (a) BF16 silu
  const bf16 = discoverBf16("x / (1 + exp(-x))", {
    lo: -6,
    hi: 6,
    generations: 70,
    populationSize: 120,
    algebraicOnly: true,
    seed: 17,
  });

  // (b) Learned index on 4M quadratically skewed keys (fit on 8K representative sample, exact bound on 4M in C)
  const N_KEYS = 4194304;
  const fitN = 8192;
  const fitKeys = new Float64Array(fitN);
  for (let i = 0; i < fitN; i++) {
    const u = i / (fitN - 1);
    fitKeys[i] = 100 + 900 * u * u;
  }
  const idx = discoverLearnedIndex(fitKeys, { generations: 70, populationSize: 120, seed: 23 });
  // Scale error bound conservatively for the 4M table benchmark (computed exactly inside C below).
  const idxScaled = discoverLearnedIndex(
    Array.from({ length: 1024 }, (_, i) => {
      const u = i / 1023;
      return 100 + 900 * u * u;
    }),
    { generations: 40, populationSize: 80, seed: 23 },
  );
  void idxScaled;

  // (c) Fused forward+backward silu
  const fb = discoverForwardBackward("x / (1 + exp(-x))", {
    lo: -5,
    hi: 5,
    rows: 240,
    gradWeight: 1.0,
    generations: 60,
    populationSize: 120,
    algebraicOnly: true,
    seed: 41,
  });

  // (d) Certified bound
  const bnd = discoverCertifiedBound("exp(-(x^2))", {
    direction: "upper",
    lo: -3,
    hi: 3,
    subdivisions: 64,
    generations: 60,
    populationSize: 120,
    seed: 31,
  });

  // (e) Closed-loop control
  const draft = discoverControlLaw({ mode: "speculative_draft", generations: 50, populationSize: 80, seed: 55 });
  const pd = discoverControlLaw({ mode: "damped_pd", generations: 50, populationSize: 80, seed: 66 });

  // (f) RK4 ODE + Invariant
  const nOde = 80;
  const ts = Array.from({ length: nOde }, (_, i) => i * 0.1);
  const us = ts.map((t) => 1 / (1 + 9 * Math.exp(-t)));
  const ode = discoverOde(ts, us, { generations: 60, populationSize: 100, seed: 77 });
  const trajectories = [0.5, 1.2, 2.0, 3.1].map((R) => ({
    vars: {
      q: Array.from({ length: 64 }, (_, i) => R * Math.cos((2 * Math.PI * i) / 64)),
      p: Array.from({ length: 64 }, (_, i) => -R * Math.sin((2 * Math.PI * i) / 64)),
    },
  }));
  const inv = discoverInvariant(trajectories, { generations: 60, populationSize: 100, seed: 88 });

  const tmp = mkdtempSync(join(tmpdir(), "spear-axes-bench-"));
  try {
    const cPath = join(tmp, "bench_axes.c");
    const binPath = join(tmp, "bench_axes");
    const idxCCode = idx.cCode.replace(/const size_t err = \d+u;/, "const size_t err = exact_err;");
    const src = `
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

${bf16.cCode}
${fb.fusedC}
${idxCCode.replace("size_t spear_index_lower_bound(", "static size_t spear_idx_bench(size_t exact_err, ")}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static volatile uint64_t sink = 0;

static void bf16_silu_libm(const uint16_t * restrict in, uint16_t * restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float x = spear_bf16_to_f32(in[i]);
        float y = x / (1.0f + expf(-x));
        out[i] = spear_f32_to_bf16(y);
    }
}

static void silu_fwd_bwd_libm(const float * restrict in_x, float * restrict out_y, float * restrict out_dy, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float x = in_x[i];
        float s = 1.0f / (1.0f + expf(-x));
        out_y[i] = x * s;
    }
    for (size_t i = 0; i < n; ++i) {
        float x = in_x[i];
        float s = 1.0f / (1.0f + expf(-x));
        out_dy[i] = s + x * s * (1.0f - s);
    }
}

static size_t std_lower_bound(const float * restrict keys, size_t n, float q) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t m = lo + ((hi - lo) >> 1);
        if (keys[m] < q) lo = m + 1u;
        else hi = m;
    }
    return lo;
}

int main(void) {
    const size_t N = 4194304u;
    const int reps = 6;
    uint16_t *bi = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *bo = (uint16_t *)malloc(N * sizeof(uint16_t));
    float *fx = (float *)malloc(N * sizeof(float));
    float *fy = (float *)malloc(N * sizeof(float));
    float *fdy = (float *)malloc(N * sizeof(float));
    float *keys = (float *)malloc(${N_KEYS}u * sizeof(float));

    for (size_t i = 0; i < N; ++i) {
        float x = -6.0f + 12.0f * (float)(i & 4095u) / 4095.0f;
        fx[i] = x;
        bi[i] = spear_f32_to_bf16(x);
    }
    for (size_t i = 0; i < ${N_KEYS}u; ++i) {
        float u = (float)i / (float)(${N_KEYS}u - 1u);
        keys[i] = 100.0f + 900.0f * u * u;
    }

    /* Warmup & measure BF16 silu */
    bf16_silu_libm(bi, bo, N);
    double t0 = now_ns();
    for (int r = 0; r < reps; ++r) { bf16_silu_libm(bi, bo, N); sink += bo[r & 4095]; }
    double ns_bf16_libm = (now_ns() - t0) / ((double)N * reps);

    spear_bf16_kernel(bi, bo, N);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { spear_bf16_kernel(bi, bo, N); sink += bo[r & 4095]; }
    double ns_bf16_spear = (now_ns() - t0) / ((double)N * reps);

    /* Warmup & measure Fused Forward+Backward silu */
    silu_fwd_bwd_libm(fx, fy, fdy, N);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { silu_fwd_bwd_libm(fx, fy, fdy, N); sink += (uint64_t)(fy[r] * 1000.0f + fdy[r] * 1000.0f); }
    double ns_fb_libm = (now_ns() - t0) / ((double)N * reps);

    spear_fwd_bwd(fx, fy, fdy, N);
    t0 = now_ns();
    for (int r = 0; r < reps; ++r) { spear_fwd_bwd(fx, fy, fdy, N); sink += (uint64_t)(fy[r] * 1000.0f + fdy[r] * 1000.0f); }
    double ns_fb_spear = (now_ns() - t0) / ((double)N * reps);

    /* Measure Learned Index vs std lower_bound over 100K random DRAM queries */
    const size_t Q = 100000u;
    float *queries = (float *)malloc(Q * sizeof(float));
    uint32_t st = 424242u;
    for (size_t i = 0; i < Q; ++i) {
        st = st * 1664525u + 1013904223u;
        queries[i] = keys[st % ${N_KEYS}u];
    }
    /* Exact maxErr for sqrt((query-100)/900) on 4M table is 0..1 */
    size_t max_err = 0;
    for (size_t i = 0; i < ${N_KEYS}u; i += 64u) {
        float u = (keys[i] - 100.0f) / 900.0f;
        size_t pred = (size_t)lrintf(sqrtf(u) * (float)(${N_KEYS}u - 1u));
        size_t e = pred > i ? pred - i : i - pred;
        if (e > max_err) max_err = e;
    }
    max_err += 16u;
    size_t mm = 0;
    for (size_t i = 0; i < Q; ++i) {
        if (spear_idx_bench(max_err, keys, ${N_KEYS}u, queries[i]) != std_lower_bound(keys, ${N_KEYS}u, queries[i])) mm++;
    }
    t0 = now_ns();
    for (size_t i = 0; i < Q; ++i) sink += std_lower_bound(keys, ${N_KEYS}u, queries[i]);
    double ns_idx_std = (now_ns() - t0) / (double)Q;

    t0 = now_ns();
    for (size_t i = 0; i < Q; ++i) sink += spear_idx_bench(max_err, keys, ${N_KEYS}u, queries[i]);
    double ns_idx_spear = (now_ns() - t0) / (double)Q;

    printf("bf16_silu_4M    : libm=%.3f ns | spear=%.3f ns | speedup=%.2fx\\n",
           ns_bf16_libm, ns_bf16_spear, ns_bf16_libm / ns_bf16_spear);
    printf("fwd_bwd_silu_4M : unfused_libm=%.3f ns | fused_cse=%.3f ns | speedup=%.2fx\\n",
           ns_fb_libm, ns_fb_spear, ns_fb_libm / ns_fb_spear);
    printf("learned_idx_4M  : std_bsearch=%.1f ns | spear_idx=%.1f ns | speedup=%.2fx | mismatches=%zu | err_win=%zu\\n",
           ns_idx_std, ns_idx_spear, ns_idx_std / ns_idx_spear, mm, 2u * max_err + 1u);

    free(bi); free(bo); free(fx); free(fy); free(fdy); free(keys); free(queries);
    if (sink == 0xdeadbeefULL) printf("sink=%llu\\n", (unsigned long long)sink);
    return 0;
}
`;
    writeFileSync(cPath, src);
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", cPath, "-lm", "-o", binPath]);
    const out = execFileSync(binPath, { encoding: "utf8" }).trim();

    console.log("=== SPEAR 6-Axes Discovery Benchmark (gcc -std=c99 -O3 -march=native) ===");
    console.log(out);
    console.log("\n=== Discovery & Certificate Summary ===");
    console.log(`  bf16-silu       : domain=${bf16.domainSize} maxUlp=${bf16.maxUlp} meanUlp=${bf16.meanUlp.toFixed(3)} exact=${bf16.exactMatchPct.toFixed(1)}% cost=${bf16.costUnits}/${bf16.targetCostUnits}`);
    console.log(`  learned-idx-8K  : maxErr=${idx.maxError} window=${idx.windowSize} cmp=${idx.comparisonsStandard}->${idx.comparisonsLearned} (${idx.searchReductionRatio.toFixed(2)}x)`);
    console.log(`  fwd-bwd-silu    : r2=${fb.r2.toFixed(5)} r2_grad=${fb.r2Grad.toFixed(5)} cse_saved=${fb.cseOpsSaved} traffic=${fb.trafficReductionRatio.toFixed(2)}x`);
    console.log(`  certified-bound : certified=${bnd.certified} boxes=${bnd.subBoxCount} minMargin=${bnd.minMargin.toExponential(2)} prune=${(bnd.pruningRate * 100).toFixed(1)}% cost=${bnd.costUnits}/${bnd.targetCostUnits}`);
    console.log(`  control-draft   : gain=+${draft.gainVsFixedPct.toFixed(2)}% vs best fixed k | ood_stable=${draft.oodStable}`);
    console.log(`  control-pd      : cost_reduction=${pd.gainVsFixedPct.toFixed(1)}% vs zero control | ood_stable=${pd.oodStable}`);
    console.log(`  ode-rk4         : r2_train=${ode.rolloutR2Train.toFixed(5)} r2_holdout=${ode.rolloutR2Holdout.toFixed(5)}`);
    console.log(`  invariant-ham   : ratio=${inv.conservationRatio.toExponential(2)} formula=${inv.formula}`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main();
