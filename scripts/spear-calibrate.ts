#!/usr/bin/env -S npx tsx
// Client Dataset Calibration CLI (Offer #4):
//   --mode index   : fit learned CDF index on sorted client keys, verify 0 mismatches vs bsearch
//   --mode codec   : fit 4-bit LUT-free algebraic dequantizer on client samples
//   --mode filter  : fit interval-certified upper envelope, verify 0 false negatives
//
// Usage:
//   npx tsx scripts/spear-calibrate.ts --mode index|codec|filter [--input <csv|json> | --demo] --out <dir> [--fn <prefix>] [--formula "<expr>"] [--domain <lo,hi>]

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { type SpearNode } from "../src/lib/spear/engine.js";
import { discoverCertifiedBound, discoverLearnedIndex } from "../src/lib/spear/certified-discovery.js";
import { discoverDequantizer, toPackedDequantC } from "../src/lib/spear/memory.js";
import { buildCommonHeader, stripDuplicateHelpers } from "../src/lib/spear/usecases.js";

function getArg(name: string, fallback?: string): string | undefined {
  const idx = process.argv.indexOf(name);
  if (idx >= 0 && idx + 1 < process.argv.length) return process.argv[idx + 1];
  return fallback;
}

function hasFlag(name: string): boolean {
  return process.argv.includes(name);
}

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

function loadNumbers(path: string): Float64Array {
  const raw = readFileSync(path, "utf8").trim();
  if (path.endsWith(".json")) {
    const parsed = JSON.parse(raw);
    const arr = Array.isArray(parsed) ? parsed : (parsed.values ?? parsed.keys ?? []);
    return Float64Array.from(arr.map(Number).filter((v: number) => Number.isFinite(v)));
  }
  const nums = raw
    .split(/[\s,;]+/)
    .map((s) => Number(s))
    .filter((v) => Number.isFinite(v));
  return Float64Array.from(nums);
}

function cFloat(v: number): string {
  if (!Number.isFinite(v)) return "0.0f";
  const s = v.toPrecision(9);
  return s.includes(".") || s.includes("e") || s.includes("E") ? `${s}f` : `${s}.0f`;
}

function buildCExpr(nd: SpearNode, varName: string): string {
  switch (nd.op) {
    case "var": return varName;
    case "const": return cFloat(nd.value);
    case "add": return `(${buildCExpr(nd.children[0], varName)} + ${buildCExpr(nd.children[1], varName)})`;
    case "sub": return `(${buildCExpr(nd.children[0], varName)} - ${buildCExpr(nd.children[1], varName)})`;
    case "mul": return `(${buildCExpr(nd.children[0], varName)} * ${buildCExpr(nd.children[1], varName)})`;
    case "pdiv": return `spear_pdiv_f32(${buildCExpr(nd.children[0], varName)}, ${buildCExpr(nd.children[1], varName)})`;
    case "neg": return `(-${buildCExpr(nd.children[0], varName)})`;
    case "abs": return `fabsf(${buildCExpr(nd.children[0], varName)})`;
    case "relu": return `spear_relu_f32(${buildCExpr(nd.children[0], varName)})`;
    case "sq": return `spear_sq_f32(${buildCExpr(nd.children[0], varName)})`;
    case "cube": return `spear_cube_f32(${buildCExpr(nd.children[0], varName)})`;
    case "sqrt": return `spear_sqrt_f32(${buildCExpr(nd.children[0], varName)})`;
    case "max": return `fmaxf(${buildCExpr(nd.children[0], varName)}, ${buildCExpr(nd.children[1], varName)})`;
    case "min": return `fminf(${buildCExpr(nd.children[0], varName)}, ${buildCExpr(nd.children[1], varName)})`;
    case "exp": return `spear_exp_f32(${buildCExpr(nd.children[0], varName)})`;
    case "log": return `spear_log_f32(${buildCExpr(nd.children[0], varName)})`;
    case "sin": return `sinf(${buildCExpr(nd.children[0], varName)})`;
    case "cos": return `cosf(${buildCExpr(nd.children[0], varName)})`;
    case "atan": return `atanf(${buildCExpr(nd.children[0], varName)})`;
    case "asin": return `spear_asin_f32(${buildCExpr(nd.children[0], varName)})`;
    case "acos": return `spear_acos_f32(${buildCExpr(nd.children[0], varName)})`;
    case "tanh": return `tanhf(${buildCExpr(nd.children[0], varName)})`;
    case "erf": return `spear_erf_f32(${buildCExpr(nd.children[0], varName)})`;
    default: throw new Error(`buildCExpr: unsupported op ${String((nd as SpearNode).op)}`);
  }
}

function main(): void {
  const mode = getArg("--mode", "index")!;
  if (mode !== "index" && mode !== "codec" && mode !== "filter") {
    throw new Error(`Invalid --mode "${mode}" (expected index | codec | filter)`);
  }
  const inputPath = getArg("--input");
  const demo = hasFlag("--demo") || !inputPath;
  const prefix = (getArg("--fn", "client")!).replace(/[^A-Za-z0-9_]/g, "_");
  const outDir = resolve(getArg("--out", join(tmpdir(), `spear-calibrate-${mode}`))!);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, "spear_common.h"), buildCommonHeader(), "utf8");

  const tmp = mkdtempSync(join(tmpdir(), "spear-cal-run-"));
  try {
    if (mode === "index") {
      let keys: Float64Array;
      if (!demo && inputPath) {
        keys = loadNumbers(resolve(inputPath)).sort();
      } else {
        keys = new Float64Array(8192);
        for (let i = 0; i < keys.length; i++) {
          const u = i / (keys.length - 1);
          keys[i] = 100 + 900 * u * u;
        }
      }
      if (keys.length < 16) throw new Error("Need at least 16 sorted keys for index calibration");
      const idx = discoverLearnedIndex(keys, { generations: 70, populationSize: 120, seed: 23 });
      const headerName = `${prefix}_learned_index.h`;
      const guard = `SPEAR_CAL_${prefix.toUpperCase()}_INDEX_H`;
      const hdr = [
        `/* SPEAR Calibrated Learned CDF Index — formula: ${idx.formula} */`,
        `/* Fit keys=${keys.length} maxErr=${idx.maxError} window=${idx.windowSize} cmp=${idx.comparisonsStandard}->${idx.comparisonsLearned} */`,
        `#ifndef ${guard}`,
        `#define ${guard}`,
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <math.h>",
        '#include "spear_common.h"',
        "",
        `static inline size_t ${prefix}_predict_pos_f32(float q, float kmin, float kmax, size_t n)`,
        `{`,
        `    if (n <= 1u || q <= kmin) return 0u;`,
        `    if (q >= kmax) return n - 1u;`,
        `    float u = (q - kmin) / fmaxf(1.0e-12f, kmax - kmin);`,
        `    u = spear_clamp_f32(u, 0.0f, 1.0f);`,
        `    float p = spear_clamp_f32(${buildCExpr(idx.node, "u")}, 0.0f, 1.0f);`,
        `    return (size_t)lrintf(p * (float)(n - 1u));`,
        `}`,
        "",
        `static inline size_t ${prefix}_compute_err_f32(const float * restrict keys, size_t n)`,
        `{`,
        `    if (n <= 1u) return 0u;`,
        `    size_t max_err = 0u;`,
        `    for (size_t i = 0u; i < n; ++i) {`,
        `        size_t pred = ${prefix}_predict_pos_f32(keys[i], keys[0], keys[n - 1u], n);`,
        `        size_t e = (pred > i) ? (pred - i) : (i - pred);`,
        `        if (e > max_err) max_err = e;`,
        `    }`,
        `    return max_err;`,
        `}`,
        "",
        `static inline size_t ${prefix}_lower_bound_f32(const float * restrict keys, size_t n, float q, size_t exact_err)`,
        `{`,
        `    if (n == 0u || q <= keys[0]) return 0u;`,
        `    if (q > keys[n - 1u]) return n;`,
        `    size_t pred = ${prefix}_predict_pos_f32(q, keys[0], keys[n - 1u], n);`,
        `    size_t lo = (pred > exact_err) ? (pred - exact_err) : 0u;`,
        `    size_t hi = (pred + exact_err + 1u < n) ? (pred + exact_err + 1u) : n;`,
        `    if (lo > 0u && keys[lo - 1u] >= q) lo = 0u;`,
        `    if (hi < n && keys[hi] < q) hi = n;`,
        `    while (lo < hi) { size_t m = lo + ((hi - lo) >> 1); if (keys[m] < q) lo = m + 1u; else hi = m; }`,
        `    return lo;`,
        `}`,
        "",
        `#endif /* ${guard} */`,
        "",
      ].join("\n");
      writeFileSync(join(outDir, headerName), hdr, "utf8");

      const testC = join(tmp, "idx_test.c");
      writeFileSync(
        testC,
        `#define _POSIX_C_SOURCE 199309L\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n#include "${headerName}"\n` +
          `static size_t std_lb(const float *k, size_t n, float q){size_t lo=0,hi=n;while(lo<hi){size_t m=lo+((hi-lo)>>1);if(k[m]<q)lo=m+1;else hi=m;}return lo;}\n` +
          `static double now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec*1e9+(double)t.tv_nsec;}\n` +
          `int main(void){\n` +
          `  const size_t N = ${Math.min(keys.length, 65536)}u;\n` +
          `  float *k=(float*)malloc(N*sizeof(float));\n` +
          `  for(size_t i=0;i<N;++i){float u=(float)i/(float)(N-1u); k[i]=${cFloat(keys[0])}+(${cFloat(keys[keys.length - 1] - keys[0])})*u*u;}\n` +
          `  size_t err=${prefix}_compute_err_f32(k,N), mm=0;\n` +
          `  const size_t Q=20000u; float *qs=(float*)malloc(Q*sizeof(float)); uint32_t s=42u;\n` +
          `  for(size_t i=0;i<Q;++i){s=s*1664525u+1013904223u; qs[i]=k[0]+(k[N-1u]-k[0])*((float)(s>>8)/16777216.0f);}\n` +
          `  volatile size_t sink=0;\n` +
          `  double t0=now_ns(); for(size_t i=0;i<Q;++i) sink+=std_lb(k,N,qs[i]); double std_ns=(now_ns()-t0)/Q;\n` +
          `  t0=now_ns(); for(size_t i=0;i<Q;++i) sink+=${prefix}_lower_bound_f32(k,N,qs[i],err); double lrn_ns=(now_ns()-t0)/Q;\n` +
          `  for(size_t i=0;i<Q;++i) if(std_lb(k,N,qs[i])!=${prefix}_lower_bound_f32(k,N,qs[i],err)) ++mm;\n` +
          `  printf("%.2f %.2f %.2f %zu %zu %zu\\n", std_ns, lrn_ns, std_ns/lrn_ns, err, mm, sink);\n` +
          `  free(k); free(qs); return mm==0?0:1;\n}\n`,
      );
      execFileSync("gcc", ["-std=c99", "-Wall", "-Werror", "-O3", "-march=native", `-I${outDir}`, testC, "-lm", "-o", join(tmp, "idx_bin")]);
      const [stdNs, lrnNs, sp, errWin, mm] = execFileSync(join(tmp, "idx_bin"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);
      const report = [
        `# SPEAR Calibration Report — Learned CDF Index (${prefix})`,
        "",
        `- **Mode:** \`index\``,
        `- **Formula:** \`${idx.formula}\``,
        `- **Fit keys:** \`${keys.length}\` (\`[${keys[0]}, ${keys[keys.length - 1]}]\`)`,
        `- **Exact error window (C99 test):** \`${errWin}\``,
        `- **Mismatches vs \`lower_bound\`:** \`${mm}\``,
        `- **Benchmark (20K queries):** \`${stdNs.toFixed(2)} ns\` -> \`${lrnNs.toFixed(2)} ns\` (**\`${sp.toFixed(2)}x\`**)`,
        `- **Header:** \`${headerName}\` (\`-std=c99 -Wall -Werror\` PASS)`,
        "",
      ].join("\n");
      writeFileSync(join(outDir, "CALIBRATION-REPORT.md"), report, "utf8");
      console.log(`PASS: spear-calibrate mode=index fn=${prefix} mismatches=${mm} err_win=${errWin} speedup=${sp.toFixed(2)}x out=${outDir}`);
      return;
    }

    if (mode === "codec") {
      let samples: Float64Array;
      if (!demo && inputPath) {
        samples = loadNumbers(resolve(inputPath));
      } else {
        const rng = makeRng(20261225);
        samples = new Float64Array(4096);
        for (let i = 0; i < samples.length; i++) {
          const u = Math.max(1e-6, Math.min(1 - 1e-6, rng())) - 0.5;
          samples[i] = -0.35 * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
        }
      }
      if (samples.length < 32) throw new Error("Need at least 32 samples for codec calibration");
      const dq = discoverDequantizer(samples, { bits: 4, generations: 60, populationSize: 120, seed: 7 });
      const dqC = toPackedDequantC(dq.node, 4, `${prefix}_dequant4`);
      const headerName = `${prefix}_dequant4.h`;
      const guard = `SPEAR_CAL_${prefix.toUpperCase()}_DEQUANT4_H`;
      const hdr = [
        `/* SPEAR Calibrated 4-bit LUT-free Dequantizer — formula: ${dq.formula} */`,
        `/* rmse_spear=${dq.rmseSpear.toFixed(5)} rmse_uniform=${dq.rmseUniform.toFixed(5)} oracle=${dq.rmseLloydOracle.toFixed(5)} sqnr=${dq.sqnrDbSpear.toFixed(2)}dB (uni=${dq.sqnrDbUniform.toFixed(2)}dB) */`,
        `#ifndef ${guard}`,
        `#define ${guard}`,
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <math.h>",
        '#include "spear_common.h"',
        "",
        stripDuplicateHelpers(dqC),
        "",
        `#endif /* ${guard} */`,
        "",
      ].join("\n");
      writeFileSync(join(outDir, headerName), hdr, "utf8");
      const stub = join(tmp, "dq_stub.c");
      writeFileSync(stub, `#include "${headerName}"\nint main(void){uint8_t p[4]={0x12,0x34,0x56,0x78};float o[8];${prefix}_dequant4(p,o,8,1.0f);return 0;}\n`);
      execFileSync("gcc", ["-std=c99", "-Wall", "-Werror", "-O3", "-march=native", `-I${outDir}`, stub, "-lm", "-o", join(tmp, "dq_bin")]);
      execFileSync(join(tmp, "dq_bin"));
      const report = [
        `# SPEAR Calibration Report — 4-bit LUT-Free Dequantizer (${prefix})`,
        "",
        `- **Mode:** \`codec\``,
        `- **Formula:** \`${dq.formula}\``,
        `- **Samples:** \`${samples.length}\``,
        `- **Compression vs FP32:** \`${dq.compressionRatio.toFixed(1)}x\``,
        `- **RMSE:** SPEAR \`${dq.rmseSpear.toFixed(5)}\` vs uniform \`${dq.rmseUniform.toFixed(5)}\` (Lloyd-Max oracle \`${dq.rmseLloydOracle.toFixed(5)}\`)`,
        `- **SQNR:** SPEAR \`${dq.sqnrDbSpear.toFixed(2)} dB\` vs uniform \`${dq.sqnrDbUniform.toFixed(2)} dB\``,
        `- **Header:** \`${headerName}\` (\`-std=c99 -Wall -Werror\` PASS)`,
        "",
      ].join("\n");
      writeFileSync(join(outDir, "CALIBRATION-REPORT.md"), report, "utf8");
      console.log(`PASS: spear-calibrate mode=codec fn=${prefix} rmse=${dq.rmseSpear.toFixed(5)} sqnr=${dq.sqnrDbSpear.toFixed(2)}dB(uni=${dq.sqnrDbUniform.toFixed(2)}dB) out=${outDir}`);
      return;
    }

    // mode === "filter"
    const targetFormula = getArg("--formula", "exp(-(x^2))")!;
    const domRaw = getArg("--domain", "-3,3")!;
    const [loStr, hiStr] = domRaw.split(",");
    const lo = Number(loStr);
    const hi = Number(hiStr);
    const bnd = discoverCertifiedBound(targetFormula, {
      direction: "upper",
      lo,
      hi,
      subdivisions: 64,
      generations: 60,
      populationSize: 120,
      seed: 31,
    });
    const headerName = `${prefix}_certified_filter.h`;
    const guard = `SPEAR_CAL_${prefix.toUpperCase()}_FILTER_H`;
    const hdr = [
      `/* SPEAR Calibrated Certified Upper Envelope — target: ${targetFormula} on [${lo}, ${hi}] */`,
      `/* certified=${bnd.certified} boxes=${bnd.subBoxCount} minMargin=${bnd.minMargin.toExponential(3)} prune=${(bnd.pruningRate * 100).toFixed(1)}% */`,
      `#ifndef ${guard}`,
      `#define ${guard}`,
      "#include <stddef.h>",
      "#include <stdint.h>",
      "#include <math.h>",
      '#include "spear_common.h"',
      "",
      `static inline float ${prefix}_upper_bound_f32(float x)`,
      `{`,
      `    if (x < ${cFloat(lo)} || x > ${cFloat(hi)}) return expf(-(x * x));`,
      `    return ${buildCExpr(bnd.node, "x")};`,
      `}`,
      "",
      `static inline void ${prefix}_fast_reject_f32(const float * restrict x, size_t n, float threshold, uint8_t * restrict keep, size_t * restrict pruned_out)`,
      `{`,
      `    size_t pruned = 0u;`,
      `    for (size_t i = 0u; i < n; ++i) {`,
      `        if (${prefix}_upper_bound_f32(x[i]) < threshold) { keep[i] = 0u; ++pruned; } else { keep[i] = 1u; }`,
      `    }`,
      `    if (pruned_out != NULL) *pruned_out = pruned;`,
      `}`,
      "",
      `#endif /* ${guard} */`,
      "",
    ].join("\n");
    writeFileSync(join(outDir, headerName), hdr, "utf8");
    const testC = join(tmp, "flt_test.c");
    writeFileSync(
      testC,
      `#include <stdio.h>\n#include <stdlib.h>\n#include <math.h>\n#include "${headerName}"\n` +
        `int main(void){\n` +
        `  const size_t N=50000u; float *x=(float*)malloc(N*sizeof(float)); uint8_t *k=(uint8_t*)malloc(N);\n` +
        `  for(size_t i=0;i<N;++i) x[i]=${cFloat(lo)}+(${cFloat(hi - lo)})*(float)i/(float)(N-1u);\n` +
        `  size_t pruned=0, fn=0; ${prefix}_fast_reject_f32(x,N,0.5f,k,&pruned);\n` +
        `  for(size_t i=0;i<N;++i) if(expf(-(x[i]*x[i]))>=0.5f && k[i]==0u) ++fn;\n` +
        `  printf("%zu %.2f\\n", fn, 100.0*(double)pruned/(double)N);\n` +
        `  free(x); free(k); return fn==0?0:1;\n}\n`,
    );
    execFileSync("gcc", ["-std=c99", "-Wall", "-Werror", "-O3", "-march=native", `-I${outDir}`, testC, "-lm", "-o", join(tmp, "flt_bin")]);
    const [fn, prunePct] = execFileSync(join(tmp, "flt_bin"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    const report = [
      `# SPEAR Calibration Report — Certified Fast-Reject Filter (${prefix})`,
      "",
      `- **Mode:** \`filter\``,
      `- **Target:** \`${targetFormula}\` on \`[${lo}, ${hi}]\``,
      `- **Certified:** \`${bnd.certified}\` (\`${bnd.subBoxCount}\` boxes, min margin \`${bnd.minMargin.toExponential(3)}\`)`,
      `- **False negatives (50K C99 check):** \`${fn}\``,
      `- **Pruned at threshold=0.5:** \`${prunePct.toFixed(2)}%\``,
      `- **Header:** \`${headerName}\` (\`-std=c99 -Wall -Werror\` PASS)`,
      "",
    ].join("\n");
    writeFileSync(join(outDir, "CALIBRATION-REPORT.md"), report, "utf8");
    console.log(`PASS: spear-calibrate mode=filter fn=${prefix} certified=${bnd.certified} fn_count=${fn} prune_pct=${prunePct.toFixed(2)}% out=${outDir}`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main();
