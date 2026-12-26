#!/usr/bin/env -S npx tsx
// 24h Custom Kernel Sprint & MCU Conversion CLI (Offer #1 + #3).
// Runs autotuneKernel(), compiles standalone C99 (-std=c99 -Wall -Werror, + -Wpedantic with --mcu),
// optionally emits BF16 RNE stream (--bf16), runs a real separate-TU noinline benchmark vs the
// target formula, emits .wasm (0-import SIMD128) + .xl snippet, and writes DELIVERY-REPORT.md.
//
// Usage:
//   npx tsx scripts/spear-sprint.ts --client acme --fn silu_opt --formula "x / (1 + exp(-x))" --domain -6,6 [--mcu] [--bf16] [--out /tmp/sprint] [--backend auto|ts|rust]

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { evaluateNode, parseFormula, type SpearNode } from "../src/lib/spear/engine.js";
import { discoverBf16 } from "../src/lib/spear/certified-discovery.js";
import { autotuneKernel, buildCommonHeader, stripDuplicateHelpers } from "../src/lib/spear/usecases.js";

function getArg(name: string, fallback?: string): string | undefined {
  const idx = process.argv.indexOf(name);
  if (idx >= 0 && idx + 1 < process.argv.length) return process.argv[idx + 1];
  return fallback;
}

function hasFlag(name: string): boolean {
  return process.argv.includes(name);
}

function toC99TargetExpr(nd: SpearNode): string {
  switch (nd.op) {
    case "var": return "x";
    case "const": {
      const s = Number.isFinite(nd.value) ? nd.value.toPrecision(9) : "0";
      return `${s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`}f`;
    }
    case "add": return `(${toC99TargetExpr(nd.children[0])} + ${toC99TargetExpr(nd.children[1])})`;
    case "sub": return `(${toC99TargetExpr(nd.children[0])} - ${toC99TargetExpr(nd.children[1])})`;
    case "mul": return `(${toC99TargetExpr(nd.children[0])} * ${toC99TargetExpr(nd.children[1])})`;
    case "pdiv": return `spear_pdiv_f32(${toC99TargetExpr(nd.children[0])}, ${toC99TargetExpr(nd.children[1])})`;
    case "neg": return `(-${toC99TargetExpr(nd.children[0])})`;
    case "abs": return `fabsf(${toC99TargetExpr(nd.children[0])})`;
    case "relu": return `spear_relu_f32(${toC99TargetExpr(nd.children[0])})`;
    case "sq": return `spear_sq_f32(${toC99TargetExpr(nd.children[0])})`;
    case "cube": return `spear_cube_f32(${toC99TargetExpr(nd.children[0])})`;
    case "sqrt": return `spear_sqrt_f32(${toC99TargetExpr(nd.children[0])})`;
    case "max": return `fmaxf(${toC99TargetExpr(nd.children[0])}, ${toC99TargetExpr(nd.children[1])})`;
    case "min": return `fminf(${toC99TargetExpr(nd.children[0])}, ${toC99TargetExpr(nd.children[1])})`;
    case "exp": return `spear_exp_f32(${toC99TargetExpr(nd.children[0])})`;
    case "log": return `spear_log_f32(${toC99TargetExpr(nd.children[0])})`;
    case "sin": return `sinf(${toC99TargetExpr(nd.children[0])})`;
    case "cos": return `cosf(${toC99TargetExpr(nd.children[0])})`;
    case "atan": return `atanf(${toC99TargetExpr(nd.children[0])})`;
    case "asin": return `spear_asin_f32(${toC99TargetExpr(nd.children[0])})`;
    case "acos": return `spear_acos_f32(${toC99TargetExpr(nd.children[0])})`;
    case "tanh": return `tanhf(${toC99TargetExpr(nd.children[0])})`;
    case "erf": return `spear_erf_f32(${toC99TargetExpr(nd.children[0])})`;
    default: throw new Error(`Unsupported op in target expression: ${String((nd as SpearNode).op)}`);
  }
}

function main(): void {
  const client = getArg("--client", "client")!;
  const fnName = (getArg("--fn", "spear_custom_kernel")!).replace(/[^A-Za-z0-9_]/g, "_");
  const formula = getArg("--formula", "x / (1 + exp(-x))")!;
  const domRaw = getArg("--domain", "-6,6")!;
  const [loStr, hiStr] = domRaw.split(",");
  const lo = Number(loStr);
  const hi = Number(hiStr);
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
    throw new Error(`Invalid --domain "${domRaw}" (expected lo,hi with hi > lo)`);
  }
  const mcu = hasFlag("--mcu");
  const withBf16 = hasFlag("--bf16");
  const backendArg = (getArg("--backend", "auto") as "auto" | "ts" | "rust");
  const outDir = resolve(getArg("--out", join(tmpdir(), `spear-sprint-${fnName}`))!);
  mkdirSync(outDir, { recursive: true });

  const tuned = autotuneKernel(formula, {
    varName: "x",
    domain: [lo, hi],
    rows: 400,
    generations: 70,
    populationSize: 120,
    seed: 42,
    backend: backendArg,
    fnName,
    verifySpeed: true,
    algebraicOnly: true,
  });

  // Compute exact error stats on a dense 2048-point probe grid
  const nProbe = 2048;
  const xs = new Float64Array(nProbe);
  for (let i = 0; i < nProbe; i++) xs[i] = lo + ((hi - lo) * i) / (nProbe - 1);
  const targetNode = parseFormula(formula);
  const yRef = evaluateNode(targetNode, { x: xs }, nProbe);
  const yGot = evaluateNode(tuned.node, { x: xs }, nProbe);
  let maxAbsErr = 0;
  let mse = 0;
  for (let i = 0; i < nProbe; i++) {
    const e = Math.abs(yGot[i] - yRef[i]);
    if (e > maxAbsErr) maxAbsErr = e;
    mse += e * e;
  }
  mse /= nProbe;

  const headerParts: string[] = [
    `/* SPEAR 24h Custom Kernel Delivery — client=${client} fn=${fnName} */`,
    `/* Target: ${formula} on [${lo}, ${hi}] | Approximant: ${tuned.formula} */`,
    `/* R2=${tuned.r2.toFixed(6)} MSE=${mse.toExponential(3)} maxAbsErr=${maxAbsErr.toExponential(3)} rails=${tuned.rails.elidedCount}/${tuned.rails.totalGuardedOps} */`,
    `#ifndef SPEAR_SPRINT_${fnName.toUpperCase()}_H`,
    `#define SPEAR_SPRINT_${fnName.toUpperCase()}_H`,
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <string.h>",
    "#include <math.h>",
    '#include "spear_common.h"',
    "",
    stripDuplicateHelpers(tuned.c99Code),
  ];

  let bf16Summary = "not requested";
  if (withBf16) {
    const bf16 = discoverBf16(formula, {
      lo,
      hi,
      generations: 60,
      populationSize: 120,
      algebraicOnly: true,
      seed: 17,
      fnName: `${fnName}_bf16`,
    });
    headerParts.push(
      "",
      `/* Exhaustive BF16 domain=${bf16.domainSize} maxUlp=${bf16.maxUlp} meanUlp=${bf16.meanUlp.toFixed(3)} */`,
      stripDuplicateHelpers(bf16.cCode),
    );
    bf16Summary = `domain=${bf16.domainSize}, maxUlp=${bf16.maxUlp}, meanUlp=${bf16.meanUlp.toFixed(3)}, cost=${bf16.costUnits}/${bf16.targetCostUnits}`;
  }

  if (mcu) {
    headerParts.push(
      "",
      `/* Constant-WCET O(1) MCU scalar entry point (zero heap, zero loops) */`,
      `static inline float ${fnName}_mcu_scalar(float x)`,
      `{`,
      `    const float xc = spear_clamp_f32(x, ${lo.toPrecision(7)}f, ${hi.toPrecision(7)}f);`,
      `    float y = 0.0f;`,
      `    ${fnName}(&xc, &y, 1u);`,
      `    return y;`,
      `}`,
    );
  }
  headerParts.push("", `#endif /* SPEAR_SPRINT_${fnName.toUpperCase()}_H */`, "");

  const commonPath = join(outDir, "spear_common.h");
  const headerPath = join(outDir, `${fnName}.h`);
  const xlPath = join(outDir, `${fnName}.xl`);
  const reportPath = join(outDir, "DELIVERY-REPORT.md");
  writeFileSync(commonPath, buildCommonHeader(), "utf8");
  writeFileSync(headerPath, headerParts.join("\n"), "utf8");
  writeFileSync(xlPath, tuned.xlSnippet + "\n", "utf8");
  let wasmNote = "not emitted (non-algebraic ops)";
  if (tuned.wasmSimdBytes) {
    const wasmPath = join(outDir, `${fnName}.wasm`);
    writeFileSync(wasmPath, tuned.wasmSimdBytes);
    wasmNote = `${fnName}.wasm (${tuned.wasmSimdBytes.length} B, 0 imports)`;
  }

  // Compile check (-std=c99 -Wall -Werror, + -Wpedantic if --mcu) + separate-TU noinline benchmark
  const tmp = mkdtempSync(join(tmpdir(), "spear-sprint-bench-"));
  let benchSummary = "gcc unavailable";
  const compileCmd = `gcc -std=c99 -Wall -Werror${mcu ? " -Wpedantic" : ""} -O3 -march=native -I${outDir} stub.c -lm`;
  try {
    const stubC = join(tmp, "stub.c");
    writeFileSync(stubC, `#include "${fnName}.h"\nint main(void){return 0;}\n`);
    const flags = ["-std=c99", "-Wall", "-Werror", "-O3", "-march=native", `-I${outDir}`];
    if (mcu) flags.push("-Wpedantic");
    execFileSync("gcc", [...flags, stubC, "-lm", "-o", join(tmp, "stub")], { stdio: "pipe" });

    const targetExpr = toC99TargetExpr(targetNode);
    const kPath = join(tmp, "kernels.c");
    const dPath = join(tmp, "driver.c");
    writeFileSync(
      kPath,
      `#include "${fnName}.h"\n` +
        `__attribute__((noinline)) void run_ref(const float * restrict in_x, float * restrict out, size_t n) {\n` +
        `  for (size_t i = 0; i < n; ++i) { float x = in_x[i]; out[i] = ${targetExpr}; }\n` +
        `}\n` +
        `__attribute__((noinline)) void run_spear(const float * restrict in_x, float * restrict out, size_t n) {\n` +
        `  ${fnName}(in_x, out, n);\n` +
        `}\n`,
    );
    writeFileSync(
      dPath,
      `#define _POSIX_C_SOURCE 199309L\n` +
        `#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n` +
        `extern void run_ref(const float * restrict, float * restrict, size_t);\n` +
        `extern void run_spear(const float * restrict, float * restrict, size_t);\n` +
        `static double now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return (double)ts.tv_sec*1e9+(double)ts.tv_nsec;}\n` +
        `int main(void){\n` +
        `  const size_t N = 1u<<18;\n` +
        `  float *x=(float*)malloc(N*sizeof(float)), *y=(float*)malloc(N*sizeof(float));\n` +
        `  for(size_t i=0;i<N;++i) x[i]=${lo.toPrecision(7)}f + (${(hi - lo).toPrecision(7)}f)*(float)i/(float)(N-1u);\n` +
        `  volatile double sink=0;\n` +
        `  run_ref(x,y,N); double t0=now_ns();\n` +
        `  for(int r=0;r<16;++r){x[r]+=1e-7f; run_ref(x,y,N); __asm__ volatile("":"+m"(*y)::"memory"); sink+=y[N-1-r];}\n` +
        `  double ref_ns=(now_ns()-t0)/((double)N*16.0);\n` +
        `  run_spear(x,y,N); t0=now_ns();\n` +
        `  for(int r=0;r<16;++r){x[r]+=1e-7f; run_spear(x,y,N); __asm__ volatile("":"+m"(*y)::"memory"); sink+=y[N-1-r];}\n` +
        `  double sp_ns=(now_ns()-t0)/((double)N*16.0);\n` +
        `  printf("%.4f %.4f %.2f %.2f\\n", ref_ns, sp_ns, ref_ns/sp_ns, sink);\n` +
        `  free(x); free(y); return 0;\n` +
        `}\n`,
    );
    execFileSync("gcc", ["-O3", "-march=native", `-I${outDir}`, "-c", kPath, "-o", join(tmp, "k.o")]);
    execFileSync("gcc", ["-O3", "-march=native", "-c", dPath, "-o", join(tmp, "d.o")]);
    execFileSync("gcc", [join(tmp, "k.o"), join(tmp, "d.o"), "-lm", "-o", join(tmp, "bench")]);
    const [refNs, spNs, speedup] = execFileSync(join(tmp, "bench"), { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    benchSummary = `ref=${refNs.toFixed(4)} ns/el -> spear=${spNs.toFixed(4)} ns/el (**${speedup.toFixed(2)}x** IEEE, N=262144 separate-TU noinline)`;
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  const report = [
    `# SPEAR 24h Custom Kernel Delivery Report — ${client}`,
    "",
    `- **Function:** \`${fnName}\``,
    `- **Target formula:** \`${formula}\``,
    `- **Audit domain:** \`[${lo}, ${hi}]\``,
    `- **Discovered approximant:** \`${tuned.formula}\``,
    `- **Search backend:** \`${tuned.backendUsed}\` (${tuned.evolveMs.toFixed(1)} ms)`,
    `- **Accuracy (2048-pt probe):** R² = \`${tuned.r2.toFixed(6)}\`, MSE = \`${mse.toExponential(3)}\`, max |err| = \`${maxAbsErr.toExponential(3)}\``,
    `- **Rail elision:** \`${tuned.rails.elidedCount}/${tuned.rails.totalGuardedOps}\``,
    `- **C99 check:** \`${compileCmd}\` -> **PASS**`,
    `- **Benchmark (IEEE separate-TU noinline):** ${benchSummary}`,
    `- **BF16 exhaustive audit:** ${bf16Summary}`,
    `- **WASM32 SIMD128:** ${wasmNote}`,
    `- **Xeno-lang snippet:** \`${fnName}.xl\``,
    "",
    "## Delivered Files",
    "",
    `- \`spear_common.h\` — shared C99 inline helpers`,
    `- \`${fnName}.h\` — drop-in header (\`static inline\`, zero heap)`,
    `- \`${fnName}.xl\` — Xeno-lang \`@spear_fast\` wrapper`,
    tuned.wasmSimdBytes ? `- \`${fnName}.wasm\` — 0-import WASM32 SIMD128 binary` : "",
    "",
    "## Honest Limits & Domain Disclaimer",
    "",
    `- Accuracy and speedup are measured **strictly on \`[${lo}, ${hi}]\`**. Extrapolation outside this domain is not guaranteed.`,
    `- Speedup is measured under strict IEEE \`-O3 -march=native\` (no \`-ffast-math\`); if your build already uses \`-ffast-math\` + \`libmvec\` and streams > L3 cache, speedup narrows due to memory bandwidth.`,
    mcu ? `- For ARM Cortex-M targets, re-verify with \`arm-none-eabi-gcc -std=c99 -Wall -Werror -Wpedantic -O3\`.` : "",
    "",
  ]
    .filter((l) => l !== "")
    .join("\n") + "\n";

  writeFileSync(reportPath, report, "utf8");
  console.log(`PASS: spear-sprint client=${client} fn=${fnName} backend=${tuned.backendUsed} r2=${tuned.r2.toFixed(5)} mcu=${mcu} bf16=${withBf16} bench="${benchSummary}" out=${outDir}`);
}

main();
