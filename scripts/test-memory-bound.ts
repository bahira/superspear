// Comprehensive regression & parity tests for memory-bound SPEAR axes:
//   1. Roofline cost model + unused decoy column elimination (`discoverMemoryAware`)
//   2. Packed 4-bit algebraic dequantizer vs uniform INT4 + C99 compile & JS↔C parity
//   3. Closed-loop DPCM residual predictor entropy gain + C99 encode/decode round-trip
//   4. Multi-output CSE DAG fusion (`toFusedStreamC`, none + sum) + C99 parity
//   5. Multi-budget eviction policy discovery (`discoverMemoryPolicy`) + feature pruning
//   6. Bundled MCP server stdio JSON-RPC checks for all new memory-bound tools
//
// Usage: npx tsx scripts/test-memory-bound.ts
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  evaluateScalar,
  parseFormula,
} from "../src/lib/spear/engine";
import {
  CPU_MEMORY_PROFILE,
  discoverDequantizer,
  discoverMemoryAware,
  discoverMemoryPolicy,
  discoverPredictor,
  estimateRooflineCost,
  toFusedStreamC,
  type PolicyTraceItem,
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

function testRooflineAndColumnDrop(): void {
  const simple = parseFormula("x + y");
  const rc = estimateRooflineCost(simple, CPU_MEMORY_PROFILE);
  assert.equal(rc.varCount, 2);
  assert.equal(rc.bytesRead, 8);
  assert.equal(rc.bytesWritten, 4);
  assert.equal(rc.bytesTotal, 12);
  assert.equal(rc.bottleneck, "memory");

  const rng = makeRng(1337);
  const n = 400;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const z = new Float64Array(n);
  const ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = -2 + 4 * rng();
    y[i] = -2 + 4 * rng();
    z[i] = -5 + 10 * rng(); // pure decoy column
    ys[i] = x[i] * x[i] + 0.5 * y[i];
  }

  const res = discoverMemoryAware(
    { xs: { x, y, z }, ys, lutBytes: 4096 },
    { generations: 70, populationSize: 120, transcendentals: false, seed: 42 },
  );
  assert(res.r2 >= 0.99, `discoverMemoryAware r2 too low: ${res.r2}`);
  assert(res.r2Holdout >= 0.99, `discoverMemoryAware r2Holdout too low: ${res.r2Holdout}`);
  assert(res.varsDropped.includes("z"), `expected decoy 'z' dropped, got used=${res.varsUsed.join(",")}`);
  assert(res.bytesSavedPct >= 20, `expected >=20% bytes saved, got ${res.bytesSavedPct.toFixed(2)}%`);
  assert.equal(res.lutBytesEliminated, 4096);
  console.log(
    `PASS: roofline+column-drop r2=${res.r2.toFixed(5)} dropped=[${res.varsDropped.join(",")}] saved=${res.bytesSavedPct.toFixed(1)}% formula=${res.formula}`,
  );
}

function testDequantizer(tmp: string): void {
  // Heavy-tailed symmetric Laplacian samples (common for LLM weights / activations).
  const rng = makeRng(2026);
  const n = 4096;
  const samples = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const u = Math.max(1e-6, Math.min(1 - 1e-6, rng())) - 0.5;
    samples[i] = -0.35 * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
  }

  const res = discoverDequantizer(samples, { bits: 4, generations: 60, populationSize: 120, seed: 7 });
  assert.equal(res.compressionRatio, 8);
  assert.equal(res.bytesPerElem, 0.5);
  assert(
    res.rmseSpear < res.rmseUniform,
    `expected SPEAR 4-bit RMSE (${res.rmseSpear}) < uniform (${res.rmseUniform})`,
  );

  const cPath = join(tmp, "dequant_test.c");
  const binPath = join(tmp, "dequant_test");
  writeFileSync(
    cPath,
    `${res.cCode}
#include <stdio.h>
int main(void) {
    uint8_t packed[8];
    for (int i = 0; i < 8; ++i) packed[i] = (uint8_t)((2 * i) | ((2 * i + 1) << 4));
    float out[16];
    spear_dequant(packed, out, 16, ${res.scale.toFixed(9)}f);
    for (int i = 0; i < 16; ++i) printf("%.9f\\n", out[i]);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const lines = execFileSync(binPath, { encoding: "utf8" }).trim().split("\n").map(Number);
  let maxErr = 0;
  for (let q = 0; q < 16; q++) {
    const u = (2 * q) / 15 - 1;
    const jsVal = res.scale * evaluateScalar(res.node, { u });
    maxErr = Math.max(maxErr, Math.abs(lines[q] - jsVal));
  }
  assert(maxErr < 1e-4, `dequantizer JS↔C parity drift: ${maxErr}`);
  console.log(
    `PASS: dequant-4bit rmse=${res.rmseSpear.toFixed(5)} vs uniform=${res.rmseUniform.toFixed(5)} oracle=${res.rmseLloydOracle.toFixed(5)} sqnr=${res.sqnrDbSpear.toFixed(2)}dB (uni=${res.sqnrDbUniform.toFixed(2)}dB) js_c_err=${maxErr.toExponential(2)}`,
  );
}

function testPredictor(tmp: string): void {
  const n = 2048;
  const series = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i * 0.08;
    series[i] = Math.exp(-0.0005 * i) * Math.sin(t) + 0.15 * Math.cos(0.35 * t);
  }

  const res = discoverPredictor(series, {
    lags: 3,
    bits: 8,
    generations: 60,
    populationSize: 120,
    seed: 19,
  });
  assert(
    res.spearBits < res.delta1stBits,
    `expected predictor entropy (${res.spearBits}) < delta1st (${res.delta1stBits})`,
  );

  const cPath = join(tmp, "pred_test.c");
  const binPath = join(tmp, "pred_test");
  const vals = Array.from(series.slice(0, 256)).map((v) => `${v.toFixed(7)}f`).join(",");
  writeFileSync(
    cPath,
    `${res.cCode}
#include <stdio.h>
int main(void) {
    const float in[256] = { ${vals} };
    int32_t q[256];
    float seed[3];
    float out[256];
    const float delta = ${res.delta.toFixed(9)}f;
    spear_pred_encode(in, q, seed, 256, delta);
    spear_pred_decode(q, seed, out, 256, delta);
    float max_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float e = fabsf(in[i] - out[i]);
        if (e > max_err) max_err = e;
    }
    printf("%.9f\\n", max_err);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const maxErr = Number(execFileSync(binPath, { encoding: "utf8" }).trim());
  const bound = res.delta * 0.5 + 1e-4;
  assert(maxErr <= bound, `predictor closed-loop round-trip error ${maxErr} > ${bound}`);
  console.log(
    `PASS: predictor bits=${res.spearBits.toFixed(3)} vs delta1=${res.delta1stBits.toFixed(3)} rawQ=${res.rawQuantBits.toFixed(3)} ratio=${res.compressionVsF32.toFixed(2)}x roundtrip_err=${maxErr.toExponential(2)}`,
  );
}

function testFusedStream(tmp: string): void {
  const fB = parseFormula("0.5 - (x^2 / 24) + (x^2 * x^2) / 720");
  const fC = parseFormula("0.166667 - (x^2 / 120) + (x^2 * x^2) / 5040");
  const fD = parseFormula("0.083333 + (x^2 / 720) + (x^3 / 30240)");
  const outputs = [
    { name: "b", node: fB },
    { name: "c", node: fC },
    { name: "d", node: fD },
  ];

  const fused = toFusedStreamC(outputs, ["x"], { fnName: "se3_fused", reduce: "none" });
  const fusedSum = toFusedStreamC(outputs, ["x"], { fnName: "se3_sum", reduce: "sum" });
  assert(fused.cse.opsSavedByCse > 0, `expected CSE ops saved > 0, got ${fused.cse.opsSavedByCse}`);
  assert(
    fused.trafficReductionRatio > 1.2,
    `expected traffic reduction > 1.2, got ${fused.trafficReductionRatio}`,
  );
  assert(fusedSum.trafficReductionRatio > fused.trafficReductionRatio);

  const cPath = join(tmp, "fused_test.c");
  const binPath = join(tmp, "fused_test");
  writeFileSync(
    cPath,
    `${fused.code}
${fusedSum.code}
#include <stdio.h>
int main(void) {
    float x[8] = {0.1f, 0.3f, 0.5f, 0.9f, 1.2f, 1.5f, 2.0f, 2.5f};
    float b[8], c[8], d[8];
    se3_fused(x, b, c, d, 8);
    float sb = 0.0f, sc = 0.0f, sd = 0.0f;
    se3_sum(x, &sb, &sc, &sd, 8);
    printf("%.8f %.8f %.8f\\n", b[4], c[4], d[4]);
    printf("%.8f %.8f %.8f\\n", sb, sc, sd);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const [lineArr, lineSum] = execFileSync(binPath, { encoding: "utf8" }).trim().split("\n");
  const [cb, cc, cd] = lineArr.split(" ").map(Number);
  const [csb, csc, csd] = lineSum.split(" ").map(Number);
  const xs = [0.1, 0.3, 0.5, 0.9, 1.2, 1.5, 2.0, 2.5];
  const jb = evaluateScalar(fB, { x: xs[4] });
  const jc = evaluateScalar(fC, { x: xs[4] });
  const jd = evaluateScalar(fD, { x: xs[4] });
  const maxElemErr = Math.max(Math.abs(cb - jb), Math.abs(cc - jc), Math.abs(cd - jd));
  assert(maxElemErr < 1e-4, `fused elem parity drift: ${maxElemErr}`);

  const jsb = xs.reduce((s, v) => s + evaluateScalar(fB, { x: v }), 0);
  const jsc = xs.reduce((s, v) => s + evaluateScalar(fC, { x: v }), 0);
  const jsd = xs.reduce((s, v) => s + evaluateScalar(fD, { x: v }), 0);
  const maxSumErr = Math.max(Math.abs(csb - jsb), Math.abs(csc - jsc), Math.abs(csd - jsd));
  assert(maxSumErr < 1e-4, `fused sum parity drift: ${maxSumErr}`);
  console.log(
    `PASS: fused-cse ops_saved=${fused.cse.opsSavedByCse} bindings=${fused.cse.bindings.length} traffic=${fused.bytesPerElemUnfused}->${fused.bytesPerElemFused}B (${fused.trafficReductionRatio.toFixed(2)}x) sum_traffic=${fusedSum.trafficReductionRatio.toFixed(2)}x err=${maxSumErr.toExponential(2)}`,
  );
}

function testMemoryPolicy(): void {
  const rng = makeRng(9001);
  const trace: PolicyTraceItem[] = [];
  for (let i = 0; i < 256; i++) {
    const attn = Math.exp(-3.5 * rng()); // heavy-hitter attention
    const recency = i / 255;
    const noise_col = rng();
    const importance = attn * (0.4 + 0.6 * recency);
    trace.push({ features: { attn, recency, noise_col }, importance, bytes: 64 });
  }

  const res = discoverMemoryPolicy(trace, {
    budgets: [0.125, 0.25, 0.5],
    generations: 60,
    populationSize: 100,
    seed: 123,
  });
  assert(
    res.worstMarginOverRandom > 0.15,
    `expected worst margin over random > 0.15, got ${res.worstMarginOverRandom}`,
  );
  assert(
    res.meanOracleRatio >= 0.85,
    `expected meanOracleRatio >= 0.85, got ${res.meanOracleRatio}`,
  );
  assert(
    res.varsDropped.includes("noise_col"),
    `expected noise_col dropped, got used=${res.varsUsed.join(",")}`,
  );
  console.log(
    `PASS: policy oracle_ratio=${res.meanOracleRatio.toFixed(4)} worst_margin=${res.worstMarginOverRandom.toFixed(4)} dropped=[${res.varsDropped.join(",")}] formula=${res.formula}`,
  );
}

async function testMcpMemoryTools(): Promise<void> {
  const serverPath = resolve("packages/spear-mcp/dist/server.mjs");
  const child = spawn(process.execPath, [serverPath], {
    stdio: ["pipe", "pipe", "pipe"],
  });

  let stdoutBuf = "";
  const pending = new Map<number, (msg: any) => void>();
  child.stdout.on("data", (chunk: Buffer) => {
    stdoutBuf += chunk.toString();
    let nl = stdoutBuf.indexOf("\n");
    while (nl !== -1) {
      const line = stdoutBuf.slice(0, nl).trim();
      stdoutBuf = stdoutBuf.slice(nl + 1);
      if (line) {
        try {
          const msg = JSON.parse(line);
          if (typeof msg.id === "number" && pending.has(msg.id)) {
            const fn = pending.get(msg.id)!;
            pending.delete(msg.id);
            fn(msg);
          }
        } catch {
          // ignore non-JSON lines
        }
      }
      nl = stdoutBuf.indexOf("\n");
    }
  });

  const rpc = (id: number, method: string, params: Record<string, unknown>) =>
    new Promise<any>((res, rej) => {
      const timer = setTimeout(() => rej(new Error(`MCP timeout on ${method}`)), 60000);
      pending.set(id, (msg) => {
        clearTimeout(timer);
        res(msg);
      });
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });

  try {
    const init = await rpc(1, "initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "test-memory-bound", version: "1.0" },
    });
    assert(init.result?.serverInfo?.name === "spear-kernels");
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

    const list = await rpc(2, "tools/list", {});
    const toolNames: string[] = list.result.tools.map((t: any) => t.name);
    for (const req of ["discover", "discover_codec", "fuse_kernels", "discover_policy"]) {
      assert(toolNames.includes(req), `missing MCP tool: ${req}`);
    }

    const disc = await rpc(3, "tools/call", {
      name: "discover",
      arguments: {
        formula: "x^2 + 0.5 * y",
        lo: -2,
        hi: 2,
        rows: 200,
        generations: 50,
        populationSize: 100,
        profile: "memory_bound",
      },
    });
    assert(!disc.result?.isError, `MCP discover memory_bound failed: ${disc.result?.content?.[0]?.text}`);
    const discData = JSON.parse(disc.result.content[0].text);
    assert(discData.profile === "memory_bound" && discData.r2 >= 0.9);
    assert(discData.roofline && typeof discData.stream_c === "string");

    const rng = makeRng(77);
    const samples = Array.from({ length: 1024 }, () => {
      const u = Math.max(1e-5, Math.min(1 - 1e-5, rng())) - 0.5;
      return -0.3 * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
    });
    const codec = await rpc(4, "tools/call", {
      name: "discover_codec",
      arguments: { mode: "dequantizer", samples, bits: 4, generations: 40, populationSize: 80, seed: 5 },
    });
    assert(!codec.result?.isError, `MCP discover_codec failed: ${codec.result?.content?.[0]?.text}`);
    const codecData = JSON.parse(codec.result.content[0].text);
    assert(codecData.rmse_spear < codecData.rmse_uniform);

    const fuse = await rpc(5, "tools/call", {
      name: "fuse_kernels",
      arguments: {
        formulas: { a: "(x + 1)^2 + y", b: "(x + 1)^2 - y" },
        fnName: "pair_fused",
        reduce: "sum",
      },
    });
    assert(!fuse.result?.isError, `MCP fuse_kernels failed: ${fuse.result?.content?.[0]?.text}`);
    const fuseData = JSON.parse(fuse.result.content[0].text);
    assert(fuseData.ops_saved_by_cse > 0 && fuseData.traffic_reduction_ratio > 1);

    const trace = Array.from({ length: 64 }, (_, i) => {
      const attn = Math.exp(-3 * rng());
      const recency = i / 63;
      return { features: { attn, recency, junk: rng() }, importance: attn * (0.5 + 0.5 * recency) };
    });
    const pol = await rpc(6, "tools/call", {
      name: "discover_policy",
      arguments: { trace, budgets: [0.125, 0.25, 0.5], generations: 40, populationSize: 80, seed: 9 },
    });
    assert(!pol.result?.isError, `MCP discover_policy failed: ${pol.result?.content?.[0]?.text}`);
    const polData = JSON.parse(pol.result.content[0].text);
    assert(polData.worst_margin_over_random > 0.1);

    console.log(
      `PASS: MCP bundled tools=${toolNames.length} discover(r2=${discData.r2.toFixed(4)}) codec(4b) fuse(cse=${fuseData.ops_saved_by_cse}) policy(margin=${polData.worst_margin_over_random.toFixed(3)})`,
    );
  } finally {
    child.kill();
  }
}

async function main(): Promise<void> {
  const tmp = mkdtempSync(join(tmpdir(), "spear-mem-test-"));
  try {
    testRooflineAndColumnDrop();
    testDequantizer(tmp);
    testPredictor(tmp);
    testFusedStream(tmp);
    testMemoryPolicy();
    await testMcpMemoryTools();
    console.log("test-memory-bound: ALL CHECKS PASSED");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error("FAIL:", e);
  process.exit(1);
});
