// Comprehensive regression, C99 parity, and bundled MCP tests for the 6 new discovery axes:
//   1. Exhaustive BF16 kernel discovery (0..65535 verified + JS↔C99 bit-exact uint16 parity)
//   2. Learned Index CDF with exact error window (0 lookup mismatches vs std lower_bound)
//   3. Interval-arithmetic certified Branch-and-Bound envelopes (0 dense probe violations)
//   4. Symbolic differentiation parity across all smooth ops + Sobolev H^1 forward/backward CSE fusion
//   5. Closed-loop adaptive control (`speculative_draft` + `damped_pd`, OOD stable)
//   6. RK4 ODE rollout discovery + conserved Hamiltonian invariant discovery
//   7. Bundled MCP server stdio JSON-RPC checks (14 tools total)
//
// Usage: npx tsx scripts/test-discovery-axes.ts
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { evaluateScalar, parseFormula } from "../src/lib/spear/engine";
import {
  bf16ToF32,
  discoverBf16,
  discoverCertifiedBound,
  discoverLearnedIndex,
  enumerateBf16Domain,
  evalInterval,
  evaluateScalarF32,
  f32ToBf16,
} from "../src/lib/spear/certified-discovery";
import {
  differentiateNode,
  discoverControlLaw,
  discoverForwardBackward,
  discoverInvariant,
  discoverOde,
} from "../src/lib/spear/calculus-dynamics";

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

function testBf16(tmp: string): void {
  const res = discoverBf16("x / (1 + exp(-x))", {
    lo: -6,
    hi: 6,
    generations: 70,
    populationSize: 120,
    algebraicOnly: true,
    seed: 17,
  });
  assert(res.domainSize > 10000, `expected >10000 BF16 patterns, got ${res.domainSize}`);
  assert(res.maxAbsErr <= 0.15, `expected BF16 maxAbsErr <= 0.15, got ${res.maxAbsErr}`);

  const domain = enumerateBf16Domain(-6, 6);
  const cPath = join(tmp, "bf16_test.c");
  const binPath = join(tmp, "bf16_test");
  writeFileSync(
    cPath,
    `${res.cCode}
#include <stdio.h>
int main(void) {
    static uint16_t in[65536];
    static uint16_t out[65536];
    size_t cnt = 0;
    for (uint32_t b = 0; b < 65536u; ++b) {
        float v = spear_bf16_to_f32((uint16_t)b);
        if (isfinite(v) && v >= -6.0f && v <= 6.0f) {
            in[cnt++] = (uint16_t)b;
        }
    }
    spear_bf16_kernel(in, out, cnt);
    for (size_t i = 0; i < cnt; ++i) printf("%u %u\\n", in[i], out[i]);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const lines = execFileSync(binPath, { encoding: "utf8" }).trim().split("\n");
  assert.equal(lines.length, domain.length, "BF16 domain count mismatch between JS and C99");
  let mismatches = 0;
  for (const line of lines) {
    const [bStr, oStr] = line.split(" ");
    const inBits = Number(bStr);
    const cOutBits = Number(oStr);
    const jsOutBits = f32ToBf16(evaluateScalarF32(res.node, bf16ToF32(inBits)));
    if (cOutBits !== jsOutBits) mismatches++;
  }
  assert.equal(mismatches, 0, `BF16 JS↔C99 bit mismatches: ${mismatches}`);
  console.log(
    `PASS: bf16-silu domain=${res.domainSize} maxAbs=${res.maxAbsErr.toFixed(4)} maxUlp=${res.maxUlp} meanUlp=${res.meanUlp.toFixed(3)} exact=${res.exactMatchPct.toFixed(1)}% cost=${res.costUnits}/${res.targetCostUnits} bit_mismatches=0`,
  );
}

function testLearnedIndex(tmp: string): void {
  const n = 8192;
  const keys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const u = i / (n - 1);
    keys[i] = 100 + 900 * u * u; // quadratic skew: linear interpolation fails badly
  }
  const res = discoverLearnedIndex(keys, { generations: 70, populationSize: 120, seed: 23 });
  assert(res.maxError < 64, `expected learned index maxError < 64, got ${res.maxError}`);
  assert(res.comparisonsLearned < res.comparisonsStandard);

  const cPath = join(tmp, "index_test.c");
  const binPath = join(tmp, "index_test");
  writeFileSync(
    cPath,
    `${res.cCode}
#include <stdio.h>
#include <stdlib.h>
static size_t std_lower_bound(const float *keys, size_t n, float q) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t m = lo + ((hi - lo) >> 1);
        if (keys[m] < q) lo = m + 1;
        else hi = m;
    }
    return lo;
}
int main(void) {
    const size_t n = ${n}u;
    float *keys = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        float u = (float)i / (float)(n - 1u);
        keys[i] = 100.0f + 900.0f * u * u;
    }
    size_t mm = 0;
    uint32_t st = 123456u;
    for (size_t q = 0; q < 2000u; ++q) {
        float val;
        if (q == 0u) val = 50.0f;
        else if (q == 1u) val = 100.0f;
        else if (q == 2u) val = 1000.0f;
        else if (q == 3u) val = 1200.0f;
        else if (q % 2u == 0u) { st = st * 1664525u + 1013904223u; val = keys[st % n]; }
        else { st = st * 1664525u + 1013904223u; val = 90.0f + 920.0f * ((float)(st & 0xFFFFu) / 65535.0f); }
        if (spear_index_lower_bound(keys, n, val) != std_lower_bound(keys, n, val)) mm++;
    }
    printf("%zu\\n", mm);
    free(keys);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const mm = Number(execFileSync(binPath, { encoding: "utf8" }).trim());
  assert.equal(mm, 0, `learned index lookup mismatches: ${mm}`);
  console.log(
    `PASS: learned-index n=${n} maxErr=${res.maxError} window=${res.windowSize} cmp=${res.comparisonsStandard}->${res.comparisonsLearned} (${res.searchReductionRatio.toFixed(2)}x) mismatches=0`,
  );
}

function testCertifiedBound(): void {
  const cases: { name: string; formula: string; lo: number; hi: number; dir: "upper" | "lower" }[] = [
    { name: "exp_neg_sq", formula: "exp(-(x^2))", lo: -3, hi: 3, dir: "upper" },
    { name: "sin_pos", formula: "sin(x)", lo: 0, hi: 3, dir: "upper" },
  ];
  for (const c of cases) {
    const res = discoverCertifiedBound(c.formula, {
      direction: c.dir,
      lo: c.lo,
      hi: c.hi,
      subdivisions: 64,
      generations: 60,
      populationSize: 120,
      seed: 31,
    });
    assert.equal(res.certified, true, `${c.name} should be interval-certified`);
    assert(res.minMargin >= 0, `${c.name} minMargin < 0: ${res.minMargin}`);
    assert(res.pruningRate > 0.3, `${c.name} pruningRate too low: ${res.pruningRate}`);

    const target = parseFormula(c.formula);
    let violations = 0;
    for (let i = 0; i <= 4096; i++) {
      const x = c.lo + ((c.hi - c.lo) * i) / 4096;
      const tv = evaluateScalar(target, { x });
      const bv = evaluateScalar(res.node, { x });
      if (c.dir === "upper" && bv + 1e-9 < tv) violations++;
      if (c.dir === "lower" && bv - 1e-9 > tv) violations++;
    }
    assert.equal(violations, 0, `${c.name} had ${violations} point violations`);
    // Sanity check sound evalInterval on single point.
    const iv = evalInterval(res.node, { x: { lo: c.lo, hi: c.lo + 0.1 } });
    assert(Number.isFinite(iv.lo) && Number.isFinite(iv.hi));
    console.log(
      `PASS: certified-bound ${c.name} certified=true boxes=${res.subBoxCount} minMargin=${res.minMargin.toExponential(2)} prune=${(res.pruningRate * 100).toFixed(1)}% cost=${res.costUnits}/${res.targetCostUnits} violations=0`,
    );
  }
}

function testSymbolicGradAndH1(tmp: string): void {
  const opsToCheck = [
    "x^2 + 3*x - 1",
    "x^3 - 0.5*x^2",
    "sin(x) * cos(x)",
    "exp(-0.5*x)",
    "tanh(x)",
    "atan(x)",
    "erf(x)",
    "log(x + 2)",
    "asin(0.5*x)",
    "acos(0.5*x)",
    "x / (x^2 + 1)",
    "sqrt(x + 2)",
  ];
  const h = 1e-6;
  let maxGradErr = 0;
  for (const expr of opsToCheck) {
    const nd = parseFormula(expr);
    const dnd = differentiateNode(nd, "x");
    for (const x of [-0.7, -0.2, 0.35, 0.9]) {
      const sym = evaluateScalar(dnd, { x });
      const num = (evaluateScalar(nd, { x: x + h }) - evaluateScalar(nd, { x: x - h })) / (2 * h);
      const err = Math.abs(sym - num);
      if (err > maxGradErr) maxGradErr = err;
      assert(err < 1e-4, `differentiateNode mismatch for ${expr} at x=${x}: sym=${sym} num=${num}`);
    }
  }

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
  assert(fb.r2 >= 0.99, `H1 r2 too low: ${fb.r2}`);
  assert(fb.r2Grad >= 0.98, `H1 r2Grad too low: ${fb.r2Grad}`);
  assert(fb.cseOpsSaved > 0, `expected cseOpsSaved > 0, got ${fb.cseOpsSaved}`);

  const cPath = join(tmp, "grad_test.c");
  const binPath = join(tmp, "grad_test");
  writeFileSync(
    cPath,
    `${fb.fusedC}
#include <stdio.h>
int main(void) {
    float x[5] = {-2.5f, -0.8f, 0.0f, 1.1f, 3.2f};
    float y[5], dy[5];
    spear_fwd_bwd(x, y, dy, 5);
    for (int i = 0; i < 5; ++i) printf("%.8f %.8f\\n", y[i], dy[i]);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const lines = execFileSync(binPath, { encoding: "utf8" }).trim().split("\n");
  const xs = [-2.5, -0.8, 0.0, 1.1, 3.2];
  let maxErr = 0;
  for (let i = 0; i < xs.length; i++) {
    const [cy, cdy] = lines[i].split(" ").map(Number);
    const jy = evaluateScalar(fb.node, { x: xs[i] });
    const jdy = evaluateScalar(fb.gradNode, { x: xs[i] });
    maxErr = Math.max(maxErr, Math.abs(cy - jy), Math.abs(cdy - jdy));
  }
  assert(maxErr < 1e-4, `fused fwd/bwd parity drift: ${maxErr}`);
  console.log(
    `PASS: grad-H1 diff_err=${maxGradErr.toExponential(2)} r2=${fb.r2.toFixed(5)} r2_grad=${fb.r2Grad.toFixed(5)} cse_saved=${fb.cseOpsSaved} traffic=${fb.trafficReductionRatio.toFixed(2)}x c_err=${maxErr.toExponential(2)}`,
  );
}

function testControl(): void {
  const draft = discoverControlLaw({ mode: "speculative_draft", generations: 50, populationSize: 80, seed: 55 });
  assert.equal(draft.oodStable, true);
  assert(draft.gainVsFixedPct > 0, `expected speculative_draft gain > 0%, got ${draft.gainVsFixedPct}`);

  const pd = discoverControlLaw({ mode: "damped_pd", generations: 50, populationSize: 80, seed: 66 });
  assert.equal(pd.oodStable, true);
  assert(pd.gainVsFixedPct > 50, `expected damped_pd gain > 50%, got ${pd.gainVsFixedPct}`);

  console.log(
    `PASS: control draft_gain=+${draft.gainVsFixedPct.toFixed(2)}% (ood=true) pd_cost_reduction=${pd.gainVsFixedPct.toFixed(1)}% (ood=true)`,
  );
}

function testOdeAndInvariant(tmp: string): void {
  // Logistic growth: du/dt = u * (1 - u), exact solution u(t) = 1 / (1 + ((1-u0)/u0) * exp(-t))
  const n = 80;
  const ts = new Float64Array(n);
  const us = new Float64Array(n);
  const u0 = 0.1;
  for (let i = 0; i < n; i++) {
    ts[i] = i * 0.1;
    us[i] = 1 / (1 + ((1 - u0) / u0) * Math.exp(-ts[i]));
  }
  const ode = discoverOde(ts, us, { generations: 60, populationSize: 100, seed: 77 });
  assert(ode.rolloutR2Train >= 0.99, `ODE train R2 too low: ${ode.rolloutR2Train}`);
  assert(ode.rolloutR2Holdout >= 0.98, `ODE holdout R2 too low: ${ode.rolloutR2Holdout}`);

  const cPath = join(tmp, "ode_test.c");
  const binPath = join(tmp, "ode_test");
  writeFileSync(
    cPath,
    `${ode.cCode}
#include <stdio.h>
int main(void) {
    float out[${n}];
    spear_ode_rk4(${u0}f, 0.1f, ${n}u, out);
    float max_e = 0.0f;
    for (size_t i = 0; i < ${n}u; ++i) {
        float t = 0.1f * (float)i;
        float ex = 1.0f / (1.0f + 9.0f * expf(-t));
        float e = fabsf(out[i] - ex);
        if (e > max_e) max_e = e;
    }
    printf("%.8f\\n", max_e);
    return 0;
}
`,
  );
  execFileSync("gcc", ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", cPath, "-lm", "-o", binPath]);
  const cErr = Number(execFileSync(binPath, { encoding: "utf8" }).trim());
  assert(cErr < 5e-3, `ODE C99 RK4 parity error too high: ${cErr}`);

  // Harmonic oscillator invariant: H = 0.5 * (p^2 + q^2)
  const radii = [0.5, 1.2, 2.0, 3.1];
  const trajectories = radii.map((R) => {
    const q: number[] = [];
    const p: number[] = [];
    for (let i = 0; i < 64; i++) {
      const th = (2 * Math.PI * i) / 64;
      q.push(R * Math.cos(th));
      p.push(-R * Math.sin(th));
    }
    return { vars: { q, p } };
  });
  const inv = discoverInvariant(trajectories, { generations: 60, populationSize: 100, seed: 88 });
  assert(inv.conservationRatio < 1e-4, `invariant ratio too high: ${inv.conservationRatio}`);
  console.log(
    `PASS: ode-rk4 r2_tr=${ode.rolloutR2Train.toFixed(5)} r2_ho=${ode.rolloutR2Holdout.toFixed(5)} c_err=${cErr.toExponential(2)} | invariant ratio=${inv.conservationRatio.toExponential(2)} formula=${inv.formula}`,
  );

  // Non-trivial invariant with a cross term: for xdot = p + x/2, pdot = -x - p/2
  // the conserved quantity is x*p + x^2 + p^2 (a plain x^2+p^2 seed is NOT conserved).
  {
    const integrate = (x0: number, p0: number) => {
      const xs: number[] = [];
      const ps: number[] = [];
      let x = x0;
      let p = p0;
      const dt = 0.01;
      const f = (x: number, p: number): [number, number] => [p + 0.5 * x, -x - 0.5 * p];
      for (let i = 0; i < 400; i++) {
        xs.push(x);
        ps.push(p);
        const [k1x, k1p] = f(x, p);
        const [k2x, k2p] = f(x + 0.5 * dt * k1x, p + 0.5 * dt * k1p);
        const [k3x, k3p] = f(x + 0.5 * dt * k2x, p + 0.5 * dt * k2p);
        const [k4x, k4p] = f(x + dt * k3x, p + dt * k3p);
        x += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
        p += (dt / 6) * (k1p + 2 * k2p + 2 * k3p + k4p);
      }
      return { vars: { x: xs, p: ps } };
    };
    const trajA = integrate(1.0, 0.0);
    const trajB = integrate(0.2, -0.7);
    const cross = discoverInvariant([trajA, trajB], { generations: 60, populationSize: 100, seed: 3 });
    assert(cross.conservationRatio < 1e-6, `cross-term invariant ratio too high: ${cross.conservationRatio}`);
    // maxDepth is accepted: quartic invariants (Duffing) need >= 5.
    const deep = discoverInvariant([trajA, trajB], { generations: 15, populationSize: 20, seed: 3, maxDepth: 6 });
    assert(Number.isFinite(deep.conservationRatio), "maxDepth option not accepted");
    console.log(
      `PASS: invariant cross-term ratio=${cross.conservationRatio.toExponential(2)} formula=${cross.formula} | maxDepth=6 smoke ratio=${deep.conservationRatio.toExponential(2)}`,
    );
  }
}

async function testMcpAllTools(): Promise<void> {
  const serverPath = resolve("packages/spear-mcp/dist/server.mjs");
  const child = spawn(process.execPath, [serverPath], { stdio: ["pipe", "pipe", "pipe"] });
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
          // ignore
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
    await rpc(1, "initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "test-discovery-axes", version: "1.0" },
    });
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

    const list = await rpc(2, "tools/list", {});
    const names: string[] = list.result.tools.map((t: any) => t.name);
    assert(names.length >= 14, `expected >= 14 MCP tools, got ${names.length}: ${names.join(",")}`);

    const rBf16 = await rpc(3, "tools/call", {
      name: "discover_bf16",
      arguments: { formula: "x / (1 + exp(-x))", lo: -4, hi: 4, generations: 30, populationSize: 60, seed: 1 },
    });
    assert(!rBf16.result?.isError, `discover_bf16 error: ${rBf16.result?.content?.[0]?.text}`);

    const keys = Array.from({ length: 128 }, (_, i) => i * i);
    const rIdx = await rpc(4, "tools/call", {
      name: "discover_index",
      arguments: { keys, generations: 30, populationSize: 60, seed: 2 },
    });
    assert(!rIdx.result?.isError, `discover_index error: ${rIdx.result?.content?.[0]?.text}`);

    const rBnd = await rpc(5, "tools/call", {
      name: "discover_bound",
      arguments: { formula: "exp(-(x^2))", lo: -2, hi: 2, subdivisions: 32, generations: 30, populationSize: 60, seed: 3 },
    });
    assert(!rBnd.result?.isError, `discover_bound error: ${rBnd.result?.content?.[0]?.text}`);
    assert.equal(JSON.parse(rBnd.result.content[0].text).certified, true);

    const rGrad = await rpc(6, "tools/call", {
      name: "discover_grad",
      arguments: { formula: "x / (1 + exp(-x))", lo: -4, hi: 4, generations: 30, populationSize: 60, seed: 4 },
    });
    assert(!rGrad.result?.isError, `discover_grad error: ${rGrad.result?.content?.[0]?.text}`);

    const rCtrl = await rpc(7, "tools/call", {
      name: "discover_control",
      arguments: { mode: "speculative_draft", generations: 25, populationSize: 60, seed: 5 },
    });
    assert(!rCtrl.result?.isError, `discover_control error: ${rCtrl.result?.content?.[0]?.text}`);

    const ts = Array.from({ length: 40 }, (_, i) => i * 0.1);
    const us = ts.map((t) => 1 / (1 + 9 * Math.exp(-t)));
    const rOde = await rpc(8, "tools/call", {
      name: "discover_ode",
      arguments: { mode: "ode", t: ts, u: us, generations: 30, populationSize: 60, seed: 6 },
    });
    assert(!rOde.result?.isError, `discover_ode error: ${rOde.result?.content?.[0]?.text}`);

    console.log(`PASS: MCP bundled tools=${names.length} (all 6 new discovery tools OK)`);
  } finally {
    child.kill();
  }
}

async function main(): Promise<void> {
  const tmp = mkdtempSync(join(tmpdir(), "spear-axes-test-"));
  try {
    testBf16(tmp);
    testLearnedIndex(tmp);
    testCertifiedBound();
    testSymbolicGradAndH1(tmp);
    testControl();
    testOdeAndInvariant(tmp);
    await testMcpAllTools();
    console.log("test-discovery-axes: ALL CHECKS PASSED");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error("FAIL:", e);
  process.exit(1);
});
