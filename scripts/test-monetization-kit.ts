#!/usr/bin/env -S npx tsx
// End-to-end verification suite for SPEAR 24h monetization kit:
//   1. Pro 24-kernel 0-import WASM32 SIMD128 pack drift + parity (0 imports, diffScal=0, maxErr64<1e-4, silu inPlace>=2.0x)
//      + AudioWorkletProcessor JS syntax check
//   2. Offer #1/#3: scripts/spear-sprint.ts (standard + --mcu)
//   3. Offer #4: scripts/spear-calibrate.ts (index, codec, filter)
//   4. Offer #5: src/mcp/http-server.ts (401 unauth, /health, /mcp tools/list + emit_fast, /usage increment)

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { evaluateNode, parseFormula } from "../src/lib/spear/engine.js";
import { generateWasmProArtifacts } from "../src/lib/spear/monetization.js";
import { createSpearHttpServer } from "../src/mcp/http-server.js";

const root = resolve(fileURLToPath(new URL("..", import.meta.url)));

async function checkProWasmPack(): Promise<void> {
  const expected = generateWasmProArtifacts();
  for (const [rel, content] of Object.entries(expected)) {
    const abs = join(root, ...rel.split("/"));
    assert(existsSync(abs), `missing pro pack artifact: ${rel}`);
    assert.equal(readFileSync(abs, "utf8"), content, `drift on ${rel} (run: npx tsx scripts/gen-wasm-pro-pack.ts)`);
  }

  execFileSync("node", ["--check", join(root, "packages", "spear-wasm-pro", "audioworklet-processor.js")], { stdio: "pipe" });

  const mod = await import(pathToFileURL(join(root, "docs", "spear-wasm-pro-pack.js")).href) as {
    SPEAR_WASM_PRO_KERNELS: Array<{ id: string; formula: string; domain: [number, number] }>;
    loadProWasmKernel: (id: string) => Promise<{
      meta: { id: string; formula: string; domain: [number, number] };
      simdBytes: Uint8Array;
      scalarBytes: Uint8Array;
      simd: { run: (inputs: Float32Array[], out: Float32Array) => void };
      scalar: { run: (inputs: Float32Array[], out: Float32Array) => void };
    }>;
    benchProWasmKernel: (id: string, n?: number, reps?: number) => Promise<{
      inPlaceSpeedup: number;
      withCopySpeedup: number;
      diffScal: number;
      simdBytes: number;
      scalarBytes: number;
    }>;
  };
  assert.equal(mod.SPEAR_WASM_PRO_KERNELS.length, 24, `expected 24 pro kernels, got ${mod.SPEAR_WASM_PRO_KERNELS.length}`);
  const N = 2051;
  let worstErr64 = 0;
  for (const k of mod.SPEAR_WASM_PRO_KERNELS) {
    const loaded = await mod.loadProWasmKernel(k.id);
    assert.equal(WebAssembly.Module.imports(new WebAssembly.Module(loaded.simdBytes as BufferSource)).length, 0, `${k.id} simd imports != 0`);
    assert.equal(WebAssembly.Module.imports(new WebAssembly.Module(loaded.scalarBytes as BufferSource)).length, 0, `${k.id} scalar imports != 0`);
    const [lo, hi] = k.domain;
    const x32 = new Float32Array(N);
    const x64 = new Float64Array(N);
    for (let i = 0; i < N; i++) { x32[i] = lo + ((hi - lo) * i) / (N - 1); x64[i] = x32[i]; }
    const outSimd = new Float32Array(N);
    const outScal = new Float32Array(N);
    loaded.simd.run([x32], outSimd);
    loaded.scalar.run([x32], outScal);
    const ref64 = evaluateNode(parseFormula(k.formula), { x: x64 }, N);
    let diffScal = 0;
    let err64 = 0;
    for (let i = 0; i < N; i++) {
      diffScal = Math.max(diffScal, Math.abs(outSimd[i] - outScal[i]));
      err64 = Math.max(err64, Math.abs(outSimd[i] - ref64[i]));
    }
    assert.equal(diffScal, 0, `${k.id} diffScal=${diffScal}`);
    assert(err64 < 1e-4, `${k.id} maxErr64=${err64} >= 1e-4`);
    if (err64 > worstErr64) worstErr64 = err64;
  }
  const b = await mod.benchProWasmKernel("silu_fast", 65539, 120);
  assert(b.inPlaceSpeedup >= 2.0, `pro silu_fast in-place ${b.inPlaceSpeedup.toFixed(2)}x < 2.0x`);
  console.log(
    `PASS: pro-wasm-pack kernels=24 imports=0 diffScal=0 worstErr64=${worstErr64.toExponential(2)} silu_fast(inPlace=${b.inPlaceSpeedup.toFixed(2)}x, withCopy=${b.withCopySpeedup.toFixed(2)}x) audioworklet=ok`,
  );
}

function checkSprintCli(): void {
  const tmp = mkdtempSync(join(tmpdir(), "spear-test-sprint-"));
  try {
    const outStd = execFileSync(
      "npx",
      [
        "tsx",
        join(root, "scripts", "spear-sprint.ts"),
        "--client", "ci-test",
        "--fn", "silu_ci",
        "--formula", "x / (1 + exp(-x))",
        "--domain", "-6,6",
        "--mcu",
        "--out", tmp,
      ],
      { encoding: "utf8", cwd: root },
    );
    assert(outStd.includes("PASS: spear-sprint"), `unexpected sprint output: ${outStd}`);
    assert(existsSync(join(tmp, "silu_ci.h")), "missing silu_ci.h");
    assert(existsSync(join(tmp, "silu_ci.xl")), "missing silu_ci.xl");
    assert(existsSync(join(tmp, "DELIVERY-REPORT.md")), "missing DELIVERY-REPORT.md");
    const rep = readFileSync(join(tmp, "DELIVERY-REPORT.md"), "utf8");
    assert(rep.includes("-Wpedantic") && rep.includes("PASS"), "report missing -Wpedantic PASS");
    console.log("PASS: sprint-cli mcu=true header+xl+report verified");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

function checkCalibrateCli(): void {
  const tmp = mkdtempSync(join(tmpdir(), "spear-test-cal-"));
  try {
    for (const mode of ["index", "codec", "filter"] as const) {
      const sub = join(tmp, mode);
      const out = execFileSync(
        "npx",
        [
          "tsx",
          join(root, "scripts", "spear-calibrate.ts"),
          "--mode", mode,
          "--demo",
          "--fn", `cal_${mode}`,
          "--out", sub,
        ],
        { encoding: "utf8", cwd: root },
      );
      assert(out.includes(`PASS: spear-calibrate mode=${mode}`), `calibrate ${mode} failed: ${out}`);
      assert(existsSync(join(sub, "CALIBRATION-REPORT.md")), `missing report for ${mode}`);
    }
    console.log("PASS: calibrate-cli modes=index,codec,filter verified");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

async function checkHttpMcpServer(): Promise<void> {
  const srv = createSpearHttpServer({ apiKeys: { "test-key": 10 }, allowUnauth: false });
  await new Promise<void>((res) => srv.listen(0, "127.0.0.1", res));
  const addr = srv.address();
  assert(addr && typeof addr === "object", "failed to bind test server");
  const base = `http://127.0.0.1:${addr.port}`;
  try {
    const h = await fetch(`${base}/health`);
    assert.equal(h.status, 200);
    const hj = await h.json() as { status: string; tools: string[] };
    assert.equal(hj.status, "ok");
    assert(hj.tools.includes("emit_fast"), "missing emit_fast on HTTP MCP");

    const unauth = await fetch(`${base}/mcp`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
    });
    assert.equal(unauth.status, 401, "expected 401 without Bearer token");

    const listRes = await fetch(`${base}/mcp`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer test-key" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }),
    });
    assert.equal(listRes.status, 200);
    const listJson = await listRes.json() as { result: { tools: Array<{ name: string }> } };
    assert(listJson.result.tools.length >= 8, "expected >=8 HTTP MCP tools");

    const callRes = await fetch(`${base}/mcp`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer test-key" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: { name: "emit_fast", arguments: { formula: "x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))", lo: -6, hi: 6 } },
      }),
    });
    assert.equal(callRes.status, 200);
    const callJson = await callRes.json() as { result: { content: Array<{ text: string }> } };
    const payload = JSON.parse(callJson.result.content[0].text) as { wasm_imports: number; gpu_runtime: string };
    assert.equal(payload.wasm_imports, 0);
    assert.equal(payload.gpu_runtime, "unverified");

    const usageRes = await fetch(`${base}/usage`, { headers: { authorization: "Bearer test-key" } });
    assert.equal(usageRes.status, 200);
    const uj = await usageRes.json() as { used: number; remaining: number };
    assert.equal(uj.used, 1);
    assert.equal(uj.remaining, 9);

    console.log("PASS: http-mcp-server auth=401 health=200 emit_fast=ok quota=1/10");
  } finally {
    await new Promise<void>((res, rej) => srv.close((err) => (err ? rej(err) : res())));
  }
}

async function main(): Promise<void> {
  const sections: Array<[string, () => void | Promise<void>]> = [
    ["pro-wasm-pack", checkProWasmPack],
    ["sprint-cli", checkSprintCli],
    ["calibrate-cli", checkCalibrateCli],
    ["http-mcp-server", checkHttpMcpServer],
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
  if (errors.length > 0) throw new Error(`${errors.length} check(s) failed:\n- ${errors.join("\n- ")}`);
  console.log("test-monetization-kit: ALL CHECKS PASSED");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
