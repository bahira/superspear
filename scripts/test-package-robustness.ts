// Robustness suite for the exported npm package (issue #59), modelled on
// xeno-2765's robustness_safetensors.py / merge_robustness.py: verify the
// intact artifacts first, then corrupt copies and record what is caught.
//
// Intact invariants:
//   1. index.js and index.cjs export the same kernel ids;
//   2. every variant (precise/fast) has a callable eval and a wasmBase64 that
//      decodes to a VALID wasm module;
//   3. stats.js exports everything stats.d.ts declares.
//
// Corruption experiments (each on a throwaway copy):
//   A. truncated index.js        -> the import must reject          (expected: caught)
//   B. missing stats.js          -> stats import rejects, main OK   (expected: caught)
//   C. 100 single-byte flips in a wasmBase64 -> measured: validation / parity / missed
//   D. one byte flipped in a comment        -> nothing catches it   (expected: NOT caught,
//      which is exactly why artifacts need a manifest, TOP100 #60)
//
// Usage: npx tsx scripts/test-exports-robustness.ts
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

type Variant = { eval: (...a: number[]) => number; js: string; c: string; py: string; wasmBase64: string };
type Kernel = { id: string; precise: Variant; fast?: Variant; meta: Record<string, unknown> };

const PKG = join(process.cwd(), "packages", "spear-kernels");

async function importFresh(dir: string): Promise<{ kernels: Record<string, Kernel> }> {
  // unique dir per copy: node caches modules by resolved path
  return (await import(pathToFileURL(join(dir, "index.js")).href)) as { kernels: Record<string, Kernel> };
}

function stagingCopy(): string {
  const dir = mkdtempSync(join(tmpdir(), "spear-exports-"));
  cpSync(PKG, dir, { recursive: true });
  return dir;
}

async function main(): Promise<void> {
  const failures: string[] = [];
  const dirs: string[] = [];
  const report = (ok: boolean, what: string) => {
    console.log(`  ${ok ? "ok  " : "FAIL"} ${what}`);
    if (!ok) failures.push(what);
  };

  // ---------- intact invariants ----------
  const esm = await importFresh(PKG);
  const cjs = createRequire(import.meta.url)(join(PKG, "index.cjs")) as { kernels: Record<string, Kernel> };
  const ids = Object.keys(esm.kernels);
  const cjsIds = Object.keys(cjs.kernels);
  report(ids.length > 0 && ids.length === cjsIds.length && ids.every((id, i) => cjsIds[i] === id),
    `index.js and index.cjs export the same ${ids.length} kernel ids`);

  let variants = 0, badWasm = 0, badEval = 0;
  for (const k of Object.values(esm.kernels)) {
    for (const v of [k.precise, k.fast]) {
      if (!v) continue;
      variants++;
      if (typeof v.eval !== "function") badEval++;
      if (!WebAssembly.validate(Buffer.from(v.wasmBase64, "base64"))) badWasm++;
    }
  }
  report(badEval === 0, `every one of the ${variants} variants has a callable eval`);
  report(badWasm === 0, `every one of the ${variants} wasmBase64 payloads is a valid wasm module`);

  const statsDts = readFileSync(join(PKG, "stats.d.ts"), "utf8");
  const declared = [...statsDts.matchAll(/export declare (?:const|function) (\w+)/g)].map((m) => m[1]);
  const stats = (await import(pathToFileURL(join(PKG, "stats.js")).href)) as Record<string, unknown>;
  const missingStats = declared.filter((name) => typeof stats[name] !== "function");
  report(missingStats.length === 0, `stats.js provides all ${declared.length} declared helpers${missingStats.length ? " (missing: " + missingStats.join(", ") + ")" : ""}`);

  // ---------- corruption experiments ----------
  // A. truncated index.js must not import
  {
    const dir = stagingCopy(); dirs.push(dir);
    const p = join(dir, "index.js");
    const src = readFileSync(p, "utf8");
    writeFileSync(p, src.slice(0, Math.floor(src.length * 0.6)));
    let caught = false;
    try { await importFresh(dir); } catch { caught = true; }
    report(caught, "A. truncated index.js is rejected at import");
  }

  // B. missing stats shard: main entry still works, the stats subpath fails loudly
  {
    const dir = stagingCopy(); dirs.push(dir);
    rmSync(join(dir, "stats.js"));
    const mainOk = (await importFresh(dir)).kernels !== undefined;
    let statsCaught = false;
    try { await import(pathToFileURL(join(dir, "stats.js")).href + "?missing"); } catch { statsCaught = true; }
    report(mainOk && statsCaught, "B. missing stats.js: main entry loads, stats import fails loudly");
  }

  // C. how many single-byte flips in a wasmBase64 are caught? Measured, not
  //    asserted: validation catches structural damage, a parity check catches
  //    the rest that lands on used constants; what neither catches is the
  //    manifest gap (TOP100 #60).
  {
    const k = esm.kernels[ids[0]];
    const b64 = k.precise.wasmBase64;
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const env = { env: { exp: Math.exp, sin: Math.sin, cos: Math.cos, atan: Math.atan, asin: Math.asin, acos: Math.acos, log: Math.log, tanh: Math.tanh, erf: (x: number) => x } };
    const probes = [0.3, 1.3, 2.7];
    let invalid = 0, parity = 0, missed = 0;
    const N = 100;
    for (let i = 0; i < N; i++) {
      const at = 8 + Math.floor((b64.length - 8) * (i / N));
      const flipped = b64.slice(0, at) + alphabet[(alphabet.indexOf(b64[at]) + 1) % 64] + b64.slice(at + 1);
      const bytes = Buffer.from(flipped, "base64");
      if (!WebAssembly.validate(bytes)) { invalid++; continue; }
      let fn: (...a: number[]) => number;
      try {
        const mod = await WebAssembly.instantiate(bytes, env);
        fn = (mod.instance.exports as Record<string, unknown>)["spear"] as (...a: number[]) => number;
      } catch { invalid++; continue; } // e.g. a flip in the import names: rejected at instantiation
      if (typeof fn !== "function") { invalid++; continue; } // e.g. a flip in the export name
      if (probes.some((x) => Math.abs(fn(x) - k.precise.eval(x)) > 1e-12)) parity++;
      else missed++;
    }
    console.log(`  info C. ${N} single-byte flips: ${invalid} caught by wasm validation, ${parity} by parity, ${missed} NOT caught (manifest gap, TOP100 #60)`);
  }

  // D. one byte flipped in a comment is NOT caught: identity needs a manifest
  {
    const dir = stagingCopy(); dirs.push(dir);
    const p = join(dir, "index.js");
    const src = readFileSync(p, "utf8");
    const at = src.indexOf("//");
    writeFileSync(p, src.slice(0, at + 2) + (src[at + 2] === "x" ? "y" : "x") + src.slice(at + 3));
    let caught = false;
    try { await importFresh(dir); } catch { caught = true; }
    console.log(`  ${caught ? "caught" : "NOT caught"} D. one byte flipped in a comment (expected: NOT caught without a manifest, see TOP100 #60)`);
  }

  for (const d of dirs) rmSync(d, { recursive: true, force: true });

  if (failures.length) {
    console.error(`\n${failures.length} robustness check(s) failed`);
    process.exit(1);
  }
  console.log(`\nRESULT: PASS (${variants} wasm variants valid, corruptions A-B caught)`);
}

main();
