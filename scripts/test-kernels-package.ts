// Smoke-tests packages/spear-kernels against the ledger: every shipped kernel
// is rebuilt from its AST, instantiated with the documented env, and compared
// with the shipped JS eval on deterministic probe points.
// Run: npx tsx scripts/test-kernels-package.ts
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

import { kernels, kernelIds } from "../packages/spear-kernels/index.js";
import stats from "../packages/spear-kernels/stats.js";
import { erf } from "../src/lib/spear/math-utils";
import { parseNode, type SerializedNode } from "../src/lib/spear/engine";
import { collectWasmVars, toWasmBytes, WASM_IMPORTS } from "../src/lib/spear/wasm";

interface LedgerEntry {
  seed?: number;
  tree?: SerializedNode;
  fastTree?: SerializedNode;
  fast?: { tree?: SerializedNode };
}
type Ledger = Record<string, LedgerEntry>;

// The env documented in packages/spear-kernels/README.md. Keep it complete:
// instantiation fails as soon as a kernel imports a function missing here.
const ENV: Record<string, (v: number) => number> = {
  exp: Math.exp,
  sin: Math.sin,
  cos: Math.cos,
  atan: Math.atan,
  asin: (v) => Math.asin(Math.max(-1, Math.min(1, v))),
  log: (v) => Math.log(v > 1e-30 ? v : 1e-30),
  tanh: Math.tanh,
  acos: (v) => Math.acos(Math.max(-1, Math.min(1, v))),
  erf,
};

function hash(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193) >>> 0;
  return h >>> 0;
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x1_0000_0000;
  };
}

// Probe points are derived from each ledger record (id + seed), so no kernel
// needs a hand-curated table and the same inputs are used on every run.
function probesFor(id: string, entry: LedgerEntry, vars: string[]): number[][] {
  const rng = makeRng(hash(id) ^ (entry.seed ?? 0));
  const points = [vars.map(() => 0.7)];
  for (let p = 0; p < 2; p++) points.push(vars.map(() => rng() * 4 - 2));
  return points;
}

async function instantiate(b64: string): Promise<(...args: number[]) => number> {
  const bytes = Uint8Array.from(Buffer.from(b64, "base64"));
  const { instance } = await WebAssembly.instantiate(bytes, { env: ENV });
  const fn = instance.exports.spear as (...a: number[]) => number;
  if (typeof fn !== "function") throw new Error("export `spear` absent");
  return fn;
}

async function main() {
  const root = join(import.meta.dirname ?? ".", "..");
  const ledger = JSON.parse(readFileSync(join(root, "spear-hall-of-fame.json"), "utf8")) as Ledger;
  const readme = readFileSync(join(root, "packages", "spear-kernels", "README.md"), "utf8");

  let failures = 0;
  const fail = (msg: string) => { failures++; console.error(`✗ ${msg}`); };

  // The documented env must cover every import the WASM backend can emit.
  const importNames = WASM_IMPORTS.map((i) => i.name).sort();
  if (importNames.join() !== Object.keys(ENV).sort().join()) {
    fail(`ENV covers [${Object.keys(ENV).sort()}] but wasm.ts imports [${importNames}]`);
  }
  for (const name of importNames) {
    if (!new RegExp(`\\b${name}\\s*[:,]`).test(readme)) fail(`README env does not document \`${name}\``);
  }

  // The package must contain exactly the ledger kernels, no more, no less.
  const ledgerIds = Object.keys(ledger).filter((id) => ledger[id].tree).sort();
  if (kernelIds.slice().sort().join() !== ledgerIds.join()) {
    const missing = ledgerIds.filter((id) => !kernelIds.includes(id));
    const extra = kernelIds.filter((id) => !ledgerIds.includes(id));
    fail(`kernelIds drift: missing [${missing}] extra [${extra}]`);
  }

  let checks = 0;
  let badProbes = 0;
  let variants = 0;
  const require = createRequire(import.meta.url);
  const cjs = require("../packages/spear-kernels/index.cjs") as {
    kernels: typeof kernels;
    kernelIds: string[];
  };

  // The CJS entry is generated separately from the ESM one: verify parity.
  if (cjs.kernelIds.slice().sort().join() !== kernelIds.slice().sort().join()) {
    fail("index.cjs kernelIds differ from index.js");
  }

  for (const id of ledgerIds) {
    const entry = ledger[id];
    const node = parseNode(entry.tree!);
    const fastNode = entry.fastTree ?? entry.fast?.tree;
    const pkg = kernels[id];

    if (!pkg) { fail(`[${id}] absent from package`); continue; }
    if (!!fastNode !== !!pkg.fast) {
      fail(`[${id}] fast slot: ledger=${!!fastNode} package=${!!pkg.fast}`);
      continue;
    }

    const slots: [string, SerializedNode, typeof pkg.precise][] = [["precise", entry.tree!, pkg.precise]];
    if (fastNode && pkg.fast) slots.push(["fast", fastNode, pkg.fast]);

    for (const [slot, ast, variant] of slots) {
      variants++;
      if (variant.js !== variant.eval.toString()) {
        fail(`[${id}.${slot}] js is not the eval source`);
      }
      const cjsVariant = slot === "precise" ? cjs.kernels[id]?.precise : cjs.kernels[id]?.fast;
      if (!cjsVariant) {
        fail(`[${id}.${slot}] absent from index.cjs`);
      }
      const vars = collectWasmVars(parseNode(ast));
      const expected = Buffer.from(toWasmBytes(parseNode(ast))).toString("base64");
      if (variant.wasmBase64 !== expected) {
        fail(`[${id}.${slot}] wasmBase64 is stale (does not match the ledger AST)`);
        continue;
      }
      let fn: (...args: number[]) => number;
      try {
        fn = await instantiate(variant.wasmBase64);
      } catch (e) {
        fail(`[${id}.${slot}] instantiate: ${String(e).slice(0, 110)}`);
        continue;
      }
      for (const point of probesFor(id, entry, vars)) {
        const js = variant.eval(...point);
        const wasm = fn(...point);
        const rel = Math.abs(js - wasm) / (Math.abs(js) + 1e-12);
        checks++;
        if (!(rel <= 1e-9)) {
          badProbes++;
          fail(`[${id}.${slot}] args=[${point.map((v) => v.toFixed(3))}] rel=${rel.toExponential(2)} js=${js} wasm=${wasm}`);
        }
        if (cjsVariant && cjsVariant.eval(...point) !== js) {
          fail(`[${id}.${slot}] index.cjs eval differs from index.js at args=[${point.map((v) => v.toFixed(3))}]`);
        }
      }
    }
  }

  const near = (got: number, want: number, tol: number) => Math.abs(got - want) <= tol;
  const erfc1 = 0.15729920705028513; // erfc(1), so Q(sqrt(2)) = erfc(1)/2
  const statChecks: [string, boolean][] = [
    ["cdf(0) = 1/2", near(stats.cdf(0), 0.5, 1e-8)],
    ["probit(1/2) = 0", near(stats.probit(0.5), 0, 1e-8)],
    ["pValue(1.959963984540054) = 0.05", near(stats.pValue(1.959963984540054), 0.05, 1e-6)],
    ["berBpsk(0) = Q(sqrt(2))", near(stats.berBpsk(0), erfc1 / 2, 1e-7)],
    ["varNormal(0,1,0.95) = 1.6448536269514722", near(stats.varNormal(0, 1, 0.95), 1.6448536269514722, 1e-6)],
  ];
  for (const [label, ok] of statChecks) {
    checks++;
    if (!ok) { badProbes++; fail(`stats: ${label} failed`); }
  }

  console.log(`package smoke: ${checks - badProbes}/${checks} probe checks OK across ${variants} variants`);
  if (failures > 0) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
