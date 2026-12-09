// WASM↔JS parity smoke test across every ledger champion with an AST.
// Catches codegen drift: import type signatures, protected-division rails,
// opcode swaps. Run: npx tsx scripts/test-wasm-parity.ts
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parseNode, evaluateScalar } from "../src/lib/spear/engine";
import { toWasmBytes, instantiateSpearWasm, collectWasmVars } from "../src/lib/spear/wasm";
import { mulberry32 } from "./parity-shared";

interface LedgerEntry { tree?: unknown }
type Ledger = Record<string, LedgerEntry>;

// deterministic base probe point per task id (var -> value); any finite points work
const PROBES: Record<string, Record<string, number>> = {
  rope_rot: { x: 1.3, y: -0.7, th: 2.1 },
  pendulum_hybrid: { th: 0.5, d: 1 },
  kerr_spin: { b: 12, s: 0.4 },
  kerr: { b: 12, s: 0.4 },
  gaussian_cdf: { x: 0.8 },
  eigen3_sym: { t: 1.5, u: 0.5, w: -0.2 },
  ik_reach: { d: 3, l2: 2, l3: 2 },
  gemv4: { x0: 1, x1: -1, x2: 0.5, x3: 2 },
  kdv_soliton: { x: 2.5, t: 1.5 },
  gaussian_kernel: { x: 0.9 },
  silu: { x: 1.7 },
  softplus: { x: 0.6 },
};

// Several points per task instead of one: each variable is scaled independently
// by a deterministic factor in [0.25, 1.75], so cross terms and branches the
// single curated point never reached are exercised too.
const POINTS_PER_TASK = 7;

function idSeed(id: string): number {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  return h >>> 0;
}

function probePoints(id: string, names: string[]): Record<string, number>[] {
  const base: Record<string, number> = {};
  for (const v of names) base[v] = PROBES[id]?.[v] ?? 0.7;
  const rand = mulberry32(idSeed(id));
  return [
    base,
    ...Array.from({ length: POINTS_PER_TASK - 1 }, () =>
      Object.fromEntries(names.map((v) => [v, base[v] * (0.25 + 1.5 * rand())])),
    ),
  ];
}

async function main() {
  const ledger = JSON.parse(readFileSync(join(import.meta.dirname ?? ".", "..", "spear-hall-of-fame.json"), "utf8")) as Ledger;
  let checked = 0;
  let failed = 0;
  for (const [id, entry] of Object.entries(ledger)) {
    if (!entry.tree) continue;
    const node = parseNode(entry.tree as never);
    const names = collectWasmVars(node);
    try {
      const fn = await instantiateSpearWasm(Buffer.from(toWasmBytes(node)).toString("base64"));
      let worst = 0;
      let worstAt = -1;
      const points = probePoints(id, names);
      for (let p = 0; p < points.length; p++) {
        const scope = points[p];
        const js = evaluateScalar(node, scope);
        const wv = fn(names.map((k) => scope[k]));
        const rel = Math.abs(js - wv) / (Math.abs(js) + 1e-12);
        if (!(rel <= 1e-9) && worstAt < 0) worstAt = p;
        worst = Math.max(worst, Number.isFinite(rel) ? rel : Infinity);
      }
      checked++;
      if (worstAt >= 0) {
        failed++;
        console.log(`✗ [${id}] worst rel=${worst.toExponential(2)} at point ${worstAt}/${points.length}`);
      } else {
        console.log(`✓ [${id}] ${points.length} points, max rel=${worst.toExponential(1)}`);
      }
    } catch (e) {
      failed++;
      console.log(`✗ [${id}] compile/instantiate: ${String(e).slice(30, 110)}`);
    }
  }
  console.log(`\nparity: ${checked - failed}/${checked} OK`);
  if (failed > 0) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
