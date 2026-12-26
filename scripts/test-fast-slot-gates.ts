// Calibration for the fast-slot downstream gates (issue #17).
//
// Measured finding: the XENO gate (top-1 agreement + logit error) does not
// transplant as a hard promotion gate on this ledger. Pairwise agreement is
// exactly top-1 for a two-way softmax, and on the shipped slots it spans
// 0.0..1.0 (silu: the fast slot is constant on the negative half, so half the
// pairs disagree) - enforcing 0.9 would reject ~40% of already-validated
// slots. That is a product decision, so this test documents the distribution
// and asserts the gate's mechanics on synthetic cases instead of changing the
// promotion policy.
//
// Usage: npx tsx scripts/test-fast-slot-gates.ts
import assert from "node:assert/strict";
import { fastSlotGate } from "../src/lib/spear/fast-gates";
import { parseNode, type SpearNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";

const N = 128;
const defs = new Map(buildTasks().map((t) => [t.id, t]));

function grid(vars: string[], lo: number, hi: number): Record<string, Float64Array> {
  const out: Record<string, Float64Array> = {};
  vars.forEach((v, vi) => {
    const g = new Float64Array(N);
    for (let i = 0; i < N; i++) g[i] = lo + ((hi - lo) * ((i * (vi + 1) * 37) % N)) / (N - 1);
    out[v] = g;
  });
  return out;
}

// ---- mechanics on synthetic cases -----------------------------------------
const vars = grid(["x"], -2, 2);
const champ = parseNode({ o: "var", n: "x" });
const perfect = fastSlotGate(champ, champ, vars, N);
assert(perfect.pass && perfect.maxRelError === 0 && perfect.pairwiseAgreement === 1, "identical slot must pass perfectly");
const constant = fastSlotGate(parseNode({ o: "const", v: 1 }), champ, vars, N);
assert(!constant.pass, "a constant slot cannot preserve the champion ranking");

// ---- real ledger: documented distribution --------------------------------
const ledger = loadLedger();
let checked = 0;
let pass = 0;
let worstRel = 0;
let worstAgree = 1;
for (const [id, e] of Object.entries(ledger)) {
  const entry = e as { fastTree?: unknown; tree?: unknown };
  if (!entry.fastTree || !entry.tree) continue;
  const t = defs.get(id);
  if (!t) continue;
  const g = fastSlotGate(parseNode(entry.fastTree as never) as SpearNode, parseNode(entry.tree as never) as SpearNode, grid(t.variables, t.domain?.lo ?? -1, t.domain?.hi ?? 1), N);
  checked++;
  if (g.pass) pass++;
  worstRel = Math.max(worstRel, g.maxRelError);
  worstAgree = Math.min(worstAgree, g.pairwiseAgreement);
}
assert(checked >= 50, `expected >=50 fast slots with a champion, got ${checked}`);
console.log(`fast-slot gates: ${checked} slots | pass ${pass} / reject ${checked - pass} | worst maxRelError ${worstRel.toFixed(1)} | worst pairwise agreement ${worstAgree.toFixed(3)}`);
console.log("PASS: gate mechanics verified; distribution documented (hard promotion gate deferred - see file header)");
