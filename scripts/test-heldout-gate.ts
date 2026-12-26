// Gate for the held-out split (#80).
//
// Checks: determinism, disjointness, coverage, family purity, the leakage
// guard, and that no champion formula sits on both sides of the split (a
// formula shared across the boundary would leak the held-out answer).
//
// Usage: npx tsx scripts/test-heldout-gate.ts
import assert from "node:assert/strict";
import { splitTasks, assertNoLeakage, familyOf, HeldoutLeakError, HOLDOUT_SALT } from "../src/lib/spear/heldout";
import { loadLedger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";

const ids = buildTasks().map((t) => t.id);
assert(ids.length > 100, `expected the full task registry, got ${ids.length}`);

// ---- determinism ---------------------------------------------------------
const a = splitTasks(ids);
const b = splitTasks(ids);
assert.deepEqual([...a.train].sort(), [...b.train].sort(), "split must be deterministic");
assert.deepEqual([...a.heldout].sort(), [...b.heldout].sort(), "split must be deterministic");
// a different salt gives a different split (the split is pinned by the salt)
const c = splitTasks(ids, { salt: HOLDOUT_SALT + "-alt" });
assert.notDeepEqual([...a.heldout].sort(), [...c.heldout].sort(), "salt must select the split");

// ---- disjoint, covering --------------------------------------------------
assert([...a.heldout].every((id) => !a.train.has(id)), "train and heldout must be disjoint");
assert.equal(a.train.size + a.heldout.size, new Set(ids).size, "the split must cover every task");
assert(a.heldout.size > 0 && a.train.size > 0, "both sides must be non-empty");

// ---- family purity -------------------------------------------------------
const heldFamilies = new Set([...a.heldout].map(familyOf));
for (const id of a.train) {
  assert(!heldFamilies.has(familyOf(id)), `family ${familyOf(id)} appears on both sides (${id})`);
}

// ---- leakage guard -------------------------------------------------------
const someHeldout = [...a.heldout][0];
assert.throws(() => assertNoLeakage([...a.train].slice(0, 3).concat(someHeldout), a.heldout), HeldoutLeakError);
assertNoLeakage([...a.train].slice(0, 5), a.heldout);

// ---- no shared champion formula across the split -------------------------
const ledger = loadLedger();
const formulaOf = new Map<string, string>();
for (const [id, e] of Object.entries(ledger)) {
  const f = (e as { formula?: string }).formula;
  if (f) formulaOf.set(id, f);
}
const trainFormulas = new Set([...a.train].map((id) => formulaOf.get(id)).filter(Boolean));
const shared = [...a.heldout].filter((id) => {
  const f = formulaOf.get(id);
  return f !== undefined && trainFormulas.has(f);
});
assert.deepEqual(shared, [], `held-out formulas also produced on the train side: ${shared.join(", ")}`);

console.log(`heldout gate: ${ids.length} tasks | train ${a.train.size} / heldout ${a.heldout.size} | ${heldFamilies.size} held-out families | no shared formula | leakage guard throws`);
console.log("PASS: deterministic family-aware held-out split verified");
