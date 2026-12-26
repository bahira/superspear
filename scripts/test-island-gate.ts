// Gate for the island model and parsimony selection (#65).
//
// Usage: npx tsx scripts/test-island-gate.ts
import assert from "node:assert/strict";
import { partition, migrate, parsimonySelect, diversity } from "../src/lib/spear/island";
import { parseNode, estimateCost, type SpearNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

interface Ind {
  id: number;
  metric: number;
  size: number;
}
const better = (a: Ind, b: Ind) => a.metric < b.metric || (a.metric === b.metric && a.size < b.size);

// ---- partition -----------------------------------------------------------
const pop: Ind[] = Array.from({ length: 23 }, (_, i) => ({ id: i, metric: 23 - i, size: i + 1 }));
const isl = partition(pop, 4);
assert.equal(isl.length, 4);
assert.equal(isl.flat().length, pop.length, "partition must not lose individuals");
assert.deepEqual(isl.flat().map((x) => x.id).sort((a, b) => a - b), pop.map((x) => x.id), "round-robin keeps every individual once");
const sizes = isl.map((x) => x.length);
assert(Math.max(...sizes) - Math.min(...sizes) <= 1, `island sizes differ by at most 1, got ${sizes}`);
assert.deepEqual(partition(pop, 4).map((x) => x.map((y) => y.id)), isl.map((x) => x.map((y) => y.id)), "partition must be deterministic");

// ---- migration -----------------------------------------------------------
const before = isl.map((x) => Math.min(...x.map((i) => i.metric)));
const migrated = migrate(isl, 2, better);
assert.equal(migrated.length, 4);
migrated.forEach((x, i) => assert.equal(x.length, isl[i].length, "migration must preserve island sizes"));
migrated.forEach((x, i) => {
  const after = Math.min(...x.map((i2) => i2.metric));
  assert(after <= before[i], `island ${i} must keep or improve its best (${before[i]} -> ${after})`);
});
// ring direction: island i receives the best of i-1
const senderBest = isl[0].map((x) => x.id).sort((a, b) => {
  const A = isl[0].find((y) => y.id === a)!;
  const B = isl[0].find((y) => y.id === b)!;
  return better(A, B) ? -1 : better(B, A) ? 1 : 0;
});
assert(migrated[1].some((x) => x.id === senderBest[0]), "island 1 must receive island 0's best");
assert.deepEqual(migrate(isl, 2, better), migrated, "migration must be deterministic");
// count = 0 / single island: identity
assert.deepEqual(migrate(isl, 0, better).map((x) => x.map((y) => y.id)), isl.map((x) => x.map((y) => y.id)));
assert.deepEqual(migrate([isl[0]], 2, better).map((x) => x.map((y) => y.id)), [isl[0].map((y) => y.id)]);

// ---- parsimony selection -------------------------------------------------
const cands: Ind[] = [
  { id: 0, metric: 1, size: 50 },
  { id: 1, metric: 1, size: 10 },
  { id: 2, metric: 0.5, size: 200 },
  { id: 3, metric: 2, size: 5 },
];
const sel = parsimonySelect(cands, 3, (c) => c.metric, (c) => c.size, 100);
assert.deepEqual(sel.selected.map((c) => c.id), [1, 0, 3], "equal metric must prefer the smaller tree; oversize excluded");
assert.equal(sel.rejectedOversize, 1, "the oversize candidate is counted, not silently dropped");
const capped = parsimonySelect(cands, 10, (c) => c.metric, (c) => c.size, 10);
assert.deepEqual(capped.selected.map((c) => c.id), [1, 3], "hard size cap replaces the depth cap");
assert.equal(capped.rejectedOversize, 2);

// ---- diversity -----------------------------------------------------------
assert.equal(diversity([{ k: "a" }, { k: "a" }, { k: "b" }], (x) => x.k), 2);

// ---- real ledger trees ---------------------------------------------------
const ledger = loadLedger();
const trees: SpearNode[] = [];
for (const e of Object.values(ledger)) {
  const t = (e as { tree?: unknown }).tree;
  if (!t) continue;
  try {
    trees.push(parseNode(t as never));
  } catch {
    /* unreadable AST: skip */
  }
}
assert(trees.length >= 100, `expected the ledger champions, got ${trees.length}`);
const realIslands = partition(trees, 4);
const bestCost = Math.min(...trees.map(estimateCost));
const after = migrate(realIslands, 3, (a, b) => estimateCost(a) < estimateCost(b));
assert(Math.min(...after.flat().map(estimateCost)) <= bestCost, "migration must not lose the global best");
assert.equal(after.flat().length, trees.length);
const div = diversity(trees, (t) => JSON.stringify(t));
console.log(`island gate: 23 individuals / 4 islands | sizes ${sizes.join(",")} | migration keeps best+size | parsimony cap 10 -> 2 kept, 2 counted | ${trees.length} ledger trees, ${div} distinct`);
console.log("PASS: island partition/migration and lexicographic parsimony verified");
