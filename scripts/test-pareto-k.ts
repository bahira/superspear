// Gate for the cost-aware Pareto objective (#66): the third NSGA-II objective
// must be correct where present and a no-op where absent.
//
// Usage: npx tsx scripts/test-pareto-k.ts
import assert from "node:assert/strict";
import { nonDominatedSort, crowdingDistance, type ObjectiveVector } from "../src/lib/spear/engine";
import { parseNode, estimateCost, countOps } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

let state = 0x51ed;
const rnd = (): number => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 4294967296;
};

/** Brute-force fronts: repeatedly peel the non-dominated set. */
function bruteRanks(pop: ObjectiveVector[], withCost: boolean): number[] {
  const ranks = new Array(pop.length).fill(-1);
  const idx = pop.map((_, i) => i);
  let front = 0;
  while (idx.length > 0) {
    const keep: number[] = [];
    const peel: number[] = [];
    for (const i of idx) {
      const dominated = idx.some((j) => {
        if (i === j) return false;
        const a = pop[j];
        const b = pop[i];
        const dimsA = [a.fitness, -a.size, ...(withCost ? [-(a.cost as number)] : [])];
        const dimsB = [b.fitness, -b.size, ...(withCost ? [-(b.cost as number)] : [])];
        return dimsA.every((v, k) => v >= dimsB[k]) && dimsA.some((v, k) => v > dimsB[k]);
      });
      (dominated ? keep : peel).push(i);
    }
    for (const i of peel) ranks[i] = front;
    idx.length = 0;
    idx.push(...keep);
    front++;
  }
  return ranks;
}

// ---- 2-D: unchanged historical rule ---------------------------------------
for (let trial = 0; trial < 25; trial++) {
  const pop: ObjectiveVector[] = Array.from({ length: 40 }, () => ({ fitness: rnd(), size: Math.floor(rnd() * 20) }));
  assert.deepEqual(nonDominatedSort(pop), bruteRanks(pop, false), `2-D ranks mismatch in trial ${trial}`);
}

// ---- 3-D: cost participates only when present -----------------------------
for (let trial = 0; trial < 25; trial++) {
  const pop: ObjectiveVector[] = Array.from({ length: 40 }, () => ({ fitness: rnd(), size: Math.floor(rnd() * 20), cost: 1 + rnd() * 100 }));
  assert.deepEqual(nonDominatedSort(pop), bruteRanks(pop, true), `3-D ranks mismatch in trial ${trial}`);
}
// mixed presence: cost is ignored unless BOTH individuals carry it
const mixed: ObjectiveVector[] = [
  { fitness: 1, size: 1, cost: 100 },
  { fitness: 1, size: 1 },
  { fitness: 0.5, size: 1, cost: 1 },
];
const mr = nonDominatedSort(mixed);
assert.equal(mr[0], 0);
assert.equal(mr[1], 0, "a vector without cost is compared on the 2-D rule");
assert.equal(mr[2], 1);

// ---- crowding distance ----------------------------------------------------
const front: ObjectiveVector[] = [
  { fitness: 0, size: 0, cost: 10 },
  { fitness: 1, size: 5, cost: 5 },
  { fitness: 2, size: 9, cost: 1 },
];
const d3 = crowdingDistance(front);
assert.equal(d3[0], Infinity, "boundary points keep infinite crowding");
assert.equal(d3[2], Infinity);
const d2 = crowdingDistance(front.map(({ cost: _c, ...rest }) => rest));
assert(Number.isFinite(d2[1]) && Number.isFinite(d3[1]));
assert.notEqual(d3[1], d2[1], "the cost dimension must change the interior crowding");

// ---- ledger: what the cost objective does to the front --------------------
const ledger = loadLedger();
const pop: ObjectiveVector[] = [];
for (const e of Object.values(ledger)) {
  const t = (e as { tree?: unknown }).tree;
  if (!t) continue;
  try {
    const node = parseNode(t as never);
    const cost = estimateCost(node);
    pop.push({ fitness: 1 / (1 + cost), size: countOps(node).total, cost });
  } catch {
    /* unreadable AST */
  }
}
assert(pop.length >= 100, `expected the ledger champions, got ${pop.length}`);
const r3 = nonDominatedSort(pop);
const r2 = nonDominatedSort(pop.map(({ cost: _c, ...rest }) => rest));
const f3 = r3.filter((r) => r === 0).length;
const f2 = r2.filter((r) => r === 0).length;
console.log(`pareto-K gate: 25+25 random sets match brute force | mixed-cost rule ok | crowding 2-D ${d2[1].toFixed(3)} vs 3-D ${d3[1].toFixed(3)}`);
console.log(`  ledger ${pop.length} kernels: first front 2-D ${f2} -> 3-D with cost ${f3}`);
console.log("PASS: cost-aware Pareto verified (default path unchanged)");
