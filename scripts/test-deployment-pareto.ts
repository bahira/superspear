// Gate for the 6-D deployment Pareto (#18).
//
// The frontier is checked against the brute-force definition of dominance,
// constraints are verified to filter BEFORE objectives (never traded against
// accuracy), and promotion is verified to require latency beyond the noise.
//
// Usage: npx tsx scripts/test-deployment-pareto.ts
import assert from "node:assert/strict";
import {
  deploymentPareto,
  deploymentVector,
  dominates,
  feasible,
  promotes,
  sethiUllman,
  DEPLOYMENT_DIMS,
  type DeploymentVector,
} from "../src/lib/spear/deployment-pareto";
import { makeNode, parseNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

// ---- Sethi-Ullman on hand-computed trees ----------------------------------
const x = makeNode("var", { name: "x" });
const one = makeNode("const", { value: 1 });
assert.equal(sethiUllman(x), 1);
assert.equal(sethiUllman(makeNode("relu", { children: [x] })), 1);
// x + 1: both children need 1 register -> 2
assert.equal(sethiUllman(makeNode("add", { children: [x, one] })), 2);
// (x + 1) * (x + 2): both sides need 2 -> 3
const left = makeNode("add", { children: [x, one] });
const right = makeNode("add", { children: [x, makeNode("const", { value: 2 })] });
assert.equal(sethiUllman(makeNode("mul", { children: [left, right] })), 3);
// (x + 1) + relu(x): children need 2 and 1 -> stays 2
assert.equal(sethiUllman(makeNode("add", { children: [left, makeNode("relu", { children: [x] })] })), 2);

// ---- dominance and the frontier vs brute force ---------------------------
let state = 0xabcdef;
const rnd = (): number => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 4294967296;
};
const randomVector = (): DeploymentVector => ({
  error: rnd(),
  cost: 1 + rnd() * 100,
  latency: 1 + rnd() * 50,
  size: 1 + rnd() * 30,
  registers: 1 + Math.floor(rnd() * 8),
  memory: 4 + rnd() * 200,
});

for (let trial = 0; trial < 30; trial++) {
  const candidates = Array.from({ length: 40 }, (_, i) => ({ item: i, vector: randomVector() }));
  const { frontier } = deploymentPareto(candidates);
  // brute force: keep c iff no other candidate dominates it
  const truth = candidates.filter((c) => !candidates.some((o) => o !== c && dominates(o.vector, c.vector)));
  assert.deepEqual(
    frontier.map((c) => c.item).sort((a, b) => a - b),
    truth.map((c) => c.item).sort((a, b) => a - b),
    `frontier mismatch in trial ${trial}`,
  );
}

// ---- constraints filter before objectives --------------------------------
const constrained = [
  { item: "small", vector: { error: 10, cost: 1, latency: 1, size: 1, registers: 2, memory: 8 } },
  { item: "huge-regs", vector: { error: 0.1, cost: 1, latency: 1, size: 1, registers: 40, memory: 8 } },
  { item: "huge-mem", vector: { error: 0.1, cost: 1, latency: 1, size: 1, registers: 2, memory: 10_000 } },
];
const res = deploymentPareto(constrained, { constraints: { maxRegisters: 8, maxMemory: 64 } });
assert.deepEqual(res.rejectedInfeasible.map((c) => c.item).sort(), ["huge-mem", "huge-regs"]);
assert.deepEqual(res.frontier.map((c) => c.item), ["small"], "an infeasible candidate must never win on accuracy");
assert(feasible(res.frontier[0].vector, { maxRegisters: 8, maxMemory: 64 }));

// ---- promotion requires latency beyond the noise ------------------------
const incumbent: DeploymentVector = { error: 0.1, cost: 10, latency: 100, size: 5, registers: 2, memory: 16 };
assert(!promotes({ ...incumbent, error: 0.09, latency: 99 }, incumbent), "1% latency gain is inside the 5% noise band");
assert(promotes({ ...incumbent, error: 0.09, latency: 80 }, incumbent), "20% latency gain must promote");
assert(promotes({ ...incumbent, error: 0.2, latency: 80 }, incumbent), "the promotion rule is latency-only: accuracy stays a Pareto dim, not a gate");
const dominatedCand = { ...incumbent, latency: 120, cost: 20 };
assert(!promotes(dominatedCand, incumbent), "a dominated candidate never promotes");

// ---- real ledger: 6-D vectors of fast slot vs champion -------------------
const ledger = loadLedger();
let pairs = 0;
let fastCheaper = 0;
let frontierKeepsFast = 0;
for (const [id, e] of Object.entries(ledger)) {
  const entry = e as { tree?: unknown; fastTree?: unknown };
  if (!entry.tree || !entry.fastTree) continue;
  let champ, fast;
  try {
    champ = parseNode(entry.tree as never);
    fast = parseNode(entry.fastTree as never);
  } catch {
    continue;
  }
  const vc = deploymentVector(champ, 0.0);
  const vf = deploymentVector(fast, 0.05);
  for (const d of DEPLOYMENT_DIMS) assert(Number.isFinite(vf[d]) && Number.isFinite(vc[d]), `${id}: non-finite ${d}`);
  pairs++;
  if (vf.cost <= vc.cost) fastCheaper++;
  const { frontier } = deploymentPareto([
    { item: "champion", vector: vc },
    { item: "fast", vector: vf },
  ]);
  if (frontier.some((c) => c.item === "fast")) frontierKeepsFast++;
}
assert(pairs >= 50, `expected >=50 fast/champion pairs, got ${pairs}`);
assert(fastCheaper >= pairs * 0.9, `fast slots must be cheaper: ${fastCheaper}/${pairs}`);

const dims = DEPLOYMENT_DIMS.length;
console.log(`deployment pareto: ${dims}-D | 30 random trials match brute force | constraints filter first | noise gate verified`);
console.log(`  ledger: ${pairs} fast/champion pairs | fast cheaper ${fastCheaper}/${pairs} | fast survives the 2-way frontier ${frontierKeepsFast}/${pairs}`);
console.log("PASS: 6-D deployment Pareto verified (frontier, constraints, latency noise)");
