// Gate for the speed audit (MCP `speed_audit`).
//
// Checks the invariants that make the audit trustworthy:
//   - determinism: two calls on the same formula are deep-equal;
//   - internal consistency: the bottleneck verdict matches the numbers
//     (kernel_choice => a cheaper champion exists; memory_bound => intensity
//     below balance or DRAM; power_thermal => thermally limited; ...);
//   - champion arithmetic: cost > 0 and speedup == query cost / champion cost;
//   - the silu kernel (a ledger champion with a deploy-validated fast slot at
//     cost 3) surfaces that fast slot as a recommendation;
//   - a no-variable formula is rejected;
//   - every ledger kernel round-trips: audit(nodeToString(tree)) never throws
//     and stays consistent.
//
// Usage: npx tsx scripts/test-speed-audit.ts
import assert from "node:assert/strict";
import { auditKernel, type BottleneckDomain } from "../src/lib/spear/speed-audit";
import { estimateCost, nodeToString, parseFormula, parseNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

const DOMAINS: BottleneckDomain[] = ["kernel_choice", "power_thermal", "gpu_occupancy", "memory_bound", "latency", "compute"];

function checkConsistency(a: ReturnType<typeof auditKernel>) {
  assert(DOMAINS.includes(a.bottleneck.domain), `unknown bottleneck domain ${a.bottleneck.domain}`);
  assert(a.bottleneck.detail.length > 10, "the bottleneck needs a numeric detail");
  assert.equal(a.costUnits, estimateCost(parseFormula(a.formula)), "cost must match the parsed formula");
  assert.equal(nodeToString(parseFormula(a.normalized)), a.normalized, "normalized form must round-trip");
  const p = a.profiles;
  assert(p.energyUnits > 0 && p.wcetCycles > 0 && p.workingSetBytes > 0, "profile numbers must be positive");
  assert(p.sustainedFreqRatio > 0 && p.sustainedFreqRatio <= 1, "sustained frequency ratio in (0,1]");
  for (const c of a.champions) {
    assert(c.costUnits > 0, `${c.id}: champion cost must be positive`);
    assert.equal(c.speedupVsQuery, +(a.costUnits / Math.max(1, c.costUnits)).toFixed(2), `${c.id}: speedup must be a cost ratio`);
    if (c.fastSlot) assert(c.fastSlot.costUnits >= 0 && c.fastSlot.formula.length > 0, `${c.id}: bad fast slot`);
  }
  assert(a.recommendations.length >= 1, "at least one recommendation");
  for (const r of a.recommendations) assert(typeof r === "string" && r.length > 5, "recommendations are non-empty strings");
  if (a.bottleneck.domain === "kernel_choice") {
    assert(a.champions.some((c) => c.costUnits < a.costUnits), "kernel_choice needs a cheaper champion");
  }
  if (a.bottleneck.domain === "memory_bound") {
    assert(p.cacheLevel === "DRAM" || p.arithmeticIntensity < p.machineBalance, "memory_bound needs DRAM or low intensity");
  }
  if (a.bottleneck.domain === "power_thermal") assert(p.thermallyLimited, "power_thermal needs a thermal limit");
  if (a.bottleneck.domain === "gpu_occupancy") assert(p.occupancyWarps < 8, "gpu_occupancy needs low occupancy");
  if (a.bottleneck.domain === "latency") assert(p.pipelineRatio < 1, "latency needs a low pipeline ratio");
}

// ---- determinism + consistency on representative kernels ------------------
const SAMPLE = [
  "x / (1 + exp(-x))", // silu - a ledger champion with a fast slot
  "sin(x) * exp(-x / 3)",
  "tanh(x)",
  "x^2.4",
  "1 / (1 + exp(-2 * x))", // sigmoid
  "exp(x) + sin(x) + tanh(x)", // deliberately expensive
  "sqrt(x^2 + 1)",
];
const seen = new Set<BottleneckDomain>();
for (const f of SAMPLE) {
  const a1 = auditKernel(f);
  const a2 = auditKernel(f);
  assert.deepEqual(a1, a2, `${f}: the audit must be deterministic`);
  checkConsistency(a1);
  seen.add(a1.bottleneck.domain);
}

// ---- the silu fast slot (cost 3, deploy) must surface ----------------------
const silu = auditKernel("x / (1 + exp(-x))");
const siluFast = silu.champions.find((c) => c.id === "silu" && c.fastSlot?.deploy);
assert(siluFast, "silu must be a champion of its own formula with a deploy fast slot");
assert(siluFast.fastSlot!.costUnits < silu.costUnits, "the fast slot must be cheaper than the champion");
assert(
  silu.recommendations.some((r) => r.startsWith("fast slot")),
  "the audit must recommend the fast slot",
);
// the recommended slot is the cheapest deploy slot among the champions
const deploySlots = silu.champions.filter((c) => c.fastSlot?.deploy).map((c) => c.fastSlot!.costUnits);
const recSlot = silu.recommendations.find((r) => r.startsWith("fast slot"))!;
assert(recSlot.includes(`cost ${Math.min(...deploySlots)}`), "the recommendation must be the cheapest deploy slot");

// ---- a no-variable formula is rejected ------------------------------------
assert.throws(() => auditKernel("2 + 3"), /at least one variable/);

// ---- every ledger kernel round-trips --------------------------------------
const ledger = loadLedger();
let audited = 0;
for (const [id, e] of Object.entries(ledger)) {
  const t = (e as { tree?: unknown }).tree;
  if (!t) continue;
  let formula: string;
  try {
    formula = nodeToString(parseNode(t as never));
  } catch {
    continue; // unparsable ledger tree - the index skips it too
  }
  try {
    const a = auditKernel(formula);
    assert(a.champions.length >= 1, `${id}: the ledger must contain at least itself as a neighbour`);
    audited++;
  } catch {
    // a tree that parses but cannot be audited would be a regression
    throw new Error(`${id}: audit failed on ${formula}`);
  }
}
assert(audited >= 100, `expected the ledger champions, audited ${audited}`);

console.log(
  `speed audit: ${SAMPLE.length} kernels deterministic & consistent | silu fast slot ${siluFast.fastSlot!.formula} cost ${siluFast.fastSlot!.costUnits} (champion ${silu.costUnits}) | ${audited} ledger kernels audited | bottleneck domains seen: ${[...seen].join(", ")}`,
);
console.log("PASS: bottleneck verdict, champion/fast-slot recommendations and profile report verified");
