// Gate for the alternative cost profiles (energy, WCET latency, cache-aware).
//
// Checks: OP_COST is restored exactly after every profile; the weight tables
// keep their documented order; the static reports are finite and bounded on
// the real ledger; and a profile actually changes the ranking (otherwise it is
// a no-op with extra steps).
//
// Usage: npx tsx scripts/test-cost-profiles.ts
import assert from "node:assert/strict";
import {
  applyCostProfile,
  profileReport,
  opCostTable,
  ENERGY_WEIGHTS,
  WCET_LATENCY,
  CACHE_LEVELS,
  type CostProfileName,
} from "../src/lib/spear/cost-profiles";
import { OP_COST, estimateCost, parseNode, type NodeOp } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

const PROFILES: CostProfileName[] = ["compute", "memory_bound", "energy", "latency_wcet", "cache_aware", "throughput", "numerical_stability", "gpu_hierarchy", "io_storage", "power_thermal"];
const OPS = Object.keys(OP_COST) as NodeOp[];

// ---- restore is exact -----------------------------------------------------
for (const p of PROFILES) {
  const before = OPS.map((op) => OP_COST[op]);
  const restore = applyCostProfile(p);
  restore();
  assert.deepEqual(OPS.map((op) => OP_COST[op]), before, `profile ${p} must restore OP_COST exactly`);
}

// ---- documented ordering --------------------------------------------------
const trans = ["exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf"] as const;
for (const t of trans) {
  assert(ENERGY_WEIGHTS[t] > ENERGY_WEIGHTS.mul, `energy: ${t} must cost more than a mul`);
  assert(WCET_LATENCY[t] > WCET_LATENCY.mul, `wcet: ${t} must be slower than a mul`);
}
assert(ENERGY_WEIGHTS.pdiv > ENERGY_WEIGHTS.mul, "energy: division must cost more than a mul");
assert(WCET_LATENCY.pdiv > WCET_LATENCY.add, "wcet: division must be slower than an add");
assert(WCET_LATENCY.sqrt > WCET_LATENCY.mul, "wcet: sqrt must be slower than a mul");
assert(ENERGY_WEIGHTS.add > 0 && ENERGY_WEIGHTS.var > ENERGY_WEIGHTS.add, "energy: a memory read must dominate an ALU op");

// ---- the profile changes the ranking --------------------------------------
const ledger = loadLedger();
const siluTree = (ledger as Record<string, { tree?: unknown }>).silu?.tree;
assert(siluTree, "the silu champion must exist");
const silu = parseNode(siluTree as never);
const baseCost = estimateCost(silu);
const restoreEnergy = applyCostProfile("energy");
const energyCost = estimateCost(silu);
restoreEnergy();
assert(energyCost > baseCost * 10, `energy profile must reprice a transcendental kernel (${baseCost} -> ${energyCost})`);
assert.equal(estimateCost(silu), baseCost, "default cost must be back after restore");

// ---- static reports on the whole ledger -----------------------------------
let checked = 0;
const levels = new Set<string>();
for (const [id, e] of Object.entries(ledger)) {
  const t = (e as { tree?: unknown }).tree;
  if (!t) continue;
  let node;
  try {
    node = parseNode(t as never);
  } catch {
    continue;
  }
  const r = profileReport(node);
  assert(Number.isFinite(r.energyUnits) && r.energyUnits > 0, `${id}: energy must be positive`);
  assert(Number.isFinite(r.wcetCycles) && r.wcetCycles > 0, `${id}: wcet must be positive`);
  assert(r.workingSetBytes > 0, `${id}: working set must be positive`);
  // throughput vs latency: the pipeline can never expose more ILP than ops
  assert(r.opsPerElement >= 0 && r.pipelineRatio >= 0 && (r.opsPerElement === 0 || r.pipelineRatio <= r.opsPerElement), `${id}: bad pipeline ratio`);
  // stability: the f32 error bound is ~2^29 times the f64 one
  assert(r.opsPerElement === 0 || r.ulpBoundF32 > r.ulpBoundF64 * 1e8, `${id}: f32 bound must dwarf f64`);
  assert(r.overflowRiskF32 >= 0, `${id}: overflow risk must be non-negative`);
  // GPU hierarchy: at least one warp, never above the slot count
  assert(r.registers >= 1 && r.occupancyWarps >= 1 && r.occupancyWarps <= 64, `${id}: bad occupancy`);
  // I/O: compression can only help, intensity is positive
  assert(r.arithmeticIntensity >= 0, `${id}: intensity must be non-negative`);
  assert(r.compressedBytesPerElement < r.trafficBytesPerElement, `${id}: the codec must not inflate`);
  // power/thermal: the sustained frequency is capped at 1
  assert(r.sustainedFreqRatio > 0 && r.sustainedFreqRatio <= 1, `${id}: bad sustained frequency`);
  assert(r.thermallyLimited === (r.sustainedFreqRatio < 1), `${id}: thermal flag must follow the ratio`);
  assert(CACHE_LEVELS.some((l) => l.name === r.cacheLevel) || r.cacheLevel === "DRAM", `${id}: unknown cache level`);
  // floor: the critical path is at least the slowest op THIS kernel uses
  let maxOpHere = 0;
  const walk = (nd: typeof node) => {
    maxOpHere = Math.max(maxOpHere, WCET_LATENCY[nd.op]);
    nd.children.forEach(walk);
  };
  walk(node);
  assert(r.wcetCycles >= maxOpHere, `${id}: the critical path must include the slowest op (${maxOpHere})`);
  levels.add(r.cacheLevel);
  checked++;
  assert.deepEqual(profileReport(node), r, `${id}: the report must be deterministic`);
}
assert(checked >= 100, `expected the ledger champions, got ${checked}`);

// ---- profile tables are copies, not aliases -------------------------------
const t1 = opCostTable("energy");
t1.add = 999;
assert.equal(ENERGY_WEIGHTS.add, 9, "opCostTable must return a copy");

console.log(`cost profiles: ${PROFILES.length} profiles restore OP_COST exactly | silu ${baseCost} -> ${energyCost} energy units | ${checked} ledger kernels reported across 8 domains | cache levels seen: ${[...levels].join(", ")}`);
console.log("PASS: energy / WCET / cache-aware profiles verified (relative weights, no clock claim)");
