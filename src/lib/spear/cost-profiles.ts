// Alternative cost profiles: energy, WCET latency, cache-aware.
//
// The engine's default OP_COST is an ALU/SFU throughput model (plus the
// memory-bound Roofline in memory.ts). These three profiles answer different
// questions over the same AST:
//
//   energy      - relative energy per op. Ratios follow Horowitz, "Computing's
//                 Energy Problem" (ISSCC 2014): a 32-bit float add ~0.9 pJ,
//                 f32 mul ~3.7 pJ, 32-bit SRAM read ~5 pJ, DRAM word ~640 pJ,
//                 given here in units of 0.1 pJ (rounded). A transcendental is
//                 taken as 20x a mul (documented assumption: polynomial +
//                 SFU issue).
//   latency_wcet - worst-case latency of the CRITICAL PATH in cycles (4-cycle
//                 FMA pipeline, multi-cycle div/sqrt/SFU). This is a static
//                 bound, not a measurement.
//   cache_aware  - working set vs L1d/L2/L3 geometry: a kernel whose working
//                 set fits the nearest level streams from there; each distinct
//                 variable read costs a memory access in the search.
//
// Weights are RELATIVE and documented as such: no mJ, ns or hit-rate claim is
// made without a measurement. Applying a profile reweights OP_COST for the
// duration of a run (same mechanism as setTranscendentalCost); the previous
// table is restored exactly afterwards.

import { OP_COST, collectVarNames, countOps, type NodeOp, type SpearNode } from "./engine";

export type CostProfileName = "compute" | "energy" | "latency_wcet" | "cache_aware";

/** Energy in units of 0.1 pJ (Horowitz 2014 ratios, transcendental assumed). */
export const ENERGY_WEIGHTS: Record<NodeOp, number> = {
  var: 50, // one SRAM read per variable per element (~5 pJ)
  const: 0,
  add: 9, sub: 9, mul: 37, pdiv: 370, relu: 9, abs: 9, neg: 9, sq: 37, sqrt: 120,
  max: 9, min: 9, cube: 74,
  exp: 740, sin: 740, cos: 740, log: 740, atan: 740, asin: 740, tanh: 740, acos: 740, erf: 740,
};

/** Critical-path latency in cycles (relative pipeline model). */
export const WCET_LATENCY: Record<NodeOp, number> = {
  var: 4, const: 0, // a variable is one load
  add: 4, sub: 4, mul: 4, pdiv: 20, relu: 4, abs: 4, neg: 4, sq: 4, sqrt: 15,
  max: 4, min: 4, cube: 8,
  exp: 25, sin: 25, cos: 25, log: 25, atan: 25, asin: 25, tanh: 25, acos: 25, erf: 25,
};

/** Typical edge x86 cache geometry, bytes. */
export const CACHE_LEVELS = [
  { name: "L1d", bytes: 32 * 1024 },
  { name: "L2", bytes: 256 * 1024 },
  { name: "L3", bytes: 8 * 1024 * 1024 },
] as const;

export function opCostTable(profile: CostProfileName): Record<NodeOp, number> {
  if (profile === "energy") return { ...ENERGY_WEIGHTS };
  if (profile === "latency_wcet") return { ...WCET_LATENCY };
  if (profile === "cache_aware") {
    // ALU stays the default model; every distinct variable read pays one
    // memory access (a miss is what the working-set report then classifies).
    const table = { ...OP_COST };
    table.var = 5;
    return table;
  }
  return { ...OP_COST };
}

/** Apply a profile to the global cost table; returns the restore function. */
export function applyCostProfile(profile: CostProfileName): () => void {
  const backup = { ...OP_COST };
  const table = opCostTable(profile);
  for (const op of Object.keys(table) as NodeOp[]) OP_COST[op] = table[op];
  return () => {
    for (const op of Object.keys(backup) as NodeOp[]) OP_COST[op] = backup[op];
  };
}

export interface ProfileReport {
  energyPj: number;
  wcetCycles: number;
  workingSetBytes: number;
  cacheLevel: string;
  trafficBytesPerElement: number;
}

function criticalPath(node: SpearNode): number {
  if (node.children.length === 0) return WCET_LATENCY[node.op];
  let worst = 0;
  for (const c of node.children) worst = Math.max(worst, criticalPath(c));
  return worst + WCET_LATENCY[node.op];
}

/** Static report of a kernel under every profile (no run, no clock). */
export function profileReport(node: SpearNode): ProfileReport {
  const vars = [...new Set(collectVarNames(node))];
  const ops = countOps(node).total;
  let energy = 0;
  const walk = (nd: SpearNode) => {
    energy += nd.op === "var" ? 0 : ENERGY_WEIGHTS[nd.op];
    nd.children.forEach(walk);
  };
  walk(node);
  energy += vars.length * ENERGY_WEIGHTS.var;
  const workingSetBytes = 4 * (vars.length + 1) + 4 * ops; // inputs + output + code
  const level = CACHE_LEVELS.find((l) => workingSetBytes <= l.bytes);
  return {
    energyPj: energy,
    wcetCycles: criticalPath(node),
    workingSetBytes,
    cacheLevel: level ? level.name : "DRAM",
    trafficBytesPerElement: 4 * (vars.length + 1),
  };
}
