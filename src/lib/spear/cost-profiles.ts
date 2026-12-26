// Cost profiles: one static view of the same AST per deployment domain.
//
// The engine's default OP_COST is an ALU/SFU throughput model and
// memory.ts carries the Roofline. These profiles answer the other questions:
//
//   energy        relative energy per element. Ratios follow Horowitz,
//                 "Computing's Energy Problem" (ISSCC 2014): f32 add ~0.9 pJ,
//                 f32 mul ~3.7 pJ, SRAM read ~5 pJ, DRAM word ~640 pJ, in units
//                 of 0.1 pJ. A transcendental is 20x a mul (documented
//                 assumption: polynomial + SFU issue).
//   latency_wcet  critical-path latency in cycles (4-cycle FMA pipeline,
//                 multi-cycle div/sqrt/SFU). A static bound, not a measurement.
//   cache_aware   working set vs L1d/L2/L3 geometry.
//   throughput    ops per element and the exposed ILP (ops / critical path):
//                 batch throughput vs single-shot latency are the same kernel
//                 seen from two sides.
//   numerical_stability
//                 interval range over [-1,1]^v (outward-rounded bounds from
//                 interval.ts), dynamic range, f32 overflow risk and a
//                 worst-case relative error bound n*u (u = 2^-53 f64, 2^-24 f32).
//   gpu_hierarchy registers (Sethi-Ullman), shared memory and an occupancy
//                 estimate for a typical SM (64K registers, 228 KiB smem, 64 warps).
//   io_storage    bytes per element, arithmetic intensity and the XENO codec
//                 ratio measured on this repo's ledger (4.70%, .xeno-ledger).
//   power_thermal activity-proportional dynamic power against a thermal budget:
//                 sustained frequency ratio and whether the kernel is thermally
//                 limited at fixed voltage.
//
// Weights are RELATIVE and documented as such: no mJ, ns, hit-rate or MHz
// claim is made without a measurement. `compute` and `memory_bound` keep their
// existing meaning; only energy/latency_wcet/cache_aware reweight OP_COST.

import { OP_COST, collectVarNames, countOps, type NodeOp, type SpearNode } from "./engine";
import { evalInterval } from "./interval";
import { sethiUllman } from "./deployment-pareto";

export type CostProfileName =
  | "compute"
  | "memory_bound"
  | "energy"
  | "latency_wcet"
  | "cache_aware"
  | "throughput"
  | "numerical_stability"
  | "gpu_hierarchy"
  | "io_storage"
  | "power_thermal";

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

/** Typical GPU SM (Ampere-class): registers, shared memory, warp slots. */
export const SM = { registers: 65536, sharedBytes: 228 * 1024, warpSlots: 64, warpsPerBlock: 32 } as const;

/** Compute/memory balance of the default machine: 80 cost-units/ns vs 50 GB/s. */
export const MACHINE_BALANCE = 80 / 50; // cost units per byte

/** Thermal budget in relative activity units (documented model constant). */
export const THERMAL_BUDGET = 2000;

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
  // energy / wcet / cache
  energyUnits: number;
  wcetCycles: number;
  workingSetBytes: number;
  cacheLevel: string;
  trafficBytesPerElement: number;
  // throughput vs latency
  opsPerElement: number;
  pipelineRatio: number;
  // numerical stability
  dynamicRange: number;
  ulpBoundF32: number;
  ulpBoundF64: number;
  overflowRiskF32: number;
  // GPU hierarchy
  registers: number;
  sharedMemoryBytes: number;
  occupancyWarps: number;
  // I/O / storage
  arithmeticIntensity: number;
  machineBalance: number;
  compressedBytesPerElement: number;
  // power / thermal
  activity: number;
  sustainedFreqRatio: number;
  thermallyLimited: boolean;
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

  const wcetCycles = criticalPath(node);
  const workingSetBytes = 4 * (vars.length + 1) + 4 * ops; // inputs + output + code
  const level = CACHE_LEVELS.find((l) => workingSetBytes <= l.bytes);
  const trafficBytesPerElement = 4 * (vars.length + 1);

  // numerical stability: outward-rounded interval over the unit box
  const ranges: Record<string, { lo: number; hi: number }> = {};
  for (const v of vars) ranges[v] = { lo: -1, hi: 1 };
  const iv = evalInterval(node, ranges);
  const absMax = iv ? Math.max(Math.abs(iv.lo), Math.abs(iv.hi)) : Infinity;
  const absMin = iv ? Math.min(Math.abs(iv.lo), Math.abs(iv.hi)) : 0;
  const dynamicRange = iv && Number.isFinite(absMax) && absMin > 0 ? absMax / absMin : Infinity;
  const u32 = 2 ** -24;
  const u64 = 2 ** -53;

  // GPU hierarchy: registers from Sethi-Ullman, smem from the working set.
  const registers = sethiUllman(node);
  const registerLimitWarps = Math.floor(SM.registers / (Math.max(1, registers) * SM.warpsPerBlock));
  const sharedLimitWarps = Math.floor(SM.sharedBytes / Math.max(1, workingSetBytes));
  const occupancyWarps = Math.max(1, Math.min(SM.warpSlots, registerLimitWarps, sharedLimitWarps));

  // I/O: arithmetic intensity vs the machine balance point.
  const arithmeticIntensity = ops / trafficBytesPerElement;

  // power/thermal: activity-proportional dynamic power at fixed voltage; the
  // sustained frequency is capped by the thermal budget.
  const activity = energy;
  const sustainedFreqRatio = Math.min(1, THERMAL_BUDGET / Math.max(1, activity));

  return {
    energyUnits: energy,
    wcetCycles,
    workingSetBytes,
    cacheLevel: level ? level.name : "DRAM",
    trafficBytesPerElement,
    opsPerElement: ops,
    pipelineRatio: ops / Math.max(1, wcetCycles),
    dynamicRange,
    ulpBoundF32: ops * u32,
    ulpBoundF64: ops * u64,
    overflowRiskF32: Number.isFinite(absMax) ? absMax / 3.4e38 : Infinity,
    registers,
    sharedMemoryBytes: workingSetBytes,
    occupancyWarps,
    arithmeticIntensity,
    machineBalance: MACHINE_BALANCE,
    compressedBytesPerElement: trafficBytesPerElement * 0.047, // measured XENO ledger ratio
    activity,
    sustainedFreqRatio,
    thermallyLimited: sustainedFreqRatio < 1,
  };
}
