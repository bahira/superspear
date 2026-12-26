// Speed audit: one call answers "where can this kernel be faster, and what do
// I do about it?" over the whole deployment picture.
//
// Pipeline: parse the formula -> static profile report (cost-profiles.ts: all
// 8 domains) -> exact nearest champions in the ledger (kernel-index.ts) with
// their fast slots -> a single bottleneck verdict -> ordered recommendations
// (swap champion, use a fast slot, or run discover; memory/thermal/occupancy
// hints when the static report says so).
//
// Everything here is deterministic and static: no clock is read and no
// runtime output is fabricated. "speedup" is a ratio of cost units, never a
// wall-clock claim.

import { collectVarNames, estimateCost, nodeToString, parseFormula, parseNode, type SpearNode } from "./engine";
import { loadLedger } from "./ledger";
import { buildKernelIndex, similarKernels } from "./kernel-index";
import { profileReport, MACHINE_BALANCE, THERMAL_BUDGET, type ProfileReport } from "./cost-profiles";

export type BottleneckDomain =
  | "kernel_choice"
  | "power_thermal"
  | "gpu_occupancy"
  | "memory_bound"
  | "latency"
  | "compute";

export interface FastSlotLite {
  formula: string;
  costUnits: number;
  deploy: boolean;
  measuredSpeedup: number | null;
}

export interface AuditChampion {
  id: string;
  title: string;
  /** XPv4 dot-product score against the query signature (higher = closer). */
  score: number;
  costUnits: number;
  /** query cost / champion cost, in cost units. */
  speedupVsQuery: number;
  fastSlot: FastSlotLite | null;
}

export interface SpeedAuditReport {
  formula: string;
  normalized: string;
  costUnits: number;
  bottleneck: { domain: BottleneckDomain; detail: string };
  profiles: ProfileReport;
  champions: AuditChampion[];
  recommendations: string[];
}

function treeOf(entry: Record<string, unknown>): SpearNode | null {
  const t = entry.tree as never;
  if (!t) return null;
  try {
    return parseNode(t);
  } catch {
    return null;
  }
}

/** Static audit of one kernel against the hall-of-fame ledger. */
export function auditKernel(formula: string, opts: { k?: number } = {}): SpeedAuditReport {
  const k = Math.max(1, Math.min(opts.k ?? 3, 10));
  const node = parseFormula(formula);
  const vars = [...new Set(collectVarNames(node))];
  if (vars.length === 0) throw new Error("the formula must contain at least one variable");
  const costUnits = estimateCost(node);
  const profiles = profileReport(node);

  const ledger = loadLedger();
  const ki = buildKernelIndex(ledger);
  const hits = ki ? similarKernels(ki, node, k) : [];

  const champions: AuditChampion[] = [];
  for (const h of hits) {
    const entry = ledger[h.id] ?? {};
    const tree = treeOf(entry);
    const champCost = tree ? estimateCost(tree) : Number((entry.speed as { formulaCost?: number } | undefined)?.formulaCost ?? 0);
    const fast = entry.fast as
      | { formula?: string; formulaCost?: number; deploy?: boolean; measured?: { measuredSpeedup?: number } }
      | undefined;
    let fastSlot: FastSlotLite | null = null;
    if (fast?.formula) {
      let fastCost = Number(fast.formulaCost ?? 0);
      try {
        fastCost = estimateCost(parseFormula(fast.formula));
      } catch { /* keep the ledger's stored cost */ }
      fastSlot = {
        formula: fast.formula,
        costUnits: fastCost,
        deploy: fast.deploy === true,
        measuredSpeedup: typeof fast.measured?.measuredSpeedup === "number" ? fast.measured.measuredSpeedup : null,
      };
    }
    champions.push({
      id: h.id,
      title: String(entry.title ?? h.id),
      score: h.score,
      costUnits: champCost,
      speedupVsQuery: +(costUnits / Math.max(1, champCost)).toFixed(2),
      fastSlot,
    });
  }

  // ---- the single verdict: first domain that actually limits this kernel ---
  const cheapest = champions.reduce<AuditChampion | null>(
    (best, c) => (c.costUnits < (best?.costUnits ?? Infinity) ? c : best),
    null,
  );
  let bottleneck: { domain: BottleneckDomain; detail: string };
  if (cheapest && cheapest.costUnits < costUnits) {
    bottleneck = {
      domain: "kernel_choice",
      detail: `a cheaper known kernel exists: ${cheapest.id} costs ${cheapest.costUnits} units vs ${costUnits} here (${cheapest.speedupVsQuery}x)`,
    };
  } else if (profiles.thermallyLimited) {
    bottleneck = {
      domain: "power_thermal",
      detail: `activity ${profiles.activity} units exceeds the ${THERMAL_BUDGET} thermal budget - sustained frequency ratio ${profiles.sustainedFreqRatio.toFixed(3)}`,
    };
  } else if (profiles.occupancyWarps < 8) {
    bottleneck = {
      domain: "gpu_occupancy",
      detail: `${profiles.occupancyWarps} warp(s) of 64 fit - ${profiles.registers} registers/thread and ${profiles.sharedMemoryBytes} B shared memory cap occupancy`,
    };
  } else if (profiles.cacheLevel === "DRAM" || profiles.arithmeticIntensity < MACHINE_BALANCE) {
    bottleneck = {
      domain: "memory_bound",
      detail: `arithmetic intensity ${profiles.arithmeticIntensity.toFixed(3)} ops/byte is below the machine balance ${MACHINE_BALANCE} (working set ${profiles.workingSetBytes} B, ${profiles.cacheLevel})`,
    };
  } else if (profiles.pipelineRatio < 1) {
    bottleneck = {
      domain: "latency",
      detail: `the critical path is ${profiles.wcetCycles} cycles for ${profiles.opsPerElement} ops - ${profiles.pipelineRatio.toFixed(3)} ops/cycle exposed`,
    };
  } else {
    bottleneck = {
      domain: "compute",
      detail: `${profiles.opsPerElement} ops/element at ${profiles.pipelineRatio.toFixed(2)} ops/cycle - the ALU/SFU work itself is the limit`,
    };
  }

  // ---- ordered, deduplicated actions --------------------------------------
  const recs: string[] = [];
  const cheaper = champions.filter((c) => c.costUnits < costUnits).sort((a, b) => a.costUnits - b.costUnits);
  if (cheaper.length > 0) {
    recs.push(`swap for champion ${cheaper[0].id}: cost ${costUnits} -> ${cheaper[0].costUnits} (${cheaper[0].speedupVsQuery}x fewer units)`);
  }
  const bestFast = champions
    .filter((c) => c.fastSlot?.deploy)
    .sort((a, b) => a.fastSlot!.costUnits - b.fastSlot!.costUnits)[0]; // stable: ties keep hit order
  if (bestFast) {
    const m = bestFast.fastSlot!.measuredSpeedup;
    recs.push(
      `fast slot ${bestFast.id}: ${bestFast.fastSlot!.formula} (cost ${bestFast.fastSlot!.costUnits}${m !== null ? `, measured ${m}x` : ""})`,
    );
  }
  if (cheaper.length === 0) {
    recs.push(
      `run discover on this formula: no cheaper known form in the ledger${champions[0] ? ` (nearest: ${champions[0].id}, cost ${champions[0].costUnits})` : ""}`,
    );
  }
  if (bottleneck.domain === "memory_bound") {
    recs.push('re-run discover with profile "memory_bound" (Roofline objective + column pruning)');
  }
  if (bottleneck.domain === "power_thermal") {
    recs.push(`cut activity from ${profiles.activity} to ${THERMAL_BUDGET} units (fewer ops or a cheaper transcendental) to sustain full frequency`);
  }
  if (bottleneck.domain === "gpu_occupancy") {
    recs.push(`reduce live registers (${profiles.registers}) or shared memory (${profiles.sharedMemoryBytes} B) to raise occupancy`);
  }
  if (bottleneck.domain === "latency") {
    recs.push(`shorten the dependency chain or add ILP - ${profiles.wcetCycles} cycles of critical path for ${profiles.opsPerElement} ops`);
  }
  if (profiles.cacheLevel === "DRAM") {
    recs.push(`working set ${profiles.workingSetBytes} B exceeds L3 - stream it or reduce live values`);
  }

  return { formula, normalized: nodeToString(node), costUnits, bottleneck, profiles, champions, recommendations: recs };
}
