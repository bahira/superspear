// 6-D deployment Pareto for fast slots (#18).
//
// A fast slot is promoted only if it is A) feasible under separate constraints
// and B) not dominated in the vector
//   (error, cost, latency, code size, register pressure, memory traffic).
// Constraints are deliberately kept OUT of the objectives: a candidate that
// violates them is rejected, not traded against accuracy. Latency is only
// trusted beyond a noise band, so a slot is never promoted on a measurement
// that could be jitter.

import { estimateCost, countOps, collectVarNames, type SpearNode } from "./engine";
import { estimateHardwareCost } from "./fast-eval";

export interface DeploymentVector {
  error: number;
  cost: number;
  latency: number;
  size: number;
  registers: number;
  memory: number;
}
export const DEPLOYMENT_DIMS = ["error", "cost", "latency", "size", "registers", "memory"] as const;
export type DeploymentDim = (typeof DEPLOYMENT_DIMS)[number];

export interface DeploymentConstraints {
  maxRegisters?: number;
  maxMemory?: number;
  maxSize?: number;
  maxLatency?: number;
}

/** Sethi-Ullman register number of an expression tree. */
export function sethiUllman(node: SpearNode): number {
  if (node.children.length === 0) return 1;
  if (node.children.length === 1) return sethiUllman(node.children[0]);
  let need = 0;
  for (const c of node.children) need = Math.max(need, sethiUllman(c));
  // two children both needing `need`: one more register to hold the first result
  let equal = 0;
  for (const c of node.children) if (sethiUllman(c) === need) equal++;
  return equal >= 2 ? need + 1 : need;
}

export function deploymentVector(node: SpearNode, error: number, opts: { profile?: "cpu" | "gpu" } = {}): DeploymentVector {
  const hw = estimateHardwareCost(node, { profile: opts.profile });
  const ops = countOps(node);
  return {
    error,
    cost: estimateCost(node),
    latency: hw.criticalDepth,
    size: ops.total,
    registers: sethiUllman(node),
    memory: hw.bytesTotal,
  };
}

/** a dominates b: no worse on every dim, strictly better on at least one. */
export function dominates(a: DeploymentVector, b: DeploymentVector, dims: readonly DeploymentDim[] = DEPLOYMENT_DIMS): boolean {
  let strict = false;
  for (const d of dims) {
    if (a[d] > b[d]) return false;
    if (a[d] < b[d]) strict = true;
  }
  return strict;
}

export function feasible(v: DeploymentVector, c: DeploymentConstraints): boolean {
  return (
    (c.maxRegisters === undefined || v.registers <= c.maxRegisters) &&
    (c.maxMemory === undefined || v.memory <= c.maxMemory) &&
    (c.maxSize === undefined || v.size <= c.maxSize) &&
    (c.maxLatency === undefined || v.latency <= c.maxLatency)
  );
}

export interface DeploymentCandidate<T> {
  item: T;
  vector: DeploymentVector;
}

export interface DeploymentParetoResult<T> {
  feasible: DeploymentCandidate<T>[];
  frontier: DeploymentCandidate<T>[];
  rejectedInfeasible: DeploymentCandidate<T>[];
  rejectedDominated: DeploymentCandidate<T>[];
}

/** Non-dominated set among feasible candidates; constraints filter first. */
export function deploymentPareto<T>(
  candidates: DeploymentCandidate<T>[],
  opts: { constraints?: DeploymentConstraints; dims?: readonly DeploymentDim[] } = {},
): DeploymentParetoResult<T> {
  const dims = opts.dims ?? DEPLOYMENT_DIMS;
  const constraints = opts.constraints ?? {};
  const ok: DeploymentCandidate<T>[] = [];
  const rejectedInfeasible: DeploymentCandidate<T>[] = [];
  for (const c of candidates) (feasible(c.vector, constraints) ? ok : rejectedInfeasible).push(c);
  const frontier: DeploymentCandidate<T>[] = [];
  const rejectedDominated: DeploymentCandidate<T>[] = [];
  for (const c of ok) {
    if (ok.some((o) => o !== c && dominates(o.vector, c.vector, dims))) rejectedDominated.push(c);
    else frontier.push(c);
  }
  return { feasible: ok, frontier, rejectedInfeasible, rejectedDominated };
}

/**
 * Promotion rule: the candidate must not be dominated AND its latency must
 * improve on the incumbent's beyond the noise band (relative).
 */
export function promotes(candidate: DeploymentVector, incumbent: DeploymentVector, latencyNoise = 0.05): boolean {
  if (dominates(incumbent, candidate)) return false;
  return candidate.latency < incumbent.latency * (1 - latencyNoise);
}
