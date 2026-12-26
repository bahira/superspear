// Downstream promotion gates for fast slots (issue #17).
//
// A fast slot is a cheaper approximation of a champion. Cost alone must not
// promote it: in an LLM the slot sits before a softmax, so what matters is
// whether it preserves the *ranking* it feeds (top-1) and how far its values
// drift (logit error). We measure both deterministically:
//   - maxRelError: max |fast - champ| / max(1, |champ|) on the task grid;
//   - pairwiseAgreement: for deterministic probe pairs, does sign(fast_i -
//     fast_j) match sign(champ_i - champ_j)? That is exactly top-1 agreement
//     for a two-way softmax, without needing a model.
// Thresholds are calibrated on the shipped slots (scripts/test-fast-slot-gates.ts)
// so the gate rejects broken approximants, not merely imperfect ones.

import { evaluateNode, fitLinearScaling, type SpearNode } from "./engine";

export interface FastGateResult {
  maxRelError: number;
  pairwiseAgreement: number;
  pairs: number;
  pass: boolean;
}

/** Catastrophic-drift limits: a slot outside them is not a valid replacement. */
export const FAST_GATE_MAX_REL = 2;
export const FAST_GATE_MIN_AGREEMENT = 0.9;

export function fastSlotGate(
  fast: SpearNode,
  champion: SpearNode,
  vars: Record<string, Float64Array>,
  n: number,
  opts: { maxRel?: number; minAgreement?: number } = {},
): FastGateResult {
  const maxRel = opts.maxRel ?? FAST_GATE_MAX_REL;
  const minAgreement = opts.minAgreement ?? FAST_GATE_MIN_AGREEMENT;
  // A fast slot is fitted to the task metric, not to the champion's raw
  // parametrization: compare shapes after the same Keijzer affine rescaling
  // the search uses, otherwise the gate measures the scaling, not the slot.
  const rawF = evaluateNode(fast, vars, n);
  const c = evaluateNode(champion, vars, n);
  const { a, b } = fitLinearScaling(rawF, c);
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) f[i] = a * rawF[i] + b;
  let maxRelError = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.abs(f[i] - c[i]) / Math.max(1, Math.abs(c[i]));
    if (Number.isFinite(e) && e > maxRelError) maxRelError = e;
  }
  // deterministic probe pairs: stride coprime with n so pairs spread out
  const stride = 7;
  let agree = 0;
  let pairs = 0;
  for (let i = 0; i < n; i++) {
    const j = (i + stride) % n;
    if (j === i) continue;
    const dc = c[i] - c[j];
    if (Math.abs(dc) <= 1e-12 * Math.max(1, Math.abs(c[i]), Math.abs(c[j]))) continue; // no ranking to preserve
    pairs++;
    if (Math.sign(f[i] - f[j]) === Math.sign(dc)) agree++;
  }
  const pairwiseAgreement = pairs > 0 ? agree / pairs : 1;
  return {
    maxRelError,
    pairwiseAgreement,
    pairs,
    pass: pairs > 0 ? maxRelError <= maxRel && pairwiseAgreement >= minAgreement : maxRelError <= maxRel,
  };
}
