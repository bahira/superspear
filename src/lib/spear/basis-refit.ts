// Piecewise-linear refits for fast slots (#13 hat basis, #14 hinge basis),
// the restricted-domain recipe (#15) and the activation-distribution hook (#16).
//
// A fast slot is a cheap approximant of a champion. The cheapest universal
// family is piecewise linear: a hinge relu(x - c) adds two ops per knot, and the
// hat basis is the same span written as interpolatory bumps (better conditioned
// least squares, more ops per bump). Both are fitted by least squares on the
// task grid, then rebuilt as a SPEAR AST so cost and evaluation are the real
// ones. Nothing here touches the ledger: `scripts/test-basis-refit.ts` measures.

import { makeNode, estimateCost, evaluateNode, collectVarNames, type SpearNode } from "./engine";

export type BasisKind = "hat" | "hinge";

export interface BasisFit {
  node: SpearNode;
  basis: BasisKind;
  knots: number[];
  weights: number[];
  /** RMS error of the rebuilt AST against the target on the fit grid. */
  rmse: number;
  maxAbs: number;
  cost: number;
}

const n0 = (v: number): SpearNode => makeNode("const", { value: v });

export function uniformKnots(lo: number, hi: number, K: number): number[] {
  const out: number[] = [];
  for (let i = 0; i <= K; i++) out.push(lo + ((hi - lo) * i) / K);
  return out;
}

function designRow(x: number, knots: number[], basis: BasisKind): number[] {
  const K = knots.length - 1;
  const h = (knots[K] - knots[0]) / K;
  if (basis === "hinge") {
    // 1, x - t0, relu(x - t1) .. relu(x - t_{K-1})
    const row = [1, x - knots[0]];
    for (let i = 1; i < K; i++) row.push(Math.max(0, x - knots[i]));
    return row;
  }
  // hat_i = clamp01((x - t_{i-1})/h) - clamp01((x - t_i)/h), t_{-1} = t0 - h
  const c = (v: number) => (v <= 0 ? 0 : v >= 1 ? 1 : v);
  const row: number[] = [];
  for (let i = 0; i <= K; i++) {
    const a = i === 0 ? 1 : c((x - knots[i - 1]) / h);
    const b = i === K ? 0 : c((x - knots[i]) / h);
    row.push(a - b);
  }
  return row;
}

/** Gaussian elimination with partial pivoting; singular rows stay at 0. */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (piv !== col) [M[col], M[piv]] = [M[piv], M[col]];
    const d = M[col][col];
    if (Math.abs(d) < 1e-300) continue;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row, i) => (Math.abs(row[i]) < 1e-300 ? 0 : row[n] / row[i]));
}

export function fitPiecewiseLinear(
  target: Float64Array,
  xs: Float64Array,
  K: number,
  opts: { basis?: BasisKind; ridge?: number; varName?: string } = {},
): BasisFit {
  const basis = opts.basis ?? "hinge";
  const ridge = opts.ridge ?? 1e-10;
  const varName = opts.varName ?? "x";
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < xs.length; i++) {
    if (xs[i] < lo) lo = xs[i];
    if (xs[i] > hi) hi = xs[i];
  }
  const knots = uniformKnots(lo, hi, K);
  const p = K + 1;
  const AtA: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const Aty = new Array(p).fill(0);
  for (let r = 0; r < xs.length; r++) {
    const row = designRow(xs[r], knots, basis);
    for (let i = 0; i < p; i++) {
      if (row[i] === 0) continue;
      Aty[i] += row[i] * target[r];
      for (let j = 0; j < p; j++) AtA[i][j] += row[i] * row[j];
    }
  }
  let trace = 0;
  for (let i = 0; i < p; i++) trace += AtA[i][i];
  for (let i = 0; i < p; i++) AtA[i][i] += ridge * (trace / p + 1);
  const weights = solve(AtA, Aty);
  const node = basisNode(weights, knots, basis, varName);
  let sum2 = 0;
  let maxAbs = 0;
  const vars: Record<string, Float64Array> = { [varName]: xs };
  const pred = evaluateNode(node, vars, xs.length);
  for (let i = 0; i < xs.length; i++) {
    const e = pred[i] - target[i];
    sum2 += e * e;
    if (Math.abs(e) > maxAbs && Number.isFinite(e)) maxAbs = Math.abs(e);
  }
  return { node, basis, knots, weights, rmse: Math.sqrt(sum2 / xs.length), maxAbs, cost: estimateCost(node) };
}

/** Sample a scalar function on a uniform grid and fit it. */
export function fitFunction(
  fn: (x: number) => number,
  lo: number,
  hi: number,
  K: number,
  opts: { basis?: BasisKind; samples?: number; varName?: string } = {},
): BasisFit {
  const samples = opts.samples ?? 4 * K + 33;
  const xs = new Float64Array(samples);
  const target = new Float64Array(samples);
  for (let i = 0; i < samples; i++) {
    xs[i] = lo + ((hi - lo) * i) / (samples - 1);
    target[i] = fn(xs[i]);
  }
  return fitPiecewiseLinear(target, xs, K, opts);
}

/** Rebuild fitted weights as a SPEAR AST (hinge form or explicit hat bumps). */
export function basisNode(weights: number[], knots: number[], basis: BasisKind, varName = "x"): SpearNode {
  const x = makeNode("var", { name: varName });
  const K = knots.length - 1;
  const add = (a: SpearNode, b: SpearNode) => makeNode("add", { children: [a, b] });
  const mul = (a: SpearNode, b: SpearNode) => makeNode("mul", { children: [a, b] });
  const relu = (t: number) => makeNode("relu", { children: [makeNode("sub", { children: [x, n0(t)] })] });
  if (basis === "hinge") {
    let acc: SpearNode = n0(weights[0]);
    if (weights[1] !== 0) acc = add(acc, mul(n0(weights[1]), makeNode("sub", { children: [x, n0(knots[0])] })));
    for (let i = 1; i < K; i++) {
      const w = weights[1 + i];
      if (w === 0) continue;
      acc = add(acc, mul(n0(w), relu(knots[i])));
    }
    return acc;
  }
  const h = (knots[K] - knots[0]) / K;
  let acc: SpearNode | null = null;
  for (let i = 0; i <= K; i++) {
    const w = weights[i];
    if (w === 0) continue;
    // hat_i = (relu(x - t_{i-1}) - 2 relu(x - t_i) + relu(x - t_{i+1})) / h
    const tm = i === 0 ? knots[0] - h : knots[i - 1];
    const tp = i === K ? knots[K] + h : knots[i + 1];
    const inside = makeNode("sub", {
      children: [add(relu(tm), relu(tp)), mul(n0(2), relu(knots[i]))],
    });
    const bump = mul(n0(w / h), inside);
    acc = acc ? add(acc, bump) : bump;
  }
  return acc ?? n0(0);
}

/** max(lo, min(hi, x)) as an AST. */
export function clampNode(inner: SpearNode, lo: number, hi: number): SpearNode {
  return makeNode("max", {
    children: [n0(lo), makeNode("min", { children: [n0(hi), inner] })],
  });
}

/**
 * Restricted-domain fit (#15): fit on [lo, hi] and clamp the input, so the
 * tail costs two ops and returns the boundary value instead of extrapolating.
 */
export function fitClamped(
  fn: (x: number) => number,
  lo: number,
  hi: number,
  K: number,
  opts: { basis?: BasisKind; samples?: number; varName?: string } = {},
): BasisFit {
  const base = fitFunction(fn, lo, hi, K, opts);
  const varName = opts.varName ?? "x";
  // Clamp the INPUT, never the output: the recipe is fit(clamp(x, lo, hi)).
  const node = mapVars(base.node, varName, () => clampNode(makeNode("var", { name: varName }), lo, hi));
  const xs = new Float64Array(base.knots.length * 8 + 17);
  const tgt = new Float64Array(xs.length);
  const vars: Record<string, Float64Array> = { [varName]: xs };
  for (let i = 0; i < xs.length; i++) {
    xs[i] = base.knots[0] + ((base.knots[base.knots.length - 1] - base.knots[0]) * i) / (xs.length - 1);
    tgt[i] = fn(xs[i]);
  }
  const pred = evaluateNode(node, vars, xs.length);
  let sum2 = 0;
  let maxAbs = 0;
  for (let i = 0; i < xs.length; i++) {
    const e = pred[i] - tgt[i];
    sum2 += e * e;
    if (Math.abs(e) > maxAbs) maxAbs = Math.abs(e);
  }
  return { ...base, node, rmse: Math.sqrt(sum2 / xs.length), maxAbs, cost: estimateCost(node) };
}

/** Structural substitution of a variable by a fresh subtree. */
function mapVars(node: SpearNode, name: string, repl: () => SpearNode): SpearNode {
  if (node.op === "var" && node.name === name) return repl();
  if (node.children.length === 0) return node;
  return { ...node, children: node.children.map((c) => mapVars(c, name, repl)) };
}

// ---------------------------------------------------------------- #16 hook
// Activation statistics measured elsewhere are enough to choose the fit
// domain: fit on the mass, clamp the tail.
export interface ActivationStats {
  name: string;
  /** Where the numbers were measured - never claim a local run here. */
  source: string;
  median: number;
  p99: number;
  p999: number;
  max: number;
  /** Central interval holding the documented mass. */
  massInterval: [number, number];
}

export const QWEN25_05B_SILU: ActivationStats = {
  name: "Qwen2.5-0.5B F.silu activations",
  source: "measured in XENO (SPEAR-FAST-SLOTS.md sec.7) - not re-measured in this repo",
  median: 0.62,
  p99: 2.96,
  p999: 4.93,
  max: 39.91,
  massInterval: [-4.84, 5.32],
};

/** Empirical central-interval from samples (real activations, when available). */
export function quantileDomain(samples: Float64Array, mass = 0.9992): [number, number] {
  const s = Array.from(samples).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (s.length === 0) return [0, 0];
  const tail = (1 - mass) / 2;
  const at = (q: number) => s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
  return [at(tail), at(1 - tail)];
}

/** Fit domain for an activation: the documented mass interval, clipped to a task domain. */
export function chooseFitDomain(stats: ActivationStats, domain?: { lo: number; hi: number }, mass = 0.9992): [number, number] {
  const [qlo, qhi] = quantileDomainFromStats(stats, mass);
  if (!domain) return [qlo, qhi];
  return [Math.max(domain.lo, qlo), Math.min(domain.hi, qhi)];
}

function quantileDomainFromStats(stats: ActivationStats, mass: number): [number, number] {
  if (mass >= 0.99) return stats.massInterval;
  if (mass <= 0.5) return [-stats.median, stats.median];
  // Between the median and p99 the |x| quantile is near-linear in mass.
  const q = stats.median + ((stats.p99 - stats.median) * (mass - 0.5)) / 0.49;
  return [-q, q];
}

/** Convenience: variable names of a node (single-variable tasks only). */
export function singleVar(node: SpearNode): string | null {
  const vars = collectVarNames(node);
  return vars.length === 1 ? vars[0] : null;
}
