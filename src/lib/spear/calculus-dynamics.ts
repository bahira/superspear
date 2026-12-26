// SPEAR calculus, closed-loop control, and dynamical system discovery axes:
//   4. Exact symbolic differentiation + Sobolev H^1 forward/backward co-discovery
//   5. Closed-loop adaptive control & speculative draft scheduling
//   6. RK4 ODE rollout discovery + conserved invariant discovery
//
// Pure TypeScript, zero external dependencies, deterministic under `setSeed`.

import {
  ALGEBRAIC_OPS,
  collectVarNames,
  estimateCost,
  evaluateNode,
  evaluateScalar,
  evolve,
  fitLinearScaling,
  makeNode,
  nodeToString,
  parseFormula,
  refineConstants,
  setSeed,
  simplify,
  toMisraC,
  toPython,
  wrapAffine,
  type NodeOp,
  type SpearNode,
} from "./engine.js";
import { mse, r2Score } from "./math-utils.js";
import { extractCseDag, toFusedStreamC } from "./memory.js";
import { analyzeSafeRails } from "./fast-codegen.js";
import { toWasmBytes } from "./wasm.js";

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

const TWO_OVER_SQRT_PI = 1.1283791670955126;

function uniqueVars(node: SpearNode): string[] {
  return [...new Set(collectVarNames(node))];
}

function meanAndVar(ys: Float64Array): { mean: number; variance: number } {
  const n = ys.length;
  if (n === 0) return { mean: 0, variance: 0 };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += ys[i];
  const mean = sum / n;
  let vsum = 0;
  for (let i = 0; i < n; i++) {
    const d = ys[i] - mean;
    vsum += d * d;
  }
  return { mean, variance: vsum / n };
}

function makeLocalRng(seed: number): () => number {
  let st = (seed >>> 0) || 1;
  return () => {
    st = (st + 0x6d2b79f5) >>> 0;
    let t = st;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const C0 = () => makeNode("const", { value: 0 });
const C1 = () => makeNode("const", { value: 1 });
const C2 = () => makeNode("const", { value: 2 });
const C3 = () => makeNode("const", { value: 3 });

// ---------------------------------------------------------------------------
// 4. Exact symbolic differentiation & Sobolev H^1 forward+backward discovery
// ---------------------------------------------------------------------------

/**
 * Exact symbolic chain-rule derivative of any SpearNode AST with respect to `varName`.
 * Covers all 23 NodeOps (valid subgradients away from kinks for abs/relu/sqrt/min/max).
 */
export function differentiateNode(node: SpearNode, varName: string): SpearNode {
  const d = (nd: SpearNode): SpearNode => {
    switch (nd.op) {
      case "const":
        return C0();
      case "var":
        return nd.name === varName ? C1() : C0();
      case "neg":
        return makeNode("neg", { children: [d(nd.children[0])] });
      case "add":
        return makeNode("add", { children: [d(nd.children[0]), d(nd.children[1])] });
      case "sub":
        return makeNode("sub", { children: [d(nd.children[0]), d(nd.children[1])] });
      case "mul": {
        const [u, v] = nd.children;
        return makeNode("add", {
          children: [
            makeNode("mul", { children: [d(u), v] }),
            makeNode("mul", { children: [u, d(v)] }),
          ],
        });
      }
      case "pdiv": {
        const [u, v] = nd.children;
        return makeNode("pdiv", {
          children: [
            makeNode("sub", {
              children: [
                makeNode("mul", { children: [d(u), v] }),
                makeNode("mul", { children: [u, d(v)] }),
              ],
            }),
            makeNode("sq", { children: [v] }),
          ],
        });
      }
      case "sq": {
        const u = nd.children[0];
        return makeNode("mul", { children: [makeNode("mul", { children: [C2(), u] }), d(u)] });
      }
      case "cube": {
        const u = nd.children[0];
        return makeNode("mul", {
          children: [makeNode("mul", { children: [C3(), makeNode("sq", { children: [u] })] }), d(u)],
        });
      }
      case "exp": {
        const u = nd.children[0];
        return makeNode("mul", { children: [makeNode("exp", { children: [u] }), d(u)] });
      }
      case "sin": {
        const u = nd.children[0];
        return makeNode("mul", { children: [makeNode("cos", { children: [u] }), d(u)] });
      }
      case "cos": {
        const u = nd.children[0];
        return makeNode("mul", {
          children: [makeNode("neg", { children: [makeNode("sin", { children: [u] })] }), d(u)],
        });
      }
      case "log": {
        const u = nd.children[0];
        return makeNode("pdiv", { children: [d(u), u] });
      }
      case "atan": {
        const u = nd.children[0];
        return makeNode("pdiv", {
          children: [d(u), makeNode("add", { children: [C1(), makeNode("sq", { children: [u] })] })],
        });
      }
      case "tanh": {
        const u = nd.children[0];
        return makeNode("mul", {
          children: [
            makeNode("sub", { children: [C1(), makeNode("sq", { children: [makeNode("tanh", { children: [u] })] })] }),
            d(u),
          ],
        });
      }
      case "asin": {
        const u = nd.children[0];
        return makeNode("pdiv", {
          children: [d(u), makeNode("sqrt", { children: [makeNode("sub", { children: [C1(), makeNode("sq", { children: [u] })] })] })],
        });
      }
      case "acos": {
        const u = nd.children[0];
        return makeNode("neg", {
          children: [
            makeNode("pdiv", {
              children: [d(u), makeNode("sqrt", { children: [makeNode("sub", { children: [C1(), makeNode("sq", { children: [u] })] })] })],
            }),
          ],
        });
      }
      case "erf": {
        const u = nd.children[0];
        const gauss = makeNode("mul", {
          children: [
            makeNode("const", { value: TWO_OVER_SQRT_PI }),
            makeNode("exp", { children: [makeNode("neg", { children: [makeNode("sq", { children: [u] })] })] }),
          ],
        });
        return makeNode("mul", { children: [gauss, d(u)] });
      }
      case "abs": {
        const u = nd.children[0];
        return makeNode("mul", {
          children: [makeNode("pdiv", { children: [u, makeNode("abs", { children: [u] })] }), d(u)],
        });
      }
      case "sqrt": {
        const u = nd.children[0];
        const sgn = makeNode("pdiv", { children: [u, makeNode("abs", { children: [u] })] });
        const denom = makeNode("mul", { children: [C2(), makeNode("sqrt", { children: [u] })] });
        return makeNode("mul", { children: [makeNode("pdiv", { children: [sgn, denom] }), d(u)] });
      }
      case "relu": {
        const u = nd.children[0];
        const absU = makeNode("abs", { children: [u] });
        const ind = makeNode("pdiv", {
          children: [makeNode("add", { children: [u, absU] }), makeNode("mul", { children: [C2(), absU] })],
        });
        return makeNode("mul", { children: [ind, d(u)] });
      }
      case "max":
      case "min": {
        const [a, b] = nd.children;
        const diff = makeNode("sub", { children: [a, b] });
        const absDiff = makeNode("abs", { children: [diff] });
        const indA = makeNode("pdiv", {
          children: [makeNode("add", { children: [diff, absDiff] }), makeNode("mul", { children: [C2(), absDiff] })],
        });
        const indB = makeNode("sub", { children: [C1(), indA] });
        const wA = nd.op === "max" ? indA : indB;
        const wB = nd.op === "max" ? indB : indA;
        return makeNode("add", {
          children: [makeNode("mul", { children: [wA, d(a)] }), makeNode("mul", { children: [wB, d(b)] })],
        });
      }
      default:
        throw new Error(`differentiateNode: unsupported op "${String(nd.op)}"`);
    }
  };
  return simplify(d(node));
}

export interface ForwardBackwardOptions {
  lo?: number;
  hi?: number;
  rows?: number;
  gradWeight?: number;
  generations?: number;
  populationSize?: number;
  algebraicOnly?: boolean;
  seed?: number;
  fnName?: string;
}

export interface ForwardBackwardResult {
  formula: string;
  gradFormula: string;
  node: SpearNode;
  gradNode: SpearNode;
  r2: number;
  r2Grad: number;
  r2Holdout: number;
  r2GradHoldout: number;
  mse: number;
  mseGrad: number;
  cseOpsSaved: number;
  trafficReductionRatio: number;
  fusedC: string;
  misraC: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

/**
 * Co-discover a smooth forward kernel `f(x)` and its exact symbolic derivative
 * `f'(x)` under a Sobolev H^1 loss, then fuse both into a single-pass CSE C99 kernel.
 */
export function discoverForwardBackward(
  formula: string,
  opts: ForwardBackwardOptions = {},
): ForwardBackwardResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const target = parseFormula(formula);
  const vars = uniqueVars(target);
  if (vars.length !== 1) throw new Error("discoverForwardBackward: expected single-variable formula");
  const vName = vars[0];
  const targetGrad = differentiateNode(target, vName);

  const lo = opts.lo ?? -5;
  const hi = opts.hi ?? 5;
  const rows = Math.max(40, Math.min(2000, Math.round(opts.rows ?? 240)));
  const gradWeight = opts.gradWeight ?? 1.0;
  const gens = Math.max(15, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const algebraicOnly = opts.algebraicOnly !== false;
  const fnName = opts.fnName ?? "spear_fwd_bwd";

  const makeGrid = (phase: number): Float64Array => {
    const out = new Float64Array(rows);
    for (let i = 0; i < rows; i++) out[i] = lo + (hi - lo) * ((i * 0.6180339887 + phase) % 1);
    return out;
  };
  const xs = makeGrid(0);
  const xsHo = makeGrid(0.5);
  const ys = evaluateNode(target, { [vName]: xs }, rows);
  const dys = evaluateNode(targetGrad, { [vName]: xs }, rows);
  const ysHo = evaluateNode(target, { [vName]: xsHo }, rows);
  const dysHo = evaluateNode(targetGrad, { [vName]: xsHo }, rows);

  const { mean: yMean, variance: yVar } = meanAndVar(ys);
  const { variance: dyVar } = meanAndVar(dys);
  const yVarSafe = Math.max(1e-12, yVar);
  const dyVarSafe = Math.max(1e-12, dyVar);

  const smoothOps: NodeOp[] = algebraicOnly
    ? ["add", "sub", "mul", "pdiv", "neg", "sq", "cube"]
    : ["add", "sub", "mul", "pdiv", "neg", "sq", "cube", "exp", "sin", "cos", "tanh", "atan"];

  const h1Loss = (cand: SpearNode): number => {
    try {
      const grad = differentiateNode(cand, vName);
      const p = evaluateNode(cand, { [vName]: xs }, rows);
      const dp = evaluateNode(grad, { [vName]: xs }, rows);
      for (let i = 0; i < rows; i++) {
        if (!Number.isFinite(p[i]) || !Number.isFinite(dp[i])) return Infinity;
      }
      const lf = mse(p, ys) / yVarSafe;
      const lg = mse(dp, dys) / dyVarSafe;
      return Number.isFinite(lf) && Number.isFinite(lg) ? lf + gradWeight * lg : Infinity;
    } catch {
      return Infinity;
    }
  };

  const scaledY = new Float64Array(rows);
  const scaledDy = new Float64Array(rows);
  const result = evolve(
    { variables: [vName], constRange: [-4, 4], ops: smoothOps, maxDepth: 4, populationSize: pop, generations: gens },
    (node) => {
      try {
        const grad = differentiateNode(node, vName);
        const p = evaluateNode(node, { [vName]: xs }, rows);
        const dp = evaluateNode(grad, { [vName]: xs }, rows);
        for (let i = 0; i < rows; i++) if (!Number.isFinite(p[i]) || !Number.isFinite(dp[i])) return { fitness: -1e9, size: node.size };
        const { a, b } = fitLinearScaling(p, ys);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e5 || Math.abs(b) > 1e5) {
          return { fitness: -1e9, size: node.size };
        }
        for (let i = 0; i < rows; i++) {
          scaledY[i] = a * p[i] + b;
          scaledDy[i] = a * dp[i];
        }
        const lf = mse(scaledY, ys) / yVarSafe;
        const lg = mse(scaledDy, dys) / dyVarSafe;
        const loss = lf + gradWeight * lg;
        if (!Number.isFinite(loss)) return { fitness: -1e9, size: node.size };
        return { fitness: -loss, size: node.size, extra: lg };
      } catch {
        return { fitness: -1e9, size: node.size };
      }
    },
  );

  // Include smooth saturating algebraic seeds (infinitely differentiable everywhere)
  // that share `sqrt(4 + x^2)` between forward and symbolic derivative for CSE fusion.
  const vx = makeNode("var", { name: vName });
  const x2 = makeNode("sq", { children: [vx] });
  const smoothTanh = makeNode("pdiv", {
    children: [vx, makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 4.0 }), x2] })] })],
  });
  const rationalSig = makeNode("add", {
    children: [makeNode("const", { value: 0.5 }), makeNode("mul", { children: [makeNode("const", { value: 0.5 }), smoothTanh] })],
  });
  const rationalSilu = makeNode("mul", {
    children: [vx, rationalSig],
  });

  const cands = [result.best, ...result.front.slice(0, 12), rationalSilu, rationalSig, smoothTanh];
  let bestNode = makeNode("const", { value: yMean });
  let bestLoss = h1Loss(bestNode);

  for (const cand of cands) {
    try {
      const rawL = h1Loss(cand);
      if (rawL < bestLoss) {
        bestLoss = rawL;
        bestNode = cand;
      }
      const p = evaluateNode(cand, { [vName]: xs }, rows);
      const { a, b } = fitLinearScaling(p, ys);
      if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) continue;
      const wrapped = wrapAffine(cand, a, b);
      const wl = h1Loss(wrapped);
      if (wl < bestLoss) {
        bestLoss = wl;
        bestNode = wrapped;
      }
      const refined = refineConstants(wrapped, h1Loss, 50);
      if (refined.score < bestLoss) {
        bestLoss = refined.score;
        bestNode = refined.node;
      }
    } catch {
      continue;
    }
  }

  bestNode = simplify(bestNode);
  const gradNode = differentiateNode(bestNode, vName);
  const pF = evaluateNode(bestNode, { [vName]: xs }, rows);
  const dpF = evaluateNode(gradNode, { [vName]: xs }, rows);
  const pHo = evaluateNode(bestNode, { [vName]: xsHo }, rows);
  const dpHo = evaluateNode(gradNode, { [vName]: xsHo }, rows);
  const rails = analyzeSafeRails([bestNode, gradNode], { [vName]: [lo, hi] });
  const fused = toFusedStreamC(
    [{ name: "y", node: bestNode }, { name: "dy", node: gradNode }],
    [vName],
    { fnName, reduce: "none", rails },
  );

  return {
    formula: nodeToString(bestNode),
    gradFormula: nodeToString(gradNode),
    node: bestNode,
    gradNode,
    r2: r2Score(pF, ys),
    r2Grad: r2Score(dpF, dys),
    r2Holdout: r2Score(pHo, ysHo),
    r2GradHoldout: r2Score(dpHo, dysHo),
    mse: mse(pF, ys),
    mseGrad: mse(dpF, dys),
    cseOpsSaved: fused.cse.opsSavedByCse,
    trafficReductionRatio: fused.trafficReductionRatio,
    fusedC: fused.code,
    misraC: toMisraC(bestNode, fnName, `const float ${vName}`),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// 5. Closed-loop adaptive control & scheduling discovery
// ---------------------------------------------------------------------------

export interface ControlOptions {
  mode: "speculative_draft" | "damped_pd";
  generations?: number;
  populationSize?: number;
  seed?: number;
}

export interface ControlRegimeReport {
  regime: string;
  score: number;
  baselineScore: number;
}

export interface ControlResult {
  mode: "speculative_draft" | "damped_pd";
  formula: string;
  node: SpearNode;
  regimes: ControlRegimeReport[];
  meanScore: number;
  bestFixedBaseline: number;
  gainVsFixedPct: number;
  oodStable: boolean;
  misraC: string;
  python: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

function evalSpeculativeDraft(node: SpearNode): {
  meanScore: number;
  regimes: ControlRegimeReport[];
  bestFixed: number;
  oodStable: boolean;
} {
  const draftCost = 0.12;
  const probs = [0.88, 0.65, 0.35];
  const steps = 200;

  const simProb = (pBase: number, kFn: (ema: number, ent: number) => number, seed: number): number => {
    const rng = makeLocalRng(seed);
    let ema = 0.5;
    let totalTokens = 0;
    let totalCost = 0;
    for (let t = 0; t < steps; t++) {
      const p = Math.max(0.05, Math.min(0.98, pBase + 0.08 * Math.sin(t * 0.11)));
      const ent = 1 - p;
      const raw = kFn(ema, ent);
      if (!Number.isFinite(raw)) return -1e9;
      const k = Math.max(1, Math.min(8, Math.round(raw)));
      let acc = 0;
      for (let j = 0; j < k; j++) {
        if (rng() < p) acc++;
        else break;
      }
      totalTokens += acc + 1;
      totalCost += 1 + draftCost * k;
      ema = 0.75 * ema + 0.25 * (acc / k);
    }
    return totalTokens / totalCost;
  };

  let bestFixed = -Infinity;
  for (const kf of [1, 2, 4, 6]) {
    const avg = probs.reduce((s, p, idx) => s + simProb(p, () => kf, 100 + idx), 0) / probs.length;
    if (avg > bestFixed) bestFixed = avg;
  }

  const regimes: ControlRegimeReport[] = [];
  let sum = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    const score = simProb(p, (accept_ema, entropy) => evaluateScalar(node, { accept_ema, entropy }), 100 + i);
    const baselineScore = simProb(p, () => 4, 100 + i);
    regimes.push({ regime: `p=${p}`, score, baselineScore });
    sum += score;
  }
  const oodLo = simProb(0.15, (accept_ema, entropy) => evaluateScalar(node, { accept_ema, entropy }), 501);
  const oodHi = simProb(0.96, (accept_ema, entropy) => evaluateScalar(node, { accept_ema, entropy }), 502);
  const oodStable = Number.isFinite(oodLo) && Number.isFinite(oodHi) && oodLo > 0.5 && oodHi > 0.5;
  return { meanScore: sum / probs.length, regimes, bestFixed, oodStable };
}

function evalDampedPd(node: SpearNode): {
  meanCost: number;
  regimes: ControlRegimeReport[];
  zeroControlCost: number;
  oodStable: boolean;
} {
  const dt = 0.05;
  const steps = 120;
  const inits: [number, number][] = [[1.0, 0.0], [-1.5, 0.5], [0.5, -1.0], [2.0, 0.0]];

  const sim = (x0: number, v0: number, uFn: (err: number, vel: number) => number): { cost: number; stable: boolean } => {
    let x = x0;
    let v = v0;
    let itae = 0;
    for (let t = 0; t < steps; t++) {
      const err = -x;
      const rawU = uFn(err, v);
      if (!Number.isFinite(rawU)) return { cost: 1e6, stable: false };
      const u = Math.max(-8, Math.min(8, rawU));
      v += dt * (u - 0.1 * v);
      x += dt * v;
      if (!Number.isFinite(x) || Math.abs(x) > 20) return { cost: 1e6, stable: false };
      itae += (t * dt) * Math.abs(x);
    }
    const steady = Math.abs(x) * 20;
    return { cost: itae / steps + steady, stable: true };
  };

  let sum = 0;
  let zeroSum = 0;
  const regimes: ControlRegimeReport[] = [];
  for (const [x0, v0] of inits) {
    const r = sim(x0, v0, (err, vel) => evaluateScalar(node, { err, vel }));
    const z = sim(x0, v0, () => 0);
    sum += r.cost;
    zeroSum += z.cost;
    regimes.push({ regime: `(${x0},${v0})`, score: r.cost, baselineScore: z.cost });
  }
  const ood = sim(4.0, -2.0, (err, vel) => evaluateScalar(node, { err, vel }));
  return {
    meanCost: sum / inits.length,
    regimes,
    zeroControlCost: zeroSum / inits.length,
    oodStable: ood.stable && ood.cost < 15,
  };
}

/** Evolve a closed-loop adaptive control / scheduling law verified across regimes + OOD. */
export function discoverControlLaw(opts: ControlOptions): ControlResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const gens = Math.max(10, Math.min(200, Math.round(opts.generations ?? 60)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 100)));
  const ops: NodeOp[] = [...ALGEBRAIC_OPS];

  if (opts.mode === "speculative_draft") {
    const vars = ["accept_ema", "entropy"];
    const result = evolve(
      { variables: vars, constRange: [-4, 6], ops, maxDepth: 4, populationSize: pop, generations: gens },
      (node) => {
        const ev = evalSpeculativeDraft(node);
        return {
          fitness: Number.isFinite(ev.meanScore) ? ev.meanScore : -1e9,
          size: estimateCost(node),
          violation: ev.oodStable ? 0 : 1,
        };
      },
    );
    const seedLaw = makeNode("add", {
      children: [makeNode("const", { value: 1 }), makeNode("mul", { children: [makeNode("const", { value: 7 }), makeNode("var", { name: "accept_ema" })] })],
    });
    const cands = [result.best, ...result.front.slice(0, 12), seedLaw];
    let bestNode = seedLaw;
    let bestEv = evalSpeculativeDraft(seedLaw);
    for (const c of cands) {
      const ev = evalSpeculativeDraft(c);
      if (ev.oodStable && (!bestEv.oodStable || ev.meanScore > bestEv.meanScore)) {
        bestNode = simplify(c);
        bestEv = ev;
      }
    }
    const gainPct = ((bestEv.meanScore - bestEv.bestFixed) / Math.max(1e-9, bestEv.bestFixed)) * 100;
    return {
      mode: opts.mode,
      formula: nodeToString(bestNode),
      node: bestNode,
      regimes: bestEv.regimes,
      meanScore: bestEv.meanScore,
      bestFixedBaseline: bestEv.bestFixed,
      gainVsFixedPct: gainPct,
      oodStable: bestEv.oodStable,
      misraC: toMisraC(bestNode, "spear_draft_ctrl", "const float accept_ema, const float entropy"),
      python: toPython(bestNode, "spear_draft_ctrl"),
      wasmBytes: toWasmBytes(bestNode),
      durationMs: Date.now() - t0,
    };
  }

  const vars = ["err", "vel"];
  const result = evolve(
    { variables: vars, constRange: [-5, 5], ops, maxDepth: 4, populationSize: pop, generations: gens },
    (node) => {
      const ev = evalDampedPd(node);
      return {
        fitness: Number.isFinite(ev.meanCost) ? -ev.meanCost : -1e9,
        size: estimateCost(node),
        violation: ev.oodStable ? 0 : 1,
      };
    },
  );
  const pdSeed = makeNode("sub", {
    children: [
      makeNode("mul", { children: [makeNode("const", { value: 4 }), makeNode("var", { name: "err" })] }),
      makeNode("mul", { children: [makeNode("const", { value: 2.5 }), makeNode("var", { name: "vel" })] }),
    ],
  });
  const cands = [result.best, ...result.front.slice(0, 12), pdSeed];
  let bestNode = pdSeed;
  let bestEv = evalDampedPd(pdSeed);
  for (const c of cands) {
    const ev = evalDampedPd(c);
    if (ev.oodStable && (!bestEv.oodStable || ev.meanCost < bestEv.meanCost)) {
      bestNode = simplify(c);
      bestEv = ev;
    }
  }
  const gainPct = ((bestEv.zeroControlCost - bestEv.meanCost) / Math.max(1e-9, bestEv.zeroControlCost)) * 100;
  return {
    mode: opts.mode,
    formula: nodeToString(bestNode),
    node: bestNode,
    regimes: bestEv.regimes,
    meanScore: bestEv.meanCost,
    bestFixedBaseline: bestEv.zeroControlCost,
    gainVsFixedPct: gainPct,
    oodStable: bestEv.oodStable,
    misraC: toMisraC(bestNode, "spear_pd_ctrl", "const float err, const float vel"),
    python: toPython(bestNode, "spear_pd_ctrl"),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}

// ---------------------------------------------------------------------------
// 6. Dynamical system ODE rollout & conserved invariant discovery
// ---------------------------------------------------------------------------

/** Emit strict C99 RK4 integrator for autonomous ODE `du/dt = f(u)`. */
export function toRk4OdeC(node: SpearNode, fnName = "spear_ode_rk4"): string {
  const cse = extractCseDag([{ name: "du", node }], () => "u");
  const lines: string[] = [
    "/* Generated by SPEAR - strict C99 RK4 ODE integrator, zero heap */",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    `static inline float ${fnName}_rhs(float u)`,
    "{",
  ];
  for (const b of cse.bindings) lines.push(`    const float ${b.id} = ${b.expr};`);
  lines.push(`    return ${cse.outputs[0].expr};`);
  lines.push("}");
  lines.push("");
  lines.push(`void ${fnName}(float u0, float dt, size_t steps, float * restrict out)`);
  lines.push("{");
  lines.push("    float u = u0;");
  lines.push("    for (size_t i = 0; i < steps; ++i) {");
  lines.push("        out[i] = u;");
  lines.push(`        const float k1 = ${fnName}_rhs(u);`);
  lines.push(`        const float k2 = ${fnName}_rhs(u + 0.5f * dt * k1);`);
  lines.push(`        const float k3 = ${fnName}_rhs(u + 0.5f * dt * k2);`);
  lines.push(`        const float k4 = ${fnName}_rhs(u + dt * k3);`);
  lines.push("        u += (dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4);");
  lines.push("    }");
  lines.push("}");
  return lines.join("\n");
}

function rk4Rollout(node: SpearNode, u0: number, ts: Float64Array, steps: number): Float64Array {
  const out = new Float64Array(steps);
  let u = u0;
  for (let i = 0; i < steps; i++) {
    out[i] = u;
    if (i + 1 >= steps) break;
    const dt = ts[i + 1] - ts[i];
    const k1 = evaluateScalar(node, { u });
    const k2 = evaluateScalar(node, { u: u + 0.5 * dt * k1 });
    const k3 = evaluateScalar(node, { u: u + 0.5 * dt * k2 });
    const k4 = evaluateScalar(node, { u: u + dt * k3 });
    u += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
    if (!Number.isFinite(u) || Math.abs(u) > 1e6) {
      out.fill(NaN, i + 1);
      break;
    }
  }
  return out;
}

export interface DiscoverOdeOptions {
  generations?: number;
  populationSize?: number;
  seed?: number;
  fnName?: string;
}

export interface DiscoverOdeResult {
  formula: string;
  node: SpearNode;
  rolloutR2Train: number;
  rolloutR2Holdout: number;
  rolloutMse: number;
  cCode: string;
  durationMs: number;
}

/** Discover autonomous ODE `du/dt = f(u)` verified via multi-step RK4 rollout + holdout. */
export function discoverOde(
  tIn: Float64Array | number[],
  uIn: Float64Array | number[],
  opts: DiscoverOdeOptions = {},
): DiscoverOdeResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  const ts = tIn instanceof Float64Array ? tIn : Float64Array.from(tIn);
  const us = uIn instanceof Float64Array ? uIn : Float64Array.from(uIn);
  const n = ts.length;
  if (n < 20 || us.length !== n) throw new Error("discoverOde: need matching t, u arrays of length >= 20");

  const split = Math.floor(n * 0.75);
  const du = new Float64Array(split);
  const uTrain = us.subarray(0, split);
  for (let i = 0; i < split; i++) {
    if (i === 0) du[i] = (us[1] - us[0]) / Math.max(1e-9, ts[1] - ts[0]);
    else if (i === split - 1) du[i] = (us[i] - us[i - 1]) / Math.max(1e-9, ts[i] - ts[i - 1]);
    else du[i] = (us[i + 1] - us[i - 1]) / Math.max(1e-9, ts[i + 1] - ts[i - 1]);
  }
  const { variance: duVar } = meanAndVar(du);
  const duVarSafe = Math.max(1e-12, duVar);
  const uTrainCopy = Float64Array.from(uTrain);
  const ops: NodeOp[] = ["add", "sub", "mul", "neg", "sq", "cube"];
  const gens = Math.max(15, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const fnName = opts.fnName ?? "spear_ode_rk4";
  const scaled = new Float64Array(split);

  const result = evolve(
    { variables: ["u"], constRange: [-3, 3], ops, maxDepth: 4, populationSize: pop, generations: gens },
    (node) => {
      try {
        const pred = evaluateNode(node, { u: uTrainCopy }, split);
        for (let i = 0; i < split; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
        const { a, b } = fitLinearScaling(pred, du);
        if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e4 || Math.abs(b) > 1e4) {
          return { fitness: -1e9, size: node.size };
        }
        for (let i = 0; i < split; i++) scaled[i] = a * pred[i] + b;
        const nmse = mse(scaled, du) / duVarSafe;
        if (!Number.isFinite(nmse)) return { fitness: -1e9, size: node.size };
        return { fitness: -nmse, size: node.size, extra: nmse };
      } catch {
        return { fitness: -1e9, size: node.size };
      }
    },
  );

  const uVar = makeNode("var", { name: "u" });
  const logisticSeed = makeNode("mul", {
    children: [uVar, makeNode("sub", { children: [makeNode("const", { value: 1 }), uVar] })],
  });
  const cands = [result.best, ...result.front.slice(0, 12), logisticSeed, uVar];
  const rolloutLoss = (cand: SpearNode): number => {
    const sim = rk4Rollout(cand, us[0], ts, split);
    for (let i = 0; i < split; i++) if (!Number.isFinite(sim[i])) return Infinity;
    return mse(sim, uTrainCopy);
  };

  let bestNode = logisticSeed;
  let bestLoss = rolloutLoss(logisticSeed);
  for (const cand of cands) {
    try {
      const pred = evaluateNode(cand, { u: uTrainCopy }, split);
      const { a, b } = fitLinearScaling(pred, du);
      if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) continue;
      const wrapped = wrapAffine(cand, a, b);
      const wl = rolloutLoss(wrapped);
      if (wl < bestLoss) {
        bestLoss = wl;
        bestNode = wrapped;
      }
      const ref = refineConstants(wrapped, rolloutLoss, 40);
      if (ref.score < bestLoss) {
        bestLoss = ref.score;
        bestNode = ref.node;
      }
    } catch {
      continue;
    }
  }

  bestNode = simplify(bestNode);
  const fullSim = rk4Rollout(bestNode, us[0], ts, n);
  const hoLen = n - split;
  const hoPred = fullSim.subarray(split, n);
  const hoTrue = us.subarray(split, n);

  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    rolloutR2Train: r2Score(fullSim.subarray(0, split), uTrainCopy),
    rolloutR2Holdout: r2Score(hoPred, hoTrue),
    rolloutMse: mse(fullSim, us),
    cCode: toRk4OdeC(bestNode, fnName),
    durationMs: Date.now() - t0,
  };
}

export interface InvariantTrajectory {
  vars: Record<string, number[]>;
}

export interface DiscoverInvariantOptions {
  generations?: number;
  populationSize?: number;
  seed?: number;
  /** Max AST depth for the search (default 4). Quartic invariants (e.g. a
   *  Duffing energy p^2 + x^4 - x^2) need >= 5. */
  maxDepth?: number;
}

export interface DiscoverInvariantResult {
  formula: string;
  node: SpearNode;
  conservationRatio: number;
  perTrajectoryStd: number[];
  acrossTrajectoryStd: number;
  varsUsed: string[];
  misraC: string;
  wasmBytes: Uint8Array;
  durationMs: number;
}

/**
 * Discover a non-trivial conserved quantity `H(vars)` across `>= 2` trajectories
 * by minimizing within-trajectory variance divided by across-trajectory variance.
 */
export function discoverInvariant(
  trajectories: InvariantTrajectory[],
  opts: DiscoverInvariantOptions = {},
): DiscoverInvariantResult {
  const t0 = Date.now();
  if (opts.seed !== undefined) setSeed(opts.seed);
  if (trajectories.length < 2) throw new Error("discoverInvariant: need at least 2 trajectories");
  const vars = Object.keys(trajectories[0].vars);
  if (vars.length < 2) throw new Error("discoverInvariant: need at least 2 state variables");

  const cols = trajectories.map((tr) => {
    const rec: Record<string, Float64Array> = {};
    let len = -1;
    for (const v of vars) {
      const a = tr.vars[v];
      if (!a || a.length < 8) throw new Error(`discoverInvariant: variable "${v}" missing or too short`);
      if (len === -1) len = a.length;
      else if (a.length !== len) throw new Error("discoverInvariant: mismatched variable lengths in trajectory");
      rec[v] = Float64Array.from(a);
    }
    return { rec, len };
  });

  const evalRatio = (node: SpearNode): { ratio: number; perStd: number[]; acrossStd: number; valid: boolean } => {
    const used = uniqueVars(node);
    if (used.length < 2) return { ratio: Infinity, perStd: [], acrossStd: 0, valid: false };
    const means: number[] = [];
    const perVar: number[] = [];
    const perStd: number[] = [];
    for (const t of cols) {
      const vals = evaluateNode(node, t.rec, t.len);
      for (let i = 0; i < t.len; i++) if (!Number.isFinite(vals[i])) return { ratio: Infinity, perStd: [], acrossStd: 0, valid: false };
      const mv = meanAndVar(vals);
      means.push(mv.mean);
      perVar.push(mv.variance);
      perStd.push(Math.sqrt(mv.variance));
    }
    const { variance: acrossVar } = meanAndVar(Float64Array.from(means));
    if (acrossVar < 1e-8) return { ratio: Infinity, perStd, acrossStd: 0, valid: false };
    const withinVar = perVar.reduce((s, v) => s + v, 0) / perVar.length;
    return { ratio: withinVar / acrossVar, perStd, acrossStd: Math.sqrt(acrossVar), valid: true };
  };

  const gens = Math.max(15, Math.min(200, Math.round(opts.generations ?? 70)));
  const pop = Math.max(20, Math.min(300, Math.round(opts.populationSize ?? 120)));
  const maxDepth = Math.max(3, Math.min(8, Math.round(opts.maxDepth ?? 4)));
  const ops: NodeOp[] = ["add", "sub", "mul", "sq", "abs", "neg"];

  const result = evolve(
    { variables: vars, constRange: [-3, 3], ops, maxDepth, populationSize: pop, generations: gens },
    (node) => {
      try {
        const ev = evalRatio(node);
        return {
          fitness: ev.valid ? -ev.ratio : -1e9,
          size: estimateCost(node),
          violation: ev.valid ? 0 : 1,
        };
      } catch {
        return { fitness: -1e9, size: estimateCost(node), violation: 1 };
      }
    },
  );

  // Sum-of-squares energy seed for standard quadratic Hamiltonians.
  let energySeed = makeNode("sq", { children: [makeNode("var", { name: vars[0] })] });
  for (let i = 1; i < vars.length; i++) {
    energySeed = makeNode("add", {
      children: [energySeed, makeNode("sq", { children: [makeNode("var", { name: vars[i] })] })],
    });
  }

  const cands = [result.best, ...result.front.slice(0, 12), energySeed];
  let bestNode = energySeed;
  let bestEv = evalRatio(energySeed);

  const lossFn = (cand: SpearNode): number => {
    const ev = evalRatio(cand);
    return ev.valid ? ev.ratio : Infinity;
  };
  for (const cand of cands) {
    try {
      const ref = refineConstants(simplify(cand), lossFn, 40);
      const ev = evalRatio(ref.node);
      if (
        ev.valid &&
        (!bestEv.valid ||
          ev.ratio < bestEv.ratio - 1e-12 ||
          (Math.abs(ev.ratio - bestEv.ratio) <= 1e-12 && estimateCost(ref.node) < estimateCost(bestNode)))
      ) {
        bestNode = simplify(ref.node);
        bestEv = ev;
      }
    } catch {
      continue;
    }
  }

  const varsUsed = uniqueVars(bestNode);
  return {
    formula: nodeToString(bestNode),
    node: bestNode,
    conservationRatio: bestEv.ratio,
    perTrajectoryStd: bestEv.perStd,
    acrossTrajectoryStd: bestEv.acrossStd,
    varsUsed,
    misraC: toMisraC(bestNode, "spear_invariant", `const float ${varsUsed.join(", const float ")}`),
    wasmBytes: toWasmBytes(bestNode),
    durationMs: Date.now() - t0,
  };
}
