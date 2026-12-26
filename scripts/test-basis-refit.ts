// Gate for the piecewise-linear fast-slot refits - hat basis (#13), hinge
// basis (#14), restricted-domain recipe (#15), activation hook (#16).
//
// Usage: npx tsx scripts/test-basis-refit.ts
import assert from "node:assert/strict";
import {
  fitFunction,
  fitClamped,
  fitPiecewiseLinear,
  quantileDomain,
  chooseFitDomain,
  QWEN25_05B_SILU,
  type BasisFit,
} from "../src/lib/spear/basis-refit";
import { evaluateNode, parseNode, collectVarNames, type SpearNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";

const N = 257;
const rmse = (pred: Float64Array, target: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < target.length; i++) s += (pred[i] - target[i]) ** 2;
  return Math.sqrt(s / target.length);
};
const med = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

// ---- mechanics -----------------------------------------------------------
const sinFit = (K: number, basis: "hat" | "hinge") => fitFunction(Math.sin, -Math.PI, Math.PI, K, { basis, samples: N });
const h8 = sinFit(8, "hat");
const h16 = sinFit(16, "hat");
const g8 = sinFit(8, "hinge");
const g16 = sinFit(16, "hinge");
// least squares on nested knots: more knots can only reduce the residual
assert(h16.rmse <= h8.rmse + 1e-6, `hat rmse must shrink with K (${h8.rmse} -> ${h16.rmse})`);
assert(g16.rmse <= g8.rmse + 1e-6, `hinge rmse must shrink with K (${g8.rmse} -> ${g16.rmse})`);
// a constant is recovered exactly by both bases
const flat = fitFunction(() => 0.37, -2, 2, 8, { basis: "hat", samples: N });
assert(flat.rmse < 1e-9, `constant target must be exact, got rmse ${flat.rmse}`);
assert(flat.maxAbs < 1e-9, `constant target must be exact, got maxAbs ${flat.maxAbs}`);
// hinge is the cheap form: fewer ops than the same-K hat
assert(g16.cost < h16.cost, `hinge (${g16.cost}) must be cheaper than hat (${h16.cost})`);

// ---- #16 hook ------------------------------------------------------------
const uniform = new Float64Array(10_001);
for (let i = 0; i < uniform.length; i++) uniform[i] = -1 + (2 * i) / (uniform.length - 1);
const [ulo, uhi] = quantileDomain(uniform, 0.9992);
assert(Math.abs(ulo + 0.9992) < 0.01 && Math.abs(uhi - 0.9992) < 0.01, `uniform quantile domain ${ulo}..${uhi}`);
assert.deepEqual(chooseFitDomain(QWEN25_05B_SILU), [-4.84, 5.32]);
assert.deepEqual(chooseFitDomain(QWEN25_05B_SILU, { lo: -6, hi: 6 }), [-4.84, 5.32]);
assert.deepEqual(chooseFitDomain(QWEN25_05B_SILU, { lo: -2, hi: 2 }), [-2, 2]);

// ---- real ledger ---------------------------------------------------------
const ledger = loadLedger();
const defs = new Map(buildTasks().map((t) => [t.id, t]));
const baseRmse: number[] = [];
const hat8: number[] = [];
const hat16: number[] = [];
const hinge8: number[] = [];
const hinge16: number[] = [];
const massRatio: number[] = [];
let slots = 0;

function fitOf(target: Float64Array, xs: Float64Array, K: number, basis: "hat" | "hinge", varName: string): BasisFit {
  return fitPiecewiseLinear(target, xs, K, { basis, varName });
}

for (const [id, e] of Object.entries(ledger)) {
  const entry = e as { tree?: unknown; fastTree?: unknown };
  if (!entry.tree || !entry.fastTree) continue;
  const t = defs.get(id);
  if (!t) continue;
  const champ = parseNode(entry.tree as never) as SpearNode;
  const fast = parseNode(entry.fastTree as never) as SpearNode;
  const champVars = Array.from(new Set(collectVarNames(champ)));
  if (champVars.length !== 1) continue;
  const vname = champVars[0];
  const lo = t.domain?.lo ?? -1;
  const hi = t.domain?.hi ?? 1;
  const xs = new Float64Array(N);
  for (let i = 0; i < N; i++) xs[i] = lo + ((hi - lo) * i) / (N - 1);
  const vars: Record<string, Float64Array> = { [vname]: xs };
  let cv: Float64Array;
  let fv: Float64Array;
  try {
    cv = evaluateNode(champ, vars, N);
    fv = evaluateNode(fast, vars, N);
  } catch {
    continue; // AST needs a var the task grid does not provide
  }
  if (!Array.from(cv).every(Number.isFinite) || !Array.from(fv).every(Number.isFinite)) continue;
  slots++;
  baseRmse.push(rmse(fv, cv));
  hat8.push(fitOf(cv, xs, 8, "hat", vname).rmse);
  hat16.push(fitOf(cv, xs, 16, "hat", vname).rmse);
  hinge8.push(fitOf(cv, xs, 8, "hinge", vname).rmse);
  hinge16.push(fitOf(cv, xs, 16, "hinge", vname).rmse);

  // #15: fit on the central mass, clamp the tail; error on the mass only
  try {
    const mlo = lo + (hi - lo) * 0.01;
    const mhi = hi - (hi - lo) * 0.01;
    const full = fitFunction((x) => evaluate1(champ, vname, x), lo, hi, 16, { basis: "hinge", samples: N, varName: vname });
    const clamp = fitClamped((x) => evaluate1(champ, vname, x), mlo, mhi, 16, { basis: "hinge", samples: N, varName: vname });
    const massXs = new Float64Array(N);
    for (let i = 0; i < N; i++) massXs[i] = mlo + ((mhi - mlo) * i) / (N - 1);
    const massVars: Record<string, Float64Array> = { [vname]: massXs };
    const target = evaluateNode(champ, massVars, N);
    const errFull = rmse(evaluateNode(full.node, massVars, N), target);
    const errClamp = rmse(evaluateNode(clamp.node, massVars, N), target);
    if (errClamp > 0 && errFull > 1e-6) massRatio.push(errFull / errClamp);
  } catch (err) {
    console.error(`mass fit failed for ${id}: ${(err as Error).message}`);
    throw err;
  }
}

function evaluate1(node: SpearNode, name: string, x: number): number {
  return evaluateNode(node, { [name]: new Float64Array([x]) }, 1)[0];
}

assert(slots >= 50, `expected >=50 single-variable fast slots, got ${slots}`);
assert(med(hinge16) < med(baseRmse), `hinge K=16 (${med(hinge16)}) must beat the 2-param slot (${med(baseRmse)}) on the median`);
assert(med(massRatio) >= 1, `restricted-domain fit must not regress on the mass (median ratio ${med(massRatio)})`);

// #15 reference experiment (the XENO measurement's recipe): same K on a wide
// domain vs a narrow one, error compared on the narrow mass.
const siluTree = (ledger as Record<string, { tree?: unknown }>).silu?.tree;
if (siluTree) {
  const silu = parseNode(siluTree as never) as SpearNode;
  const f = (x: number) => evaluate1(silu, "x", x);
  const wide = fitFunction(f, -6, 6, 8, { basis: "hinge", samples: N });
  const narrow = fitClamped(f, -1, 1, 8, { basis: "hinge", samples: N });
  const massXs = new Float64Array(N);
  for (let i = 0; i < N; i++) massXs[i] = -1 + (2 * i) / (N - 1);
  const mv: Record<string, Float64Array> = { x: massXs };
  const target = evaluateNode(silu, mv, N);
  const eWide = rmse(evaluateNode(wide.node, mv, N), target);
  const eNarrow = rmse(evaluateNode(narrow.node, mv, N), target);
  assert(eNarrow * 5 < eWide, `silu [-1,1]: narrow fit ${eNarrow} must beat wide fit ${eWide} by >=5x`);
  console.log(`  silu [-1,1] vs [-6,6]: RMSE on the mass ${eWide.toExponential(2)} -> ${eNarrow.toExponential(2)} (${(eWide / eNarrow).toFixed(1)}x)`);
}

const f = (v: number) => v.toExponential(2);
console.log(`basis-refit: ${slots} slots`);
console.log(`  median RMSE: 2-param ${f(med(baseRmse))} | hat8 ${f(med(hat8))} | hat16 ${f(med(hat16))} | hinge8 ${f(med(hinge8))} | hinge16 ${f(med(hinge16))}`);
console.log(`  restricted domain: median mass-error ratio full/clamped ${med(massRatio).toFixed(2)}x over ${massRatio.length} slots`);
console.log(`  cost K=16: hat ${h16.cost} ops | hinge ${g16.cost} ops`);
console.log("PASS: basis mechanics, activation hook and the restricted-domain recipe verified");
