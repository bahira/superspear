// Gate for conservative interval bounds (#19): soundness vs exhaustive
// evaluation, and zero false negatives for the pruning decision.
//
// Usage: npx tsx scripts/test-interval-gate.ts
import assert from "node:assert/strict";
import { evalInterval, cannotBeat, contains, type Interval } from "../src/lib/spear/interval";
import { evaluateNode, makeNode, parseNode, collectVarNames, ALL_OPS, type NodeOp, type SpearNode } from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";

// deterministic RNG, independent of the engine's global seed
let state = 0x9e3779b9;
const rnd = (): number => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 4294967296;
};

const range = { x: { lo: -2, hi: 2 }, y: { lo: -1.5, hi: 0.5 } } satisfies Record<string, Interval>;
const G = 41;
const xs = new Float64Array(G);
const ys = new Float64Array(G);
for (let i = 0; i < G; i++) {
  xs[i] = range.x.lo + ((range.x.hi - range.x.lo) * i) / (G - 1);
  ys[i] = range.y.lo + ((range.y.hi - range.y.lo) * i) / (G - 1);
}

const unary = ALL_OPS.filter((op) => ["relu", "abs", "neg", "sq", "sqrt", "cube", "exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf"].includes(op));
const binary = ALL_OPS.filter((op) => ["add", "sub", "mul", "pdiv", "max", "min"].includes(op));

function randomTree(depth: number): SpearNode {
  if (depth === 0 || rnd() < 0.3) {
    return rnd() < 0.7 ? makeNode("var", { name: rnd() < 0.7 ? "x" : "y" }) : makeNode("const", { value: (rnd() - 0.5) * 4 });
  }
  const op: NodeOp = rnd() < 0.35 ? unary[Math.floor(rnd() * unary.length)] : binary[Math.floor(rnd() * binary.length)];
  const kids = op === "relu" || unary.includes(op) ? [randomTree(depth - 1)] : [randomTree(depth - 1), randomTree(depth - 1)];
  return makeNode(op, { children: kids });
}

/** Exhaustive range on the 2-D grid (true min/max of the evaluator). */
function exhaustive(node: SpearNode): Interval | null {
  const vars = { x: xs, y: ys };
  const n = G * G;
  const gx = new Float64Array(n);
  const gy = new Float64Array(n);
  for (let i = 0; i < G; i++) {
    for (let j = 0; j < G; j++) {
      gx[i * G + j] = xs[i];
      gy[i * G + j] = ys[j];
    }
  }
  let vals: Float64Array;
  try {
    vals = evaluateNode(node, { x: gx, y: gy }, n);
  } catch {
    return null;
  }
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return Number.isFinite(lo) ? { lo, hi } : null;
}

let checked = 0;
let unknown = 0;
let rejected = 0;
let pruneable = 0;
for (let t = 0; t < 400; t++) {
  const node = randomTree(5);
  const iv = evalInterval(node, range);
  const truth = exhaustive(node);
  if (truth === null || !Number.isFinite(truth.lo) || !Number.isFinite(truth.hi)) {
    unknown++;
    continue;
  }
  checked++;
  if (iv === null) {
    unknown++;
    continue;
  }
  // soundness: the interval must contain every reachable value
  assert(contains(iv, truth), `unsound interval for tree #${t}: ${JSON.stringify(iv)} vs true ${JSON.stringify(truth)}`);

  // pruning: random incumbent; a rejection must be justified exhaustively
  const best = truth.lo + (truth.hi - truth.lo) * rnd();
  for (const dir of ["min", "max"] as const) {
    pruneable++;
    if (cannotBeat(iv, best, dir)) {
      rejected++;
      const ok = dir === "min" ? truth.lo >= best : truth.hi <= best;
      assert(ok, `FALSE NEGATIVE for tree #${t} (${dir}, best=${best}): iv ${JSON.stringify(iv)} but true ${JSON.stringify(truth)}`);
    }
  }
}

assert(checked >= 300, `expected >=300 checkable random trees, got ${checked}`);
assert(rejected > 0, "the bounds must actually prune something");

// ---- real ledger trees over their task domains ---------------------------
const ledger = loadLedger();
const defs = new Map(buildTasks().map((d) => [d.id, d]));
let real = 0;
for (const [id, e] of Object.entries(ledger)) {
  const tree = (e as { tree?: unknown }).tree;
  const t = defs.get(id);
  if (!tree || !t) continue;
  let node: SpearNode;
  try {
    node = parseNode(tree as never);
  } catch {
    continue;
  }
  const d = t.domain ?? { lo: -1, hi: 1 };
  const names = Array.from(new Set(collectVarNames(node)));
  if (names.length !== 1) continue;
  const vname = names[0];
  const g = new Float64Array(129);
  for (let i = 0; i < 129; i++) g[i] = d.lo + ((d.hi - d.lo) * i) / 128;
  const iv = evalInterval(node, { [vname]: { lo: d.lo, hi: d.hi } });
  let truth: Interval | null;
  try {
    const vals = evaluateNode(node, { [vname]: g }, 129);
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of vals) {
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    truth = Number.isFinite(lo) ? { lo, hi } : null;
  } catch {
    truth = null;
  }
  if (!truth) continue;
  real++;
  if (iv !== null) assert(contains(iv, truth), `unsound interval for ledger kernel ${id}: ${JSON.stringify(iv)} vs ${JSON.stringify(truth)}`);
}

const ratio = pruneable > 0 ? ((100 * rejected) / pruneable).toFixed(1) : "0";
console.log(`interval gate: ${checked} random trees sound | prune decisions ${rejected}/${pruneable} (${ratio}%) with 0 false negatives | ${unknown} unknown (kept) | ${real} ledger kernels contained`);
console.log("PASS: conservative bounds verified against exhaustive evaluation");
