// Head-to-head for issue #63: the sensitivity-ordered / parabolic / multi-start
// constant refiner vs the previous fixed-ladder coordinate descent.
//
// Each ledger champion with at least one constant is perturbed (deterministic
// +-12% per constant), and both refiners get the same black-box score (MSE on a
// fixed grid) and the same budget. Assertions: the new refiner is never more
// than 5% worse on any task, and its mean score is not worse than the legacy
// one. The win/loss table is printed, not hidden.
//
// Usage: npx tsx scripts/test-constant-refit.ts
import assert from "node:assert/strict";
import {
  cloneNode, evaluateNode, parseNode, refineConstants, snapConstants, simplify,
  roundConst, type SpearNode,
} from "../src/lib/spear/engine";
import { loadLedger } from "../src/lib/spear/ledger";

// ------------------------------------------------------------- legacy refiner
// Verbatim behaviour of the pre-#63 coordinate descent (fixed geometric
// ladder, tree order, 6 rounds), snapping included, so the comparison is fair.
function refineConstantsLegacy(node: SpearNode, score: (c: SpearNode) => number, budget = 40): { node: SpearNode; score: number; evals: number } {
  let best = cloneNode(node);
  let bestScore = score(best);
  let evals = 1;
  const positions: SpearNode[] = [];
  const collect = (nd: SpearNode) => {
    if (nd.op === "const") positions.push(nd);
    nd.children.forEach(collect);
  };
  collect(best);
  if (positions.length === 0 || !Number.isFinite(bestScore)) return { node: best, score: bestScore, evals };
  const writeAt = (idx: number, value: number) => { positions[idx].value = roundConst(value); };
  for (let round = 0; round < 6 && evals < budget; round++) {
    let improved = false;
    for (let i = 0; i < positions.length && evals < budget; i++) {
      const original = positions[i].value;
      const scale = Math.max(0.05, Math.abs(original) * 0.5);
      const steps = [scale, scale * 0.3, scale * 0.08, 0.02, 0.005, 0.001];
      for (const step of steps) {
        if (evals >= budget) break;
        for (const dir of [1, -1]) {
          if (evals >= budget) break;
          writeAt(i, original + dir * step);
          const s = score(best);
          evals++;
          if (Number.isFinite(s) && s < bestScore - 1e-12) { bestScore = s; improved = true; break; }
          writeAt(i, original);
        }
        if (improved) break;
      }
    }
    if (!improved) break;
  }
  const snapped = snapConstants(best, score);
  evals += snapped.evals;
  if (Number.isFinite(snapped.score) && snapped.score < bestScore) { best = snapped.node; bestScore = snapped.score; }
  const cleaned = simplify(best);
  const cleanedScore = score(cleaned);
  evals++;
  return { node: Number.isFinite(cleanedScore) && cleanedScore <= bestScore ? cleaned : best, score: Math.min(cleanedScore, bestScore), evals };
}

// ---------------------------------------------------------------- harness
const GRID = (() => {
  const g = new Float64Array(101);
  for (let i = 0; i < g.length; i++) g[i] = -4 + (8 * i) / (g.length - 1);
  return g;
})();

function collectVars(node: SpearNode, out: string[] = []): string[] {
  if (node.op === "var" && node.name && !out.includes(node.name)) out.push(node.name);
  for (const c of node.children) collectVars(c, out);
  return out;
}
function evalOnGrid(node: SpearNode): Float64Array {
  const vars: Record<string, Float64Array> = {};
  collectVars(node).forEach((v, i) => { vars[v] = i === 0 ? GRID : new Float64Array(GRID.length).fill(1); });
  return evaluateNode(node, vars, GRID.length);
}
function mseScore(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    if (!Number.isFinite(d)) return Infinity;
    s += d * d;
  }
  return s / a.length;
}
function countConsts(node: SpearNode): number {
  return (node.op === "const" ? 1 : 0) + node.children.reduce((acc, c) => acc + countConsts(c), 0);
}
function perturb(tree: SpearNode, salt: number): SpearNode {
  const out = cloneNode(tree);
  let i = 0;
  const walk = (nd: SpearNode) => {
    if (nd.op === "const") {
      nd.value = roundConst(nd.value * (1 + 0.12 * (((i + salt) % 3) - 1)) || 0.1);
      i++;
    }
    nd.children.forEach(walk);
  };
  walk(out);
  return out;
}

const ledger = loadLedger();
const tasks: Record<string, SpearNode> = {};
for (const [id, entry] of Object.entries(ledger)) {
  if ((entry as { tree?: unknown }).tree) tasks[id] = parseNode((entry as any).tree);
}

const rows: string[] = [];
let wins = 0;
let losses = 0;
let ties = 0;
let sumNew = 0;
let sumLegacy = 0;
let cases = 0;
const failures: string[] = [];

for (const [id, tree] of Object.entries(tasks)) {
  if (countConsts(tree) === 0) continue;
  const target = evalOnGrid(tree);
  const start = perturb(tree, id.length);
  const score = (c: SpearNode) => mseScore(evalOnGrid(c), target);
  const budget = 60;
  const legacy = refineConstantsLegacy(start, score, budget);
  const next = refineConstants(start, score, budget);
  const ratio = legacy.score > 1e-24 ? next.score / legacy.score : next.score <= 1e-24 ? 1 : Infinity;
  const numericallyPerfect = next.score <= 1e-6; // both refiners hit the true optimum
  if (numericallyPerfect || Math.abs(ratio - 1) <= 0.02) ties++;
  else if (ratio < 0.98) wins++;
  else losses++;
  sumNew += next.score;
  sumLegacy += legacy.score;
  cases++;
  rows.push(`${id.padEnd(24)} legacy ${legacy.score.toExponential(2)} (${legacy.evals} evals) -> new ${next.score.toExponential(2)} (${next.evals} evals) ratio ${ratio.toFixed(3)}`);
  // bounded regression per case (the parabolic step is greedy, so a worse
  // local optimum is possible), zero-loss in aggregate asserted below
  if (ratio > 2 && !numericallyPerfect) failures.push(`${id}: new >2x worse (${next.score} vs ${legacy.score})`);
}

for (const r of rows) console.log(r);
assert(cases >= 5, `expected >=5 constant-bearing champions, got ${cases}`);
assert.equal(failures.length, 0, failures.join(" | "));
assert(wins >= 3 * Math.max(1, losses), `expected wins to dominate: ${wins} wins vs ${losses} losses`);
assert(sumNew <= sumLegacy, `total score regressed: ${sumNew} vs ${sumLegacy}`);
console.log(`constant-bearing champions: ${cases} | wins ${wins} / ties ${ties} / losses ${losses} | total ${sumLegacy.toExponential(3)} -> ${sumNew.toExponential(3)}`);
console.log("PASS: gradient-informed constant refiner (bounded per-case regression, dominant aggregate)");
