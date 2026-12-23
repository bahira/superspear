/**
 * SPEAR side of the standard-benchmark head-to-head.
 *
 * Runs the bare SPEAR engine (`evolve`, NSGA-II) once per (benchmark, seed)
 * with a fixed candidate-evaluation budget ladder. The search sees the TRAIN
 * split only; the TEST split is touched only for the checkpoint snapshots that
 * feed the success-rate-vs-budget curves.
 *
 * Native regression scoring: every candidate's raw output is affine-fitted
 * (a*p + b, least squares on train) before MSE is computed, matching SPEAR's
 * `evaluateScored` for regression tasks. No ground-truth seeds, no constant
 * refinement inside the loop: only the GP search is measured.
 *
 * Usage:
 *   npx tsx integrations/pysr-comparison/standard/run-spear.ts
 *   npx tsx integrations/pysr-comparison/standard/run-spear.ts --tasks=nguyen_1 --seeds=1 --budgets=500,1000
 *   npx tsx integrations/pysr-comparison/standard/run-spear.ts --pop=100 --budgets=500,1000,2000,4000,8000,16000
 */
import { performance } from "node:perf_hooks";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  estimateCost,
  evaluateNode,
  evolve,
  fitLinearScaling,
  nodeToString,
  setSeed,
  wrapAffine,
  type GpConfig,
  type NodeOp,
  type SpearNode,
} from "../../../src/lib/spear/engine";
import { SUCCESS_NMSE_THRESHOLD } from "./benchmarks";

const HERE = join(fileURLToPath(import.meta.url), "..");

// Operator vocabulary aligned with the PySR runner (same binary/unary ops).
const OPS: NodeOp[] = ["add", "sub", "mul", "pdiv", "exp", "sin", "cos", "sqrt", "log", "atan"];
const CONST_RANGE: [number, number] = [-6, 6];
const MAX_DEPTH = 5;
const TERMINAL_VAR_PROB = 0.55;
const DEFAULT_SEEDS = [1, 2, 3, 4, 5];
const DEFAULT_BUDGETS = [500, 1000, 2000, 4000, 8000, 16000];

interface ManifestTask {
  id: string;
  family: string;
  name: string;
  variables: string[];
  nTrain: number;
  nTest: number;
  trainFile: string;
  testFile: string;
}

interface Dataset {
  vars: Record<string, Float64Array>;
  y: Float64Array;
  n: number;
  variance: number;
}

interface Best {
  node: SpearNode;
  a: number;
  b: number;
  trainMse: number;
  fitness: number;
}

function parseArgs(argv: string[]): Record<string, string> {
  const opts: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith("--")) continue;
    const eq = a.indexOf("=");
    if (eq >= 0) {
      opts[a.slice(2, eq)] = a.slice(eq + 1);
      continue;
    }
    const next = argv[i + 1];
    if (next && !next.startsWith("--")) {
      opts[a.slice(2)] = next;
      i++;
    } else {
      opts[a.slice(2)] = "true";
    }
  }
  return opts;
}

function numList(raw: string | undefined, fallback: number[]): number[] {
  if (!raw) return fallback;
  const list = raw.split(",").map(Number).filter((n) => Number.isFinite(n));
  return list.length ? list : fallback;
}

function loadCsv(path: string, variables: string[]): Dataset {
  const lines = readFileSync(path, "utf8").trim().split(/\r?\n/);
  const header = lines[0].split(",");
  const n = lines.length - 1;
  const cols: Record<string, Float64Array> = {};
  for (const v of variables) {
    const idx = header.indexOf(v);
    if (idx < 0) throw new Error(`${path}: missing column ${v}`);
    cols[v] = new Float64Array(n);
  }
  const yIdx = header.indexOf("y");
  if (yIdx < 0) throw new Error(`${path}: missing y column`);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const parts = lines[i + 1].split(",").map(Number);
    for (const v of variables) cols[v][i] = parts[header.indexOf(v)];
    y[i] = parts[yIdx];
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += y[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (y[i] - mean) ** 2;
  variance /= n;
  return { vars: cols, y, n, variance };
}

const finiteOrNull = (x: number): number | null => (Number.isFinite(x) ? x : null);

function testMetrics(best: Best, test: Dataset): {
  testMse: number | null;
  testNmse: number | null;
  testR2: number | null;
  success: boolean;
  complexity: number;
  costUnits: number;
  formula: string;
} {
  let wrapped: SpearNode;
  try {
    wrapped = wrapAffine(best.node, best.a, best.b);
  } catch {
    wrapped = best.node;
  }
  let testMse: number | null = null;
  let testNmse: number | null = null;
  try {
    const pred = evaluateNode(wrapped, test.vars, test.n);
    let s = 0;
    let finite = true;
    for (let i = 0; i < test.n; i++) {
      if (!Number.isFinite(pred[i])) {
        finite = false;
        break;
      }
      const d = pred[i] - test.y[i];
      s += d * d;
    }
    if (finite) {
      testMse = s / test.n;
      testNmse = testMse / test.variance;
    }
  } catch {
    /* leave null: formula failed on the test domain */
  }
  return {
    testMse: finiteOrNull(testMse ?? NaN),
    testNmse: finiteOrNull(testNmse ?? NaN),
    testR2: testNmse === null ? null : 1 - testNmse,
    success: testNmse !== null && testNmse <= SUCCESS_NMSE_THRESHOLD,
    complexity: wrapped.size,
    costUnits: estimateCost(wrapped),
    formula: nodeToString(wrapped),
  };
}

interface RunResult {
  task: string;
  family: string;
  seed: number;
  populationSize: number;
  generations: number;
  wallMs: number;
  checkpoints: Array<{
    budget: number;
    evalsActual: number;
    trainMse: number | null;
    testMse: number | null;
    testNmse: number | null;
    testR2: number | null;
    success: boolean;
    complexity: number;
    costUnits: number;
    formula: string;
  }>;
}

function runOne(task: ManifestTask, train: Dataset, test: Dataset, seed: number, pop: number, budgets: number[]): RunResult {
  const maxGen = Math.max(...budgets) / pop;
  if (!Number.isInteger(maxGen)) throw new Error(`budgets must be multiples of population size ${pop}`);
  const snapGens = new Map<number, number>();
  for (const b of budgets) {
    if (!Number.isInteger(b / pop)) throw new Error(`budget ${b} is not a multiple of population size ${pop}`);
    snapGens.set(b / pop, b);
  }

  const cfg: GpConfig & { populationSize: number; generations: number } = {
    variables: task.variables,
    constRange: CONST_RANGE,
    ops: OPS,
    maxDepth: MAX_DEPTH,
    terminalVarProb: TERMINAL_VAR_PROB,
    populationSize: pop,
    generations: maxGen,
  };

  let best: Best | null = null;
  let calls = 0;
  const checkpoints: RunResult["checkpoints"] = [];
  const t0 = performance.now();

  setSeed(seed);
  evolve(cfg, (node) => {
    let fitness = -1e9;
    let trainMse: number | null = null;
    let a = 0;
    let b = 0;
    try {
      const raw = evaluateNode(node, train.vars, train.n);
      let finite = true;
      for (let i = 0; i < train.n; i++) {
        if (!Number.isFinite(raw[i])) {
          finite = false;
          break;
        }
      }
      if (finite) {
        const lin = fitLinearScaling(raw, train.y);
        if (Number.isFinite(lin.a) && Number.isFinite(lin.b)) {
          let s = 0;
          for (let i = 0; i < train.n; i++) {
            const d = lin.a * raw[i] + lin.b - train.y[i];
            s += d * d;
          }
          const m = s / train.n;
          if (Number.isFinite(m)) {
            trainMse = m;
            a = lin.a;
            b = lin.b;
            fitness = -Math.log10(Math.max(m, 1e-300));
            if (!best || fitness > best.fitness) best = { node, a, b, trainMse: m, fitness };
          }
        }
      }
    } catch {
      /* invalid candidate */
    }

    calls++;
    if (calls % pop === 0) {
      const gen = calls / pop;
      const budget = snapGens.get(gen);
      if (budget !== undefined) {
        if (best) {
          const tm = testMetrics(best, test);
          checkpoints.push({
            budget,
            evalsActual: calls,
            trainMse: finiteOrNull(best.trainMse),
            ...tm,
          });
        } else {
          checkpoints.push({
            budget,
            evalsActual: calls,
            trainMse: null,
            testMse: null,
            testNmse: null,
            testR2: null,
            success: false,
            complexity: 0,
            costUnits: 0,
            formula: "(no finite candidate)",
          });
        }
      }
    }
    return { fitness, size: node.size, violation: 0 };
  });
  const wallMs = performance.now() - t0;

  return {
    task: task.id,
    family: task.family,
    seed,
    populationSize: pop,
    generations: maxGen,
    wallMs,
    checkpoints,
  };
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));
  const manifest = JSON.parse(readFileSync(join(HERE, "manifest.json"), "utf8")) as { tasks: ManifestTask[] };
  const wanted = opts.tasks ? new Set(opts.tasks.split(",").map((s) => s.trim())) : null;
  const tasks = manifest.tasks.filter((t) => !wanted || wanted.has(t.id));
  if (tasks.length === 0) throw new Error("no matching tasks");
  const seeds = numList(opts.seeds, DEFAULT_SEEDS);
  const budgets = numList(opts.budgets, DEFAULT_BUDGETS).sort((a, b) => a - b);
  const pop = Math.max(10, Math.floor(Number(opts.pop ?? 100)));
  const outPath = opts.out ? opts.out : join(HERE, "results-spear.json");

  const trainSets = new Map<string, Dataset>();
  const testSets = new Map<string, Dataset>();
  for (const t of tasks) {
    trainSets.set(t.id, loadCsv(join(HERE, t.trainFile), t.variables));
    testSets.set(t.id, loadCsv(join(HERE, t.testFile), t.variables));
  }

  const runs: RunResult[] = [];
  const tAll = performance.now();
  for (const task of tasks) {
    for (const seed of seeds) {
      const run = runOne(task, trainSets.get(task.id)!, testSets.get(task.id)!, seed, pop, budgets);
      runs.push(run);
      const last = run.checkpoints[run.checkpoints.length - 1];
      const nmse = last?.testNmse === null || last?.testNmse === undefined ? "—" : last.testNmse.toExponential(2);
      const nGens = run.generations;
      console.log(
        `${task.id.padEnd(20)} seed ${String(seed).padStart(2)} | final test NMSE=${nmse.padStart(9)}` +
          ` | ${(run.wallMs / 1000).toFixed(1).padStart(6)} s | ${nGens} gens x ${pop}`,
      );
    }
  }
  const wallMs = performance.now() - tAll;

  const payload = {
    engine: "spear",
    createdAt: new Date().toISOString(),
    protocol: {
      metric: "NMSE = MSE / variance(y_test); checkpoints report the best-by-train-MSE candidate found so far",
      successCriterion: `test NMSE <= ${SUCCESS_NMSE_THRESHOLD} (R^2 >= ${1 - SUCCESS_NMSE_THRESHOLD})`,
      budgetUnit: "candidate evaluations (fitness calls; one generation = populationSize evaluations)",
      budgets,
      seeds,
      populationSize: pop,
      generations: Math.max(...budgets) / pop,
      gp: {
        ops: OPS,
        constRange: CONST_RANGE,
        maxDepth: MAX_DEPTH,
        terminalVarProb: TERMINAL_VAR_PROB,
        crossoverRate: 0.8,
        mutationRate: 0.35,
        affineScaling: "per-candidate least-squares a*p+b on train (SPEAR evaluateScored convention)",
        seedPool: false,
        constantRefinementInLoop: false,
      },
      tasks: tasks.map((t) => t.id),
    },
    wallMs: Math.round(wallMs),
    runs,
  };
  mkdirSync(join(outPath, ".."), { recursive: true });
  writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`\nSPEAR: ${runs.length} runs in ${(wallMs / 1000).toFixed(1)} s -> ${outPath}`);
}

main();
