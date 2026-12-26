import { performance } from "node:perf_hooks";
import { setUniformSource } from "./math-utils";
import {
  canonicalKey,
  estimateCost,
  rand,
  randInt,
  mutatePolish,
  mutateStructure,
  prune,
  crossover,
  collectVarNames,
  evaluateNode,
  mutate,
  nodeToString,
  nonDominatedSort,
  randomTree,
  setSeed,
  simplify,
  toC,
  toPython,
  toMisraC,
  tournamentSelect,
  serializeNode,
  type SerializedNode,
  type SpearNode,
} from "./engine";
import { buildTasks, taskOpProfile, type TaskBaseline, type TaskDef } from "./benchmarks";
import { toWasmBytes } from "./wasm";

export interface LoopFrontEntry {
  formula: string;
  metric: number;
  size: number;
  level: number;
}

export interface LoopTaskSnapshot {
  taskId: string;
  family: string;
  title: string;
  subtitle: string;
  groundTruth: string;
  metricLabel: string;
  metricDirection: "min" | "max";
  iterations: number;
  evals: number;
  cacheHits: number;
  stagnation: number;
  priority: number;
  history: { i: number; metric: number; size: number }[];
  paretoFront: LoopFrontEntry[];
  best: LoopFrontEntry | null;
  /** honest generalisation score of `best` (held-out split); null if unavailable */
  holdout: number | null;
  secondary: number | null;
  python: string | null;
  c: string | null;
  /** MISRA-C:2012 strict export of the discovered law */
  c99: string | null;
  /** serialized AST of the champion — enables cross-task bootstrap seeding */
  tree: SerializedNode | null;
  /**
   * Cheapest VALIDATED form (level >= 2): the deployment-grade "fast" variant.
   * Graphics / LLM hot loops accept looser accuracy for big speed wins, so the
   * ledger keeps one form per operating point instead of a single champion.
   */
  fast: { formula: string; metric: number; level: number; formulaCost: number } | null;
  fastTree: SerializedNode | null;
  /** base64-encoded WebAssembly binary of the discovered law */
  wasm: string | null;
  chart: { x: number; target: number; predicted: number }[] | null;
  ops: { total: number; transcendental: number } | null;
  verifyNote: string | null;
  speed: {
    formulaCost: number;
    exactCost: number;
    estimatedSpeedup: number;
    ops: number;
    transcendental: number;
    elements: number;
    /** vs the iterative solver practitioners would run instead */
    vsIterative?: { label: string; speedup: number };
  } | null;
  baselines: (TaskBaseline & { beaten: boolean; ratio: number | null })[];
  bestBaselineName: string | null;
  milestonesHit: string[];
}

export interface LoopBreakthrough {
  iteration: number;
  taskId: string;
  taskTitle: string;
  level: number;
  kind: "first_valid" | "improvement" | "beats_baseline" | "milestone";
  label: string;
  formula: string;
  metric: number;
  deltaPct: number | null;
  note?: string;
}

export interface LoopProgress {
  status: "running" | "completed" | "stopped_budget" | "stopped_time";
  seed: number;
  budget: number;
  iterationsUsed: number;
  elapsedMs: number;
  deadlineMs: number;
  tasks: LoopTaskSnapshot[];
  breakthroughs: LoopBreakthrough[];
  totals: {
    breakthroughs: number;
    maxLevel: number;
    sumLevels: number;
    tasksBeatingBaseline: number;
    evaluations: number;
    cacheHits: number;
  };
}

interface TaskRuntime {
  def: TaskDef;
  population: SpearNode[];
  cache: Map<string, { metric: number; secondary?: number; violation?: number; node: SpearNode }>;
  /** UCB bandits over child-producing operators (heritage / exploration zones) */
  banditH: OperatorBandit;
  banditE: OperatorBandit;
  /** autosteer: UCB bandit over polish magnitudes (arbre: 0.05..1.0) */
  banditMag: OperatorBandit;
  iterations: number;
  evals: number;
  cacheHits: number;
  stagnation: number;
  priority: number;
  bestNode: SpearNode | null;
  bestMetric: number;
  bestSecondary: number | undefined;
  bestLevel: number;
  milestonesHit: Set<string>;
  baselineBeaten: boolean;
  recentMetrics: number[];
  warmedUp: boolean;
  history: { i: number; metric: number; size: number }[];
  frontRaw: { node: SpearNode; metric: number; size: number }[];
  /** Cost-sorted archive of validated forms — the fast-slot candidates. The
   *  metric-elite front evicts cheap-but-less-precise shapes, so validated
   *  forms are collected across the whole population each generation. */
  fastArchive: { node: SpearNode; metric: number; cost: number; key: string; deploy: boolean }[];
}

const POP = 72;
/** Autosteer (opt-in via SPEAR_AUTOSTEER=1): the polish magnitude and the refine
 *  cadence adapt from measured rewards instead of fixed constants. Off by default
 *  so the published behaviour is unchanged. */
const AUTOSTEER = process.env.SPEAR_AUTOSTEER === "1";
const POLISH_MAGS = ["0.05", "0.12", "0.3", "1.0"];
/** Population B (héritage) size — first half of the flat population array. */
const HERITAGE = POP >> 1;
const REFINE_EVERY = Number(process.env.SPEAR_REFINE_EVERY ?? 4);
const STAGNATION_LIMIT = 18;
const UCB_C = 0.9;
const RELATIVE_IMPROVE = 0.04;
/** A↔B migration cadence (per-task generations) and how many swap each time. */
const MIGRATE_EVERY = 8;
const MIGRATE_K = 3;
/** Validated-form archive cap (fast-slot candidates), kept cost-sorted. */
const FAST_ARCHIVE_MAX = 12;

function directionSign(t: TaskDef): number {
  return t.metricDirection === "min" ? -1 : 1;
}

function fitnessOf(t: TaskDef, metric: number): number {
  if (!Number.isFinite(metric)) return -Infinity;
  return directionSign(t) * metric;
}

function levelOf(t: TaskDef, metric: number): number {
  let lvl = 0;
  for (const m of t.milestones) if (Number.isFinite(metric) && m.test(metric)) lvl = Math.max(lvl, m.level);
  return lvl;
}

const PARSIMONY_BASE = 0.0014;

/**
 * UCB1 bandit over the child-producing operators of one task. Rewards are
 * signed relative improvements vs the parent (clipped to ±1); the child's
 * evaluation is paid at breeding time through the memo, so the next
 * generation's pass becomes a cache hit — near-zero extra evals.
 */
class OperatorBandit {
  private s: Map<string, { n: number; v: number }> = new Map();
  constructor(public readonly arms: string[]) {
    for (const a of arms) this.s.set(a, { n: 0, v: 0 });
  }
  pick(): string {
    const arr = [...this.s.entries()];
    const untried = arr.find(([, x]) => x.n === 0);
    if (untried) return untried[0];
    const tot = arr.reduce((acc, [, x]) => acc + x.n, 0);
    let best = this.arms[0];
    let bestScore = -Infinity;
    for (const [a, x] of arr) {
      const score = x.v / x.n + UCB_C * Math.sqrt(Math.log(tot) / x.n);
      if (score > bestScore) { bestScore = score; best = a; }
    }
    return best;
  }
  report(arm: string, reward: number): void {
    const x = this.s.get(arm)!;
    x.n++;
    x.v += Math.max(-1, Math.min(1, reward));
  }
}

function parsimony(iterationsUsed: number, budget: number): number {
  const progress = Math.min(1, iterationsUsed / budget);
  // Early budget: explore freely. Late budget: push toward compact, deployable formulas.
  return PARSIMONY_BASE * (0.3 + progress * progress * 2.5);
}

interface ShapedEval {
  /** un-penalised metric of the *reportable* node */
  metric: number;
  secondary?: number;
  /** self-contained formula whose metric is `metric` (affine-wrapped if the task uses linear scaling) */
  node: SpearNode;
  /** OOD constraint violation (undefined when the task has no probe) */
  violation?: number;
}

function scored(rt: TaskRuntime, node: SpearNode): ShapedEval {
  const r = rt.def.evaluateScored ? rt.def.evaluateScored(node) : rt.def.evaluate(node);
  const shaped: SpearNode = "node" in r ? (r as { node: SpearNode }).node : node;
  return { metric: r.metric, secondary: r.secondary, node: shaped };
}

/**
 * Selection fitness only. Parsimony pressure biases the search toward compact
 * formulas but never alters the number that gets reported to the user.
 */
function selectFitness(rt: TaskRuntime, raw: number, size: number, iterationsUsed: number, budget: number): number {
  if (!Number.isFinite(raw)) return -Infinity;
  const penalty = 1 + parsimony(iterationsUsed, budget) * Math.min(80, size);
  return fitnessOf(rt.def, rt.def.metricDirection === "min" ? raw * penalty : raw / penalty);
}

/**
 * Canonical record score: the TRAIN metric.
 *
 * It must stay the train metric for three reasons, all of which broke when this
 * briefly returned the holdout instead:
 *   • the ledger's 89 existing records are train metrics — comparing a fresh
 *     holdout number against a stored train number (run-farm's `better()`)
 *     silently overwrites good champions with worse ones, and vice versa;
 *   • milestones/levels are calibrated on train quantities (the noise floor is
 *     measured on the train set), so a holdout metric would shift every level;
 *   • holdout is a *diagnostic* about generalisation, not the objective — the
 *     search must not be able to select against it or it stops being held out.
 *
 * The honest generalisation number is reported alongside, via `holdoutOf`.
 */
function reportMetric(rt: TaskRuntime, node: SpearNode): { metric: number; secondary?: number } {
  const r = rt.def.evaluate(node);
  return { metric: r.metric, secondary: r.secondary };
}

/** Generalisation diagnostic for the reported champion (never a selection signal). */
function holdoutOf(rt: TaskRuntime, node: SpearNode): number | null {
  if (!rt.def.holdout) return null;
  try {
    const h = rt.def.holdout(node);
    return Number.isFinite(h.metric) ? h.metric : null;
  } catch {
    return null;
  }
}

function cachedEval(rt: TaskRuntime, node: SpearNode): ShapedEval {
  const key = canonicalKey(node);
  const hit = rt.cache.get(key);
  if (hit) {
    rt.cacheHits++;
    // CRITICAL: return the SHAPED node, not the raw one. `metric` belongs to
    // the affine-wrapped formula; handing back the raw AST paired with the
    // wrapped metric is what put un-shaped trees in the ledger's fast slots
    // (a stored `atan(x)` claiming the MSE of `0.351631·atan(x) + 0.5`).
    return { metric: hit.metric, secondary: hit.secondary, violation: hit.violation, node: hit.node };
  }
  const res = scored(rt, node);
  rt.evals++;
  let violation: number | undefined;
  if (Number.isFinite(res.metric)) {
    // OOD probe runs on the SHAPED (affine-wrapped) node — that self-contained
    // formula is what gets reported and deployed, so it is what must survive
    // extrapolation.
    violation = rt.def.ood ? rt.def.ood(res.node) : undefined;
    rt.cache.set(key, { metric: res.metric, secondary: res.secondary, violation, node: res.node });
    if (rt.cache.size > 20000) rt.cache.clear();
  }
  return { metric: res.metric, secondary: res.secondary, node: res.node, violation };
}

function bestBaselineMetric(t: TaskDef): { name: string; metric: number } {
  let bestName = "—";
  let bestMetric = t.metricDirection === "min" ? Infinity : -Infinity;
  for (const b of t.baselines) {
    const better = t.metricDirection === "min" ? b.metric < bestMetric : b.metric > bestMetric;
    if (better) {
      bestMetric = b.metric;
      bestName = b.name;
    }
  }
  return { name: bestName, metric: bestMetric };
}

function breakthroughWorthy(t: TaskDef, prev: number, next: number): boolean {
  if (!Number.isFinite(prev)) return Number.isFinite(next);
  if (!Number.isFinite(next)) return false;
  if (t.metricDirection === "min") {
    if (next >= prev) return false;
    return (prev - next) / Math.abs(prev) >= RELATIVE_IMPROVE;
  }
  if (next <= prev) return false;
  return (next - prev) / Math.abs(prev) >= RELATIVE_IMPROVE;
}

async function yieldToEventLoop(): Promise<void> {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

/**
 * Cost model instead of a wall-clock race: comparing a scalar JS loop against a
 * vectorised tree walk would be dishonest. We count ALU/SFU units instead
 * (exp/erf/tanh are only served by the special-function unit and cost ~20-30
 * units, mul/add/fma cost 1), and verify throughput on a vectorised batch.
 */
function benchmarkSpeed(t: TaskDef, node: SpearNode): LoopTaskSnapshot["speed"] {
  const exactCost = t.exactCost ?? (t.exactRefNode ? estimateCost(t.exactRefNode) : undefined);
  if (!exactCost) return null;
  const profile = taskOpProfile(node);
  const formulaCost = estimateCost(node);
  const n = 100_000;
  const xs = new Float64Array(n);
  // deterministic local sweep: snapshots fire on wall-clock intervals, so this
  // must never touch the shared seeded stream or runs stop being reproducible.
  // every variable of the formula gets the same sweep — enough for throughput.
  for (let i = 0; i < n; i++) xs[i] = -6 + (12 * i) / (n - 1);
  const vars: Record<string, Float64Array> = {};
  for (const name of new Set(collectVarNames(node))) vars[name] = xs;
  const out = evaluateNode(node, vars, n);
  let acc = 0;
  for (let i = 0; i < n; i++) acc += out[i];
  void acc;
  return {
    formulaCost,
    exactCost,
    estimatedSpeedup: exactCost / Math.max(1, formulaCost),
    ops: profile.total,
    transcendental: profile.transcendental,
    elements: n,
    vsIterative: t.iterativeBaseline
      ? { label: t.iterativeBaseline.label, speedup: t.iterativeBaseline.totalCost / Math.max(1, formulaCost) }
      : undefined,
  };
}

function rand01(): number {
  return rand();
}

/** ponytail: try/catch sur l'encodeur WASM récursif — un arbre trop profond ne
 *  doit pas faire planter le run complet. L'AST reste dans le ledger, seul
 *  le binaire wasm est perdu (regénéré au prochain cycle). */
function safeWasm(node: SpearNode): string | null {
  try { return Buffer.from(toWasmBytes(node)).toString("base64"); }
  catch { return null; }
}


function snapshotTask(rt: TaskRuntime, full: boolean): LoopTaskSnapshot {
  const t = rt.def;
  const front: LoopFrontEntry[] = rt.frontRaw
    .map((f) => ({ formula: nodeToString(f.node), metric: f.metric, size: f.size, level: levelOf(t, f.metric) }))
    .sort((a, b) => (t.metricDirection === "min" ? a.metric - b.metric : b.metric - a.metric));
  const best = rt.bestNode
    ? {
        formula: nodeToString(rt.bestNode),
        metric: rt.bestMetric,
        size: rt.bestNode.size,
        level: rt.bestLevel,
      }
    : null;
  const holdout = rt.bestNode ? holdoutOf(rt, rt.bestNode) : null;

  // periodic snapshots stay cheap: codegen + wasm compile + the 100k-element
  // speed bench only run on the final full snapshot
  const speed = full && rt.bestNode ? benchmarkSpeed(t, rt.bestNode) : null;

  // cheapest VALIDATED form (level >= 2) — the "fast" deployment variant,
  // served by the cost-sorted archive: the whole population is screened each
  // generation, so the cheapest validated shape ever bred wins even when the
  // metric-elite front has long evicted it.
  const fastPick: { node: SpearNode; metric: number; deploy: boolean } | null = rt.fastArchive.length > 0
    ? { node: rt.fastArchive[0].node, metric: rt.fastArchive[0].metric, deploy: rt.fastArchive[0].deploy }
    : null;
  const fast = fastPick
    ? { formula: nodeToString(fastPick.node), metric: fastPick.metric, level: Math.max(2, levelOf(t, fastPick.metric)), formulaCost: estimateCost(fastPick.node), deploy: fastPick.deploy || undefined }
    : null;

  return {
    taskId: t.id,
    family: t.family,
    title: t.title,
    subtitle: t.subtitle,
    groundTruth: t.groundTruth,
    metricLabel: t.metricLabel,
    metricDirection: t.metricDirection,
    iterations: rt.iterations,
    evals: rt.evals,
    cacheHits: rt.cacheHits,
    stagnation: rt.stagnation,
    priority: Number(rt.priority.toFixed(4)),
    history: rt.history.slice(-160),
    paretoFront: front.slice(0, 10),
    best,
    holdout,
    secondary: rt.bestSecondary ?? null,
    python: full && rt.bestNode ? toPython(rt.bestNode, `spear_${t.id}`) : null,
    c: full && rt.bestNode ? toC(rt.bestNode, `spear_${t.id}`, t.codeVarDecl) : null,
    c99: full && rt.bestNode
      ? toMisraC(rt.bestNode, `spear_${t.id.replace(/[^a-z0-9_]/gi, "_")}`, `const float32_t ${t.variables.join(", const float32_t ")}`)
      : null,
    wasm: full && rt.bestNode ? safeWasm(rt.bestNode) : null,
    tree: full && rt.bestNode ? serializeNode(rt.bestNode) : null,
    fast,
    fastTree: full && fastPick ? serializeNode(fastPick.node) : null,
    chart: full && rt.bestNode && t.chart ? t.chart(rt.bestNode) : null,
    ops: full && rt.bestNode ? taskOpProfile(rt.bestNode) : null,
    verifyNote: full && rt.bestNode && t.verify ? t.verify(rt.bestNode) : null,
    speed,
    baselines: t.baselines.map((b) => {
      const beaten =
        rt.bestMetric !== undefined && Number.isFinite(rt.bestMetric)
          ? t.metricDirection === "min"
            ? rt.bestMetric < b.metric
            : rt.bestMetric > b.metric
          : false;
      const ratio =
        rt.bestMetric !== undefined && Number.isFinite(rt.bestMetric) && Number.isFinite(b.metric) && b.metric !== 0
          ? b.metric / rt.bestMetric
          : null;
      return { ...b, beaten, ratio };
    }),
    bestBaselineName: bestBaselineMetric(t).name,
    milestonesHit: [...rt.milestonesHit],
  };
}

function snapshot(rts: TaskRuntime[], progress: LoopProgress, full = true): LoopProgress {
  progress.tasks = rts.map((rt) => snapshotTask(rt, full));
  progress.totals = {
    breakthroughs: progress.breakthroughs.length,
    maxLevel: Math.max(0, ...progress.tasks.map((t) => t.best?.level ?? 0)),
    sumLevels: progress.tasks.reduce((s, t) => s + (t.best?.level ?? 0), 0),
    tasksBeatingBaseline: progress.tasks.filter((t) => t.baselines.some((b) => b.beaten)).length,
    evaluations: rts.reduce((s, r) => s + r.evals, 0),
    cacheHits: rts.reduce((s, r) => s + r.cacheHits, 0),
  };
  return progress;
}

export interface GroundedLoopOptions {
  seed?: number;
  budget?: number;
  deadlineMs?: number;
  onProgress?: (p: LoopProgress) => void | Promise<void>;
  /** Island-model migration over the population (#65). 1 = off (default). */
  islands?: number;
  /** Generations between island migrations (default: MIGRATE_EVERY). */
  islandInterval?: number;
  /** Individuals migrated per island (default 2). */
  islandCount?: number;
  /** Add the ALU/SFU cost as a third Pareto objective (#66). Default false. */
  costObjective?: boolean;
}

export async function runGroundedLoop(opts: GroundedLoopOptions = {}): Promise<LoopProgress> {
  const seed = opts.seed ?? Math.floor(Math.random() * 1e9);
  const budget = Math.max(30, Math.min(2000, Math.floor(opts.budget ?? 500)));
  const deadlineMs = Math.max(3000, Math.min(45_000, opts.deadlineMs ?? 18_000));
  // #65/#66 opt-ins: defaults keep the historical dynamics bit-for-bit.
  const islands = Math.max(1, Math.floor(opts.islands ?? 1));
  const islandInterval = Math.max(1, Math.floor(opts.islandInterval ?? 8));
  const islandCount = Math.max(1, Math.floor(opts.islandCount ?? 2));
  const costObjective = opts.costObjective === true;
  setSeed(seed);
  // datasets must be generated from the same seeded stream, otherwise two runs
  // with the same seed would score against different data
  setUniformSource(rand);

  const defs = buildTasks();
  const rts: TaskRuntime[] = defs.map((def, di) => ({
    def,
    population: Array.from({ length: POP }, (_, i) => {
      // Dual population. Slots [0, HERITAGE) = population B (héritage): seeded
      // from the pool — cross-task champions, composite motifs, generic
      // primitives (never the published baselines we compete against) — and
      // bred with local-search pressure only. Slots [HERITAGE, POP) =
      // population A (exploration): pure random trees, aggressive regime.
      if (i < HERITAGE) {
        const pool = def.seedPool ?? [];
        const base = pool.length > 0 ? pool[(di * 3 + i * 7) % pool.length] : undefined;
        return base ? simplify(mutatePolish(base, 0.15)) : simplify(randomTree(def.gpConfig, def.gpConfig.maxDepth));
      }
      return simplify(randomTree(def.gpConfig, def.gpConfig.maxDepth));
    }),
    cache: new Map(),
    banditH: new OperatorBandit(["polish", "cross"]),
    banditE: new OperatorBandit(["cross", "mutate", "cross+mutate"]),
    banditMag: new OperatorBandit(POLISH_MAGS),
    iterations: 0,
    evals: 0,
    cacheHits: 0,
    stagnation: 0,
    priority: 1,
    bestNode: null,
    bestMetric: def.metricDirection === "min" ? Infinity : -Infinity,
    bestSecondary: undefined,
    bestLevel: 0,
    milestonesHit: new Set<string>(),
    baselineBeaten: false,
    recentMetrics: [],
    warmedUp: false,
    history: [],
    frontRaw: [],
    fastArchive: [],
  }));

  const progress: LoopProgress = {
    status: "running",
    seed,
    budget,
    iterationsUsed: 0,
    elapsedMs: 0,
    deadlineMs,
    tasks: [],
    breakthroughs: [],
    totals: { breakthroughs: 0, maxLevel: 0, sumLevels: 0, tasksBeatingBaseline: 0, evaluations: 0, cacheHits: 0 },
  };

  const t0 = performance.now();
  let lastPersist = 0;
  const totalStepsTaken = () => rts.reduce((s, r) => s + r.iterations, 0);

  while (progress.iterationsUsed < budget) {
    if (performance.now() - t0 > deadlineMs) {
      progress.status = "stopped_time";
      break;
    }

    // ---- UCB-style budget allocation: exploit improving tasks, explore idle ones
    let target = rts[0];
    let bestScore = -Infinity;
    const totalSteps = Math.max(1, totalStepsTaken());
    for (const rt of rts) {
      const recent = rt.recentMetrics.slice(-12);
      let improvement = 0;
      if (recent.length >= 4 && Number.isFinite(recent[0]) && Number.isFinite(recent[recent.length - 1])) {
        const a = Math.abs(recent[0]) || 1;
        improvement = (rt.def.metricDirection === "min" ? recent[0] - recent[recent.length - 1] : recent[recent.length - 1] - recent[0]) / a;
      }
      const explore = UCB_C * Math.sqrt(Math.log(totalSteps + 2) / (rt.iterations + 1));
      const urgency = rt.stagnation > STAGNATION_LIMIT * 0.6 ? 0.5 : rt.stagnation > STAGNATION_LIMIT ? 0.25 : 0;
      const score = Math.max(0, improvement) + explore + urgency;
      rt.priority = score;
      if (score > bestScore) {
        bestScore = score;
        target = rt;
      }
    }

    const rt = target;
    const t = rt.def;

    // ---- multi-start warm-up (once per task): take every seeded shape and run
    // constant refinement on it immediately. A tuned good shape beats a
    // thousand random crossovers, and it costs a fraction of the budget.
    if (!rt.warmedUp) {
      rt.warmedUp = true;
      const pool = t.seedPool ?? [];
      for (const seed of pool) {
        const tuned = t.refine(simplify(seed));
        rt.evals += tuned.evals;
        const ev = cachedEval(rt, tuned.node);
        if (!Number.isFinite(ev.metric)) continue;
        rt.population.push(ev.node);
        const rep = reportMetric(rt, ev.node);
        const better = Number.isFinite(rep.metric) && (
          !Number.isFinite(rt.bestMetric) ||
          (t.metricDirection === "min" ? rep.metric < rt.bestMetric : rep.metric > rt.bestMetric)
        );
        if (better) {
          const prev = rt.bestMetric;
          rt.bestNode = ev.node;
          rt.bestMetric = rep.metric;
          rt.bestSecondary = rep.secondary;
          rt.bestLevel = levelOf(t, rep.metric);
          rt.history.push({ i: rt.iterations, metric: rep.metric, size: ev.node.size });

          const deltaPct = Number.isFinite(prev) && prev !== 0
            ? (t.metricDirection === "min" ? (prev - rep.metric) / Math.abs(prev) : (rep.metric - prev) / Math.abs(prev)) * 100
            : null;
          progress.breakthroughs.push({
            iteration: progress.iterationsUsed + 1,
            taskId: t.id,
            taskTitle: t.title,
            level: rt.bestLevel,
            kind: Number.isFinite(deltaPct as number) ? "improvement" : "first_valid",
            label: Number.isFinite(deltaPct as number)
              ? `Multi-start : ${(deltaPct as number) > 0 ? "+" : ""}${(deltaPct as number).toFixed(1)} % sur ${t.metricLabel}`
              : "Multi-start — première formule valide",
            formula: nodeToString(ev.node),
            metric: rep.metric,
            deltaPct: Number.isFinite(deltaPct as number) ? deltaPct : null,
          });
          // newly reached milestones
          for (const m of t.milestones) {
            if (!m.test(rep.metric) || rt.milestonesHit.has(m.label)) continue;
            rt.milestonesHit.add(m.label);
            progress.breakthroughs.push({
              iteration: progress.iterationsUsed + 1,
              taskId: t.id,
              taskTitle: t.title,
              level: m.level,
              kind: "milestone",
              label: `Jalon atteint : ${m.label}`,
              formula: nodeToString(ev.node),
              metric: rep.metric,
              deltaPct: null,
            });
          }
          // baseline crossings
          if (!rt.baselineBeaten) {
            const bl = bestBaselineMetric(t);
            const beaten = t.metricDirection === "min" ? rep.metric < bl.metric : rep.metric > bl.metric;
            if (beaten) {
              rt.baselineBeaten = true;
              progress.breakthroughs.push({
                iteration: progress.iterationsUsed + 1,
                taskId: t.id,
                taskTitle: t.title,
                level: Math.max(3, rt.bestLevel),
                kind: "beats_baseline",
                label: `Dépasse la meilleure baseline « ${bl.name} »`,
                formula: nodeToString(ev.node),
                metric: rep.metric,
                deltaPct: null,
                note: `${t.metricLabel} : ${t.formatMetric(rep.metric)} vs ${t.formatMetric(bl.metric)}`,
              });
            }
          }
        }
      }
      // trim overflow from the EXPLORATION half only — shift() would eat the
      // heritage seeds sitting at the front of the array
      while (rt.population.length > POP) rt.population.splice(HERITAGE, 1);
    }

    // ---- anti-stagnation: when pinned against the wall, do three things:
    //   (a) polish the elite (fine-grain constant tweaks),
    //   (b) apply a structure mutation to 1/3 of the population,
    //   (c) inject task-specific rational/polynomial forms.
    if (rt.stagnation >= STAGNATION_LIMIT) {
      if (rt.bestNode) {
        const polishPool = [
          mutatePolish(rt.bestNode, 0.05),
          mutatePolish(rt.bestNode, 0.15),
          mutatePolish(rt.bestNode, 0.4),
          mutatePolish(rt.bestNode, 1.0),
        ];
        for (const p of polishPool) rt.population.push(simplify(p));
        while (rt.population.length > POP) rt.population.pop();
      }
      const struct = Math.max(3, Math.floor(POP * 0.25));
      for (let i = 0; i < struct && i < rt.population.length; i++) {
        rt.population[i] = simplify(mutateStructure(rt.population[i], t.gpConfig));
      }
      // Task-specific seed pool: rational / polynomial forms that match the
      // expected shape of the target. Generic GP would take thousands of iters
      // to stumble on these by chance.
      const pool = t.seedPool ?? [];
      if (pool.length > 0) {
        const inject = Math.max(4, Math.floor(POP * 0.25));
        for (let i = 0; i < inject; i++) {
          const seed = pool[i % pool.length];
          rt.population[inject + i] = simplify(mutate(seed, t.gpConfig));
        }
      }
      rt.stagnation = 0;
    }

    // ---- one generation: evaluate → NSGA-II sort → crowding → breed
    const results = rt.population.map((ind) => cachedEval(rt, ind));
    const objs = results.map((r, i) => ({
      fitness: selectFitness(rt, r.metric, rt.population[i].size, progress.iterationsUsed, budget),
      size: rt.population[i].size,
      violation: r.violation,
      ...(costObjective ? { cost: estimateCost(rt.population[i]) } : {}),
    }));
    const ranks = nonDominatedSort(objs);

    // track elite + breakthroughs
    let eliteIdx = 0;
    for (let i = 1; i < objs.length; i++) {
      if (objs[i].fitness > objs[eliteIdx].fitness) eliteIdx = i;
    }
    const eliteNode = results[eliteIdx].node;
    const eliteMetric = reportMetric(rt, eliteNode).metric;
    if (Number.isFinite(eliteMetric)) {
      if (breakthroughWorthy(t, rt.bestMetric, eliteMetric)) {
        const deltaPct =
          Number.isFinite(rt.bestMetric) && rt.bestMetric !== 0
            ? t.metricDirection === "min"
              ? ((rt.bestMetric - eliteMetric) / Math.abs(rt.bestMetric)) * 100
              : ((eliteMetric - rt.bestMetric) / Math.abs(rt.bestMetric)) * 100
            : null;
        rt.bestNode = eliteNode;
        rt.bestMetric = eliteMetric;
        rt.bestSecondary = results[eliteIdx].secondary;
        const lvl = levelOf(t, eliteMetric);
        rt.bestLevel = lvl;
        for (const m of t.milestones) {
          if (m.test(eliteMetric)) rt.milestonesHit.add(m.label);
        }
        rt.history.push({ i: rt.iterations, metric: eliteMetric, size: eliteNode.size });
        progress.breakthroughs.push({
          iteration: progress.iterationsUsed + 1,
          taskId: t.id,
          taskTitle: t.title,
          level: lvl,
          kind: Number.isFinite(deltaPct) ? "improvement" : "first_valid",
          label: Number.isFinite(deltaPct)
            ? `${deltaPct && deltaPct > 0 ? "+" : ""}${deltaPct?.toFixed(1)} % sur ${t.metricLabel}`
            : "Première formule valide",
          formula: nodeToString(eliteNode),
          metric: eliteMetric,
          deltaPct: Number.isFinite(deltaPct) ? deltaPct : null,
        });

        const bl = bestBaselineMetric(t);
        if (!rt.baselineBeaten) {
          const beaten =
            t.metricDirection === "min" ? eliteMetric < bl.metric : eliteMetric > bl.metric;
          if (beaten) {
            rt.baselineBeaten = true;
            progress.breakthroughs.push({
              iteration: progress.iterationsUsed + 1,
              taskId: t.id,
              taskTitle: t.title,
              level: Math.max(3, lvl),
              kind: "beats_baseline",
              label: `Dépasse la meilleure baseline « ${bl.name} »`,
              formula: nodeToString(eliteNode),
              metric: eliteMetric,
              deltaPct: null,
              note: `${t.metricLabel} : ${t.formatMetric(eliteMetric)} vs ${t.formatMetric(bl.metric)}`,
            });
          }
        }
        const reached = t.milestones.filter((m) => m.test(eliteMetric) && !rt.milestonesHit.has(m.label));
        for (const m of reached) {
          rt.milestonesHit.add(m.label);
          progress.breakthroughs.push({
            iteration: progress.iterationsUsed + 1,
            taskId: t.id,
            taskTitle: t.title,
            level: m.level,
            kind: "milestone",
            label: `Jalon atteint : ${m.label}`,
            formula: nodeToString(eliteNode),
            metric: eliteMetric,
            deltaPct: null,
          });
        }
      } else if (rt.bestNode === null) {
        rt.bestNode = eliteNode;
        rt.bestMetric = eliteMetric;
        rt.bestSecondary = results[eliteIdx].secondary;
        rt.bestLevel = levelOf(t, eliteMetric);
        rt.history.push({ i: rt.iterations, metric: eliteMetric, size: eliteNode.size });
        progress.breakthroughs.push({
          iteration: progress.iterationsUsed + 1,
          taskId: t.id,
          taskTitle: t.title,
          level: rt.bestLevel,
          kind: "first_valid",
          label: "Première formule valide",
          formula: nodeToString(eliteNode),
          metric: eliteMetric,
          deltaPct: null,
        });
      }
      rt.recentMetrics.push(eliteMetric);
      if (rt.recentMetrics.length > 40) rt.recentMetrics.shift();
    }

    // stagnation bookkeeping
    const prevBest = rt.recentMetrics.length > 1 ? rt.recentMetrics[rt.recentMetrics.length - 2] : undefined;
    const improvedLast =
      prevBest !== undefined && Number.isFinite(prevBest) && Number.isFinite(eliteMetric)
        ? t.metricDirection === "min"
          ? eliteMetric < prevBest - Math.abs(prevBest) * 1e-6
          : eliteMetric > prevBest + Math.abs(prevBest) * 1e-6
        : false;
    rt.stagnation = improvedLast ? 0 : rt.stagnation + 1;

    // Pareto front snapshot (rank 0 of the current population, de-duplicated)
    const seen = new Set<string>();
    rt.frontRaw = [];
    for (let i = 0; i < rt.population.length && rt.frontRaw.length < 12; i++) {
      if (ranks[i] !== 0 || !Number.isFinite(results[i].metric)) continue;
      const key = canonicalKey(rt.population[i]);
      if (seen.has(key)) continue;
      seen.add(key);
      // store the SHAPED node from the evaluation: `results[i].metric` is the
      // metric of that shaped formula, so the front must carry it — otherwise
      // the fast slot ships a raw AST labelled with someone else's error.
      const shaped = results[i].node;
      rt.frontRaw.push({ node: shaped, metric: results[i].metric, size: shaped.size });
    }

    // fast-archive maintenance: admit validated forms cheaper than the worst
    // resident. Level door is free; the R² deployment door costs a full
    // dataset pass, so it only runs for cheap candidates failing the level
    // door while the archive still has room or a costlier resident.
    for (let i = 0; i < rt.population.length; i++) {
      if (!Number.isFinite(results[i].metric)) continue;
      const cost = estimateCost(rt.population[i]);
      const worst = rt.fastArchive.length < FAST_ARCHIVE_MAX
        ? Infinity
        : rt.fastArchive[rt.fastArchive.length - 1].cost;
      if (cost >= worst) continue;
      const lvl = levelOf(t, results[i].metric);
      // store the SHAPED node from the evaluation (same rule as the front
      // snapshot): results[i].metric belongs to that shaped formula — a raw
      // AST labelled with the shaped error ships fast-metric-drift records.
      const shaped = results[i].node;
      const deploy = lvl < 2 && !!t.r2 && t.r2(shaped) >= 0.98;
      if (lvl < 2 && !deploy) continue;
      const key = canonicalKey(shaped);
      if (rt.fastArchive.some((e) => e.key === key)) continue;
      rt.fastArchive.push({ node: shaped, metric: results[i].metric, cost, key, deploy });
      rt.fastArchive.sort((a, b) => a.cost - b.cost);
      if (rt.fastArchive.length > FAST_ARCHIVE_MAX) rt.fastArchive.pop();
    }

    // ---- A↔B migration: every MIGRATE_EVERY generations, exchange elites for
    // laggards across the two regimes. Exploration wins get refined by the
    // heritage regime; heritage shapes re-enter aggressive exploration.
    // eliteIdx is never migrated away — it seeds slot 0 of the next generation.
    if (rt.iterations % MIGRATE_EVERY === MIGRATE_EVERY - 1 && POP - HERITAGE > MIGRATE_K * 2) {
      const fitOrder = (zone: number[]) =>
        zone.filter((i) => i !== eliteIdx).sort((a, b) => objs[b].fitness - objs[a].fitness);
      const herSorted = fitOrder([...Array(HERITAGE).keys()]);
      const expSorted = fitOrder([...Array(POP - HERITAGE).keys()].map((i) => i + HERITAGE));
      for (let k = 0; k < MIGRATE_K; k++) {
        const hiHer = herSorted[k];
        const loExp = expSorted[expSorted.length - 1 - k];
        [rt.population[hiHer], rt.population[loExp]] = [rt.population[loExp], rt.population[hiHer]];
        const hiExp = expSorted[k];
        const loHer = herSorted[herSorted.length - 1 - k];
        [rt.population[hiExp], rt.population[loHer]] = [rt.population[loHer], rt.population[hiExp]];
      }
    }

    // ---- island migration (#65, opt-in): contiguous islands over the
    // population; every islandInterval generations each island's best swap
    // with the next island's worst. Slots never move, so the dual A/B regime
    // keeps its index ranges, and the elite is never migrated.
    if (islands > 1 && rt.iterations % islandInterval === islandInterval - 1) {
      const size = Math.floor(POP / islands);
      const zones: number[][] = [];
      for (let isl = 0; isl < islands; isl++) {
        const start = isl * size;
        const end = isl === islands - 1 ? POP : start + size;
        const zone: number[] = [];
        for (let i = start; i < end; i++) if (i !== eliteIdx) zone.push(i);
        zones.push(zone);
      }
      const ranked = zones.map((zone) => zone.slice().sort((a, b) => objs[b].fitness - objs[a].fitness));
      for (let isl = 0; isl < islands; isl++) {
        const next = (isl + 1) % islands;
        for (let k = 0; k < islandCount && k < ranked[isl].length && k < ranked[next].length; k++) {
          const hi = ranked[isl][k];
          const lo = ranked[next][ranked[next].length - 1 - k];
          [rt.population[hi], rt.population[lo]] = [rt.population[lo], rt.population[hi]];
        }
      }
    }

    // elitist replacement + breeding
    const maxRank = Math.max(...ranks);
    const byFront: number[][] = Array.from({ length: maxRank + 1 }, () => []);
    for (let i = 0; i < ranks.length; i++) byFront[ranks[i]].push(i);
    const survivors: number[] = [];
    for (const front of byFront) {
      if (front.length === 0) continue;
      if (survivors.length + front.length <= POP) {
        survivors.push(...front);
        continue;
      }
      const dist = front.map((i) => ({ i, f: objs[i].fitness, s: objs[i].size }));
      dist.sort((a, b) => a.s - b.s);
      for (const { i } of dist) {
        if (survivors.length >= POP) break;
        survivors.push(i);
      }
      break;
    }
    const parentPool = survivors.length > 0 ? survivors : objs.map((_, i) => i);
    const herPool = parentPool.filter((i) => i < HERITAGE);
    const expPool = parentPool.filter((i) => i >= HERITAGE);
    // keep both regimes breedable even if one side died out of the survivors
    if (herPool.length === 0) for (let i = 0; i < HERITAGE; i++) herPool.push(i);
    if (expPool.length === 0) for (let i = HERITAGE; i < POP; i++) expPool.push(i);
    const next: SpearNode[] = [rt.population[eliteIdx]];
    const dirSign = t.metricDirection === "min" ? 1 : -1;
    while (next.length < POP) {
      const slot = next.length;
      // slot 0 holds the elite; heritage regime fills [1, HERITAGE)
      const heritageSlot = slot < HERITAGE && slot !== 0;
      const pool = heritageSlot ? herPool : expPool;
      const idxA = pool[tournamentSelect(pool.map((i) => objs[i]))];
      const p1 = rt.population[idxA];
      let child: SpearNode;
      let arm: string;
      let magArm: string | null = null;
      if (heritageSlot) {
        // population B — bandit arbitrates polish vs crossover
        arm = rt.banditH.pick();
        if (arm === "polish") {
          if (AUTOSTEER) {
            magArm = rt.banditMag.pick();
            child = mutatePolish(p1, Number(magArm));
          } else {
            child = mutatePolish(p1, [0.05, 0.12, 0.3][randInt(3)]);
          }
        } else {
          child = crossover(p1, rt.population[pool[tournamentSelect(pool.map((i) => objs[i]))]], t.gpConfig.maxDepth);
        }
      } else {
        // population A — bandit arbitrates the aggressive mix
        arm = rt.banditE.pick();
        if (arm === "mutate") {
          child = mutate(p1, t.gpConfig);
        } else {
          child = crossover(p1, rt.population[pool[tournamentSelect(pool.map((i) => objs[i]))]], t.gpConfig.maxDepth);
          if (arm === "cross+mutate") child = mutate(child, t.gpConfig);
        }
      }
      child = simplify(child);
      if (child.depth <= t.gpConfig.maxDepth) {
        // pay the eval now through the memo and credit the operator: signed
        // relative metric move vs its parent, clipped ±1
        const resC = cachedEval(rt, child);
        const resP = cachedEval(rt, p1);
        let reward = -1;
        if (Number.isFinite(resC.metric) && Number.isFinite(resP.metric) && resP.metric !== 0) {
          reward = (dirSign * (resP.metric - resC.metric)) / Math.abs(resP.metric);
        }
        (heritageSlot ? rt.banditH : rt.banditE).report(arm, reward);
        if (magArm !== null) rt.banditMag.report(magArm, reward > 0 ? 1 : -1);
        next.push(child);
      } else {
        next.push(p1);
        (heritageSlot ? rt.banditH : rt.banditE).report(arm, -1); // depth-reject punishes the arm
      }
    }
    rt.population = next;
    rt.iterations++;
    progress.iterationsUsed++;

    // ---- periodic local search on the elite (constants refinement)
    if (rt.iterations % REFINE_EVERY === 0 && rt.bestNode) {
      // 3-stage polish: tune → prune → re-tune. Each restart uses its own
      // eval budget so we don't starve the main loop on refinement.
      const stage1 = t.refine(simplify(rt.bestNode));
      let candidate = stage1;
      if (t.family !== "kv_cache" && stage1.node) {
        const scoreFn = (nd: SpearNode) => cachedEval(rt, nd).metric;
        const prunedRes = prune(candidate.node, scoreFn, 1.02);
        if (prunedRes.removed > 0 && Number.isFinite(prunedRes.score)) {
          const reTuned = t.refine(prunedRes.node);
          if (Number.isFinite(cachedEval(rt, reTuned.node).metric)) candidate = reTuned;
        }
        // one extra polish pass on the pruned form
        for (let step = 0; step < 3; step++) {
          const polished = mutatePolish(candidate.node, [0.02, 0.08, 0.25][step]);
          const res = cachedEval(rt, polished);
          if (Number.isFinite(res.metric)) {
            const prev = cachedEval(rt, candidate.node).metric;
            const better = rt.def.metricDirection === "min" ? res.metric < prev - 1e-9 : res.metric > prev + 1e-9;
            if (better) candidate = { node: polished, evals: 1 };
          }
        }
      }
      if (candidate.node && candidate.evals > 0) {
        rt.evals += candidate.evals;
        cachedEval(rt, candidate.node); // populates the memo (counts evals once)
        const res = reportMetric(rt, candidate.node);
        if (breakthroughWorthy(t, rt.bestMetric, res.metric)) {
          const deltaPct = Number.isFinite(rt.bestMetric) && rt.bestMetric !== 0
            ? t.metricDirection === "min"
              ? ((rt.bestMetric - res.metric) / Math.abs(rt.bestMetric)) * 100
              : ((res.metric - rt.bestMetric) / Math.abs(rt.bestMetric)) * 100
            : null;
          rt.bestNode = candidate.node;
          rt.bestMetric = res.metric;
          rt.bestSecondary = res.secondary;
          rt.bestLevel = levelOf(t, res.metric);
          for (const m of t.milestones) if (m.test(res.metric)) rt.milestonesHit.add(m.label);
          rt.history.push({ i: rt.iterations, metric: res.metric, size: candidate.node.size });
          progress.breakthroughs.push({
            iteration: progress.iterationsUsed,
            taskId: t.id,
            taskTitle: t.title,
            level: rt.bestLevel,
            kind: "improvement",
            label: `Raffinement de constantes : ${deltaPct !== null && Number.isFinite(deltaPct) ? `+${deltaPct.toFixed(1)} %` : "gain"}`,
            formula: nodeToString(candidate.node),
            metric: res.metric,
            deltaPct: Number.isFinite(deltaPct as number) ? deltaPct : null,
          });
          const reached = t.milestones.filter((m) => m.test(res.metric));
          for (const m of reached) {
            progress.breakthroughs.push({
              iteration: progress.iterationsUsed,
              taskId: t.id,
              taskTitle: t.title,
              level: m.level,
              kind: "milestone",
              label: `Jalon atteint : ${m.label}`,
              formula: nodeToString(candidate.node),
              metric: res.metric,
              deltaPct: null,
            });
          }
          const bl = bestBaselineMetric(t);
          if (!rt.baselineBeaten) {
            const beaten = t.metricDirection === "min" ? res.metric < bl.metric : res.metric > bl.metric;
            if (beaten) {
              rt.baselineBeaten = true;
              progress.breakthroughs.push({
                iteration: progress.iterationsUsed,
                taskId: t.id,
                taskTitle: t.title,
                level: Math.max(3, rt.bestLevel),
                kind: "beats_baseline",
                label: `Dépasse la meilleure baseline « ${bl.name} »`,
                formula: nodeToString(candidate.node),
                metric: res.metric,
                deltaPct: null,
                note: `${t.metricLabel} : ${t.formatMetric(res.metric)} vs ${t.formatMetric(bl.metric)}`,
              });
            }
          }
        }
      }
      progress.iterationsUsed++; // refinement pass consumes budget too
    }

    progress.elapsedMs = performance.now() - t0;

    // periodic yield + persistence so the UI can stream progress (light snapshot)
    if (performance.now() - lastPersist > 500 || progress.iterationsUsed >= budget) {
      lastPersist = performance.now();
      snapshot(rts, progress, false);
      if (opts.onProgress) await opts.onProgress(progress);
      await yieldToEventLoop();
    }
    if (progress.iterationsUsed % 4 === 0) await yieldToEventLoop();
  }

  if (progress.status === "running") progress.status = progress.iterationsUsed >= budget ? "stopped_budget" : "completed";
  progress.elapsedMs = performance.now() - t0;
  snapshot(rts, progress, true);
  if (process.env.SPEAR_BANDIT_DEBUG === "1") {
    for (const rt of rts) {
      const fmt = (b: OperatorBandit): string =>
        b.arms.map((a) => {
          const x = (b as any).s.get(a) as { n: number; v: number };
          return `${a}:${x.n}(${(x.v / Math.max(1, x.n)).toFixed(3)})`;
        }).join(" ");
      if (rt.iterations > 0) console.log(`[bandit] ${rt.def.id.padEnd(20)} H[${fmt(rt.banditH)}]  E[${fmt(rt.banditE)}]`);
    }
  }
  if (opts.onProgress) await opts.onProgress(progress);
  return progress;
}


