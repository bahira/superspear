// Multi-seed benchmark harness.
//
// Every solve-rate claim in this repo is today a single best-of-seeds run: one
// lucky seed becomes "the" number. This script reuses the real entry point
// (runGroundedLoop) once per seed over the same task subset and reports, per
// task, the distribution across seeds: median MSE, mean±std of log10(MSE) and
// the success rate against an exact-hit threshold.
//
// Data is shared across seeds by construction: each task's dataset is built on
// its own stream keyed by (tag ^ DATASET_SEED) in math-utils, so the only thing
// that changes between seeds is the search. The seed is passed explicitly.
//
// Usage:
//   npx tsx scripts/bench-multiseed.ts
//   npx tsx scripts/bench-multiseed.ts --tasks=silu,sigmoid,mish --seeds=2 --budget=60
//   npx tsx scripts/bench-multiseed.ts --seeds=1,7,42 --threshold=1e-8
//
// --seeds accepts a count ("5" -> seeds 1..5) or an explicit list ("1,7,42").
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { runGroundedLoop } from "../src/lib/spear/loop";
import { resetDatasetStream } from "../src/lib/spear/math-utils";

// Cheap single-variable activation tasks: the whole point is many runs, so the
// default subset is the one that costs least per run.
const DEFAULT_TASKS = ["silu", "sigmoid", "mish", "gelu", "tanh_sat"];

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

function parseSeeds(raw: string | undefined): number[] {
  if (!raw) return [1, 2, 3, 4, 5];
  if (raw.includes(",")) {
    const list = raw.split(",").map(Number).filter((n) => Number.isFinite(n));
    if (list.length > 0) return list;
  }
  const n = Math.max(1, Math.floor(Number(raw)));
  return Array.from({ length: n }, (_, i) => i + 1);
}

function median(xs: number[]): number {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function meanStd(xs: number[]): { mean: number; std: number } {
  if (xs.length === 0) return { mean: NaN, std: NaN };
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  if (xs.length < 2) return { mean, std: 0 };
  const variance = xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (xs.length - 1);
  return { mean, std: Math.sqrt(variance) };
}

const fmt = (m: number): string => (Number.isFinite(m) ? (m === 0 ? "0" : m.toExponential(2)) : "—");
const fmtLog = (m: number): string => (Number.isFinite(m) ? m.toFixed(2) : "—");

interface Run {
  seed: number;
  mse: number;
  hit: boolean;
}

interface Row {
  id: string;
  dir: "min" | "max";
  median: number;
  meanLog: number;
  stdLog: number;
  logN: number;
  hits: number;
  runs: Run[];
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  const tasks = (opts.tasks ? opts.tasks.split(",") : DEFAULT_TASKS).map((s) => s.trim()).filter(Boolean);
  const seeds = parseSeeds(opts.seeds);
  const budget = Math.max(30, Math.floor(Number(opts.budget ?? 120)));
  const threshold = Number(opts.threshold ?? 1e-8);
  // #64 ablations: cold start drops the exact-law/bootstrap seeds; a dataset
  // seed re-draws the data every task was built from (DATASET_SEED is fixed by
  // default, so all search seeds train on the same noise).
  if (opts["cold-start"] === "true") process.env.SPEAR_COLD_START = "1";
  else delete process.env.SPEAR_COLD_START;
  const datasetSeed = opts["dataset-seed"] !== undefined ? Number(opts["dataset-seed"]) : undefined;

  const results = new Map<string, Run[]>(tasks.map((t) => [t, []]));
  const directions = new Map<string, "min" | "max">();

  const t0 = performance.now();
  for (const seed of seeds) {
    // The loop builds tasks through buildTasks(), which reads SPEAR_TASKS at
    // call time, so the subset is selected exactly like run-farm does it.
    process.env.SPEAR_TASKS = tasks.join(",");
    if (datasetSeed !== undefined) resetDatasetStream(datasetSeed);
    const progress = await runGroundedLoop({
      seed,
      budget,
      deadlineMs: 45_000,
      ...(opts.islands !== undefined ? { islands: Number(opts.islands) } : {}),
      ...(opts["cost-objective"] === "true" ? { costObjective: true } : {}),
    });
    for (const id of tasks) {
      const snap = progress.tasks.find((t) => t.taskId === id);
      if (snap) directions.set(id, snap.metricDirection);
      const mse = snap?.best?.metric ?? NaN;
      // exact hit is an MSE notion: only scored for min-direction tasks
      const hit = Number.isFinite(mse) && snap?.metricDirection === "min" && mse <= threshold;
      results.get(id)!.push({ seed, mse, hit });
      const shown = Number.isFinite(mse) ? mse.toExponential(2) : "—";
      console.log(`  [${id.padEnd(16)}] seed ${String(seed).padStart(3)}  mse=${shown.padStart(10)}  ${hit ? "HIT" : ""}`);
    }
    console.log(`  seed ${seed} done in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  }
  const wall = (performance.now() - t0) / 1000;

  const rows: Row[] = tasks.map((id) => {
    const runs = results.get(id)!;
    const finite = runs.map((r) => r.mse).filter((m) => Number.isFinite(m));
    // MSE = 0 is a perfect hit but has no log; keep it in median/success, drop it from log stats.
    const logs = finite.filter((m) => m > 0).map((m) => Math.log10(m));
    const { mean, std } = meanStd(logs);
    return {
      id,
      dir: directions.get(id) ?? "min",
      median: median(finite),
      meanLog: mean,
      stdLog: std,
      logN: logs.length,
      hits: runs.filter((r) => r.hit).length,
      runs,
    };
  });

  const stamp = new Date().toISOString().replace(/[:.]/g, "-").replace("T", "_").slice(0, 19);
  const reportPath = join(import.meta.dirname ?? ".", "..", "REPORTS", `multiseed-${stamp}.md`);

  const L: string[] = [];
  L.push(`# Multi-seed benchmark — ${stamp}`);
  L.push("");
  L.push(`- tasks: ${tasks.map((t) => `\`${t}\``).join(", ")}`);
  L.push(`- seeds: ${seeds.join(", ")}`);
  L.push(`- budget: ${budget} iterations per seed (shared across the subset by the loop's UCB allocator)`);
  L.push(`- exact-hit threshold: MSE ≤ ${threshold.toExponential(0)}`);
  L.push(`- data: ${datasetSeed !== undefined ? `DATASET_SEED=${datasetSeed} (re-drawn)` : "fixed DATASET_SEED (every seed trains on the same dataset)"}`);
  L.push(`- cold start (no exact-law/bootstrap seeds): ${process.env.SPEAR_COLD_START === "1" ? "yes" : "no"}`);
  L.push(`- islands: ${opts.islands ?? 1} | cost objective: ${opts["cost-objective"] === "true" ? "on" : "off"}`);
  L.push(`- wall clock: ${wall.toFixed(1)} s`);
  L.push("");
  L.push("`mean ± std` are over log10(MSE) across seeds (sample std). Success = seeds that reached the threshold.");
  L.push("");
  L.push("| task | dir | median MSE | mean log10(MSE) | std log10(MSE) | success |");
  L.push("|---|---|---|---|---|---|");
  for (const r of rows) {
    const logCell = r.logN > 0 ? `${fmtLog(r.meanLog)} ± ${fmtLog(r.stdLog)}` : "—";
    L.push(`| \`${r.id}\` | ${r.dir} | ${fmt(r.median)} | ${logCell} | ${r.hits}/${r.runs.length} (${((100 * r.hits) / r.runs.length).toFixed(0)}%) |`);
  }
  L.push("");
  L.push("## Per-seed detail");
  L.push("");
  L.push("| task | seed | best MSE | hit |");
  L.push("|---|---|---|---|");
  for (const r of rows) {
    for (const run of r.runs) L.push(`| \`${r.id}\` | ${run.seed} | ${fmt(run.mse)} | ${run.hit ? "✓" : ""} |`);
  }
  L.push("");
  L.push("> Caveat: the loop's UCB allocator shares one budget across the subset, so a task's number");
  L.push("> depends on the other tasks in the run. Keep the subset fixed when comparing across seeds.");
  if (rows.some((r) => r.dir === "max")) {
    L.push("> `max`-direction tasks (e.g. percentages) are reported but never counted as an MSE exact hit.");
  }
  L.push("");

  mkdirSync(join(import.meta.dirname ?? ".", "..", "REPORTS"), { recursive: true });
  writeFileSync(reportPath, L.join("\n"));

  console.log("");
  console.log("task               dir   median MSE    mean±std log10(MSE)   success");
  console.log("-".repeat(78));
  for (const r of rows) {
    const logCell = r.logN > 0 ? `${fmtLog(r.meanLog)} ± ${fmtLog(r.stdLog)}` : "—";
    console.log(
      `${r.id.padEnd(18)} ${r.dir.padEnd(4)}  ${fmt(r.median).padStart(10)}   ${logCell.padStart(18)}   ${r.hits}/${r.runs.length}`,
    );
  }
  console.log(`\nreport: ${reportPath}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
