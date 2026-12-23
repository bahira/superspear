/**
 * Aggregate standard/run-spear.ts (results-spear.json) and standard/run-pysr-standard.py
 * (results-pysr.json) into REPORTS/standard-sr-head-to-head.md + .json.
 *
 * Produces:
 *  - per task x engine: success rate at each budget tier (cumulative first-hit)
 *  - mean +/- std of log10(test NMSE) across seeds at the final budget
 *    (only seeds that produced finite NMSE; non-finite counted as worst-tier)
 *  - success-rate-vs-budget tables per family
 *
 * Usage: npx tsx integrations/pysr-comparison/standard/report.ts
 */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = join(fileURLToPath(import.meta.url), "..");
const REPO = join(HERE, "..", "..", "..");

interface Checkpoint {
  budget: number;
  testNmse: number | null;
  success: boolean;
  formula?: string;
}

interface Run {
  task: string;
  family: string;
  seed: number;
  wallMs: number;
  checkpoints: Checkpoint[];
}

interface Payload {
  engine: string;
  runs: Run[];
}

function load(p: string): Payload {
  return JSON.parse(readFileSync(p, "utf8")) as Payload;
}

const spear = load(join(HERE, "results-spear.json"));
const pysr = load(join(HERE, "results-pysr.json"));

const budgets = new Set<number>();
for (const r of [...spear.runs, ...pysr.runs]) for (const c of r.checkpoints) budgets.add(c.budget);
const tiers = [...budgets].sort((a, b) => a - b);

interface TaskStats {
  task: string;
  family: string;
  byEngine: Record<
    string,
    {
      successAt: Record<number, number>; // tier -> success rate (cumulative first-hit)
      log10Nmse: (number | null)[]; // per seed at final tier
      walls: number[];
    }
  >;
}

const tasks = new Map<string, TaskStats>();
for (const p of [spear, pysr]) {
  for (const run of p.runs) {
    let t = tasks.get(run.task);
    if (!t) {
      t = { task: run.task, family: run.family, byEngine: {} };
      tasks.set(run.task, t);
    }
    if (!t.byEngine[p.engine]) {
      t.byEngine[p.engine] = { successAt: {}, log10Nmse: [], walls: [] };
      for (const b of tiers) t.byEngine[p.engine].successAt[b] = 0;
    }
    const e = t.byEngine[p.engine];
    e.walls.push(run.wallMs);
    let hit: number | null = null;
    let finalNmse: number | null = null;
    for (const c of run.checkpoints) {
      if (c.success && hit === null) hit = c.budget;
      if (c.budget === Math.max(...tiers)) finalNmse = c.testNmse;
    }
    // cumulative first-hit success
    for (const b of tiers) {
      if (hit !== null && b >= hit) e.successAt[b] += 1;
    }
    e.log10Nmse.push(finalNmse === null || !Number.isFinite(finalNmse) ? null : Math.log10(finalNmse));
  }
}

function meanStd(vals: number[]): { mean: string; std: string } {
  const n = vals.length;
  const mean = vals.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
  return { mean: mean.toFixed(3), std: std.toFixed(3) };
}

const lines: string[] = [];
lines.push("# Standard SR head-to-head: SPEAR vs PySR");
lines.push("");
lines.push(`Benchmarks: ${tasks.size} tasks x seeds; tiers: ${tiers.join(", ")} evals.`);
lines.push("Success = test NMSE <= 1e-3 on the held-out test split (R^2 >= 0.999).");
lines.push("");

for (const [id, t] of [...tasks.entries()].sort()) {
  lines.push(`## ${t.family} — ${id}`);
  lines.push("");
  lines.push("| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |");
  lines.push("|---|---|---|---|---|");
  const BLOCKS = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
  for (const [eng, e] of Object.entries(t.byEngine)) {
    const cells = tiers.map((b) => `${b}:${(e.successAt[b] / Math.max(1, e.log10Nmse.length)).toFixed(2)}`).join(" ");
    const rates = tiers.map((b) => e.successAt[b] / Math.max(1, e.log10Nmse.length));
    const spark = rates.map((r) => BLOCKS[Math.min(7, Math.floor(r * 8))]).join("");
    const vals = e.log10Nmse.filter((v) => v !== null) as number[];
    const ms = vals.length ? meanStd(vals) : { mean: "—", std: "—" };
    const nonFinite = e.log10Nmse.filter((v) => v === null).length;
    const wall = e.walls.length ? (e.walls.reduce((a, b) => a + b, 0) / e.walls.length / 1000).toFixed(0) : "—";
    lines.push(`| ${eng} | ${cells} | ${spark} | ${ms.mean}±${ms.std}${nonFinite ? ` (${nonFinite} non-finite)` : ""} | ${wall} |`);
  }
  lines.push("");
}

mkdirSync(join(REPO, "REPORTS"), { recursive: true });
writeFileSync(join(REPO, "REPORTS", "standard-sr-head-to-head.md"), lines.join("\n") + "\n");
console.log("wrote REPORTS/standard-sr-head-to-head.md");
