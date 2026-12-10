// Farm a batch of tasks across seeds and keep the best formula per task.
//
// Reuses the real entry point (runGroundedLoop) once per seed; the task subset is
// set through SPEAR_TASKS before the loop builds the registry. Writes a markdown
// table and a JSON record next to it. Exploratory only: never touches the ledger.
//
// Usage:
//   npx tsx scripts/farm-batch.ts --tasks=a,b,c --seeds=1,2,3,4 --out=REPORTS/farm-a.md
import { writeFileSync } from "node:fs";
import { runGroundedLoop, type LoopTaskSnapshot } from "../src/lib/spear/loop";

const arg = (name: string, dflt: string): string => {
  const hit = process.argv.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : dflt;
};

const tasks = arg("tasks", "");
if (!tasks) throw new Error("--tasks is required");
const seeds = arg("seeds", "1,2,3,4").split(",").map(Number);
const budget = Number(arg("budget", "1200"));
const out = arg("out", "REPORTS/farm-batch.md");
process.env.SPEAR_TASKS = tasks;

interface Best {
  mse: number;
  formula: string;
  seed: number;
  level: number;
  speedup: number | null;
  milestones: number;
  /** exact AST: the text above rounds constants, the tree does not */
  tree: unknown;
  /** cheapest validated form (level >= 2): the deployable fast slot */
  fast: { formula: string; metric: number; level: number; formulaCost: number } | null;
}

async function main(): Promise<void> {
  const best: Record<string, Best> = {};
  const seedLines: string[] = [];
  for (const seed of seeds) {
    const t0 = Date.now();
    const loop = await runGroundedLoop({ seed, budget, deadlineMs: 45_000 });
    let found = 0;
    for (const snap of loop.tasks as LoopTaskSnapshot[]) {
      if (!snap.best) continue;
      found++;
      const m = snap.best.metric;
      const prev = best[snap.taskId];
      if (!prev || m < prev.mse) {
        best[snap.taskId] = {
          mse: m,
          formula: snap.best.formula,
          seed,
          level: snap.best.level,
          speedup: snap.speed?.estimatedSpeedup ?? null,
          milestones: snap.milestonesHit.length,
          tree: snap.tree,
          fast: snap.fast,
        };
      }
    }
    seedLines.push(`- seed ${seed}: ${found}/${loop.tasks.length} champions, status ${loop.status}, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    console.log(`seed ${seed}: ${found}/${loop.tasks.length} champions (${loop.status})`);
  }

  const ids = tasks.split(",");
  const rows = ids.map((id) => {
    const b = best[id];
    if (!b) return { id, mse: Infinity, formula: "—", seed: 0, level: 0, speedup: null, milestones: 0, tree: null, fast: null };
    return { id, ...b };
  });
  rows.sort((a, b) => a.mse - b.mse);

  const fmt = (m: number): string => (m === 0 ? "0" : Number.isFinite(m) ? m.toExponential(2) : "∞");
  const md = [
    `# Farm batch: ${ids.length} tasks × ${seeds.length} seeds`,
    "",
    ...seedLines,
    "",
    "| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Fast slot (MSE · cost) | Formula |",
    "|---|---|---|---|---|---|---|---|",
    ...rows.map((r) => `| ${r.id} | ${fmt(r.mse)} | ${r.mse <= 1e-8 ? "✅" : ""} | ${r.level} | ${r.speedup ? "×" + r.speedup.toFixed(2) : "—"} | ${r.seed || "—"} | ${r.fast ? `${fmt(r.fast.metric)} · ${r.fast.formulaCost}` : "—"} | \`${r.formula.replace(/\|/g, "\\|")}\` |`),
    "",
  ].join("\n");
  writeFileSync(out, md);
  writeFileSync(out.replace(/\.md$/, ".json"), JSON.stringify({ tasks: ids, seeds, rows }, null, 2));
  console.log(`report: ${out}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
