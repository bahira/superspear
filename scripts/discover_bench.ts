// Headless discover benchmark: run the grounded loop on fixed seeds and print
// one comparable score line per seed plus a summary.
// usage: npx tsx scripts/discover_bench.ts [--seeds 5] [--budget 500] [--deadline 45000]
import { runGroundedLoop } from "../src/lib/spear/loop.js";

const arg = (name: string, dflt: number) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? Number(process.argv[i + 1]) : dflt;
};

const seeds = arg("seeds", 5);
const budget = arg("budget", 500);
const deadlineMs = arg("deadline", 45000);

let sumLevels = 0;
let sumBreak = 0;
let sumBeat = 0;
let maxLevel = 0;

async function main() {
  const t0 = performance.now();
  for (let s = 1; s <= seeds; s++) {
    const p = await runGroundedLoop({ seed: 1000 + s, budget, deadlineMs, persist: false } as never);
    const t = p.totals;
    sumLevels += t.sumLevels;
    sumBreak += t.breakthroughs;
    sumBeat += t.tasksBeatingBaseline;
    maxLevel = Math.max(maxLevel, t.maxLevel);
    console.log(
      `seed ${1000 + s}: sumLevels=${t.sumLevels} maxLevel=${t.maxLevel} beats=${t.tasksBeatingBaseline} breakthroughs=${t.breakthroughs} evals=${t.evaluations} iters=${p.iterationsUsed} status=${p.status}`,
    );
  }
  const dt = (performance.now() - t0) / 1000;
  console.log(
    `SUMMARY seeds=${seeds} budget=${budget}: sumLevels=${sumLevels} avg=${(sumLevels / seeds).toFixed(1)} maxLevel=${maxLevel} beats=${sumBeat} breakthroughs=${sumBreak} time=${dt.toFixed(1)}s`,
  );
}

main();
