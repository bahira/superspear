// Promote farmed champions into the ledger, re-derived from their exact ASTs.
//
// A farm report stores the exact serialized tree of the best run, but the
// printed formula rounds constants to 6 decimals. The ledger must store what
// actually scores, so this script never copies the report's numbers: it parses
// the tree, re-evaluates it against the live task, and writes the metric,
// level, text and cost derived from that evaluation.
//
// The fast slot is promoted only when its own AST is cheaper than the champion
// and re-scores to a finite metric; otherwise it is dropped and reported.
//
// Usage:
//   npx tsx scripts/promote-farm.ts --from=REPORTS/farm-gems.json --tasks=kv_bytes_token,arrhenius_lnk [--dry]
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { loadLedger, saveLedger, type Ledger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { estimateCost, nodeToString, parseNode, parseFormula, serializeNode } from "../src/lib/spear/engine";
import type { TaskDef } from "../src/lib/spear/tasks/types";

interface FarmRow {
  id: string;
  mse: number;
  formula: string;
  seed: number;
  level: number;
  tree: unknown;
  fast: { formula: string; metric: number; level: number; formulaCost: number } | null;
}

const arg = (name: string, dflt: string): string => {
  const hit = process.argv.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : dflt;
};
const dry = process.argv.includes("--dry");

function levelOf(t: TaskDef, metric: number): number {
  let lvl = 0;
  for (const m of t.milestones) if (Number.isFinite(metric) && m.test(metric)) lvl = Math.max(lvl, m.level);
  return lvl;
}

function main(): void {
  const from = arg("from", "REPORTS/farm-gems.json");
  const wanted = arg("tasks", "").split(",").filter(Boolean);
  if (!wanted.length) throw new Error("--tasks is required");
  const report = JSON.parse(readFileSync(join(process.cwd(), from), "utf8")) as { rows: FarmRow[] };
  const defs = new Map(buildTasks().map((t) => [t.id, t]));
  const ledger = loadLedger() as Ledger;

  for (const id of wanted) {
    const row = report.rows.find((r) => r.id === id);
    const def = defs.get(id);
    if (!row || !def) { console.log(`[${id}] skipped: ${row ? "no task def" : "not in the report"}`); continue; }
    if (!row.tree) { console.log(`[${id}] skipped: no exact AST saved`); continue; }

    const node = parseNode(row.tree as never);
    const ev = def.evaluate(node);
    if (!ev.finite || !Number.isFinite(ev.metric)) { console.log(`[${id}] skipped: AST does not evaluate finitely`); continue; }
    const metric = ev.metric;
    const level = levelOf(def, metric);
    const cost = estimateCost(node);

    const prev = ledger[id];
    if (prev && Number.isFinite(prev.metric) && !(metric < prev.metric * (1 + 1e-9) + 1e-300)) {
      console.log(`[${id}] skipped: ledger already has ${Number(prev.metric).toExponential(2)} (not worse than ${metric.toExponential(2)})`);
      continue;
    }

    // fast slot: own AST, own metric, only if genuinely cheaper
    let fast: Record<string, unknown> | undefined;
    let fastTree: unknown;
    if (row.fast?.formula) {
      try {
        const fnode = parseFormula(row.fast.formula);
        const fev = def.evaluate(fnode);
        const fcost = estimateCost(fnode);
        if (!fev.finite || !Number.isFinite(fev.metric)) console.log(`[${id}] fast dropped: does not evaluate finitely`);
        else if (fcost >= cost) console.log(`[${id}] fast dropped: costs ${fcost} >= champion ${cost}`);
        else {
          fast = { formula: nodeToString(fnode), metric: fev.metric, level: Math.max(2, levelOf(def, fev.metric)), formulaCost: fcost };
          fastTree = serializeNode(fnode);
        }
      } catch (e) {
        console.log(`[${id}] fast dropped: unparseable text (${(e as Error).message.slice(0, 60)})`);
      }
    }

    const entry: Record<string, unknown> = {
      taskId: id,
      title: def.title,
      direction: def.metricDirection,
      metric,
      level,
      formula: nodeToString(node),
      seed: row.seed,
      // the farm harness does not record the iteration count; 0 = unknown
      iteration: 0,
      speed: { formulaCost: cost },
      tree: row.tree,
      source: `promoted from ${from} (exact AST re-evaluated, not the report's numbers)`,
    };
    if (fast) { entry.fast = fast; entry.fastTree = fastTree; }
    // certified-envelope tasks: evaluate() reports maxSlack as the metric and
    // minSlack as `secondary` (>= 0 means the one-sided bound holds everywhere)
    if (def.certified && ev.secondary !== undefined && Number.isFinite(ev.secondary)) {
      entry.cert = { minSlack: ev.secondary, maxSlack: metric };
    }
    ledger[id] = entry;
    console.log(`[${id}] promoted: metric ${metric.toExponential(2)} L${level} cost ${cost}` + (fast ? ` · fast ${(fast.metric as number).toExponential(2)} cost ${fast.formulaCost}` : " · no fast slot"));
  }

  if (dry) { console.log("\n--dry: ledger not written"); return; }
  saveLedger(ledger);
  console.log("\nledger saved (per-task files + bundle)");
}

main();
