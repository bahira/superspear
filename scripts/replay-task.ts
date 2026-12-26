// Replay ONE ledger task end-to-end (#80): champion formula -> metric
// reproduction -> JS / WASM / C99 agreement with explicit tolerances.
//
//   npx tsx scripts/replay-task.ts [taskId=silu] [seed=9999] [points=24] [--write]
//
// Tolerances:
//   WASM vs JS : f64 both sides -> relative 1e-12 (bit-identical in practice).
//   C99 vs WASM: the MISRA export is f32 while WASM is f64; budget per kernel
//                from scripts/parity-shared.ts (default 1e-4, documented raises).
// The metric is recomputed with the task evaluator and must match the ledger
// record, so "the ledger says X" is replayable, not a claim.
import { readFileSync, writeFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import { parseNode, evaluateNode, toMisraC, collectVarNames } from "../src/lib/spear/engine";
import { toWasmBytes, instantiateSpearWasm } from "../src/lib/spear/wasm";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { budgetFor, parityError, sampleGrid } from "./parity-shared";

const WASM_JS_TOL = 1e-12;

interface ManifestEntry {
  task: string;
  seed: number;
  points: number;
  formula?: string;
  metric?: number;
  ledgerMetric?: number;
  budget: number;
  maxRelC99Wasm: number | null;
  maxRelWasmJs: number | null;
  runtimes: string[];
  note?: string;
}

async function main() {
  const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
  const write = process.argv.includes("--write");
  const id = args[0] ?? "silu";
  const seed = Number(args[1] ?? 9999);
  const P = Math.max(2, Number(args[2] ?? 24));

  const root = join(import.meta.dirname ?? ".", "..");
  const ledger = JSON.parse(readFileSync(join(root, "spear-hall-of-fame.json"), "utf8")) as Record<string, { tree?: unknown; formula?: string; metric?: number }>;
  const entry = ledger[id];
  if (!entry?.tree) {
    console.log(`no tree for ${id} - nothing to replay`);
    process.exitCode = 1;
    return;
  }
  const node = parseNode(entry.tree as never);
  const def = buildTasks().find((t) => t.id === id);
  const vars = [...new Set(collectVarNames(node))];
  const dom = def?.domain ?? { lo: -1, hi: 1 };

  // ---- metric reproduction ------------------------------------------------
  let metric: number | undefined;
  let ledgerMetric = entry.metric;
  if (def) {
    const ev = def.evaluate(node);
    metric = ev.metric;
    if (ledgerMetric !== undefined) {
      const rel = Math.abs(metric - ledgerMetric) / Math.max(1e-12, Math.abs(ledgerMetric));
      if (rel > 1e-9) {
        console.error(`metric does not reproduce: ledger ${ledgerMetric} vs recomputed ${metric} (rel ${rel.toExponential(2)})`);
        process.exitCode = 1;
        return;
      }
    }
  }

  // ---- JS / WASM / C99 ----------------------------------------------------
  const points = sampleGrid(vars.length, dom.lo, dom.hi, P, seed);
  const arrays: Record<string, Float64Array> = {};
  for (let k = 0; k < vars.length; k++) arrays[vars[k]] = Float64Array.from(points.map((pt) => pt[k]));
  const jsRef = evaluateNode(node, arrays, P);
  const wasmFn = await instantiateSpearWasm(Buffer.from(toWasmBytes(node)).toString("base64"));

  const fnName = `spear_${id.replace(/[^a-z0-9_]/gi, "_")}`;
  const c99 = toMisraC(node, fnName, `const float32_t ${vars.join(", const float32_t ")}`);
  const calls = points
    .map((pt) => `    printf("%.17g\\n", (double)${fnName}(${pt.map((v) => v.toFixed(17)).join(", ")}));`)
    .join("\n");
  const cSource = `${c99}\n\n#include <stdio.h>\n\nint main(void)\n{\n${calls}\n    return 0;\n}\n`;
  const dir = mkdtempSync(join(tmpdir(), "spear-replay-"));
  let cOut: number[] = [];
  try {
    const cPath = join(dir, `${id}.c`);
    const exePath = join(dir, `${id}.exe`);
    writeFileSync(cPath, cSource);
    execFileSync("gcc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-O2", cPath, "-o", exePath, "-lm"], { stdio: "pipe" });
    cOut = execFileSync(exePath, { stdio: "pipe" }).toString().trim().split(/\r?\n/).map(Number);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }

  const budget = budgetFor(id);
  let maxRelCW = 0;
  let maxRelWJ = 0;
  let diverged = false;
  for (let i = 0; i < P; i++) {
    const wv = wasmFn(points[i]);
    const rcw = parityError(cOut[i], wv);
    const rwj = parityError(wv, jsRef[i]);
    if (rcw === null) continue; // same-side overflow
    if (!Number.isFinite(rcw)) diverged = true;
    else maxRelCW = Math.max(maxRelCW, rcw);
    if (rwj !== null && Number.isFinite(rwj)) maxRelWJ = Math.max(maxRelWJ, rwj);
  }
  const ok = !diverged && maxRelCW <= budget && maxRelWJ <= WASM_JS_TOL;

  const manifest: ManifestEntry = {
    task: id,
    seed,
    points: P,
    formula: entry.formula,
    metric,
    ledgerMetric,
    budget,
    maxRelC99Wasm: diverged ? null : Number(maxRelCW.toExponential(3)),
    maxRelWasmJs: Number(maxRelWJ.toExponential(3)),
    runtimes: ["js", "wasm", "c99"],
    ...(diverged ? { note: "C99 diverged (overflow on one side)" } : {}),
  };
  console.log(JSON.stringify(manifest));
  console.log(
    `replay(${id}): ${ok ? "PASS" : "FAIL"} metric=${metric?.toExponential(3) ?? "-"} C99-WASM=${diverged ? "DIVERGENT" : maxRelCW.toExponential(2)}/${budget.toExponential(0)} WASM-JS=${maxRelWJ.toExponential(2)}/${WASM_JS_TOL.toExponential(0)}`,
  );
  if (!ok) process.exitCode = 1;

  if (write) {
    const path = join(root, "docs", "repro-manifest.json");
    const current: Record<string, ManifestEntry> = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
    current[id] = manifest;
    const sorted = Object.fromEntries(Object.entries(current).sort(([x], [y]) => x.localeCompare(y)));
    writeFileSync(path, JSON.stringify(sorted, null, 2) + "\n");
    console.log(`manifest updated: docs/repro-manifest.json (${Object.keys(sorted).length} entries)`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
