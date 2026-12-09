// Export audit: pour chaque découverte du grounded loop —
//   1. lint MISRA-C:2012 du code émis (branchless, zéro heap, types fixes)
//   2. compilation gcc réelle + exécution + parité numérique C ↔ WASM
//   3. benchmark wall-clock formule vs loi exacte (les deux en WASM)
// Usage: npx tsx scripts/export-audit.ts [seed] [budget]
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { runGroundedLoop, type LoopTaskSnapshot } from "../src/lib/spear/loop";
import { lintMisraC, parseNode, toMisraC } from "../src/lib/spear/engine";
import { instantiateSpearWasm, toWasmBytes, collectWasmVars } from "../src/lib/spear/wasm";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { budgetFor, parityError, sampleGrid } from "./parity-shared";

interface Row {
  id: string;
  misraOk: boolean;
  violations: string[];
  cCompiles: boolean;
  parityMaxDiff: number;
  benchNsFormula?: number;
  benchNsExact?: number;
  measuredSpeedup?: number;
  costModelSpeedup?: number;
}

function extractParams(c99: string): string[] {
  const sig = c99.match(/float32_t\s+\w+\(([^)]*)\)/);
  if (!sig) return [];
  return [...sig[1].matchAll(/const float32_t\s+([A-Za-z_]\w*)/g)].map((mm) => mm[1]);
}

async function benchWasm(b64: string, nVars: number, n = 200_000): Promise<number> {
  const fn = await instantiateSpearWasm(b64);
  const xs = new Float64Array(n);
  for (let i = 0; i < n; i++) xs[i] = -6 + (12 * i) / (n - 1);
  const args = new Array(nVars).fill(0);
  for (let w = 0; w < 3; w++) for (let i = 0; i < n; i++) { for (let k = 0; k < nVars; k++) args[k] = xs[i]; fn(args); }
  const t0 = performance.now();
  for (let i = 0; i < n; i++) { for (let k = 0; k < nVars; k++) args[k] = xs[i]; fn(args); }
  return (performance.now() - t0) * 1e6 / n; // ns/elem
}

async function main() {
  const seed = Number(process.argv[2] ?? 9999);
  const budget = Number(process.argv[3] ?? 1000);
  console.log(`▶ grounded loop seed=${seed} budget=${budget} (audit d'export)...`);
  const progress = await runGroundedLoop({ seed, budget, deadlineMs: 45_000 });
  const defs = new Map(buildTasks().map((t) => [t.id, t]));

  // Audit the SHIPPED champions: ledger ASTs override the throwaway loop
  // discoveries (the audit's purpose is verifying what we actually deploy).
  const ledgerPath = join(import.meta.dirname ?? ".", "..", "spear-hall-of-fame.json");
  const ledger = JSON.parse(readFileSync(ledgerPath, "utf8")) as Record<string, { tree?: unknown; formula?: string }>;
  for (const snap of progress.tasks as LoopTaskSnapshot[]) {
    const entry = ledger[snap.taskId];
    if (!entry?.tree || !snap.best) continue;
    try {
      const node = parseNode(entry.tree as never);
      const vars = collectWasmVars(node);
      snap.best.formula = entry.formula ?? snap.best.formula;
      snap.c99 = toMisraC(node, `spear_${snap.taskId.replace(/[^a-z0-9_]/gi, "_")}`, `const float32_t ${vars.join(", const float32_t ")}`);
      snap.wasm = Buffer.from(toWasmBytes(node)).toString("base64");
      // Keep the tree in sync with the WASM we just built: probe arguments are
      // matched to the wasm parameter order below, which is the tree's order.
      snap.tree = entry.tree as LoopTaskSnapshot["tree"];
    } catch { /* keep the loop's own snapshot */ }
  }

  const dir = mkdtempSync(join(tmpdir(), "spear-misra-"));
  const rows: Row[] = [];

  for (const snap of progress.tasks as LoopTaskSnapshot[]) {
    if (!snap.best || !snap.c99) continue;
    // Verify what we DEPLOY. A task with no ledger champion has nothing
    // shipped, and its throwaway loop champion is arbitrary (it changes with
    // machine speed), so an f32 gap on it says nothing about the export. New
    // domains are registered before they are farmed; they enter this audit
    // once they have a ledger entry.
    if (!ledger[snap.taskId]?.tree) continue;
    const row: Row = { id: snap.taskId, misraOk: true, violations: [], cCompiles: false, parityMaxDiff: NaN };

    // ---- 1. lint statique MISRA
    const lint = lintMisraC(snap.c99);
    row.misraOk = lint.ok;
    row.violations = lint.violations;

    // ---- 2. compilation gcc + parité C ↔ WASM
    try {
      const params = extractParams(snap.c99);
      const P = 12;
      // Sample the domain the kernel was FITTED on, each variable
      // independently. When a task declares no domain, probe a normalised
      // [-1, 1] band rather than the old [-6, 6]: independent sampling at ±6
      // drives ill-conditioned kernels far outside their physical inputs
      // (kepler_solver's eccentricity left [0, 1)), where the f32 gap measures
      // conditioning, not export fidelity.
      const dom = (defs.get(snap.taskId) as { domain?: { lo: number; hi: number } } | undefined)?.domain;
      const lo = dom ? dom.lo : -1;
      const hi = dom ? dom.hi : 1;
      const points = sampleGrid(params.length, lo, hi, P, seed);
      const calls = points.map((p) => `    printf("%.17g\\n", (double)spear_${snap.taskId.replace(/[^a-z0-9_]/gi, "_")}(${params.map((_, k) => p[k].toFixed(17)).join(", ")}));`).join("\n");
      const cSource = `${snap.c99}\n\n#include <stdio.h>\n\nint main(void)\n{\n${calls}\n    return 0;\n}\n`;
      const cPath = join(dir, `${snap.taskId}.c`);
      const exePath = join(dir, `${snap.taskId}.exe`);
      writeFileSync(cPath, cSource);
      // -lm MUST come after the source file: the linker resolves symbols left
      // to right, so placing it earlier leaves fmaxf/cosf/sinf undefined. Its
      // absence made every kernel that touches libm fail the link, which this
      // audit then reported as "parité DIVERGENTE" — 89/89 failing for a build
      // flag, while the README advertised the parity as verified.
      execFileSync("gcc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-O2", cPath, "-o", exePath, "-lm"], { stdio: "pipe" });
      row.cCompiles = true;
      const out = execFileSync(exePath, { stdio: "pipe" }).toString().trim().split(/\r?\n/).map(Number);
      const wasmFn = await instantiateSpearWasm(snap.wasm!);
      // The wasm signature order is the tree's variable order, which may differ
      // from the C parameter order for loop snapshots: map by name, not index.
      const wasmVars = snap.tree ? collectWasmVars(parseNode(snap.tree as never)) : params;
      // float32 (C) vs float64 (wasm): tolerance must be RELATIVE to magnitude
      let maxRel = 0;
      let mismatched = false;
      for (let i = 0; i < P; i++) {
        const scope = Object.fromEntries(params.map((name, k) => [name, points[i][k]]));
        const wv = wasmFn(wasmVars.map((name) => scope[name] ?? 0));
        const cv = out[i];
        const rel = parityError(cv, wv);
        if (rel === null) continue; // same-side overflow
        if (Number.isFinite(rel)) maxRel = Math.max(maxRel, rel);
        else mismatched = true;
      }
      row.parityMaxDiff = mismatched ? Number.NaN : maxRel;
    } catch (e) {
      const msg = (e as Error).message;
      const stderr = (e as { stderr?: Buffer }).stderr?.toString().split(/\r?\n/).slice(0, 3).join(" | ") ?? "";
      row.violations.push(`C-stage: ${(stderr || msg).slice(0, 200)}`);
    }

    // ---- 3. bench wall-clock formule vs loi exacte (toutes deux en WASM)
    const def = defs.get(snap.taskId);
    const nVars = extractParams(snap.c99).length;
    if (def?.exactRefNode && snap.wasm && nVars > 0) {
      try {
        row.benchNsFormula = await benchWasm(snap.wasm, nVars);
        const exactB64 = Buffer.from(toWasmBytes(def.exactRefNode)).toString("base64");
        row.benchNsExact = await benchWasm(exactB64, def.variables.length);
        row.measuredSpeedup = row.benchNsExact / row.benchNsFormula;
        row.costModelSpeedup = snap.speed?.estimatedSpeedup;
      } catch (e) {
        console.log(`  [bench:${snap.taskId}] ${(e as Error).message.slice(0, 140)}`);
      }
    }
    rows.push(row);
  }

  console.log("\n══════════ AUDIT EXPORT MISRA-C / PARITÉ / BENCH ══════════");
  let allOk = true;
  for (const r of rows) {
    const misra = r.violations.length === 0 ? "MISRA✓" : `✗ ${r.violations.join(" | ").slice(0, 160)}`;
    const comp = r.cCompiles ? "gcc✓" : "gcc✗";
    const parity = Number.isFinite(r.parityMaxDiff) ? `parité ${r.parityMaxDiff.toExponential(1)}` : "parité DIVERGENTE";
    const bench = r.measuredSpeedup !== undefined
      ? `bench ×${r.measuredSpeedup.toFixed(2)} (${r.benchNsFormula!.toFixed(0)}/${r.benchNsExact!.toFixed(0)} ns/el)`
      : "";
    // Parity budget. The C export is float32 and the WASM reference is
    // float64, so a non-zero gap is expected physics, not a defect: f32 carries
    // ~7 significant digits, i.e. ~6e-8 relative. The budget is 1e-4 relative,
    // which leaves >3 orders of magnitude of headroom.
    //
    // Kernels that feed a large argument into a periodic function are the
    // exception: rope_freq computes cos(1023.994 * exp(...)), and f32 rounding
    // of an argument near 1024 is amplified by trigonometric argument
    // reduction (measured: 1.9e-5 of argument error -> 3.0e-6 of output error,
    // growing with the argument). That is a real numerical property of the
    // formula, not a broken export, so it gets a documented wider budget
    // instead of being silently waved through by a blanket threshold.
    const budget = budgetFor(r.id);
    if (!r.misraOk || !r.cCompiles || !(Number.isFinite(r.parityMaxDiff) && r.parityMaxDiff <= budget)) allOk = false;
    console.log(`[${r.id.padEnd(18)}] ${misra.padEnd(14)} ${comp} ${parity.padEnd(14)} ${bench}`);
  }
  console.log(`\n${allOk ? "✅ TOUS LES EXPORTS PASSENT" : "❌ DES VIOLATIONS EXISTENT"} — ${rows.length} tâches auditées`);
  rmSync(dir, { recursive: true, force: true });
  if (!allOk) process.exitCode = 1;
}

main().catch((e) => { console.error(e); process.exit(1); });
