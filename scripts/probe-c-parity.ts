// Reproduce export-audit's C↔WASM parity flow for ONE task, verbosely.
// Uses independent per-variable domain sampling via parity-shared.ts (issue #71)
// so cross-variable codegen bugs (swapped args / mismatched import signatures) are caught.
// Run: npx tsx scripts/probe-c-parity.ts [taskId=kerr_spin] [seed=9999] [points=12]
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import { parseNode, evaluateNode, toMisraC } from "../src/lib/spear/engine";
import { toWasmBytes, instantiateSpearWasm, collectWasmVars } from "../src/lib/spear/wasm";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { budgetFor, parityError, sampleGrid } from "./parity-shared";

async function main() {
  const id = process.argv[2] ?? "kerr_spin";
  const seed = Number(process.argv[3] ?? 9999);
  const P = Math.max(1, Number(process.argv[4] ?? 12));
  const ledger = JSON.parse(readFileSync(join(import.meta.dirname ?? ".", "..", "spear-hall-of-fame.json"), "utf8")) as Record<string, { tree?: unknown }>;
  const entry = ledger[id];
  if (!entry?.tree) { console.log(`no tree for ${id}`); return; }
  const node = parseNode(entry.tree as never);
  const vars = collectWasmVars(node);
  const defs = new Map(buildTasks().map((t) => [t.id, t]));
  const dom = defs.get(id)?.domain;
  const lo = dom ? dom.lo : -1;
  const hi = dom ? dom.hi : 1;

  const fnName = `spear_${id.replace(/[^a-z0-9_]/gi, "_")}`;
  const c99 = toMisraC(node, fnName, `const float32_t ${vars.join(", const float32_t ")}`);
  console.log(`copysignf in emitted C: ${c99.includes("copysignf")} | domain=[${lo}, ${hi}] | seed=${seed} | independent per-variable probes=${P}`);

  const points = sampleGrid(vars.length, lo, hi, P, seed);
  const calls = points
    .map((pt) => `    printf("%.17g\\n", (double)${fnName}(${pt.map((v) => v.toFixed(17)).join(", ")}));`)
    .join("\n");
  const cSource = `${c99}\n\n#include <stdio.h>\n\nint main(void)\n{\n${calls}\n    return 0;\n}\n`;

  const dir = mkdtempSync(join(tmpdir(), "spear-probe-"));
  try {
    const cPath = join(dir, `${id}.c`);
    const exePath = join(dir, `${id}.exe`);
    writeFileSync(cPath, cSource);
    execFileSync("gcc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-O2", cPath, "-o", exePath, "-lm"], { stdio: "pipe" });
    const out = execFileSync(exePath, { stdio: "pipe" }).toString().trim().split(/\r?\n/).map(Number);

    const wasmFn = await instantiateSpearWasm(Buffer.from(toWasmBytes(node)).toString("base64"));
    const arrays: Record<string, Float64Array> = {};
    for (let k = 0; k < vars.length; k++) {
      arrays[vars[k]] = Float64Array.from(points.map((pt) => pt[k]));
    }
    const jsRef = evaluateNode(node, arrays, P);
    const budget = budgetFor(id);
    let maxRel = 0;
    let diverged = false;

    for (let i = 0; i < P; i++) {
      const wv = wasmFn(points[i]);
      const rel = parityError(out[i], wv);
      const argsTxt = vars.map((name, k) => `${name}=${points[i][k].toFixed(2)}`).join(",");
      if (rel === null) {
        console.log(`[${argsTxt}]  C=${out[i].toExponential(3)}  wasm=${wv.toExponential(3)}  js=${jsRef[i].toExponential(3)}  overflow-match`);
        continue;
      }
      if (Number.isFinite(rel)) maxRel = Math.max(maxRel, rel);
      else diverged = true;
      console.log(`[${argsTxt}]  C=${out[i].toExponential(3)}  wasm=${wv.toExponential(3)}  js=${jsRef[i].toExponential(3)}  relC-W=${rel.toExponential(2)}`);
    }
    const ok = !diverged && maxRel <= budget;
    console.log(`\nprobe-c-parity(${id}): ${ok ? "PASS" : "FAIL"} maxRel=${diverged ? "DIVERGENT" : maxRel.toExponential(2)} budget=${budget.toExponential(0)}`);
    if (!ok) process.exitCode = 1;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
