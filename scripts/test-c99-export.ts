// C99 export parity: export every ledger champion with scripts/export-c99.ts,
// compile each translation unit with gcc, execute it on the same deterministic
// probe grid as export-audit, and compare against the WASM reference within the
// documented per-kernel budgets. The CI smoke only compiled the exporter output;
// nothing ever ran it against the reference.
// Usage: npx tsx scripts/test-c99-export.ts [seed] [points]
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseNode } from "../src/lib/spear/engine";
import { collectWasmVars, instantiateSpearWasm, toWasmBytes } from "../src/lib/spear/wasm";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { budgetFor, parityError, sampleGrid } from "./parity-shared";

interface ManifestKernel {
  id: string;
  file: string;
  variables: string[];
}

function gccAvailable(): boolean {
  try {
    execFileSync("gcc", ["--version"], { stdio: "pipe" });
    return true;
  } catch {
    return false;
  }
}

async function main() {
  const seed = Number(process.argv[2] ?? 9999);
  const P = Number(process.argv[3] ?? 12);
  if (!gccAvailable()) {
    console.error(
      "gcc not found: C99 export parity cannot be verified.\n" +
      "Install a C99 compiler (CI runs on ubuntu-latest, which ships gcc) and re-run.",
    );
    process.exit(1);
  }

  const root = join(import.meta.dirname ?? ".", "..");
  const outDir = mkdtempSync(join(tmpdir(), "spear-c99-export-"));
  const exeSuffix = process.platform === "win32" ? ".exe" : "";
  try {
    // Generate the public deployment artifacts exactly as users get them.
    // Invoke the exporter through Node's tsx loader instead of npx: npx is a
    // .cmd shim on Windows, which execFileSync cannot spawn without a shell.
    execFileSync(process.execPath, ["--import", "tsx", "scripts/export-c99.ts", "--out", outDir], { cwd: root, stdio: "pipe" });

    const manifest = JSON.parse(readFileSync(join(outDir, "manifest.json"), "utf8")) as { kernels: ManifestKernel[] };
    const defs = new Map(buildTasks().map((t) => [t.id, t]));
    const ledger = JSON.parse(readFileSync(join(root, "spear-hall-of-fame.json"), "utf8")) as Record<string, { tree?: unknown }>;

    let passed = 0;
    let failed = 0;
    for (const kernel of manifest.kernels) {
      const { id, variables } = kernel;
      const entry = ledger[id];
      if (!entry?.tree) {
        failed++;
        console.log(`✗ [${id}] no ledger tree for the WASM reference`);
        continue;
      }
      try {
        const node = parseNode(entry.tree as never);
        const wasmVars = collectWasmVars(node);
        const dom = defs.get(id)?.domain;
        // Same fallback as export-audit: a normalised band when the task
        // declares no fitted domain.
        const lo = dom ? dom.lo : -1;
        const hi = dom ? dom.hi : 1;
        const points = sampleGrid(variables.length, lo, hi, P, seed);
        const fnName = `spear_${id.replace(/[^A-Za-z0-9_]/g, "_")}`;
        const calls = points
          .map((p) => `    printf("%.17g\\n", (double)${fnName}(${p.map((x) => x.toFixed(17)).join(", ")}));`)
          .join("\n");
        const cSource = `${readFileSync(join(outDir, kernel.file), "utf8")}\n#include <stdio.h>\n\nint main(void)\n{\n${calls}\n    return 0;\n}\n`;
        const cPath = join(outDir, `${id}.harness.c`);
        const exePath = join(outDir, `${id}.harness${exeSuffix}`);
        writeFileSync(cPath, cSource);
        execFileSync("gcc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-O2", cPath, "-o", exePath, "-lm"], { stdio: "pipe" });
        const out = execFileSync(exePath, { stdio: "pipe" }).toString().trim().split(/\r?\n/).map(Number);
        if (out.length !== points.length) throw new Error(`expected ${points.length} outputs, got ${out.length}`);

        const wasmFn = await instantiateSpearWasm(Buffer.from(toWasmBytes(node)).toString("base64"));
        let maxRel = 0;
        let mismatched = false;
        for (let i = 0; i < points.length; i++) {
          const scope = Object.fromEntries(variables.map((name, k) => [name, points[i][k]]));
          const wv = wasmFn(wasmVars.map((name) => scope[name] ?? 0));
          const rel = parityError(out[i], wv);
          if (rel === null) continue; // same-side overflow
          if (Number.isFinite(rel)) maxRel = Math.max(maxRel, rel);
          else mismatched = true;
        }
        const budget = budgetFor(id);
        const ok = !mismatched && maxRel <= budget;
        if (ok) passed++;
        else failed++;
        console.log(`${ok ? "✓" : "✗"} [${id.padEnd(18)}] ${mismatched ? "DIVERGENT" : maxRel.toExponential(2)} / budget ${budget.toExponential(0)} (${points.length} points)`);
      } catch (e) {
        failed++;
        const err = e as { stderr?: Buffer; message: string };
        const stderr = err.stderr?.toString().split(/\r?\n/).slice(0, 3).join(" | ") ?? "";
        console.log(`✗ [${id}] ${(stderr || err.message).slice(0, 200)}`);
      }
    }
    console.log(`\nC99 export parity: ${passed}/${manifest.kernels.length} kernels OK (gcc, ${P} points each)`);
    if (failed > 0) process.exit(1);
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
