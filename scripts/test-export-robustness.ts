// Robustness suite for the standalone C99 exporter (TOP100 #48).
// Exercises the user-facing error paths and the happy path + manifest contract,
// without touching the real ledger.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = typeof import.meta.dirname === "string"
  ? import.meta.dirname
  : dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const tsxCli = join(root, "node_modules", "tsx", "dist", "cli.mjs");

const run = (args: string[]): { code: number; out: string } => {
  try {
    const out = execFileSync(process.execPath, [tsxCli, "scripts/export-c99.ts", ...args], { cwd: root, stdio: "pipe" }).toString();
    return { code: 0, out };
  } catch (e) {
    const err = e as { status?: number; stdout?: Buffer; stderr?: Buffer };
    return { code: err.status ?? 1, out: (err.stdout?.toString() ?? "") + (err.stderr?.toString() ?? "") };
  }
};

let checks = 0;
const check = (cond: boolean, what: string): void => {
  checks++;
  if (!cond) {
    console.error(`✗ ${what}`);
    process.exit(1);
  }
  console.log(`✓ ${what}`);
};

// 1. --out without a value is a clean error, not a crash on an undefined path
let r = run(["--out"]);
check(r.code !== 0 && r.out.includes("--out requires a directory"), "--out without a value fails with a clear message");

// 2. unknown option
r = run(["--bogus"]);
check(r.code !== 0 && r.out.includes("Unknown option"), "unknown option is rejected");

// 3. unknown task id
r = run(["no_such_task_xyz"]);
check(r.code !== 0 && r.out.includes("No ledger entries matched"), "unknown task id is reported");

// 4. happy path: one champion exported with a manifest that names it
const dir = mkdtempSync(join(tmpdir(), "spear-c99-robust-"));
try {
  r = run(["--out", dir, "silu"]);
  check(r.code === 0, "silu champion exports");
  const man = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  check(man.count === 1 && man.kernels[0].id === "silu" && man.kernels[0].slot === "champion", "manifest counts and names the exported kernel");
  check(typeof man.kernels[0].astHash === "string" && man.kernels[0].astHash.length === 16, "manifest pins the AST hash of each kernel");
  check(typeof man.kernels[0].artifactHash === "string" && man.kernels[0].artifactHash.length === 16, "manifest pins the artifact hash of each kernel");
  check(typeof man.corpus?.hash === "string" && man.corpus.hash.length === 16 && man.corpus.seed === 9999, "manifest pins the probe corpus hash");
  check(typeof man.manifestHash === "string" && man.manifestHash.length === 16, "manifest carries its own integrity hash");
  check(man.backend && man.target && Array.isArray(man.flags) && man.numericContract?.division, "manifest states backend, target, flags and the numeric contract");
  check(existsSync(join(dir, man.kernels[0].file)), "the exported translation unit exists");

  // 5. --fast on a task without a fast slot: skipped, not an error
  const ledger = JSON.parse(readFileSync(join(root, "spear-hall-of-fame.json"), "utf8")) as Record<string, { fast?: unknown }>;
  const noFast = Object.keys(ledger).find((id) => !ledger[id].fast);
  if (noFast) {
    const dir2 = join(dir, "fast");
    r = run(["--fast", "--out", dir2, noFast]);
    check(r.code === 0, `--fast on ${noFast} (no fast slot) exits 0`);
    const man2 = JSON.parse(readFileSync(join(dir2, "manifest.json"), "utf8"));
    check(man2.count === 0 && man2.skipped === 1, "and reports it as skipped, not exported");
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}

console.log(`\nrobustness: ${checks} checks OK`);
