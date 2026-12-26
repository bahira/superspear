/**
 * Export SPEAR ledger kernels as standalone, allocation-free C99 translation units.
 * Usage: npx tsx scripts/export-c99.ts [--fast] [--out DIR] [task-id ...]
 */
import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { collectVarNames, lintMisraC, parseNode, toMisraC } from "../src/lib/spear/engine";
import { toFastC99Stream } from "../src/lib/spear/fast-codegen";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { sampleGrid } from "./parity-shared";

const PROBE_POINTS = 12;
const PROBE_SEED = 9999;
const shortHash = (s: string): string => createHash("sha256").update(s).digest("hex").slice(0, 16);

type LedgerEntry = {
  taskId?: string;
  tree?: unknown;
  fastTree?: unknown;
  fast?: { deploy?: boolean };
};

function parseArgs(argv: string[]) {
  let fast = false;
  let simd = false;
  let out = "dist/c99";
  const tasks: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--fast") fast = true;
    else if (arg === "--simd") simd = true;
    else if (arg === "--out") {
      const value = argv[++i];
      if (!value || value.startsWith("--")) throw new Error("--out requires a directory");
      out = value;
    } else if (arg.startsWith("--out=")) {
      out = arg.slice(6);
      if (!out) throw new Error("--out requires a directory");
    } else if (arg.startsWith("--")) {
      throw new Error(`Unknown option: ${arg}`);
    } else tasks.push(arg);
  }
  return { fast, simd, out, tasks };
}

const { fast, simd, out, tasks } = parseArgs(process.argv.slice(2));
const here = typeof import.meta.dirname === "string"
  ? import.meta.dirname
  : dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const ledgerDir = join(root, "ledger");
const outDir = resolve(root, out);
mkdirSync(outDir, { recursive: true });

const files = readdirSync(ledgerDir)
  .filter((name) => name.endsWith(".json"))
  .filter((name) => tasks.length === 0 || tasks.includes(name.slice(0, -5)))
  .sort();

if (files.length === 0) {
  throw new Error(tasks.length ? `No ledger entries matched: ${tasks.join(", ")}` : "The ledger is empty.");
}

const manifest: {
  id: string;
  file: string;
  slot: "champion" | "fast";
  variables: string[];
  astHash: string;
  artifactHash: string;
  source: string;
}[] = [];
const corpusRows: { id: string; slot: string; points: number[][] }[] = [];
const defs = new Map(buildTasks().map((t) => [t.id, t]));
const outputNames = new Set<string>();
let skipped = 0;

for (const file of files) {
  const entry = JSON.parse(readFileSync(join(ledgerDir, file), "utf8")) as LedgerEntry;
  const id = entry.taskId ?? file.slice(0, -5);
  const tree = fast ? (entry.fast?.deploy === true ? entry.fastTree : undefined) : entry.tree;
  if (!tree) {
    skipped++;
    continue;
  }

  const node = parseNode(tree as Parameters<typeof parseNode>[0]);
  const variables = [...new Set(collectVarNames(node))];
  if (variables.length === 0 || variables.some((name) => !/^[A-Za-z_]\w*$/.test(name))) {
    throw new Error(`Invalid C99 parameter list in ${id}: ${variables.join(", ")}`);
  }

  const safeId = id.replace(/[^A-Za-z0-9_]/g, "_");
  if (!safeId || !/^[A-Za-z_]/.test(safeId)) throw new Error(`Invalid C function identifier: ${id}`);
  const output = `${safeId}${fast ? ".fast" : ""}.c`;
  if (outputNames.has(output)) throw new Error(`Output filename collision: ${output}`);
  outputNames.add(output);

  const params = variables.map((name) => `const float32_t ${name}`).join(", ");
  // --simd emits the AVX2+FMA / NEON streaming kernel (fast-codegen) instead of
  // scalar MISRA-C; the XENO hand-written AVX2 suite for the 9 LLM fast slots is
  // exactly what this generic path now covers (scripts/test-fast-avx2-suite.ts).
  const code = simd
    ? toFastC99Stream(node, { fnName: `spear_${safeId}` }).code + "\n"
    : toMisraC(node, `spear_${safeId}`, params) + "\n";
  if (!simd) {
    const lint = lintMisraC(code);
    if (!lint.ok) throw new Error(`C99/MISRA lint failed for ${id}: ${lint.violations.join("; ")}`);
  }

  writeFileSync(join(outDir, output), code, "utf8");
  const dom = defs.get(id)?.domain;
  corpusRows.push({
    id,
    slot: fast ? "fast" : "champion",
    points: sampleGrid(variables.length, dom ? dom.lo : -1, dom ? dom.hi : 1, PROBE_POINTS, PROBE_SEED),
  });
  manifest.push({
    id,
    file: output,
    slot: fast ? "fast" : "champion",
    variables,
    // identifies exactly which AST produced the translation unit
    astHash: createHash("sha256").update(JSON.stringify(tree)).digest("hex").slice(0, 16),
    // identifies the emitted artifact itself
    artifactHash: shortHash(code),
    source: `ledger/${file}`,
  });
}

const body = {
  standard: "C99",
  backend: "MISRA-C:2012 subset emitter (spear)",
  scalar: "float32_t (typedef emitted by the shared SPEAR backend)",
  target: "scalar, allocation-free, no libm dependency beyond <math.h>",
  flags: ["-std=c99", "-O2", "-lm"],
  numericContract: {
    division: "protected: denominator floored at ±1e-4 (sign-preserving), result clamped to ±1e4",
    precision: "float32_t arithmetic; f64 evaluate() is the reference used by the parity audits",
  },
  // the exact probe corpus the C<->WASM parity audit executes: same generator,
  // seed and points as scripts/test-c99-export.ts
  corpus: {
    generator: "scripts/parity-shared.ts sampleGrid",
    points: PROBE_POINTS,
    seed: PROBE_SEED,
    hash: shortHash(JSON.stringify(corpusRows)),
  },
  // hashes establish artifact identity, not correctness: they tell you WHICH
  // bytes you have, the parity audit tells you whether they are right
  note: "hashes establish identity, not correctness (see CODEX-INTEGRATION.md §5)",
  slot: fast ? "fast" : "champion",
  count: manifest.length,
  skipped,
  kernels: manifest,
};
const manifestHash = shortHash(JSON.stringify(body));

writeFileSync(join(outDir, "manifest.json"), JSON.stringify({ ...body, manifestHash }, null, 2) + "\n", "utf8");

console.log(`Exported ${manifest.length} ${fast ? "fast" : "champion"} kernels to ${outDir} (skipped ${skipped}).`);
