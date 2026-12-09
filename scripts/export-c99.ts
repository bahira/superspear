/**
 * Export the validated SPEAR ledger as standalone C99 translation units.
 *
 * Usage:
 *   npx tsx scripts/export-c99.ts
 *   npx tsx scripts/export-c99.ts --fast silu gelu
 *   npx tsx scripts/export-c99.ts --out build/c99 silu gelu
 */
import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { collectVarNames, parseNode, toMisraC } from "../src/lib/spear/engine";

type LedgerEntry = {
  taskId?: string;
  tree?: unknown;
  fastTree?: unknown;
  fast?: { deploy?: boolean };
};

const args = process.argv.slice(2);
const fast = args.includes("--fast");
const outArg = args.find((arg) => arg.startsWith("--out="))?.slice(6);
const positional = args.filter((arg) => !arg.startsWith("--"));
const root = resolve(import.meta.dirname ?? ".", "..");
const ledgerDir = join(root, "ledger");
const outDir = resolve(root, outArg ?? "dist/c99");
mkdirSync(outDir, { recursive: true });

const files = readdirSync(ledgerDir)
  .filter((name) => name.endsWith(".json"))
  .filter((name) => positional.length === 0 || positional.includes(name.slice(0, -5)))
  .sort();

if (files.length === 0) {
  throw new Error(positional.length ? `No ledger entries matched: ${positional.join(", ")}` : "The ledger is empty.");
}

const manifest: { id: string; file: string; slot: "champion" | "fast"; variables: string[] }[] = [];
let skipped = 0;

for (const file of files) {
  const entry = JSON.parse(readFileSync(join(ledgerDir, file), "utf8")) as LedgerEntry;
  const id = entry.taskId ?? file.slice(0, -5);
  const tree = fast ? (entry.fast?.deploy ? entry.fastTree : undefined) : entry.tree;
  if (!tree) {
    skipped++;
    continue;
  }

  const node = parseNode(tree as never);
  const variables = [...new Set(collectVarNames(node))];
  if (variables.length === 0 || variables.some((name) => !/^[A-Za-z_]\\w*$/.test(name))) {
    throw new Error(`Invalid C99 parameter list in ${id}: ${variables.join(", ")}`);
  }

  const safeId = id.replace(/[^A-Za-z0-9_]/g, "_");
  const params = variables.map((name) => `const float32_t ${name}`).join(", ");
  const code = toMisraC(node, `spear_${safeId}`, params) + "\\n";
  const output = `${safeId}${fast ? ".fast" : ""}.c`;
  writeFileSync(join(outDir, output), code, "utf8");
  manifest.push({ id, file: output, slot: fast ? "fast" : "champion", variables });
}

writeFileSync(join(outDir, "manifest.json"), JSON.stringify({
  standard: "C99",
  float: "float32_t (target typedef emitted per translation unit)",
  slot: fast ? "fast" : "champion",
  count: manifest.length,
  skipped,
  kernels: manifest,
}, null, 2) + "\\n", "utf8");

console.log(`Exported ${manifest.length} ${fast ? "fast" : "champion"} kernels to ${outDir} (skipped ${skipped}).`);
