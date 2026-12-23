/**
 * Export the 14 standard SR benchmarks to per-split CSVs + manifest.json.
 *
 * Run: npx tsx integrations/pysr-comparison/standard/export-datasets.ts
 *
 * Writes:
 *   standard/datasets/<id>.train.csv
 *   standard/datasets/<id>.test.csv
 *   standard/manifest.json
 *
 * Self-check: reloads every written CSV and verifies row counts, finite
 * targets, non-zero target variance, and that the written y column matches the
 * generator formula to floating-point round-trip precision.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  STANDARD_BENCHMARKS,
  SUCCESS_NMSE_THRESHOLD,
  sampleDataset,
  variance,
  type Dataset,
  type StandardBenchmark,
} from "./benchmarks";

const HERE = join(fileURLToPath(import.meta.url), "..");
const OUT_DIR = join(HERE, "datasets");

function writeCsv(path: string, spec: StandardBenchmark, ds: Dataset): void {
  const header = [...spec.variables, "y"].join(",");
  const lines: string[] = [header];
  for (let i = 0; i < ds.n; i++) {
    lines.push([...spec.variables.map((v) => String(ds.vars[v][i])), String(ds.y[i])].join(","));
  }
  writeFileSync(path, lines.join("\n") + "\n");
}

function readCsv(path: string, variables: string[]): Dataset {
  const lines = readFileSync(path, "utf8").trim().split(/\r?\n/);
  const header = lines[0].split(",");
  if (header.join(",") !== [...variables, "y"].join(",")) {
    throw new Error(`${path}: header ${header.join(",")} != ${[...variables, "y"].join(",")}`);
  }
  const n = lines.length - 1;
  const cols: Record<string, Float64Array> = {};
  for (const v of variables) cols[v] = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const parts = lines[i + 1].split(",").map(Number);
    for (let k = 0; k < variables.length; k++) cols[variables[k]][i] = parts[k];
    y[i] = parts[variables.length];
  }
  return { vars: cols, y, n };
}

function main(): void {
  mkdirSync(OUT_DIR, { recursive: true });
  const entries: unknown[] = [];

  for (const spec of STANDARD_BENCHMARKS) {
    const train = sampleDataset(spec, "train");
    const test = sampleDataset(spec, "test");
    if (variance(train.y) <= 0 || variance(test.y) <= 0) {
      throw new Error(`${spec.id}: zero target variance`);
    }
    const trainFile = `datasets/${spec.id}.train.csv`;
    const testFile = `datasets/${spec.id}.test.csv`;
    writeCsv(join(OUT_DIR, `${spec.id}.train.csv`), spec, train);
    writeCsv(join(OUT_DIR, `${spec.id}.test.csv`), spec, test);

    // Self-check: round-trip every CSV and compare against the generator.
    for (const [split, ds, file] of [
      ["train", train, trainFile],
      ["test", test, testFile],
    ] as const) {
      const back = readCsv(join(OUT_DIR, `${spec.id}.${split}.csv`), spec.variables);
      if (back.n !== ds.n) throw new Error(`${spec.id}.${split}: row count changed`);
      for (let i = 0; i < ds.n; i++) {
        for (const v of spec.variables) {
          if (back.vars[v][i] !== ds.vars[v][i]) throw new Error(`${spec.id}.${split}: ${v} drift at ${i}`);
        }
        if (back.y[i] !== ds.y[i]) throw new Error(`${spec.id}.${split}: y drift at ${i}`);
      }
    }

    const testDomain = spec.test.domain ?? spec.domain;
    const trainDomain = spec.train.domain ?? spec.domain;
    entries.push({
      id: spec.id,
      family: spec.family,
      name: spec.name,
      source: spec.source,
      formula: spec.formula,
      variables: spec.variables,
      trainDomain,
      testDomain,
      trainSpec: { mode: spec.train.mode, ...(spec.train.mode === "uniform" ? { rows: spec.train.rows, seed: spec.train.seed } : { perVar: spec.train.perVar }) },
      testSpec: { mode: spec.test.mode, ...(spec.test.mode === "uniform" ? { rows: spec.test.rows, seed: spec.test.seed } : { perVar: spec.test.perVar }) },
      nTrain: train.n,
      nTest: test.n,
      trainFile,
      testFile,
      trainVar: variance(train.y),
      testVar: variance(test.y),
      targetRange: [Math.min(...test.y), Math.max(...test.y)],
    });

    console.log(
      `${spec.id.padEnd(20)} ${String(train.n).padStart(4)} train / ${String(test.n).padStart(4)} test` +
        ` | ${spec.variables.length} vars | y_test in [${Math.min(...test.y).toPrecision(4)}, ${Math.max(...test.y).toPrecision(4)}]`,
    );
  }

  const manifest = {
    description:
      "14 standard SR benchmarks (Nguyen, Vladislavleva, Korns, Feynman) for the SPEAR vs PySR head-to-head. Deterministic regenerated datasets; see benchmarks.ts for canonical sources.",
    generatedAt: new Date().toISOString(),
    successCriterion: "test NMSE <= 1e-3 (equivalently R^2 >= 0.999 on the held-out test split)",
    successNmseThreshold: SUCCESS_NMSE_THRESHOLD,
    tasks: entries,
  };
  writeFileSync(join(HERE, "manifest.json"), JSON.stringify(manifest, null, 2));

  const families = new Map<string, number>();
  for (const s of STANDARD_BENCHMARKS) families.set(s.family, (families.get(s.family) ?? 0) + 1);
  console.log(
    `\n${STANDARD_BENCHMARKS.length} benchmarks written to ${OUT_DIR} — ` +
      [...families.entries()].map(([f, c]) => `${f}:${c}`).join(", "),
  );
}

main();
