#!/usr/bin/env -S npx tsx
// Deterministic generator for SPEAR Top 10 production use-case artifacts:
//   - include/usecases/*.h (8 C99 headers + spear_common.h)
//   - include/spear_usecases.h (umbrella header)
//   - docs/spear-wasm-simd-pack.js (0-import WASM32 SIMD128 f32x4 pack)
//
// Usage:
//   npx tsx scripts/gen-usecases.ts           # write files
//   npx tsx scripts/gen-usecases.ts --check   # fail on drift vs disk
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { generateAllUsecaseArtifacts } from "../src/lib/spear/usecases.js";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const check = process.argv.includes("--check");

function main(): void {
  const artifacts = generateAllUsecaseArtifacts();
  const entries = Object.entries(artifacts);
  if (check) {
    const diffs: string[] = [];
    for (const [rel, expected] of entries) {
      const abs = join(root, ...rel.split("/"));
      if (!existsSync(abs)) {
        diffs.push(`MISSING ${rel}`);
        continue;
      }
      const actual = readFileSync(abs, "utf8");
      if (actual !== expected) diffs.push(`DRIFT ${rel} (disk=${actual.length}B gen=${expected.length}B)`);
    }
    if (diffs.length > 0) {
      console.error("gen-usecases --check failed:\n" + diffs.map((d) => "  - " + d).join("\n"));
      process.exit(1);
    }
    console.log(`gen-usecases --check: ${entries.length}/${entries.length} artifacts up to date`);
    return;
  }

  for (const [rel, content] of entries) {
    const abs = join(root, ...rel.split("/"));
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, content, "utf8");
    console.log(`wrote ${rel} (${Buffer.byteLength(content, "utf8")} B)`);
  }
}

main();
