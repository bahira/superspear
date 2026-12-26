#!/usr/bin/env -S npx tsx
// Deterministic generator for SPEAR Pro 24-kernel 0-import WASM32 SIMD128 pack.
//
// Usage:
//   npx tsx scripts/gen-wasm-pro-pack.ts                      # write files
//   npx tsx scripts/gen-wasm-pro-pack.ts --check              # fail on drift
//   npx tsx scripts/gen-wasm-pro-pack.ts --zip /tmp/out.tar.gz # build uploadable archive
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { generateWasmProArtifacts } from "../src/lib/spear/monetization.js";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const check = args.includes("--check");
const zipIdx = args.indexOf("--zip");
const zipPath = zipIdx >= 0 && args[zipIdx + 1] ? resolve(args[zipIdx + 1]) : null;

function main(): void {
  const artifacts = generateWasmProArtifacts();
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
      console.error("gen-wasm-pro-pack --check failed:\n" + diffs.map((d) => "  - " + d).join("\n"));
      process.exit(1);
    }
    console.log(`gen-wasm-pro-pack --check: ${entries.length}/${entries.length} artifacts up to date`);
    return;
  }

  for (const [rel, content] of entries) {
    const abs = join(root, ...rel.split("/"));
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, content, "utf8");
    console.log(`wrote ${rel} (${Buffer.byteLength(content, "utf8")} B)`);
  }

  if (zipPath) {
    const stage = mkdtempSync(join(tmpdir(), "spear-wasm-pro-"));
    try {
      const pkgDir = join(stage, "spear-wasm-pro");
      mkdirSync(pkgDir, { recursive: true });
      cpSync(join(root, "docs", "spear-wasm-pro-pack.js"), join(pkgDir, "spear-wasm-pro-pack.js"));
      cpSync(join(root, "packages", "spear-wasm-pro", "index.d.ts"), join(pkgDir, "index.d.ts"));
      cpSync(join(root, "packages", "spear-wasm-pro", "audioworklet-processor.js"), join(pkgDir, "audioworklet-processor.js"));
      cpSync(join(root, "packages", "spear-wasm-pro", "README.md"), join(pkgDir, "README.md"));
      if (existsSync(join(root, "LICENSE"))) cpSync(join(root, "LICENSE"), join(pkgDir, "LICENSE"));
      if (existsSync(join(root, "LICENSE-COMMERCIAL.md"))) cpSync(join(root, "LICENSE-COMMERCIAL.md"), join(pkgDir, "LICENSE-COMMERCIAL.md"));
      mkdirSync(dirname(zipPath), { recursive: true });
      execFileSync("tar", ["-czf", zipPath, "-C", stage, "spear-wasm-pro"]);
      console.log(`packed ${zipPath}`);
    } finally {
      rmSync(stage, { recursive: true, force: true });
    }
  }
}

main();
