#!/usr/bin/env node
// XENO at-rest compression for the SPEAR ledger.
//
// Compresses every ledger/<task>.json plus the generated bundle with the XENO
// codec, verifies that each decompressed file is bit-exact (sha256), and
// reports the size against zlib deflate -9.
//
// usage: node scripts/xeno-ledger.mjs [outDir]
// env:   XENO_BIN=/path/to/xeno.exe   (default: ../XENO-2765/bin/xeno.exe)
import { readFileSync, readdirSync, mkdirSync, rmSync, existsSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { deflateSync } from "node:zlib";

const ROOT = join(import.meta.dirname, "..");
const XENO = process.env.XENO_BIN ?? join(ROOT, "..", "XENO-2765", "bin", "xeno.exe");
const OUT = process.argv[2] ?? join(ROOT, ".xeno-ledger");
const sha = (b) => createHash("sha256").update(b).digest("hex");

if (!existsSync(XENO)) {
  console.error(`xeno binary not found: ${XENO} (set XENO_BIN)`);
  process.exit(2);
}

const sources = [
  join(ROOT, "spear-hall-of-fame.json"),
  ...readdirSync(join(ROOT, "ledger"))
    .filter((f) => f.endsWith(".json"))
    .map((f) => join(ROOT, "ledger", f)),
].filter(existsSync);

mkdirSync(OUT, { recursive: true });

let raw = 0, xeno = 0, deflate = 0, exact = 0;
const files = [];
for (const src of sources) {
  const buf = readFileSync(src);
  const rel = relative(ROOT, src).replace(/[\\/]/g, "_");
  const packed = join(OUT, rel + ".xn");
  const back = join(OUT, rel + ".back");
  execFileSync(XENO, ["c", src, packed]);
  execFileSync(XENO, ["d", packed, back]);
  const ok = sha(readFileSync(back)) === sha(buf);
  rmSync(back, { force: true });
  if (ok) exact++;
  raw += buf.length;
  xeno += statSync(packed).size;
  deflate += deflateSync(buf, { level: 9 }).length;
  files.push({
    source: relative(ROOT, src).replace(/[\\/]/g, "/"),
    archive: rel + ".xn",
    sha256: sha(buf),
    raw: buf.length,
    xeno: statSync(packed).size,
    deflate: deflateSync(buf, { level: 9 }).length,
    exact: ok,
  });
}

// Manifest checked in with the archive: lets CI verify coverage, freshness and
// the size claim without the xeno binary (scripts/test-xeno-ledger.mjs).
if (exact === sources.length) {
  files.sort((a, b) => a.source.localeCompare(b.source));
  const manifest = {
    codec: "xeno",
    generatedBy: "scripts/xeno-ledger.mjs",
    files,
    totals: { files: sources.length, raw, xeno, deflate },
  };
  // the archive itself is gitignored: the manifest is the checked-in artifact
  writeFileSync(join(ROOT, ".xeno-ledger-manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
}

const pct = (v) => ((100 * v) / raw).toFixed(2) + "%";
console.log(`XENO ledger: ${sources.length} files, ${exact}/${sources.length} bit-exact round-trip`);
console.log(`raw ${raw} B -> XENO ${xeno} B (${pct(xeno)}) | deflate-9 ${deflate} B (${pct(deflate)})`);
console.log(`XENO is ${(deflate / xeno).toFixed(2)}x smaller than deflate-9`);
console.log(`archive: ${OUT}`);
process.exit(exact === sources.length ? 0 : 1);
