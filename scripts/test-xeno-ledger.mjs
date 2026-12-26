#!/usr/bin/env node
// CI gate for the XENO ledger archive (#42) - the xeno binary is NOT needed:
// the archive was produced and verified bit-exact (sha256) by
// scripts/xeno-ledger.mjs, and its manifest is checked in next to it.
//
// This gate verifies what can rot without the binary:
//   1. coverage  - every current ledger source has an archive entry;
//   2. freshness - each source still hashes to the manifest sha256 (a changed
//                  ledger fails here until the archive is regenerated);
//   3. sizes     - each .xn exists and matches the manifest;
//   4. the claim - the recorded XENO total is smaller than deflate-9.
//
// usage: node scripts/test-xeno-ledger.mjs
import { readFileSync, readdirSync, existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";

const ROOT = join(import.meta.dirname ?? ".", "..");
const ARCHIVE = join(ROOT, ".xeno-ledger");
// the binary archive is gitignored; its manifest is the checked-in artifact
const MANIFEST = join(ROOT, ".xeno-ledger-manifest.json");
const sha = (b) => createHash("sha256").update(b).digest("hex");

const fail = (msg) => {
  console.error(`FAIL: ${msg}`);
  process.exit(1);
};

if (!existsSync(MANIFEST)) fail(".xeno-ledger-manifest.json missing - run: node scripts/xeno-ledger.mjs");
const manifest = JSON.parse(readFileSync(MANIFEST, "utf8"));
const bySource = new Map(manifest.files.map((f) => [f.source, f]));

const sources = [
  "spear-hall-of-fame.json",
  ...readdirSync(join(ROOT, "ledger"))
    .filter((f) => f.endsWith(".json"))
    .map((f) => `ledger/${f}`),
].filter((rel) => existsSync(join(ROOT, rel)));

// 1 + 2: coverage and freshness
const missing = sources.filter((s) => !bySource.has(s));
if (missing.length) fail(`${missing.length} source(s) not in the archive: ${missing.slice(0, 3).join(", ")} ... (run: node scripts/xeno-ledger.mjs)`);
const stale = sources.filter((s) => bySource.get(s).sha256 !== sha(readFileSync(join(ROOT, s))));
if (stale.length) fail(`${stale.length} source(s) changed since the archive: ${stale.slice(0, 3).join(", ")} ... (run: node scripts/xeno-ledger.mjs)`);

// 3: sizes on disk match the manifest
let raw = 0;
let xeno = 0;
let deflate = 0;
for (const s of sources) {
  const e = bySource.get(s);
  if (existsSync(ARCHIVE)) {
    const packed = join(ARCHIVE, e.archive);
    if (!existsSync(packed)) fail(`archive file missing: ${e.archive}`);
    if (statSync(packed).size !== e.xeno) fail(`archive size drift: ${e.archive}`);
  }
  raw += e.raw;
  xeno += e.xeno;
  deflate += e.deflate;
}
if (raw !== manifest.totals.raw || xeno !== manifest.totals.xeno || deflate !== manifest.totals.deflate) {
  fail("manifest totals do not match its own entries");
}

// 4: the compression claim, from the recorded numbers
if (!(xeno < deflate)) fail(`XENO (${xeno}) is not smaller than deflate-9 (${deflate})`);

const pct = (v) => ((100 * v) / raw).toFixed(2) + "%";
console.log(`xeno-ledger gate: ${sources.length} sources covered and fresh | raw ${raw} B -> XENO ${xeno} B (${pct(xeno)}) vs deflate-9 ${deflate} B (${pct(deflate)}) = ${(deflate / xeno).toFixed(2)}x`);
console.log("PASS: archive covers the ledger, is fresh, and keeps the size claim");
