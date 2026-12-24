// Headline numbers in the docs must match the ledger.
//
// The same counts drifted apart across README (92 kernels / 114 tasks),
// LAUNCH_POST (48/14), docs/index.html (89/36) and PAPER.md (9 exact): each
// document froze the number of the day it was written, and the CI audit only
// covered ledger<->site. The ledger is the source of truth, so every document
// that makes CURRENT claims is checked against it here. Dated documents
// (PAPER.md, LAUNCH_POST.md, RELEASE_NOTES.md) are snapshots and are exempt.
//
// Usage: npx tsx scripts/test-docs-numbers.ts
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { loadLedger } from "../src/lib/spear/ledger";

function main(): void {
  const root = process.cwd();
  const ledger = loadLedger() as Record<string, any>;
  const ids = Object.keys(ledger);

  let exact0 = 0, lt30 = 0, le12 = 0, le8 = 0, fast = 0, fastCheaper = 0, faster = 0;
  for (const id of ids) {
    const e = ledger[id];
    const m = e.metric;
    if (typeof m === "number" && Number.isFinite(m)) {
      if (m === 0) exact0++;
      if (m < 1e-30) lt30++;
      if (m <= 1e-12) le12++;
      if (m <= 1e-8) le8++;
    }
    if (e.fast) {
      fast++;
      if (typeof e.fast.formulaCost === "number" && typeof e.speed?.formulaCost === "number" && e.fast.formulaCost < e.speed.formulaCost) fastCheaper++;
    }
    if (typeof e.speed?.speedup === "number" && e.speed.speedup > 1) faster++;
  }
  const n = ids.length;
  const pkgVersion = JSON.parse(readFileSync(join(root, "packages", "spear-kernels", "package.json"), "utf8")).version as string;

  const checks: { file: string; needle: string; what: string }[] = [
    { file: "README.md", needle: `| Benchmark tasks registered | **${n}** |`, what: "task count" },
    { file: "README.md", needle: `| Audited kernels in the ledger (\`ledger/\`) | **${n}**`, what: "kernel count" },
    { file: "README.md", needle: `| Solved to MSE < 1e-30 | **${lt30}** |`, what: "MSE < 1e-30" },
    { file: "README.md", needle: `| Solved at exactly zero MSE | **${exact0}** |`, what: "exact zero" },
    { file: "README.md", needle: `| Solved to MSE ≤ 1e-12 / ≤ 1e-8 | **${le12}** / **${le8}** |`, what: "MSE <= 1e-12 / 1e-8" },
    { file: "README.md", needle: `| Validated fast slots | **${fast}** |`, what: "fast slots" },
    { file: "README.md", needle: `| Kernels faster than their exact reference (ALU/SFU cost model) | **${faster}** |`, what: "faster than exact" },
    { file: "README.md", needle: `| Published package | \`spear-kernels\` ${pkgVersion},`, what: "published package version" },
    { file: "README.md", needle: `${n} tasks registered, ${n} audited as kernels`, what: "verified-claims row" },
    { file: "README.md", needle: `${n} published kernels`, what: "quick-start kernel count" },
    { file: "RESEARCH-REFERENCE.md", needle: `kernels-${n}-brightgreen`, what: "kernels badge" },
    { file: "RESEARCH-REFERENCE.md", needle: `| Registered tasks | **${n}** (${n} audited kernels in the ledger) |`, what: "registered tasks" },
    { file: "RESEARCH-REFERENCE.md", needle: `${fast} of ${n} ledger kernels`, what: "fast-slot sentence" },
    { file: "RESEARCH-REFERENCE.md", needle: `(${fastCheaper} strictly cheaper`, what: "strictly-cheaper count" },
    { file: "docs/llms.txt", needle: `npm package (${n} kernels, ${fast} fast slots)`, what: "npm line" },
    { file: "docs/llms.txt", needle: `${n} registered tasks; ${n} audited kernels in the ledger: ${lt30} solved to MSE < 1e-30, ${exact0} at exactly zero, ${le12} ≤ 1e-12, ${le8} ≤ 1e-8.`, what: "key numbers" },
    { file: "docs/llms.txt", needle: `${fast} fast slots; ${faster} kernels faster than their exact reference law.`, what: "fast slots / faster" },
    { file: "packages/spear-kernels/README.md", needle: `kernels-${n}-brightgreen`, what: "kernels badge" },
    { file: "packages/spear-kernels/README.md", needle: `fast%20slots-${fast}-brightgreen`, what: "fast slots badge" },
    { file: "packages/spear-kernels/README.md", needle: `## Kernels (${n} audited)`, what: "kernel table title" },
  ];

  const failures: string[] = [];
  for (const c of checks) {
    const text = readFileSync(join(root, ...c.file.split("/")), "utf8");
    if (!text.includes(c.needle)) failures.push(`${c.file}: ${c.what} is missing (expected \`${c.needle}\`)`);
  }

  if (failures.length) {
    console.error("✗ the docs disagree with the ledger\n");
    for (const f of failures) console.error("  " + f);
    console.error(
      `\ncanonical: ${n} kernels | ${exact0} exact zero | ${lt30} < 1e-30 | ${le12} <= 1e-12 | ${le8} <= 1e-8 | ${fast} fast | ${faster} faster than exact`,
    );
    process.exit(1);
  }

  console.log(
    `test-docs-numbers: README, RESEARCH-REFERENCE, llms.txt and the package README agree with the ledger (${n} kernels, ${exact0} exact, ${fast} fast slots)`,
  );
}

main();
