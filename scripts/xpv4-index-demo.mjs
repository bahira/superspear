#!/usr/bin/env node
// XPv4 index prototype in SPEAR: exactness + speedup evidence.
//
// 1. Real SPEAR ledger: every stored tree is evaluated on the 64-point probe
//    grid, indexed, and searched with a noisy observation - the indexed argmax
//    must equal the brute-force argmax.
// 2. Synthetic population of SPEAR-style expressions (seeded random trees):
//    the index is searched against a noisy member and the number of dotted
//    signatures is compared with the full scan.
//
// usage: node scripts/xpv4-index-demo.mjs [populationSize]
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { Xpv4Index, signatureOf, bruteForce, probeGrid } from "../src/lib/spear/xpv4-index.ts";

const ROOT = join(import.meta.dirname, "..");
const GRID = probeGrid();
const N = GRID.length;

// ---------------------------------------------------------------- rng
let rngState = 0x5eed1234;
function rnd() {
  rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
  return rngState / 4294967296;
}
function gauss() {
  const u1 = Math.max(rnd(), 1e-12);
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rnd());
}

// ------------------------------------------------- SPEAR tree mini-eval
// Mirrors src/lib/spear/engine.ts semantics for the ops stored in the ledger.
function collectVars(t, set = new Set()) {
  if (t.o === "var") set.add(t.n);
  for (const c of t.c ?? []) collectVars(c, set);
  return set;
}
function evalTree(t, vars) {
  const v = (c) => evalTree(c, vars);
  switch (t.o) {
    case "var": return vars[t.n] ?? new Float64Array(N).fill(1);
    case "const": return new Float64Array(N).fill(t.v);
    default: break;
  }
  if (t.o === "add" || t.o === "sub" || t.o === "mul" || t.o === "pdiv" || t.o === "max" || t.o === "min") {
    const a = v(t.c[0]), b = v(t.c[1]), out = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      out[i] = t.o === "add" ? a[i] + b[i] : t.o === "sub" ? a[i] - b[i] : t.o === "mul" ? a[i] * b[i]
        : t.o === "max" ? Math.max(a[i], b[i]) : t.o === "min" ? Math.min(a[i], b[i])
        : b[i] === 0 ? 0 : a[i] / b[i];
    }
    return out;
  }
  const a = v(t.c[0]), out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = a[i];
    out[i] = t.o === "neg" ? -x : t.o === "abs" ? Math.abs(x) : t.o === "relu" ? Math.max(0, x)
      : t.o === "sq" ? x * x : t.o === "cube" ? x * x * x : t.o === "sqrt" ? Math.sqrt(Math.abs(x))
      : t.o === "exp" ? Math.exp(Math.min(x, 60)) : t.o === "sin" ? Math.sin(x) : t.o === "cos" ? Math.cos(x)
      : t.o === "log" ? Math.log(Math.abs(x) + 1e-12) : t.o === "atan" ? Math.atan(x)
      : t.o === "tanh" ? Math.tanh(x) : t.o === "asin" ? Math.asin(Math.max(-1, Math.min(1, x)))
      : t.o === "acos" ? Math.acos(Math.max(-1, Math.min(1, x))) : x;
  }
  return out;
}
function varsFor(t) {
  const names = [...collectVars(t)];
  const vars = {};
  names.forEach((nm, i) => (vars[nm] = i === 0 ? GRID : new Float64Array(N).fill(1)));
  return vars;
}
function noisy(values, sigma) {
  const out = new Float64Array(N);
  const scale = Math.sqrt(values.reduce((s, x) => s + x * x, 0) / N) || 1;
  for (let i = 0; i < N; i++) out[i] = values[i] + sigma * scale * gauss();
  return out;
}
function rankOf(q, sigs, idx) {
  const s = sigs.reduce((acc, sig, i) => (i === idx ? acc : acc + (sig.reduce((d, x, k) => d + x * q[k], 0) > sigs[idx].reduce((d, x, k) => d + x * q[k], 0) ? 1 : 0)), 0);
  return s + 1;
}

// ---------------------------------------------------------------- 1. ledger
const entries = readdirSync(join(ROOT, "ledger"))
  .filter((f) => f.endsWith(".json"))
  .map((f) => JSON.parse(readFileSync(join(ROOT, "ledger", f), "utf8")))
  .filter((e) => e.tree);
const ledgerSigs = entries.map((e) => signatureOf(evalTree(e.tree, varsFor(e.tree))));
const ledgerIndex = new Xpv4Index(ledgerSigs);
console.log(`ledger: ${entries.length} real SPEAR formulas, ${ledgerIndex.chunks} chunk(s)`);
for (const probe of [0, 17, 42]) {
  const e = entries[probe];
  const obs = signatureOf(noisy(evalTree(e.tree, varsFor(e.tree)), 0.05));
  const ix = ledgerIndex.search(obs);
  const bf = bruteForce(obs, ledgerSigs);
  const rank = rankOf(obs, ledgerSigs, probe);
  console.log(
    `  ${e.taskId}: index=${ix.index} brute=${bf.index} SCORE_EXACT=${ix.score === bf.score} sameIndex=${ix.index === bf.index} | ` +
    `dots ${ix.dots}/${bf.dots} | planted rank at 5% noise = ${rank}`,
  );
}

// ------------------------------------------------------------- 2. synthetic
const POP = Number(process.argv[2] ?? 65536);
const OPS2 = ["add", "sub", "mul"], OPS1 = ["sin", "cos", "tanh", "sq", "neg", "abs"];
function randTree(depth) {
  if (depth <= 0 || rnd() < 0.3) {
    return rnd() < 0.5 ? { o: "var", n: "x" } : { o: "const", v: rnd() * 4 - 2 };
  }
  if (rnd() < 0.6) {
    const op = OPS2[Math.floor(rnd() * OPS2.length)];
    return { o: op, c: [randTree(depth - 1), randTree(depth - 1)] };
  }
  return { o: OPS1[Math.floor(rnd() * OPS1.length)], c: [randTree(depth - 1)] };
}
const t0 = performance.now();
const syntheticSigs = [];
for (let i = 0; i < POP; i++) syntheticSigs.push(signatureOf(evalTree(randTree(4), { x: GRID })));
const tBuild = performance.now() - t0;
const syntheticIndex = new Xpv4Index(syntheticSigs);
console.log(`synthetic: ${POP} SPEAR-style expressions, ${syntheticIndex.chunks} chunks (built in ${tBuild.toFixed(0)} ms)`);
for (const sigma of [0.05, 0.1, 0.25]) {
  const obs = signatureOf(noisy(evalTree(randTree(4), { x: GRID }), sigma));
  const ix = syntheticIndex.search(obs);
  const bf = bruteForce(obs, syntheticSigs);
  console.log(
    `  noise ${(sigma * 100).toFixed(0).padStart(2)}%: SCORE_EXACT=${ix.score === bf.score} sameIndex=${ix.index === bf.index} ` +
    `dots ${ix.dots}/${POP} (${(100 * ix.dots / POP).toFixed(2)}%, ${(POP / ix.dots).toFixed(1)}x fewer) ` +
    `chunks ${ix.chunksChecked}/${ix.chunks}`,
  );
}

// ------------------------------------------- 3. clustered (GP-like) population
// A real GP population is not i.i.d. noise: it clusters around a few bases with
// small constant mutations, exactly the structure xpv4-symreg's page bounds are
// tight on. Same experiment, honest labelling.
const BASES = 64;
const bases = Array.from({ length: BASES }, () => randTree(4));
function perturb(t) {
  if (t.o === "const") return { o: "const", v: t.v * (0.9 + 0.2 * rnd()) };
  return t.c ? { ...t, c: t.c.map(perturb) } : { ...t };
}
const t1 = performance.now();
const clusteredSigs = [];
for (let i = 0; i < POP; i++) {
  const base = bases[Math.floor((i * BASES) / POP)];
  clusteredSigs.push(signatureOf(evalTree(perturb(base), { x: GRID })));
}
const tCluster = performance.now() - t1;
const clusteredIndex = new Xpv4Index(clusteredSigs);
console.log(`clustered: ${POP} mutants around ${BASES} bases, ${clusteredIndex.chunks} chunks (built in ${tCluster.toFixed(0)} ms)`);
for (const sigma of [0.05, 0.1, 0.25]) {
  const obs = signatureOf(noisy(evalTree(perturb(bases[7]), { x: GRID }), sigma));
  const ix = clusteredIndex.search(obs);
  const bf = bruteForce(obs, clusteredSigs);
  console.log(
    `  noise ${(sigma * 100).toFixed(0).padStart(2)}%: SCORE_EXACT=${ix.score === bf.score} sameIndex=${ix.index === bf.index} ` +
    `dots ${ix.dots}/${POP} (${(100 * ix.dots / POP).toFixed(2)}%, ${(POP / ix.dots).toFixed(1)}x fewer) ` +
    `chunks ${ix.chunksChecked}/${ix.chunks}`,
  );
}
