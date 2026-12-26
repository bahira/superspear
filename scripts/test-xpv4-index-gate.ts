// Gate for issue #25: the XPv4 signature index must never lose a better
// candidate. For every query, its top-k is compared against exhaustive
// evaluation (bruteForceK) on three corpora:
//   1. deterministic pseudo-random signatures (seeded),
//   2. adversarial signatures (saturation, duplicates, ties, zero vectors,
//      negated queries, single-dim spikes),
//   3. the real hall-of-fame ledger (143 kernels, each queried against all).
// The open fraction (dots / signatures) is printed per corpus. It is NOT a
// complexity claim: when the chunk bounds are loose the index checks most
// chunks, and the honest number is exactly that fraction.
//
// Usage: npx tsx scripts/test-xpv4-index-gate.ts
import assert from "node:assert/strict";
import { bruteForceK, probeGrid, signatureOf, Xpv4Index, type Signature } from "../src/lib/spear/xpv4-index";
import { buildKernelIndex, signatureForTree } from "../src/lib/spear/kernel-index";
import { loadLedger } from "../src/lib/spear/ledger";
import { parseNode, type SpearNode } from "../src/lib/spear/engine";

const DIM = 64;
const KS = [1, 3, 8];

// ---------------------------------------------------------------- rng
let rngState = 0xc0ffee42;
function rnd(): number {
  rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
  return rngState / 4294967296;
}
function rint(lo: number, hi: number): number {
  return lo + Math.floor(rnd() * (hi - lo + 1));
}

function walkSignature(): Signature {
  // random walk, mean-centred and rescaled exactly like a real signature
  const raw = new Float64Array(DIM);
  let v = rint(-20, 20);
  for (let i = 0; i < DIM; i++) {
    v += rnd() * 8 - 4;
    raw[i] = v;
  }
  return signatureOf(raw);
}

function clusteredCorpus(): Corpus {
  // GP populations are not i.i.d. noise: they cluster around a few bases with
  // small mutations - the structure chunk bounds are tight on. Same experiment
  // as the demo, included so the gate reports the good case AND the bad case.
  const BASES = 64;
  const bases = Array.from({ length: BASES }, walkSignature);
  const sigs: Signature[] = [];
  for (let i = 0; i < 4096; i++) {
    const base = bases[Math.floor((i * BASES) / 4096)];
    const mut = Int8Array.from(base);
    for (let m = 0; m < 3; m++) {
      const d = rint(0, DIM - 1);
      mut[d] = Math.max(-127, Math.min(127, mut[d] + rint(-3, 3)));
    }
    sigs.push(mut);
  }
  const queries = Array.from({ length: 16 }, (_, i) => {
    const mut = Int8Array.from(bases[(i * 7) % BASES]);
    mut[rint(0, DIM - 1)] = Math.max(-127, Math.min(127, mut[rint(0, DIM - 1)] + rint(-5, 5)));
    return mut;
  });
  return { name: "clustered (GP-like: 4096 mutants around 64 bases)", sigs, queries };
}

interface Corpus {
  name: string;
  sigs: Signature[];
  queries: Signature[];
}

function deterministicCorpus(): Corpus {
  const sigs = Array.from({ length: 4096 }, walkSignature);
  const queries = Array.from({ length: 32 }, walkSignature);
  return { name: "deterministic (4096 walk signatures)", sigs, queries };
}

function adversarialCorpus(): Corpus {
  const sat = (v: number): Signature => new Int8Array(DIM).fill(v);
  const spike = (dim: number, v: number): Signature => {
    const s = new Int8Array(DIM);
    s[dim % DIM] = v;
    return s;
  };
  const dup = walkSignature();
  const near = walkSignature();
  const near2 = Int8Array.from(near);
  near2[7] = near2[7] > 0 ? near2[7] - 1 : near2[7] + 1;
  const sigs: Signature[] = [
    sat(127), sat(-127), sat(0), sat(1), sat(-1),
    spike(0, 127), spike(31, -127), spike(63, 127),
    dup, dup, dup, dup, dup, dup, dup, dup, // extreme ties
    near, near2,
    Int8Array.from({ length: DIM }, (_, i) => (i % 2 === 0 ? 127 : -127)),
    Int8Array.from({ length: DIM }, (_, i) => (i < DIM / 2 ? 127 : -128)),
  ];
  const queries: Signature[] = [
    sat(127), sat(-127), sat(0), sat(1),
    dup, // query equal to a stored signature
    Int8Array.from(dup, (v) => (v === -128 ? 127 : -v)), // negation
    spike(31, -127),
    walkSignature(),
    walkSignature(),
  ];
  return { name: "adversarial (saturation, duplicates, ties, zeros)", sigs, queries };
}

function ledgerCorpus(): Corpus {
  const ledger = loadLedger();
  const ki = buildKernelIndex(ledger);
  assert(ki, "ledger index must build from the hall of fame");
  const queries = ki.signatures;
  return { name: `ledger (${ki.ids.length} real kernels)`, sigs: ki.signatures, queries };
}

function check(corpus: Corpus): { dots: number; total: number } {
  const index = new Xpv4Index(corpus.sigs);
  let dots = 0;
  let total = 0;
  for (const q of corpus.queries) {
    for (const k of KS) {
      const got = index.searchK(q, k).hits.map((h) => h.score);
      const ref = bruteForceK(q, corpus.sigs, k).map((h) => h.score);
      assert.deepEqual(got, ref, `${corpus.name}: top-${k} mismatch (index ${got.slice(0, 3)} vs brute ${ref.slice(0, 3)})`);
    }
    dots += index.searchK(q, 1).dots;
    total += corpus.sigs.length;
  }
  return { dots, total };
}

const grid = probeGrid();
assert.equal(grid.length, DIM);

for (const corpus of [deterministicCorpus(), clusteredCorpus(), adversarialCorpus(), ledgerCorpus()]) {
  const { dots, total } = check(corpus);
  const open = (100 * dots) / total;
  console.log(`${corpus.name}: 0 false negatives over k=${KS.join(",")} | open fraction ${open.toFixed(2)}% (${dots}/${total} dots)`);
}

// ---- production path: a formula is matched to its nearest ledger kernel
const ledger = loadLedger();
const ki = buildKernelIndex(ledger);
assert(ki, "kernel index must build");
const anyId = ki.ids[0];
const tree = parseNode(ledger[anyId].tree) as SpearNode;
const q = signatureForTree(tree);
const prod = ki.index.searchK(q, 1);
assert.equal(prod.hits[0].score, bruteForceK(q, ki.signatures, 1)[0].score, "production lookup must match brute force");
console.log(`production lookup: '${anyId}' resolves at score ${prod.hits[0].score} | 0 false negatives | open fraction ${((100 * prod.dots) / ki.index.count).toFixed(2)}% (${prod.dots}/${ki.index.count})`);

console.log("PASS: XPv4 index gate (zero false negatives, open fraction reported)");
