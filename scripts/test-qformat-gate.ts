// Gate for the exact Q-format lane (#20).
//
//  1. the fast int32 lane equals the independent BigInt reference bit for bit,
//     saturation counts included, on random trees and at the overflow edges;
//  2. the Q lane agrees with the IEEE FP lane wherever nothing saturates
//     (semantics stay SEPARATE: the Q lane never reinterprets FP32 bits);
//  3. the module contains no FP32 bit reinterpretation.
//
// Usage: npx tsx scripts/test-qformat-gate.ts
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { evalQ, evalQRef, floatToQ, qToFloat, saturate, isExactInteger, Q_MAX, Q_MIN } from "../src/lib/spear/qformat";
import { evaluateNode, makeNode, type SpearNode } from "../src/lib/spear/engine";

let state = 0x1234567;
const rnd = (): number => {
  state = (Math.imul(state, 1103515245) + 12345) >>> 0;
  return state / 4294967296;
};
const OPS = ["add", "sub", "mul", "min", "max", "neg", "abs", "relu", "sq"] as const;

function randomTree(depth: number): SpearNode {
  if (depth === 0 || rnd() < 0.3) {
    if (rnd() < 0.75) return makeNode("var", { name: rnd() < 0.6 ? "x" : "y" });
    return makeNode("const", { value: Math.round((rnd() - 0.5) * 8) / 4 }); // k/4, exactly representable
  }
  const op = OPS[Math.floor(rnd() * OPS.length)];
  const arity = ["neg", "abs", "relu", "sq"].includes(op) ? 1 : 2;
  return makeNode(op, { children: Array.from({ length: arity }, () => randomTree(depth - 1)) });
}

const EDGES = [Q_MIN, Q_MIN + 1, -65536, -1, 0, 1, 65536, Q_MAX - 1, Q_MAX];

// ---- 1. fast lane == BigInt reference -------------------------------------
let trees = 0;
let saturating = 0;
for (const frac of [4, 8, 16]) {
  for (let t = 0; t < 120; t++) {
    const node = randomTree(4);
    if (!isExactInteger(node)) continue;
    const n = 64;
    const x = new Int32Array(n);
    const y = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = i < EDGES.length ? EDGES[i] : Math.floor((rnd() - 0.5) * 2 ** 32);
      y[i] = i < EDGES.length ? EDGES[EDGES.length - 1 - i] : Math.floor((rnd() - 0.5) * 2 ** 32);
    }
    const fast = evalQ(node, { x, y }, n, frac);
    const ref = evalQRef(node, { x: Array.from(x), y: Array.from(y) }, n, frac);
    for (let i = 0; i < n; i++) {
      assert.equal(fast.values[i], ref.values[i], `frac ${frac}, value ${i}: fast ${fast.values[i]} != ref ${ref.values[i]}`);
    }
    assert.equal(fast.saturated, ref.saturated, `frac ${frac}: saturation count ${fast.saturated} != ${ref.saturated}`);
    trees++;
    if (fast.saturated > 0) saturating++;
  }
}
assert(trees >= 200, `expected >=200 exact-integer random trees, got ${trees}`);
assert(saturating > 0, "some trees must saturate for the boundary check to mean anything");

// ---- explicit overflow boundaries ----------------------------------------
const xv = new Int32Array([Q_MAX, Q_MIN, Q_MAX, Q_MIN, 46341, -46341]);
const yv = new Int32Array([Q_MAX, Q_MIN, Q_MIN, Q_MAX, 46341, -46341]);
const vars = { x: xv, y: yv };
for (const frac of [8, 16]) {
  const cases: SpearNode[] = [
    makeNode("add", { children: [makeNode("var", { name: "x" }), makeNode("var", { name: "y" })] }),
    makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("var", { name: "y" })] }),
    makeNode("sq", { children: [makeNode("var", { name: "x" })] }),
    makeNode("neg", { children: [makeNode("var", { name: "x" })] }),
  ];
  for (const node of cases) {
    const f = evalQ(node, vars, xv.length, frac);
    const r = evalQRef(node, { x: Array.from(xv), y: Array.from(yv) }, xv.length, frac);
    assert.deepEqual(Array.from(f.values), r.values, `boundary mismatch for ${node.op} at frac ${frac}`);
    assert.equal(f.saturated, r.saturated, `boundary saturation count for ${node.op} at frac ${frac}`);
  }
}
// the int32 edges saturate, the middle of the range does not
assert.equal(saturate(Q_MAX + 10), Q_MAX);
assert.equal(saturate(Q_MIN - 10), Q_MIN);
assert.equal(saturate(1234), 1234);
assert.equal(saturate(Number.NaN), 0);

// ---- 2. agreement with the IEEE lane when nothing saturates --------------
let fpChecked = 0;
for (let t = 0; t < 200; t++) {
  const node = randomTree(3);
  if (!isExactInteger(node)) continue;
  const frac = 16;
  const n = 32;
  const fx = new Float64Array(n);
  const qx = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const v = (rnd() - 0.5) * 2; // small values: no saturation
    fx[i] = v;
    qx[i] = floatToQ(v, frac);
  }
  const q = evalQ(node, { x: qx, y: qx }, n, frac);
  if (q.saturated > 0) continue;
  const fp = evaluateNode(node, { x: fx, y: fx }, n);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(fp[i])) continue;
    // quantization error: input rounding + a few LSB of accumulated error
    assert(Math.abs(qToFloat(q.values[i], frac) - fp[i]) < 8 / 2 ** frac, `Q lane ${qToFloat(q.values[i], frac)} vs IEEE ${fp[i]}`);
    fpChecked++;
  }
}
assert(fpChecked > 100, `expected >100 IEEE cross-checks, got ${fpChecked}`);

// ---- 3. no FP32 bit reinterpretation -------------------------------------
const src = readFileSync("src/lib/spear/qformat.ts", "utf8");
for (const banned of ["Float32Array", "DataView", "Float64Array", ".buffer"]) {
  assert(!src.includes(banned), `qformat.ts must not use ${banned} (FP bit reinterpretation / float storage)`);
}

console.log(`qformat gate: ${trees} trees x 3 fracs == BigInt reference | ${saturating} saturating trees | ${fpChecked} IEEE cross-checks | 0 forbidden bit casts`);
console.log("PASS: exact integer lane verified at the overflow boundaries");
